"""Один временной срез. Все агрегаты и модели используют только события до T."""
import gc
import shutil
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from types import SimpleNamespace

from . import data
from .corpus import KINDS, SUFFIX, boundaries
from .corpus_search import embedding_rows, find_neighbours, prepare_sources, predict
from .covisitation import read_events
from .covisitation_model import (PAIR, anchor_ranges, count_pairs, pair_batches,
                                 prepare_sequences, rank_neighbours, score_pairs)
from .data import DAY_US, GROUP_COLS, TIME_COL, read_catalog, read_history
from .decaypop import EVENT_WEIGHTS, get_top_by_group, get_candidates_decaypop
from .filters import filter_and_fill, get_contacts
from .ranking_features import candidate_rows, embedding_features
from .repeats import build_history, get_repeats, read_actions
from .validation import load_validation

SOURCES = ("history", "covis", "i2v", "view54", "message54")
KEY = ["user_id", "item_id"]


def save(frame, path):
    tmp = path.with_suffix(".partial")
    frame.to_parquet(tmp, index=False)
    tmp.replace(path)


def save_lists(folder, name, ids):
    save(pd.DataFrame({"request_id": list(ids), "ids": list(ids.values())}), folder / f"{name}.parquet")


def load_lists(folder, name):
    frame = pd.read_parquet(folder / f"{name}.parquet")
    return dict(zip(frame.request_id, frame.ids))


def queries(folder, cutoff, smoke):
    requests, targets, past = load_validation(read_catalog(), cutoff)
    if smoke:
        requests = requests.head(100).copy()
    requests["targets"] = requests.request_id.map(lambda q: sorted(targets[q]))
    past = past.loc[past.user_id.isin(requests.user_id)]
    save(past, folder / "past.parquet")
    save(requests, folder / "queries.parquet")
    print(f"Запросов {len(requests):,}", flush=True)


def corpus(folder, cutoff, name):
    # Один покупатель целиком в одном бакете. В 5.4 паузы считаются внутри микрокатегории.
    parts = []
    typed = name == "typed"
    for kind, event in enumerate(KINDS if typed else KINDS[:1]):
        cols = ["user_id", "item_id", TIME_COL] + (["microcat_id"] if typed else [])
        part = read_history(cols, event, end=cutoff)
        part["kind"] = np.int8(kind)
        parts.append(part)
    buckets = [(p.user_id // 2**27).astype("int8") for p in parts]
    path = folder / f"{name}.txt"
    with path.with_suffix(".partial").open("w", encoding="ascii") as output:
        for bucket in sorted(set().union(*(b.unique() for b in buckets))):
            batch = pd.concat([p.loc[b == bucket] for p, b in zip(parts, buckets)], ignore_index=True)
            keys = ["user_id"] + (["microcat_id"] if typed else [])
            batch = batch.sort_values([*keys, TIME_COL, "item_id", "kind"])
            starts = boundaries(batch, 24) if typed else np.flatnonzero(~batch.user_id.duplicated())
            tokens = [str(i) + SUFFIX[t] for i, t in batch[["item_id", "kind"]].itertuples(index=False)]
            for a, b in zip(starts, np.append(starts[1:], len(batch))):
                output.write(" ".join(tokens[a:b]) + "\n")
    path.with_suffix(".partial").replace(path)


def train_vectors(folder, name, smoke, check):
    from gensim.models import Word2Vec

    path = str(folder / f"{name}.txt")
    epochs = 2 if smoke else 5
    final = folder / name
    checkpoints = sorted(folder.glob(f"{name}-epoch-*"))
    if checkpoints:
        last = checkpoints[-1]
        start = int(last.name.split("-")[-1])
        model = Word2Vec.load(str(last / "model"))
    else:
        start = 0
        model = Word2Vec(vector_size=64, window=5, min_count=3, sg=0, seed=42,
                         workers=1 if smoke else 6, epochs=epochs)
        model.build_vocab(corpus_file=path)
    tmp = folder / f"{name}.partial"
    for epoch in range(start, epochs):
        check()
        print(f"{name} · эпоха {epoch + 1}/{epochs}", flush=True)
        step = (0.025 - 0.0001) / epochs
        model.train(corpus_file=path, total_words=model.corpus_total_words,
                    total_examples=model.corpus_count, epochs=1,
                    start_alpha=0.025 - step * epoch, end_alpha=0.025 - step * (epoch + 1))
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        if epoch + 1 == epochs:
            model.wv.save(str(tmp / "vectors.kv"), separately=["vectors"])
            tmp.rename(final)
        else:
            model.save(str(tmp / "model"))
            current = folder / f"{name}-epoch-{epoch + 1}"
            tmp.rename(current)
        if epoch:
            shutil.rmtree(folder / f"{name}-epoch-{epoch}", ignore_errors=True)
    Path(path).unlink(missing_ok=True)


def history_features(folder, requests, past, cutoff):
    users = requests.user_id.unique()
    actions = read_actions(users, cutoff)
    history = build_history(actions, requests, read_catalog(), past, cutoff)
    save_lists(folder, "history", get_repeats(history, requests, "decay"))
    positives = pd.concat([actions.loc[actions.is_favorite, [*KEY, TIME_COL]],
                           past.rename(columns={"message_time": TIME_COL})], ignore_index=True)
    save(positives, folder / "positives.parquet")
    values = history[[*KEY, "views", "decay"]].rename(columns={"views": "user_item_views", "decay": "history_score"})
    fav = actions.loc[actions.is_favorite].groupby(KEY).size().rename("user_item_favorites")
    values = values.join(fav, on=KEY)
    for kind in ("view", "favorite"):
        values[f"hours_since_last_{kind}s"] = (cutoff - history[f"last_{kind}"]) / data.HOUR_US
    save(values, folder / "personal.parquet")


def popularity(folder, requests, past, cutoff):
    catalog = read_catalog().merge(requests[GROUP_COLS].drop_duplicates())
    users = pd.DataFrame({"user_id": requests.user_id.unique()})
    for event, short in zip(EVENT_WEIGHTS, ("views", "favorites", "messages")):
        events = read_history([*KEY, TIME_COL], event, end=cutoff)
        counts = events.groupby("user_id", sort=False).size()
        users[f"user_{short}"] = users.user_id.map(counts).fillna(0).astype("int32")
        del counts
        events = events.loc[events.item_id.isin(catalog.item_id)]
        events["recent"] = events[TIME_COL] >= cutoff - DAY_US
        events["score"] = EVENT_WEIGHTS[event] * 2.0 ** ((events[TIME_COL] - cutoff) / (7 * DAY_US))
        agg = events.groupby("item_id", sort=False).agg(
            **{f"item_{short}": ("user_id", "size"), f"item_{short}_24h": ("recent", "sum"),
               "part": ("score", "sum")})
        del events
        catalog = catalog.join(agg, on="item_id").fillna(0)
        catalog["score"] = catalog.get("score", 0) + catalog.pop("part")
    popular = get_top_by_group(catalog[[*GROUP_COLS, "item_id"]], requests, catalog[["item_id", "score"]])
    fallback = get_candidates_decaypop(requests, popular, get_contacts(past, users.user_id))
    save_lists(folder, "pop", fallback)
    save(users, folder / "users.parquet")
    save(catalog, folder / "items.parquet")


def covis(folder, requests, past, cutoff, check):
    sequences = prepare_sequences(read_events(cutoff), read_catalog(), requests.anchor_item_id.unique(), cutoff)
    ranges = anchor_ranges(sequences, 1440)
    contacts = get_contacts(past, requests.user_id)
    by_anchor = requests.groupby("anchor_item_id", sort=False)
    results = {q: [] for q in requests.request_id}
    blocks = {}
    for i, batch in enumerate(pair_batches(sequences, ranges)):
        check()
        path = folder / f"pairs-{i}.parquet"
        if path.exists():
            scores = pd.read_parquet(path)
        else:
            scores = score_pairs(count_pairs(batch, 1440), "log")[PAIR + ["both", "favorite", "message"]]
            save(scores, path)
        for anchor in scores.anchor_item_id.unique():
            blocks[anchor] = i
        for anchor, ids in rank_neighbours(scores, "both").items():
            for row in by_anchor.get_group(anchor).itertuples():
                results[row.request_id] = filter_and_fill(ids, anchor, contacts.get(row.user_id, ()), (), 100)
    save(pd.DataFrame({"anchor_item_id": list(blocks), "block": list(blocks.values())}), folder / "blocks.parquet")
    save_lists(folder, "covis", results)


def vectors(folder, name):
    keys = folder / name / "vectors.kv.txt"
    if keys.exists():
        matrix = np.load(keys.with_name("vectors.kv.vectors.npy"), mmap_mode="r")
        with keys.open(encoding="utf-8") as stream:
            index = {line.rstrip("\n"): i for i, line in enumerate(stream)}
        if len(index) != len(matrix):
            raise ValueError(f"Количество ключей и векторов различается для {name}")
        return SimpleNamespace(key_to_index=index, vectors=matrix)

    from gensim.models import KeyedVectors

    if name == "typed" and (folder / "external").exists():
        return KeyedVectors.load("artifacts/corpus/5.4.kv", mmap="r")
    return KeyedVectors.load(str(folder / name / "vectors.kv"), mmap="r")


def neighbours(folder, requests, past, cutoff, name, suffix, output):
    faiss.omp_set_num_threads(4)
    model = vectors(folder, name)
    catalog = pd.read_parquet(folder / "items.parquet")
    items = catalog[["item_id", *GROUP_COLS]]
    views = embedding_rows(items, model, "")
    sources, recent = prepare_sources(requests, views, pd.read_parquet(folder / "positives.parquet"))
    candidates = embedding_rows(items, model, suffix) if suffix else views
    groups = find_neighbours(model, sources, candidates)
    pop = {q: list(ids) for q, ids in load_lists(folder, "pop").items()}
    details = {}
    ids = predict(requests, groups, recent, get_contacts(past, requests.user_id), pop,
                  catalog.set_index("item_id").score.to_dict(), cutoff=cutoff, details=details)
    save(pd.DataFrame({"request_id": list(ids), "ids": list(ids.values()),
                       "scores": [details[q][0] for q in ids],
                       "fallback": [details[q][1] for q in ids]}), folder / f"{output}.parquet")


def features(folder, requests, check):
    sources = {}
    details = {}
    for name in SOURCES:
        frame = pd.read_parquet(folder / f"{name}.parquet")
        sources[name] = dict(zip(frame.request_id, frame.ids))
        if "scores" in frame:
            details[name] = frame.set_index("request_id")
    items = pd.read_parquet(folder / "items.parquet").drop(columns=GROUP_COLS)
    users = pd.read_parquet(folder / "users.parquet")
    own = pd.read_parquet(folder / "personal.parquet")
    location = pd.read_parquet(data.DATA_DIR / "catalog.parquet", columns=["item_id", "location_id"])
    locations = location.set_index("item_id").location_id
    blocks = pd.read_parquet(folder / "blocks.parquet").set_index("anchor_item_id").block
    typed = vectors(folder, "typed")
    original = vectors(folder, "original")
    # Соседи одного якоря хранятся в одном блоке. Каждый запрос целиком в одном файле.
    files = []
    for block, group in requests.groupby(requests.anchor_item_id.map(blocks).fillna(-1)):
        scores = None
        for start in range(0, len(group), 500):
            check()
            path = folder / f"rows-{int(block)}-{start}.parquet"
            files.append(path.name)
            if path.exists():
                continue
            batch = group.iloc[start:start+500]
            rows = candidate_rows(batch, sources)
            for name, info in details.items():
                selected = info.loc[batch.request_id]
                ranks = rows[f"rank_{name}"]
                offsets = (selected.ids.map(len).cumsum() - selected.ids.map(len))
                indices = (rows.request_id.map(offsets) + ranks - 1).dropna().astype(int)
                for key in ("scores", "fallback"):
                    rows[f"{key}_{name}"] = pd.Series(
                        np.concatenate(selected[key].values)[indices], index=indices.index, dtype="float32")
            if scores is None:
                if block == -1:
                    scores = pd.DataFrame(columns=PAIR + ["both", "favorite", "message"])
                else:
                    scores = pd.read_parquet(folder / f"pairs-{int(block)}.parquet")
            rows = rows.merge(scores, how="left", on=PAIR, validate="many_to_one")
            rows = rows.rename(columns={"both": "covis_score", "favorite": "covis_favorite",
                                        "message": "covis_message"})
            rows = rows.merge(items, on="item_id", validate="many_to_one").rename(columns={"score": "decaypop_score"})
            rows = rows.merge(users, on="user_id", validate="many_to_one")
            rows = rows.merge(own, how="left", on=KEY, validate="many_to_one")
            for col in ["covis_score", "covis_favorite", "covis_message",
                        "history_score", "user_item_views", "user_item_favorites"]:
                rows[col] = rows[col].astype("float32").fillna(0)
            a, b = rows.anchor_item_id.map(locations), rows.item_id.map(locations)
            rows["same_location"] = a.eq(b).astype("float32").where(a.notna() & b.notna())
            rows = embedding_features(rows, typed)
            rows = embedding_features(rows, original, columns=(("", "cosine_i2v"),))
            labels = dict(zip(batch.request_id, batch.targets.map(set)))
            rows["target"] = np.fromiter((i in labels[q] for q, i in zip(rows.request_id, rows.item_id)), "uint8")
            rows = rows.drop(columns=["targets", "anchor_time", *GROUP_COLS, "user_id", "anchor_item_id"])
            assert len(rows) == sum(len(set().union(*(s[q] for s in sources.values()))) for q in batch.request_id)
            for col in rows.columns.difference(["item_id", "request_id", "target"]):
                rows[col] = rows[col].astype("float32")
            save(rows, path)
    tmp = folder / "files.partial"
    tmp.write_text("\n".join(files))
    tmp.replace(folder / "files.txt")


def build(folder, day, smoke, check):
    folder.mkdir(parents=True, exist_ok=True)
    cutoff = (day - 28) * DAY_US

    def stage(file, fn, *args):
        check()
        if (folder / file).exists():
            return
        print(f"День {day} · {fn.__name__} · {file}", flush=True)
        fn(folder, *args)
        gc.collect()

    stage("queries.parquet", queries, cutoff, smoke)
    requests = pd.read_parquet(folder / "queries.parquet")
    past = pd.read_parquet(folder / "past.parquet")
    stage("personal.parquet", history_features, requests, past, cutoff)
    stage("items.parquet", popularity, requests, past, cutoff)
    stage("covis.parquet", covis, requests, past, cutoff, check)
    for name in ("original", "typed"):
        if name == "typed" and day == 27 and not smoke:
            (folder / "external").touch()
        elif not (folder / name).exists():
            stage(f"{name}.txt", corpus, cutoff, name)
            stage(name, train_vectors, name, smoke, check)
        outputs = [("", "i2v")] if name == "original" else [("", "view54"), ("m", "message54")]
        for suffix, output in outputs:
            stage(output + ".parquet", neighbours, requests, past, cutoff, name, suffix, output)
    stage("files.txt", features, requests, check)
