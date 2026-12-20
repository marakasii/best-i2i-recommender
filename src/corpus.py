"""Корпуса Item2Vec. Строка файла задаёт границы контекста CBOW."""

from contextlib import ExitStack
from time import perf_counter

import numpy as np
import pandas as pd

from .data import CUTOFF, HOUR_US, TIME_COL, read_history

KINDS = ("view", "favorite", "first_text_message")
# Суффикс отличает действия по одному ID. Для просмотра остаётся исходный ID.
SUFFIX = ("", "f", "m")
VARIANTS = {"5.1": (False, None), "5.2_24": (False, 24), "5.2_8": (False, 8),
            "5.3": (True, None), "5.4": (True, 24)}


def boundaries(events, hours):
    """События уже отсортированы по покупателю, микрокатегории и времени."""
    start = events["user_id"].ne(events["user_id"].shift())
    start |= events["microcat_id"].ne(events["microcat_id"].shift())
    if hours is not None:
        start |= events[TIME_COL].diff().gt(hours * HOUR_US)
    return np.flatnonzero(start)


def write_bucket(events, files):
    events = events.sort_values(["user_id", "microcat_id", TIME_COL, "item_id", "kind"])
    counts = {}
    for typed in (False, True):
        part = events if typed else events.loc[events["kind"] == 0]
        if part.empty:
            continue
        tokens = [str(i) + SUFFIX[t] for i, t in part[["item_id", "kind"]].itertuples(index=False, name=None)]
        for name, (all_events, hours) in VARIANTS.items():
            if typed != all_events:
                continue
            starts = boundaries(part, hours)
            ends = np.append(starts[1:], len(part))
            files[name].writelines(" ".join(tokens[a:b]) + "\n" for a, b in zip(starts, ends))
            counts[name] = (len(part), len(starts), int((ends - starts == 1).sum()))
    return counts


def make_corpora(folder):
    folder.mkdir(exist_ok=True, parents=True)
    parts = []
    for kind, event in enumerate(KINDS):
        part = read_history(["user_id", "microcat_id", TIME_COL, "item_id"], event)
        part["kind"] = np.int8(kind)
        parts.append(part)
    totals = []
    # Все события одного покупателя гарантированно попадают в одну порцию.
    buckets = [(p["user_id"] // 2**27).astype("int8") for p in parts]
    with ExitStack() as stack:
        files = {name: stack.enter_context((folder / f"{name}.txt").open("w", encoding="ascii"))
                 for name in VARIANTS}
        for bucket in sorted(set().union(*(b.unique() for b in buckets))):
            events = pd.concat([p.loc[b == bucket] for p, b in zip(parts, buckets)], ignore_index=True)
            assert events[TIME_COL].lt(CUTOFF).all()
            totals.append(pd.DataFrame.from_dict(write_bucket(events, files), orient="index",
                                                 columns=["tokens", "lines", "singletons"]))
    stats = pd.concat(totals).groupby(level=0).sum()
    stats.to_csv(folder / "stats.csv")
    return stats


def train(folder, name):
    from gensim.models import Word2Vec
    from gensim.models.callbacks import CallbackAny2Vec

    class Progress(CallbackAny2Vec):
        epoch = 0

        def on_epoch_end(self, model):
            self.epoch += 1
            print(f"{name} · эпоха {self.epoch}/{model.epochs} · прошло {perf_counter()-start:.0f} с",
                  flush=True)

    print(f"{name} · подготовка словаря и обучение", flush=True)
    start = perf_counter()
    model = Word2Vec(corpus_file=str(folder / f"{name}.txt"), vector_size=64, window=5,
                     min_count=3, sg=0, epochs=5, seed=42, workers=6, callbacks=[Progress()])
    seconds = perf_counter() - start
    vectors = model.wv
    del model
    vectors.save(str(folder / f"{name}.kv"), separately=["vectors"])
    (folder / f"{name}.seconds").write_text(str(seconds))
    return seconds
