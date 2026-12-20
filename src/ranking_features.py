"""Признаки одной пары запрос–кандидат, доступные к общей границе T."""

import numpy as np
import pandas as pd

from .covisitation_model import PAIR, anchor_ranges, count_pairs, pair_batches, prepare_sequences, score_pairs
from .data import DATA_DIR, HOUR_US, TIME_COL, read_history
from .decaypop import EVENT_WEIGHTS


def candidate_rows(requests, sources):
    """Позиции берутся из исходных списков. У отсутствующего источника остаётся NaN."""
    rows = []
    for q in requests["request_id"]:
        ranks = [dict(zip(source[q], range(1, len(source[q]) + 1))) for source in sources.values()]
        for item in dict.fromkeys(item for ranking in ranks for item in ranking):
            rows.append((q, item, *(ranking.get(item) for ranking in ranks)))
    columns = ["request_id", "item_id", *[f"rank_{name}" for name in sources]]
    pairs = pd.DataFrame(rows, columns=columns)
    pairs = pairs.astype({"request_id": "int32", "item_id": "int32",
                          **{col: "float32" for col in columns[2:]}})
    pairs["source_count"] = pairs[columns[2:]].count(axis=1).astype("uint8")
    return pairs.merge(requests, on="request_id", validate="many_to_one", sort=False)


def event_features(pairs, cutoff):
    """Один проход на тип события. Агрегаты считаются до присоединения к кандидатам."""
    users = pairs["user_id"].unique()
    items = pairs["item_id"].unique()
    co_items = np.union1d(items, pairs["anchor_item_id"].unique())
    co_events = []
    result = pairs
    for kind, (event, weight) in enumerate(EVENT_WEIGHTS.items()):
        short = ("views", "favorites", "messages")[kind]
        events = read_history(["user_id", "item_id", TIME_COL], event, end=cutoff)
        # Для связи A и B нужны все покупатели. События по другим ID вклад не дают.
        co_events.append(events.loc[events.item_id.isin(co_items)].assign(kind=np.uint8(kind)))
        own = events.loc[events.user_id.isin(users)].copy()
        per_user = own.groupby("user_id", sort=False).size().rename(f"user_{short}")
        result = join_counts(result, per_user, ["user_id"])

        item_events = events.loc[events.item_id.isin(items)].copy()
        del events
        item_events["recent"] = item_events[TIME_COL] >= cutoff - 24 * HOUR_US
        item_events["decay"] = weight * 2.0 ** ((item_events[TIME_COL] - cutoff) / (168 * HOUR_US))
        by_item = item_events.groupby("item_id", sort=False).agg(
            **{f"item_{short}": ("user_id", "size"), f"item_{short}_24h": ("recent", "sum")}
        )
        result = join_counts(result, by_item, ["item_id"])
        decay = item_events.groupby("item_id", sort=False)["decay"].sum()
        previous = result.get("decaypop_score", 0)
        result["decaypop_score"] = (previous + result.item_id.map(decay).fillna(0)).astype("float32")
        del item_events

        if kind != 2:
            own = own.loc[own.item_id.isin(items)]
            by_pair = own.groupby(["user_id", "item_id"], sort=False)[TIME_COL].agg(["size", "max"])
            by_pair[f"hours_since_last_{short}"] = ((cutoff - by_pair.pop("max")) / HOUR_US).astype("float32")
            by_pair = by_pair.rename(columns={"size": f"user_item_{short}"})
            result = result.merge(by_pair, on=["user_id", "item_id"], how="left", validate="many_to_one")
            column = f"user_item_{short}"
            result[column] = result[column].fillna(0).astype("int32")
    return result, pd.concat(co_events, ignore_index=True)


def join_counts(rows, counts, keys):
    result = rows.merge(counts, on=keys, how="left", validate="many_to_one")
    columns = [counts.name] if isinstance(counts, pd.Series) else counts.columns
    for col in columns:
        result[col] = result[col].fillna(0).astype("int32")
    return result


def anchor_features(rows, events, catalog, cutoff):
    """Сила связи до T для любой пары из пула, даже за пределами списка CoVis."""
    keep = rows[PAIR].drop_duplicates()
    scope = np.union1d(keep["anchor_item_id"], keep["item_id"])
    sequences = prepare_sequences(events, catalog.loc[catalog.item_id.isin(scope)],
                                  keep["anchor_item_id"].unique(), cutoff)
    parts = []
    for batch in pair_batches(sequences, anchor_ranges(sequences, 1440)):
        batch = batch.merge(keep, on=PAIR, validate="many_to_one")
        counts = count_pairs(batch, 1440)
        scores = score_pairs(counts, "log")
        parts.append(scores[[*PAIR, "both", "favorite", "message"]])
    columns = {"both": "covis_score", "favorite": "covis_favorite", "message": "covis_message"}
    scores = pd.concat(parts, ignore_index=True) if parts else keep.assign(both=0, favorite=0, message=0)
    result = rows.merge(scores.rename(columns=columns), on=PAIR, how="left", validate="many_to_one")
    for col in columns.values():
        result[col] = result[col].fillna(0).astype("float32")

    locations = pd.read_parquet(DATA_DIR / "catalog.parquet", columns=["item_id", "location_id"])
    lookup = locations.set_index("item_id")["location_id"]
    a = result["anchor_item_id"].map(lookup)
    b = result["item_id"].map(lookup)
    result["same_location"] = a.eq(b).astype("float32").where(a.notna() & b.notna())
    return result


def embedding_features(rows, model, batch_size=25_000,
                       columns=(("", "cosine_54_view"), ("m", "cosine_54_message"))):
    """Косинусы 5.4 в том числе для кандидатов, пришедших только из других источников."""
    result = rows.copy()
    for suffix, name in columns:
        values = np.full(len(rows), np.nan, dtype="float32")
        for start in range(0, len(rows), batch_size):
            batch = rows.iloc[start:start + batch_size]
            anchors = np.array([model.key_to_index.get(str(i), -1) for i in batch.anchor_item_id])
            candidates = np.array([model.key_to_index.get(str(i) + suffix, -1) for i in batch.item_id])
            valid = np.flatnonzero((anchors >= 0) & (candidates >= 0))
            a = model.vectors[anchors[valid]]
            b = model.vectors[candidates[valid]]
            product = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
            nonzero = product > 0
            values[start + valid[nonzero]] = (a[nonzero] * b[nonzero]).sum(axis=1) / product[nonzero]
        result[name] = values
    return result
