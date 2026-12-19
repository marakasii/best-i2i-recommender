"""Один проход по логу на срез. В памяти остаются только нужные покупатели."""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.data import DATA_DIR, DAY_US, GROUP_COLS, TIME_COL, TRAIN_START

GROUP = ["user_id", *GROUP_COLS]
PAIR = ["user_id", "item_id"]
FEATURES = ["decay", "views", "favorites", "last_hours", "span_hours",
            "favorite_hours", "pop", "rank", "share", "size"]


def collect(q, catalog, cutoff):
    users = q.user_id.unique()
    popularity = np.zeros(len(catalog), dtype=np.int64)
    selected = []
    log = pq.ParquetFile(DATA_DIR / "history.parquet")
    for batch in log.iter_batches(1_000_000, columns=PAIR + [TIME_COL, "event_type"], use_threads=False):
        frame = batch.to_pandas()
        rows = frame[frame[TIME_COL].between(TRAIN_START, cutoff, inclusive="left")].copy()
        rows["weight"] = rows.pop("event_type").map(
            {"view": 1, "favorite": 3, "first_text_message": 5}).astype("int8")
        # Целочисленная сумма не зависит от порядка сложения в блоках.
        age = (cutoff - rows[TIME_COL]) / DAY_US
        score = np.rint(1e6 * rows.weight * np.exp2(-age / 7)).astype("int64")
        idx = catalog.index.get_indexer(rows.item_id)
        valid = idx >= 0
        np.add.at(popularity, idx[valid], score.to_numpy()[valid])
        selected.append(rows.loc[rows.user_id.isin(users)])
    events = pd.concat(selected, ignore_index=True)
    del selected
    past = events.loc[events.weight.eq(5), PAIR].drop_duplicates()
    known = pd.MultiIndex.from_frame(past)
    events = events[events.weight.lt(5)].copy()
    age = (cutoff - events[TIME_COL]) / DAY_US
    events["decay"] = events.weight * np.exp2(-age)
    events["fav"] = events.weight.eq(3)
    events["fav_time"] = events[TIME_COL].where(events.fav)
    items = events.groupby(PAIR, sort=False, as_index=False).agg(
        decay=("decay", "sum"), total=("weight", "size"), favorites=("fav", "sum"),
        first=(TIME_COL, "min"), last=(TIME_COL, "max"), favorite=("fav_time", "max"))
    del events
    items = items[known.get_indexer(pd.MultiIndex.from_frame(items[PAIR])) < 0]
    items = items.join(catalog, on="item_id", how="inner").merge(q[GROUP].drop_duplicates(), on=GROUP)
    items["views"] = items.total - items.favorites
    items["last_hours"] = (cutoff - items["last"]) * 24 / DAY_US
    items["span_hours"] = (items["last"] - items["first"]) * 24 / DAY_US
    items["favorite_hours"] = ((cutoff - items.favorite) * 24 / DAY_US).fillna(-1)
    items["pop"] = popularity[catalog.index.get_indexer(items.item_id)] / 1e6
    items.sort_values(["decay", "item_id"], ascending=[False, True], inplace=True)
    groups = items.groupby(GROUP, sort=False)
    items["rank"] = groups.cumcount() + 1
    items["share"] = items.decay / groups.decay.transform("sum")
    items["size"] = groups.decay.transform("size")
    items = items.loc[items["rank"] <= 101, GROUP + ["item_id"] + FEATURES]
    # Для добора хватает первых 200 популярных в каждой группе.
    ids = np.flatnonzero(popularity)
    top = catalog.iloc[ids].assign(score=popularity[ids]).reset_index()
    top.sort_values(["score", "item_id"], ascending=[False, True], inplace=True)
    top = top.groupby(GROUP_COLS, sort=False).head(200)
    return items, top, past
