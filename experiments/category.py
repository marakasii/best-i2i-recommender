"""8.3–8.5. Одна строка контекста на запрос. Срезы считаются независимо."""
import numpy as np
import pandas as pd

from .profiles import CAT, DAYS, OUT, ROOT, SHARDS, cluster, save
from src.data import DAY_US, TIME_COL

KEY = ["user_id", CAT]
PERSONAL = ["uc_views", "uc_share", "uc_items", "uc_favorites", "uc_messages",
            "uc_days", "uc_views_24h"]


def user_category(frame, queries, cutoff):
    events = frame.loc[(frame[TIME_COL] >= cutoff - 7*DAY_US) & (frame[TIME_COL] < cutoff)]
    views = events.loc[events.event_type == 0].copy()
    views["day"] = views[TIME_COL] // DAY_US
    views["recent"] = views[TIME_COL] >= cutoff - DAY_US
    info = views.groupby(KEY).agg(uc_views=("item_id","size"), uc_items=("item_id","nunique"),
                                  uc_days=("day","nunique"), uc_views_24h=("recent","sum"))
    # Знаменатель включает и другие категории того же покупателя.
    info["uc_share"] = info.uc_views / info.groupby(level=0).uc_views.transform("sum")
    for kind, col in [(1, "uc_favorites"), (2, "uc_messages")]:
        counts = events.loc[events.event_type == kind].groupby(KEY).item_id.nunique()
        info = info.join(counts.rename(col), how="outer")
    rows = queries.join(info, on=KEY, validate="many_to_one")
    rows[PERSONAL] = rows[PERSONAL].fillna(0).astype("float32")
    return rows[["request_id", CAT] + PERSONAL]


def prepare():
    profiles = pd.read_parquet(OUT / "clusters.parquet")
    six, comparison = cluster(profiles, fixed_k=6, max_k=12)
    save(comparison, OUT / "comparison12.parquet")
    print(comparison.pivot(index="k", columns="method", values="silhouette").round(4))
    queries = {d: pd.read_parquet(ROOT / f"day{d}/queries.parquet", columns=["request_id"]+KEY)
               for d in DAYS}
    users = pd.concat(queries.values()).user_id.unique()
    parts = []
    for i in range(SHARDS):
        files = sorted((OUT/"parts").glob(f"{i}-*.parquet"))
        if not files:
            raise FileNotFoundError("Сначала выполни python -m experiments.profiles")
        frame = pd.read_parquet(files, use_threads=False)
        parts.append(frame.loc[frame.user_id.isin(users)].copy())
    events = pd.concat(parts, ignore_index=True)
    for day, q in queries.items():
        rows = user_category(events, q, (day-28)*DAY_US)
        mapping = six.loc[six.day == day].set_index(CAT).cluster
        rows["six"] = rows[CAT].map(mapping)
        rows["two"] = rows[CAT].map(profiles.loc[profiles.day == day].set_index(CAT).cluster)
        assert rows.request_id.is_unique and not rows.isna().any().any()
        print(day, rows.groupby("six").size().to_dict(), rows[PERSONAL].mean().round(3).to_dict())
        save(rows, OUT / f"context-{day}.parquet")
    save(six[["day", CAT, "cluster"]], OUT / "six.parquet")


if __name__ == "__main__":
    prepare()
