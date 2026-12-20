"""8.2, 8.3 и 8.6. Профили категорий и динамика спроса до отсечения."""
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.cluster.vq import kmeans2
from scipy.cluster.hierarchy import linkage, cut_tree
from scipy.spatial.distance import cdist

from src.data import DAY_US, HOUR_US, TIME_COL, DATA_DIR

ROOT = Path("artifacts/ranking/full")
OUT = Path("artifacts/experiments/profiles")
CAT = "microcat_id"
DAYS = (24, 25, 26, 27)
SHARDS = 32
BEHAVIOR = ["repeat_rate", "multi_day_rate", "view_to_fav", "view_to_msg",
            "fav_to_msg", "quick_msg_share", "mean_wait_hours", "repeat_before_msg"]
TEMP = ["views_1h", "views_6h", "views_3d", "views_7d", "last_view_hours",
        "visitors_24h", "trend_24h"]


def save(df, path):
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def partition():
    # Все события объявления идут в один файл. В памяти только часть лога.
    raw = OUT / "parts"
    if (raw / "done").exists():
        return
    raw.mkdir(parents=True, exist_ok=True)
    file = pq.ParquetFile(DATA_DIR / "history.parquet")
    cols = [CAT, "user_id", "item_id", TIME_COL, "event_type"]
    for i, batch in enumerate(file.iter_batches(1_000_000, columns=cols, use_threads=False)):
        frame = batch.to_pandas().dropna(subset=[CAT, "item_id", "user_id"])
        frame = frame.loc[(frame[TIME_COL] >= -11 * DAY_US) & (frame[TIME_COL] < -DAY_US)].copy()
        frame["event_type"] = frame.event_type.map({"view": 0, "favorite": 1, "first_text_message": 2}).astype("uint8")
        for key in [CAT, "user_id", "item_id"]:
            frame[key] = frame[key].astype("int32")
        for shard, part in frame.groupby(frame.item_id % SHARDS):
            save(part, raw / f"{shard}-{i}.parquet")
        if i % 20 == 0:
            print("Прочитано блоков", i + 1, flush=True)
    (raw / "done").touch()


def features(events, cutoff):
    frame = events.loc[(events[TIME_COL] >= cutoff - 7 * DAY_US) & (events[TIME_COL] < cutoff)]
    views = frame.loc[frame.event_type == 0].copy()
    age = (cutoff - views[TIME_COL]) / HOUR_US
    for hours in (1, 6, 24, 72):
        views[f"h{hours}"] = age <= hours
    views["day"] = views[TIME_COL] // DAY_US
    by_item = views.groupby("item_id", sort=False)
    items = by_item.agg(microcat_id=(CAT, "first"), views_1h=("h1","sum"), views_6h=("h6","sum"),
                        views_24h=("h24","sum"), views_3d=("h72","sum"), views_7d=("user_id","size"),
                        last_view_hours=(TIME_COL,"max"))
    items["last_view_hours"] = (cutoff - items.last_view_hours) / HOUR_US
    items["visitors_24h"] = views.loc[views.h24].groupby("item_id").user_id.nunique().reindex(items.index, fill_value=0)
    items["trend_24h"] = np.log1p(items.views_24h) - np.log1p((items.views_7d - items.views_24h) / 6)
    items["rare"] = items.views_7d < 3
    supply = items.groupby(CAT).agg(rare=("rare","sum"), items=("rare","size"), views=("views_7d","sum"))

    # Одна строка на покупателя и объявление. От первого события до T
    # должно оставаться хотя бы 24 часа, чтобы наблюдать всю конверсию.
    key = [CAT, "user_id", "item_id"]
    pairs = views.groupby(key, sort=False).agg(first=(TIME_COL,"min"), days=("day","nunique"))
    for kind, col in [(1, "fav"), (2, "msg")]:
        times = frame.loc[frame.event_type == kind].groupby(key, sort=False)[TIME_COL].min()
        pairs = pairs.join(times.rename(col), how="outer")
    wait = (pairs.msg - pairs["first"]) / HOUR_US
    mature = pairs["first"] <= cutoff - DAY_US
    saved = pairs.fav <= cutoff - DAY_US
    converted = mature & wait.gt(0) & wait.le(24)
    before = views.join(pairs.msg, on=key)
    repeated = before.loc[before[TIME_COL] < before.msg].groupby(key, sort=False).size().ge(2)
    counts = pd.DataFrame(dict(
        seen=pairs["first"].notna(), multiple=pairs.days.gt(1), mature=mature, saved=saved,
        vtf=mature & (pairs.fav - pairs["first"]).between(1, DAY_US),
        ftm=saved & (pairs.msg - pairs.fav).between(1, DAY_US),
        vtm=converted, quick=converted & wait.le(1), hours=wait.where(converted, 0),
        repeat_msg=converted & repeated.reindex(pairs.index, fill_value=False)
    )).groupby(level=CAT).sum()
    return counts.join(supply, how="outer").fillna(0), items[TEMP].astype("float32").reset_index()


def profile(c):
    return pd.DataFrame(dict(
        repeat_rate=1-c.seen/c.views, multi_day_rate=c.multiple/c.seen,
        view_to_fav=c.vtf/c.mature, view_to_msg=c.vtm/c.mature,
        fav_to_msg=c.ftm/c.saved, quick_msg_share=c.quick/c.vtm,
        mean_wait_hours=c.hours/c.vtm, repeat_before_msg=c.repeat_msg/c.vtm,
        rare_rate=c.rare/c["items"], views_per_item=c.views/c["items"],
        n_conversions=c.vtm, n_items=c["items"]
    )).replace([np.inf, -np.inf], np.nan)


def build():
    partition()
    for i in range(SHARDS):
        if (OUT / f"stats-{i}.parquet").exists():
            continue
        events = pd.read_parquet(sorted((OUT / "parts").glob(f"{i}-*.parquet")), use_threads=False)
        stats = []
        for day in DAYS:
            counts, items = features(events, (day-28)*DAY_US)
            stats.append(counts.assign(day=day).reset_index())
            save(items, OUT / f"time-{day}-{i}.parquet")
        save(pd.concat(stats), OUT / f"stats-{i}.parquet")
        print("Готово частей", i+1, flush=True)
    total = pd.concat([pd.read_parquet(OUT / f"stats-{i}.parquet") for i in range(SHARDS)])
    return profile(total.groupby(["day", CAT]).sum()).reset_index()


def silhouette(x, labels):
    dist = cdist(x, x)
    result = []
    for i, label in enumerate(labels):
        same = labels == label
        if same.sum() == 1:
            result.append(0.)
            continue
        a = dist[i, same].sum() / (same.sum()-1)
        b = min(dist[i, labels == other].mean() for other in np.unique(labels) if other != label)
        result.append((b-a) / max(a, b, 1e-12))
    return np.mean(result)


def cluster(df, *, fixed_k=None, max_k=6):
    # Все параметры подбираются на первом срезе. Дальше только ближайший центр.
    train = df.day.eq(24)
    raw = df[BEHAVIOR]
    filled = raw.fillna(raw[train].median())
    z = ((filled - filled[train].mean()) / filled[train].std().replace(0, 1)).to_numpy()
    x = z[train]
    tree = linkage(x, method="ward")
    results = []
    best = None
    for k in range(2, max_k+1):
        def fit(seed):
            centers, _ = kmeans2(x, k, minit="++", iter=50, seed=seed)
            return cdist(x, centers).min(axis=1).dot(cdist(x, centers).min(axis=1)), centers
        _, centers = min((fit(i) for i in range(20)), key=lambda t: t[0])
        for method, labels in [("KMeans", cdist(x, centers).argmin(axis=1)),
                               ("Ward", cut_tree(tree, n_clusters=k).ravel())]:
            score = silhouette(x, labels)
            sizes = np.bincount(labels, minlength=k)
            results.append((method, k, score, sizes.min()))
            if method != "KMeans":
                continue
            if fixed_k is not None and k != fixed_k:
                continue
            if sizes.min() >= 2 and (best is None or score > best[0]):
                best = score, centers
    if best is None:
        raise ValueError("Нет устойчивого разбиения без одиночных категорий")
    return df.assign(cluster=cdist(z, best[1]).argmin(axis=1)), pd.DataFrame(
        results, columns=["method", "k", "silhouette", "min_size"])


class Extra:
    def __init__(self):
        self.profiles = pd.read_parquet(OUT / "clusters.parquet")
        self.profiles = pd.get_dummies(self.profiles, columns=["cluster"], dtype="float32")
        self.columns = [c for c in self.profiles if c not in ["day", CAT]] + TEMP
        self.day = None

    def __call__(self, day, frame):
        if day != self.day:
            self.time = None
            self.time = pd.read_parquet([OUT / f"time-{day}-{i}.parquet" for i in range(SHARDS)],
                                        use_threads=False).set_index("item_id", verify_integrity=True)
            queries = pd.read_parquet(ROOT / f"day{day}/queries.parquet", columns=["request_id", CAT])
            cats = self.profiles.loc[self.profiles.day.eq(day)].set_index(CAT)
            self.by_request = queries.set_index("request_id").join(cats, on=CAT).drop(columns=[CAT, "day"])
            self.day = day
        rows = frame.join(self.by_request, on="request_id").join(self.time, on="item_id")
        # Если просмотров за неделю нет, давность остаётся неизвестной.
        counts = [c for c in TEMP if c != "last_view_hours"]
        rows[counts] = rows[counts].fillna(0)
        return rows


if __name__ == "__main__":
    profiles, scores = cluster(build())
    save(profiles, OUT / "clusters.parquet")
    save(scores, OUT / "comparison.parquet")
    print(scores)
    print(profiles.groupby(["day", "cluster"]).size())
