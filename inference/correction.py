"""Поправка QuerySoftMax к оценкам первой сотни. Обучение и выдача используют одни признаки."""
import numpy as np
import pandas as pd
from catboost import CatBoostRanker

from src.data import DAY_US, HOUR_US, TIME_COL as T
from .data import OUT
from . import sequence_graph as sg

SESSION = ["session_views","session_favs","session_share","session_after","contacts_after",
           "last_action","last_gap_min","active_min","other_contacts","returned",
           "anchor_delta_min","anchor_in_session","touches_day","before_contact","local_session_share"]
PAIR = ["user_id","item_id"]


def sessions(events, cutoff):
    # Сообщения тоже участвуют в определении границы сессии.
    e = events[events[T].between(cutoff-DAY_US,cutoff,inclusive="left")].copy()
    e = e.sort_values(["user_id","microcat_id",T,"item_id","kind"])
    g = e.groupby(["user_id","microcat_id"],sort=False)
    gap = g[T].diff()
    e["sid"] = (gap.isna() | gap.ge(HOUR_US/2)).cumsum()
    e["touches_day"] = e.groupby(PAIR,sort=False)[T].transform("size")
    e = e[e.sid==g.sid.transform("max")].copy()
    e["view"] = e.kind.eq(1)
    e["fav"] = e.kind.eq(2)
    e["msg"] = e.kind.eq(3)
    g = e.groupby("sid",sort=False)
    e["last_gap_min"] = (cutoff-g[T].transform("max"))*60/HOUR_US
    e["active_min"] = (g[T].transform("max")-g[T].transform("min"))*60/HOUR_US
    e["other_contacts"] = g.msg.transform("sum")
    e["contacts_after"] = e.other_contacts-g.msg.cumsum()
    e["session_after"] = g.cumcount(ascending=False)
    e["actions"] = g[T].transform("size")
    e["before_contact"] = (g[T].shift(-1)-e[T]).where(g.msg.shift(-1).eq(True))*60/HOUR_US
    e["session_start"] = g[T].transform("min")
    p = e.groupby(PAIR,sort=False)
    e["session_views"] = p.view.transform("sum")
    e["session_favs"] = p.fav.transform("sum")
    e["session_share"] = p[T].transform("size")/e.actions
    e["returned"] = (e.touches_day>p[T].transform("size")).astype(int)
    e["last_action"] = e.kind
    cols = [c for c in SESSION if not c.startswith("anchor_") and c!="local_session_share"]
    return e.drop_duplicates(PAIR,keep="last").set_index(PAIR)[cols+[T,"session_start"]]


def add_session(rows,q,session):
    # Время T общее для всех запросов. Просмотры после якоря, но до T доступны.
    ctx = q.loc[rows.request_id]
    keys = pd.MultiIndex.from_arrays([ctx.user_id,rows.item_id],names=PAIR)
    s = session.reindex(keys).reset_index(drop=True)
    anchor = ctx.anchor_time.to_numpy()
    s["anchor_delta_min"] = (s[T]-anchor)*60/HOUR_US
    s["anchor_in_session"] = (anchor>=s.session_start).astype(int)
    s["local_session_share"] = rows.same_location.to_numpy()*s.session_share
    return s[SESSION].astype("float32")


GAPS = ["gap_last", "gap_max", "gap_mean", "gap_sum", "gap_vs_user",
        "gap_rank", "gap_long", "gap_quick", "last_open", "item_returns",
        "last_hour_views", "last_day_views", "recent_ratio", "return_gap"]


def intervals(events, cutoff):
    # Берём следующее событие по всему покупателю, включая другие категории.
    # При совпадении времён невозможно установить порядок, такой интервал пропускаем.
    f = events.loc[events[T].between(cutoff-7*DAY_US,cutoff,inclusive="left")].copy()
    f = f.sort_values(["user_id",T,"item_id","kind"])
    g = f.groupby("user_id",sort=False)
    gap = (g[T].shift(-1)-f[T])/1e6
    f["last_open"] = gap.isna() & ~f.duplicated(["user_id",T],keep=False)
    f["gap_last"] = gap.where(gap.between(1,600) & ~f.duplicated(["user_id",T],keep=False))
    f = f[f.kind.eq(1)].copy()
    f["gap_long"] = f.gap_last.ge(30)
    f["gap_quick"] = f.gap_last.le(3)
    f["last_hour_views"] = f[T].ge(cutoff-DAY_US/24)
    f["last_day_views"] = f[T].ge(cutoff-DAY_US)
    f["return_gap"] = f.groupby(PAIR)[T].diff()/1e6
    f["item_returns"] = f.return_gap.gt(1800)
    by_pair = f.groupby(PAIR,sort=False)
    p = by_pair.agg(gap_max=("gap_last","max"),gap_mean=("gap_last","mean"),
                    gap_sum=("gap_last","sum"),gap_long=("gap_long","sum"),
                    gap_quick=("gap_quick","sum"),last_open=("last_open","max"),
                    item_returns=("item_returns","sum"),last_hour_views=("last_hour_views","sum"),
                    last_day_views=("last_day_views","sum"))
    last = f.drop_duplicates(PAIR,keep="last").set_index(PAIR)
    p["gap_last"] = last.gap_last
    p["return_gap"] = last.return_gap
    p["recent_ratio"] = p.last_day_views / by_pair.size()
    p["gap_vs_user"] = p.gap_mean / p.groupby(level=0).gap_mean.transform("median")
    p["gap_rank"] = p.groupby(level=0).gap_max.rank(pct=True)
    return p[GAPS].astype("float32")


CONTEXT = ["rank_history", "user_item_views", "user_item_favorites",
                       "hours_since_last_views", "history_score", "same_location"]
COLS = SESSION + GAPS + CONTEXT


def adjusted(score, start, delta, scale):
    sizes = np.diff(np.r_[start, len(score)])
    centered = score - np.repeat(np.add.reduceat(score, start) / sizes, sizes)
    std = np.sqrt(np.add.reduceat(centered**2, start) / sizes)
    return centered / np.repeat(np.where(std > 0, std, 1.), sizes) + scale * delta


class Correction:
    graph = None

    def __init__(self, path, scale):
        self.model = CatBoostRanker().load_model(str(path))
        names = self.model.feature_names_
        if names == COLS + sg.SESSION + sg.GRAPH:
            self.graph = sg.transitions(0)
        elif names != COLS:
            raise ValueError("Неизвестный набор признаков поправки")
        if not np.isfinite(scale):
            raise ValueError("Проверь признаки и коэффициент поправки")
        self.scale = scale
        self.shard = None

    def load(self, shard, q):
        self.q = q.set_index("request_id")
        if shard == self.shard:
            return
        paths = sorted((OUT/"parts").glob(f"user-{shard}-*.parquet"))
        if not paths:
            raise FileNotFoundError("Нет истории покупателя. Выполни prepare_inference.py")
        events = pd.read_parquet(paths, columns=PAIR+["kind", "microcat_id", "region_id", T], use_threads=False)
        self.session = sessions(events, 0)
        self.gaps = intervals(events, 0)
        if self.graph is not None:
            # На одном шарде может быть несколько батчей. Берём якоря всего шарда.
            requests = pd.read_parquet(OUT/"requests.parquet", columns=sg.KEY+["anchor_item_id"])
            from .data import USER_PARTS
            requests = requests[requests.user_id.mod(USER_PARTS).eq(shard)]
            self.sequence = sg.session_features(events, 0)
            self.recent = sg.recent_views(events, requests, 0)
        self.shard = shard

    def rerank(self, rows, score):
        # При равенстве оценок сохраняется исходный порядок объединения источников.
        order = rows[["request_id"]].reset_index(drop=True).assign(score=score)
        order = order.sort_values(["request_id", "score"], ascending=[True, False])
        idx = order.groupby("request_id", sort=False).head(100).index.to_numpy()
        top = rows.iloc[idx].reset_index(drop=True)
        s = add_session(top, self.q, self.session)
        keys = pd.MultiIndex.from_arrays([top.request_id.map(self.q.user_id), top.item_id], names=PAIR)
        gaps = self.gaps.reindex(keys).reset_index(drop=True)
        x = pd.concat([s, gaps, top[CONTEXT]], axis=1)
        if self.graph is not None:
            features = sg.sequence_graph_features(top, self.q, self.sequence, self.graph, self.recent)
            x = pd.concat([x, features], axis=1)
        delta = self.model.predict(x, thread_count=2)
        start = np.flatnonzero(~top.request_id.duplicated())
        result = adjusted(np.asarray(score, dtype="float64")[idx], start, delta, self.scale)
        if not np.isfinite(result).all():
            raise ValueError("Некорректная поправка")
        return top, result
