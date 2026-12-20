"""Признаки среза. История каждого дня заканчивается до его отсечения."""
import numpy as np
import pandas as pd

from src.data import ANCHOR_WINDOW, DATA_DIR, DAY_US, GROUP_COLS, HOUR_US, TIME_COL as T

KEY = ["user_id", *GROUP_COLS]
PAIR = [*KEY, "item_id"]
SESSION = ["recent_5", "recent_10", "recent_20", "alternatives_after",
           "switched_back", "last_run", "sequence_share"]
GRAPH = ["transition_buyers", "transition_rate", "transition_lift",
         "recent_transition_max", "recent_transition_sum"]


def recent_views(events, queries, cutoff):
    """Пять последних разных объявлений группы, кроме текущего якоря."""
    mask = events[T].between(cutoff-DAY_US, cutoff, inclusive="left") & events.kind.eq(1)
    views = events[mask].sort_values(T, ascending=False).drop_duplicates(PAIR)
    anchors = queries.set_index(KEY, verify_integrity=True).anchor_item_id
    views = views[views.item_id.ne(views.join(anchors, on=KEY).anchor_item_id)].copy()
    views["pos"] = views.groupby(KEY).cumcount()
    return views[views.pos.lt(5)].pivot(index=KEY, columns="pos", values="item_id")


def sequence_graph_features(rows, queries, table, graph, recent):
    ctx = queries.loc[rows.request_id].reset_index(drop=True)
    keys = pd.MultiIndex.from_frame(ctx[KEY].assign(item_id=rows.item_id))
    sequence = table.reindex(keys).reset_index(drop=True)
    signals = graph_features(rows, ctx, graph, recent)
    return pd.concat([sequence, signals], axis=1)


def session_features(events, cutoff):
    recent = events[events[T].between(cutoff-DAY_US, cutoff, inclusive="left")].sort_values(
        [*KEY,T,"item_id","kind"])
    groups = recent.groupby(KEY, sort=False)
    recent["session"] = (groups[T].diff().ge(HOUR_US/2) | groups.cumcount().eq(0)).cumsum()
    recent = recent[recent.session.eq(groups.session.transform("max"))].copy()
    g = recent.groupby("session", sort=False)
    rank = g.cumcount(ascending=False)
    for k in (5,10,20):
        recent[f"recent_{k}"] = rank.lt(k)
    switched = recent.item_id.ne(g.item_id.shift())
    recent["run"] = switched.cumsum()
    recent["last_run"] = recent.groupby("run", sort=False).item_id.transform("size")
    p = recent.groupby(PAIR, sort=False)
    for col in ("recent_5","recent_10","recent_20"):
        recent[col] = p[col].transform("sum")
    recent["switched_back"] = p.run.transform("nunique") - 1
    recent["sequence_share"] = p.item_id.transform("size") / g.item_id.transform("size")
    last = recent.drop_duplicates(PAIR, keep="last").copy()
    last["alternatives_after"] = last.groupby("session", sort=False).cumcount(ascending=False)
    return last.set_index(PAIR)[SESSION].astype("float32")


def transitions(cutoff):
    events = pd.read_parquet(
        DATA_DIR/"history.parquet", columns=[*PAIR,T,"event_type"],
        filters=[(T,">=",cutoff-7*DAY_US), (T,"<",cutoff),
                 ("event_type","in",["view","first_text_message"])])
    events = events.dropna(subset=PAIR+[T]).sort_values([*KEY,T,"item_id","event_type"])
    group = events.groupby(KEY, sort=False).ngroup().to_numpy()
    item = events.item_id.to_numpy()
    times = events[T].to_numpy()
    user = events.user_id.to_numpy()
    view = events.event_type.eq("view").to_numpy()
    targets = np.flatnonzero(~view)
    # Ограничиваем поиск 20 предыдущими событиями и шестью часами.
    edges = []
    for offset in range(1,21):
        dst = targets[targets >= offset]
        src = dst-offset
        keep = (group[src]==group[dst]) & view[src] & (item[src]!=item[dst])
        keep &= (times[src]<times[dst]) & (times[dst]-times[src]<=6*HOUR_US)
        edges.append(pd.DataFrame({"anchor":item[src[keep]], "item_id":item[dst[keep]],
                                   "user_id":user[dst[keep]]}))
    pairs = pd.concat(edges, ignore_index=True).drop_duplicates()
    counts = pairs.groupby(["anchor","item_id"]).size()
    audience = events.loc[view].groupby("item_id").user_id.nunique()
    contacts = events.loc[~view].groupby("item_id").user_id.nunique()
    return counts[counts>=2], audience, contacts


def graph_features(rows, ctx, graph, recent):
    counts, audience, contacts = graph
    def lookup(anchors):
        idx = pd.MultiIndex.from_arrays([anchors, rows.item_id])
        return counts.reindex(idx, fill_value=0).to_numpy(dtype="float32")

    anchor = ctx.anchor_item_id
    count = lookup(anchor)
    rate = count / (anchor.map(audience).fillna(0).to_numpy()+10)
    lift = rate / (rows.item_id.map(contacts).fillna(0).to_numpy()+1)
    weights = []
    for pos in recent.columns:
        prev = pd.MultiIndex.from_frame(ctx[KEY]).map(recent[pos])
        weights.append(lookup(prev) / (pos+1))
    agg = np.asarray(weights) if weights else np.zeros((1,len(rows)))
    return pd.DataFrame(dict(zip(GRAPH,[count,rate,lift,agg.max(axis=0),agg.sum(axis=0)])),
                        dtype="float32")
