"""Повторные рекомендации из доступных на момент T действий покупателя."""

import pandas as pd

from .data import CUTOFF, GROUP_COLS, HOUR_US, TIME_COL, read_history
from .filters import filter_and_fill
from .metrics import CANDIDATE_TOPK

PAIR = ["user_id", "item_id"]
GROUP = ["user_id", *GROUP_COLS]


def read_actions(users, cutoff=CUTOFF):
    """Для остальных покупателей история в этом эксперименте не нужна."""
    parts = []
    for kind in ("view", "favorite"):
        events = read_history([*PAIR, TIME_COL], kind, end=cutoff)
        selected = events.loc[events["user_id"].isin(users)].copy()
        selected["is_favorite"] = kind == "favorite"
        parts.append(selected)
        del events
    return pd.concat(parts, ignore_index=True)


def build_history(actions, requests, catalog, contacts, cutoff=CUTOFF, half_life_hours=24):
    """Одна строка на пару покупатель–объявление. Сам якорь зависит от запроса."""
    if half_life_hours <= 0:
        raise ValueError("Период полураспада должен быть положительным")
    events = actions.loc[actions[TIME_COL] < cutoff].copy()
    fav = events["is_favorite"]
    # Сохраняются точные времена просмотров и добавлений в избранное по отдельности.
    times = events[TIME_COL].astype("Int64")
    events["view_time"] = times.mask(fav)
    events["favorite_time"] = times.where(fav)
    age = (cutoff - times) / HOUR_US
    weights = fav.map({False: 1, True: 3})
    events["score"] = weights * 2.0 ** (-age / half_life_hours)

    items = events.groupby(PAIR, sort=False, as_index=False).agg(
        views=("view_time", "count"), last_view=("view_time", "max"),
        first_favorite=("favorite_time", "min"), last_favorite=("favorite_time", "max"),
        last_event=(TIME_COL, "max"), decay=("score", "sum"),
    )
    items = items.merge(catalog, on="item_id").merge(requests[GROUP].drop_duplicates(), on=GROUP)
    known = contacts.loc[contacts["message_time"] < cutoff, PAIR].drop_duplicates()
    items = items.merge(known, on=PAIR, how="left", indicator=True)
    return items.loc[items["_merge"] == "left_only"].drop(columns="_merge")


def get_repeats(history, requests, sort_by, topk=CANDIDATE_TOPK):
    """У покупателей с несколькими якорями в группе меняется только исключаемый ID."""
    if sort_by == "views":
        # У объявления может быть избранное без просмотров.
        eligible = history.loc[history["views"] > 0]
        ranked = eligible.sort_values(["views", "last_event", "item_id"], ascending=[False, False, True])
    else:
        eligible = history.dropna(subset=[sort_by])
        ranked = eligible.sort_values([sort_by, "item_id"], ascending=[False, True])
    by_group = ranked.groupby(GROUP, sort=False)["item_id"].agg(list).to_dict()
    result = {}
    cols = ["request_id", "anchor_item_id", *GROUP]
    for q, anchor, user, microcat, region in requests[cols].itertuples(index=False, name=None):
        items = by_group.get((user, microcat, region), ())
        result[q] = filter_and_fill(items, anchor, (), (), topk)
    return result


def compare_sources(targets, baseline, repeats):
    """Разложение целей на четыре части по каждому запросу. Списки не обрезаются повторно."""
    if not targets.keys() == baseline.keys() == repeats.keys():
        raise ValueError("Наборы запросов должны совпадать")
    rows = []
    for q, relevant in targets.items():
        a, b = set(baseline[q]), set(repeats[q])
        hits_a, hits_b = relevant & a, relevant & b
        rows.append((
            q, len(relevant), len(hits_a - hits_b), len(hits_b - hits_a),
            len(hits_a & hits_b), len(relevant - a - b), len(a & b), len(a | b), len(b),
        ))
    return pd.DataFrame(rows, columns=[
        "request_id", "targets", "only_base", "only_repeat", "both", "neither",
        "shared", "pool", "repeat_size",
    ]).set_index("request_id")
