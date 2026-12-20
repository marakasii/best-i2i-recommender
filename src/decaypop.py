"""Популярность для самостоятельной выдачи и добора к Item2Vec."""

import pandas as pd

from .data import CUTOFF, DAY_US, GROUP_COLS, TIME_COL, read_history
from .filters import filter_and_fill

EVENT_WEIGHTS = {"view": 1, "favorite": 3, "first_text_message": 5}


def get_item_scores(cutoff=CUTOFF, weights=EVENT_WEIGHTS, half_life_days=7):
    scores = []
    for event_type, weight in weights.items():
        events = read_history(["item_id", TIME_COL], event_type, end=cutoff)
        age_days = (cutoff - events[TIME_COL]) / DAY_US
        events["score"] = weight * 2.0 ** (-age_days / half_life_days)
        scores.append(events.groupby("item_id", sort=False)["score"].sum())
        del events, age_days

    # У одного объявления могут быть баллы сразу за несколько типов событий.
    return pd.concat(scores).groupby(level=0, sort=False).sum().reset_index()


def get_top_by_group(catalog, requests, item_scores):
    groups = requests[GROUP_COLS].drop_duplicates()
    ranked = catalog.merge(groups, on=GROUP_COLS).merge(item_scores, on="item_id", how="left")
    ranked["score"] = ranked["score"].fillna(0.0)
    return (
        ranked.sort_values(["score", "item_id"], ascending=[False, True])
        .groupby(GROUP_COLS, sort=False)["item_id"].agg(list).to_dict()
    )


def get_candidates_decaypop(requests, top_pop_by_group, contacts_by_user, topk=100):
    results = {}
    cols = ["request_id", "user_id", "anchor_item_id", *GROUP_COLS]
    for q, user, anchor, microcat, region in requests[cols].itertuples(index=False, name=None):
        popular = top_pop_by_group.get((microcat, region), [])
        results[q] = filter_and_fill(popular, anchor, contacts_by_user.get(user, ()), (), topk)
    return results
