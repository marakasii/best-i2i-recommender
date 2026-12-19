"""Локальный аналог запросов и разметка на следующие сутки."""

import pandas as pd

from .data import ANCHOR_WINDOW, CUTOFF, GROUP_COLS, TARGET_WINDOW, TIME_COL, read_history


def build_validation(views, messages, catalog, cutoff=CUTOFF):
    """Вернуть запросы, отдельный словарь целей и только известные до T контакты."""
    keys = ["user_id", "item_id"]
    in_window = views[TIME_COL].between(cutoff - ANCHOR_WINDOW, cutoff, inclusive="left")
    # Как в requests.parquet, одна строка на пару и время последнего просмотра.
    anchors = (
        views.loc[in_window]
        .groupby(keys, sort=False, as_index=False)[TIME_COL].max()
        .merge(catalog, on="item_id")
        .rename(columns={"item_id": "anchor_item_id", TIME_COL: "anchor_time"})
        .sort_values(["anchor_time", "user_id", "anchor_item_id"])
        .reset_index(drop=True)
    )
    anchors.insert(0, "request_id", anchors.index)

    # Первое сообщение определяется по всему логу до конца окна разметки.
    # Повторный контакт из будущего не должен стать целью, если уже писали до T.
    first = (
        messages.groupby(keys, sort=False, as_index=False)[TIME_COL].min()
        .rename(columns={TIME_COL: "message_time"})
    )
    past = first.loc[first["message_time"] < cutoff].copy()
    future = first["message_time"].between(cutoff, cutoff + TARGET_WINDOW, inclusive="left")
    targets_by_group = (
        first.loc[future].merge(catalog, on="item_id")
        .groupby(["user_id", *GROUP_COLS], sort=False)["item_id"].agg(frozenset)
        .to_dict()
    )

    # Для двух якорей в одной группе список будущих контактов общий.
    # У каждого запроса из него вычитается свой якорь.
    targets = {}
    cols = ["request_id", "user_id", "anchor_item_id", *GROUP_COLS]
    for q, user, anchor, microcat, region in anchors[cols].itertuples(index=False, name=None):
        items = targets_by_group.get((user, microcat, region))
        if items:
            relevant = items - {anchor}
            if relevant:
                targets[q] = relevant

    # При пустом R обе метрики из условия имеют нулевой знаменатель.
    requests = anchors.loc[anchors["request_id"].isin(targets)].reset_index(drop=True)
    if requests.empty:
        raise ValueError("Нет запросов с допустимой целью в следующие 24 часа")
    return requests, targets, past


def load_validation(catalog, cutoff=CUTOFF):
    columns = ["user_id", "item_id", TIME_COL]
    views = read_history(columns, "view", start=cutoff - ANCHOR_WINDOW, end=cutoff)
    messages = read_history(columns, "first_text_message", end=cutoff + TARGET_WINDOW)
    return build_validation(views, messages, catalog, cutoff)
