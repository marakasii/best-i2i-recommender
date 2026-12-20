"""Матрицы Co-visitation для тех якорей, по которым нужны рекомендации."""

import numpy as np
import pandas as pd

from .covisitation import MINUTE
from .data import CUTOFF, GROUP_COLS, TIME_COL
from .filters import filter_and_fill
from .metrics import CANDIDATE_TOPK

ANCHOR = "anchor_item_id"
PAIR = [ANCHOR, "item_id"]
METHODS = ("unique", "raw", "log", "geometric")
SIGNALS = ("both", "forward", "favorite", "message")


def prepare_sequences(events, catalog, anchors, cutoff=CUTOFF, buckets=16):
    """Оставить цепочки покупатель–группа, в которых был просмотр нужного якоря."""
    # Одинаковый номер получают объявления с одной микрокатегорией и регионом.
    groups = catalog.groupby(GROUP_COLS, sort=False).ngroup().astype("int32")
    index = pd.Index(catalog["item_id"])
    if not index.is_unique:
        raise ValueError("У каждого объявления должна быть одна группа")
    is_anchor = index.isin(anchors)
    group_ids = groups.to_numpy()
    parts = []
    bucket = events["user_id"] % buckets
    for b in range(buckets):
        batch = events.loc[bucket == b]
        positions = index.get_indexer(batch["item_id"])
        keep = (positions >= 0) & (batch[TIME_COL].to_numpy() < cutoff)
        positions = positions[keep]
        batch = batch.loc[keep].copy()
        batch["group"] = group_ids[positions]
        batch["is_anchor"] = is_anchor[positions] & (batch["kind"] == 0)
        has_anchor = batch.groupby(["user_id", "group"], sort=False)["is_anchor"].transform("any")
        parts.append(batch.loc[has_anchor].sort_values(["user_id", "group", TIME_COL]))
    return pd.concat(parts, ignore_index=True)


def anchor_ranges(sequences, minutes):
    """Для каждого просмотра A найти границы [start, stop) в своей цепочке."""
    time = sequences[TIME_COL].to_numpy()
    user = sequences["user_id"].to_numpy()
    group = sequences["group"].to_numpy()
    new_chain = (user[1:] != user[:-1]) | (group[1:] != group[:-1])
    window = minutes * MINUTE
    # Внутри цепочек сохраняются реальные паузы. Между цепочками пауза больше окна.
    gaps = np.diff(time, prepend=0)
    gaps[np.flatnonzero(new_chain) + 1] = window + 1
    clock = gaps.cumsum()
    rows = np.flatnonzero(sequences["is_anchor"])
    ranges = pd.DataFrame({
        ANCHOR: sequences["item_id"].to_numpy()[rows], "row": rows,
        "start": np.searchsorted(clock, clock[rows] - window, side="left"),
        "stop": np.searchsorted(clock, clock[rows] + window, side="right"),
    })
    ranges.attrs["window_minutes"] = minutes
    return ranges


def pair_batches(sequences, ranges, max_pairs=1_000_000):
    """Все пары одного якоря обрабатываются вместе, включая повторы каждого покупателя."""
    # Оцениваем размер по числу событий в окнах, до раскрытия пар A–B.
    sizes = (ranges["stop"] - ranges["start"]).groupby(ranges[ANCHOR]).sum()
    batches = (sizes.cumsum() - sizes) // max_pairs
    item = sequences["item_id"].to_numpy()
    time = sequences[TIME_COL].to_numpy()
    buyer = sequences["user_id"].to_numpy()
    kind = sequences["kind"].to_numpy()
    for _, block in ranges.groupby(ranges[ANCHOR].map(batches), sort=False):
        lengths = (block["stop"] - block["start"]).to_numpy()
        # [start, stop) = [2, 5) даёт три пары с позициями 2, 3, 4.
        a = np.repeat(block["row"].to_numpy(), lengths)
        offsets = block["start"].to_numpy() - (lengths.cumsum() - lengths)
        b = np.repeat(offsets, lengths) + np.arange(len(a))
        # До A и одновременно с ним интересны только симметричные просмотры.
        keep = (item[a] != item[b]) & ((kind[b] == 0) | (time[b] > time[a]))
        a, b = a[keep], b[keep]
        yield pd.DataFrame({
            ANCHOR: item[a], "item_id": item[b], "user_id": buyer[a],
            "kind": kind[b], "delta": time[b] - time[a],
        })


def count_pairs(pairs, minutes):
    """Одна строка на A, B и покупателя. В столбцах число подходящих пар событий."""
    inside = pairs.loc[pairs["delta"].abs() <= minutes * MINUTE]
    later = inside["delta"] > 0
    views = inside["kind"] == 0
    keys = [*PAIR, "user_id"]
    flags = inside[keys].assign(
        both=views,
        forward=views & later,
        favorite=(inside["kind"] == 1) & later,
        message=(inside["kind"] == 2) & later,
    )
    return flags.groupby(keys, sort=False, as_index=False).sum()


def repeat_weight(counts, method, decay=0.8):
    """Вклад одного покупателя в одну связь. При одном подтверждении вес всегда 1."""
    counts = np.asarray(counts, dtype=float)
    if method == "unique":
        return (counts > 0).astype(float)
    if method == "raw":
        return counts
    if method == "log":
        return np.log2(1.0 + counts)
    if method == "geometric":
        if not 0 < decay < 1:
            raise ValueError("Коэффициент затухания должен лежать между 0 и 1")
        return (1 - decay ** counts) / (1 - decay)
    raise ValueError(f"Неизвестный способ учёта повторов: {method}")



def score_pairs(counts, method=None, decay=0.8):
    """Без method сравниваем способы учёта повторов. С method сравниваем типы пар."""
    scores = counts[PAIR].copy()
    if method is None:
        for rule in METHODS:
            scores[rule] = repeat_weight(counts["both"], rule, decay)
    else:
        for signal in SIGNALS:
            scores[signal] = repeat_weight(counts[signal], method, decay)

    # Сначала ослабляем повторы одного покупателя, только потом складываем по людям.
    scores = scores.groupby(PAIR, sort=False, as_index=False).sum()
    if method is not None:
        scores["mixed"] = scores["both"] + 3 * scores["favorite"] + 5 * scores["message"]
    return scores


def rank_neighbours(scores, column):
    """Рейтинги по якорям. Фильтры покупателя и ограничение длины применяются позже."""
    positive = scores.loc[scores[column] > 0, [*PAIR, column]]
    # При равенстве с точностью до 10 знаков первым идёт меньший ID.
    positive[column] = positive[column].round(10)
    ranked = positive.sort_values([column, "item_id"], ascending=[False, True])
    return ranked.groupby(ANCHOR, sort=False)["item_id"].agg(list).to_dict()


def generate_candidates(
    sequences, ranges, requests, contacts, minutes, method=None, decay=0.8, topk=CANDIDATE_TOPK,
):
    """Сравниваемые варианты используют одни и те же события и запросы, без добора."""
    if not 0 < minutes <= ranges.attrs["window_minutes"]:
        raise ValueError("Окно должно быть положительным и не больше окна anchor_ranges")
    queries = {}
    for q, user, anchor in requests[["request_id", "user_id", ANCHOR]].itertuples(index=False, name=None):
        queries.setdefault(anchor, []).append((q, user))

    columns = METHODS if method is None else (*SIGNALS, "mixed")
    results = {name: {q: [] for q in requests["request_id"]} for name in columns}
    for pairs in pair_batches(sequences, ranges):
        counts = count_pairs(pairs, minutes)
        if counts.empty:
            continue
        scores = score_pairs(counts, method, decay)
        for name in columns:
            neighbours = rank_neighbours(scores, name)
            for anchor, ids in neighbours.items():
                for q, user in queries.get(anchor, ()):
                    results[name][q] = filter_and_fill(ids, anchor, contacts.get(user, ()), (), topk)
    return results
