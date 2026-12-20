"""Сравнение фильтров Co-visitation на полных списках соседей."""

from .covisitation_model import (
    ANCHOR, PAIR, SIGNALS, count_pairs, pair_batches, rank_neighbours, score_pairs,
)
from .filters import filter_and_fill
from .metrics import CANDIDATE_TOPK


def filtered_lists(ids, anchor, blocked, seen, base, topk=CANDIDATE_TOPK):
    """Рейтинг один. Для каждого фильтра проходим его до своей сотни."""
    return {
        "Обычный": filter_and_fill(ids, anchor, blocked, (), topk),
        "Novel": filter_and_fill(ids, anchor, blocked | seen, (), topk),
        "Complement": filter_and_fill(ids, anchor, blocked | set(base), (), topk),
    }


def compare_filters(sequences, ranges, requests, contacts, seen_by_user, base,
                    minutes, method, decay=0.8):
    """Выдачи без разметки. Для mixed дополнительно возвращается число покупателей на связь."""
    if not 0 < minutes <= ranges.attrs["window_minutes"]:
        raise ValueError("Окно должно помещаться в границы anchor_ranges")
    queries = {}
    for q, user, anchor in requests[["request_id", "user_id", ANCHOR]].itertuples(index=False, name=None):
        queries.setdefault(anchor, []).append((q, user))

    modes = ("Обычный", "Novel", "Complement")
    names = (*SIGNALS, "mixed")
    results = {mode: {name: {} for name in names} for mode in modes}
    support = {mode: {} for mode in modes}
    min_two = {mode: {} for mode in modes}
    for pairs in pair_batches(sequences, ranges):
        counts = count_pairs(pairs, minutes)
        if counts.empty:
            continue
        scores = score_pairs(counts, method, decay)
        for name in names:
            neighbours = rank_neighbours(scores, name)
            if name == "mixed":
                # В counts одна строка на (A, B, покупатель), даже при нескольких типах действий.
                sizes = counts.groupby(PAIR, sort=False).size().rename("buyers").reset_index()
                by_anchor = sizes.groupby(ANCHOR, sort=False)
            for anchor, ids in neighbours.items():
                if name == "mixed":
                    group = by_anchor.get_group(anchor)
                    buyers = dict(zip(group["item_id"], group["buyers"]))
                    confirmed = [i for i in ids if buyers[i] >= 2]
                for q, user in queries.get(anchor, ()):
                    lists = filtered_lists(ids, anchor, contacts.get(user, set()),
                                           seen_by_user.get(user, set()), base[q])
                    for mode, items in lists.items():
                        results[mode][name][q] = items
                    if name == "mixed":
                        # Повторный отбор со всей глубины. Порог до выбора топ-100.
                        strict = filtered_lists(confirmed, anchor, contacts.get(user, set()),
                                                seen_by_user.get(user, set()), base[q])
                        for mode in modes:
                            support[mode][q] = [buyers[i] for i in lists[mode]]
                            min_two[mode][q] = strict[mode]

    # Якоря без соседей остаются в знаменателе всех метрик.
    for q in requests["request_id"]:
        for mode in modes:
            min_two[mode].setdefault(q, [])
            support[mode].setdefault(q, [])
            for name in names:
                results[mode][name].setdefault(q, [])
    return results, support, min_two
