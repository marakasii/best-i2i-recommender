"""Диагностика кандидатов для одного запроса без ограничения общей длины."""

from itertools import chain

from .metrics import CANDIDATE_TOPK, DISCOUNTS, get_metrics


def pool_metrics(items, targets):
    """items — объединение без дублей. Порядок внутри него не важен."""
    hits = len(targets.intersection(items))
    # В идеальной десятке все найденные цели стоят первыми.
    oracle = sum(DISCOUNTS[:hits]) / sum(DISCOUNTS[:len(targets)])
    return {"size": len(items), "hits": hits, "recall": hits / len(targets), "oracle": oracle}


def analyze_query(lists, targets):
    """В первых трёх списках порядок соответствует добору из 3.4."""
    if not targets:
        raise ValueError("Для оценки нужен хотя бы один таргет")
    old = dict.fromkeys(chain.from_iterable(lists[:3]))
    top = list(old)[:CANDIDATE_TOPK]
    full = set(old).union(*lists[3:])
    stats = [pool_metrics(items, targets) for items in (top, old, full)]
    stats[0]["ndcg"] = get_metrics(targets, top)["NDCG@10"]

    # Для каждого ID хранится номер единственного источника или -1 при пересечении.
    owner = {}
    for i, ids in enumerate(lists):
        if len(ids) > CANDIDATE_TOPK or len(set(ids)) != len(ids):
            raise ValueError("В списке источника должно быть до 100 разных ID")
        for item in ids:
            owner[item] = -1 if item in owner else i

    unique = [set() for _ in lists]
    for item, i in owner.items():
        if i >= 0:
            unique[i].add(item)
    contributions = []
    for ids, exclusive in zip(lists, unique):
        hits = len(targets.intersection(exclusive))
        contributions.append({
            "rows": len(ids), "unique": len(exclusive), "unique_hits": hits,
            "lost_recall": hits / len(targets), "last_hit": hits == stats[-1]["hits"] > 0,
        })
    return stats, contributions
