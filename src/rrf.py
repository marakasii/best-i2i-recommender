"""Объединение трёх уже отфильтрованных списков по позициям."""

from math import isfinite

from .metrics import CANDIDATE_TOPK


def reciprocal_ranks(k, weight, size=CANDIDATE_TOPK):
    if k < 0 or not isfinite(k) or weight <= 0 or not isfinite(weight):
        raise ValueError("Нужны конечные k >= 0 и вес > 0")
    return [weight / (k + rank) for rank in range(1, size + 1)]


def fuse_one(lists, points, history_first=False, topk=CANDIDATE_TOPK):
    """В каждом источнике ID уникальны. При равенстве баллов важен порядок появления."""
    prefix = lists[0][:topk] if history_first else []
    if len(prefix) == topk:
        return prefix
    scores = {}
    for ids, values in zip(lists, points, strict=True):
        if len(ids) > len(values):
            raise ValueError("Для списка не хватает весов позиций")
        for item, value in zip(ids, values):
            scores[item] = scores.get(item, 0.0) + value

    # Позиции соседей считаются в исходных списках, до исключения истории.
    for item in prefix:
        del scores[item]
    ranked = sorted(scores, key=scores.get, reverse=True)
    return prefix + ranked[:topk - len(prefix)]


def fuse(sources, k, weights=(1, 1, 1), history_first=False):
    """Источники и веса идут в порядке DecayHistory, CoVis, Item2Vec."""
    history, covis, item2vec = sources
    if not history.keys() == covis.keys() == item2vec.keys():
        raise ValueError("Наборы запросов должны совпадать")
    # Баллы всех ста позиций одинаковы для каждого запроса.
    points = [reciprocal_ranks(k, weight) for weight in weights]
    return {
        q: fuse_one((history[q], covis[q], item2vec[q]), points, history_first)
        for q in history
    }
