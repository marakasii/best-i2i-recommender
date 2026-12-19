"""Метрики для множества релевантных объявлений. Вес каждого запроса одинаков."""

from math import log2

import pandas as pd

TOPK = 10
CANDIDATE_TOPK = 100
DISCOUNTS = [1 / log2(rank + 1) for rank in range(1, TOPK + 1)]


def get_metrics(targets, candidates):
    """Первая десятка — выдача. Вся сотня — результат отбора кандидатов."""
    if not targets:
        raise ValueError("Для пустого множества целей метрики не определены")
    ids = candidates[:CANDIDATE_TOPK]
    if len(set(ids)) != len(ids):
        raise ValueError("Объявления в выдаче должны быть уникальны")

    hits = len(targets.intersection(ids))
    dcg = sum(weight for item, weight in zip(ids, DISCOUNTS) if item in targets)
    ideal = sum(DISCOUNTS[:len(targets)])
    # Даже идеальный ранкер может поднять только найденные цели.
    oracle = sum(DISCOUNTS[:hits]) / ideal
    return {
        "NDCG@10": dcg / ideal,
        "Recall@100": hits / len(targets),
        "Oracle NDCG@10": oracle,
    }


def evaluate(targets, candidates):
    """Одна строка на запрос. Можно объединить порции до расчёта средних."""
    if targets.keys() != candidates.keys():
        raise ValueError("Наборы request_id у целей и выдач не совпадают")
    rows = {q: get_metrics(items, candidates[q]) for q, items in targets.items()}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("request_id")


def summarize(scores):
    """Эффективность считается из средних по срезу, условный NDCG — по попаданиям."""
    result = scores.mean()
    oracle = result["Oracle NDCG@10"]
    result["Ranking Efficiency"] = result["NDCG@10"] / oracle if oracle else float("nan")
    found = scores["Recall@100"] > 0
    result["NDCG@10 | hit@100"] = scores.loc[found, "NDCG@10"].mean()
    return result
