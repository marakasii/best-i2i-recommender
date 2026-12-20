"""Та же схема поиска и добора, что в item2vec.ipynb, для разных типов соседей."""

from bisect import bisect_left

import faiss
import numpy as np
import pandas as pd

from .data import CUTOFF, GROUP_COLS, TIME_COL
from .filters import filter_and_fill
from .metrics import CANDIDATE_TOPK

N_LAST = 5
HALF_LIFE = N_LAST / 2
HISTORY_COLS = ["user_id", *GROUP_COLS]
NEIGHBOUR_TOPK = 2 * CANDIDATE_TOPK
SEARCH_BATCH_SIZE = 2_048



def get_similar_items(
    item_ids: np.ndarray,
    item_embeddings: np.ndarray,
    anchor_ids: np.ndarray,
    anchor_embeddings: np.ndarray,
    topk: int = NEIGHBOUR_TOPK,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    if len(item_ids) == 0:
        return {}

    # Один индекс на всю группу за вызов. Порядок векторов совпадает с item_ids.
    index = faiss.IndexFlatIP(item_embeddings.shape[1])
    index.add(item_embeddings)
    # Один сосед в запасе на случай, если среди результатов будет сам якорь.
    search_k = min(topk + 1, len(item_ids))
    similar_items = {}

    for start in range(0, len(anchor_ids), SEARCH_BATCH_SIZE):
        anchor_batch = anchor_ids[start : start + SEARCH_BATCH_SIZE]
        # search возвращает строку на якорь. Позиции уже упорядочены по оценкам.
        scores, positions = index.search(
            anchor_embeddings[start : start + SEARCH_BATCH_SIZE], search_k
        )

        # item_ids[positions] переводит позиции в ID, а zip связывает строку с якорем.
        for anchor_id, ids, similarities in zip(anchor_batch, item_ids[positions], scores):
            # Одна маска убирает сам якорь и его оценку из обоих массивов.
            keep = ids != anchor_id
            similar_items[int(anchor_id)] = (ids[keep][:topk], similarities[keep][:topk])

    return similar_items


def recent_items(events, cutoff, anchor_id, n_last=N_LAST):
    # Для [(90, 40), (100, 50)] и границы T = 100 получится end = 1. Поиск начнётся с 40.
    end = bisect_left(events, (cutoff,))
    recent = []
    for i in range(end - 1, -1, -1):
        item_id = events[i][1]
        if item_id == anchor_id or item_id in recent:
            continue
        recent.append(item_id)
        if len(recent) == n_last:
            break
    return recent


def score_with_history(anchor_id, recent, neighbours):
    scores = {}
    if anchor_id in neighbours:
        ids, similarities = neighbours[anchor_id]
        scores = dict(zip(ids.tolist(), similarities.tolist()))

    # r = 0 у самого свежего объявления. После деления сумма весов равна 1.
    weights = [2 ** (-r / HALF_LIFE) for r in range(len(recent))]
    total_weight = sum(weights)
    for item_id, weight in zip(recent, weights):
        weight /= total_weight
        ids, similarities = neighbours[item_id]
        for candidate, similarity in zip(ids.tolist(), similarities.tolist()):
            scores[candidate] = scores.get(candidate, 0.0) + similarity * weight

    return scores

ALPHAS = [0, 0.2, 0.35, 0.5, 0.65, 0.8, 1]


def normalize_scores(values):
    scale = np.abs(values).max(initial=0.0)
    return values / scale if scale else values


def blend_candidates(history_scores, pop_scores, alphas, topk=CANDIDATE_TOPK):
    # ID уже уникальны. В обоих массивах на одной позиции стоит оценка одного и того же ID.
    ids = list(history_scores)
    history = normalize_scores(np.array(list(history_scores.values()), dtype=float))
    popularity = normalize_scores(np.array([pop_scores.get(i, 0.0) for i in history_scores]))

    results = {}
    for alpha in alphas:
        scores = alpha * history + (1 - alpha) * popularity
        # При равенстве сохраняется порядок из пула, где первыми идут ID из DecayPop.
        order = np.argsort(-scores, kind="stable")[:topk]
        results[alpha] = [ids[i] for i in order.tolist()]
    return results


def embedding_rows(items, model, suffix):
    """ID остаётся числом. От типа события зависит только строка в матрице."""
    rows = items.copy()
    rows["embedding_row"] = [model.key_to_index.get(str(i) + suffix, -1) for i in rows.item_id]
    return rows.loc[rows.embedding_row >= 0]


def prepare_sources(requests, views, positives):
    # Якорь и последние действия всегда представлены векторами просмотров.
    anchors = requests[["anchor_item_id", *GROUP_COLS]].rename(columns={"anchor_item_id": "item_id"})
    positives = (positives.merge(views, on="item_id")
                 .merge(requests[HISTORY_COLS].drop_duplicates(), on=HISTORY_COLS)
                 .sort_values([TIME_COL, "item_id"]))
    history = {}
    cols = [*HISTORY_COLS, TIME_COL, "item_id"]
    for user, cat, region, time, item in positives[cols].itertuples(index=False, name=None):
        history.setdefault((user, cat, region), []).append((time, item))
    sources = pd.concat([anchors.drop_duplicates().merge(views), positives[views.columns]])
    return sources.drop_duplicates(), history


def find_neighbours(model, sources, candidates):
    def normalized(rows):
        vectors = model.vectors[rows["embedding_row"].to_numpy()]
        faiss.normalize_L2(vectors)
        return vectors

    result = {}
    groups = candidates.groupby(GROUP_COLS, sort=False)
    for group, anchors in sources.groupby(GROUP_COLS, sort=False):
        if group not in groups.indices:
            continue
        items = groups.get_group(group)
        result[group] = get_similar_items(
            items.item_id.to_numpy(), normalized(items), anchors.item_id.to_numpy(), normalized(anchors)
        )
    return result


def predict(requests, neighbours, history, contacts, fallback, pop_scores, cutoff=CUTOFF, details=None):
    """Топ-100 с прежним α = 0.2 для запросов без вектора якоря."""
    results = {}
    cols = ["request_id", "user_id", "anchor_item_id", *GROUP_COLS]
    for q, user, anchor, cat, region in requests[cols].itertuples(index=False, name=None):
        group = neighbours.get((cat, region), {})
        if not group:
            results[q] = fallback[q]
            if details is not None:
                details[q] = ([np.nan] * len(fallback[q]), [True] * len(fallback[q]))
            continue
        events = history.get((user, cat, region), [])
        recent = recent_items(events, cutoff, anchor)
        scores = score_with_history(anchor, recent, group)
        ranked = sorted(scores, key=scores.get, reverse=True)
        ids = filter_and_fill(ranked, anchor, contacts.get(user, ()), fallback[q], CANDIDATE_TOPK)
        raw = scores
        if anchor not in group and recent:
            pool = dict.fromkeys(fallback[q] + ids)
            values = {i: scores.get(i, 0.0) for i in pool}
            ids = blend_candidates(values, pop_scores, [0.2])[0.2]
            if details is not None:
                historical = normalize_scores(np.array(list(values.values()), dtype=float))
                popularity = normalize_scores(np.array([pop_scores.get(i, 0.0) for i in values]))
                raw = dict(zip(values, 0.2 * historical + 0.8 * popularity))
        if details is not None:
            # При доборе чистой популярностью балл лежит в decaypop_score.
            details[q] = ([raw.get(i, np.nan) for i in ids], [i not in scores for i in ids])
        results[q] = ids
    return results
