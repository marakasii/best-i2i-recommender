"""19.4. Один запрос от готовой таблицы признаков до списка ID, без сетевого I/O."""
from time import perf_counter_ns

import numpy as np
import pandas as pd
import torch

from inference.ranking import Ranker, candidate_order
from .classifiers import context
from .stage17 import OUT


def single_top(rows, ranks, score):
    """Те же проверки и порядок при равных оценках, что в Ranker.top."""
    ids = rows.request_id.unique()
    if len(ids) != 1 or rows.duplicated(["request_id", "item_id"]).any():
        raise ValueError("Нужен один запрос без дублей")
    rows = candidate_order(rows, ranks)
    values = score(rows)
    if not np.isfinite(values).all():
        raise ValueError("Некорректные оценки")
    ordered = rows[["request_id", "item_id"]].assign(score=values).sort_values(
        "score", ascending=False, kind="stable")
    return ordered.item_id.head(10).tolist()


def models():
    e = Ranker("configs/E.json")
    extra = Ranker("configs/extra75.json")
    yeti = Ranker("configs/yeti65.json")

    def complete(ranker):
        return lambda rows: ranker.top(rows, rows.request_id.unique()).iloc[0]

    def pair(model):
        def score(rows):
            return model.predict(rows[model.feature_names_].astype("float32"), thread_count=2)
        return lambda rows: single_top(rows, e.ranks, score)

    return {
        "E": complete(e),
        "PairLogit": pair(extra.blend.model),
        "YetiRank": pair(yeti.blend.model),
        "Residual MLP x3": lambda rows: single_top(rows, e.ranks, extra.blend.mlp.predict),
        "extra75": complete(extra),
        "yeti65": complete(yeti),
    }


def run(n=1000, seed=42, warmup=50):
    torch.set_num_threads(2)
    source = OUT / "permutation-5000-5-42/sample.parquet"
    ids = pd.read_parquet(source, columns=["request_id"]).request_id.drop_duplicates().sample(
        n + warmup, random_state=seed)
    data = pd.read_parquet(source, filters=[("request_id", "in", ids.tolist())], use_threads=False)
    cluster = data.request_id.map(context(27).two)
    if not cluster.isin([0, 1]).all():
        raise ValueError("Нет кластера")
    for k in (0, 1):
        data[f"cluster_{k}"] = cluster.eq(k).astype("float32")
    groups = data.groupby("request_id", sort=False).indices
    rankers = models()
    rng = np.random.default_rng(seed)
    records = []
    for i, request in enumerate(ids):
        rows = data.iloc[groups[request]].drop(columns="target")
        # Все получают один пул. Порядок случайный, чтобы нагрузка не смещала один вариант.
        for name in rng.permutation(list(rankers)):
            start = perf_counter_ns()
            top = rankers[name](rows)
            ms = (perf_counter_ns() - start) / 1e6
            if len(top) != min(10, len(rows)) or len(set(top)) != len(top):
                raise ValueError("Некорректная выдача")
            if i >= warmup:
                records.append((request, name, len(rows), ms))
        if (i + 1) % 100 == 0:
            print(i + 1, flush=True)
    results = pd.DataFrame(records, columns=["request_id", "model", "candidates", "ms"])
    results.to_csv(OUT / "latency19.csv", index=False)
    summary = results.groupby("model", sort=False).ms.quantile([.50, .95, .99]).unstack()
    summary.columns = ["p50_ms", "p95_ms", "p99_ms"]
    summary.to_csv("docs/ranking_latency.csv", float_format="%.4f")
    print(results.candidates.quantile([.5, .95, .99]), summary, sep="\n")


if __name__ == "__main__":
    run()
