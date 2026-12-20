"""Проверка расчёта ансамбля на том же блоке дня 27, что и в эксперименте."""
import numpy as np
import pandas as pd
from .ranking import Ranker
from .blend import cluster_indicators
from .data import OUT
from experiments.classifiers import batches,design,ROOT
from experiments.stage17 import OUT as ANALYSIS
from src.metrics import evaluate


def run():
    profiles = cluster_indicators(pd.read_parquet(OUT/"profiles.parquet"))
    print("Профили дня 28",len(profiles))
    ranker = Ranker("configs/ensemble.json")
    frame = next(batches(27,"E",False,design("E")))
    ids = frame.request_id.unique()
    pred = ranker.top(frame,ids)
    shuffled = ranker.top(frame.sample(frac=1, random_state=42),ids)
    pd.testing.assert_series_equal(pred, shuffled)
    q = pd.read_parquet(ROOT/"day27/queries.parquet").set_index("request_id").loc[ids]
    values = evaluate(q.targets.map(frozenset).to_dict(),pred.to_dict())
    ref = pd.read_parquet(ANALYSIS/"ndcg.parquet").loc[ids,"E+Pair z 0.5"]
    np.testing.assert_allclose(values["NDCG@10"],ref,atol=1e-12)
    print("Совпали все запросы",len(ids))


if __name__=="__main__":
    run()
