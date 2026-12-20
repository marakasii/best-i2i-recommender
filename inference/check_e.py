"""Контроль 16.6 по сохранённой выдаче дня 27, без доступа к тестовым меткам."""
import numpy as np
import pandas as pd
from experiments.classifiers import batches, design, DEST, ROOT
from src.metrics import evaluate,summarize
from .ranking import Ranker


def run():
    model = Ranker("configs/E.json")
    spec = design("E")
    assert model.columns == spec[1]
    queries = pd.read_parquet(ROOT/"day27/queries.parquet")
    targets = dict(zip(queries.request_id,queries.targets.map(frozenset)))
    pred = {}
    for i,frame in enumerate(batches(27,"E",False,spec)):
        ids = frame.request_id.unique()
        assert pred.keys().isdisjoint(ids)
        pred.update(model.top(frame.drop(columns="target"),ids).to_dict())
        if i%20==0:
            print(len(pred),"запросов",flush=True)
    assert pred.keys()==targets.keys()
    metrics = evaluate(targets,pred)
    saved = pd.read_parquet(DEST/"full/E/metrics.parquet")
    np.testing.assert_allclose(metrics["NDCG@10"],saved.loc[metrics.index,"NDCG@10"],atol=1e-12)
    print("Топ-10, проверено",len(metrics),"NDCG@10",summarize(metrics)["NDCG@10"])


if __name__=="__main__":
    run()
