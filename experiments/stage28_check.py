"""Повтор дня 27 через модуль инференса с пересчётом признаков из событий."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from inference.correction import Correction, sessions, intervals, T, DAY_US, PAIR
from .stage27_train import OUT, ROOT, blocks
from .stage25 import metrics


def run():
    config = json.loads(Path("configs/yeti28.json").read_text())
    model = Correction(config["correction_model"], config["correction_scale"])
    model.q = pd.read_parquet(ROOT/"day27/queries.parquet").set_index("request_id")
    events = pd.read_parquet(OUT.parent/"stage14/events.parquet", columns=PAIR+[T,"kind","microcat_id"],
                             filters=[(T,">=",-8*DAY_US), (T,"<",-DAY_US)])
    model.session = sessions(events, -DAY_US)
    model.gaps = intervals(events, -DAY_US)
    del events
    expected = pd.read_parquet(OUT/"correction.parquet")[str(model.scale)]
    ref = pd.read_parquet(OUT.parent/"stage26/requests.parquet")
    seen = []
    for path in blocks(27):
        rows = pd.read_parquet(path)
        top, scores = model.rerank(rows, rows.baseline.to_numpy())
        ids, start = np.unique(top.request_id, return_index=True)
        ndcg, recall = metrics(scores, start, top.target.to_numpy(), ref.loc[ids, "total"].to_numpy())
        np.testing.assert_allclose(ndcg, expected.loc[ids], atol=1e-10)
        np.testing.assert_allclose(recall, ref.loc[ids, "yeti65_recall"], atol=1e-10)
        seen.extend(ids)
    assert len(seen) == len(expected) and set(seen) == set(expected.index)
    print("Совпали NDCG и Recall для всех запросов", len(seen), expected.mean())


if __name__ == "__main__":
    run()
