"""Сверка рабочего ранжирования с экспериментом на последних якорях дня 27."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRanker

from inference.correction import Correction, sessions, intervals, T, DAY_US, adjusted
from inference import sequence_graph as sg
from .stage29_31 import queries, blocks, frame, DEST, OUT
from .stage25 import metrics


def run():
    config = json.loads(Path("configs/yeti31.json").read_text())
    model = Correction.__new__(Correction)
    model.model = CatBoostRanker().load_model(config["correction_model"])
    model.scale = config["correction_scale"]
    q = queries(27)
    model.q = q[q["last"]]
    model.graph = sg.transitions(-DAY_US)
    events = pd.read_parquet(OUT.parent/"stage14/events.parquet",
                             filters=[(T,">=",-8*DAY_US), (T,"<",-DAY_US)])
    model.session = sessions(events, -DAY_US)
    model.gaps = intervals(events, -DAY_US)
    model.sequence = sg.session_features(events, -DAY_US)
    model.recent = sg.recent_views(events, model.q, -DAY_US)
    ref = pd.read_parquet(OUT.parent/"stage26/requests.parquet").loc[model.q.index]
    results = []
    for path in blocks(27):
        rows = pd.read_parquet(path)
        rows = rows[rows.request_id.isin(ref.index)]
        if rows.empty:
            continue
        top, scores = model.rerank(rows, rows.baseline.to_numpy())
        ids, start = np.unique(top.request_id, return_index=True)
        a = frame(27, path, "sequence_graph", ["request_id","position","baseline","item_id"])
        a = a[a.request_id.isin(ids)].sort_values(["request_id","position"])
        np.testing.assert_array_equal(a.item_id, top.item_id)
        delta = model.model.predict(a[model.model.feature_names_], thread_count=2)
        np.testing.assert_allclose(scores, adjusted(a.baseline.to_numpy(), start, delta, .4), atol=1e-10)
        ndcg, recall = metrics(scores, start, top.target.to_numpy(), ref.loc[ids,"total"].to_numpy())
        np.testing.assert_allclose(recall, ref.loc[ids,"yeti65_recall"])
        results.append(pd.Series(ndcg, index=ids))
    scores = pd.concat(results, verify_integrity=True).loc[ref.index]
    expected = pd.read_csv(DEST/"comparison_6.csv", index_col="model").loc["sequence_graph_0.4"]
    actual = [scores[ref.tune].mean(), scores[~ref.tune].mean(), scores.mean()]
    np.testing.assert_allclose(actual, expected[["tune","check","full"]])
    print("Совпали оценки и метрики",len(scores),actual)


if __name__ == "__main__":
    run()
