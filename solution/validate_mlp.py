"""Локальная проверка весов 23.5 и смеси 23.7 на полном дне 27."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch

from experiments.classifiers import batches, design, ROOT
from experiments.stage17_ensemble import metric, order
from inference.ranking import Ranker, candidate_order


def main():
    torch.set_num_threads(2)
    ranker = Ranker("configs/extra75.json")
    queries = pd.read_parquet(ROOT / "day27/queries.parquet").set_index("request_id")
    sizes = queries.targets.map(len)
    records = []
    for i, frame in enumerate(batches(27, "E", False, design("E"))):
        rows = candidate_order(frame, ranker.ranks)
        logits = ranker.model.predict(rows[ranker.columns].to_numpy(dtype="float32"),
                                      prediction_type="RawFormulaVal", thread_count=2)
        scores = ranker.blend.predict(rows, logits)
        target = rows.target.to_numpy()
        for request, idx in rows.groupby("request_id", sort=False).indices.items():
            records.append((request, *metric(target[idx], order(scores[idx]), sizes.at[request])))
        if i % 10 == 0:
            print(len(records), flush=True)
    data = pd.DataFrame(records, columns=["request_id", "NDCG@10", "Recall@100", "oracle"])
    data = data.set_index("request_id")
    assert data.index.is_unique
    with ZipFile("artifacts/colab/mlp_final.zip") as archive:
        ref = pd.read_parquet(BytesIO(archive.read("extra_75.parquet")))
    assert set(data.index) == set(queries.index) == set(ref.index)
    ref = ref.loc[data.index]
    diff = (data[ref.columns] - ref).abs()
    print(data.mean(), "Запросов с расхождением", (diff > 1e-7).sum())
    dest = Path("artifacts/submission/validation.parquet")
    dest.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(dest)
    np.testing.assert_allclose(data[ref.columns], ref, rtol=0, atol=1e-7)


if __name__ == "__main__":
    main()
