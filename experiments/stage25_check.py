"""Пересчитать выбранный ансамбль из весов на дне 27."""
import numpy as np
import pandas as pd
import torch

from .stage25 import OUT, metrics
from .classifiers import batches, design
from .ranker import ROOT
from inference.ranking import Ranker, candidate_order


def main():
    torch.set_num_threads(2)
    ranker = Ranker("configs/yeti65.json")
    sizes = pd.read_parquet(ROOT / "day27/queries.parquet").set_index("request_id").targets.map(len)
    frames = []
    for i, frame in enumerate(batches(27,"E",False,design("E"))):
        rows = candidate_order(frame,ranker.ranks)
        logits = ranker.model.predict(rows[ranker.columns].to_numpy(dtype="float32"),
                                      prediction_type="RawFormulaVal",thread_count=1)
        score = ranker.blend.predict(rows,logits)
        ids, start = np.unique(rows.request_id,return_index=True)
        ndcg, recall = metrics(score,start,rows.target.to_numpy(),sizes.loc[ids].to_numpy())
        frames.append(pd.DataFrame({"NDCG@10":ndcg,"Recall@100":recall},index=ids))
        if i%20==0:
            print(i,flush=True)
    table = pd.concat(frames,verify_integrity=True)
    assert set(table.index)==set(sizes.index)
    expected = pd.read_csv(OUT/"grid.csv").iloc[0]
    print(table.mean(),flush=True)
    np.testing.assert_allclose(table.mean(),expected[table.columns],atol=1e-7)
    table.to_parquet(OUT/"yeti65.parquet")


if __name__=="__main__":
    main()
