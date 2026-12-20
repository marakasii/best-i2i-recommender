"""Два сравнения с параметрами этапа 12. Одни запросы и полные списки без сэмплирования."""
import json
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .stage12_train import paths, run, batches, DEST
from .stage13_unk import RANK


class Experiment:
    def __init__(self, variant):
        if variant not in ("scores","nine"):
            raise ValueError(variant)
        self.nine = variant=="nine"
        self.folder = RANK/variant
        self.columns = ["transformer_score","transformer_unk"]
        if self.nine:
            self.columns.append("rank_transformer")

    def frames(self,day,smoke,spec):
        parts = [RANK/f"day{day}"/p.name for p in paths(day,smoke)]
        for frame in batches(day,"E",False,spec,paths=parts):
            if not self.nine:
                frame = frame.loc[frame.from_eight].copy()
                # Для 13.3 исходный счётчик источников должен остаться неизменным.
                frame["source_count"] = frame.source_count - frame.rank_transformer.notna().astype("uint8")
            yield frame

    def size(self,days,smoke):
        parts = [RANK/f"day{d}"/p.name for d in days for p in paths(d,smoke)]
        return sum(pq.ParquetFile(p).metadata.num_rows for p in parts)

    def validate(self,metrics):
        baseline = pd.read_parquet(DEST/"full/metrics.parquet")
        assert metrics.index.is_unique and set(metrics.index)==set(baseline.index)
        if not self.nine:
            np.testing.assert_allclose(metrics.pool_recall,baseline.loc[metrics.index,"pool_recall"])
        else:
            expected = json.loads((RANK.parent/"stage13/day27/summary.json").read_text())
            np.testing.assert_allclose(metrics.pool_recall.mean(),expected["union"])


if __name__=="__main__":
    variant,mode = sys.argv[1:]
    if mode not in ("smoke","full","one"):
        raise ValueError(mode)
    run(mode,experiment=Experiment(variant))
