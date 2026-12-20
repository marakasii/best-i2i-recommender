"""Сравнение пилотов на общей контрольной части дня 27."""
from io import BytesIO
from zipfile import ZipFile

import pandas as pd

from .stage25 import OUT, DATA
from .stage25_train import MODES
from .stage14_train import paired_delta
from .ranker import ROOT


def main():
    with ZipFile(DATA/"mlp_final.zip") as archive:
        split = pd.read_csv(BytesIO(archive.read("split.csv")), index_col=0).tune
        old = pd.read_parquet(BytesIO(archive.read("extra_75.parquet")))
    owners = pd.read_parquet(ROOT/"day27/queries.parquet").set_index("request_id").user_id
    tune = split[split].index
    check = split[~split].index
    assert set(owners.loc[tune]).isdisjoint(owners.loc[check])
    pilot = OUT/"pilot"
    baseline = pd.read_parquet(pilot/"residual/metrics.parquet")
    results = []
    for mode in (*MODES,"extra75","yeti65"):
        if mode=="extra75":
            frame = old
        elif mode=="yeti65":
            frame = pd.read_parquet(OUT/"yeti65.parquet")
        else:
            frame = pd.read_parquet(pilot/mode/"metrics.parquet")
        assert frame.index.is_unique and set(frame.index)==set(split.index)
        ref = old if mode in ("extra75","yeti65") else baseline
        delta = paired_delta(frame.loc[check],ref.loc[check],owners.loc[check])
        results.append(dict(model=mode,tune=frame.loc[tune,"NDCG@10"].mean(),
                            check=frame.loc[check,"NDCG@10"].mean(),full=frame["NDCG@10"].mean(),
                            recall=frame["Recall@100"].mean(),reference="extra75" if ref is old else "residual",
                            delta=delta["delta"],lo95=delta["ci95"][0],hi95=delta["ci95"][1]))
    table = pd.DataFrame(results).set_index("model")
    table.to_csv(OUT/"comparison.csv")
    print(table.round(6).to_string())


if __name__=="__main__":
    main()
