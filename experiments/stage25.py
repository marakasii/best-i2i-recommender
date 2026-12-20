"""25.1–2. Сравнение смесей на готовых кандидатах дня 27."""
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd
from catboost import CatBoostRanker

from .stage14_train import paired_delta
from src.metrics import DISCOUNTS

DATA = Path("artifacts/colab")
OUT = Path("artifacts/experiments/stage25")
DISCOUNT = np.r_[DISCOUNTS, 0.]
IDEAL = np.r_[0., np.cumsum(DISCOUNTS)]


def standardize(values, start):
    values = np.asarray(values, dtype="float64")
    sizes = np.diff(np.r_[start, len(values)])
    centered = values - np.repeat(np.add.reduceat(values, start) / sizes, sizes)
    std = np.sqrt(np.add.reduceat(centered**2, start) / sizes)
    return centered / np.repeat(np.where(std > 0, std, 1.), sizes)


def metrics(score, start, target, total):
    # Для метрик достаточно знать позиции положительных примеров.
    # При равенстве скоров сохраняется исходный порядок строк.
    pos = np.flatnonzero(target)
    group = np.searchsorted(start, pos, side="right") - 1
    ends = np.r_[start[1:], len(score)]
    ranks = np.empty(len(pos), dtype=int)
    for j, (i, g) in enumerate(zip(pos, group)):
        ranks[j] = (np.count_nonzero(score[start[g]:i] >= score[i]) +
                    np.count_nonzero(score[i+1:ends[g]] > score[i]))
    dcg = np.bincount(group, weights=DISCOUNT[np.minimum(ranks, 10)], minlength=len(start))
    hits = np.bincount(group[ranks < 100], minlength=len(start))
    return dcg / IDEAL[np.minimum(total, 10)], hits / total


def grid():
    # Каждый вес кратен 5%. Сначала два исходных ансамбля, затем смеси четырёх моделей.
    variants = [(75, 12.5, 12.5, 0), (75, 12.5, 0, 12.5)]
    for mlp in range(50, 101, 5):
        for e in range(0, 101-mlp, 5):
            pair = 100 - mlp - e
            variants.extend([(mlp,e,pair,0), (mlp,e,0,pair), (mlp,e,pair/2,pair/2)])
    return list(dict.fromkeys(variants))


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    model = CatBoostRanker().load_model("artifacts/experiments/stage22/full/yeti/model.cbm")
    weights = grid()
    blocks = []
    with ZipFile(DATA/"mlp.zip") as base, ZipFile(DATA/"mlp_extra.zip") as extra, ZipFile(DATA/"mlp_final.zip") as archive:
        split = pd.read_csv(BytesIO(archive.read("split.csv")),index_col=0).tune
        ref = pd.read_parquet(BytesIO(archive.read("extra_75.parquet")))
        keys = sorted(k for k in base.namelist() if k.startswith("27/"))
        for i,k in enumerate(keys):
            a = pd.read_parquet(BytesIO(base.read(k)),use_threads=False)
            b = pd.read_parquet(BytesIO(extra.read(k)),use_threads=False)
            ids, start = np.unique(a.request_id, return_index=True)
            assert a.request_id.is_monotonic_increasing and len(a)==len(b)
            target = a.target.to_numpy()
            total = a.n_targets.to_numpy()[start]
            frame = pd.concat([a,b],axis=1)
            y = model.predict(frame[model.feature_names_],thread_count=1)
            m = np.load(BytesIO(archive.read("extra_ensemble/"+Path(k).stem+".npy")))
            scores = [standardize(x,start) for x in (m,b.E,b.Pair,y)]
            result = np.empty((len(ids),len(weights),2))
            for j,w in enumerate(weights):
                score = sum(s*(v/100) for s,v in zip(scores,w) if v)
                result[:,j,:] = np.column_stack(metrics(score,start,target,total))
            np.testing.assert_allclose(result[:,0,0],ref.loc[ids,"NDCG@10"],atol=1e-8)
            blocks.append((ids,result))
            if i%10==0:
                print(i+1,len(keys),flush=True)
    ids = np.concatenate([a for a,_ in blocks])
    values = np.concatenate([b for _,b in blocks])
    assert len(set(ids))==len(ids)==len(split) and set(ids)==set(split.index)
    mask = split.loc[ids].to_numpy()
    table = pd.DataFrame(weights,columns=["MLP","E","Pair","Yeti"])
    table["tune"] = values[mask,:,0].mean(0)
    winner = table.tune.idxmax()
    table["check"] = values[~mask,:,0].mean(0)
    table["NDCG@10"], table["Recall@100"] = values.mean(0).T
    table.sort_values("tune",ascending=False).to_csv(OUT/"grid.csv",index=False)
    print(table.loc[[0,1,winner]].to_string())
    owners = pd.read_parquet("artifacts/ranking/full/day27/queries.parquet").set_index("request_id").user_id
    def check(i):
        return pd.DataFrame({"NDCG@10":values[~mask,i,0]},index=ids[~mask])
    print(paired_delta(check(winner),check(0),owners.loc[ids[~mask]]))


if __name__ == "__main__":
    run()
