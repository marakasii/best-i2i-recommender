"""26. Повторное ранжирование одного пула дня 27 без переобучения."""
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from catboost import CatBoostRanker

from .stage25 import OUT as PREV, DATA, metrics, standardize

OUT = PREV.parent / "stage26"
NDCG = "NDCG@10"
RECALL = "Recall@100"
BASE = "yeti65"
# Порядок компонент: три Residual MLP (средний логит), E, PairLogit, YetiRank, LambdaRank MLP.
WEIGHTS = {
    BASE: (.65, .15, 0, .20, 0),
    "extra75": (.75, .125, .125, 0, 0),
    "mlp": (1, 0, 0, 0, 0), "E": (0, 1, 0, 0, 0),
    "pair": (0, 0, 1, 0, 0), "yeti": (0, 0, 0, 1, 0), "lambda": (0, 0, 0, 0, 1),
    "trees": (0, .5, 0, .5, 0), "mlp50": (.5, .25, 0, .25, 0),
    "mlp80": (.8, .1, 0, .1, 0),
}
for w in (.05, .1, .2, .3, .4, .5):
    WEIGHTS[f"lambda{round(w*100)}"] = (.65-w, .15, 0, .2, w)


def combine(scores, weights):
    return sum(s * w for s, w in zip(scores, weights) if w)


def variants(raw, start):
    z = [standardize(s, start) for s in raw]
    for name, weights in WEIGHTS.items():
        yield name, combine(z, weights)
    sizes = np.diff(np.r_[start, len(raw[0])])
    scaled, ranks = [], []
    for i in [0, 1, 3]:
        x = raw[i].astype(float)
        low = np.minimum.reduceat(x, start)
        width = np.maximum.reduceat(x, start) - low
        scaled.append((x - np.repeat(low, sizes)) / np.repeat(np.where(width > 0, width, 1), sizes))
        order = np.concatenate([np.argsort(-a, kind="stable") for a in np.split(x, start[1:])])
        offsets = np.repeat(start, sizes)
        r = np.empty(len(x))
        r[order + offsets] = np.arange(len(x)) - offsets + 1
        ranks.append(r)
    weights = (.65, .15, .20)
    yield "minmax", combine(scaled, weights)
    yield "rank", -combine(ranks, weights)
    for k in (10, 60):
        yield f"rrf{k}", combine([1 / (k + r) for r in ranks], weights)
    yield "clip3", combine([np.clip(z[i], -3, 3) for i in (0, 1, 3)], weights)


def evaluate():
    import torch
    from .stage25_train import inputs, network
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    y = CatBoostRanker().load_model("artifacts/experiments/stage22/full/yeti/model.cbm")
    model = network("lambda")
    model.load_state_dict(torch.load(PREV/"pilot/lambda/models.pt", map_location="cpu", weights_only=True)[0])
    model.eval()
    stats = json.loads((PREV/"stats.json").read_text())
    frames = []
    with ZipFile(DATA/"mlp.zip") as base, ZipFile(DATA/"mlp_extra.zip") as extra, ZipFile(DATA/"mlp_final.zip") as final:
        split = pd.read_csv(BytesIO(final.read("split.csv")), index_col=0).tune
        files = sorted(k for k in base.namelist() if k.startswith("27/") and k.endswith(".parquet"))
        for i, key in enumerate(files):
            a, b = [pd.read_parquet(BytesIO(z.read(key)), use_threads=False) for z in (base, extra)]
            assert a.request_id.is_monotonic_increasing and a.index.equals(b.index)
            frame = pd.concat([a,b], axis=1)
            ids, start = np.unique(a.request_id, return_index=True)
            total = a.n_targets.to_numpy()[start]
            target = a.target.to_numpy()
            mlp = np.load(BytesIO(final.read(f"extra_ensemble/{Path(key).stem}.npy"))).reshape(-1)
            tree = y.predict(frame[y.feature_names_], thread_count=1)
            x = inputs(frame, stats, False)
            with torch.inference_mode():
                lam = torch.cat([model(part) for part in x.split(32768)]).flatten().numpy()
            raw = [mlp, b.E.to_numpy(), b.Pair.to_numpy(), tree, lam]
            assert all(len(s)==len(a) and np.isfinite(s).all() for s in raw)
            history = np.add.reduceat(a.rank_history.notna().to_numpy(dtype=int), start)
            result = {"history":history, "views":a.user_views.to_numpy()[start],
                      "pool_hits":np.add.reduceat(target.astype(int), start), "total":total}
            for name, score in variants(raw, start):
                result[name], result[name+"_recall"] = metrics(score, start, target, total)
            frames.append(pd.DataFrame(result, index=ids))
            if i%20 == 0:
                print(i+1, len(files), flush=True)
        data = pd.concat(frames, verify_integrity=True)
        assert set(split.index)==set(data.index) and split.dtype==bool
        data["tune"] = split
        refs = {BASE:pd.read_parquet(PREV/"yeti65.parquet"),
                "extra75":pd.read_parquet(BytesIO(final.read("extra_75.parquet"))),
                "lambda":pd.read_parquet(PREV/"pilot/lambda/metrics.parquet")}
        for name, ref in refs.items():
            for col,suffix in [(NDCG,""),(RECALL,"_recall")]:
                gap = (data[name+suffix]-ref.loc[data.index,col]).abs()
                print(name, col, "max abs", gap.max())
                # В Colab дробные значения Recall сохранялись с точностью float32.
                np.testing.assert_allclose(data[name+suffix], ref.loc[data.index,col], rtol=0, atol=1e-7)
    queries = pd.read_parquet("artifacts/ranking/full/day27/queries.parquet").set_index("request_id")
    assert set(queries.index)==set(data.index)
    data = data.join(queries[["user_id","microcat_id"]])
    assert data.groupby("user_id").tune.nunique().max()==1
    data.to_parquet(OUT/"requests.parquet")


if __name__ == "__main__":
    evaluate()
