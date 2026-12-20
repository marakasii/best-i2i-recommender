"""28.3–28.4. Глубина, регуляризация и усреднение поправок к одной сотне."""
import numpy as np
import pandas as pd
from catboost import CatBoostRanker

from .stage14_train import paired_delta
from .stage25 import metrics, standardize
from .stage27_residual import training_pool, read, blocks, OUT, COLS

DEST = OUT.parent/"stage28"
GRID = {"d4": (4,3), "d6": (6,3), "l2_10": (5,10), "l2_1": (5,1)}
ENSEMBLES = {"depth_mean": ["d4","base","d6"], "reg_mean": ["l2_1","base","l2_10"],
             "all_mean": ["base",*GRID]}


def train():
    DEST.mkdir(exist_ok=True)
    pool = None
    for name, (depth, reg) in GRID.items():
        dest = DEST/f"{name}.cbm"
        if dest.exists():
            continue
        if pool is None:
            pool = training_pool()
        print(name, flush=True)
        model = CatBoostRanker(loss_function="QuerySoftMax", depth=depth, l2_leaf_reg=reg,
                               iterations=60, learning_rate=.10, random_seed=42,
                               thread_count=4, allow_writing_files=False)
        model.fit(pool, verbose=15)
        tmp = dest.with_suffix(".partial")
        model.save_model(str(tmp))
        tmp.replace(dest)


def evaluate():
    ref = pd.read_parquet(OUT.parent/"stage26/requests.parquet")
    paths = {"base": OUT/"correction.cbm", **{k: DEST/f"{k}.cbm" for k in GRID}}
    models = {k: CatBoostRanker().load_model(str(p)) for k, p in paths.items()}
    parts = []
    for path in blocks(27):
        a = read(27, path, ["request_id", "position", "target", "baseline"])
        a = a.sort_values(["request_id", "position"])
        ids, start = np.unique(a.request_id, return_index=True)
        old = standardize(a.baseline, start)
        deltas = {name: m.predict(a[COLS], thread_count=2) for name, m in models.items()}
        for name, members in ENSEMBLES.items():
            deltas[name] = np.mean([deltas[k] for k in members], axis=0)
        result = {}
        for name, delta in deltas.items():
            result[name], recall = metrics(old + .8*delta, start, a.target.to_numpy(),
                                            ref.loc[ids, "total"].to_numpy())
            np.testing.assert_allclose(recall, ref.loc[ids, "yeti65_recall"])
        parts.append(pd.DataFrame(result, index=ids))
    scores = pd.concat(parts, verify_integrity=True).loc[ref.index]
    np.testing.assert_allclose(scores.base, pd.read_parquet(OUT/"correction.parquet").loc[ref.index,"0.8"])
    scores.to_parquet(DEST/"ndcg.parquet")
    tune = ref.tune
    chosen = scores[tune].mean().idxmax()
    result = pd.DataFrame(dict(tune=scores[tune].mean(), check=scores[~tune].mean(), full=scores.mean()))
    def metric(name):
        return scores.loc[~tune, [name]].rename(columns={name:"NDCG@10"})
    for name in scores:
        diff = paired_delta(metric(name), metric("base"), ref.user_id[~tune])
        result.loc[name, ["delta_check","lo95","hi95"]] = [diff["delta"], *diff["ci95"]]
    result.to_csv(DEST/"comparison.csv", index_label="model")
    print("Выбор по tune", chosen)
    print(result.round(6))


if __name__ == "__main__":
    train()
    evaluate()
