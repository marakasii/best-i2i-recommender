"""День 27. Перестановка внутри фиксированной сотни и проверка по покупателям."""
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from .stage14_train import paired_delta
from .stage25 import metrics, standardize
from .stage27_train import OUT, MODES, blocks, BASE, SESSION
from .stage27_intervals import GAPS

MODES = {**MODES, "interval": BASE+SESSION+GAPS}

WEIGHTS = (0., .05, .1, .2, .35, .5, .75, 1.)
NDCG = "NDCG@10"


def evaluate(names):
    ref = pd.read_parquet(OUT.parent/"stage26/requests.parquet")
    models = {n: CatBoostClassifier().load_model(str(OUT/f"{n}.cbm")) for n in names}
    frames = []
    for path in blocks(27):
        source = OUT/"features27"/path.name
        a = pd.read_parquet(source if source.exists() else path,use_threads=False)
        if "interval" in names:
            gaps = pd.read_parquet(OUT/"gaps27"/path.name)
            assert a.index.equals(gaps.index)
            a = pd.concat([a,gaps],axis=1)
        a = a.loc[a.position.le(100)].sort_values(["request_id","position"])
        ids, start = np.unique(a.request_id,return_index=True)
        total = ref.loc[ids,"total"].to_numpy()
        target = a.target.to_numpy()
        old = standardize(a.baseline,start)
        ndcg, recall = metrics(a.baseline.to_numpy(),start,target,total)
        np.testing.assert_allclose(ndcg,ref.loc[ids,"yeti65"],atol=1e-8)
        np.testing.assert_allclose(recall,ref.loc[ids,"yeti65_recall"],atol=1e-8)
        result = {"yeti65":ndcg}
        for name,model in models.items():
            raw = model.predict(a[MODES[name]],prediction_type="RawFormulaVal",thread_count=2)
            fresh = standardize(raw,start)
            assert np.isfinite(fresh).all()
            for w in WEIGHTS[1:]:
                score = (1-w)*old+w*fresh
                value, after = metrics(score,start,target,total)
                np.testing.assert_array_equal(after,recall)
                result[f"{name}_{w:g}"] = value
        frames.append(pd.DataFrame(result,index=ids))
    scores = pd.concat(frames,verify_integrity=True)
    assert set(scores.index)==set(ref.index)
    return scores,ref.loc[scores.index]


def report(names):
    scores,ref = evaluate(names)
    tune = ref.tune
    check = ~tune
    assert set(ref.user_id[tune]).isdisjoint(ref.user_id[check])
    # Все доли и модель фиксируются только по tune. Нулевой вес оставляет Yeti65.
    means = scores[tune].mean()
    winner = means.idxmax()
    choices = {n:means[["yeti65",*[f"{n}_{w:g}" for w in WEIGHTS[1:]]]].idxmax() for n in names}
    table = pd.DataFrame(dict(tune=means,check=scores[check].mean(),full=scores.mean()))
    table["delta_check"] = table.check-table.loc["yeti65","check"]
    table["recall_full"] = ref.yeti65_recall.mean()
    def values(n):
        return scores.loc[check,[n]].rename(columns={n:NDCG})
    for name in set(choices.values()) | {f"{n}_1" for n in names}:
        ci = paired_delta(values(name),values("yeti65"),ref.user_id[check])["ci95"]
        table.loc[name,["lo95","hi95"]] = ci
    # Чувствительность к одному покупателю. Выбор победителя выше остаётся неизменным.
    impact = scores[tune].sub(scores.loc[tune,"yeti65"],axis=0).groupby(ref.user_id[tune]).sum()
    counts = ref.user_id[tune].value_counts()
    largest = impact.idxmax()
    table["largest_gain_queries"] = largest.map(counts)
    table["tune_delta_without_largest_gain"] = (impact.sum()-impact.max())/(tune.sum()-largest.map(counts))
    print("Selected",winner,choices)
    print(table.loc[list(dict.fromkeys(["yeti65",*choices.values(),*[f"{n}_1" for n in names]]))].round(6))
    if len(names)==len(MODES):
        scores.to_parquet(OUT/"ndcg.parquet")
        table.to_csv(OUT/"comparison.csv",index_label="model")
        # Эффект одного изменения при прочих равных.
        contrasts = []
        for new, old in [("session", "top100"), ("relative", "top100"),
                         ("interval", "session"), ("hard20_random20", "random40")]:
            diff = paired_delta(values(new+"_1"), values(old+"_1"), ref.user_id[check])
            contrasts.append([new, old, diff["delta"], *diff["ci95"]])
        pd.DataFrame(contrasts, columns=["model","reference","delta","lo95","hi95"]).to_csv(
            OUT/"contrasts.csv", index=False)
        selected = scores.loc[check,winner]
        base = scores.loc[check,"yeti65"]
        print("wins, losses, new hits, lost hits",sum(selected>base),sum(selected<base),
              sum((selected>0)&(base==0)),sum((base>0)&(selected==0)))
    return table


if __name__=="__main__":
    report(list(MODES))
