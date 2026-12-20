"""26.2–26.6. Выбор только на tune, парные интервалы на check по покупателям."""
import json
import numpy as np
import pandas as pd

from .stage26 import OUT, BASE, NDCG, WEIGHTS
from .stage14_train import paired_delta
from .stage25 import IDEAL

MIXES = [BASE, "extra75", "trees", "mlp50", "mlp80", "mlp"]
COMPONENTS = ["mlp", "E", "pair", "yeti", "lambda", BASE]


def adapt(data, group):
    # Политика по умолчанию для групп с малым числом разных покупателей — Yeti65.
    tune = data[data.tune].groupby(group, observed=True)
    choice = tune[MIXES].mean().idxmax(axis=1)
    choice[tune.user_id.nunique()<100] = BASE
    selected = data[group].astype(object).map(choice).fillna(BASE)
    for suffix in ("", "_recall"):
        data["by_"+group+suffix] = np.select(
            [selected.eq(name) for name in MIXES],
            [data[name+suffix] for name in MIXES], default=data[BASE+suffix])
    return choice


def errors(check):
    # Куда ушёл потенциальный прирост, если зафиксировать весь пул до отсечения.
    miss = np.select([check.pool_hits.eq(0), check.yeti65_recall.eq(0), check.yeti65.eq(0)],
                     ["outside_pool", "below_100", "11_to_100"], default="hit_10")
    table = check.assign(reason=miss, gap=check.oracle-check.yeti65)
    stats = table.groupby(["history_bin","reason"], observed=True).agg(
        queries=("user_id","size"), oracle=("oracle","mean"), ndcg=(BASE,"mean"), gap=("gap","sum"))
    stats["gap"] /= len(check)
    stats.to_csv(OUT/"errors.csv")
    print(stats.groupby(level=1)[["queries","gap"]].sum())


def report():
    data = pd.read_parquet(OUT/"requests.parquet")
    data["history_bin"] = pd.cut(data.history, [-1,0,5,20,50,100],
                                 labels=["0","1–5","6–20","21–50","51–100"])
    data["views_bin"] = pd.cut(data.views, [-1,10,50,200,np.inf],
                               labels=["0–10","11–50","51–200","201+"])
    assert data[["history_bin","views_bin"]].notna().all().all()
    data["oracle"] = IDEAL[np.minimum(data.pool_hits,10)] / IDEAL[np.minimum(data.total,10)]
    segments = []
    groups = ["history_bin","views_bin","microcat_id"]
    for group in groups:
        choice = adapt(data, group)
        for label, rows in data.groupby(group, observed=True):
            test = rows[~rows.tune]
            segments.append(dict(group=group, segment=label, tune_users=rows[rows.tune].user_id.nunique(),
                                 check_users=test.user_id.nunique(), check_requests=len(test),
                                 selected=choice.get(label,BASE),
                                 **test[COMPONENTS+["oracle","by_"+group]].mean().to_dict()))
    pd.DataFrame(segments).to_csv(OUT/"segments.csv",index=False)
    tune = data[data.tune]
    check = data[~data.tune]
    families = {"adaptive":["by_"+g for g in groups],
                "lambda":[k for k in WEIGHTS if k.startswith("lambda") and k!="lambda"],
                "scale":["minmax","rank","rrf10","rrf60","clip3"]}
    # Сравнение с возможностью оставить исходную модель в каждой семье.
    winners = {k:tune[[BASE,*v]].mean().idxmax() for k,v in families.items()}
    names = list(WEIGHTS)+families["scale"]+families["adaptive"]
    winners["overall"] = tune[[BASE,*sum(families.values(),[])]].mean().idxmax()
    (OUT/"selection.json").write_text(json.dumps(winners,indent=2))
    results = []
    for name in names:
        row = dict(model=name,tune=tune[name].mean(),check=check[name].mean(),
                   full=data[name].mean(),recall=data[name+"_recall"].mean(),
                   delta=(check[name]-check[BASE]).mean())
        if name in set(winners.values()) or name in families["adaptive"] or name==BASE:
            delta = paired_delta(check[[name]].rename(columns={name:NDCG}),
                                 check[[BASE]].rename(columns={BASE:NDCG}),check.user_id)
            row["lo95"],row["hi95"] = delta["ci95"]
        results.append(row)
    result = pd.DataFrame(results).set_index("model")
    result.to_csv(OUT/"comparison.csv")
    print("tune/check",len(tune),len(check), "buyers", data.user_id.nunique())
    print(winners)
    print(result.round(6).to_string())
    errors(check)
    print("Oracle",check.oracle.mean(), "queries with hits",check.pool_hits.gt(0).mean())


if __name__=="__main__":
    report()
