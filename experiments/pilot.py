"""Быстрое парное сравнение на подвыборке целых запросов. Полные модели живут отдельно."""
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from .classifiers import BASE, DEST, ROOT, context, design, files, evaluate, summarize
from .profiles import CAT, Extra, save


def sample(day, enrich, size):
    queries = pd.read_parquet(ROOT / f"day{day}/queries.parquet")
    subset = queries.sample(n=size, random_state=day).set_index("request_id")
    ctx = context(day)
    parts = []
    for path in files(ROOT / f"day{day}"):
        rows = pd.read_parquet(path, filters=[("request_id","in",subset.index.tolist())])
        if len(rows):
            parts.append(rows)
    rows = pd.concat(parts,ignore_index=True)
    rows = enrich(day,rows).join(ctx,on="request_id")
    for col, levels in [("six", range(6)),(CAT, enrich.profiles[CAT].unique())]:
        for level in levels:
            rows[f"{col}_{level}"] = rows[col].eq(level).astype("float32")
    return rows, subset.targets.map(frozenset).to_dict()


def main():
    enrich = Extra()
    train = pd.concat([sample(day,enrich,800)[0] for day in [26,25,24]],ignore_index=True)
    valid, targets = sample(27,enrich,2500)
    del enrich
    results = []
    for case in "ABCDEF":
        cols = BASE if case=="A" else design(case)[1]
        scores = np.full(len(valid),np.nan)
        for group in ([0,1] if case=="F" else [None]):
            learn = train if group is None else train[train.two==group]
            test = valid if group is None else valid[valid.two==group]
            model = CatBoostClassifier(loss_function="Logloss",iterations=80,depth=6,learning_rate=.1,
                                      random_seed=42,thread_count=2,verbose=False,allow_writing_files=False)
            model.fit(learn[cols],learn.target)
            scores[test.index]=model.predict(test[cols],prediction_type="RawFormulaVal")
        assert np.isfinite(scores).all()
        ranked=valid.assign(score=scores).sort_values("score",ascending=False,kind="stable")
        pred={q:[] for q in targets}
        pred.update({q:r.item_id.head(100).tolist() for q,r in ranked.groupby("request_id")})
        metrics = evaluate(targets,pred)
        results.append(dict(case=case,**summarize(metrics).to_dict()))
        print(results[-1],flush=True)
        save(pd.DataFrame(results),DEST/"pilot.parquet")


if __name__=="__main__":
    main()
