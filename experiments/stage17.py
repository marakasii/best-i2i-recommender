"""День 27. Общие прогнозы для разбора признаков и смешивания ранжировщиков."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker, Pool

from .classifiers import design,batches,DEST,ROOT
from .profiles import save,TEMP
from .stage12_train import paths
from src.ranking_config import RANKS, PERSONAL, ITEM, USER

OUT = DEST.parent/"stage17"
MODELS = {"E":DEST/"full/E","Eight":DEST.parent/"stage12/full","Pair":DEST.parent/"pairlogit-3-extra"}
DAY = ROOT/"day27"
KEY = ["request_id","item_id"]


def load(name):
    folder = MODELS[name]
    if name=="Pair":
        model = CatBoostRanker().load_model(str(folder/"model.cbm"))
        return model,model.feature_names_
    model = CatBoostClassifier().load_model(str(folder/"model.cbm"))
    return model,json.loads((folder/"columns.json").read_text())


def scores(model,cols,f):
    if isinstance(model,CatBoostRanker):
        return model.predict(f[cols],thread_count=1)
    return model.predict(f[cols].to_numpy(dtype="float32"),prediction_type="RawFormulaVal",thread_count=1)


def collect():
    OUT.mkdir(exist_ok=True,parents=True)
    models = {n:load(n) for n in MODELS}
    ids = pd.read_parquet(DAY/"queries.parquet",columns=["request_id"]).request_id
    sample = ids.sample(n=10000,random_state=42)
    for i,f in enumerate(batches(27,"E",False,design("E"),paths=paths(27,False))):
        dest = OUT/f"scores-{i}.parquet"
        if dest.exists():
            continue
        result = f[KEY+["target"]].copy()
        result["Eight"] = scores(*models["Eight"],f)
        # Восьмёрка содержит весь пул E. Возвращаем счётчик к исходным пяти источникам.
        counts = f[RANKS].count(axis=1)
        base = f.loc[counts>0].copy()
        base["source_count"] = counts.loc[base.index]
        for name in ("E","Pair"):
            result.loc[base.index,name] = scores(*models[name],base)
        base["E"] = result.loc[base.index,"E"]
        view = base.loc[base.request_id.isin(sample)]
        random = view.groupby("request_id",sort=False).sample(n=1,random_state=42+i)
        ranked = view.sort_values("E",ascending=False,kind="stable")
        top = ranked.drop_duplicates("request_id")
        wrong = top.loc[top.target.eq(0)]
        positive = ranked.loc[ranked.target.eq(1)&ranked.request_id.isin(wrong.request_id)].drop_duplicates("request_id")
        wrong = wrong.loc[wrong.request_id.isin(positive.request_id)]
        sample_rows = pd.concat([random.assign(role="random"),wrong.assign(role="wrong"),
                                 positive.assign(role="positive")],ignore_index=True)
        save(sample_rows[KEY+["role","E","microcat_id",*models["E"][1]]],OUT/f"sample-{i}.parquet")
        # Выделяем уникальные попадания трёх списков Item2Vec, в том числе добор популярностью.
        hits = base.loc[base.target.eq(1),KEY+RANKS+["fallback_i2v","fallback_view54","fallback_message54"]]
        save(hits,OUT/f"hits-{i}.parquet")
        save(result,dest)
        if i%10==0:
            print("Блок",i,flush=True)
    (OUT/"count").write_text(str(i+1))


if __name__=="__main__":
    collect()
