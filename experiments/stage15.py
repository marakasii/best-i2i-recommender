"""15.1. Где теряется первая цель и кто занимает места перед ней на дне 27."""
import json
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from .classifiers import DEST, ROOT, batches, design
from .profiles import save
from src.metrics import DISCOUNTS
from src.ranking_config import RANKS

OUT = DEST.parent/"stage15"
MODEL = DEST/"full/E"


def score():
    cache = OUT/"validation-E"
    cache.mkdir(parents=True,exist_ok=True)
    spec = design("E")
    if json.loads((MODEL/"columns.json").read_text()) != spec[1]:
        raise ValueError("Изменились признаки E")
    model = CatBoostClassifier().load_model(str(MODEL/"model.cbm"))
    for i,frame in enumerate(batches(27,"E",False,spec)):
        path = cache/f"{i}.parquet"
        cols = ["request_id","item_id","target",*RANKS,"user_item_views","user_item_favorites"]
        rows = frame[cols].copy()
        rows["score"] = model.predict(frame[spec[1]].to_numpy(dtype="float32"),
                                     prediction_type="RawFormulaVal",thread_count=1)
        save(rows,path)
        if i%20==0:
            print("Блок",i,flush=True)
    (cache/"count").write_text(str(i+1))



def analyze():
    cache = OUT/"validation-E"
    q = pd.read_parquet(ROOT/"day27/queries.parquet").set_index("request_id")
    q["n_targets"] = q.targets.map(len)
    parts, groups = [], []
    for i in range(int((cache/"count").read_text())):
        f = pd.read_parquet(cache/f"{i}.parquet").sort_values("score",ascending=False,kind="stable")
        g = f.groupby("request_id",sort=False)
        f["position"] = g.cumcount()+1
        pos = f.target.eq(1)
        f["hit10"] = pos & f.position.le(10)
        f["dcg"] = np.where(f.hit10,1/np.log2(f.position+1),0)
        f["first"] = f.position.where(pos)
        f["last"] = f.position.where(pos)
        f["repeat"] = f.rank_history.notna()
        f["favorite"] = f.user_item_favorites.gt(0)
        f["multi"] = f[RANKS].count(axis=1).ge(2)
        stats = g.agg(pool=("target","size"),found=("target","sum"),first=("first","min"),
                      last=("last","max"),dcg=("dcg","sum"),top10=("hit10","sum"))
        parts.append(stats)
        # Сравниваем негативы только внутри запросов, где есть с чем их сравнить.
        eligible = f.request_id.map(stats.found).gt(0)
        neg = ~pos & eligible
        order = neg.groupby(f.request_id,sort=False).cumsum()
        for name,mask in {"positive":pos,"top20":neg & order.le(20),"rest":neg & order.gt(20),
                          "before_first":neg & (f.position < f.request_id.map(stats["first"])),
                          "top10_before_positive":neg & f.position.le(10) & (f.position < f.request_id.map(stats["last"]))}.items():
            sub = f.loc[mask,["repeat","favorite","multi"]]
            groups.append(dict(segment=name,n=len(sub),**sub.sum().to_dict()))
    q = q.join(pd.concat(parts),validate="one_to_one")
    metrics = pd.read_parquet(MODEL/"metrics.parquet")
    ideal = np.r_[0,np.cumsum(DISCOUNTS)]
    for c in ["pool","found","top10","dcg"]:
        q[c] = q[c].fillna(0)
    q["ndcg"] = q.dcg/ideal[q.n_targets.clip(upper=10)]
    q["oracle"] = ideal[q.found.clip(upper=10).astype(int)]/ideal[q.n_targets.clip(upper=10)]
    np.testing.assert_allclose(q.ndcg,metrics.loc[q.index,"NDCG@10"],atol=1e-12)
    cold = pd.read_parquet(DEST.parent/"cold/targets.parquet").groupby("request_id")
    np.testing.assert_array_equal(q.found,cold.found.sum().reindex(q.index))
    q["all_unseen"] = cold.unseen.all()
    q["any_unseen"] = cold.unseen.any()
    q["bucket"] = pd.cut(q["first"].fillna(np.inf),[0,1,5,10,20,40,100,1e8,np.inf],
                         labels=["1","2–5","6–10","11–20","21–40","41–100","101+","miss"])
    q["gap"] = (q.oracle-q.ndcg)/len(q)
    breakdown = q.groupby("bucket",observed=False).agg(queries=("pool","size"),gap=("gap","sum"))
    breakdown["share"] = breakdown.queries/len(q)
    signals = pd.DataFrame(groups).groupby("segment").sum()
    for col in ("repeat","favorite","multi"):
        signals[col] = signals[col]/signals.n
    missed = q.loc[q.found.eq(0)]
    summary = dict(queries=len(q),no_positive=len(missed),all_unseen=int(missed.all_unseen.sum()),
                   any_unseen=int(missed.any_unseen.sum()),ndcg=q.ndcg.mean(),oracle_pool=q.oracle.mean(),
                   partial_top10=int(((q.top10>0)&(q.top10<q.found.clip(upper=10))).sum()),
                   neg_first=int((q["first"]>1).sum()),found=int(q.found.sum()))
    save(q.drop(columns="targets").reset_index(),OUT/"queries.parquet")
    breakdown.to_csv(OUT/"positions.csv")
    signals.to_csv(OUT/"signals.csv")
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2))
    print(summary,breakdown,signals,sep="\n")


if __name__=="__main__":
    score()
    analyze()
