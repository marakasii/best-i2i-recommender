"""17.2. Сравнение ранжировщиков на дне 27. Ключ пары — запрос и объявление."""
import json
import numpy as np
import pandas as pd

from .stage17 import OUT, MODELS, DAY, KEY
from .stage14_train import paired_delta
from src.metrics import DISCOUNTS, summarize

WEIGHTS = (.25,.5,.75)
D = np.asarray(DISCOUNTS)
IDEAL = np.r_[0,D.cumsum()]


def order(scores):
    return np.argsort(-scores,kind="stable")


def ranks(index):
    r = np.empty(len(index),dtype=np.int32)
    r[index] = np.arange(1,len(index)+1)
    return r


def z(x):
    return (x-x.mean())/(x.std() or 1.)


def blends(e,p,b,common):
    """E и Pair доступны только на первых пяти источниках, Eight — на всём объединении."""
    ie,ip,ib = map(order,(e,p,b))
    a,v,w = map(ranks,(ie,ip,ib))
    yield "E",common[ie],a
    yield "Pair",common[ip],v
    yield "Eight",ib,w
    ze,zp = z(e),z(p)
    for weight in WEIGHTS:
        yield f"E+Pair z {weight}",common[order(weight*ze+(1-weight)*zp)],None
        # Обе модели Logloss. У новых кандидатов остаётся только логит Eight.
        both = b.copy()
        both[common] = weight*e+(1-weight)*b[common]
        yield f"E+Eight logit {weight}",order(both),None
    for k in (10,60):
        vote = 1/(k+a)
        yield f"E+Pair RRF {k}",common[order(vote+1/(k+v))],None
        union = 1/(k+w)
        union[common] += vote
        yield f"E+Eight RRF {k}",order(union),None
        union[common] += 1/(k+v)
        yield f"All RRF {k}",order(union),None


def metric(target,idx,n):
    y = target[idx[:100]]
    hits = int(y.sum())
    ideal = IDEAL[min(10,n)]
    return y[:10]@D[:min(10,len(y))]/ideal,hits/n,IDEAL[min(10,hits)]/ideal


def evaluate():
    q = pd.read_parquet(DAY/"queries.parquet").set_index("request_id")
    sizes = q.targets.map(len).to_dict()
    records = {}
    diagnostics = []
    for i in range(int((OUT/"count").read_text())):
        f = pd.read_parquet(OUT/f"scores-{i}.parquet")
        if f.duplicated(KEY).any() or not f.E.isna().equals(f.Pair.isna()):
            raise ValueError("Разные пулы или дубли пар")
        arrays = [f[c].to_numpy() for c in ["target","E","Pair","Eight"]]
        for r,ix in f.groupby("request_id",sort=False).indices.items():
            y,ee,pp,b = (x[ix] for x in arrays)
            common = np.flatnonzero(np.isfinite(ee))
            e,p = ee[common],pp[common]
            original = {}
            for name,idx,rank in blends(e,p,b,common):
                records.setdefault(name,[]).append((r,*metric(y,idx,sizes[r])))
                if rank is not None:
                    original[name] = idx[:10],rank
            first,a = original["E"]
            for name in ("Eight","Pair"):
                other,ranks_b = original[name]
                # Ранговая корреляция на пересечении с повторным ранжированием внутри него.
                br = ranks_b if name=="Pair" else ranks(order(b[common]))
                n = len(a)
                rho = 1-6*np.square(a.astype(float)-br).sum()/(n*(n*n-1)) if n>1 else np.nan
                shared = len(set(first)&set(other))/max(1,len(first))
                diagnostics.append((r,name,rho,shared,first[0]==other[0]))
        if i%20==0:
            print("Сравнение",i,flush=True)
    stats = {}
    for name,values in records.items():
        df = pd.DataFrame(values,columns=["request_id","NDCG@10","Recall@100","Oracle NDCG@10"])
        df = df.set_index("request_id")
        assert df.index.is_unique and set(df.index)==set(q.index)
        df = df.loc[q.index]
        if name in MODELS:
            saved = pd.read_parquet(MODELS[name]/"metrics.parquet")
            np.testing.assert_allclose(df,saved.loc[q.index,df.columns],atol=1e-12)
        stats[name] = df
    diag = pd.DataFrame(diagnostics,columns=["request_id","model","spearman","overlap10","same_top1"])
    return stats,diag,q.user_id


def report(stats,diag,owners):
    # Один покупатель целиком в одной половине. Это внутренняя проверка, а не новый временной срез.
    users = np.random.default_rng(42).permutation(owners.unique())
    tune = owners.isin(users[:len(users)//2])
    ref = stats["E"]
    table = pd.DataFrame({name:summarize(frame) for name,frame in stats.items()}).T
    ndcg = pd.DataFrame({name:f["NDCG@10"] for name,f in stats.items()})
    ndcg.to_parquet(OUT/"ndcg.parquet")
    table["tune"] = ndcg[tune].mean()
    table["check"] = ndcg[~tune].mean()
    table["delta"] = table["NDCG@10"]-table.loc["E","NDCG@10"]
    table.to_csv(OUT/"models.csv")
    winner = table.drop(index=list(MODELS)).tune.idxmax()
    result = paired_delta(stats[winner][~tune],ref[~tune],owners[~tune])
    result.update(winner=winner,tune=int(tune.sum()),check=int((~tune).sum()),
                  oracle_switch=float(ndcg[list(MODELS)].max(axis=1).mean()))
    (OUT/"selection.json").write_text(json.dumps(result,indent=2))
    comparison = diag.groupby("model")[["spearman","overlap10","same_top1"]].mean()
    for name in comparison.index:
        a,b = ndcg.E,ndcg[name]
        for key,mask in {"wins":b>a+1e-12,"losses":b<a-1e-12,
                         "rescued":(a==0)&(b>0),"lost":(a>0)&(b==0)}.items():
            comparison.loc[name,key] = mask.sum()
        comparison.loc[name,"oracle_switch"] = np.maximum(a,b).mean()
    comparison.to_csv(OUT/"comparison.csv")
    print(table.round(7).to_string(),comparison.to_string(),result,sep="\n")


if __name__=="__main__":
    report(*evaluate())
