"""17.3. Перестановка признаков без изменения состава кандидатов, модели и меток."""
import argparse
import json
import numpy as np
import pandas as pd

from src.metrics import DISCOUNTS
from src.ranking_train import files
from src.ranking_config import USER
from .classifiers import design, context
from .stage17 import DAY, MODELS, OUT, load
from .stage17_features import family

D = np.array([*DISCOUNTS,0.])
IDEAL = np.r_[0,np.cumsum(DISCOUNTS)]


def prepare(folder,n,seed):
    # Один и тот же поднабор полных запросов во всех экспериментах.
    q = pd.read_parquet(DAY/"queries.parquet").sample(n=n,random_state=seed).set_index("request_id")
    spec,cols,encoding,levels = design("E")
    ctx = context(27)
    for v in levels:
        ctx[f"{encoding}_{v}"] = ctx[encoding].eq(v).astype("float32")
    data = []
    for path in files(DAY):
        raw = pd.read_parquet(path,use_threads=False)
        sub = raw.loc[raw.request_id.isin(q.index)]
        if len(sub):
            data.append(spec(27,sub).join(ctx,on="request_id")[["request_id","item_id","target",*cols]])
    del spec
    frame = pd.concat(data,ignore_index=True).sort_values("request_id",kind="stable",ignore_index=True)
    assert not frame.duplicated(["request_id","item_id"]).any()
    assert set(frame.request_id)==set(q.index)
    frame.to_parquet(folder/"sample.tmp",index=False)
    (folder/"sample.tmp").replace(folder/"sample.parquet")
    print("Кандидатов",len(frame),flush=True)


def donor_map(q,unit,rng):
    # Позиция донора в таблице запросов. Все якоря одного покупателя получают один профиль.
    keys = {"user":["user_id"],"category":["microcat_id"],"context":["user_id","microcat_id"]}[unit]
    unique = q.reset_index(drop=True).reset_index().drop_duplicates(keys)
    donors = unique["index"].to_numpy().copy()
    if unit=="context":
        for idx in unique.groupby("microcat_id").indices.values():
            donors[idx] = rng.permutation(donors[idx])
    else:
        rng.shuffle(donors)
    return q[keys].merge(unique[keys].assign(donor=donors),on=keys,sort=False,
                         validate="many_to_one").donor.to_numpy()


def within(starts,ends,rng):
    index = np.arange(ends[-1])
    for a,b in zip(starts,ends):
        rng.shuffle(index[a:b])
    return index


def ndcg(scores,positive,starts,ends,counts):
    # Нужны только ранги целей. При равном скоре побеждает более ранняя строка.
    dcg = np.zeros(len(starts))
    for j in positive:
        k = np.searchsorted(ends,j,side="right")
        a,b = starts[k],ends[k]
        rank = np.count_nonzero(scores[a:b]>scores[j])+np.count_nonzero(scores[a:j]==scores[j])
        dcg[k] += D[min(rank,10)]
    return dcg/IDEAL[np.minimum(counts,10)]


def plans(cols):
    groups = {}
    for c in cols:
        key = family(c)
        if c in USER:
            key = "Общий профиль покупателя"
        elif c.startswith("uc_"):
            key = "Покупатель × микрокатегория"
        groups.setdefault(key,[]).append(c)
    units = {"Общий профиль покупателя":"user","Покупатель × микрокатегория":"context",
             "Микрокатегория":"category"}
    assert sorted(sum(groups.values(),[]))==sorted(cols)
    for name,features in groups.items():
        yield name,features,units.get(name,"within")
    yield "user_views",["user_views"],"user"
    yield "user_views (контроль)",["user_views"],"within"
    for c in ["views_3d","history_score","rank_history","user_item_favorites","covis_score","cosine_i2v"]:
        yield c,[c],"within"
    yield "uc_messages",["uc_messages"],"context"


def run(folder,repeats,seed):
    model,cols = load("E")
    f = pd.read_parquet(folder/"sample.parquet",use_threads=False)
    starts = np.flatnonzero(~f.request_id.duplicated())
    ends = np.r_[starts[1:],len(f)]
    q = pd.read_parquet(DAY/"queries.parquet").set_index("request_id").loc[f.request_id.iloc[starts]]
    counts = q.targets.map(len).to_numpy()
    pos = np.flatnonzero(f.target.to_numpy())
    x = np.asfortranarray(f[cols].to_numpy(dtype="float32"))
    del f
    # При отсутствии цели в пуле NDCG равен нулю при любой перестановке.
    found = np.zeros(len(q),bool)
    found[np.searchsorted(ends,pos,side="right")] = True
    active = np.repeat(found,ends-starts)
    active_x = np.asfortranarray(x[active])
    def measure():
        scores = np.zeros(len(x))
        scores[active] = model.predict(active_x.view(),prediction_type="RawFormulaVal",thread_count=1)
        return ndcg(scores,pos,starts,ends,counts)
    baseline = measure()
    reference = pd.read_parquet(MODELS["E"]/"metrics.parquet").loc[q.index,"NDCG@10"]
    np.testing.assert_allclose(baseline,reference.to_numpy(),atol=1e-12)
    print("NDCG@10",baseline.mean(),"запросов",len(q),"с целью",found.sum(),flush=True)
    results = []
    pairs = pd.DataFrame({"user_id":q.user_id,"baseline":baseline})
    for i,(name,features,unit) in enumerate(plans(cols)):
        path = folder/f"trial-{i}.npy"
        columns = [cols.index(c) for c in features]
        if not path.exists():
            trials = []
            for j in range(repeats):
                rng = np.random.default_rng(seed+j)
                if unit=="within":
                    donor = within(starts,ends,rng)[active]
                else:
                    mapping = donor_map(q,unit,rng)
                    donor = np.repeat(starts[mapping[found]],(ends-starts)[found])
                for c in columns:
                    active_x[:,c] = x[donor,c]
                trials.append(measure())
            for c in columns:
                active_x[:,c] = x[active,c]
            with path.with_suffix(".tmp").open("wb") as file:
                np.save(file,trials)
            path.with_suffix(".tmp").replace(path)
        trials = np.load(path)
        drop = baseline-trials
        if name=="user_views (контроль)":
            np.testing.assert_array_equal(drop,0)
        pairs[name] = drop.mean(axis=0)
        results.append(dict(feature=name,unit=unit,columns=len(columns),ndcg=trials.mean(),
                            drop=drop.mean(),sd=drop.mean(axis=1).std(ddof=1),
                            changed=np.mean(np.abs(drop)>1e-12)))
        print(name,round(drop.mean(),7),flush=True)
    pairs.to_parquet(folder/"deltas.parquet")
    pd.DataFrame(results).to_csv(folder/"importance.csv",index=False)
    (folder/"summary.json").write_text(json.dumps(dict(baseline=baseline.mean(),requests=len(q),
        users=q.user_id.nunique(),rows=len(x),found=int(found.sum()),seed=seed,repeats=repeats),indent=2))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--requests",type=int,default=5000)
    p.add_argument("--repeats",type=int,default=5)
    p.add_argument("--seed",type=int,default=42)
    a = p.parse_args()
    if a.repeats<2 or a.requests<1:
        p.error("Нужны хотя бы один запрос и два повтора")
    folder = OUT/f"permutation-{a.requests}-{a.repeats}-{a.seed}"
    folder.mkdir(exist_ok=True,parents=True)
    if not (folder/"sample.parquet").exists():
        prepare(folder,a.requests,a.seed)
    run(folder,a.repeats,a.seed)
