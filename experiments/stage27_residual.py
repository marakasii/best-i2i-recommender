"""27.3b. Обучение поправки к логитам по сигналам сессии, без замены Yeti65."""
import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from .stage27_train import OUT, SESSION, blocks
from .stage27_intervals import GAPS
from .stage25 import metrics, standardize
from .stage14_train import paired_delta

from inference.correction import CONTEXT, COLS


def read(day, path, extra):
    rows = pd.read_parquet(OUT/f"features{day}"/path.name,columns=SESSION + CONTEXT + extra)
    gaps = pd.read_parquet(OUT/f"gaps{day}"/path.name)
    assert rows.index.equals(gaps.index)
    return pd.concat([rows,gaps],axis=1)


def training_pool():
    train = pd.concat([read(day,path,["teacher","request_id","target"]).assign(day=day)
                       for day in (25,26) for path in blocks(day)], ignore_index=True)
    # ID запросов повторяются в разные дни. Каждая группа занимает смежные строки.
    group = train.groupby(["day","request_id"],sort=False).ngroup().to_numpy()
    assert (np.diff(group)>=0).all()
    pool = Pool(train[COLS], train.target,group_id=group,baseline=train.teacher.to_numpy(),thread_count=4)
    return pool


def fit():
    pool = training_pool()
    ranker = CatBoostRanker(loss_function="QuerySoftMax",depth=5,iterations=60,
                            learning_rate=.10,random_seed=42,thread_count=4,allow_writing_files=False)
    ranker.fit(pool, verbose=15)
    ranker.save_model(str(OUT/"correction.cbm"))
    return ranker


def run():
    ranker = fit()
    ref = pd.read_parquet(OUT.parent/"stage26/requests.parquet")
    frames = []
    for path in blocks(27):
        a = read(27,path,["request_id","position","target","baseline"]).sort_values(["request_id","position"])
        ids, start = np.unique(a.request_id,return_index=True)
        adj = ranker.predict(a[COLS],thread_count=2)
        old = standardize(a.baseline,start)
        scores = {}
        for scale in [0,.025,.05,.1,.2,.4,.8,1.]:
            scores[scale], recall = metrics(old+scale*adj,start,a.target.to_numpy(),ref.loc[ids,"total"].to_numpy())
            np.testing.assert_allclose(recall,ref.loc[ids,"yeti65_recall"])
        np.testing.assert_allclose(scores[0],ref.loc[ids,"yeti65"])
        frames.append(pd.DataFrame(scores,index=ids))
    scores = pd.concat(frames,verify_integrity=True).loc[ref.index]
    report(scores, ref)


def report(scores, ref):
    tune = ref.tune
    result = pd.DataFrame(dict(tune=scores[tune].mean(),check=scores[~tune].mean(),full=scores.mean()))
    best = result.tune.idxmax()
    def metric(k):
        return scores.loc[~tune,[k]].rename(columns={k:"NDCG@10"})
    delta = paired_delta(metric(best),metric(0),ref.user_id[~tune])
    print(result, best, delta)
    by_query = scores[best] - scores[0]
    changes = []
    for label, mask in [("tune", tune), ("check", ~tune)]:
        old, new = scores.loc[mask, 0], scores.loc[mask, best]
        buyer = ref.user_id[mask]
        largest = by_query[mask].groupby(buyer).sum().idxmax()
        changes.append(dict(split=label, scale=best, wins=(new>old).sum(), losses=(new<old).sum(),
                            gained=((old==0)&(new>0)).sum(), lost=((old>0)&(new==0)).sum(),
                            gain_on_new=new[old==0].sum(), loss_on_lost=old[new==0].sum(),
                            gain_on_shared=(new-old)[(new>0)&(old>0)].sum(),
                            delta_without_largest=(new-old)[buyer!=largest].mean()))
    pd.DataFrame(changes).to_csv(OUT/"changes.csv",index=False)
    result.to_csv(OUT/"correction.csv",index_label="scale")
    scores.columns = scores.columns.astype(str)
    scores.to_parquet(OUT/"correction.parquet")


if __name__=="__main__":
    run()
