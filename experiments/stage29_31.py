"""Последовательная проверка последних якорей, сигналов сессии и переходов к сообщению."""
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from src.data import DAY_US, TIME_COL as T
from .stage14_train import paired_delta
from .stage25 import metrics, standardize
from .stage27_residual import read, blocks, OUT, COLS
from .stage27_train import ROOT
from .stage29_31_features import (KEY, PAIR, SESSION, GRAPH, last_anchors, session_features,
                                 transitions, graph_features)

DEST = Path("artifacts/experiments/stage29_31")
MODES = {"all": [], "last": [], "weighted": [], "sequence": SESSION,
         "graph": GRAPH, "sequence_graph": SESSION+GRAPH}


def write(frame, path):
    tmp = path.with_suffix(".partial")
    frame.to_parquet(tmp)
    tmp.replace(path)


def queries(day):
    path = DEST/f"queries{day}.parquet"
    if not path.exists():
        q = pd.read_parquet(ROOT/f"day{day}/queries.parquet").set_index("request_id")
        write(q.join(last_anchors(q, (day-28)*DAY_US)), path)
    return pd.read_parquet(path)


def extra(day, name):
    folder = DEST/f"{name}{day}"
    folder.mkdir(exist_ok=True)
    missing = [p for p in blocks(day) if not (folder/p.name).exists()]
    if not missing:
        return
    q = queries(day)
    cutoff = (day-28)*DAY_US
    ev = pd.read_parquet(OUT.parent/"stage14/events.parquet", filters=[
        (T,">=",cutoff-DAY_US), (T,"<",cutoff)])
    if name == "sequence":
        table = session_features(ev, cutoff)
    else:
        views = ev[ev.kind.eq(1)].sort_values(T, ascending=False).drop_duplicates(PAIR)
        views = views[views.item_id.ne(views.join(q[q["last"]].set_index(KEY).anchor_item_id, on=KEY).anchor_item_id)]
        views["pos"] = views.groupby(KEY).cumcount()
        recent = views[views.pos.lt(5)].pivot(index=KEY, columns="pos", values="item_id")
        graph = transitions(cutoff)
    for path in missing:
        rows = pd.read_parquet(OUT/f"features{day}"/path.name,columns=["request_id","item_id"])
        ctx = q.loc[rows.request_id].reset_index(drop=True)
        if name == "sequence":
            keys = pd.MultiIndex.from_frame(ctx[KEY].assign(item_id=rows.item_id))
            features = table.reindex(keys).reset_index(drop=True)
        else:
            features = graph_features(rows, ctx, graph, recent)
        write(features, folder/path.name)
    print("Признаки", name, day, len(missing), flush=True)


def frame(day, path, mode, columns):
    rows = read(day,path,columns)
    extras = MODES[mode]
    for name, cols in (("sequence",SESSION), ("graph",GRAPH)):
        if set(cols).issubset(extras):
            part = pd.read_parquet(DEST/f"{name}{day}"/path.name)
            assert part.index.equals(rows.index)
            rows = rows.join(part)
    return rows


def train(mode):
    path = DEST/f"{mode}.cbm"
    if path.exists():
        return
    parts = []
    for day in (25,26):
        q = queries(day)
        for block in blocks(day):
            a = frame(day,block,mode,["request_id","teacher","target"])
            if mode not in ("all","weighted"):
                a = a[a.request_id.map(q["last"])]
            if not a.empty:
                a = a.assign(day=day)
                a["weight"] = a.request_id.map(q.query_weight) if mode=="weighted" else 1.
                parts.append(a)
    a = pd.concat(parts,ignore_index=True)
    del parts
    group = a.groupby(["day","request_id"],sort=False).ngroup().to_numpy()
    assert (np.diff(group)>=0).all()
    pool = Pool(a[COLS+MODES[mode]], a.target, group_id=group,
                group_weight=a.weight.to_numpy(),baseline=a.teacher.to_numpy(),thread_count=2)
    print("Обучение",mode,len(a),int(a.target.sum()),flush=True)
    del a
    model = CatBoostRanker(loss_function="QuerySoftMax",depth=5,iterations=60,
                            learning_rate=.10,random_seed=42,thread_count=2,allow_writing_files=False)
    model.fit(pool,verbose=20)
    tmp = path.with_suffix(".partial")
    model.save_model(str(tmp))
    tmp.replace(path)


def report(modes):
    q = queries(27)
    ref = pd.read_parquet(OUT.parent/"stage26/requests.parquet").loc[q.index[q["last"]]]
    names = [name for name in ("extra75","yeti65","mlp","E","pair","yeti","lambda","trees") if name in ref]
    scores = ref[names].copy()
    scores["yeti28"] = pd.read_parquet(OUT/"correction.parquet")["0.8"]
    models = {n: CatBoostRanker().load_model(str(DEST/f"{n}.cbm")) for n in modes}
    parts = []
    for path in blocks(27) if models else ():
        mode = "sequence_graph" if "sequence_graph" in models else next(reversed(models))
        a = frame(27,path,mode,["request_id","position","target","baseline"])
        a = a[a.request_id.isin(ref.index)].sort_values(["request_id","position"])
        if a.empty:
            continue
        ids,start = np.unique(a.request_id,return_index=True)
        b = standardize(a.baseline,start)
        result = {}
        for name,model in models.items():
            delta = model.predict(a[model.feature_names_],thread_count=2)
            for scale in (.2,.4,.8):
                ndcg, recall = metrics(b+scale*delta,start,a.target.to_numpy(),ref.loc[ids,"total"].to_numpy())
                np.testing.assert_allclose(recall, ref.loc[ids,"yeti65_recall"])
                result[f"{name}_{scale}"] = ndcg
        parts.append(pd.DataFrame(result,index=ids))
    if parts:
        new = pd.concat(parts,verify_integrity=True).reindex(ref.index)
        np.testing.assert_allclose(new.isna().sum(),0)
        scores = scores.join(new)
    tune = ref.tune
    result = pd.DataFrame({"tune":scores[tune].mean(),"check":scores[~tune].mean(),"full":scores.mean()})
    def values(n):
        return scores.loc[~tune,[n]].rename(columns={n:"NDCG@10"})
    for n in scores:
        d = paired_delta(values(n),values("yeti65"),ref.user_id[~tune])
        result.loc[n,["delta_check","lo95","hi95"]] = [d["delta"],*d["ci95"]]
    result.to_csv(DEST/f"comparison_{len(modes)}.csv", index_label="model")
    print("Запросов",len(ref),"tune",tune.sum(),"check",(~tune).sum(),flush=True)
    print(result.round(6).sort_values("tune",ascending=False).to_string(),flush=True)


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    report([])
    for modes in (["all","last","weighted"], ["sequence"], ["graph","sequence_graph"]):
        for name in ("sequence","graph"):
            if name in modes:
                for day in (25,26,27):
                    extra(day,name)
        for mode in modes:
            train(mode)
        ready = [n for n in MODES if (DEST/f"{n}.cbm").exists()]
        report(ready)


if __name__ == "__main__":
    main()
