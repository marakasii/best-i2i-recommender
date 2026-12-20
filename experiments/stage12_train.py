"""CatBoost E на объединении восьми источников. Валидация только на дне 27."""
import json
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from catboost import CatBoostClassifier

from src.metrics import evaluate, summarize
from src.ranking_train import files
from .classifiers import design, batches
from .stage12_sources import ROOT, DEST, NAMES


def paths(day, smoke):
    parts = files(ROOT/f"day{day}")
    return [DEST/f"day{day}"/p.name for p in (parts[:1] if smoke else parts)]


def run(mode, *, experiment=None):
    smoke = mode=="smoke"
    days = [26,25,24] if mode=="full" else [26]
    folder = (experiment.folder if experiment else DEST)/mode
    folder.mkdir(exist_ok=True, parents=True)
    if (folder/"result.json").exists():
        print((folder/"result.json").read_text())
        return
    spec = design("E")
    cols = spec[1]
    cols.extend("rank_"+name for name in NAMES)
    if experiment:
        cols.extend(experiment.columns)
    def frames(day):
        if experiment:
            return experiment.frames(day, smoke, spec)
        return batches(day,"E",False,spec,paths=paths(day,smoke))
    model = CatBoostClassifier(iterations=4 if smoke else 300, depth=6, learning_rate=.1,
        random_seed=42, thread_count=4, loss_function="Logloss", train_dir=str(folder),
        verbose=10, save_snapshot=True, snapshot_interval=60, snapshot_file="state.cbsnapshot")
    path = folder/"model.cbm"
    schema = folder/"columns.json"
    if schema.exists() and json.loads(schema.read_text())!=cols:
        raise ValueError("Изменились признаки")
    schema.write_text(json.dumps(cols,indent=2))
    if path.exists():
        model.load_model(str(path))
    else:
        n = sum(pq.ParquetFile(p).metadata.num_rows for day in days for p in paths(day,smoke))
        if experiment and experiment.nine:
            n = experiment.size(days,smoke)
        print(mode,"Обучение",days,n,"строк",len(cols),"признаков")
        tmp = folder/"train.f32"
        x = np.memmap(tmp,dtype="float32",mode="w+",shape=(n,len(cols)),order="F")
        y = np.empty(n,dtype="uint8")
        offset = 0
        for day in days:
            for j,frame in enumerate(frames(day)):
                end = offset+len(frame)
                x[offset:end] = frame[cols].to_numpy(dtype="float32")
                y[offset:end] = frame.target
                offset = end
                if j%20==0:
                    print("Матрица",day,offset,"из",n)
            print(day,"готово",offset)
        assert offset==n and 0<y.sum()<n
        del frame
        spec[0].time = spec[0].day = None
        x.flush()
        model.fit(x,y)
        model.save_model(str(folder/"model.tmp"))
        (folder/"model.tmp").replace(path)
        del x,y
        tmp.unlink()
    q = pd.read_parquet(ROOT/"day27/queries.parquet")
    targets = dict(zip(q.request_id,q.targets.map(frozenset)))
    pred, hits = {}, {}
    for frame in frames(27):
        values = model.predict(frame[cols].to_numpy(dtype="float32"),prediction_type="RawFormulaVal",thread_count=4)
        ranked = frame.assign(score=values).sort_values("score",ascending=False,kind="stable")
        for r,rows in ranked.groupby("request_id",sort=False):
            assert r not in pred
            pred[r] = rows.item_id.head(100).tolist()
            hits[r] = int(rows.target.sum())/len(targets[r])
    if smoke:
        targets = {r:targets[r] for r in pred}
    assert pred.keys()==targets.keys()
    metrics = evaluate(targets,pred)
    metrics["pool_recall"] = pd.Series(hits)
    if experiment and not smoke:
        experiment.validate(metrics)
    metrics.to_parquet(folder/"metrics.parquet")
    result = summarize(metrics).to_dict()
    print(mode,len(metrics),result)
    (folder/"result.tmp").write_text(json.dumps(result,indent=2))
    (folder/"result.tmp").replace(folder/"result.json")


if __name__=="__main__":
    mode = sys.argv[1]
    assert mode in ("smoke","full","one")
    run(mode)
