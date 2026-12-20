"""15.2–15.6. Одинаковые признаки и гиперпараметры, меняется только отбор и вес строк."""
import json
import shutil
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from catboost import CatBoostClassifier

from .classifiers import DEST, ROOT, design, batches
from .mining import MODES, training_frames, prepare_oof
from .stage14_train import Behavior, VARIANTS, paired_delta
from .stage15 import OUT
from src.metrics import evaluate, summarize
from src.ranking_train import files

DAYS = (26,25,24)


def specification(variant):
    base, cols, encoding, levels = design("E")
    if variant != "E":
        extra = VARIANTS[variant]
        return Behavior(base,extra),cols+extra,encoding,levels
    return base,cols,encoding,levels


def capacity(mode):
    hard,random = MODES[mode]
    if random is None:
        return sum(pq.ParquetFile(p).metadata.num_rows for d in DAYS for p in files(ROOT/f"day{d}"))
    n = 0
    for d in DAYS:
        q = pd.read_parquet(ROOT/f"day{d}/queries.parquet",columns=["targets"])
        n += len(q)*(hard+random) + int(q.targets.map(len).sum())
    return n


def fit_sample(folder, cols, frames, limit, iterations=300):
    model = CatBoostClassifier(iterations=iterations,depth=6,learning_rate=.1,random_seed=42,
        thread_count=4,loss_function="Logloss",train_dir=str(folder),verbose=20,
        save_snapshot=True,snapshot_interval=30,snapshot_file="state.cbsnapshot")
    path = folder/"model.cbm"
    schema = folder/"columns.json"
    if schema.exists() and json.loads(schema.read_text()) != cols:
        raise ValueError("Изменились признаки")
    if path.exists():
        return model.load_model(str(path))
    schema.write_text(json.dumps(cols))
    tmp = folder/"train.f32"
    if shutil.disk_usage(folder).free + (tmp.stat().st_size if tmp.exists() else 0) < limit*len(cols)*4+2**31:
        raise RuntimeError("Недостаточно места для матрицы обучения")
    x = np.memmap(tmp,dtype="float32",mode="w+",shape=(limit,len(cols)),order="F")
    y = np.empty(limit,dtype="uint8")
    w = np.empty(limit,dtype="float32")
    n = 0
    try:
        for frame,weight in frames:
            end = n+len(frame)
            x[n:end] = frame[cols].to_numpy(dtype="float32")
            y[n:end] = frame.target
            w[n:end] = weight
            n = end
        count = int(y[:n].sum())
        if not 0<count<n:
            raise ValueError("Нужны оба класса")
        stats = dict(rows=n,positives=count,upweighted=int((w[:n]>1).sum()))
        print(stats,flush=True)
        (folder/"train.json").write_text(json.dumps(stats))
        model.fit(x[:n],y[:n],sample_weight=w[:n] if stats["upweighted"] else None)
        model.save_model(str(folder/"model.tmp"))
        (folder/"model.tmp").replace(path)
    finally:
        del x
        tmp.unlink(missing_ok=True)
    return model


def validate(model, cols, frames, q):
    pred = {}
    for frame in frames:
        scores = model.predict(frame[cols].to_numpy(dtype="float32"),
                               prediction_type="RawFormulaVal",thread_count=4)
        ranked = frame.assign(score=scores).sort_values("score",ascending=False,kind="stable")
        for r,part in ranked.groupby("request_id",sort=False):
            if r in pred:
                raise ValueError("Запрос разделён между блоками")
            pred[r] = part.item_id.head(100).tolist()
    if set(pred)!=set(q.index):
        raise ValueError("Проверка должна включать все запросы")
    return evaluate(q.targets.map(frozenset).to_dict(),pred)


def run(variant, mode):
    folder = OUT/"full"/variant/mode
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/"result.json").exists():
        return
    spec = specification(variant)
    def frames():
        for d in DAYS:
            print(mode,"день",d,flush=True)
            yield from training_frames(d,mode,spec=spec)
        # Освобождаем таблицы последнего среза до квантования матрицы.
        enrich = spec[0]
        if variant!="E":
            enrich.pairs = enrich.buyers = enrich.day = None
            enrich = enrich.base
        enrich.time = enrich.day = None
    start = time.monotonic()
    model = fit_sample(folder,spec[1],frames(),capacity(mode))
    q = pd.read_parquet(ROOT/"day27/queries.parquet").set_index("request_id")
    metrics = validate(model,spec[1],batches(27,"E",False,spec),q)
    metrics.to_parquet(folder/"metrics.parquet")
    ref = DEST/"full/E" if variant=="E" else DEST.parent/"stage14/full"/variant
    baseline = pd.read_parquet(ref/"metrics.parquet")
    result = {**summarize(metrics).to_dict(),**paired_delta(metrics,baseline,q.user_id),
              **json.loads((folder/"train.json").read_text()),"seconds":time.monotonic()-start}
    print(mode,result,flush=True)
    (folder/"result.tmp").write_text(json.dumps(result,indent=2))
    (folder/"result.tmp").replace(folder/"result.json")


if __name__=="__main__":
    variant,mode = sys.argv[1:]
    if mode in ("25","26"):
        prepare_oof(int(mode))
    else:
        run(variant,mode)
