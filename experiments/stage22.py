"""22. Сравнение функций потерь на общем пуле пяти источников."""
import argparse
import fcntl
import gc
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker

from .classifiers import batches, design
from .profiles import Extra
from .ranker import BASE, ROOT, OUT, training_parts, pool
from .stage17_ensemble import metric, order, z
from .stage18 import compare, BLEND

DEST = OUT/"stage22"
LOSSES = {"lambda": "LambdaMart:metric=NDCG", "yeti": "YetiRank:mode=NDCG;top=10",
          "softmax": "QuerySoftMax", "pair": "PairLogit"}
METRICS = ["NDCG@10", "Recall@100", "Oracle NDCG@10"]


def fit(folder, names, stage):
    smoke = stage == "smoke"
    full = stage == "full"
    columns = BASE + Extra().columns
    train = None
    for name in names:
        dest = folder/name
        dest.mkdir(exist_ok=True, parents=True)
        if (dest/"model.cbm").exists():
            continue
        if train is None:
            parts = training_parts([26,25,24] if full else [26], smoke)
            train = pool(parts, columns, Extra())
            gc.collect()
        print(time.ctime(), stage, name, flush=True)
        model = CatBoostRanker(loss_function=LOSSES[name], iterations=3 if smoke else 300 if full else 100,
                               learning_rate=.1, depth=6, random_seed=42, thread_count=3,
                               train_dir=str(dest), save_snapshot=True, snapshot_interval=60,
                               snapshot_file="state.cbsnapshot", verbose=10)
        model.fit(train)
        model.save_model(str(dest/"model.tmp"))
        (dest/"model.tmp").replace(dest/"model.cbm")


def evaluate(names, stage):
    folder = DEST/stage
    models = {n: CatBoostRanker().load_model(str(folder/n/"model.cbm")) for n in names}
    spec = design("E")
    classifier = CatBoostClassifier().load_model(str(OUT/"classifiers/full/E/model.cbm"))
    columns = BASE + Extra().columns
    if any(m.feature_names_ != columns for m in models.values()):
        raise ValueError("Разные признаки ранжировщиков")
    if json.loads((OUT/"classifiers/full/E/columns.json").read_text()) != spec[1]:
        raise ValueError("Изменились признаки E")
    q = pd.read_parquet(ROOT/"day27/queries.parquet").set_index("request_id")
    sizes = q.targets.map(len).to_dict()
    records = {key: [] for n in names for key in (n, "E+"+n)}
    seen = set()
    for i, frame in enumerate(batches(27,"E",False,spec)):
        x = frame[columns].astype("float32")
        logits = classifier.predict(frame[spec[1]].to_numpy(dtype="float32"),
                                    prediction_type="RawFormulaVal",thread_count=2)
        preds = {n: m.predict(x,thread_count=2) for n,m in models.items()}
        y = frame.target.to_numpy()
        for r, idx in frame.groupby("request_id",sort=False).indices.items():
            if r in seen:
                raise ValueError("Запрос оказался в нескольких блоках")
            seen.add(r)
            e = z(logits[idx])
            # Знаменатель учитывает все цели запроса, включая пропущенные генераторами.
            for n, scores in preds.items():
                s = scores[idx]
                for label, values in ((n,s),("E+"+n,e+z(s))):
                    records[label].append((r,*metric(y[idx], order(values), sizes[r])))
        if stage == "smoke" and i == 1:
            break
        if i % 20 == 0:
            print("Проверено", len(seen), flush=True)
    if stage != "smoke" and seen != set(q.index):
        raise ValueError("Неполная валидация")
    owners = q.loc[q.index.isin(seen),"user_id"]
    ref = pd.read_parquet(OUT/"stage17/ndcg.parquet",columns=[BLEND])[BLEND].loc[owners.index]
    results = []
    for name, rows in records.items():
        scores = pd.DataFrame(rows,columns=["request_id",*METRICS]).set_index("request_id")
        scores.to_parquet(folder/f"{name}.parquet")
        results.append((name,scores["NDCG@10"],scores["Recall@100"].mean()))
    table = compare(owners,ref,results)
    print(table.round(6).to_string(),flush=True)
    table.to_csv(folder/"comparison.tmp")
    (folder/"comparison.tmp").replace(folder/"comparison.csv")


def experiment(stage, names):
    folder = DEST/stage
    fit(folder,names,stage)
    gc.collect()
    evaluate(names,stage)


def queue():
    DEST.mkdir(exist_ok=True,parents=True)
    with (DEST/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        for path in (OUT/"stage14/run.lock", Path("artifacts/inference/day28/generate.lock")):
            if path.exists():
                print(time.ctime(),"Ожидание",path,flush=True)
                with path.open() as previous:
                    fcntl.flock(previous,fcntl.LOCK_SH)
        if not Path("artifacts/inference/day28/candidates/ready").is_file():
            print("ВНИМАНИЕ: нет маркера готовности 16.5. Проверь generate.log.",flush=True)
        # Отдельные процессы возвращают память после пилота и полного обучения.
        def run(stage, names):
            if not (DEST/stage/"comparison.csv").exists():
                subprocess.run([sys.executable,"-u","-m","experiments.stage22","--stage",stage,
                                "--models",*names], check=True)
        run("pilot",list(LOSSES))
        pilot = pd.read_csv(DEST/"pilot/comparison.csv",index_col=0)
        # Полный PairLogit уже есть. Отбираем один новый лосс по NDCG отдельной модели.
        best = pilot.loc[[n for n in LOSSES if n!="pair"],"NDCG@10"].idxmax()
        print(time.ctime(),"Полный прогон",best,flush=True)
        run("full",[best])
        config = json.loads(Path("configs/ensemble.json").read_text())
        config["pair_model"] = str(DEST/"full"/best/"model.cbm")
        (DEST/"ensemble.json").write_text(json.dumps(config,indent=2))
        print(time.ctime(),"Этап 22 завершён. Сравни full/comparison.csv с базовым ансамблем.",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=["smoke","pilot","full","queue"],default="smoke")
    p.add_argument("--models",nargs="+",choices=LOSSES)
    args = p.parse_args()
    if args.stage=="queue":
        queue()
    else:
        experiment(args.stage,args.models or list(LOSSES))
