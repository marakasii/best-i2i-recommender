"""Сравнение B–F на исходном пуле 6.6. Каждый запуск живёт в отдельном процессе."""
import argparse
import fcntl
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from catboost import CatBoostClassifier

from .category import PERSONAL
from .profiles import CAT, OUT, ROOT, Extra
from .ranker import BASE
from src.metrics import evaluate, summarize
from src.ranking_train import files

DEST = OUT.parent / "classifiers"


def context(day):
    rows = pd.read_parquet(OUT / f"context-{day}.parquet").set_index("request_id")
    assert rows.index.is_unique
    return rows


def design(case):
    enrich = Extra()
    cols = BASE + enrich.columns
    if case != "B":
        cols += PERSONAL
    # Для F две константы внутри каждой отдельной модели не нужны.
    if case in "DEF":
        cols = [c for c in cols if not c.startswith("cluster_")]
    encoding = {"D": "six", "E": CAT}.get(case)
    levels = sorted(enrich.profiles[CAT].unique()) if case == "E" else range(6)
    if encoding:
        cols += [f"{encoding}_{v}" for v in levels]
    return enrich, cols, encoding, levels


def batches(day, case, smoke, spec, group=None, *, paths=None):
    enrich, cols, encoding, levels = spec
    ctx = context(day)
    if encoding:
        for v in levels:
            ctx[f"{encoding}_{v}"] = (ctx[encoding] == v).astype("float32")
    selected = ctx if group is None else ctx.loc[ctx.two.eq(group)]
    for path in (files(ROOT / f"day{day}") if paths is None else paths):
        rows = pd.read_parquet(path)
        if group is not None:
            rows = rows.loc[rows.request_id.isin(selected.index)]
        if rows.empty:
            continue
        if smoke:
            mask = rows.request_id.map(ctx.two)
            rows = rows[rows.request_id.isin(rows.groupby(mask).request_id.unique().map(lambda a: a[:40]).explode())]
        frame = enrich(day, rows).join(ctx, on="request_id", validate="many_to_one")
        if frame.two.isna().any():
            raise ValueError("Нет профиля для части запросов")
        yield frame
        if smoke and frame.target.nunique() == 2:
            break


def fit(folder, case, smoke, spec, group, *, train_days=None):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "model.cbm"
    cols = spec[1]
    model = CatBoostClassifier(iterations=4 if smoke else 300, depth=6, learning_rate=.1,
        random_seed=42, thread_count=4, loss_function="Logloss", train_dir=str(folder),
        verbose=20, save_snapshot=True, snapshot_interval=30, snapshot_file="state.cbsnapshot")
    if path.exists():
        if json.loads((folder/"columns.json").read_text()) != cols:
            raise ValueError("Изменились признаки")
        model.load_model(str(path))
        return model
    days = list(train_days) if train_days is not None else ([26] if smoke else [26,25,24])
    # Матрица на диске позволяет ОС освободить память после квантования.
    limit = sum(pq.ParquetFile(p).metadata.num_rows for d in days for p in files(ROOT / f"day{d}"))
    tmp = folder / "train.f32"
    x = np.memmap(tmp, dtype="float32", mode="w+", shape=(limit, len(cols)), order="F")
    y = np.empty(limit, dtype="uint8")
    n = 0
    for day in days:
        for frame in batches(day, case, smoke, spec, group):
            end = n+len(frame)
            x[n:end] = frame[cols].to_numpy(dtype="float32")
            y[n:end] = frame.target
            n = end
        print(case, group, day, f"{n:,} строк, {len(cols)} признаков", flush=True)
    spec[0].time = None
    spec[0].day = None
    if not smoke and group is None:
        assert n == limit
    assert 0 < y[:n].sum() < n
    (folder/"columns.json").write_text(json.dumps(cols))
    model.fit(x[:n], y[:n])
    model.save_model(str(folder/"model.tmp"))
    (folder/"model.tmp").replace(path)
    del x
    tmp.unlink()
    return model


def run(case, smoke):
    folder = DEST / ("smoke" if smoke else "full") / case
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/"result.json").exists():
        return
    spec = design(case)
    cols = spec[1]
    if case == "F":
        models = {i: fit(folder / str(i), case, smoke, spec, i) for i in [0,1]}
    else:
        models = {None: fit(folder, case, smoke, spec, None)}
    queries = pd.read_parquet(ROOT / "day27/queries.parquet")
    targets = dict(zip(queries.request_id, queries.targets.map(frozenset)))
    pred = {}
    for frame in batches(27, case, smoke, spec):
        routes = frame.groupby("two") if case == "F" else [(None,frame)]
        for key, part in routes:
            scores = models[key].predict(part[cols].to_numpy(dtype="float32"),
                                         prediction_type="RawFormulaVal", thread_count=4)
            ranked = part.assign(score=scores).sort_values("score", ascending=False, kind="stable")
            for q, rows in ranked.groupby("request_id", sort=False):
                assert q not in pred
                pred[q] = rows.item_id.head(100).tolist()
    if smoke:
        targets = {q:targets[q] for q in pred}
    assert pred.keys() <= targets.keys()
    metrics = evaluate(targets, {q:pred.get(q,[]) for q in targets})
    metrics = metrics.join(context(27)[["two","six"]], validate="one_to_one")
    assert metrics.two.notna().all()
    metrics.to_parquet(folder/"metrics.parquet")
    result = summarize(metrics.drop(columns=["two","six"])).to_dict()
    print(case, len(metrics), result)
    (folder/"result.tmp").write_text(json.dumps(result, indent=2))
    (folder/"result.tmp").replace(folder/"result.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--case", choices=list("BCDEF"))
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.case:
        run(args.case, args.smoke)
    else:
        DEST.mkdir(exist_ok=True)
        with (DEST / "lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for letter in "BCDEF":
                subprocess.run([sys.executable, "-u", "-m", "experiments.classifiers", "--case", letter]
                               + (["--smoke"] if args.smoke else []), check=True)
