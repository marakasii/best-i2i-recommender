"""Обучение одного классификатора и оценка на полных группах запросов."""
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from catboost import CatBoostClassifier

from .metrics import evaluate, summarize
from .ranking_config import EXPERIMENTS


def files(folder):
    return [folder / name for name in (folder / "files.txt").read_text().splitlines()]


def matrix(parts, columns, check):
    # Один массив, без второй полной копии при concat и преобразовании типов.
    size = sum(pq.ParquetFile(path).metadata.num_rows for path in parts)
    print(f"Train · {size:,} строк, {len(columns)} признаков", flush=True)
    x = np.empty((size, len(columns)), dtype="float32", order="F")
    y = np.empty(size, dtype="uint8")
    offset = 0
    for path in parts:
        check()
        frame = pd.read_parquet(path, columns=columns + ["target"])
        end = offset + len(frame)
        x[offset:end] = frame[columns].to_numpy()
        y[offset:end] = frame.target
        offset = end
    return x, y


def validate(model, folder, columns, check):
    queries = pd.read_parquet(folder / "queries.parquet")
    # Все цели входят в знаменатель, даже когда их нет в пуле.
    targets = dict(zip(queries.request_id, queries.targets.map(frozenset)))
    predictions = {q: [] for q in targets}
    for path in files(folder):
        check()
        frame = pd.read_parquet(path, columns=columns + ["request_id", "item_id"])
        frame["score"] = model.predict(frame[columns].to_numpy(), prediction_type="RawFormulaVal", thread_count=4)
        ranked = frame.sort_values("score", ascending=False, kind="stable")
        for q, group in ranked.groupby("request_id", sort=False):
            predictions[q] = group.item_id.head(100).tolist()
    return summarize(evaluate(targets, predictions)).to_dict()


def train(root, name, count, smoke, check):
    folder = root / f"{name}-{count}"
    folder.mkdir(exist_ok=True)
    days = [26, 25, 24][:count]
    columns = EXPERIMENTS[name]
    parts = [path for day in days for path in files(root / f"day{day}")]
    path = folder / "model.cbm"
    model = CatBoostClassifier(iterations=10 if smoke else 300, depth=6, learning_rate=0.1,
                               random_seed=42, thread_count=4, loss_function="Logloss",
                               train_dir=str(folder), verbose=25, save_snapshot=True,
                               snapshot_interval=1 if smoke else 30, snapshot_file="state.cbsnapshot")
    if not path.exists():
        x, y = matrix(parts, columns, check)
        check()
        model.fit(x, y)
        model.save_model(str(folder / "model.tmp"))
        (folder / "model.tmp").replace(path)
        del x, y
    model.load_model(str(path))
    metrics = validate(model, root / "day27", columns, check)
    result = {"experiment": name, "slices": count, **metrics}
    (folder / "columns.json").write_text(json.dumps(columns))
    tmp = folder / "result.tmp"
    tmp.write_text(json.dumps(result))
    tmp.replace(folder / "result.json")
    print(result, flush=True)
