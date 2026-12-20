"""10.1. Сравнение на сохранённых кандидатах этапа 6."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from src.metrics import evaluate, summarize
from src.ranking_config import EXPERIMENTS
from src.ranking_train import files

ROOT = Path("artifacts/ranking/full")
OUT = Path("artifacts/experiments")
BASE = EXPERIMENTS["66_user"]


def mixed(frame):
    # В пределах одного запроса нужна хотя бы одна пара с разными метками.
    counts = frame.groupby("request_id", sort=False).target.agg(["sum", "size"])
    return counts[(counts["sum"] > 0) & (counts["sum"] < counts["size"])]


def training_parts(days, smoke):
    parts = []
    for day in days:
        seen = set()
        for path in files(ROOT / f"day{day}"):
            rows = pd.read_parquet(path, columns=["request_id", "target"])
            ids = rows.request_id.unique()
            assert seen.isdisjoint(ids)
            seen.update(ids)
            groups = mixed(rows)
            if len(groups):
                parts.append((day, path, groups))
            if smoke and len(parts) >= 2:
                return parts
    return parts


def pool(parts, columns, enrich):
    size = sum(g["size"].sum() for _, _, g in parts)
    print(f"Обучение: {size:,} строк, {sum(len(g) for _,_,g in parts):,} запросов", flush=True)
    x = np.empty((size, len(columns)), dtype="float32", order="F")
    y = np.empty(size, dtype="uint8")
    ids = np.empty(size, dtype="int64")
    offset = group = 0
    for day, path, groups in parts:
        frame = pd.read_parquet(path)
        frame = frame.loc[frame.request_id.isin(groups.index)].sort_values("request_id", kind="stable")
        frame = enrich(day, frame)
        end = offset + len(frame)
        x[offset:end] = frame[columns].to_numpy()
        y[offset:end] = frame.target
        # У разных срезов request_id могут совпасть.
        ids[offset:end] = group + pd.factorize(frame.request_id)[0]
        group += len(groups)
        offset = end
    assert offset == size
    return Pool(x, y, group_id=ids, feature_names=columns, thread_count=3)


def validate(model, columns, enrich, smoke):
    folder = ROOT / "day27"
    queries = pd.read_parquet(folder / "queries.parquet")
    targets = dict(zip(queries.request_id, queries.targets.map(frozenset)))
    predictions = {q: [] for q in targets}
    for path in files(folder):
        frame = enrich(27, pd.read_parquet(path))
        frame["score"] = model.predict(frame[columns], thread_count=3)
        ranked = frame.sort_values("score", ascending=False, kind="stable")
        for q, group in ranked.groupby("request_id", sort=False):
            predictions[q] = group.item_id.head(100).tolist()
        if smoke and frame.target.sum():
            targets = {q: targets[q] for q in frame.request_id.unique()}
            predictions = {q: predictions[q] for q in targets}
            break
    return evaluate(targets, predictions)


def run(smoke=False, slices=3, extra=False):
    columns = BASE.copy()
    def enrich(day, frame):
        return frame
    if extra:
        from .profiles import Extra
        enrich = Extra()
        columns += enrich.columns
    folder = OUT / (f"pairlogit-{slices}" + ("-extra" if extra else "") + ("-smoke" if smoke else ""))
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "model.cbm"
    model = CatBoostRanker(loss_function="PairLogit", iterations=4 if smoke else 300,
                           depth=6, learning_rate=0.1, random_seed=42, thread_count=3,
                           train_dir=str(folder), verbose=10, save_snapshot=True,
                           snapshot_interval=30, snapshot_file="state.cbsnapshot")
    if not path.exists():
        parts = training_parts([26, 25, 24][:slices], smoke)
        train = pool(parts, columns, enrich)
        model.fit(train)
        model.save_model(str(folder / "model.tmp"))
        (folder / "model.tmp").replace(path)
        del train
    model.load_model(str(path))
    assert model.feature_names_ == columns
    scores = validate(model, columns, enrich, smoke)
    scores.to_parquet(folder / "metrics.parquet")
    result = summarize(scores).to_dict()
    print(len(scores), result)
    (folder / "result.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--slices", type=int, choices=[1, 3], default=3)
    parser.add_argument("--extra", action="store_true")
    run(**vars(parser.parse_args()))
