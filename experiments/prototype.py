"""Быстрое сравнение групп признаков на целых запросах из сохранённых срезов."""
import argparse
import json
from pathlib import Path

from catboost import CatBoostClassifier
import pandas as pd

from src.metrics import summarize
from .audit import ROOT, check_columns, load_config
from .classifiers import batches, design
from .registry import describe, environment, save_json
from .stage14_features import A, B, C, D, E
from .stage14_train import Behavior
from .stage15_train import validate

GROUPS = {"intervals": A, "windows": B, "favorite": C, "relative": D, "habits": E}


def features(config):
    if config["base"] != "E":
        raise ValueError("Для прототипа используется пул E")
    enrich, columns, encoding, levels = design(config["base"])
    groups = config["add_groups"]
    extra = [c for group in groups for c in GROUPS[group]]
    check_columns(columns + extra)
    if extra:
        enrich = Behavior(enrich, extra)
    return enrich, columns + extra, encoding, levels


def sample(day, spec, limit):
    # Отбираем запрос целиком. В разных экспериментах порядок блоков одинаковый.
    parts = []
    remaining = limit
    for frame in batches(day, "E", False, spec):
        ids = frame.request_id.unique()[:remaining]
        parts.append(frame[frame.request_id.isin(ids)])
        remaining -= len(ids)
        if remaining == 0:
            break
    return pd.concat(parts, ignore_index=True)


def run(config, plan, dest):
    limit = config["max_queries_per_day"]
    if not 1 <= limit <= 1000:
        raise ValueError("Для быстрой проверки нужно от 1 до 1000 запросов за день")
    spec = features(config)
    cols = spec[1]
    dest.mkdir(parents=True, exist_ok=False)
    save_json(dest/"config.json", dict(config, protocol=plan))
    train = pd.concat([sample(day, spec, limit) for day in plan["train_days"]], ignore_index=True)
    model = CatBoostClassifier(**config["params"], allow_writing_files=False, verbose=False)
    model.fit(train[cols].astype("float32"), train.target)
    path = dest/"model.cbm"
    model.save_model(str(path))
    save_json(dest/"columns.json", cols)
    day = plan["validation_day"]
    frame = sample(day, spec, limit)
    queries = pd.read_parquet(ROOT/f"day{day}/queries.parquet").set_index("request_id")
    q = queries.loc[frame.request_id.unique()]
    metrics = validate(model, cols, [frame], q)
    metrics.to_parquet(dest/"metrics.parquet")
    summary = summarize(metrics).to_dict()
    save_json(dest/"manifest.json", {"scope": "prototype", "environment": environment(),
                                    "model": describe(model, cols, path), "queries": len(q)})
    save_json(dest/"result.json", summary)
    print("Технический прогон ·", len(q), "запросов ·", len(cols), "признаков")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    run(json.loads(args.config.read_text()), load_config(),
        Path("artifacts/prototypes")/args.config.stem)
