"""Запуск из папки решения. Рядом нужна папка public_dataset."""
import argparse
from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier

from answers import publish
from features import collect, GROUP, FEATURES
from src.data import DATA_DIR, DAY_US, GROUP_COLS, read_catalog
from src.metrics import evaluate
from src.validation import load_validation

MODEL = Path("history.cbm")


def test_queries(catalog):
    main, extra = [pd.read_parquet(DATA_DIR / f"{name}.parquet")
                   for name in ("requests", "requests_extra")]
    if len(main.merge(extra, validate="one_to_one")) != len(main):
        raise ValueError("Основные запросы не совпали с расширенными")
    q = extra.join(catalog, on="anchor_item_id")
    if not q.request_id.is_unique or q[GROUP_COLS].isna().any().any():
        raise ValueError("Повтор запроса или неизвестная группа")
    q["main_order"] = q.request_id.map(pd.Series(range(len(main)), index=main.request_id))
    return q


def train(q, items):
    # Для двух разных якорей одного покупателя набор целей может отличаться.
    rows = q[GROUP + ["request_id", "anchor_item_id"]].merge(items, on=GROUP)
    rows = rows[rows.item_id != rows.anchor_item_id].sort_values(["request_id", "rank"])
    labels = q[["request_id", "targets"]].explode("targets").rename(columns={"targets": "item_id"})
    keys = ["request_id", "item_id"]
    positive = pd.MultiIndex.from_frame(rows[keys]).isin(pd.MultiIndex.from_frame(labels[keys]))
    model = CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, random_seed=42,
                               thread_count=2, allow_writing_files=False, verbose=25)
    model.fit(rows[FEATURES], positive.astype(int))
    return model


def recommend(q, items, top, past, model, k):
    # Один и тот же порядок внутри группы можно использовать для разных якорей.
    if model is not None:
        score = model.predict(items[FEATURES], prediction_type="RawFormulaVal", thread_count=2)
        items = items.assign(score=score).sort_values(["score", "rank"], ascending=[False, True])
    history = items.groupby(GROUP, sort=False).head(k + 1)
    personal = history.groupby(GROUP, sort=False).item_id.agg(list).to_dict()
    popular = top.groupby(GROUP_COLS, sort=False).item_id.agg(list).to_dict()
    blocked = past.groupby("user_id", sort=False).item_id.agg(set).to_dict()
    result = {}
    for key, user, anchor, cat, region in q[["request_id", "user_id", "anchor_item_id", *GROUP_COLS]].itertuples(index=False, name=None):
        ids = [i for i in personal.get((user, cat, region), ()) if i != anchor][:k]
        if len(ids) < k:
            skip = set(ids)
            skip.add(anchor)
            contacts = blocked.get(user, ())
            for item in popular.get((cat, region), ()):
                if item not in skip and item not in contacts:
                    ids.append(item)
                    if len(ids) == k:
                        break
        result[key] = ids
    return result


def validation_slice(catalog, cutoff):
    q, targets, _ = load_validation(catalog.reset_index(), cutoff)
    q["targets"] = q.request_id.map(targets)
    return q, collect(q, catalog, cutoff)


def compare(q, data, model):
    targets = dict(zip(q.request_id, map(set, q.targets)))
    for name, ranker in [("DecayHistory + DecayPop", None), ("+ CatBoost", model)]:
        predictions = recommend(q, *data, ranker, 100)
        print(name, len(q), evaluate(targets, predictions).mean().round(6).to_dict())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["train", "validate", "predict"], nargs="?", default="predict")
    args = parser.parse_args()
    catalog = read_catalog().set_index("item_id")
    if args.mode == "train":
        q, data = validation_slice(catalog, -2 * DAY_US)
        train(q, data[0]).save_model("retrained.cbm")
    elif args.mode == "validate":
        compare(*validation_slice(catalog, -DAY_US), CatBoostClassifier().load_model(str(MODEL)))
    else:
        q = test_queries(catalog)
        data = collect(q, catalog, 0)
        model = CatBoostClassifier().load_model(str(MODEL))
        result = recommend(q, *data, model, 10)
        publish(pd.Series(result), q, catalog, pd.MultiIndex.from_frame(data[2]), Path("."))
