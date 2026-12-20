"""Проверки до обучения по сохранённым срезам и исходному журналу."""
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from src.data import ANCHOR_WINDOW, DATA_DIR, DAY_US, TARGET_WINDOW, TIME_COL, TRAIN_START

CONFIG = Path("configs/experiments.json")
ROOT = Path("artifacts/ranking/full")
KEY = ["user_id", "item_id"]


def load_config(path=CONFIG):
    spec = json.loads(path.read_text())
    days, valid = spec["train_days"], spec["validation_day"]
    if not days or days != sorted(set(days)) or min(days) < 1 or valid > 27 or days[-1] >= valid:
        raise ValueError("Разметка обучения должна закончиться до валидации")
    return spec


def check_columns(columns):
    banned = {"target", "targets", "label", "request_id", "message_time", "future", "split"}
    if not columns or len(columns) != len(set(columns)) or any(
        c.lower() in banned or c.lower().startswith(("future_", "target_", "label_")) for c in columns
    ):
        raise ValueError("Пустая схема, дубли или разметка в признаках")


def check_slice(q, past, cutoff):
    if (q.empty or not q.request_id.is_unique or q.request_id.isna().any()
            or q.duplicated(["user_id", "anchor_item_id"]).any()
            or not q.anchor_time.between(cutoff - ANCHOR_WINDOW, cutoff, inclusive="left").all()):
        raise ValueError("Нарушено окно или уникальность запросов")
    if not past.message_time.between(TRAIN_START, cutoff, inclusive="left").all():
        raise ValueError("Будущий контакт в истории")
    pairs = q.explode("targets").rename(columns={"targets": "item_id"})
    if (pairs.item_id.isna().any() or pairs.item_id.eq(pairs.anchor_item_id).any()
            or pairs.duplicated(["request_id", "item_id"]).any()):
        raise ValueError("Пустая цель, повтор или якорь в целях")
    unique = pairs[KEY].drop_duplicates()
    if not unique.merge(past[KEY], on=KEY).empty:
        raise ValueError("Цель уже была в контактах")
    return unique


def check_labels(targets, first, cutoff):
    times = targets.merge(first, on=KEY, how="left", validate="one_to_one")[TIME_COL]
    if not times.between(cutoff, cutoff + TARGET_WINDOW, inclusive="left").all():
        raise ValueError("Первый контакт по цели вне окна разметки")


def first_contacts(users):
    # Один проход по логу для всех дней. В памяти только сообщения нужных покупателей.
    parts = []
    for batch in pq.ParquetFile(DATA_DIR/"history.parquet").iter_batches(
            batch_size=250000, columns=KEY + [TIME_COL, "event_type"], use_threads=False):
        frame = batch.to_pandas(use_threads=False)
        contacts = frame.loc[frame.event_type.eq("first_text_message"), KEY + [TIME_COL]]
        if len(contacts):
            parts.append(contacts.loc[contacts.user_id.isin(users)])
    return pd.concat(parts).groupby(KEY, as_index=False, sort=False)[TIME_COL].min()


def main():
    spec = load_config()
    checks = []
    for day in [*spec["train_days"], spec["validation_day"]]:
        folder = ROOT/f"day{day}"
        cutoff = TRAIN_START + day * DAY_US
        q = pd.read_parquet(folder/"queries.parquet")
        past = pd.read_parquet(folder/"past.parquet")
        targets = check_slice(q, past, cutoff)
        events = pd.read_parquet(folder/"positives.parquet", columns=[TIME_COL])
        if not events[TIME_COL].between(TRAIN_START, cutoff, inclusive="left").all():
            raise ValueError(f"День {day}: будущее в событиях для Item2Vec")
        cols = ["hours_since_last_views", "hours_since_last_favorites"]
        ages = pd.read_parquet(folder/"personal.parquet", columns=cols)
        if (ages <= 0).any().any():
            raise ValueError(f"День {day}: событие в момент T или позже")
        checks.append((day, cutoff, targets, len(q)))
    users = pd.concat([t.user_id for _, _, t, _ in checks]).unique()
    first = first_contacts(users)
    for day, cutoff, targets, requests in checks:
        check_labels(targets, first, cutoff)
        print(f"День {day} · {requests} запросов · {len(targets)} уникальных пар покупатель–цель · OK")


if __name__ == "__main__":
    main()
