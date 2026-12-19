"""Время в логе задано в микросекундах относительно конца доступной истории."""

from pathlib import Path

import pandas as pd

DATA_DIR = Path("public_dataset")
TIME_COL = "event_time_offset_us"
GROUP_COLS = ["microcat_id", "region_id"]
HOUR_US = 3600 * 1_000_000
DAY_US = 24 * HOUR_US
TRAIN_START = -28 * DAY_US
CUTOFF = -DAY_US
ANCHOR_WINDOW = 6 * HOUR_US
TARGET_WINDOW = DAY_US


def read_history(columns, event_type, start=TRAIN_START, end=CUTOFF):
    """По умолчанию читается только доступная модели история, границы [start, end)."""
    return pd.read_parquet(
        DATA_DIR / "history.parquet",
        engine="pyarrow",
        columns=columns,
        filters=[("event_type", "==", event_type), (TIME_COL, ">=", start), (TIME_COL, "<", end)],
    )


def read_catalog():
    """В выдаче нужны объявления с известной микрокатегорией и регионом."""
    catalog = pd.read_parquet(DATA_DIR / "catalog.parquet", columns=["item_id", *GROUP_COLS])
    return catalog.dropna(subset=GROUP_COLS).astype({"region_id": "int32"})
