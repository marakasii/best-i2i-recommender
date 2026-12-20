"""14.1. Один проход по логу. Срезы строятся отдельно после фильтра по времени."""
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

from src.data import DATA_DIR, GROUP_COLS, TIME_COL, TRAIN_START, CUTOFF
from .profiles import ROOT, DAYS, save

OUT = Path("artifacts/experiments/stage14")
PAIR = ["user_id","item_id"]


def prepare():
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT/"events.parquet"
    if path.exists():
        return
    users = pd.unique(pd.concat([pd.read_parquet(ROOT/f"day{d}/queries.parquet",
                                                 columns=["user_id"]).user_id for d in DAYS]))
    parts = []
    cols = PAIR + GROUP_COLS + [TIME_COL,"event_type"]
    for batch in pq.ParquetFile(DATA_DIR/"history.parquet").iter_batches(
            500000,columns=cols,use_threads=False):
        frame = batch.to_pandas()
        rows = frame[frame.user_id.isin(users) & frame[TIME_COL].between(
            TRAIN_START,CUTOFF,inclusive="left")].dropna(subset=PAIR+[TIME_COL]).copy()
        rows["kind"] = rows.pop("event_type").map({"view":1,"favorite":2,"first_text_message":3}).astype("uint8")
        parts.append(rows)
    events = pd.concat(parts,ignore_index=True)
    print(len(users),"покупателей",len(events),"событий")
    save(events,path)


if __name__=="__main__":
    prepare()
