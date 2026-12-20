"""16.1. Строковый request_id сохраняется до самой записи CSV."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.data import DATA_DIR, GROUP_COLS, TIME_COL, TRAIN_START
from experiments.profiles import save

OUT = Path("artifacts/inference/day28")
ITEM_PARTS = 32
USER_PARTS = 64
KEY = ["user_id","item_id"]
REQ = ["request_id","user_id","anchor_item_id","anchor_view_offset_us"]


def requests(main, extra, catalog):
    for frame in (main,extra):
        if frame[REQ].isna().any().any() or not frame.request_id.is_unique:
            raise ValueError("Пустые поля или повторные request_id")
        if not frame.anchor_view_offset_us.between(TRAIN_START,0,inclusive="left").all():
            raise ValueError("Время запроса вне истории")
    if len(main[REQ].merge(extra[REQ],on=REQ,validate="one_to_one"))!=len(main):
        raise ValueError("Основные запросы не совпали с расширенными")
    lookup = catalog[["item_id",*GROUP_COLS]].rename(columns={"item_id":"anchor_item_id"})
    result = extra[REQ].merge(lookup,on="anchor_item_id",how="left",validate="many_to_one")
    if result[GROUP_COLS].isna().any().any():
        raise ValueError("Неизвестный якорь или группа")
    result["main_order"] = result.request_id.map(pd.Series(np.arange(len(main)),index=main.request_id)).astype("Int32")
    return result.rename(columns={"anchor_view_offset_us":"anchor_time"})


def initialize():
    OUT.mkdir(exist_ok=True,parents=True)
    inputs = [DATA_DIR/f"{name}.parquet" for name in ("requests","requests_extra","catalog","history")]
    signature = {p.name:[p.stat().st_size,p.stat().st_mtime_ns] for p in inputs}
    manifest = OUT/"inputs.json"
    if manifest.exists() and json.loads(manifest.read_text())!=signature:
        raise ValueError("Исходные файлы изменились. Нужен отдельный кэш инференса")
    manifest.write_text(json.dumps(signature))
    if not (OUT/"requests.parquet").exists():
        main,extra = [pd.read_parquet(p) for p in inputs[:2]]
        cat = pd.read_parquet(inputs[2],use_threads=False).dropna(subset=GROUP_COLS).astype({"region_id":"int32"})
        if not cat.item_id.is_unique:
            raise ValueError("Повтор ID в каталоге")
        q = requests(main,extra,cat[cat.item_id.isin(extra.anchor_item_id)])
        save(cat,OUT/"catalog.parquet")
        save(q,OUT/"requests.parquet")
    q = pd.read_parquet(OUT/"requests.parquet")
    print("Основных",q.main_order.count(),"всего",len(q),"покупателей",q.user_id.nunique(),flush=True)
    return q


def partition(q):
    raw = OUT/"parts"
    raw.mkdir(exist_ok=True)
    users = q.user_id.unique()
    cols = KEY+GROUP_COLS+[TIME_COL,"event_type"]
    for i,b in enumerate(pq.ParquetFile(DATA_DIR/"history.parquet").iter_batches(
            1000000,columns=cols,use_threads=False)):
        marker = raw/f"done-{i}"
        if marker.exists():
            continue
        ev = b.to_pandas().dropna(subset=KEY+[TIME_COL])
        ev = ev[ev[TIME_COL].between(TRAIN_START,0,inclusive="left")].copy()
        ev["kind"] = ev.pop("event_type").map({"view":1,"favorite":2,"first_text_message":3}).astype("uint8")
        for shard,part in ev.groupby(ev.item_id%ITEM_PARTS,sort=False):
            save(part.drop(columns="region_id"),raw/f"item-{shard}-{i}.parquet")
        selected = ev[ev.user_id.isin(users)]
        for shard,part in selected.groupby(selected.user_id%USER_PARTS,sort=False):
            save(part,raw/f"user-{shard}-{i}.parquet")
        marker.touch()
        if i%10==0:
            print("Прочитано блоков",i+1,flush=True)
    (raw/"complete").touch()


if __name__=="__main__":
    partition(initialize())
