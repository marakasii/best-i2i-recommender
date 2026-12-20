"""9.1–9.2. Что могут добавить два источника к полному пулу дня 27."""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.data import DAY_US, GROUP_COLS, TIME_COL
from src.filters import get_contacts
from src.decaypop import get_candidates_decaypop
from src.ranking_train import files
from .profiles import OUT, ROOT, SHARDS, save

DAY = ROOT / "day27"
DEST = OUT.parent / "cold"


def sources():
    # Новым считаем объявление, впервые замеченное в логе за последние сутки.
    # Сравнение счётчиков за сутки и за весь период исключает старые события.
    cols = GROUP_COLS + ["item_id"] + ["item_"+s+t for s in ("views","messages","favorites") for t in ("","_24h")]
    fresh = []
    for batch in pq.ParquetFile(DAY/"items.parquet").iter_batches(250000, columns=cols):
        frame = batch.to_pandas()
        recent = frame.item_views_24h + frame.item_favorites_24h + frame.item_messages_24h
        total = frame.item_views + frame.item_favorites + frame.item_messages
        fresh.append(frame.loc[(recent>0)&(recent==total), ["item_id"]])
    new_ids = pd.concat(fresh).item_id.unique()
    for i in range(SHARDS):
        path = DEST / f"part-{i}.parquet"
        if path.exists():
            continue
        ev = pd.read_parquet(sorted((OUT/"parts").glob(f"{i}-*.parquet")), use_threads=False)
        ev = ev.loc[(ev[TIME_COL]>=-7*DAY_US-DAY_US)&(ev[TIME_COL]<-DAY_US)]
        times = ev.loc[ev.item_id.isin(new_ids)].groupby("item_id")[TIME_COL].min()
        trend = pd.read_parquet(OUT/f"time-27-{i}.parquet",columns=["item_id","trend_24h"])
        trend = trend.loc[trend.trend_24h>0].set_index("item_id")
        save(trend.join(times.rename("fresh"),how="outer").reset_index(),path)
    return pd.concat([pd.read_parquet(DEST/f"part-{i}.parquet") for i in range(SHARDS)])


def run():
    DEST.mkdir(exist_ok=True)
    queries = pd.read_parquet(DAY/"queries.parquet")
    contacts = get_contacts(pd.read_parquet(DAY/"past.parquet"), queries.user_id)
    targets = queries[["request_id","targets"]].explode("targets").rename(columns={"targets":"item_id"})
    targets.item_id = targets.item_id.astype("int32")
    targets["weight"] = 1/targets.groupby("request_id").item_id.transform("size")/len(queries)
    hits = []
    for path in files(DAY):
        rows = pd.read_parquet(path, columns=["request_id","item_id","target"])
        hits.append(rows.loc[rows.target.eq(1),["request_id","item_id"]])
    targets = targets.merge(pd.concat(hits).assign(found=True),how="left",validate="one_to_one")
    targets["found"] = targets.found.eq(True)
    info = sources().set_index("item_id")
    counts, candidates = [], []
    for batch in pq.ParquetFile(DAY/"items.parquet").iter_batches(300000, columns=GROUP_COLS+["item_id","item_views","item_favorites","item_messages"]):
        frame = batch.to_pandas()
        counts.append(frame.loc[frame.item_id.isin(targets.item_id.unique())])
        candidates.append(frame.loc[frame.item_id.isin(info.index),GROUP_COLS+["item_id"]])
    targets = targets.merge(pd.concat(counts),on="item_id",validate="many_to_one",how="left")
    assert targets.item_views.notna().all()
    targets["bucket"] = pd.cut(targets.item_views,[-1,0,1,2,np.inf],labels=["0","1","2","3+"])
    targets["unseen"] = (targets.item_views+targets.item_messages+targets.item_favorites)==0
    missed = targets.loc[~targets.found]
    summary = missed.groupby("bucket",observed=True).agg(pairs=("weight","size"),loss=("weight","sum"))
    print(summary, "\nНет событий",missed.unseen.sum(),missed.loc[missed.unseen,"weight"].sum())
    save(summary.reset_index(),DEST/"missed.parquet")
    assert np.isclose(missed.weight.sum(),.590703,atol=.000001)
    catalog = pd.concat(candidates).join(info,on="item_id")
    del info,candidates
    results = []
    for name in ["fresh","trend_24h"]:
        ranked = catalog.dropna(subset=[name]).sort_values([name,"item_id"],ascending=[False,True])
        lists = ranked.groupby(GROUP_COLS,sort=False).item_id.agg(list).to_dict()
        predictions = get_candidates_decaypop(queries,lists,contacts,100)
        matches = np.fromiter((i in predictions[q] for q,i in zip(targets.request_id,targets.item_id)),bool)
        new = targets.loc[matches & ~targets.found]
        results.append(dict(source=name, recall=targets.loc[matches,"weight"].sum(),
                            new_pairs=len(new), added=new.weight.sum(),
                            added_rare=new.loc[new.item_views<3,"weight"].sum(),
                            pool_recall=1-missed.weight.sum()+new.weight.sum()))
        targets[name] = matches
    save(targets,DEST/"targets.parquet")
    save(pd.DataFrame(results),DEST/"results.parquet")
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == "__main__":
    run()
