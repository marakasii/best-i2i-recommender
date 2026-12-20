"""Три дополнительных топа по 100 объявлений. Для каждого дня своя граница T."""
import sys
import pandas as pd
import numpy as np
import pyarrow.parquet as pq

from src.data import DATA_DIR, TIME_COL, TRAIN_START, DAY_US, GROUP_COLS
from src.filters import get_contacts
from src.decaypop import get_candidates_decaypop
from .profiles import ROOT, OUT, SHARDS, save
from . import geo, cold

DEST = OUT.parent / "stage12"
NAMES = ("fresh", "trending", "geomix")


def preferences(q, cutoff):
    users = q.user_id.unique()
    keys = geo.KEY + [geo.LOC, "event_type"]
    parts = []
    for batch in pq.ParquetFile(DATA_DIR/"history.parquet").iter_batches(
            500000, columns=keys+[TIME_COL], use_threads=False):
        rows = batch.to_pandas()
        keep = rows.user_id.isin(users) & rows[TIME_COL].between(TRAIN_START, cutoff, inclusive="left")
        part = rows.loc[keep & rows.event_type.isin(["view", "first_text_message"])]
        parts.append(part.groupby(keys, observed=True).size().rename("n").reset_index())
    return pd.concat(parts).groupby(keys, observed=True).n.sum().unstack(fill_value=0).reset_index()


def signals(day, fresh):
    if day == 27:
        return cold.sources()
    cutoff = (day-28)*DAY_US
    parts = []
    for i in range(SHARDS):
        files = sorted((OUT/"parts").glob(f"{i}-*.parquet"))
        ev = pd.read_parquet(files, columns=["item_id", TIME_COL], use_threads=False,
                             filters=[(TIME_COL, ">=", cutoff-DAY_US), (TIME_COL, "<", cutoff)])
        first = ev[ev.item_id.isin(fresh)].groupby("item_id")[TIME_COL].min()
        trend = pd.read_parquet(OUT/f"time-{day}-{i}.parquet", columns=["item_id","trend_24h"])
        trend = trend[trend.trend_24h>0].set_index("item_id")
        parts.append(trend.join(first.rename("fresh"), how="outer").reset_index())
    return pd.concat(parts)


def prepare(day):
    base = ROOT/f"day{day}"
    out = DEST/f"day{day}"
    out.mkdir(parents=True, exist_ok=True)
    q = pd.read_parquet(base/"queries.parquet")
    if all((out/f"{name}.parquet").exists() for name in NAMES):
        return
    print(day, "Собираются списки кандидатов", len(q))
    items = pd.read_parquet(base/"items.parquet", use_threads=False)
    total = items.item_views + items.item_messages + items.item_favorites
    recent = items.item_views_24h + items.item_messages_24h + items.item_favorites_24h
    new = items.loc[(total==recent)&(recent>0),"item_id"].unique()
    unseen = items.loc[total==0,"item_id"]
    groups = items[["item_id", *GROUP_COLS]]
    del items, total, recent
    past = pd.read_parquet(base/"past.parquet")
    contacts = get_contacts(past, q.user_id)
    if not (out/"geomix.parquet").exists():
        if day == 27:
            save(pd.read_parquet(geo.OUT/"mix.parquet"),out/"geomix.parquet")
        else:
            if not (out/"prefs.parquet").exists():
                save(preferences(q,(day-28)*DAY_US),out/"prefs.parquet")
            prefs = pd.read_parquet(out/"prefs.parquet")
            cat = pd.read_parquet(DATA_DIR/"catalog.parquet",use_threads=False)
            cat["cold"] = cat.item_id.isin(unseen)
            cat = cat[cat.cold | cat.item_id.isin(q.anchor_item_id)]
            assert cat.cold.sum()==len(unseen)
            assert not unseen.isin(q.anchor_item_id).any() and not unseen.isin(past.item_id).any()
            requests = geo.profile(q,cat,prefs)
            ids = [(r,np.asarray(v["mix"],dtype="int32")) for r,v in geo.generate(requests,cat[cat.cold])]
            save(pd.DataFrame(ids,columns=["request_id","ids"]),out/"geomix.parquet")
            del cat, ids, prefs
        print(day, "GeoMix готов")
    info = signals(day,new)
    candidates = groups.merge(info,on="item_id")
    for name,col in [("fresh","fresh"),("trending","trend_24h")]:
        ranked = candidates.dropna(subset=[col]).sort_values([col,"item_id"],ascending=[False,True])
        lists = ranked.groupby(GROUP_COLS,sort=False).item_id.agg(list).to_dict()
        ids = get_candidates_decaypop(q,lists,contacts,100)
        save(pd.DataFrame({"request_id":list(ids),"ids":[np.asarray(v,dtype="int32") for v in ids.values()]}),
             out/f"{name}.parquet")
        print(day,name,"готов")


if __name__ == "__main__":
    for d in sys.argv[1:]:
        prepare(int(d))
