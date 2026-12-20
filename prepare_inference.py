"""День 28. Готовые статистики для теста без меток и без обучения генераторов."""
import argparse
import numpy as np
import pandas as pd

from inference.data import OUT, ITEM_PARTS, USER_PARTS, initialize, partition, save, KEY
from src.data import TIME_COL as T, DAY_US, HOUR_US, GROUP_COLS
from src.repeats import build_history
from experiments.profiles import features, profile, CAT
from experiments.category import user_category
from experiments.stage14_features import features as behavior_features


def read_part(kind,i):
    paths = sorted((OUT/"parts").glob(f"{kind}-{i}-*.parquet"),key=lambda p:int(p.stem.split("-")[-1]))
    return pd.read_parquet(paths,use_threads=False)


def item_stats(events):
    # Один и тот же item_id всегда в одном шарде, поэтому здесь видны все покупатели.
    events = events[events[T]<0].copy()
    events["recent"] = events[T]>=-DAY_US
    events["weight"] = np.take([0.,1.,3.,5.],events.kind)*np.exp2(events[T]/(7*DAY_US))
    items = events.groupby("item_id",sort=False).weight.sum().to_frame("decaypop_score")
    for kind,name in enumerate(["views","favorites","messages"],1):
        col = "item_"+name
        counts = events.loc[events.kind.eq(kind)].groupby("item_id",sort=False).recent.agg(["size","sum"])
        items[[col,col+"_24h"]] = counts.reindex(items.index,fill_value=0).astype("int32")
    recent = events[events[T]>=-DAY_US].groupby("item_id")[T].min()
    items["fresh_time"] = recent.where(~recent.index.isin(events.loc[events[T]<-DAY_US,"item_id"]))
    week = events.loc[events[T]>=-7*DAY_US].dropna(subset=[CAT]).copy()
    week["event_type"] = week.kind-1
    counts, time = features(week,0)
    return items.join(time.set_index("item_id")).reset_index(),counts.reset_index()


def buyers(events,q,catalog):
    ev = events.loc[events[T]<0].copy()
    past = ev[ev.kind.eq(3)].groupby(KEY,as_index=False)[T].min().rename(columns={T:"message_time"})
    users = q[["user_id"]].drop_duplicates().set_index("user_id")
    for kind,name in enumerate(["views","favorites","messages"],1):
        counts = ev[ev.kind.eq(kind)].groupby("user_id").size()
        users["user_"+name] = counts.reindex(users.index,fill_value=0).astype("int32")
    ev["event_type"] = ev.kind-1
    context = user_category(ev,q[["request_id","user_id",CAT]],0)
    actions = ev.loc[ev.kind.ne(3),KEY+[T,"kind"]].copy()
    actions["is_favorite"] = actions.kind.eq(2)
    sub = catalog.reindex(actions.item_id.unique()).dropna(subset=GROUP_COLS).reset_index()
    h = build_history(actions,q,sub,past,cutoff=0)
    h = h.rename(columns={"views":"user_item_views","decay":"history_score"})
    fav = actions[actions.is_favorite].groupby(KEY).size()
    h = h.join(fav.rename("user_item_favorites"),on=KEY)
    h["user_item_favorites"] = h.user_item_favorites.fillna(0).astype("int32")
    for name in ("view","favorite"):
        h["hours_since_last_"+name+"s"] = (-h["last_"+name]/HOUR_US).astype("float32")
    return {"users":users.reset_index(),"context":context,"past":past,"personal":h}


def prepare(behavior=False):
    q = initialize()
    if not (OUT/"parts/complete").exists():
        partition(q)
    for i in range(ITEM_PARTS):
        path = OUT/f"items-{i}.parquet"
        if path.exists():
            continue
        items,counts = item_stats(read_part("item",i))
        save(counts,OUT/f"counts-{i}.parquet")
        save(items,path)
        print("Объявления",i+1,"из",ITEM_PARTS,flush=True)
        del items, counts
    counts = pd.concat([pd.read_parquet(OUT/f"counts-{i}.parquet") for i in range(ITEM_PARTS)])
    save(profile(counts.groupby(CAT).sum()).reset_index(),OUT/"profiles.parquet")
    catalog = pd.read_parquet(OUT/"catalog.parquet",columns=["item_id",*GROUP_COLS]).set_index("item_id")
    for i,query in q.groupby(q.user_id%USER_PARTS):
        folder = OUT/f"user-{i}"
        folder.mkdir(exist_ok=True)
        missing = not (folder/"personal.parquet").exists()
        more = behavior and not (folder/"pairs14.parquet").exists()
        if not (missing or more):
            continue
        ev = read_part("user",i)
        if missing:
            for name,table in buyers(ev,query,catalog).items():
                save(table,folder/f"{name}.parquet")
        if more:
            pairs,users = behavior_features(ev,0)
            save(users,folder/"users14.parquet")
            save(pairs,folder/"pairs14.parquet")
        print("Покупатели",i+1,"из",USER_PARTS,flush=True)
    (OUT/"ready").touch()
    print("Статистики готовы",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--behavior",action="store_true")
    prepare(p.parse_args().behavior)
