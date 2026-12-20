"""9.3–9.5. География объявлений без событий к срезу дня 27."""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.data import DATA_DIR, TIME_COL, TRAIN_START, CUTOFF, GROUP_COLS
from .cold import DAY, DEST, save

OUT = DEST / "geo"
LOC = "location_id"
GROUP = ["microcat_id","region_id"]
KEY = ["user_id", *GROUP]


def prepare():
    OUT.mkdir(exist_ok=True, parents=True)
    queries = pd.read_parquet(DAY/"queries.parquet")
    users = queries.user_id.unique()
    if not (OUT/"preferences.parquet").exists():
        parts = []
        cols = KEY + [LOC, TIME_COL, "event_type"]
        for batch in pq.ParquetFile(DATA_DIR/"history.parquet").iter_batches(500000,columns=cols,use_threads=False):
            rows = batch.to_pandas()
            keep = rows.user_id.isin(users) & rows[TIME_COL].between(TRAIN_START,CUTOFF,inclusive="left")
            part = rows.loc[keep & rows.event_type.isin(["view","first_text_message"])].dropna()
            parts.append(part.groupby(KEY+[LOC,"event_type"]).size().rename("n").reset_index())
        prefs = pd.concat(parts).groupby(KEY+[LOC,"event_type"]).n.sum().unstack(fill_value=0).reset_index()
        save(prefs.astype({c:"int32" for c in KEY+[LOC]}), OUT/"preferences.parquet")
    if not (OUT/"catalog.parquet").exists():
        parts = []
        for batch in pq.ParquetFile(DAY/"items.parquet").iter_batches(500000,columns=["item_id","item_views","item_favorites","item_messages"]):
            frame = batch.to_pandas()
            parts.append(frame.loc[(frame.item_views+frame.item_favorites+frame.item_messages)==0,"item_id"])
        cold = pd.Index(pd.concat(parts))
        anchors = pd.Index(queries.anchor_item_id.unique())
        result = []
        for batch in pq.ParquetFile(DATA_DIR/"catalog.parquet").iter_batches(500000,use_threads=False):
            rows = batch.to_pandas()
            keep = rows.item_id.isin(cold)
            rows = rows.loc[keep | rows.item_id.isin(anchors)].copy()
            rows["cold"] = keep.loc[rows.index]
            result.append(rows)
        catalog = pd.concat(result,ignore_index=True)
        assert catalog.item_id.is_unique and catalog.cold.sum()==len(cold)
        save(catalog,OUT/"catalog.parquet")


def profile(queries, catalog, prefs):
    anchors = catalog.loc[~catalog.cold].set_index("item_id")[LOC]
    rows = queries.drop(columns="targets").copy()
    rows["anchor"] = rows.anchor_item_id.map(anchors)
    for event, name in [("view","views"),("first_text_message","messages")]:
        # При равенстве числа событий выбирается меньший ID локации.
        best = (prefs.loc[prefs[event]>0].sort_values([event,LOC],ascending=[False,True])
                .drop_duplicates(KEY)[KEY+[LOC]].rename(columns={LOC:name}))
        rows = rows.merge(best, on=KEY, how="left", validate="many_to_one")
    return rows


def choose(regional, by_location, locations, k=100):
    """Равные квоты уникальным локациям, остаток добирается по региону."""
    pools = [by_location[loc] for loc in dict.fromkeys(locations) if loc in by_location]
    result = []
    # После исчерпания маленькой локации остаток делится между остальными.
    counts = [0]*len(pools)
    while len(result)<k:
        start = len(result)
        for i,pool in enumerate(pools):
            if counts[i]<len(pool):
                result.append(pool[counts[i]])
                counts[i]+=1
                if len(result)==k:
                    break
        if start==len(result):
            break
    used = set(result)
    if len(result)<k:
        for item in regional:
            if item not in used:
                result.append(item)
                if len(result)==k:
                    break
    return result


def generate(queries, cold, seed=42):
    # Одинаковая случайная перестановка для всех вариантов. Внутри локации
    # для холодных объявлений доступные признаки совпадают.
    rng = np.random.default_rng(seed)
    groups = cold.groupby(GROUP,sort=False).indices
    ids = cold.item_id.to_numpy()
    locs = cold[LOC].to_numpy()
    for key, block in queries.groupby(GROUP, sort=False):
        idx = rng.permutation(groups.get(key, np.array([],dtype=int)))
        regional = ids[idx]
        locations = locs[idx]
        by_location = {}
        # Для топ-100 достаточно первых 100 объявлений в каждой локации.
        for item,loc in zip(regional,locations):
            if np.isnan(loc):
                continue
            pool = by_location.setdefault(loc,[])
            if len(pool)<100:
                pool.append(item)
        for row in block.itertuples():
            loc = (row.anchor,row.views,row.messages)
            options = {"region":(), "anchor":loc[:1], "views":loc[1:2],
                       "messages":loc[2:], "mix":loc}
            yield row.request_id, {name:choose(regional,by_location,places) for name,places in options.items()}


def run():
    prepare()
    cat = pd.read_parquet(OUT/"catalog.parquet")
    prefs = pd.read_parquet(OUT/"preferences.parquet")
    q = profile(pd.read_parquet(DAY/"queries.parquet"),cat,prefs)
    cold = cat.loc[cat.cold]
    # Якорь был просмотрен, а у уже написанных объявлений есть сообщение.
    assert not cold.item_id.isin(q.anchor_item_id).any()
    assert not cold.item_id.isin(pd.read_parquet(DAY/"past.parquet").item_id).any()
    counts = cold.groupby(GROUP).size().rename("region_size")
    local = cold.groupby(GROUP+[LOC]).size().rename("local_size")
    q = q.join(counts,on=GROUP).join(local,on=GROUP+["anchor"])
    for col in ["region_size","local_size"]:
        q[col] = q[col].fillna(0).astype(int)
    save(q,OUT/"queries.parquet")
    print("Кандидатов",len(cold),q[["region_size","local_size"]].median(),flush=True)
    # Правильные ответы открываются только для оценки.
    t = pd.read_parquet(DEST/"targets.parquet")
    base = t.found | t.fresh | t.trend_24h
    missed = t.loc[~base & t.unseen].merge(q[["request_id","user_id","anchor_item_id","anchor","views","messages"]],
                                            on="request_id",validate="many_to_one")
    missed["target_location"] = missed.item_id.map(cold.set_index("item_id")[LOC])
    print("Потери",len(missed),missed[["user_id","item_id","request_id"]].nunique())
    for name in ["anchor","views","messages"]:
        ok = missed[name].eq(missed.target_location)
        print(name, "есть у запросов", q[name].notna().mean(), "совпало пар",ok.mean(),
              "среди известных",ok.sum()/(missed[name].notna() & missed.target_location.notna()).sum())
    save(missed,OUT/"missed.parquet")
    # Все холодные цели, в том числе те, что уже нашлись у старых источников.
    truth = t[t.unseen].groupby("request_id").item_id.agg(set).to_dict()
    weights = t.set_index(["request_id","item_id"]).weight.to_dict()
    prior = set(zip(t.loc[base,"request_id"],t.loc[base,"item_id"]))
    pool = t.loc[base,"weight"].sum()
    print("Базовый Recall", pool,flush=True)
    stats=[]
    for seed in [42,43,44]:
        hits={name:set() for name in ["region","anchor","views","messages","mix"]}
        saved=[]
        for request, lists in generate(q,cold,seed):
            for name, candidates in lists.items():
                if request in truth:
                    hits[name].update((request,i) for i in truth[request].intersection(candidates))
            if seed==42:
                saved.append((request,np.asarray(lists["mix"],dtype="int32")))
        if seed==42:
            save(pd.DataFrame(saved,columns=["request_id","ids"]),OUT/"mix.parquet")
        for name,found in hits.items():
            new = found-prior
            gain=sum(weights[pair] for pair in new)
            stats.append(dict(seed=seed,source=name,new_pairs=len(new),new_items=len({i for _,i in new}),
                              recall=sum(weights[pair] for pair in found),added=gain,pool=pool+gain))
        print(seed,stats[-5:],flush=True)
        save(pd.DataFrame(stats),OUT/"results.parquet")


if __name__=="__main__":
    run()
