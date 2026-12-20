"""16.5. На поиске удобнее держать одну группу целиком, на инференсе — одного покупателя."""
import gc
import faiss
import numpy as np
import pandas as pd

from src.data import GROUP_COLS as G, TIME_COL as T
from src.filters import get_contacts, filter_and_fill
from src.repeats import get_repeats
from src.decaypop import get_candidates_decaypop
from src.ranking_build import vectors
from src.ranking_features import embedding_features
from src.corpus_search import embedding_rows, prepare_sources, find_neighbours, predict
from src.covisitation_model import (prepare_sequences, anchor_ranges, pair_batches,
                                    count_pairs, score_pairs, rank_neighbours, PAIR)
from experiments import geo
from experiments.stage12_sources import preferences
from experiments.stage12_rows import ranks
from .data import OUT, ITEM_PARTS, USER_PARTS, save
from .answers import check_rows

WORK = OUT/"generation"
DEST = OUT/"candidates"
N = 64
BASE = ["history","covis","i2v","view54","message54"]
EXTRA = ["fresh","trending","geomix"]
SIGNALS = {"both":"covis_score","favorite":"covis_favorite","message":"covis_message"}


def split(q):
    """Каждая пара микрокатегория–регион целиком в одном блоке, включая чужие события."""
    from prepare_inference import read_part
    WORK.mkdir(exist_ok=True)
    if (WORK/"ready").exists():
        return
    if not (WORK/"prefs.parquet").exists():
        save(preferences(q, 0), WORK/"prefs.parquet")
    groups = q.groupby(G).size().sort_values(ascending=False).reset_index(name="size")
    groups["part"] = np.arange(len(groups)) % N
    save(q.merge(groups[G+["part"]], on=G, validate="many_to_one"), WORK/"q.parquet")
    catalog = pd.read_parquet(OUT/"catalog.parquet").merge(groups[G+["part"]],on=G)
    for k,frame in catalog.groupby("part"):
        folder = WORK/str(k)
        folder.mkdir(exist_ok=True)
        save(frame.drop(columns="part"), folder/"catalog.parquet")
    mapping = catalog.set_index("item_id").part
    del catalog
    for i in range(ITEM_PARTS):
        marker = WORK/f"items-{i}.done"
        if marker.exists():
            continue
        ev = read_part("item",i)[["user_id","item_id",T,"kind"]]
        ev["kind"] -= 1
        stats = pd.read_parquet(OUT/f"items-{i}.parquet",
                                columns=["item_id","decaypop_score","fresh_time","trend_24h"])
        for name,table in (("events",ev),("stats",stats)):
            for k,part in table.groupby(table.item_id.map(mapping),sort=False):
                save(part, WORK/str(int(k))/f"{name}-{i}.parquet")
        marker.touch()
        print("Разбивка",i+1,"из",ITEM_PARTS,flush=True)
    (WORK/"ready").touch()


def covis(folder, q, ev, catalog):
    """Сохраняются также связи за пределами топ-100 для признаков остальных кандидатов."""
    path = folder/"blocks.parquet"
    if not path.exists():
        seq = prepare_sequences(ev,catalog,q.anchor_item_id.unique(),0)
        blocks = {}
        if len(seq):
            for i,batch in enumerate(pair_batches(seq,anchor_ranges(seq,1440))):
                target = folder/f"pairs-{i}.parquet"
                if not target.exists():
                    scores = score_pairs(count_pairs(batch,1440),"log")[PAIR+list(SIGNALS)]
                    save(scores,target)
                blocks.update(dict.fromkeys(batch.anchor_item_id.unique(),i))
        save(pd.DataFrame(list(blocks.items()),columns=["anchor_item_id","block"]),path)
    return pd.read_parquet(path).set_index("anchor_item_id").block


def popular(q, catalog, contacts, col):
    pool = catalog.dropna(subset=[col])
    if col=="trend_24h":
        pool = pool[pool[col]>0]
    lists = (pool.sort_values([col,"item_id"],ascending=[False,True])
             .groupby(G,sort=False).item_id.agg(list).to_dict())
    return get_candidates_decaypop(q,lists,contacts)


def embedding_sources(q, catalog, positives, contacts, pop, models):
    result, info = {}, {}
    weights = catalog.set_index("item_id").decaypop_score.to_dict()
    items = catalog[["item_id",*G]]
    for key,outputs in (("original",[("","i2v")]),("typed",[("","view54"),("m","message54")])):
        model = models[key]
        views = embedding_rows(items,model,"")
        sources,recent = prepare_sources(q,views,positives)
        for suffix,name in outputs:
            candidates = embedding_rows(items,model,suffix) if suffix else views
            neighbours = find_neighbours(model,sources,candidates)
            info[name] = {}
            result[name] = predict(q,neighbours,recent,contacts,pop,weights,cutoff=0,details=info[name])
            del neighbours
    return result,info


def combine(q, sources, info, scores, models):
    # Внутри запроса сначала сохраняется порядок пяти базовых списков.
    ids = q.request_id.to_numpy()
    cols = ["rank_"+s for s in BASE+EXTRA]
    rows = ranks(ids,[sources[s] for s in BASE+EXTRA],cols)
    for name,detail in info.items():
        rank = rows["rank_"+name]
        lengths = np.array([len(sources[name][r]) for r in ids])
        offset = pd.Series(lengths.cumsum()-lengths,index=ids)
        indices = (rows.request_id.map(offset)+rank-1).dropna().astype(int)
        for j,key in enumerate(["scores","fallback"]):
            values = np.concatenate([detail[r][j] for r in ids])
            rows[key+"_"+name] = pd.Series(values[indices],index=indices.index,dtype="float32")
    rows = rows.join(q.set_index("request_id").anchor_item_id,on="request_id")
    rows = rows.merge(scores.rename(columns=SIGNALS),on=PAIR,how="left",validate="many_to_one")
    rows = embedding_features(rows,models["typed"])
    rows = embedding_features(rows,models["original"],columns=(("","cosine_i2v"),))
    rows = rows.drop(columns="anchor_item_id")
    rows = rows.astype({c:"float32" for c in rows if c not in ("item_id","request_id")})
    rows["item_id"] = rows.item_id.astype("Int32")
    return q[["request_id"]].merge(rows,on="request_id",how="left",validate="one_to_many")


def load_parts(folder, name, columns):
    files = sorted(folder.glob(f"{name}-*.parquet"))
    if files:
        return pd.read_parquet(files,columns=columns,use_threads=False)
    return pd.DataFrame({c:pd.Series(dtype="int64") for c in columns})


def build_part(folder, q, past, history, prefs, models):
    catalog = pd.read_parquet(folder/"catalog.parquet")
    stats = load_parts(folder,"stats",["item_id","decaypop_score","fresh_time","trend_24h"])
    catalog = catalog.merge(stats,on="item_id",how="left",validate="one_to_one")
    catalog["cold"] = catalog.decaypop_score.isna()
    catalog["decaypop_score"] = catalog.decaypop_score.fillna(0)
    ev = load_parts(folder,"events",["user_id","item_id",T,"kind"])
    blocks = covis(folder,q,ev,catalog)
    favorites = ev.loc[(ev.kind==1)&ev.user_id.isin(q.user_id),["user_id","item_id",T]]
    del ev
    messages = past[past.item_id.isin(catalog.item_id)].rename(columns={"message_time":T})
    positives = pd.concat([favorites,messages[["user_id","item_id",T]]],ignore_index=True)
    contacts = get_contacts(past,q.user_id)
    forbidden = pd.MultiIndex.from_frame(past[["user_id","item_id"]])
    lookup = catalog.set_index("item_id")
    profile = geo.profile(q.assign(targets=None),catalog,prefs)
    cold = catalog.loc[catalog.cold]
    owners = {r.request_id:(r.user_id,r.anchor_item_id) for r in q.itertuples()}
    geo_lists = {}
    for r,opt in geo.generate(profile,cold):
        user,anchor = owners[r]
        geo_lists[r] = filter_and_fill(opt["mix"],anchor,contacts.get(user,()),(),100)
    q = q.assign(block=q.anchor_item_id.map(blocks).fillna(-1).astype(int)).sort_values("block",kind="stable")
    for start in range(0,len(q),3000):
        dest = folder/f"pool-{start}.parquet"
        if dest.exists():
            continue
        batch = q.iloc[start:start+3000]
        groups = batch[G].drop_duplicates()
        items = catalog.merge(groups,on=G)
        pop = popular(batch,items,contacts,"decaypop_score")
        sources,info = embedding_sources(batch,items,positives,contacts,pop,models)
        sources.update(history=get_repeats(history,batch,"history_score"),
                       fresh=popular(batch,items,contacts,"fresh_time"),
                       trending=popular(batch,items,contacts,"trend_24h"),
                       geomix=geo_lists)
        data = []
        for b,part in batch.groupby("block",sort=False):
            if b<0:
                scores = pd.DataFrame({c:pd.Series(dtype="int32") for c in PAIR+list(SIGNALS)})
            else:
                scores = pd.read_parquet(folder/f"pairs-{b}.parquet")
            ranked = rank_neighbours(scores,"both")
            sources["covis"] = {r.request_id:filter_and_fill(ranked.get(r.anchor_item_id,()),
                r.anchor_item_id,contacts.get(r.user_id,()),(),100) for r in part.itertuples()}
            for i in range(0,len(part),500):
                chunk = part.iloc[i:i+500]
                rows = combine(chunk,sources,info,scores,models)
                check_rows(rows.dropna(subset=["item_id"]),chunk,lookup,forbidden)
                data.append(rows)
        save(pd.concat(data,ignore_index=True),dest)
        print(folder.name,"запросов",start+len(batch),"из",len(q),flush=True)
    (folder/"complete").touch()


def generate(q):
    faiss.omp_set_num_threads(3)
    if not (WORK/"ready").exists():
        raise RuntimeError("Нужна разбивка split")
    models = {k:vectors(OUT,k) for k in ("original","typed")}
    query = pd.read_parquet(WORK/"q.parquet")
    if set(query.request_id)!=set(q.request_id):
        raise ValueError("Разные запросы")
    past = pd.read_parquet([OUT/f"user-{i}/past.parquet" for i in range(USER_PARTS)])
    own = pd.read_parquet([OUT/f"user-{i}/personal.parquet" for i in range(USER_PARTS)],
                          columns=["user_id","item_id",*G,"history_score"])
    prefs = pd.read_parquet(WORK/"prefs.parquet")
    for k,part in query.groupby("part"):
        folder = WORK/str(k)
        if (folder/"complete").exists():
            continue
        print("Группа блоков",k+1,"из",query.part.nunique(),flush=True)
        groups = part[G].drop_duplicates()
        build_part(folder,part,past[past.user_id.isin(part.user_id)],own.merge(groups,on=G),
                   prefs.merge(groups,on=G),models)
        gc.collect()


def pack(q):
    """Перегруппировка по покупателям без повторного чтения всего пула для каждого шарда."""
    query = pd.read_parquet(WORK/"q.parquet")
    chunks = WORK/"chunks"
    chunks.mkdir(exist_ok=True)
    DEST.mkdir(exist_ok=True)
    shards = (q.set_index("request_id").user_id % USER_PARTS)
    for k,part in query.groupby("part"):
        folder = WORK/str(k)
        if not (folder/"complete").exists():
            raise RuntimeError(f"Не собраны кандидаты блока {k}")
        marker = chunks/f"done-{k}"
        if marker.exists():
            continue
        seen = set()
        for path in sorted(folder.glob("pool-*.parquet")):
            table = pd.read_parquet(path)
            ids = table.request_id.unique()
            if not seen.isdisjoint(ids):
                raise ValueError("Запрос оказался в нескольких блоках")
            seen.update(ids)
            for shard,frame in table.groupby(table.request_id.map(shards)):
                save(frame,chunks/f"{shard}-{k}-{path.name}")
        if seen!=set(part.request_id):
            raise ValueError(f"Неполный блок {k}")
        marker.touch()
    for shard,part in q.groupby(q.user_id % USER_PARTS):
        marker = chunks/f"packed-{shard}"
        if marker.exists():
            continue
        paths = sorted(chunks.glob(f"{shard}-*-pool-*.parquet"))
        table = pd.read_parquet(paths,use_threads=False)
        if set(table.request_id)!=set(part.request_id):
            raise ValueError("Не все запросы попали в пул")
        # Все строки запроса должны попасть в один файл для predict.py.
        batch = pd.Series(np.arange(len(part))//500,index=part.request_id)
        for i,block in table.groupby(table.request_id.map(batch)):
            save(block,DEST/f"{shard:02d}-{i:03d}.parquet")
        marker.touch()
        for p in paths:
            p.unlink()
        print("Покупатели",shard+1,"из",USER_PARTS,"пар",len(table),flush=True)
        del table
    (DEST/"ready").touch()
