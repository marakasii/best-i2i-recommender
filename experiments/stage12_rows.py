"""Расширение пула без повторного обучения Item2Vec. Старые строки сохраняют свои признаки."""
import sys
import numpy as np
import pandas as pd

from src.data import DATA_DIR
from src.ranking_build import vectors, load_lists, KEY, PAIR
from src.ranking_features import embedding_features
from src.ranking_train import files
from src.ranking_config import RANKS
from .stage12_sources import ROOT, DEST, NAMES, save

PAIR_ID = ["request_id","item_id"]
NEW = ["rank_"+name for name in NAMES]


def ranks(requests, sources, columns=NEW):
    parts = []
    for col, source in zip(columns, sources, strict=True):
        lists = [source[q] for q in requests]
        sizes = np.array([len(a) for a in lists])
        part = pd.DataFrame({"request_id":np.repeat(requests,sizes),
                             "item_id":np.concatenate(lists).astype("int32")})
        part[col] = (part.groupby("request_id",sort=False).cumcount()+1).astype("float32")
        assert not part.duplicated(PAIR_ID).any()
        parts.append(part.set_index(PAIR_ID))
    return pd.concat(parts,axis=1).reset_index()


def build(day, smoke=False, *, extension=None):
    base = ROOT/f"day{day}"
    out = DEST/f"day{day}"
    previous = out if extension else base
    if extension:
        out = extension.out
        out.mkdir(exist_ok=True, parents=True)
    paths = files(base)
    if smoke:
        paths = paths[:2]
    if all((out/p.name).exists() for p in paths):
        return
    q = pd.read_parquet(base/"queries.parquet")
    labels = dict(zip(q.request_id,q.targets.map(set)))
    blocks = pd.read_parquet(base/"blocks.parquet").set_index("anchor_item_id").block
    q["block"] = q.anchor_item_id.map(blocks).fillna(-1).astype(int)
    q = q.set_index("request_id")
    sources = extension.sources if extension else [load_lists(out,name) for name in NAMES]
    columns = extension.columns if extension else NEW
    all_ranks = RANKS + NEW + (columns if extension else [])
    assert all(s.keys()==labels.keys() for s in sources)
    print(day,"Загрузка готовых векторов и статистик")
    users = pd.read_parquet(base/"users.parquet").set_index("user_id")
    own = pd.read_parquet(base/"personal.parquet").set_index(KEY)
    locations = pd.read_parquet(DATA_DIR/"catalog.parquet",columns=["item_id","location_id"]).set_index("item_id").location_id
    items = pd.read_parquet(base/"items.parquet",use_threads=False).set_index("item_id").rename(columns={"score":"decaypop_score"})
    typed, original = vectors(base,"typed"), vectors(base,"original")
    seen = set()
    for j,path in enumerate(paths):
        dest = out/path.name
        _,block,start = path.stem.rsplit("-",2)
        block = -1 if path.name.startswith("rows--") else int(block)
        ids = q.index[q.block.eq(block)][int(start):int(start)+500].to_numpy(dtype="int32")
        assert seen.isdisjoint(ids)
        seen.update(ids)
        if dest.exists():
            continue
        old = pd.read_parquet(previous/path.name)
        assert old.request_id.isin(ids).all()
        extra = ranks(ids,sources,columns)
        combined = old.merge(extra,on=PAIR_ID,how="left",validate="one_to_one")
        missing = extra[~pd.MultiIndex.from_frame(extra[PAIR_ID]).isin(pd.MultiIndex.from_frame(old[PAIR_ID]))]
        if len(missing):
            rows = missing.join(q[["user_id","anchor_item_id"]],on="request_id").join(items,on="item_id")
            assert rows.anchor_item_id.ne(rows.item_id).all()
            for col in ["microcat_id","region_id"]:
                assert rows[col].eq(rows.request_id.map(q[col])).all()
            rows = rows.join(users,on="user_id").join(own,on=KEY)
            if block!=-1:
                pairs = pd.read_parquet(base/f"pairs-{block}.parquet").set_index(PAIR)
                rows = rows.join(pairs.rename(columns={"both":"covis_score","favorite":"covis_favorite",
                                                       "message":"covis_message"}),on=PAIR)
            for col in ["covis_score","covis_favorite","covis_message","history_score","user_item_views","user_item_favorites"]:
                rows[col] = rows[col].fillna(0) if col in rows else 0
            a,b = rows.anchor_item_id.map(locations),rows.item_id.map(locations)
            rows["same_location"] = a.eq(b).astype("float32").where(a.notna() & b.notna())
            rows = embedding_features(rows,typed)
            rows = embedding_features(rows,original,columns=(("", "cosine_i2v"),))
            rows["target"] = np.fromiter((i in labels[r] for r,i in zip(rows.request_id,rows.item_id)),"uint8")
            combined = pd.concat([combined,rows.reindex(columns=combined.columns)],ignore_index=True)
        combined["source_count"] = combined[all_ranks].count(axis=1)
        assert not combined.duplicated(PAIR_ID).any() and combined.source_count.between(1,len(all_ranks)).all()
        assert combined.target.notna().all()
        combined = combined.astype({**old.dtypes.to_dict(),**dict.fromkeys(columns,"float32")})
        if extension:
            combined = extension.enrich(combined, len(old))
        save(combined,dest)
        if j%10==0 or j+1==len(paths):
            print(day,"Блок",j+1,"из",len(paths),"строк",len(combined))
    if not smoke:
        assert seen==labels.keys()


if __name__=="__main__":
    build(int(sys.argv[1]),"--smoke" in sys.argv)
