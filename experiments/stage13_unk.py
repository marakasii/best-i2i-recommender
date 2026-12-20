"""13.2.1. Сравнение на тех же векторах запросов и одном каталоге."""
import json
import numpy as np
import pandas as pd

from .stage13_faiss import DATA, LOCAL, OUT as FAISS
from .stage13 import OUT

RANK = OUT.parent/"stage13_rank"


def audit(day=27):
    name = f"day{day}.parquet"
    a, b = [pd.read_parquet(folder/name).set_index("request_id") for folder in (LOCAL, FAISS)]
    b = b.loc[a.index]
    assert np.array_equal(np.stack(a.vector), np.stack(b.vector))
    ids = pd.Index(np.load(DATA/"item.npy"))
    lookup = np.load(DATA/"lookup.npy", mmap_mode="r")
    active = np.load(DATA/"active.npy", mmap_mode="r")
    meta = np.load(DATA/"all_meta.npy", mmap_mode="r")
    vectors = np.load(RANK/"items.npy", mmap_mode="r")
    q = pd.read_parquet(DATA/name).set_index("request_id").loc[a.index]
    left = ids.get_indexer(np.concatenate(a.ids.values))
    right = ids.get_indexer(np.concatenate(b.ids.values))
    assert min(left.min(),right.min())>=0
    assert a.ids.str.len().equals(b.ids.str.len())
    def unknown(idx):
        return (lookup[idx]==1) | (active[idx]>day)
    ends = a.ids.str.len().cumsum().to_numpy()
    full = a.ids.str.len().to_numpy()==100
    rows = []
    for lo,hi,scores in zip(np.r_[0,ends[:-1]],ends,a.scores):
        u,v = left[lo:hi],right[lo:hi]
        tie = len(u)==100 and scores[-1]==scores[-2]
        same = tie and unknown(u[-2:]).all() and np.array_equal(meta[u[-1]],meta[u[-2]])
        identical = same and np.array_equal(vectors[u[-1]],vectors[u[-2]])
        diff = set(u)^set(v)
        # Проверяем все заменённые ID, включая объявления, которых в первой сотне нет.
        swapped = np.array(list(diff),dtype=int)
        single = bool(diff) and unknown(swapped).all() and (meta[swapped]==meta[swapped[0]]).all()
        rows.append((tie,same,identical,bool(diff),single,len(diff)//2))
    result = pd.DataFrame(rows,index=a.index,columns=["tie","same_unk_meta","equal_vector",
                                                      "changed","only_one_unk_group","replaced"])
    pos = np.concatenate(q.pos.values)
    summary = dict(day=day, requests=len(q), full=int(full.sum()), **result.sum().astype(int).to_dict(),
                   unk_catalog=float(unknown(np.arange(len(ids))).mean()),
                   unk_top100=float(unknown(left).mean()), unk_targets=float(unknown(pos).mean()))
    result.to_parquet(OUT/f"unk{day}.parquet")
    (OUT/f"unk{day}.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)


def target_breakdown():
    """У объявления с UNK к дню 27 уже могут быть просмотры и контакты."""
    t = pd.read_parquet(OUT.parent/"cold/targets.parquet")
    idx = pd.Index(np.load(DATA/"item.npy")).get_indexer(t.item_id)
    assert idx.min()>=0
    unk = np.load(DATA/"lookup.npy", mmap_mode="r")[idx] == 1
    t["segment"] = np.select([~unk,t.unseen,t.item_views>=2],
        ["ID в словаре","UNK без событий","UNK с 2+ просмотрами"], default="UNK с событиями, 0–1 просмотр")
    pred = pd.read_parquet(LOCAL/"day27.parquet").set_index("request_id").ids
    t["found_t"] = [i in pred.at[r] for r,i in zip(t.request_id,t.item_id)]
    t["gain"] = t.weight*t.found_t
    table = t.groupby("segment").agg(pairs=("item_id","size"),mass=("weight","sum"),
                                     hits=("found_t","sum"),recall_contribution=("gain","sum"))
    assert np.isclose(table.mass.sum(),1)
    table.to_csv(OUT/"unk_targets.csv")
    print(table.to_string())


if __name__=="__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    for d in (27,26):
        audit(d)
    target_breakdown()
