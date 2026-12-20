"""33.1. Компактные сотни для Colab. Сначала выполнить этапы 27 и 29–31."""
from pathlib import Path
import hashlib
import zipfile
import json
import numpy as np
import pandas as pd
from catboost import CatBoostRanker

from src.data import DAY_US, HOUR_US, TIME_COL as T
from src.ranking_build import vectors
from inference.correction import SESSION, GAPS, adjusted
from .stage27_data import BASE, ROOT, OUT
from .stage29_31 import queries, DEST, blocks
from .stage25 import standardize

SAVE = Path("artifacts/stage33")
KEY = ["user_id", "microcat_id", "region_id"]
COLUMNS = BASE + SESSION + GAPS
K, H = 100, 32


def history(q, events, cutoff):
    # Ровно одна последовательность на группу покупателя, самая свежая позиция первая.
    e = events[events[T].between(cutoff-7*DAY_US, cutoff, inclusive="left")]
    keys = q[KEY].drop_duplicates().reset_index(drop=True)
    e = e.merge(keys.assign(idx=keys.index), on=KEY)
    e = e.sort_values(["idx", T, "item_id", "kind"], ascending=[True, False, True, True])
    e["pos"] = e.groupby("idx", sort=False).cumcount()
    e = e[e.pos < H]
    i, j = e.idx.to_numpy(), e.pos.to_numpy()
    items = np.zeros((len(keys), H), dtype=np.int64)
    hist = np.zeros((*items.shape, 7), np.float32)
    items[i, j] = e.item_id
    hist[i, j, :3] = np.eye(3)[e.kind.to_numpy()-1]
    hist[i, j, 3] = np.log1p((cutoff-e[T])*60/HOUR_US)/10
    hist[i, j, 4] = j/H
    hist[i, j, 5] = np.log1p(-e.groupby("idx")[T].diff().fillna(0)*60/HOUR_US)/10
    group = pd.MultiIndex.from_frame(keys).get_indexer(pd.MultiIndex.from_frame(q[KEY]))
    return items, hist, pd.Series(group, index=q.index)


def unit_vectors(ids, kv):
    unique, inv = np.unique(ids.ravel(), return_inverse=True)
    ix = np.array([kv.key_to_index.get(str(v), -1) for v in unique])
    v = kv.vectors[ix].copy()
    v[ix < 0] = 0
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)
    return v[inv].reshape(*ids.shape, -1)


def pack(a, q, past, kv, correction=None):
    a = a.sort_values(["request_id", "position"])
    ids, start = np.unique(a.request_id, return_index=True)
    r = q.loc[ids]
    n = len(ids)
    i = np.repeat(np.arange(n), np.diff(np.r_[start, len(a)]))
    j = a.position.to_numpy(dtype=int)-1
    if not np.array_equal(j, np.arange(len(a))-start[i]):
        raise ValueError("Нарушен порядок сотни")
    def dense(values, fill=0):
        v = np.asarray(values)
        out = np.full((n, K, *v.shape[1:]), fill, dtype=v.dtype)
        out[i, j] = v
        return out
    items = dense(a.item_id.to_numpy(np.int64))
    seq, hist, group = past
    ix = group.loc[ids].to_numpy()
    prev, h = seq[ix], hist[ix]
    active = h[:, :, :3].sum(-1)>0
    h[:, :, 6] = (prev == r.anchor_item_id.to_numpy()[:, None]) & active
    # Координаты Word2Vec разных дней не выровнены. Косинусы инвариантны к повороту.
    cand, seq_v = unit_vectors(items, kv), unit_vectors(prev, kv)
    sim = cand @ seq_v.transpose(0, 2, 1)
    sim = np.rint(sim.clip(-1, 1)*125).astype("int8")
    sim[(items[:, :, None] == prev[:, None, :]) & active[:, None, :]] = 127
    x = a[COLUMNS].to_numpy(np.float32)
    x = np.sign(x)*np.log1p(np.abs(x))
    result = dict(x=dense(x.astype("float16")), hist=h.astype("float16"), sim=sim,
                  y=dense(a.target.to_numpy("int8"), -1), total=r.targets.str.len().to_numpy("int32"),
                  last=r["last"].to_numpy(bool), request=ids,
                  seen=dense((a.user_item_views.gt(0)|a.user_item_favorites.gt(0)).to_numpy(bool)))
    if correction is not None:
        b = a.baseline.to_numpy()
        delta = correction.predict(a[correction.feature_names_], thread_count=1)
        result.update(yeti65=dense(standardize(b,start)), yeti31=dense(adjusted(b,start,delta,.4)),
                      tune=r.tune.to_numpy(bool), user=r.user_id.to_numpy(), item=items)
    return result


def prepare(day):
    folder = SAVE/str(day)
    folder.mkdir(exist_ok=True, parents=True)
    valid = day == 27
    q = queries(day)
    model = None
    if valid:
        ref = pd.read_parquet(OUT.parent/"stage26/requests.parquet", columns=["tune"])
        q = q[q["last"]].join(ref)
        model = CatBoostRanker().load_model(str(DEST/"sequence_graph.cbm"))
    cutoff = (day-28)*DAY_US
    e = pd.read_parquet(OUT.parent/"stage14/events.parquet",
                        filters=[(T,">=",cutoff-7*DAY_US),(T,"<",cutoff)],use_threads=False)
    past = history(q,e,cutoff)
    del e
    print(day, "История готова", flush=True)
    kv = vectors(ROOT/f"day{day}", "original")
    count = 0
    for b,path in enumerate(blocks(day)):
        target = folder/(path.stem+".npz")
        if target.exists():
            with np.load(target) as z:
                count += len(z["request"])
            continue
        cols = ["request_id","position","item_id","target"] + (["baseline"] if valid else [])
        a = pd.read_parquet(OUT/f"features{day}"/path.name,columns=cols+BASE+SESSION,use_threads=False)
        if valid:
            for name in ("sequence","graph"):
                a = a.join(pd.read_parquet(DEST/f"{name}{day}"/path.name))
        a = a.join(pd.read_parquet(OUT/f"gaps{day}"/path.name))
        a = a[a.position.le(K) & a.request_id.isin(q.index)]
        if not valid:
            # При одном классе внутри запроса нет пар для обучения ранжированию.
            positives = a.groupby("request_id").target.transform("sum")
            a = a[(positives>0) & (positives<a.groupby("request_id").target.transform("size"))]
        if a.empty:
            continue
        data = pack(a,q,past,kv,model)
        count += len(data["request"])
        tmp = target.with_suffix(".partial")
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, **data)
        tmp.replace(target)
        if b%20==0:
            print(day,b,count,flush=True)
    print(day, "Всего", count, flush=True)
    if valid and count != len(q):
        raise ValueError("Не все запросы валидации сохранены")
    (folder/"ready").write_text(str(count))


def package():
    colab = SAVE/"colab"
    colab.mkdir(exist_ok=True)
    files = [SAVE/"features.json"]
    for day in ("25","26","27"):
        files += [SAVE/day/"ready", *sorted((SAVE/day).glob("*.npz"))]
    dest = colab/"stage33.zip"
    checksum = hashlib.sha256()
    with zipfile.ZipFile(dest.with_suffix(".partial"),"w") as archive:
        archive.write(Path(__file__).with_name("stage33.py"),"stage33.py")
        for path in files:
            blob = path.read_bytes()
            checksum.update(blob)
            archive.writestr("data/"+path.relative_to(SAVE).as_posix(),blob)
        archive.writestr("data/version.txt",checksum.hexdigest())
    dest.with_suffix(".partial").replace(dest)
    print(dest, dest.stat().st_size,"байт")


if __name__ == "__main__":
    SAVE.mkdir(exist_ok=True, parents=True)
    (SAVE/"features.json").write_text(json.dumps(COLUMNS))
    for day in (27,25,26):
        prepare(day)
    package()
