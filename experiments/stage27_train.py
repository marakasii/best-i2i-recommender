"""Сравнение негативов при одинаковой модели. Затем абляции на полных сотнях."""
import pandas as pd
from catboost import CatBoostClassifier

from .stage27_data import BASE, OUT, ROOT, files
from .stage27_features import SESSION, RELATIVE, add_session, relative

MODES = {"random40":BASE, "hard20_random20":BASE, "top100":BASE,
         "full":BASE+SESSION+RELATIVE, "session":BASE+SESSION, "relative":BASE+RELATIVE}


def sample(a):
    # Сравниваем одни и те же запросы и одни и те же положительные примеры.
    pos = a.target.eq(1) & a.position.le(100)
    use = a.request_id.isin(a.loc[pos,"request_id"])
    neg = a.target.eq(0)
    hard = a.position.where(neg).groupby(a.request_id).rank().le(20)
    easy = a.random_rank.where(~hard).groupby(a.request_id).rank().le(20)
    return {"random40":use & (pos | a.random_rank.le(40)),
            "hard20_random20":use & (pos | hard | easy),
            "top100":use & a.position.le(100)}


def blocks(day):
    paths = sorted((OUT/str(day)).glob("*.parquet"))
    assert len(paths)==len(files(ROOT/f"day{day}"))
    return paths


def fit(name,parts):
    dest = OUT/f"{name}.cbm"
    if dest.exists():
        return
    cols = MODES[name]
    x = pd.concat(parts,ignore_index=True)
    print(name,len(x),int(x.target.sum()),flush=True)
    model = CatBoostClassifier(iterations=120,depth=6,learning_rate=.13,random_seed=42,
                               thread_count=3,allow_writing_files=False,verbose=40)
    model.fit(x[cols],x.target)
    model.save_model(str(dest))


def mine():
    parts = {k:[] for k in ("random40","hard20_random20")}
    for day in (25,26):
        for path in blocks(day):
            a = pd.read_parquet(path,use_threads=False)
            masks = sample(a)
            for k in parts:
                parts[k].append(a.loc[masks[k], BASE+["target"]].astype("float32"))
    for name in parts:
        fit(name,parts[name])
        parts[name].clear()


def enrich(day):
    folder = OUT/f"features{day}"
    folder.mkdir(exist_ok=True)
    q = pd.read_parquet(ROOT/f"day{day}/queries.parquet").set_index("request_id")
    session = pd.read_parquet(OUT/f"session{day}.parquet")
    for path in blocks(day):
        dest = folder/path.name
        if dest.exists():
            continue
        a = pd.read_parquet(path,use_threads=False)
        top = a.position.le(100)
        if day!=27:
            top &= a.request_id.isin(a.loc[top & a.target.eq(1),"request_id"])
        a = a[top].reset_index(drop=True)
        s = add_session(a,q,session)
        r = relative(a)
        result = pd.concat([a,s,r],axis=1)
        tmp = dest.with_suffix(".partial")
        result.to_parquet(tmp,index=False,compression="zstd")
        tmp.replace(dest)
    print("features",day,flush=True)


def train():
    if not all((OUT/f"{n}.cbm").exists() for n in list(MODES)[:2]):
        mine()
    for day in (27,25,26):
        enrich(day)
    for name in ("top100","full","session","relative"):
        if (OUT/f"{name}.cbm").exists():
            continue
        cols = MODES[name]+["target"]
        parts = [pd.read_parquet(path,columns=cols,use_threads=False).astype("float32")
                 for d in (25,26) for path in sorted((OUT/f"features{d}").glob("*.parquet"))]
        fit(name,parts)
        del parts


if __name__=="__main__":
    train()
