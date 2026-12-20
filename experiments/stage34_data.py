"""Упаковать только дополнение к stage33.zip. Выполняется локально из корня."""
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd

from .stage27_data import OUT
from .stage33 import standardize, load_day, ndcg

ROOT = Path("artifacts/stage33")
DEST = Path("artifacts/stage34/colab")
MODELS = ("list_softmax", "cross_softmax", "joint_softmax", "joint_listmle", "joint_lambda", "experts_softmax")


def teacher(day):
    # Учитель видел только день 24. Восстанавливаем порядок из stage33_data.pack.
    scores, requests = [], []
    for path in sorted((ROOT/str(day)).glob("*.npz")):
        a = pd.read_parquet(OUT/f"features{day}"/(path.stem+".parquet"),
                            columns=["request_id","position","teacher","target"],use_threads=False)
        with np.load(path) as data:
            ids, labels = data["request"], data["y"]
        a = a[a.request_id.isin(ids)].sort_values(["request_id","position"])
        np.testing.assert_array_equal(a.request_id.unique(), ids)
        i,j = np.where(labels>=0)
        np.testing.assert_array_equal(a.request_id,ids[i])
        np.testing.assert_array_equal(a.position,j+1)
        np.testing.assert_array_equal(a.target,labels[i,j])
        s = np.zeros_like(labels,dtype=np.float32)
        s[i,j] = a.teacher
        scores.append(standardize(s,labels>=0).astype("float32"))
        requests.append(ids)
    return np.concatenate(requests),np.concatenate(scores)


def build():
    DEST.mkdir(exist_ok=True,parents=True)
    with ZipFile("stage33_results_b128.zip") as src, ZipFile(ROOT/"colab/stage33.zip") as base:
        meta = json.loads(src.read("run.json"))
        if meta["smoke"] or meta["data"]!=base.read("data/version.txt").decode() or (
            meta["code"]!=hashlib.sha256(base.read("stage33.py")).hexdigest()):
            raise ValueError("Разные версии этапа 33")
        raw = load_day(ROOT,27)
        with np.load(io.BytesIO(src.read("scores.npz"))) as scores:
            for field in ("item","request"):
                np.testing.assert_array_equal(raw[field],scores[field])
            np.testing.assert_array_equal(raw["y"]>=0,scores["valid"])
            table = pd.read_csv(io.BytesIO(src.read("comparison.csv"))).set_index("model")
            for name in MODELS:
                actual = ndcg(scores[name],raw)
                np.testing.assert_allclose([actual[raw["tune"]].mean(),actual[~raw["tune"]].mean(),actual.mean()],
                                            table.loc[name,["tune","check","full"]].to_numpy(float))
        print("Совпали все шесть моделей и позиции кандидатов",flush=True)
        dst = DEST/"stage34.zip"
        with ZipFile(dst.with_suffix(".partial"),"w",ZIP_DEFLATED) as z:
            z.write(Path(__file__).with_name("stage34.py"),"stage34.py")
            for file in ("scores.npz","run.json","comparison.csv",*(m+".pt" for m in MODELS)):
                z.writestr("previous/"+file,src.read(file))
            for day in (25,26):
                ids,s = teacher(day)
                print(day,len(ids),flush=True)
                buf = io.BytesIO()
                np.savez(buf,request=ids,score=s)
                z.writestr(f"teacher{day}.npz",buf.getvalue())
        dst.with_suffix(".partial").replace(dst)
        print(dst,dst.stat().st_size)


if __name__=="__main__":
    build()
