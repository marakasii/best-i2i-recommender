"""Блоки с теми же парами, что в Colab. Дополняем их признаками 14.1."""
from io import BytesIO
from zipfile import ZipFile
import json
import numpy as np
import pandas as pd

from .stage25 import OUT, DATA
from .stage14_train import Behavior, VARIANTS
from .ranker import ROOT, files


def prepare():
    dest = OUT/"blocks"
    dest.mkdir(parents=True,exist_ok=True)
    spec = DATA/"final_ranker"
    base = json.loads((spec/"columns.json").read_text())
    extra = VARIANTS["all"]
    enrich = Behavior(lambda day, frame: frame, extra)
    with ZipFile(DATA/"mlp.zip") as src, ZipFile(DATA/"mlp_extra.zip") as profiles:
        for day in (26,25,24,27):
            for i,path in enumerate(files(ROOT/f"day{day}")):
                k = f"{day}/{i:03}.parquet"
                output = dest/f"{day}-{i:03}.parquet"
                if output.exists() or k not in src.namelist():
                    continue
                a = pd.read_parquet(BytesIO(src.read(k)),use_threads=False)
                b = pd.read_parquet(BytesIO(profiles.read(k)),use_threads=False)
                rows = pd.read_parquet(path,columns=["request_id","item_id","target"],use_threads=False)
                rows = rows[rows.request_id.isin(a.request_id)].sort_values("request_id",kind="stable")
                for col in ["request_id","target"]:
                    np.testing.assert_array_equal(rows[col],a[col])
                behavior = enrich(day,rows).reset_index(drop=True)
                frame = pd.concat([a,b,behavior[extra].astype("float32")],axis=1)
                cols = ["request_id","target","n_targets",*base,*extra]
                assert len(frame)==len(a) and frame.columns.is_unique
                tmp = output.with_suffix(".partial")
                frame[cols].to_parquet(tmp,index=False,compression="zstd")
                tmp.replace(output)
                if i%20==0:
                    print(day,i,flush=True)
        assert len(list(dest.glob("*.parquet")))==sum(k.endswith(".parquet") for k in src.namelist())
    (dest/"ready").touch()


if __name__=="__main__":
    prepare()
