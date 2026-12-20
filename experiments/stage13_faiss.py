"""Повторный поиск по векторам локального экспорта. FAISS запускается отдельно от torch."""
import argparse
from pathlib import Path
import json
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

from src.metrics import evaluate, summarize

DATA = Path("artifacts/transformer/v1")
LOCAL = DATA.parent / "recovered"
OUT = DATA.parent / "faiss_export"


def embed(checkpoint, day, path):
    import torch
    from export_transformer import load
    torch.set_num_threads(2)
    db, model = load(DATA, checkpoint, "cpu")
    vectors = np.lib.format.open_memmap(path, mode="w+", dtype="float32", shape=(len(db.ids), model.cfg.dim))
    with torch.no_grad():
        for i in range(0,len(db.ids),32768):
            idx = np.arange(i,min(i+32768,len(db.ids)))
            vectors[i:i+len(idx)] = model.candidates(torch.as_tensor(db.features(idx,day))).numpy()


def search(day, path):
    import faiss
    faiss.omp_set_num_threads(2)
    vectors = np.load(path, mmap_mode="r")
    ids = np.load(DATA/"item.npy", mmap_mode="r")
    bounds = np.load(DATA/"bounds.npy")
    name = f"day{day}.parquet"
    q = pd.read_parquet(DATA/name)
    query = pd.read_parquet(LOCAL/name).set_index("request_id").vector
    targets, pred, output = {}, {}, []
    for group, frame in q.groupby("group"):
        lo, hi = bounds[group:group+2]
        order = np.random.default_rng(42+int(group)).permutation(np.arange(lo,hi,dtype="int32"))
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors[order])
        for start in range(0,len(frame),256):
            part = frame.iloc[start:start+256]
            vec = np.stack(query.loc[part.request_id])
            depth = min(len(order),101+part.past.map(len).max())
            scores, positions = index.search(vec,int(depth))
            for r, sim, idx, v in zip(part.itertuples(),scores,positions,vec):
                blocked = {r.idx,*r.past}
                chosen = [j for j,i in enumerate(order[idx]) if i not in blocked][:100]
                found = order[idx[chosen]]
                pred[r.request_id] = found.tolist()
                targets[r.request_id] = frozenset(r.pos)
                output.append((r.request_id,ids[found],sim[chosen],v))
    stats = summarize(evaluate(targets,pred)).to_dict()
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(output,columns=["request_id","ids","scores","vector"]).to_parquet(OUT/name,index=False)
    (OUT/f"day{day}.json").write_text(json.dumps(stats,indent=2))
    print(day,stats,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--days",type=int,nargs="+",default=[27,26])
    p.add_argument("--checkpoint",default="best.pt")
    p.add_argument("--embed")
    args = p.parse_args()
    if args.embed:
        embed(args.checkpoint,args.days[0],args.embed)
    else:
        with tempfile.TemporaryDirectory(dir=LOCAL) as tmp:
            for day in args.days:
                path = Path(tmp)/"vectors.npy"
                subprocess.run([sys.executable,"-m","experiments.stage13_faiss","--days",str(day),
                                "--checkpoint",args.checkpoint,"--embed",str(path)],check=True)
                search(day,path)
