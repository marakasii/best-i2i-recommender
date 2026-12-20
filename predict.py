"""Ранжирование готовых блоков 16.5. По умолчанию используется резервная модель E."""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
from inference.data import OUT, initialize, save, USER_PARTS
from inference.ranking import Ranker, Features
from inference.answers import publish


def cache_key(config, folder, main_only):
    h = hashlib.sha256()
    for path in [config, folder/"model.cbm",folder/"columns.json",OUT/"inputs.json",
                 Path(__file__),Path("inference/ranking.py")]:
        h.update(path.read_bytes())
    spec = json.loads(config.read_text())
    if "correction_model" in spec:
        h.update(Path(spec["correction_model"]).read_bytes())
        h.update(Path("inference/correction.py").read_bytes())
        h.update(Path("inference/sequence_graph.py").read_bytes())
    if "pair_model" in spec:
        from experiments.profiles import OUT as profiles
        for p in (Path(spec["pair_model"]),Path("inference/blend.py"),profiles/"clusters.parquet",OUT/"profiles.parquet"):
            h.update(p.read_bytes())
    if "mlp_dir" in spec:
        mlp = Path(spec["mlp_dir"])
        descriptor = mlp/"extra_ensemble.json"
        members = json.loads(descriptor.read_text())["members"]
        for p in (Path("inference/mlp.py"), descriptor, mlp/"columns.json",
                  mlp/"preprocessing.json", *(mlp/f"{name}.pt" for name in members)):
            h.update(p.read_bytes())
    h.update(str(main_only).encode())
    return h.hexdigest()[:20]


def run(config, source, output, main_only, *, no_cache=False):
    q = initialize()
    if not (OUT/"ready").exists():
        raise ValueError("Сначала запусти prepare_inference.py")
    if main_only:
        q = q[q.main_order.notna()]
    spec = json.loads(config.read_text())
    if "mlp_dir" in spec:
        import torch
        torch.set_num_threads(2)
    ranker = Ranker(config)
    paths = sorted(source.glob("*.parquet"))
    if not paths:
        raise ValueError(f"{source}: нужны блоки кандидатов этапа 16.5")
    if not no_cache:
        folder = Path(spec["model_dir"])
        cache = OUT/"predictions"/cache_key(config,folder,main_only)
        cache.mkdir(exist_ok=True,parents=True)
    features = Features(ranker)
    requests = q.set_index("request_id",drop=False)
    staged = []
    seen = set()
    for i,path in enumerate(paths):
        target = None
        if not no_cache:
            signature = hashlib.sha256(f"{path.resolve()}:{path.stat().st_size}:{path.stat().st_mtime_ns}".encode()).hexdigest()
            target = cache/(signature+".parquet")
        if target is None or not target.exists():
            raw = pd.read_parquet(path)
            if main_only:
                raw = raw[raw.request_id.isin(requests.index)]
            if raw.empty:
                continue
            ids = raw.request_id.unique()
            batch = requests.loc[ids].reset_index(drop=True)
            parts = []
            for _,part in batch.groupby(batch.user_id%USER_PARTS):
                for start in range(0,len(part),500):
                    block = part.iloc[start:start+500]
                    rows = raw[raw.request_id.isin(block.request_id)]
                    # Маркер пустого списка — одна строка с отсутствующим item_id.
                    if (rows.item_id.isna() & rows.request_id.duplicated(keep=False)).any():
                        raise ValueError("Пустой список смешан с кандидатами")
                    candidates = rows.dropna(subset=["item_id"]).copy()
                    # У выбранных источников может не быть кандидатов для части запросов.
                    # Ranker.top сохранит все request_id и вернёт для них пустой список.
                    scored = candidates if candidates.empty else features.assemble(block, candidates)
                    parts.append(ranker.top(scored,block.request_id))
            part = pd.concat(parts).rename("ids")
            if target is not None:
                save(part.reset_index(),target)
        else:
            part = pd.read_parquet(target).set_index("request_id").ids
        if not part.index.is_unique or not seen.isdisjoint(part.index):
            raise ValueError("Один запрос попал в несколько блоков")
        seen.update(part.index)
        staged.append(part)
        if i%20==0:
            print("Готово",len(seen),"из",len(q),flush=True)
    if not staged:
        raise ValueError("Нет предсказаний для выбранных запросов")
    publish(pd.concat(staged),q,features.catalog,features.past,output,main_only=main_only)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config",type=Path,default=Path("configs/E.json"))
    p.add_argument("--source",type=Path,default=OUT/"candidates")
    p.add_argument("--output",type=Path,default=Path("."))
    p.add_argument("--main-only",action="store_true")
    p.add_argument("--no-cache", action="store_true",
                   help="Заново посчитать скоры готовых кандидатов без чтения и записи кэша предсказаний")
    run(**vars(p.parse_args()))
