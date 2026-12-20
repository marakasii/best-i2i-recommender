"""Инвентаризация уже обученных моделей. Без записи в каталоги обучения."""
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from inference.ranking import Ranker
from .audit import check_columns, load_config
from .stage15_run import MODES, ROOT
from .stage18 import BLEND

OUT = ROOT / "registry"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def environment():
    packages = ("numpy", "pandas", "pyarrow", "gensim", "faiss-cpu", "catboost", "torch")
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": {k: version(k) for k in packages}}


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def configs(plan):
    paths = {name: Path(p) for name, p in plan["models"].items()}
    # HNM меняет только способ обучения, поэтому схема источников остаётся как у E.
    choice = ROOT/"stage15/choice.json"
    if choice.exists():
        variant = json.loads(choice.read_text())["variant"]
        spec = json.loads(paths[variant].read_text())
        for mode in MODES:
            name = f"hnm-{variant}-{mode}"
            folder = ROOT/"stage15/full"/variant/mode
            paths[name] = OUT/f"{name}.json"
            save_json(paths[name], dict(spec, model_dir=str(folder)))
    return paths


def describe(model, columns, path):
    check_columns(columns)
    params = model.get_all_params()
    return {"path": str(path), "sha256": digest(path), "columns": columns,
            "trees": model.tree_count_, "params": {k: params[k] for k in
            ("loss_function", "depth", "learning_rate", "random_seed")}}


def record(path):
    config = json.loads(path.read_text())
    folder = Path(config["model_dir"])
    if not (folder/"result.json").exists():
        return {"status": "pending", "config": config}
    if "mlp_dir" in config and not (Path(config["mlp_dir"]) / "extra_ensemble.json").exists():
        return {"status": "pending", "config": config}
    ranker = Ranker(path)
    models = [describe(ranker.model, ranker.columns, folder/"model.cbm")]
    if ranker.blend:
        pair = ranker.blend.model
        models.append(describe(pair, pair.feature_names_, Path(config["pair_model"])))
        metrics = pd.read_csv(ROOT/"stage17/models.csv", index_col=0).loc[BLEND]
    else:
        metrics = json.loads((folder/"result.json").read_text())
    mlp_files = {}
    if "mlp_dir" in config:
        mlp = Path(config["mlp_dir"])
        descriptor = mlp / "extra_ensemble.json"
        members = json.loads(descriptor.read_text())["members"]
        for file in [descriptor, mlp / "columns.json", mlp / "preprocessing.json",
                     *(mlp / f"{member}.pt" for member in members)]:
            mlp_files[str(file)] = digest(file)
        # Два ансамбля используют одинаковую MLP, но разные ранжировщики и веса.
        table = pd.read_csv(ROOT / "stage25/comparison.csv", index_col=0)
        row = table.loc[path.stem]
        metrics = {"NDCG@10": row["full"], "Recall@100": row["recall"]}
    return {"status": "ready", "config": config, "models": models, "mlp_files": mlp_files,
            "config_sha256": digest(path), "columns_sha256": digest(folder/"columns.json"),
            "metrics": {k: float(metrics[k]) for k in ("NDCG@10", "Recall@100")}}


def main():
    plan = load_config()
    if plan["train_days"] != [24, 25, 26] or plan["validation_day"] != 27:
        raise ValueError("Готовые модели относятся к срезам 24–26 с проверкой на дне 27")
    OUT.mkdir(parents=True, exist_ok=True)
    records = {}
    for name, path in configs(plan).items():
        entry = record(path)
        records[name] = dict(entry, config_path=str(path))
        print(name, entry["status"], entry.get("metrics", ""))
    save_json(OUT/"manifest.json", {"protocol": plan, "environment_at_scan": environment(),
                                    "runs": records})


if __name__ == "__main__":
    main()
