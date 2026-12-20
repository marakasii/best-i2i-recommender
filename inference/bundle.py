"""Сохранение файлов инференса с путями относительно чистой копии проекта."""
import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from experiments.registry import OUT as REGISTRY, digest, save_json
from .data import OUT


def relative(name):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or path == Path("."):
        raise ValueError(f"Недопустимый относительный путь {path}")
    return path


def files(entry, ranker_only):
    if entry["status"] != "ready":
        raise ValueError("Модель ещё не готова")
    spec = entry["config"]
    if not ranker_only and "transformer_score" in entry["models"][0]["columns"]:
        raise ValueError("Для этой модели нужны дополнительные скоры Transformer")
    expected = {relative(m["path"]): m["sha256"] for m in entry["models"]}
    expected[relative(spec["model_dir"])/"columns.json"] = entry["columns_sha256"]
    if "mlp_dir" in spec:
        expected.update({relative(name): value for name, value in entry["mlp_files"].items()})
    if "pair_model" in spec:
        expected[Path("artifacts/experiments/profiles/clusters.parquet")] = None
    if not ranker_only:
        for kind in ("original", "typed"):
            vectors = OUT/kind/"vectors.kv"
            expected[vectors] = None
            expected[vectors.with_suffix(".kv.vectors.npy")] = None
            for extra in vectors.parent.glob("vectors.kv.*.npy"):
                expected[extra] = None
    return expected


def verify(root):
    root = Path(root)
    manifest = json.loads((root/"manifest.json").read_text())
    for name, checksum in manifest["files"].items():
        if digest(root/relative(name)) != checksum:
            raise ValueError(f"Изменён файл {name}")
    return manifest


def export(name, dest, ranker_only=False):
    registry = json.loads((REGISTRY/"manifest.json").read_text())
    entry = registry["runs"][name]
    expected = files(entry, ranker_only)
    if dest.exists():
        raise FileExistsError(f"Для новой версии выбери свободный путь вместо {dest}")
    for path in expected:
        if not path.is_file():
            raise FileNotFoundError(f"Не готов обязательный файл {path}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Отдельная временная папка исключает смешивание старых и новых весов.
    with TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp)/"bundle"
        for path, checksum in expected.items():
            target = root/path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            actual = digest(target)
            if checksum is not None and actual != checksum:
                raise ValueError(f"{path} изменился после построения реестра")
            expected[path] = actual
        save_json(root/"inference.json", entry["config"])
        expected[Path("inference.json")] = digest(root/"inference.json")
        save_json(root/"manifest.json", {
            "name": name, "scope": "ranker" if ranker_only else "inference",
            "environment_at_scan": registry["environment_at_scan"],
            "protocol": registry["protocol"], "metrics": entry["metrics"],
            "files": {str(p): checksum for p, checksum in expected.items()},
        })
        root.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    create = sub.add_parser("export")
    create.add_argument("name")
    create.add_argument("folder", type=Path)
    create.add_argument("--ranker-only", action="store_true")
    sub.add_parser("verify").add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.action == "export":
        export(args.name, args.folder, args.ranker_only)
    data = verify(args.folder)
    print(data["name"], data["scope"], len(data["files"]), "файлов проверено")
