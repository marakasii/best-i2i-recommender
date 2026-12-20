"""Подготовить веса, кандидатов и обе выдачи из чистой копии проекта."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.request import urlopen


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def install(model, source):
    config = Path(f"configs/{model}.json")
    manifest = json.loads(Path(f"solution/weights/{model}.json").read_text())
    if digest(config) != manifest["config_sha256"]:
        raise ValueError(f"Изменилась конфигурация {config}")
    for name, checksum in manifest["files"].items():
        target = Path(name)
        if not target.resolve().is_relative_to(Path("artifacts").resolve()):
            raise ValueError(name)
        if target.exists():
            if digest(target) != checksum:
                raise ValueError(f"Другие веса в {target}. Нужна чистая копия.")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".partial")
        if source.startswith("https://"):
            with urlopen(source.rstrip("/") + "/" + checksum, timeout=120) as response, tmp.open("wb") as out:
                shutil.copyfileobj(response, out, length=1024**2)
        else:
            shutil.copyfile(Path(source) / checksum, tmp)
        if digest(tmp) != checksum:
            tmp.unlink()
            raise ValueError(f"Не совпала контрольная сумма {name}")
        tmp.replace(target)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["extra75", "yeti65", "yeti28"], required=True)
    parser.add_argument("--weights", required=True, help="Каталог с весами или базовый HTTPS URL")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    for name in ("catalog", "history", "requests", "requests_extra"):
        path = Path(f"public_dataset/{name}.parquet")
        if not path.is_file():
            raise FileNotFoundError(path)
    config = install(args.model, args.weights)
    output = args.output or Path("results") / args.model
    # Общие кандидаты можно повторно использовать при смене ансамбля.
    for command in [
        ["prepare_inference.py", "--behavior"],
        ["prepare_candidates.py"],
        ["predict.py", "--config", str(config), "--output", str(output), "--no-cache"],
    ]:
        subprocess.run([sys.executable, "-u", *command], check=True)


if __name__ == "__main__":
    main()
