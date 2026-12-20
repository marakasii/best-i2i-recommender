"""Подготовить веса, кандидатов и обе выдачи из чистой копии проекта."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.request import urlopen


PUBLIC_WEIGHTS = "https://github.com/marakasii/best-i2i-recommender/releases/download/yeti65-weights"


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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["extra75", "yeti65", "yeti28", "yeti31"], default="yeti65")
    parser.add_argument("--weights", help="Каталог с весами или базовый HTTPS URL")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if not args.weights and args.model != "yeti65":
        parser.error("Для исследовательской модели укажи --weights")
    output = args.output or Path("results") / args.model
    if output.resolve() == Path.cwd():
        parser.error("Выбери другую папку вывода, в корне лежат эталонные CSV")
    verify = args.model == "yeti65" and Path("SHA256SUMS").is_file()
    if verify:
        for name in ("answer.csv", "answer_extra.csv"):
            if not Path(name).is_file():
                raise FileNotFoundError(name)
    for name in ("catalog", "history", "requests", "requests_extra"):
        path = Path(f"public_dataset/{name}.parquet")
        if not path.is_file():
            raise FileNotFoundError(path)
    print("Проверка и загрузка весов", args.model, flush=True)
    config = install(args.model, args.weights or PUBLIC_WEIGHTS)
    # Общие кандидаты можно повторно использовать при смене ансамбля.
    for command in [
        ["prepare_inference.py", "--behavior"],
        ["prepare_candidates.py"],
        ["predict.py", "--config", str(config), "--output", str(output), "--no-cache"],
    ]:
        print("Запуск", command[0], flush=True)
        subprocess.run([sys.executable, "-u", *command], check=True)
    # Компактный архив поставляется без эталонов. В GitHub оба CSV есть в корне.
    if verify:
        subprocess.run([sys.executable, "-m", "solution.check_submission", str(output)], check=True)
    print("Результат", output.resolve())


if __name__ == "__main__":
    main()
