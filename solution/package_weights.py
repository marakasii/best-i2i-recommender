"""Сборка файлов для релиза из проверенных комплектов моделей."""
import json
from pathlib import Path
import shutil

from inference.bundle import verify
from experiments.registry import digest

DEST = Path("artifacts/release/weights")


def package():
    from gensim.models import KeyedVectors

    DEST.mkdir(parents=True, exist_ok=True)
    converted = {}
    for model in ("extra75", "yeti65"):
        root = Path("artifacts/bundles") / model
        bundle = verify(root)
        config = Path(f"configs/{model}.json")
        if json.loads(config.read_text()) != json.loads((root / "inference.json").read_text()):
            raise ValueError(f"Конфигурация {model} отличается от комплекта")
        files = {}
        for name, checksum in bundle["files"].items():
            if name == "inference.json":
                continue
            src = root / name
            if name.endswith(".kv"):
                # Для поиска нужны только ключи в исходном порядке и матрица .npy.
                name += ".txt"
                if checksum not in converted:
                    vectors = KeyedVectors.load(str(src), mmap="r")
                    keys = DEST / (src.parent.name + ".tmp")
                    with keys.open("w", encoding="utf-8", newline="\n") as out:
                        for i, key in enumerate(vectors.index_to_key):
                            if not isinstance(key, str) or vectors.key_to_index[key] != i or "\n" in key:
                                raise ValueError(f"Неверный ключ в строке {i}")
                            print(key, file=out)
                    del vectors
                    converted[checksum] = digest(keys)
                    keys.replace(DEST / converted[checksum])
                checksum = converted[checksum]
            target = DEST / checksum
            if not target.exists():
                shutil.copyfile(src, target)
            if digest(target) != checksum:
                raise ValueError(f"Повреждён файл {target}")
            files[name] = checksum
        manifest = {"config_sha256": digest(config), "files": files}
        Path(f"solution/weights/{model}.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(model, len(files), flush=True)
    for model in ("yeti28", "yeti31"):
        package_correction(model)


def package_correction(model="yeti28"):
    # Только один новый файл, остальные контрольные суммы берутся у Yeti65.
    config = Path(f"configs/{model}.json")
    spec = json.loads(config.read_text())
    path = Path(spec.pop("correction_model"))
    spec.pop("correction_scale")
    if spec != json.loads(Path("configs/yeti65.json").read_text()):
        raise ValueError("Для этой поправки нужен базовый Yeti65")
    manifest = json.loads(Path("solution/weights/yeti65.json").read_text())
    if manifest["config_sha256"] != digest(Path("configs/yeti65.json")):
        raise ValueError("Обнови комплект Yeti65")
    checksum = digest(path)
    shutil.copyfile(path, DEST/checksum)
    manifest["files"][str(path)] = checksum
    manifest["config_sha256"] = digest(config)
    Path(f"solution/weights/{model}.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    package()
