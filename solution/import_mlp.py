"""Установить веса 23.5 из mlp_final_ranker.zip или mlp_final.zip."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from inference.mlp import ResidualEnsemble


def install(archive, dest):
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp, ZipFile(archive) as source:
        folder = Path(tmp) / "ranker"
        folder.mkdir()
        descriptor = "extra_ensemble.json"
        members = json.loads(source.read(descriptor))["members"]
        if members != ["residual_seed42", "residual_seed43", "residual_seed44"]:
            raise ValueError("Ожидаются веса трёх моделей этапа 23.5")
        for name in (descriptor, "columns.json", "preprocessing.json", *(f"{m}.pt" for m in members)):
            (folder / name).write_bytes(source.read(name))
        model = ResidualEnsemble(folder)
        if len(model.columns) != 55:
            raise ValueError("Ожидаются 55 признаков этапа 23.5")
        folder.rename(dest)
    print(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--dest", type=Path, default=Path("artifacts/colab/final_ranker"))
    install(**vars(parser.parse_args()))
