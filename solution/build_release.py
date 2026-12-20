"""Минимальный код для запуска. Веса и исходные данные поставляются отдельно."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

# Явный состав архива исключает локальные данные, учебные материалы и логи.
MODULES = {
    "experiments": "category cold geo profiles stage12_rows stage12_sources stage14_data stage14_features",
    "inference": "__init__ answers blend candidates correction data mlp ranking verify",
    "src": "__init__ corpus corpus_search covisitation covisitation_model data decaypop filters "
           "metrics ranking_build ranking_config ranking_features ranking_train repeats validation",
}


def build():
    dest = Path("artifacts/release/inference.zip")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(dest, "w", compression=ZIP_DEFLATED) as archive:
        archive.write("solution/README.md", "README.md")
        for path in ("prepare_inference.py", "prepare_candidates.py", "predict.py",
                     "solution/reproduce.py", "solution/requirements.txt"):
            archive.write(path)
        for model in ("extra75", "yeti65", "yeti28"):
            archive.write(f"configs/{model}.json")
            archive.write(f"solution/weights/{model}.json")
        for folder, modules in MODULES.items():
            for module in modules.split():
                archive.write(f"{folder}/{module}.py")
    print(dest)


if __name__ == "__main__":
    build()
