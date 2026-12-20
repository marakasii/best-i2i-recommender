"""Проверка результата из чистой копии против опубликованных CSV и SHA256SUMS."""
import argparse
from pathlib import Path

import pandas as pd

from inference.answers import validate_csv
from inference.data import OUT
from inference.ranking import load_constraints
from inference.verify import verify
from solution.reproduce import digest


def check_hashes(folder, sums):
    expected = {}
    for line in sums.read_text().splitlines():
        checksum, name = line.split()
        if name in expected:
            raise ValueError(f"Дублируется {name}")
        expected[name] = checksum
    if set(expected) != {"answer.csv", "answer_extra.csv"}:
        raise ValueError("В SHA256SUMS должны быть оба CSV")
    for name, checksum in expected.items():
        if digest(folder / name) != checksum:
            raise ValueError(f"Не совпала контрольная сумма {name}")


def check(folder, reference):
    check_hashes(reference, reference / "SHA256SUMS")
    verify(reference, folder)
    # Повторно проверяем ограничения на записанных ID, включая расширенную выдачу.
    queries = pd.read_parquet(OUT / "requests.parquet")
    main = queries.dropna(subset=["main_order"]).sort_values("main_order")
    catalog, past = load_constraints()
    validate_csv(folder / "answer.csv", main, catalog, past, small=True)
    validate_csv(folder / "answer_extra.csv", queries, catalog, past)
    print(f"Проверены ограничения для {len(main)} основных и {len(queries)} расширенных запросов")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Каталог с пересчитанной выдачей")
    parser.add_argument("--reference", type=Path, default=Path("."), help="Каталог с эталонной парой и SHA256SUMS")
    args = parser.parse_args()
    check(args.folder, args.reference)
