"""Проверка порядка при равных скорах на полном пуле пяти источников."""
import pandas as pd

from src.ranking_config import RANKS
from src.ranking_train import files
from .audit import ROOT, load_config
from inference.ranking import candidate_order


def main():
    folder = ROOT / f"day{load_config()['validation_day']}"
    expected = set(pd.read_parquet(folder/"queries.parquet", columns=["request_id"]).request_id)
    seen = set()
    count = 0
    for path in files(folder):
        rows = pd.read_parquet(path, columns=["request_id", "item_id", *RANKS], use_threads=False)
        ids = rows.request_id.unique()
        if seen.intersection(ids):
            raise ValueError(f"Запрос попал в разные части {path}")
        seen.update(ids)
        # Сравнивается только порядок внутри каждого запроса.
        original = rows.sort_values("request_id", kind="stable")
        restored = candidate_order(rows.iloc[::-1], RANKS)
        if not original[["request_id", "item_id"]].equals(restored[["request_id", "item_id"]]):
            raise ValueError(f"Порядок отличается в {path}")
        count += len(rows)
    if seen != expected:
        raise ValueError("Разные наборы запросов")
    print("Порядок совпал · запросов", len(seen), "· кандидатов", count)


if __name__ == "__main__":
    main()
