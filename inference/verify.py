"""Проверка двух независимых запусков после штатной валидации в publish()."""
import argparse
import hashlib
from itertools import zip_longest
from pathlib import Path

import pandas as pd


def verify(first, repeat):
    for name in ("answer.csv", "answer_extra.csv"):
        a, b = Path(first)/name, Path(repeat)/name
        if a.samefile(b):
            raise ValueError(f"{name} — передан один и тот же файл")
        digest = hashlib.sha256()
        with a.open("rb") as left, b.open("rb") as right:
            for i, (x, y) in enumerate(zip_longest(left, right), 1):
                if x != y:
                    raise ValueError(f"{name}, строка {i}. Было {x!r}, стало {y!r}")
                digest.update(x)
        print(name, digest.hexdigest())

    # После побайтовой проверки достаточно сверить общие запросы в одной паре файлов.
    def read(name):
        df = pd.read_csv(Path(first)/name, dtype=str, keep_default_na=False)
        if list(df.columns) != ["request_id", "item_ids"] or df.empty:
            raise ValueError(f"{name} — пустой файл или неверные колонки")
        if not df.request_id.is_unique:
            raise ValueError(f"{name} — повтор request_id")
        return df.set_index("request_id").item_ids

    main, extra = read("answer.csv"), read("answer_extra.csv")
    if not extra.reindex(main.index).equals(main):
        raise ValueError("Основная и расширенная выдачи не совпадают для общих запросов")
    print("Оба файла совпадают. Проверено общих запросов", len(main))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("repeat", type=Path)
    verify(**vars(parser.parse_args()))
