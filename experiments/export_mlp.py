"""Компактный набор для Colab. Границы запросов сохраняются внутри каждого блока."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .ranker import BASE, ROOT, files


def export(dest, smoke=False):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".partial")
    with ZipFile(tmp, "w", allowZip64=True) as archive:
        archive.writestr("columns.json", json.dumps(BASE))
        for day in (26, 25, 24, 27):
            folder = ROOT/f"day{day}"
            q = pd.read_parquet(folder/"queries.parquet", columns=["request_id","targets"])
            sizes = q.set_index("request_id").targets.map(len)
            seen = set()
            count = 0
            for i, path in enumerate(files(folder)):
                part = pd.read_parquet(path, columns=["request_id","target",*BASE], use_threads=False)
                if smoke:
                    part = part.loc[part.request_id.isin(part.request_id.unique()[:32])]
                # Каждая группа целиком попадает в один файл. Ключи покупателей и объявлений не нужны.
                part = part.sort_values("request_id", kind="stable")
                groups = part.groupby("request_id", sort=False).target.agg(["sum","size"])
                if not seen.isdisjoint(groups.index) or (groups["sum"] > sizes.loc[groups.index]).any():
                    raise ValueError(f"Некорректная группа в {path}")
                seen.update(groups.index)
                # Одинаковые группы с двумя метками для сравнения BCE и softmax.
                if day != 27:
                    ids = groups.index[(groups["sum"] > 0) & (groups["sum"] < groups["size"])]
                    part = part[part.request_id.isin(ids)]
                if len(part):
                    part["n_targets"] = part.request_id.map(sizes).astype("int16")
                    part["request_id"] = part.request_id.astype("int32")
                    for col in BASE:
                        part[col] = part[col].astype("float32")
                    archive.writestr(f"{day}/{i:03}.parquet",
                                     part.to_parquet(index=False, compression="zstd"))
                    count += len(part)
                if smoke and count:
                    break
            if (not smoke and seen != set(sizes.index)) or not count:
                raise ValueError(f"Неполный срез {day}")
            print(day, count, "строк", flush=True)
    with ZipFile(tmp) as archive:
        if archive.testzip() is not None:
            raise ValueError("Архив повреждён")
    tmp.replace(dest)
    print(dest, dest.stat().st_size, "байт")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", action="store_true")
    smoke = p.parse_args().smoke
    export(Path("artifacts/colab")/("mlp_smoke.zip" if smoke else "mlp.zip"), smoke)
