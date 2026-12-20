"""23.5–23.7. Дополнение к mlp.zip с тем же порядком строк."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .profiles import Extra
from .ranker import BASE, OUT, ROOT, files


def export(smoke=False):
    folder = Path("artifacts/colab")
    suffix = "_smoke" if smoke else ""
    src = folder / f"mlp{suffix}.zip"
    dest = folder / f"mlp_extra{suffix}.zip"
    tmp = dest.with_suffix(".partial")
    extra = Extra()
    with src.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    with ZipFile(src) as base, ZipFile(tmp, "w") as archive:
        archive.writestr("meta.json", json.dumps(dict(columns=extra.columns, sha256=digest)))
        for day in (26, 25, 24, 27):
            for i, path in enumerate(files(ROOT / f"day{day}")):
                key = f"{day}/{i:03}.parquet"
                if key not in base.namelist():
                    continue
                with base.open(key) as f:
                    old = pd.read_parquet(f, use_threads=False)
                frame = pd.read_parquet(path, columns=["request_id", "item_id", "target", *BASE],
                                        use_threads=False)
                frame = frame[frame.request_id.isin(old.request_id)].sort_values("request_id", kind="stable")
                # В старом архиве нет item_id. Сверяем каждую строку до добавления признаков.
                for col in ["request_id", "target", *BASE]:
                    np.testing.assert_array_equal(frame[col].to_numpy(dtype=old[col].dtype), old[col].to_numpy())
                rows = extra(day, frame[["request_id", "item_id"]])
                part = rows[extra.columns].astype("float32")
                if day == 27:
                    scores = pd.read_parquet(OUT / "stage17" / f"scores-{i}.parquet", use_threads=False)
                    matched = frame[["request_id", "item_id", "target"]].merge(
                        scores, on=["request_id", "item_id", "target"], how="left", validate="1:1")
                    assert np.isfinite(matched[["E", "Pair"]]).all().all()
                    part[["E", "Pair"]] = matched[["E", "Pair"]].to_numpy()
                archive.writestr(key, part.to_parquet(index=False, compression="zstd"))
                if i % 40 == 0:
                    print(day, i, flush=True)
        assert set(archive.namelist()) - {"meta.json"} == set(base.namelist()) - {"columns.json"}
    with ZipFile(tmp) as archive:
        assert archive.testzip() is None
    tmp.replace(dest)
    print(dest, dest.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    export(parser.parse_args().smoke)
