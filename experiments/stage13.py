"""13.1–13.2. Что добавляет сотня Transformer к восьми исходным спискам."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.metrics import get_metrics
from src.ranking_config import RANKS
from .stage12_sources import DEST as STAGE12, NAMES, ROOT

EXPORT = Path("artifacts/transformer/export")
OUT = STAGE12.parent / "stage13"
BASE = [s.removeprefix("rank_") for s in RANKS]
SOURCES = [*BASE, *NAMES]


def read_lists(path, index):
    table = pd.read_parquet(path, columns=["request_id", "ids"]).set_index("request_id")
    if not table.index.is_unique or len(table) != len(index) or not index.isin(table.index).all():
        raise ValueError(f"{path}: запросы не совпали со срезом")
    return table.ids.reindex(index)


def compare(targets, ids, lists):
    """Один запрос. Повтор одного кандидата у разных источников считается один раз."""
    t = set(ids)
    if not targets or len(t) != len(ids) or len(t) > 100:
        raise ValueError("Проверь цели и уникальность топ-100")
    hits = t & targets
    pool = set()
    overlap = []
    for source in lists:
        s = set(source)
        pool.update(s)
        overlap.append((len(s), len(t & s), len(hits & s)))
    overlap.append((len(pool), len(t & pool), len(hits & pool)))
    new = hits - pool
    ranks = [rank for rank, item in enumerate(ids, 1) if item in new]
    row = dict(targets=len(targets), pool=len(pool), transformer=len(t), shared=len(t & pool),
               base_hits=len(pool & targets), hits=len(hits), added=len(new),
               added10=sum(r <= 10 for r in ranks), added50=sum(r <= 50 for r in ranks),
               ndcg=get_metrics(targets, ids)["NDCG@10"])
    return row, overlap


def export_for(day):
    if (EXPORT/f"day{day}.parquet").exists():
        return EXPORT
    return EXPORT.parent/"recovered"


def run(day, export=None):
    if export is None:
        export = export_for(day)
    print("Списки кандидатов", export, day)
    base = ROOT / f"day{day}"
    q = pd.read_parquet(base/"queries.parquet").set_index("request_id")
    if not q.index.is_unique:
        raise ValueError("Повтор запроса")
    pred = read_lists(export/f"day{day}.parquet", q.index)
    sources = [read_lists((base if s in BASE else STAGE12/f"day{day}")/f"{s}.parquet", q.index)
               for s in SOURCES]
    counts = np.zeros((len(SOURCES)+1, 3), dtype="int64")
    rows = []
    for targets, anchor, ids, *lists in zip(q.targets, q.anchor_item_id, pred, *sources, strict=True):
        if anchor in ids:
            raise ValueError("Якорь в выдаче")
        row, common = compare(set(targets), ids.tolist(), lists)
        rows.append(row)
        counts += common
    data = pd.DataFrame(rows, index=q.index)
    data["base_recall"] = data.base_hits / data.targets
    data["gain"] = data.added / data.targets
    data["union_recall"] = data.base_recall + data.gain
    recall = (data.hits / data.targets).mean()
    check = export/f"day{day}.json"
    if check.exists():
        metrics = json.loads(check.read_text())
        np.testing.assert_allclose([data.ndcg.mean(), recall],
                                   [metrics["NDCG@10"], metrics["Recall@100"]], atol=1e-9)
    if day == 27 and (STAGE12/"full/result.json").exists():
        expected = json.loads((STAGE12/"full/result.json").read_text())["pool_recall"]
        np.testing.assert_allclose(data.base_recall.mean(), expected, atol=1e-9)

    table = pd.DataFrame(counts, columns=["pairs", "shared", "shared_hits"], index=SOURCES+["pool8"])
    table.index.name = "source"
    table["share_of_transformer"] = table.shared / data.transformer.sum()
    table["share_of_hits"] = table.shared_hits / data.hits.sum() if data.hits.sum() else np.nan
    summary = dict(day=day, requests=len(data), targets=data.targets.sum(), transformer=data.transformer.sum(),
                   shared=data.shared.sum(), hits=data.hits.sum(), added=data.added.sum(),
                   improved=data.added.gt(0).sum(), rescued=(data.base_hits.eq(0) & data.added.gt(0)).sum(),
                   recall=recall, base=data.base_recall.mean(), union=data.union_recall.mean(),
                   gain=data.gain.mean(), gain10=(data.added10/data.targets).mean(),
                   gain50=(data.added50/data.targets).mean(), ndcg=data.ndcg.mean())
    folder = OUT/f"day{day}"
    folder.mkdir(exist_ok=True, parents=True)
    data.to_parquet(folder/"requests.parquet")
    table.to_csv(folder/"overlap.csv")
    pd.Series(summary).to_json(folder/"summary.json", double_precision=15, indent=2)
    print(table.round(5).to_string())
    print((folder/"summary.json").read_text())
    return data, table


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", nargs="+", type=int, choices=range(24,28), default=[27])
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    for day in args.days:
        run(day, args.export)
