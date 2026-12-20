"""Сравнение готовых моделей на одинаковых запросах дня 27 без переобучения."""
import json
from io import BytesIO
from zipfile import ZipFile
from pathlib import Path

import numpy as np
import pandas as pd

from .stage14_train import paired_delta
from .stage15_run import MODES, ROOT

BLEND = "E+Pair z 0.5"
NDCG, RECALL = "NDCG@10", "Recall@100"


def align(values, owners):
    if (not values.index.is_unique or not owners.index.is_unique
            or not values.index.sort_values().equals(owners.index.sort_values())):
        raise ValueError("Разные запросы дня 27 или дубли request_id")
    values = values.reindex(owners.index)
    if owners.isna().any() or not values.between(0, 1).all() or values.isna().any():
        raise ValueError("Пропуск покупателя или некорректная метрика")
    return values


def compare(owners, reference, results):
    reference = align(reference, owners).to_frame(NDCG)
    rows = []
    for name, scores, recall in results:
        scores = align(scores, owners)
        if not 0 <= recall <= 1:
            raise ValueError(f"{name} — некорректный Recall")
        # Все запросы покупателя перевыбираются вместе, как в этапе 14.
        stats = paired_delta(scores.to_frame(NDCG), reference, owners)
        lo, hi = stats["ci95"]
        rows.append([name, scores.mean(), recall, stats["delta"], lo, hi])
    return pd.DataFrame(rows, columns=["model", NDCG, RECALL, "delta_vs_blend", "lo95", "hi95"]
                        ).set_index("model").sort_values(NDCG, ascending=False)


def main():
    owners = pd.read_parquet("artifacts/ranking/full/day27/queries.parquet",
                             columns=["request_id", "user_id"]).set_index("request_id").user_id
    folder = ROOT / "stage17"
    scores = pd.read_parquet(folder / "ndcg.parquet")
    summary = pd.read_csv(folder / "models.csv", index_col=0)
    results = []
    for name in (BLEND, "E", "Pair", "Eight"):
        np.testing.assert_allclose(scores[name].mean(), summary.loc[name, NDCG], atol=1e-10)
        results.append((name, scores[name], summary.loc[name, RECALL]))

    paths = {"Nine": ROOT / "stage13_rank/nine/full",
             "Eight+scores": ROOT / "stage13_rank/scores/full",
             **{v: ROOT / "stage14/full" / v for v in ("relative", "all")}}
    choice = ROOT / "stage15/choice.json"
    if choice.exists():
        base = json.loads(choice.read_text())["variant"]
        paths.update({f"{base}/{mode}": ROOT / "stage15/full" / base / mode for mode in MODES})
    for name, path in paths.items():
        if not (path / "result.json").exists():
            print("Нет готового результата", name)
            continue
        data = pd.read_parquet(path / "metrics.parquet", columns=[NDCG, RECALL])
        saved = json.loads((path / "result.json").read_text())
        for col in (NDCG, RECALL):
            np.testing.assert_allclose(data[col].mean(), saved[col], atol=1e-9)
        results.append((name, data[NDCG], align(data[RECALL], owners).mean()))
    full = ROOT/"stage22/full"
    if (full/"comparison.csv").exists():
        for name in pd.read_csv(full/"comparison.csv", index_col=0).index:
            frame = pd.read_parquet(full/f"{name}.parquet")
            results.append((f"22/{name}", frame[NDCG], align(frame[RECALL], owners).mean()))
    mlp = Path("artifacts/colab/mlp_extended.zip")
    if not mlp.exists():
        mlp = mlp.with_name("mlp_results.zip")
    for path, label in [(mlp, "MLP"), (mlp.with_name("mlp_final.zip"), "23.5–7")]:
        if not path.exists():
            continue
        with ZipFile(path) as archive:
            names = ["bce", "softmax"]
            if "summary.csv" in archive.namelist():
                names = pd.read_csv(BytesIO(archive.read("summary.csv")))["model"]
            elif "weighted_bce.parquet" in archive.namelist():
                names.append("weighted_bce")
            for name in names:
                frame = pd.read_parquet(BytesIO(archive.read(f"{name}.parquet")))
                results.append((f"{label}/{name}", frame[NDCG], align(frame[RECALL], owners).mean()))
    table = compare(owners, scores[BLEND], results)
    print(len(owners), "запросов,", owners.nunique(), "покупателей")
    print(table.round(6).to_string())
    out = ROOT / "stage18"
    out.mkdir(exist_ok=True)
    table.to_csv(out / "comparison.csv")


if __name__ == "__main__":
    main()
