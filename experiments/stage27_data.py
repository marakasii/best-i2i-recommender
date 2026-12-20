"""27.1–27.2. Замороженный ранжировщик дня 24 и честный отбор кандидатов."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker

from .stage25 import DATA, standardize, metrics
from src.ranking_train import files

OUT = Path("artifacts/experiments/stage27")
ROOT = Path("artifacts/ranking/full")
# Фиксируем порядок входов CatBoost независимо от порядка столбцов в parquet.
BASE = [
    "rank_history", "rank_covis", "rank_i2v", "rank_view54", "rank_message54", "source_count",
    "scores_i2v", "fallback_i2v", "scores_view54", "fallback_view54", "scores_message54",
    "fallback_message54", "covis_score", "covis_favorite", "covis_message", "item_views",
    "item_views_24h", "decaypop_score", "item_favorites", "item_favorites_24h", "item_messages",
    "item_messages_24h", "user_views", "user_favorites", "user_messages", "user_item_views",
    "history_score", "user_item_favorites", "hours_since_last_views", "hours_since_last_favorites",
    "same_location", "cosine_54_view", "cosine_54_message", "cosine_i2v",
]


def fit_teacher():
    dest = OUT/"teacher.cbm"
    if dest.exists():
        return CatBoostClassifier().load_model(str(dest))
    rng = np.random.default_rng(42)
    blocks = []
    for path in files(ROOT/"day24"):
        a = pd.read_parquet(path, use_threads=False)
        # Отбор случайных отрицательных одинаков для всех запросов дня 24.
        blocks.append(a.loc[a.target.eq(1) | (rng.random(len(a)) < .1),BASE+["target"]])
    train = pd.concat(blocks,ignore_index=True)
    print("Teacher",len(train), train.target.sum(),flush=True)
    model = CatBoostClassifier(iterations=125, depth=6, learning_rate=.13, random_seed=42,
                               thread_count=3, allow_writing_files=False, verbose=25)
    model.fit(train[BASE],train.target)
    model.save_model(str(dest))
    return model


def valid_scores(a, i, base, extra, archive, yeti):
    key = f"27/{i:03}.parquet"
    x,b = [pd.read_parquet(BytesIO(z.read(key)),use_threads=False) for z in (base,extra)]
    assert a.request_id.is_monotonic_increasing and x.index.equals(b.index)
    for col in ["request_id","target","rank_history","rank_covis","rank_i2v","rank_view54","rank_message54"]:
        np.testing.assert_array_equal(a[col], x[col])
    frame = pd.concat([x,b],axis=1)
    y = yeti.predict(frame[yeti.feature_names_],thread_count=1)
    m = np.load(BytesIO(archive.read(f"extra_ensemble/{i:03}.npy"))).reshape(-1)
    ids,start = np.unique(a.request_id,return_index=True)
    score = sum(w*standardize(v,start) for w,v in zip([.65,.15,.2],[m,b.E,y]))
    return score, ids, metrics(score,start,a.target.to_numpy(),x.n_targets.to_numpy()[start])


def prepare():
    OUT.mkdir(exist_ok=True,parents=True)
    model = fit_teacher()
    yeti = CatBoostRanker().load_model("artifacts/experiments/stage22/full/yeti/model.cbm")
    ref = pd.read_parquet(OUT.parent/"stage25/yeti65.parquet")
    with ZipFile(DATA/"mlp.zip") as base, ZipFile(DATA/"mlp_extra.zip") as extra, ZipFile(DATA/"mlp_final.zip") as archive:
        for day in [27,25,26]:
            dest = OUT/str(day)
            dest.mkdir(exist_ok=True)
            for i,path in enumerate(files(ROOT/f"day{day}")):
                out = dest/f"{i:03}.parquet"
                if out.exists():
                    continue
                a = pd.read_parquet(path,use_threads=False).sort_values("request_id",kind="stable").reset_index(drop=True)
                score = model.predict(a[BASE],prediction_type="RawFormulaVal",thread_count=2)
                a["teacher"] = score
                if day==27:
                    score, ids, checks = valid_scores(a,i,base,extra,archive,yeti)
                    np.testing.assert_allclose(np.column_stack(checks),ref.loc[ids,["NDCG@10","Recall@100"]],atol=1e-8)
                    a["baseline"] = score
                # На обучении отбор не использует ответы дней 25 и 26.
                a["position"] = pd.Series(score).groupby(a.request_id).rank(ascending=False,method="first").astype("int16")
                if day==27:
                    keep = a.position.le(100) | a.target.eq(1)
                else:
                    # Для сравнения сохраняем и случайные негативы из всего пула.
                    random = np.random.default_rng(day*1000+i).random(len(a))
                    a["random_rank"] = pd.Series(random).where(a.target.eq(0)).groupby(a.request_id).rank()
                    keep = a.position.le(100) | a.target.eq(1) | a.random_rank.le(45)
                tmp=out.with_suffix(".partial")
                a.loc[keep].to_parquet(tmp,index=False,compression="zstd")
                tmp.replace(out)
                if i%25==0:
                    print(day,i,flush=True)


if __name__=="__main__":
    prepare()
