"""16.6. Подключение сохранённого CatBoost. На входе блок полных запросов."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from src.ranking_config import RANKS, ITEM, PERSONAL, SCORES, PAIR
from experiments.profiles import CAT, TEMP
from experiments.stage14_features import ZERO,D
from .data import OUT, USER_PARTS, ITEM_PARTS, KEY
from .answers import check_rows


def candidate_order(rows, ranks):
    """Первый источник, затем позиция в нём. Пропущенный ранг идёт последним."""
    return rows.sort_values(["request_id", *ranks, "item_id"], na_position="last")


class Ranker:
    def __init__(self, config):
        spec = json.loads(Path(config).read_text())
        folder = Path(spec["model_dir"])
        self.columns = json.loads((folder/"columns.json").read_text())
        self.model = CatBoostClassifier().load_model(str(folder/"model.cbm"))
        self.ranks = ["rank_"+s for s in spec["sources"]]
        self.correction = None
        if "correction_model" in spec:
            from .correction import Correction
            self.correction = Correction(spec["correction_model"], spec["correction_scale"])
        self.blend = None
        if "pair_model" in spec:
            from .blend import Blend
            if self.ranks != RANKS:
                raise ValueError("Ансамбль обучен на пяти источниках")
            self.blend = Blend(spec["pair_model"], spec.get("mlp_dir"), spec.get("mlp_weight", 0.),
                               spec.get("classifier_share", .5))
        names = self.model.feature_names_
        if (len(set(self.columns))!=len(self.columns) or len(names)!=len(self.columns)
                or names not in (self.columns,list(map(str,range(len(names)))))
                or self.ranks!=[c for c in self.columns if c.startswith("rank_")]
                or "target" in self.columns):
            raise ValueError("Конфигурация источников, модель и columns.json несовместимы")

    def top(self, rows, ids):
        ids = pd.Index(ids,name="request_id")
        if not ids.is_unique or not rows.request_id.isin(ids).all() or rows.duplicated(["request_id","item_id"]).any():
            raise ValueError("Проверь запросы и дубликаты кандидатов")
        if not len(rows):
            return pd.Series([[] for _ in ids],index=ids)
        # Восстанавливаем порядок объединения источников из обучения. Пропущенный
        # ранг идёт последним. Так равные оценки и нормализация не зависят от порядка строк.
        ranks = [col for col in self.columns if col.startswith("rank_")]
        if ranks:
            rows = candidate_order(rows, ranks)
        x = rows[self.columns].to_numpy(dtype="float32")
        if np.isinf(x).any():
            raise ValueError("Бесконечное значение признака")
        score = self.model.predict(x,prediction_type="RawFormulaVal",thread_count=2)
        if getattr(self,"blend",None) is not None:
            score = self.blend.predict(rows,score)
        if not np.isfinite(score).all():
            raise ValueError("Некорректная оценка модели")
        if getattr(self, "correction", None) is not None:
            rows, score = self.correction.rerank(rows, score)
        ordered = rows[["request_id","item_id"]].assign(score=score).sort_values(
            "score",ascending=False,kind="stable")
        top = ordered.groupby("request_id",sort=False).head(10)
        values = top.groupby("request_id",sort=False).item_id.agg(list).to_dict()
        return pd.Series([values.get(r,[]) for r in ids],index=ids)


def load_constraints():
    catalog = pd.read_parquet(OUT/"catalog.parquet").set_index("item_id")
    past = pd.read_parquet([OUT/f"user-{i}/past.parquet" for i in range(USER_PARTS)],columns=KEY)
    return catalog,pd.MultiIndex.from_frame(past)


class Features:
    """Общие таблицы на день 28, персональные признаки по одной части покупателей."""
    def __init__(self, ranker):
        self.ranker = ranker
        self.catalog,self.past = load_constraints()
        self.profiles = pd.read_parquet(OUT/"profiles.parquet").set_index(CAT)
        if ranker.blend is not None:
            from .blend import cluster_indicators
            self.profiles = cluster_indicators(self.profiles)
        self.items = pd.read_parquet([OUT/f"items-{i}.parquet" for i in range(ITEM_PARTS)],
            columns=["item_id",*ITEM,*TEMP],use_threads=False).set_index("item_id")
        self.shard = None

    def load(self, shard):
        if shard==self.shard:
            return
        folder = OUT/f"user-{shard}"
        self.users = pd.read_parquet(folder/"users.parquet").set_index("user_id")
        self.ctx = pd.read_parquet(folder/"context.parquet").set_index("request_id").drop(columns=CAT)
        self.own = pd.read_parquet(folder/"personal.parquet",columns=KEY+PERSONAL+["history_score"]).set_index(KEY)
        if D[0] in self.ranker.columns:
            self.own14 = pd.read_parquet(folder/"pairs14.parquet").set_index(KEY)
            self.users = self.users.join(pd.read_parquet(folder/"users14.parquet").set_index("user_id"))
        self.shard = shard

    def assemble(self, q, candidates):
        shards = (q.user_id%USER_PARTS).unique()
        if len(shards)!=1:
            raise ValueError("В одном блоке должны быть покупатели из одной части")
        self.load(shards[0])
        if getattr(self.ranker, "correction", None) is not None:
            self.ranker.correction.load(shards[0], q)
        check_rows(candidates,q,self.catalog,self.past)
        ranks = self.ranker.ranks
        # Можно использовать более широкий пул, если в нём сохранены исходные позиции.
        signals = ranks+[c for c in SCORES if c not in ("source_count","history_score")]
        signals += [c for c in PAIR if c!="same_location"]
        signals += [c for c in ("transformer_score","transformer_unk") if c in self.ranker.columns]
        rows = candidates[["request_id","item_id",*signals]].copy()
        rows["source_count"] = rows[ranks].count(axis=1)
        rows = rows[rows.source_count>0].reset_index(drop=True)
        if rows.empty:
            return rows
        expected = len(rows)
        rows = rows.join(q.set_index("request_id")[["user_id","anchor_item_id",CAT]],on="request_id")
        rows = rows.join(self.items,on="item_id").join(self.users,on="user_id")
        rows = rows.join(self.own,on=KEY).join(self.ctx,on="request_id").join(self.profiles,on=CAT)
        if D[0] in self.ranker.columns:
            rows = rows.join(self.own14,on=KEY)
            rows[ZERO] = rows[ZERO].fillna(0)
        if len(rows) != expected:
            raise ValueError("При сборке признаков изменилось число кандидатов")
        zeros = ITEM+[c for c in TEMP if c!="last_view_hours"]+[
            "history_score","user_item_views","user_item_favorites","covis_score","covis_favorite","covis_message"]
        rows[zeros] = rows[zeros].fillna(0)
        loc = self.catalog.location_id
        a,b = rows.anchor_item_id.map(loc),rows.item_id.map(loc)
        rows["same_location"] = a.eq(b).astype("float32").where(a.notna()&b.notna())
        for col in self.ranker.columns:
            if col.startswith(CAT+"_"):
                rows[col] = rows[CAT].eq(int(col[len(CAT)+1:])).astype("float32")
        return rows
