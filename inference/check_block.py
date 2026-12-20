"""Проверка стыка статистик теста и E на небольшом блоке истории, без выдачи для сдачи."""
import numpy as np
import pandas as pd
from src.ranking_config import RANKS, SCORES
from .data import OUT, initialize, KEY, USER_PARTS
from .ranking import Features,Ranker


def run():
    q = initialize()
    q = q.loc[(q.user_id%USER_PARTS==0)&q.main_order.notna()].head(50)
    h = pd.read_parquet(OUT/"user-0/personal.parquet")
    pairs = q.merge(h,on=["user_id","microcat_id","region_id"])
    pairs = pairs.loc[pairs.item_id!=pairs.anchor_item_id].copy()
    pairs["rank_history"] = pairs.groupby("request_id").history_score.rank(ascending=False,method="first")
    raw = pairs.loc[pairs.rank_history<=100,["request_id","item_id","rank_history"]].copy()
    # Для теста формата отсутствующие генераторы помечены пропусками.
    for name in RANKS[1:]+SCORES[2:]+["covis_favorite","covis_message"]:
        raw[name] = np.nan
    model = Ranker("configs/E.json")
    data = Features(model)
    rows = data.assemble(q,raw)
    assert len(rows)==len(raw)>0 and rows.source_count.eq(1).all()
    assert rows.history_score.gt(0).all() and rows.user_views.notna().all()
    assert rows.filter(regex="^microcat_id_").sum(axis=1).eq(1).all()
    result = model.top(rows,q.request_id)
    assert len(result)==len(q) and result.str.len().max()<=10
    print(len(result),"запросов",len(rows),"пар",len(model.columns),"признаков")


if __name__=="__main__":
    run()
