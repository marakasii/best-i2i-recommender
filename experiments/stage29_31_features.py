"""Признаки среза. История каждого дня заканчивается до его отсечения."""
import numpy as np
import pandas as pd

from src.data import ANCHOR_WINDOW, DATA_DIR, DAY_US, GROUP_COLS, HOUR_US, TIME_COL as T

from inference.sequence_graph import KEY, PAIR, SESSION, GRAPH, session_features, transitions, graph_features, recent_views


def last_anchors(q, cutoff):
    history = pd.read_parquet(
        DATA_DIR/"history.parquet", columns=["user_id","item_id",T],
        filters=[(T,">=",cutoff-ANCHOR_WINDOW), (T,"<",cutoff), ("event_type","==","view")])
    catalog = pd.read_parquet(DATA_DIR/"catalog.parquet", columns=["item_id",*GROUP_COLS])
    recent = history.merge(catalog, on="item_id").dropna(subset=GROUP_COLS)
    latest = recent.groupby(KEY)[T].transform("max").eq(recent[T])
    # Истинный порядок при равных отметках не восстанавливается по данным.
    chosen = recent[latest].groupby(KEY).item_id.min()
    counts = q.groupby(KEY).anchor_item_id.transform("size")
    return pd.DataFrame({"last": q.join(chosen.rename("chosen"), on=KEY).chosen.eq(q.anchor_item_id),
                         "query_weight": 1/counts}, index=q.index)
