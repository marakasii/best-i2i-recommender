"""27.4–5. Последняя сессия покупателя и конкуренция внутри первой сотни."""
import numpy as np
import pandas as pd

from src.data import DAY_US, HOUR_US, TIME_COL as T
from .stage27_data import OUT, ROOT

from inference.correction import SESSION, PAIR, sessions, add_session

RELATIVE = ["teacher_z","teacher_gap","teacher_pct","interest_share","views_relative",
            "pop_pct","cosine_pct","recency_pct","source_pct","fav_pct","conversion",
            "recent_interest","item_velocity","history_count"]


def relative(rows):
    # Эти признаки считаются только по доступным кандидатам. Метки не используются.
    g = rows.groupby("request_id",sort=False)
    t = rows.teacher
    rel = pd.DataFrame(index=rows.index)
    rel["teacher_z"] = (t-g.teacher.transform("mean"))/g.teacher.transform("std").replace(0,np.nan)
    rel["teacher_gap"] = g.teacher.transform("max")-t
    for name,col in [("teacher","teacher"),("pop","decaypop_score"),("cosine","cosine_i2v"),
                     ("recency","hours_since_last_views"),("source","source_count"),("fav","user_item_favorites")]:
        rel[name+"_pct"] = g[col].rank(pct=True)
    rel["interest_share"] = rows.history_score/g.history_score.transform("sum").replace(0,np.nan)
    rel["views_relative"] = rows.user_item_views/g.user_item_views.transform("max").replace(0,np.nan)
    rel["conversion"] = rows.item_messages/(rows.item_views+10)
    rel["recent_interest"] = rows.item_favorites_24h/(rows.item_views_24h+5)
    rel["item_velocity"] = rows.item_views_24h/(rows.item_views+10)
    rel["history_count"] = g.rank_history.transform("count")
    return rel[RELATIVE].astype("float32")


def prepare():
    events = pd.read_parquet(OUT.parent/"stage14/events.parquet",columns=PAIR+["microcat_id",T,"kind"])
    for day in [27,25,26]:
        q = pd.read_parquet(ROOT/f"day{day}/queries.parquet").set_index("request_id")
        session = sessions(events,(day-28)*DAY_US)
        session.to_parquet(OUT/f"session{day}.parquet")
        print(day,len(session),len(q),flush=True)


if __name__=="__main__":
    prepare()
