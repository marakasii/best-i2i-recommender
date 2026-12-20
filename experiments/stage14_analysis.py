"""День 27. По одной строке на допустимую пару покупатель–объявление из истории."""
import pandas as pd
from .stage14_features import OUT, ROOT, PAIR


def analyze():
    root = ROOT/"day27"
    q = pd.read_parquet(root/"queries.parquet")
    # Когда у покупателя единственный якорь в группе, его нельзя рекомендовать самому себе.
    group = ["user_id","microcat_id","region_id"]
    only = q.loc[~q.duplicated(group,keep=False),["user_id","anchor_item_id"]].rename(
        columns={"anchor_item_id":"item_id"})
    history = pd.read_parquet(root/"personal.parquet")
    history = history.loc[~pd.MultiIndex.from_frame(history[PAIR]).isin(pd.MultiIndex.from_frame(only))]
    targets = q[["user_id","targets"]].explode("targets").rename(columns={"targets":"item_id"}).drop_duplicates()
    history = history.merge(targets.assign(hit=1),how="left",on=PAIR,validate="one_to_one")
    history["hit"] = history.hit.fillna(0)
    extra = pd.read_parquet(OUT/"day27/pairs.parquet",columns=PAIR+[
        "hours_since_first_view","view_count_rank","view_share","items_viewed_after","ui_views_24h"])
    rows = history.merge(extra,on=PAIR,validate="one_to_one")
    assert len(rows)==len(history)
    rows = rows[rows.user_item_views.eq(5)].copy()
    rows["span"] = pd.cut(rows.hours_since_first_view-rows.hours_since_last_views,
                          [-.001,1/6,24,96,144,float("inf")],
                          labels=["до 10 мин","10 мин – сутки","1–4 дня","4–6 дней","более 6 дней"])
    rows["competition"] = pd.cut(rows.items_viewed_after,[-1,0,5,20,float("inf")],
                                  labels=["0","1–5","6–20","21+"])
    for col in ["span","competition"]:
        for recent in [False,True]:
            sample = rows[rows.hours_since_last_views<=24] if recent else rows
            report = sample.groupby(col,observed=True).hit.agg(["size","sum","mean"])
            report.to_csv(OUT/f"{col}-{'recent' if recent else 'all'}.csv")
            print(col,recent,report)


if __name__=="__main__":
    analyze()
