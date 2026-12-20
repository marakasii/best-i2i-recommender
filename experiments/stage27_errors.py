"""27.1. Сравнение лучшей цели с лидером на запросах, где цель осталась за десяткой."""
import pandas as pd

from .stage27_train import OUT, ROOT, blocks
from .stage27_features import add_session


def analyze():
    ref = pd.read_parquet(OUT.parent/"stage26/requests.parquet")
    session = pd.read_parquet(OUT/"session27.parquet")
    q = pd.read_parquet(ROOT/"day27/queries.parquet").set_index("request_id")
    pairs = []
    for path in blocks(27):
        a = pd.read_parquet(path,use_threads=False)
        best = a[a.target.eq(1)].groupby("request_id").position.min()
        b = a[a.request_id.isin(best[best.between(11,100)].index)]
        b = b[b.position.eq(1) | b.position.eq(b.request_id.map(best))].reset_index(drop=True)
        s = add_session(b,q,session)
        pairs.append(pd.DataFrame(dict(request_id=b.request_id, target=b.target, position=b.position,
            history=b.rank_history.notna(), favorite=b.user_item_favorites.gt(0),
            last_session=s.session_share.notna(), repeated=s.returned.eq(1),
            after_anchor=s.anchor_delta_min.gt(0), contact_later=s.contacts_after.gt(0),
            viewed_day=b.hours_since_last_views.le(24), same_location=b.same_location,
            sources=b.source_count,logit=b.baseline)))
    data = pd.concat(pairs,ignore_index=True)
    data["tune"] = data.request_id.map(ref.tune)
    assert data.groupby("request_id").target.sum().eq(1).all()
    assert data.groupby("request_id").size().eq(2).all()
    result = data.drop(columns="request_id").groupby(["tune","target"]).mean()
    result["requests"] = data.groupby(["tune","target"]).size()
    result.to_csv(OUT/"errors.csv")
    print(result.round(4).T)
    print("position quantiles",data.loc[~data.tune & data.target.eq(1),"position"].quantile([.25,.5,.75]))


if __name__=="__main__":
    analyze()
