"""14.1. Интерес покупателя к кандидату и к другим вариантам до T."""
import numpy as np
import pandas as pd

from src.data import DAY_US, GROUP_COLS, HOUR_US, TIME_COL as T, TRAIN_START
from .stage14_data import PAIR, OUT, ROOT, save, prepare

USER = "user_id"
GROUP = [USER,*GROUP_COLS]
D = ["view_share","view_count_rank","recency_rank","items_viewed_after","favorites_after","view_count_vs_max"]
A = ["interaction_span","distinct_view_days","view_sessions","mean_view_gap","last_view_gap","hours_since_first_view"]
B = ["ui_views_1h","ui_views_6h","ui_views_24h","ui_views_72h","ui_views_7d","recent_view_share",
     "short_decay","long_decay"]
C = ["views_after_favorite","returned_after_favorite","time_to_favorite","views_before_favorite","last_event_type"]
E = ["user_contact_rate","user_fav_to_contact","user_mean_views_before_contact","user_median_time_to_contact",
     "user_repeat_rate","user_unique_items_24h","user_contact_samples","views_vs_usual"]
ZERO = ["view_share","view_count_vs_max","distinct_view_days","view_sessions",*B[:5],
        "short_decay","long_decay","views_after_favorite","views_before_favorite","returned_after_favorite"]


def later_counts(pairs, col):
    # Один последний просмотр (или лайк) на объявление. Времена, равные опорному, не считаются.
    keys = pairs[GROUP_COLS].reset_index(level=USER).reset_index(drop=True)
    keys["at"] = pairs.last_event.to_numpy()
    events = keys.copy()
    events["at"] = pairs[col].to_numpy()
    events = events.dropna(subset=["at"])
    counts = events.groupby(GROUP+["at"],dropna=False).size().rename("n").reset_index()
    points = keys.drop_duplicates().merge(counts,how="outer",on=GROUP+["at"]).fillna({"n":0})
    points = points.sort_values("at",ascending=False)
    points["later"] = points.groupby(GROUP,dropna=False,sort=False).n.cumsum()-points.n
    return keys.join(points.set_index(GROUP+["at"]).later,on=GROUP+["at"]).later.to_numpy()


def relative(p):
    g = p.groupby(GROUP,sort=False,dropna=False)
    p["view_share"] = p.views/g.views.transform("sum").replace(0,np.nan)
    p["view_count_vs_max"] = p.views/g.views.transform("max").replace(0,np.nan)
    p["view_count_rank"] = g.views.rank(method="min",ascending=False).where(p.views>0)
    p["recency_rank"] = g.last_event.rank(method="min",ascending=False)
    p["items_viewed_after"] = later_counts(p,"last_view")
    p["favorites_after"] = later_counts(p,"last_fav")
    return p


def personal(p, cutoff):
    # Для конверсии даём каждой первой активности полные сутки до T.
    stats = pd.DataFrame(index=p.index)
    for name,col in [("contact","first_view"),("fav","first_fav")]:
        mature = (p[col]<=cutoff-DAY_US) & (p.message.isna() | (p.message>p[col]))
        stats[name+"_n"] = mature
        stats[name+"_hits"] = mature & (p.message<p[col]+DAY_US)
    stats["seen"] = p.views.gt(0)
    stats["repeated"] = p.views.gt(1)
    stats["recent"] = p.last_event.ge(cutoff-DAY_US)
    sums = stats.groupby(level=USER).sum()
    users = pd.DataFrame(index=sums.index)
    for name,col in [("contact","user_contact_rate"),("fav","user_fav_to_contact")]:
        n = sums[name+"_n"]
        users[col] = ((sums[name+"_hits"]+.5)/(n+1)).where(n>0)
    conversions = p.loc[stats.contact_hits]
    users["user_contact_samples"] = sums.contact_hits
    users["user_mean_views_before_contact"] = conversions.groupby(level=USER).before_message.mean()
    lag = (conversions.message-conversions.first_view)/HOUR_US
    users["user_median_time_to_contact"] = lag.groupby(level=USER).median()
    users["user_repeat_rate"] = sums.repeated/sums.seen.replace(0,np.nan)
    users["user_unique_items_24h"] = sums.recent
    return users


def features(events, cutoff):
    f = events.loc[events[T].between(TRAIN_START,cutoff,inclusive="left")].copy()
    f = f.sort_values([USER,T,"kind","item_id"],kind="stable")
    # Строки с меняющимися атрибутами получают последнюю известную группу пары к T.
    for col in GROUP_COLS:
        f[col] = f.groupby(PAIR,sort=False)[col].transform("last")
    gap = f.groupby([USER,"microcat_id"],sort=False)[T].diff()
    f["session"] = (gap.isna() | gap.ge(HOUR_US/2)).cumsum()
    first_msg = f.loc[f.kind.eq(3)].groupby(PAIR,sort=False)[T].min()
    f = f.loc[f.kind.isin([1,2])].copy()
    view = f.kind.eq(1)
    f["view"] = f[T].where(view)
    f["fav"] = f[T].where(~view)
    f["view_day"] = (f["view"]//DAY_US)
    f["view_session"] = f.session.where(view)
    f["fav_session"] = f.session.where(~view)
    g = f.groupby(PAIR,sort=False)
    first_fav = g.fav.transform("min")
    f["after"] = view & (f[T]>first_fav)
    f["before"] = view & (f[T]<first_fav)
    f["returned"] = f.after & (f.session>g.fav_session.transform("min"))
    f["before_msg"] = view & (f[T]<f.join(first_msg.rename("msg"),on=PAIR).msg)
    age = (cutoff-f[T])/HOUR_US
    for name,hours in zip(B[:5],[1,6,24,72,168]):
        f[name] = view & age.le(hours)
    for name,half in [("short_decay",1),("long_decay",72)]:
        f[name] = np.where(view,1,3)*np.exp2(-age/half)
    p = g.agg(microcat_id=("microcat_id","last"),region_id=("region_id","last"),
              first_event=(T,"min"),last_event=(T,"max"),last_event_type=("kind","last"),
              first_view=("view","min"),last_view=("view","max"),views=("view","count"),
              first_fav=("fav","min"),last_fav=("fav","max"),distinct_view_days=("view_day","nunique"),
              view_sessions=("view_session","nunique"),views_after_favorite=("after","sum"),
              views_before_favorite=("before","sum"),returned_after_favorite=("returned","max"),
              before_message=("before_msg","sum"),**{n:(n,"sum") for n in B[:5]+B[-2:]})
    p = relative(p)
    p["message"] = first_msg
    p["interaction_span"] = (p.last_event-p.first_event)/HOUR_US
    p["hours_since_first_view"] = (cutoff-p.first_view)/HOUR_US
    p["mean_view_gap"] = (p.last_view-p.first_view)/HOUR_US/(p.views-1).where(p.views>1)
    v = f.loc[view,PAIR+[T]].copy()
    v["gap"] = v.groupby(PAIR,sort=False)[T].diff()/HOUR_US
    p["last_view_gap"] = v.groupby(PAIR,sort=False).gap.last()
    p["recent_view_share"] = p.ui_views_24h/p.views.replace(0,np.nan)
    p["time_to_favorite"] = ((p.first_fav-p.first_view)/HOUR_US).where(p.first_fav>=p.first_view)
    users = personal(p,cutoff)
    p["views_vs_usual"] = p.views/p.index.get_level_values(USER).map(users.user_mean_views_before_contact)
    return p[D+A+B+C+["views_vs_usual"]].astype("float32").reset_index(), users.astype("float32").reset_index()


def build(day):
    cutoff = TRAIN_START+day*DAY_US
    folder = OUT/f"day{day}"
    folder.mkdir(exist_ok=True,parents=True)
    users = pd.read_parquet(ROOT/f"day{day}/queries.parquet",columns=[USER])[USER].unique()
    parts,profiles = [],[]
    for i in range(8):
        batch = users[users%8==i]
        f = pd.read_parquet(OUT/"events.parquet",filters=[(USER,"in",batch.tolist()),(T,"<",cutoff)],
                            use_threads=False)
        pairs, buyer = features(f,cutoff)
        parts.append(pairs)
        profiles.append(buyer)
        print(day,i+1,"из 8",len(pairs),flush=True)
    all_users = pd.concat(profiles,ignore_index=True)
    assert set(users)==set(all_users.user_id)
    save(all_users,folder/"users.parquet")
    save(pd.concat(parts,ignore_index=True),folder/"pairs.parquet")


if __name__=="__main__":
    prepare()
    for d in [26,27,25,24]:
        if not (OUT/f"day{d}/pairs.parquet").exists():
            build(d)
