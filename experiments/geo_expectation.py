"""Среднее по всем случайным порядкам внутри географических групп."""
import pandas as pd
from .geo import LOC, GROUP, OUT, save


def probability(sizes, target, total, k=100):
    # В одной выбранной локации все объявления равновероятны.
    if total<=k:
        return 1.
    chosen = sum(sizes.values())
    if chosen<=k:
        return 1. if target in sizes else (k-chosen)/(total-chosen)
    if target not in sizes:
        return 0.
    slots = dict.fromkeys(sizes, 0)
    while k:
        for loc, n in sizes.items():
            if slots[loc]<n:
                slots[loc]+=1
                k-=1
                if k==0:
                    break
    return slots[target]/sizes[target]


def run():
    cat = pd.read_parquet(OUT/"catalog.parquet")
    counts = cat.loc[cat.cold].groupby(GROUP+[LOC]).size().to_dict()
    missed = pd.read_parquet(OUT/"missed.parquet")
    q = pd.read_parquet(OUT/"queries.parquet").set_index("request_id")
    probs = []
    for row in missed.itertuples():
        total = q.at[row.request_id,"region_size"]
        group = row.microcat_id,row.region_id
        locs = (row.anchor,row.views,row.messages)
        result = {}
        for name,places in zip(["region","anchor","views","messages","mix"],
                               [(),locs[:1],locs[1:2],locs[2:],locs]):
            sizes = {loc: counts[group+(loc,)] for loc in places if group+(loc,) in counts}
            result[name] = probability(sizes,row.target_location,total)
        probs.append(result)
    p = pd.DataFrame(probs)
    expected = pd.DataFrame(dict(pairs=p.sum(),added=p.mul(missed.weight,axis=0).sum()))
    print(expected)
    save(expected.rename_axis("source").reset_index(),OUT/"expected.parquet")


if __name__=="__main__":
    run()
