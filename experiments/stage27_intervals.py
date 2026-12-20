"""27.4b. Интервалы между событиями как приближённая оценка внимания."""
import pandas as pd
import numpy as np

from .stage27_train import OUT, ROOT, BASE, SESSION, fit, blocks
from .stage27_features import T, DAY_US, PAIR

from inference.correction import GAPS, intervals


def run():
    events = pd.read_parquet(OUT.parent/"stage14/events.parquet",columns=PAIR+[T,"kind"])
    for day in [25,26,27]:
        folder = OUT/f"gaps{day}"
        folder.mkdir(exist_ok=True)
        q = pd.read_parquet(ROOT/f"day{day}/queries.parquet").set_index("request_id")
        table = intervals(events,(day-28)*DAY_US)
        for file in blocks(day):
            a = pd.read_parquet(OUT/f"features{day}"/file.name,columns=["request_id","item_id"])
            keys = pd.MultiIndex.from_arrays([a.request_id.map(q.user_id),a.item_id],names=PAIR)
            table.reindex(keys).reset_index(drop=True).to_parquet(folder/file.name,index=False)
        print(day, len(table), flush=True)
    del events, table
    from .stage27_train import MODES
    MODES["interval"] = BASE+SESSION+GAPS
    parts=[]
    for d in (25,26):
        for file in blocks(d):
            rows = pd.read_parquet(OUT/f"features{d}"/file.name,columns=BASE+SESSION+["target"])
            gaps = pd.read_parquet(OUT/f"gaps{d}"/file.name)
            parts.append(pd.concat([rows,gaps],axis=1).astype("float32"))
    fit("interval",parts)


if __name__=="__main__":
    run()
