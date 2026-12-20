"""Проверка формата на полных файлах запросов. Технические списки удаляются после теста."""
from tempfile import TemporaryDirectory
import pandas as pd

from .data import initialize, GROUP_COLS
from .ranking import load_constraints
from .answers import publish
from src.filters import filter_and_fill


def check():
    q = initialize()
    cat,past = load_constraints()
    blocked = {}
    for u,i in past:
        blocked.setdefault(u,set()).add(i)
    sizes = {k: len(v) for k,v in blocked.items()}
    # Достаточно запаса на якорь и контакты любого покупателя.
    top = cat.groupby(GROUP_COLS,sort=False).head(11+max(sizes.values(),default=0))
    lists = {group:frame.index.tolist() for group,frame in top.groupby(GROUP_COLS,sort=False)}
    answers = pd.Series([filter_and_fill(lists[(r.microcat_id,r.region_id)],r.anchor_item_id,
                                          blocked.get(r.user_id,()),(),10) for r in q.itertuples()],
                        index=q.request_id)
    with TemporaryDirectory() as tmp:
        publish(answers,q,cat,past,tmp)


if __name__=="__main__":
    check()
