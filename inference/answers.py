"""16.2. Контроль ответов выполняется до замены уже готовых CSV."""
from pathlib import Path
import re
import pandas as pd

from src.data import GROUP_COLS

HEADER = ["request_id","item_ids"]


def check_rows(rows, q, catalog, past):
    """Проверка длинной таблицы. Фильтры действуют для всех генераторов."""
    if rows[["request_id","item_id"]].isna().any().any():
        raise ValueError("Пустой ID")
    if len(rows) == 0:
        return
    if not pd.api.types.is_integer_dtype(rows.item_id):
        raise ValueError("item_id должен быть целым")
    if rows.duplicated(["request_id","item_id"]).any():
        raise ValueError("Повтор объявления внутри запроса")
    req = q.set_index("request_id")
    pos = req.index.get_indexer(rows.request_id)
    idx = catalog.index.get_indexer(rows.item_id)
    if (pos<0).any() or (idx<0).any():
        raise ValueError("Запрос или объявление отсутствует")
    if (req.anchor_item_id.to_numpy()[pos]==rows.item_id.to_numpy()).any():
        raise ValueError("Якорь попал в выдачу")
    for col in GROUP_COLS:
        if (req[col].to_numpy()[pos]!=catalog[col].to_numpy()[idx]).any():
            raise ValueError("Нарушена группа "+col)
    keys = pd.MultiIndex.from_arrays([req.user_id.to_numpy()[pos],rows.item_id])
    if (past.get_indexer(keys)>=0).any():
        raise ValueError("Покупатель уже писал по объявлению")


def validate_csv(path, expected, catalog, past, *, small=False):
    if small and path.stat().st_size>5_000_000:
        raise ValueError("answer.csv превышает 5 МБ")
    offset = 0
    with pd.read_csv(path,encoding="utf-8",dtype=str,keep_default_na=False,
                            chunksize=20000,index_col=None) as reader:
        for part in reader:
            batch = expected.iloc[offset:offset+len(part)]
            if list(part.columns)!=HEADER or part.request_id.tolist()!=batch.request_id.tolist():
                raise ValueError("Заголовок, порядок или набор запросов не совпадает")
            if not part.item_ids.str.fullmatch(r"(?:-?\d+(?: -?\d+){0,9})?",flags=re.ASCII).all():
                raise ValueError("Нужны от 0 до 10 целых ID через пробел")
            rows = part.loc[part.item_ids.ne("")].copy()
            rows["item_id"] = rows.pop("item_ids").str.split()
            rows = rows.explode("item_id").astype({"item_id":"int64"})
            check_rows(rows,batch,catalog,past)
            offset += len(part)
    if offset!=len(expected):
        raise ValueError("Не все запросы записаны")


def publish(answers, queries, catalog, past, folder, *, main_only=False):
    """Сначала записываем и перепроверяем временные файлы, затем публикуем."""
    main = queries.dropna(subset=["main_order"]).sort_values("main_order")
    required = main if main_only else queries
    if not answers.index.is_unique or set(answers.index)!=set(required.request_id):
        raise ValueError("Неполный набор запросов или лишние request_id")
    folder = Path(folder)
    folder.mkdir(exist_ok=True,parents=True)
    jobs = {"answer.csv":main}
    if not main_only:
        jobs["answer_extra.csv"] = queries
    for name,q in jobs.items():
        tmp = folder/(name+".partial")
        ordered = answers.reindex(q.request_id)
        if ordered.isna().any():
            raise ValueError("Для пустого ответа нужен пустой список")
        values = ordered.map(lambda ids:" ".join(map(str,ids)))
        values.rename_axis("request_id").rename("item_ids").to_csv(tmp,encoding="utf-8",lineterminator="\n")
        validate_csv(tmp,q,catalog,past,small=name=="answer.csv")
    for name,q in jobs.items():
        (folder/(name+".partial")).replace(folder/name)
        print(name,len(q),"строк",(folder/name).stat().st_size,"байт")
