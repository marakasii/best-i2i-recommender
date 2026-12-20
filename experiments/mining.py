"""15.2–15.6. Выбор кандидатов для обучения на полных группах запросов."""
import numpy as np
import pandas as pd

# Число сложных, число случайных из остатка. None оставляет весь остаток.
MODES = {"random40":(0,40),"hard40":(40,0),"mix40":(20,20),
         "mix100":(40,60),"weight3":(20,None),"weight5":(20,None)}


def select(frame, mode, *, day, teacher_days=(), seed=42):
    """На входе один день. score — сырой прогноз модели с более ранних срезов."""
    hard,random = MODES[mode]
    if day not in (24,25,26) or any(t>=day or t<24 for t in teacher_days):
        raise ValueError("Для обучения нужны дни 24–26, для скоринга только предыдущие дни")
    keys = ["request_id","item_id"]
    if frame.duplicated(keys).any() or frame[keys].isna().any().any() or not frame.target.isin([0,1]).all():
        raise ValueError("Нужны уникальные пары с бинарной меткой")
    if day>24 and hard and (not teacher_days or not np.isfinite(frame.score).all()):
        raise ValueError("Нет независимых скоров")
    rows = frame.reset_index(drop=True)
    pos = rows.target.eq(1)
    eligible = pos.groupby(rows.request_id,sort=False).transform("any") & ~pos
    difficult = pd.Series(False,index=rows.index)
    if hard and day>24:
        ranked = rows.loc[eligible,keys+["score"]].sort_values(["score","item_id"],ascending=[False,True])
        difficult.loc[ranked.groupby("request_id",sort=False).head(hard).index] = True
    keep = pos | difficult
    if random is None:
        keep[:] = True
    else:
        # День 24 и запросы без попадания — тот же бюджет, но только случайные негативы.
        left = rows.loc[~keep,keys].copy()
        left["draw"] = pd.util.hash_pandas_object(left.assign(day=day,seed=seed),index=False)
        rank = left.groupby("request_id",sort=False).draw.rank(method="first")
        budget = hard+random-difficult.groupby(rows.request_id,sort=False).transform("sum")
        keep.loc[left.index] = rank.le(budget.loc[left.index])
    result = rows.loc[keep,keys+["target"]].copy()
    result["hard"] = difficult.loc[keep]
    factor = int(mode[-1]) if random is None else 1
    result["weight"] = np.where(result.hard,factor,1).astype("float32")
    result["day"] = day
    return result


def teachers(day):
    if day not in (25,26):
        raise ValueError("Для временного отбора доступны только дни 25 и 26")
    return tuple(range(24,day))


def prepare_oof(day):
    """Сохранить только ключи, метку и независимый прогноз E, без повторного хранения 87 признаков."""
    from .classifiers import fit, batches, design
    from .stage15 import OUT
    from .profiles import save
    days = teachers(day)
    folder = OUT/"oof"/f"day{day}"
    folder.mkdir(exist_ok=True,parents=True)
    spec = design("E")
    model = fit(folder/"teacher","E",False,spec,None,train_days=days)
    seen = set()
    for i,frame in enumerate(batches(day,"E",False,spec)):
        ids = frame.request_id.unique()
        if not seen.isdisjoint(ids):
            raise ValueError("Запрос разделён между блоками")
        seen.update(ids)
        path = folder/f"{i}.parquet"
        if not path.exists():
            part = frame[["request_id","item_id","target"]].copy()
            part["score"] = model.predict(frame[spec[1]].to_numpy(dtype="float32"),
                                          prediction_type="RawFormulaVal",thread_count=2)
            save(part,path)
    (folder/"count").write_text(str(i+1))


def training_frames(day, mode, seed=42, *, spec=None):
    """Фреймы выбранной модели с подвыборкой и весами. Для предсказаний на валидации используется полный пул."""
    from .classifiers import batches, design
    from .stage15 import OUT
    if day not in (24,25,26):
        raise ValueError("Валидацию не сокращаем")
    need = day>24 and MODES[mode][0]>0
    folder = OUT/"oof"/f"day{day}"
    if need and not (folder/"count").exists():
        raise FileNotFoundError("Сначала выполни python -m experiments.mining")
    keys = ["request_id","item_id","target"]
    for i,frame in enumerate(batches(day,"E",False,spec or design("E"))):
        rows = frame[keys].reset_index(drop=True)
        if need:
            scores = pd.read_parquet(folder/f"{i}.parquet")
            if not rows.equals(scores[keys]):
                raise ValueError("Скоры не совпали с обучающими строками")
            rows["score"] = scores.score
        chosen = select(rows,mode,day=day,teacher_days=teachers(day) if need else (),seed=seed)
        yield frame.iloc[chosen.index],chosen.weight.to_numpy()


if __name__=="__main__":
    for d in (25,26):
        prepare_oof(d)
