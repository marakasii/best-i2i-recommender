"""17.1. Важность признаков E, объяснения ошибок и вклад источников в покрытие."""
import json
import numpy as np
import pandas as pd
from catboost import Pool
from .stage17 import OUT, DAY, load, RANKS, PERSONAL, ITEM, USER, TEMP


def family(c):
    if c in PERSONAL+["history_score","rank_history"]:
        return "История пары"
    if c in ITEM+TEMP:
        return "Популярность и динамика"
    if c in USER or c.startswith("uc_"):
        return "Покупатель"
    if "covis" in c:
        return "CoVis"
    if c in RANKS[2:] or c.startswith(("cosine_","fallback_","scores_")):
        return "Item2Vec и добор"
    if c=="source_count":
        return "Число источников"
    if c=="same_location":
        return "Локация"
    return "Микрокатегория"


def read(name):
    return pd.concat([pd.read_parquet(OUT/f"{name}-{i}.parquet")
                      for i in range(int((OUT/"count").read_text()))],ignore_index=True)


def explanations():
    model,cols = load("E")
    s = read("sample")
    mask = s.role.eq("random")
    assert s.loc[mask,"request_id"].nunique()==mask.sum()==10000
    x = s[cols].to_numpy(dtype="float32")
    shap = model.get_feature_importance(Pool(x,thread_count=1),type="ShapValues",thread_count=1)
    np.testing.assert_allclose(shap.sum(axis=1),s.E,atol=1e-8)
    values = pd.DataFrame(shap[:,:-1],columns=cols)
    def by_role(table,role):
        rows = s.role.eq(role)
        result = table.loc[rows].set_index(s.loc[rows,"request_id"])
        assert result.index.is_unique
        return result
    diff = by_role(values,"wrong")-by_role(values,"positive")
    gaps = by_role(s[["E"]],"wrong")-by_role(s[["E"]],"positive")
    np.testing.assert_allclose(diff.sum(axis=1),gaps.E,atol=1e-8)
    summary = pd.DataFrame({"pvc":model.get_feature_importance(type="PredictionValuesChange",thread_count=1),
                            "abs_shap":values.loc[mask].abs().mean(),
                            "wrong_minus_positive":diff.mean(),
                            "abs_difference":diff.abs().mean(),
                            "family":[family(c) for c in cols]},index=cols)
    summary.index.name = "feature"
    summary.sort_values("pvc",ascending=False).to_csv(OUT/"features.csv")
    families = summary.groupby("family").sum().sort_values("pvc",ascending=False)
    families.to_csv(OUT/"groups.csv")
    # Сначала складываем вклады внутри группы, затем берём модуль для каждого кандидата.
    grouped = values.loc[mask].T.groupby(summary.family).sum().T.abs()
    grouped["cat"] = s.loc[mask,"microcat_id"]
    cats = grouped.groupby("cat").mean()
    cats["n"] = grouped.groupby("cat").size()
    cats.sort_values("n",ascending=False).to_csv(OUT/"categories.csv")
    # Типичный по величине разрыв среди ошибок, без ручного выбора иллюстрации.
    r = (gaps.E-gaps.E.median()).abs().idxmin()
    pair = s[s.request_id.eq(r)].set_index("role")
    example = pd.DataFrame({"wrong":pair.loc["wrong",cols],"positive":pair.loc["positive",cols],
                            "delta":diff.loc[r]})
    example.reindex(example.delta.abs().sort_values(ascending=False).index).to_csv(OUT/"example.csv")
    meta = dict(sample=int(mask.sum()),errors=len(diff),mean_gap=float(gaps.E.mean()),
                request_id=int(r),wrong=int(pair.at["wrong","item_id"]),
                positive=int(pair.at["positive","item_id"]),gap=float(gaps.at[r,"E"]))
    (OUT/"example.json").write_text(json.dumps(meta,indent=2))
    print(meta,families,summary.nlargest(10,"pvc"),sep="\n")


def coverage():
    q = pd.read_parquet(DAY/"queries.parquet").set_index("request_id")
    h = read("hits")
    assert not h.duplicated(["request_id","item_id"]).any()
    weight = 1/h.request_id.map(q.targets.map(len))/len(q)
    other = h[RANKS[:2]].notna().any(axis=1)
    listed = h[RANKS[2:]].notna().any(axis=1)
    direct = h[["fallback_i2v","fallback_view54","fallback_message54"]].eq(0).any(axis=1)
    assert (other|listed).all() and not (direct&~listed).any()
    rows = []
    for label,mask in {"Все пять":other|listed,"History + CoVis":other,
                       "Только списки Item2Vec":~other,
                       "Из них с соседями":~other&direct,
                       "Из них только добор":~other&~direct}.items():
        rows.append(dict(source=label,pairs=int(mask.sum()),queries=h.request_id[mask].nunique(),
                         recall=float(weight[mask].sum())))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/"coverage.csv",index=False)
    print(df)


if __name__=="__main__":
    explanations()
    coverage()
