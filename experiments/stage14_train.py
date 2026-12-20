"""14.1. Сравнение E → E+D → E+D+A+B+C+E на пяти исходных списках."""
import argparse
import json
import numpy as np
import pandas as pd

from src.metrics import evaluate, summarize
from .classifiers import design, fit, batches, DEST
from .stage14_features import A, B, C, D, E, OUT, ROOT, USER, PAIR, ZERO

VARIANTS = {"relative":D, "all":D+A+B+C+E}


class Behavior:
    """Обогащает только уже выбранных кандидатов. У запроса всегда один покупатель."""
    def __init__(self, base, columns):
        self.base = base
        self.columns = columns
        self.day = None

    def __call__(self, day, rows):
        if self.day != day:
            self.pairs = None
            folder = OUT/f"day{day}"
            self.owner = pd.read_parquet(ROOT/f"day{day}/queries.parquet",
                columns=["request_id",USER]).set_index("request_id")[USER]
            self.buyers = pd.read_parquet(folder/"users.parquet").set_index(USER)
            cols = [col for col in self.columns if col not in self.buyers]
            self.pairs = pd.read_parquet(folder/"pairs.parquet",columns=PAIR+cols).set_index(PAIR)
            assert self.pairs.index.is_unique and self.buyers.index.is_unique
            self.day = day
        frame = self.base(day,rows)
        frame[USER] = frame.request_id.map(self.owner)
        assert frame[USER].isin(self.buyers.index).all()
        frame = frame.join(self.pairs,on=PAIR)
        if "user_contact_rate" in self.columns:
            frame = frame.join(self.buyers,on=USER)
        fill = [c for c in ZERO if c in self.columns]
        frame[fill] = frame[fill].fillna(0)
        assert len(frame)==len(rows)
        return frame.drop(columns=USER)


def paired_delta(metrics, baseline, owners, seed=42):
    """Перевыборка покупателей целиком. Внутри повтора усредняются запросы."""
    assert metrics.index.is_unique and set(metrics.index)==set(baseline.index)==set(owners.index)
    delta = (metrics["NDCG@10"]-baseline["NDCG@10"]).groupby(owners).agg(["sum","size"]).to_numpy()
    rng = np.random.default_rng(seed)
    sums = []
    for _ in range(40):
        ids = rng.integers(len(delta),size=(50,len(delta)))
        total = delta[ids].sum(axis=1)
        sums.extend(total[:,0]/total[:,1])
    return {"delta":float(delta[:,0].sum()/delta[:,1].sum()),
            "ci95":np.quantile(sums,[.025,.975]).tolist()}


def run(variant, smoke=False):
    folder = OUT/("smoke" if smoke else "full")/variant
    if (folder/"result.json").exists():
        print((folder/"result.json").read_text())
        return
    base, cols, encoding, levels = design("E")
    extra = VARIANTS[variant]
    spec = Behavior(base,extra),cols+extra,encoding,levels
    model = fit(folder,"E",smoke,spec,None)
    q = pd.read_parquet(ROOT/"day27/queries.parquet").set_index("request_id")
    pred = {}
    for frame in batches(27,"E",smoke,spec):
        values = model.predict(frame[spec[1]].to_numpy(dtype="float32"),
                               prediction_type="RawFormulaVal",thread_count=4)
        ranked = frame.assign(score=values).sort_values("score",ascending=False,kind="stable")
        for r, rows in ranked.groupby("request_id",sort=False):
            assert r not in pred
            pred[r] = rows.item_id.head(100).tolist()
    if smoke:
        q = q.loc[list(pred)]
    assert set(q.index)==set(pred)
    metrics = evaluate(q.targets.map(frozenset).to_dict(),pred)
    metrics.to_parquet(folder/"metrics.parquet")
    pd.Series(model.get_feature_importance(),index=spec[1],name="importance").sort_values(
        ascending=False).to_csv(folder/"importance.csv")
    # Разбиение по всем целям, включая те, которые ни один источник не нашёл.
    target_rows = q[[USER,"targets"]].explode("targets").rename(columns={"targets":"item_id"})
    target_rows["item_id"] = target_rows.item_id.astype("int32")
    known = target_rows.join(spec[0].pairs[["view_count_rank"]],on=PAIR).view_count_rank.notna()
    segments = known.groupby(level=0).agg(["any","all"])
    segment = pd.Series(np.select([segments["all"],segments["any"]],["seen","mixed"],"new"),
                      index=segments.index,name="segment")
    comparison = {}
    references = {"E":DEST/"full/E"}
    if variant=="all":
        references["relative"] = folder.parent/"relative"
    for label, ref in references.items():
        if not (ref/"metrics.parquet").exists():
            continue
        control = pd.read_parquet(ref/"metrics.parquet").loc[q.index]
        comparison[label] = paired_delta(metrics,control,q[USER])
        if label=="E":
            report = metrics[["NDCG@10","Recall@100"]].join(control[["NDCG@10","Recall@100"]],rsuffix="_E")
            report["delta"] = report["NDCG@10"] - report["NDCG@10_E"]
            report.groupby(segment).mean().join(segment.value_counts().rename("requests")).to_csv(folder/"segments.csv")
    (folder/"comparison.json").write_text(json.dumps(comparison,indent=2))
    print(variant, len(metrics), comparison)
    result = summarize(metrics).to_dict()
    print(result)
    (folder/"result.tmp").write_text(json.dumps(result,indent=2))
    (folder/"result.tmp").replace(folder/"result.json")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("variant",choices=VARIANTS)
    p.add_argument("--smoke",action="store_true")
    args = p.parse_args()
    run(args.variant,args.smoke)
