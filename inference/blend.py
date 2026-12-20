"""E и PairLogit на одном пуле из пяти источников."""
import numpy as np
import pandas as pd
from catboost import CatBoostRanker
from experiments.profiles import BEHAVIOR, OUT


def cluster_indicators(profiles):
    # Воспроизводим ближайшие центры из зафиксированного разбиения дня 24.
    saved = pd.read_parquet(OUT/"clusters.parquet")
    train = saved.loc[saved.day.eq(24)]
    x = train[BEHAVIOR]
    median = x.median()
    x = x.fillna(median)
    mean,std = x.mean(),x.std().replace(0,1)
    centers = ((x-mean)/std).groupby(train.cluster).mean().sort_index()
    def nearest(table):
        z = (table[BEHAVIOR].fillna(median)-mean)/std
        return np.square(z.to_numpy()[:,None,:]-centers.to_numpy()).sum(axis=2).argmin(axis=1)
    if list(centers.index)!=[0,1] or not np.array_equal(nearest(saved),saved.cluster):
        raise ValueError("Разбиение микрокатегорий отличается от обучения PairLogit")
    labels = nearest(profiles)
    return profiles.assign(cluster_0=(labels==0).astype("float32"),cluster_1=(labels==1).astype("float32"))


class Blend:
    def __init__(self,path, mlp_dir=None, mlp_weight=0., classifier_share=.5):
        self.model = CatBoostRanker().load_model(str(path))
        if not 0 <= classifier_share <= 1:
            raise ValueError("Неверная доля классификатора")
        self.classifier_share = classifier_share
        self.mlp = None
        self.mlp_weight = mlp_weight
        if mlp_dir is not None:
            from .mlp import ResidualEnsemble
            if not 0 < mlp_weight <= 1:
                raise ValueError("Вес MLP должен быть в интервале (0, 1]")
            self.mlp = ResidualEnsemble(mlp_dir)

    def predict(self,rows,logits):
        pairs = self.model.predict(rows[self.model.feature_names_].astype("float32"),thread_count=2)
        scores = pd.DataFrame({"E":logits,"Pair":pairs})
        if self.mlp is not None:
            scores["MLP"] = self.mlp.predict(rows).astype("float64")
        g = scores.groupby(rows.request_id.to_numpy(),sort=False)
        z = (scores-g.transform("mean"))/g.transform("std",ddof=0).replace(0.,1.)
        boost = self.classifier_share*z.E.to_numpy() + (1-self.classifier_share)*z.Pair.to_numpy()
        if self.mlp is None:
            return boost
        return (1-self.mlp_weight)*boost + self.mlp_weight*z.MLP.to_numpy()
