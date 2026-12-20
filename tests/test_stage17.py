import unittest
import numpy as np
from experiments.stage17_features import family
from experiments.stage17_ensemble import blends, metric
from src.metrics import get_metrics


class TestEnsembles(unittest.TestCase):
    def test_pools_stable_ties_and_missing(self):
        common = np.array([0,2,3])
        e,p,b = np.array([1.,1.,0.]),np.array([1.,2.,3.]),np.array([2.,10.,1.,0.])
        results = {name:idx.tolist() for name,idx,_ in blends(e,p,b,common)}
        self.assertEqual(results["E"],[0,2,3])
        self.assertEqual(results["Pair"],[3,2,0])
        self.assertEqual(results["E+Eight logit 0.5"][0],1)
        for name,items in results.items():
            self.assertEqual(sorted(items),[0,1,2,3] if "Eight" in name or "All" in name else [0,2,3])

    def test_metric_and_groups(self):
        y = np.array([0,1,0,1])
        np.testing.assert_allclose(metric(y,np.arange(4),3),list(get_metrics({1,3,7},list(range(4))).values()))
        self.assertEqual(family("rank_message54"),family("fallback_view54"))
        self.assertNotEqual(family("rank_history"),family("rank_covis"))
