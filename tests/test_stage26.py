import unittest
import numpy as np
import pandas as pd

from experiments.stage26 import variants, WEIGHTS
from experiments.stage26_report import adapt, MIXES


class Stage26Tests(unittest.TestCase):
    def test_isolated_queries(self):
        for weights in WEIGHTS.values():
            self.assertAlmostEqual(sum(weights), 1)
        raw = [np.array([3., 1., 1., 3., 2.]) for _ in range(5)]
        together = dict(variants(raw, np.array([0,2])))
        alone = dict(variants([x[2:] for x in raw], np.array([0])))
        for name, scores in together.items():
            np.testing.assert_allclose(scores[2:], alone[name])
            self.assertTrue(np.isfinite(scores).all())

    def test_check_does_not_select_weights(self):
        rows = pd.DataFrame(dict(user_id=range(103), tune=[True]*100+[False,True,False],
                                 segment=[1]*101+[2,2]))
        for name in MIXES:
            rows[name] = rows[name+"_recall"] = 0.
        rows.loc[rows.tune, "mlp"] = 1.
        rows.loc[~rows.tune, "trees"] = 1.
        selected = adapt(rows, "segment")
        self.assertEqual(selected.to_dict(), {1:"mlp",2:"yeti65"})
        self.assertTrue(rows.loc[~rows.tune,"by_segment"].eq(0).all())
