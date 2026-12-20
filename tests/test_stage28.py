import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd

from inference.correction import Correction, CONTEXT, adjusted, intervals, sessions, T


class CorrectionTests(unittest.TestCase):
    def test_constant_and_short_groups(self):
        actual = adjusted(np.array([2., 2., 7., 8., 4.]), np.array([0,2,3]),
                          np.array([1.,0.,1.,0.,1.]), .8)
        np.testing.assert_allclose(actual, [.8,0.,.8,1.,-.2])

    def test_cut_before_correction(self):
        # Даже очень высокая поправка не может продвинуть 101-го кандидата.
        c = Correction.__new__(Correction)
        c.scale = .8
        c.model = Mock()
        c.model.predict.side_effect = lambda x, **kw: x.user_item_views.to_numpy()
        c.q = pd.DataFrame(dict(user_id=[3,4], anchor_time=[-10,-20]),index=["a","b"])
        events = pd.DataFrame({T:[-5], "item_id":[1], "user_id":[3], "kind":[1], "microcat_id":[7]})
        c.session = sessions(events, 0)
        c.gaps = intervals(events, 0)
        rows = pd.DataFrame(0., index=range(102), columns=CONTEXT)
        rows["request_id"] = ["b"] + ["a"]*101
        rows["item_id"] = range(102)
        rows.loc[101,"user_item_views"] = 100
        rows.loc[2,"user_item_views"] = 1
        top, scores = c.rerank(rows, np.ones(len(rows)))
        self.assertEqual(list(top.item_id), list(range(1,101))+[0])
        self.assertEqual(top.iloc[scores.argmax()].item_id, 2)
        self.assertEqual(scores[-1], 0.)
