import unittest

import pandas as pd

from experiments.profiles import CAT, TIME_COL, HOUR_US, features, profile, silhouette
from experiments.ranker import mixed


class ProfileTests(unittest.TestCase):
    def test_cutoff_and_maturity(self):
        actions = [(1, -48, 0), (1, -46, 0), (1, -45, 1), (1, -44, 2),
                   (2, -2, 0), (2, -1, 2), (3, 0, 0), (4, -169, 0)]
        frame = pd.DataFrame(actions, columns=["user_id", TIME_COL, "event_type"])
        frame[TIME_COL] *= HOUR_US
        frame[CAT] = 100
        frame["item_id"] = 20
        counts, items = features(frame, 0)
        row = profile(counts).iloc[0]
        self.assertEqual(items.views_7d.item(), 3)
        self.assertEqual(items.visitors_24h.item(), 1)
        self.assertEqual(counts.mature.item(), 1)
        self.assertEqual(row.view_to_msg, 1)
        self.assertEqual(row.fav_to_msg, 1)
        self.assertEqual(row.mean_wait_hours, 4)
        self.assertEqual(row.repeat_before_msg, 1)
        self.assertAlmostEqual(row.repeat_rate, 1/3)

    def test_pair_groups(self):
        rows = pd.DataFrame({"request_id": [1,1,2,2,3,3], "target": [0,0,1,1,0,1]})
        self.assertEqual(list(mixed(rows).index), [3])

    def test_silhouette(self):
        import numpy as np
        self.assertAlmostEqual(silhouette(np.array([[0],[0],[2],[2]]), np.array([0,0,1,1])), 1)
