import unittest
import numpy as np
import pandas as pd
from src.data import HOUR_US, TIME_COL
from experiments.stage14_features import features
from experiments.stage14_train import paired_delta


def log(events):
    rows = pd.DataFrame(events,columns=["item_id","hours","kind","region_id"])
    rows[TIME_COL] = (rows.pop("hours")*HOUR_US).round().astype("int64")
    return rows.assign(user_id=1,microcat_id=8)


class BehaviorTest(unittest.TestCase):
    def test_relative_and_sessions(self):
        f = log([(1,-4,1,1),(1,-3.9,2,1),(1,-2,1,1),(2,-2,1,1),
                 (2,-1,1,1),(2,-.9,2,1),(3,-.5,1,2)])
        items, _ = features(f,0)
        x = items.set_index("item_id").loc[1]
        self.assertEqual(x.view_share,.5)
        self.assertEqual(x.items_viewed_after,1)
        self.assertEqual(x.favorites_after,1)
        self.assertEqual(x.view_count_rank,1)
        self.assertEqual(x.recency_rank,2)
        self.assertEqual(x.view_sessions,2)
        self.assertEqual(x.views_before_favorite,1)
        self.assertEqual(x.views_after_favorite,1)
        self.assertEqual(x.returned_after_favorite,1)
        self.assertAlmostEqual(x.time_to_favorite,.1)
        self.assertEqual(x.last_view_gap,2)
        self.assertEqual(x.ui_views_1h,0)
        self.assertEqual(x.ui_views_6h,2)
        self.assertAlmostEqual(x.short_decay,2**-4+3*2**-3.9+2**-2)

    def test_cutoff_and_mature_windows(self):
        f = log([(1,-50,1,2),(1,-49,1,1),(1,-48,3,1),(2,-1,1,1),
                 (2,-.5,3,1),(2,0,1,2),(1,5,2,2)])
        a,u = features(f,0)
        b,v = features(f.iloc[:5],0)
        pd.testing.assert_frame_equal(a,b)
        pd.testing.assert_frame_equal(u,v)
        self.assertEqual(u.user_contact_samples.iloc[0],1)
        self.assertEqual(u.user_mean_views_before_contact.iloc[0],2)
        self.assertEqual(a.iloc[1].views_vs_usual,.5)
        self.assertEqual(u.user_median_time_to_contact.iloc[0],2)
        self.assertAlmostEqual(a.iloc[1].view_share,1/3)
        self.assertTrue(np.isnan(a.iloc[1].last_view_gap))

    def test_strict_after(self):
        a,u = features(log([(1,-1,1,1),(2,-1,2,1)]),0)
        self.assertEqual(a.favorites_after.sum(),0)
        self.assertEqual(a.items_viewed_after.sum(),0)
        self.assertTrue(u.user_contact_rate.isna().all())

    def test_paired(self):
        a = pd.DataFrame({"NDCG@10":[1.,0.,.5]})
        self.assertEqual(paired_delta(a,a,pd.Series([1,1,2]))["ci95"],[0.,0.])
