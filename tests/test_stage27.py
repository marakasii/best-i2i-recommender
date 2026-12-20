import unittest

import numpy as np
import pandas as pd

from experiments.stage27_features import sessions, T, HOUR_US, relative
from experiments.stage27_intervals import intervals
from experiments.stage27_train import sample, MODES


class Stage27Tests(unittest.TestCase):
    def test_equal_negative_budget(self):
        a = pd.DataFrame({"position":np.arange(1,111), "request_id":1})
        a["target"] = a.position.isin([5,90,104]).astype(int)
        a["random_rank"] = a.position.where(a.target.eq(0)).rank(ascending=False)
        b = a.assign(request_id=2,target=0)
        data = pd.concat([a,b], ignore_index=True)
        masks = sample(data)
        for name, mask in masks.items():
            kept = data.loc[mask]
            self.assertEqual(set(kept.request_id),{1})
            self.assertEqual(set(kept[kept.target.eq(1)].position),{5,90})
            self.assertEqual(len(kept),100 if name=="top100" else 42)
        self.assertTrue(masks["hard20_random20"].iloc[:21].all())

    def test_temporal_cutoff(self):
        a = pd.DataFrame({T:[-HOUR_US,-10_000_000,-2_000_000,0,1],
                          "item_id":[1,2,3,4,5],"user_id":7,"kind":1,"microcat_id":8})
        for f in [sessions, intervals]:
            pd.testing.assert_frame_equal(f(a,0), f(a.iloc[:3],0))
        self.assertNotIn((7,1),sessions(a,0).index)
        self.assertEqual(intervals(a,0).loc[(7,2),"gap_last"],8)
        self.assertTrue(np.isnan(intervals(a,0).loc[(7,3),"gap_last"]))

    def test_features_do_not_use_validation_labels(self):
        a = pd.DataFrame({col:[1.,2.,3.] for col in MODES["top100"]})
        a["request_id"] = [1,1,2]
        a["teacher"] = [0.,1.,200.]
        pd.testing.assert_frame_equal(relative(a.assign(target=1)), relative(a.assign(target=0)))
        self.assertEqual(relative(a).teacher_gap.tolist(),[1,0,0])
        for cols in MODES.values():
            self.assertFalse(set(cols) & {"target","position","baseline","random_rank"})
