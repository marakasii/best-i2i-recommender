import unittest
import numpy as np
import pandas as pd

from experiments.permutation import donor_map, within, ndcg
from src.metrics import get_metrics


class TestPermutation(unittest.TestCase):
    def test_constant_profiles(self):
        q = pd.DataFrame({"user_id":[2,1,1,2,2,3],"microcat_id":[7,7,9,7,9,7]},
                         index=[11,2,32,1,4,0])
        for unit,key in [("user",["user_id"]),("category",["microcat_id"]),
                         ("context",["user_id","microcat_id"])]:
            donors = donor_map(q,unit,np.random.default_rng(42))
            mapping = q.assign(donor=donors).drop_duplicates()
            self.assertEqual(len(mapping),len(q.drop_duplicates(key)) if unit=="context" else len(q.drop_duplicates()))
            self.assertEqual(mapping.groupby(key).donor.nunique().max(),1)
            self.assertEqual(len(set(donors)),len(q.drop_duplicates(key)))
            if unit=="context":
                np.testing.assert_array_equal(q.microcat_id,q.iloc[donors].microcat_id)

    def test_within(self):
        starts,ends = np.array([0,5,8]),np.array([5,8,9])
        donor = within(starts,ends,np.random.default_rng(42))
        for a,b in zip(starts,ends):
            self.assertEqual(sorted(donor[a:b]),list(range(a,b)))

    def test_ndcg(self):
        scores = np.array([1.0,1.0,2.0,1.0,3.0]+[1.0]*12)
        pos = np.array([1,2,16])
        actual = ndcg(scores,pos,np.array([0,3,5]),np.array([3,5,17]),np.array([3,1,1]))
        np.testing.assert_allclose(actual,[get_metrics({1,2,99},[2,0,1])["NDCG@10"],0,0])
