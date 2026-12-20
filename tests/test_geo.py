from itertools import permutations
import unittest

import pandas as pd

from experiments.geo import choose, profile
from experiments.geo_expectation import probability


class Geography(unittest.TestCase):
    def test_exact_expectation(self):
        for locations in [(), (0,), (1,1,0), (0,1,2), (9,)]:
            loc = [0,0,1,2,2]
            sizes = {i:loc.count(i) for i in locations if i in loc}
            hits = [0]*5
            for order in permutations(range(5)):
                pools = {i:[j for j in order if loc[j]==i] for i in set(loc)}
                result = choose(order,pools,locations,k=3)
                self.assertEqual(len(set(result)),3)
                for item in result:
                    hits[item]+=1
            for i,n in enumerate(hits):
                self.assertAlmostEqual(n/120,probability(sizes,loc[i],5,k=3))

    def test_no_message_and_group_filter(self):
        q = pd.DataFrame(dict(user_id=[1],microcat_id=[3],region_id=[5],anchor_item_id=[7],targets=[[8]]))
        cat = pd.DataFrame(dict(item_id=[7],location_id=[1],cold=[False]))
        prefs = pd.DataFrame(dict(user_id=[1,1],microcat_id=[3,3],region_id=[5,6],
                                  location_id=[2,3],view=[1,10],first_text_message=[0,5]))
        out = profile(q,cat,prefs)
        self.assertEqual(out.views.item(),2)
        self.assertTrue(out.messages.isna().all())
