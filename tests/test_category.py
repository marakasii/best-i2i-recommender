import unittest
import pandas as pd

from experiments.category import CAT, TIME_COL, DAY_US, user_category


class CategoryTest(unittest.TestCase):
    def test_scope_and_time(self):
        queries = pd.DataFrame({"request_id":[7,8,9],"user_id":[1,1,2],CAT:[10,11,10]})
        examples = [(1,10,1,0,-7), (1,10,1,0,-1), (1,11,2,0,-1),
                    (1,10,3,1,-1), (1,10,3,1,-1), (1,10,1,2,0), (1,10,3,0,-8)]
        events = pd.DataFrame(examples,columns=["user_id",CAT,"item_id","event_type",TIME_COL])
        events[TIME_COL] *= DAY_US
        rows = user_category(events, queries, 0).set_index("request_id")
        self.assertAlmostEqual(rows.loc[7,"uc_share"],2/3)
        self.assertEqual(rows.loc[7,"uc_items"],1)
        self.assertEqual(rows.loc[7,"uc_views_24h"],1)
        self.assertEqual(rows.loc[7,"uc_days"],2)
        self.assertEqual(rows.loc[7,"uc_favorites"],1)
        self.assertEqual(rows.loc[7,"uc_messages"],0)
        self.assertEqual(rows.loc[8,"uc_views"],1)
        self.assertEqual(rows.loc[9,"uc_share"],0)
