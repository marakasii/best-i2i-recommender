import unittest

import pandas as pd

from src.covisitation import MINUTE, pair_distances, scan_history
from src.data import TIME_COL


class CoVisitationTest(unittest.TestCase):
    def test_group_before_time(self):
        # Между A и B другая категория, затем другой регион.
        catalog = pd.DataFrame({
            "item_id": [10, 11, 12, 13, 14], "region_id": [1, 1, 1, 2, 1],
            "microcat_id": [7, 7, 8, 7, 7],
        })
        events = pd.DataFrame([
            (42, 10, 0, 0), (42, 12, 1, 0), (42, 13, 2, 0), (42, 11, 30, 2),
            (42, 10, 61, 0), (43, 10, 0, 1), (42, 99, 5, 0),
        ], columns=["user_id", "item_id", TIME_COL, "kind"])
        events[TIME_COL] *= MINUTE
        audience, gaps, sessions, jumps, tracked = scan_history(events, catalog, [10, 11], buckets=3)
        self.assertEqual(audience.loc[10].tolist(), [2, 1])
        self.assertEqual(audience.loc[14].sum(), 0)
        self.assertEqual(jumps.at["view", "first_text_message"], 1)
        self.assertEqual(jumps.values.sum(), 1)
        self.assertEqual(len(tracked), 4)
        self.assertEqual(gaps.sum(), 2)
        self.assertEqual(sessions[30].tolist(), [0, 4, 1])

    def test_other_buyer_and_direction(self):
        checks = pd.DataFrame({"anchor": [10, 10, 10], "target": [11, 11, 12], "user_id": [1, 2, 3]})
        log = pd.DataFrame([
            (1, 10, 100, 0), (1, 11, 100, 0), (1, 11, 110, 0),
            (2, 10, 200, 0), (2, 11, 180, 0), (2, 11, 205, 1),
            (2, 11, 200, 2), (2, 11, 300, 2), (3, 12, 300, 0),
        ], columns=["buyer", "item_id", "time", "kind"])
        log = log.astype({"item_id": "int32", "buyer": "int32", "kind": "uint8"})
        d = pair_distances(checks, log)
        self.assertEqual(d.at[0, "view ↔ view"], 0)
        self.assertEqual(d.at[0, "view ↔ view · другие"], 20)
        self.assertEqual(d.at[0, "view → view"], 10)
        self.assertTrue(pd.isna(d.at[0, "view → view · другие"]))
        self.assertEqual(d.at[0, "view → favorite · другие"], 5)
        self.assertEqual(d.at[0, "view → message · другие"], 100)
        self.assertTrue(pd.isna(d.at[1, "view → favorite · другие"]))
        self.assertTrue(d.loc[2].isna().all())
        pd.testing.assert_frame_equal(d, pair_distances(checks, log, buckets=1))
