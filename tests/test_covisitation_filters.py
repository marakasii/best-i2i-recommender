import unittest

import pandas as pd

from src.covisitation import MINUTE
from src.covisitation_filters import compare_filters, filtered_lists
from src.covisitation_model import prepare_sequences, anchor_ranges
from src.data import TIME_COL


class FilterTest(unittest.TestCase):
    def test_filter_before_limit(self):
        lists = filtered_lists([1, 2, 3, 4, 5, 6, 7], 1, {2}, {3, 4}, [3, 5], 2)
        self.assertEqual(lists, {"Обычный": [3, 4], "Novel": [5, 6], "Complement": [4, 6]})

    def test_support_counts_buyers_and_preserves_empty_queries(self):
        events = pd.DataFrame([
            (1, 10, -5, 0), (1, 11, -4, 0), (1, 11, -3, 1),
            (1, 11, -2, 0), (2, 10, -6, 0), (2, 11, -5, 2),
            (2, 12, -4, 0), (3, 10, -2, 0), (3, 11, 0, 0),
        ], columns=["user_id", "item_id", TIME_COL, "kind"])
        events[TIME_COL] *= MINUTE
        catalog = pd.DataFrame({"item_id": [10, 11, 12, 13], "microcat_id": 1, "region_id": 2})
        req = pd.DataFrame({"request_id": [50, 80], "user_id": [1, 3], "anchor_item_id": [10, 13]})
        seq = prepare_sequences(events, catalog, [10, 13], cutoff=0)
        result, support, strict = compare_filters(
            seq, anchor_ranges(seq, 30), req, {}, {1: {11}}, {50: [12], 80: []}, 30, "log"
        )
        self.assertEqual(result["Обычный"]["mixed"], {50: [11, 12], 80: []})
        self.assertEqual(result["Novel"]["mixed"], {50: [12], 80: []})
        self.assertEqual(result["Complement"]["mixed"], {50: [11], 80: []})
        self.assertEqual(strict["Обычный"], {50: [11], 80: []})
        self.assertEqual(strict["Novel"][50], [])
        self.assertEqual(support["Обычный"][50], [2, 1])
        self.assertEqual(support["Novel"][50], [1])
        self.assertEqual(support["Complement"][50], [2])
