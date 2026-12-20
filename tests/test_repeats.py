import unittest

import pandas as pd

from src.data import HOUR_US, TIME_COL
from src.repeats import build_history, compare_sources, get_repeats


class RepeatTest(unittest.TestCase):
    def setUp(self):
        self.requests = pd.DataFrame({
            "request_id": [20, 42, 99], "user_id": [1, 1, 2],
            "anchor_item_id": [10, 11, 10], "region_id": [5]*3, "microcat_id": [3]*3,
        })
        catalog = pd.DataFrame({
            "item_id": [10, 11, 12, 13, 14, 15],
            "region_id": [5, 5, 5, 6, 5, 5], "microcat_id": [3, 3, 3, 3, 4, 3],
        })
        actions = pd.DataFrame([
            (1, 10, -5, False), (1, 11, -24, False), (1, 11, -48, False),
            (1, 12, -1, True), (1, 13, -2, False), (1, 14, -2, False),
            (1, 15, -24, True), (2, 11, 0, False), (2, 15, 1, True),
        ], columns=["user_id", "item_id", TIME_COL, "is_favorite"])
        actions[TIME_COL] *= HOUR_US
        contacts = pd.DataFrame({
            "user_id": [1, 1], "item_id": [12, 11], "message_time": [-1, 1],
        })
        self.history = build_history(actions, self.requests, catalog, contacts, cutoff=0)

    def test_history(self):
        items = self.history.set_index("item_id")
        self.assertEqual(set(items.index), {10, 11, 15})
        self.assertEqual(items.at[11, "views"], 2)
        self.assertEqual(items.at[11, "decay"], 0.75)
        self.assertEqual(items.at[15, "decay"], 1.5)

    def test_lists(self):
        def rank(column, k=100):
            return get_repeats(self.history, self.requests, column, k)
        self.assertEqual(rank("last_event"), {20: [11, 15], 42: [10, 15], 99: []})
        self.assertEqual(rank("last_view"), {20: [11], 42: [10], 99: []})
        self.assertEqual(rank("last_favorite"), {20: [15], 42: [15], 99: []})
        self.assertEqual(rank("views")[20], [11])
        self.assertEqual(rank("decay", 1)[20], [15])

    def test_union(self):
        # Если в каждой сотне одна уникальная цель, в объединении должны остаться обе.
        data = compare_sources({7: {0, 99, 100, 101}}, {7: range(100)}, {7: range(1, 101)})
        self.assertEqual(data.loc[7].tolist(), [4, 1, 1, 1, 1, 99, 101, 100])
        with self.assertRaises(ValueError):
            compare_sources({7: {1}}, {8: []}, {7: []})
