import unittest
from math import isnan, log2

import pandas as pd

from src.data import ANCHOR_WINDOW, TARGET_WINDOW, TIME_COL
from src.filters import filter_and_fill, get_contacts
from src.metrics import evaluate, get_metrics, summarize
from src.validation import build_validation


class ValidationTest(unittest.TestCase):
    def test_common_cutoff(self):
        # T = 0. Объявление 5 из другого региона, 6 из другой микрокатегории.
        catalog = pd.DataFrame({
            "item_id": [1, 2, 3, 4, 5, 6, 7],
            "microcat_id": [10, 10, 10, 10, 10, 11, 10],
            "region_id": [20, 20, 20, 20, 21, 20, 20],
        })
        columns = ["user_id", "item_id", TIME_COL]
        views = pd.DataFrame([
            (8, 1, -3), (8, 1, -5), (8, 2, -ANCHOR_WINDOW),
            (8, 3, 0), (8, 7, -ANCHOR_WINDOW - 1), (9, 1, -1),
        ], columns=columns)
        messages = pd.DataFrame([
            (8, 1, 0), (8, 2, 10), (8, 3, TARGET_WINDOW - 1),
            (8, 4, -1), (8, 4, 4), (8, 5, 5), (8, 6, 6),
            (8, 7, TARGET_WINDOW), (9, 1, 3), (8, 99, 2),
        ], columns=columns)

        requests, targets, past = build_validation(views, messages, catalog, cutoff=0)
        by_anchor = requests.set_index("anchor_item_id")
        self.assertEqual(by_anchor["anchor_time"].to_dict(), {1: -3, 2: -ANCHOR_WINDOW})
        self.assertEqual(targets[by_anchor.at[1, "request_id"]], {2, 3})
        self.assertEqual(targets[by_anchor.at[2, "request_id"]], {1, 3})
        # Контакт по 4 произошёл после просмотра, но ещё до T.
        self.assertEqual(get_contacts(past, [8, 9]), {8: {4}})
        self.assertEqual(filter_and_fill([4, 1, 2], 1, {4}, [2, 4, 3], 2), [2, 3])

    def test_multiple_targets(self):
        result = get_metrics({1, 2, 3}, [9, 1, 2])
        ideal = 1 + 1 / log2(3) + 0.5
        self.assertAlmostEqual(result["NDCG@10"], (1 / log2(3) + 0.5) / ideal)
        self.assertAlmostEqual(result["Oracle NDCG@10"], (1 + 1 / log2(3)) / ideal)
        self.assertEqual(result["Recall@100"], 2 / 3)

    def test_limits(self):
        result = get_metrics(set(range(15)), list(range(10)))
        self.assertEqual(result["NDCG@10"], 1)
        self.assertEqual(result["Recall@100"], 10 / 15)
        result = get_metrics({11, 100, 101}, list(range(1, 102)))
        self.assertEqual(result["NDCG@10"], 0)
        self.assertEqual(result["Recall@100"], 2 / 3)

    def test_averaging(self):
        scores = evaluate({42: {1, 2}, 13: {3}}, {13: [], 42: [9, 1]})
        summary = summarize(scores)
        self.assertEqual(summary["Recall@100"], 0.25)
        self.assertAlmostEqual(summary["Ranking Efficiency"], 1 / log2(3))
        self.assertEqual(summary["NDCG@10 | hit@100"], scores.loc[42, "NDCG@10"])
        self.assertTrue(isnan(summarize(scores.loc[[13]])["Ranking Efficiency"]))

    def test_invalid_predictions(self):
        with self.assertRaises(ValueError):
            get_metrics({1}, [1, 1])
        with self.assertRaises(ValueError):
            evaluate({42: {1}}, {13: [1]})
        with self.assertRaises(ValueError):
            get_metrics(set(), [])
