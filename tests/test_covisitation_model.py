import unittest
from math import log2

import numpy as np
import pandas as pd

from src.covisitation import MINUTE
from src.covisitation_model import (
    anchor_ranges, count_pairs, generate_candidates, pair_batches,
    prepare_sequences, repeat_weight, score_pairs,
)
from src.data import TIME_COL


class CoVisitationModelTest(unittest.TestCase):
    def setUp(self):
        self.catalog = pd.DataFrame({
            "item_id": [10, 11, 12, 13, 14, 15, 16],
            "microcat_id": [1, 1, 1, 2, 1, 1, 1],
            "region_id": [7, 7, 7, 7, 8, 7, 7],
        })

    def prepare(self, rows, anchors=(10,)):
        events = pd.DataFrame(rows, columns=["user_id", "item_id", TIME_COL, "kind"])
        events[TIME_COL] *= MINUTE
        seq = prepare_sequences(events, self.catalog, anchors, cutoff=0, buckets=2)
        return seq, anchor_ranges(seq, 30)

    def test_repeated_pairs_are_weighted_per_user(self):
        rows = [(1, item, i - 6, 0) for i, item in enumerate([10, 11] * 3)]
        rows += [(2, 10, -5, 0), (2, 11, -4, 0)]
        seq, ranges = self.prepare(rows, [10, 11])
        # Очень маленькие порции всё равно сохраняют все события одного якоря вместе.
        parts = list(pair_batches(seq, ranges, max_pairs=2))
        self.assertEqual(len(parts), 2)
        counts = pd.concat([count_pairs(p, 30) for p in parts], ignore_index=True)
        a = counts.loc[counts["anchor_item_id"] == 10].sort_values("user_id")
        self.assertEqual(a["both"].tolist(), [9, 1])
        self.assertEqual(a["forward"].tolist(), [6, 1])
        scores = score_pairs(counts)
        for row in scores.itertuples():
            self.assertEqual(row.unique, 2)
            self.assertEqual(row.raw, 10)
            self.assertAlmostEqual(row.log, log2(10) + 1)
            self.assertAlmostEqual(row.geometric, sum(0.8**i for i in range(9)) + 1)
        np.testing.assert_allclose(repeat_weight([0, 1, 1000], "geometric"), [0, 1, 5])

    def test_boundaries_and_direction(self):
        seq, ranges = self.prepare([
            (1, 10, -31, 0), (1, 11, -61, 0), (1, 11, -62, 0), (1, 11, -31, 0),
            (1, 11, -31, 1), (1, 11, -32, 2), (1, 11, -1, 1), (1, 11, -1, 2),
            (1, 12, -1, 0), (1, 13, -2, 0), (1, 14, -2, 0), (1, 99, -3, 0),
            (2, 12, -2, 0), (2, 10, -1, 1), (3, 10, -1, 0), (3, 15, 0, 0),
        ])
        pairs = next(pair_batches(seq, ranges))
        counts = count_pairs(pairs, 30)
        self.assertEqual(set(counts["item_id"]), {11, 12})
        scores = score_pairs(counts, method="raw").set_index("item_id")
        self.assertEqual(scores.loc[11, "both"], 2)
        self.assertEqual(scores.loc[11, "forward"], 0)
        self.assertEqual(scores.loc[11, "mixed"], 2 + 3 + 5)
        self.assertEqual(scores.loc[12, "forward"], 1)
        self.assertEqual(count_pairs(pairs, 29)["both"].sum(), 1)

    def test_filter_before_topk_and_missing_neighbours(self):
        seq, ranges = self.prepare([(1, item, -1, 0) for item in [10, 12, 11, 15]])
        requests = pd.DataFrame({
            "request_id": [20, 42, 77], "user_id": [1, 2, 1], "anchor_item_id": [10, 10, 16],
        })
        variants = generate_candidates(seq, ranges, requests, {1: {11}}, 30, method="log", topk=2)
        self.assertEqual(variants["both"], {20: [12, 15], 42: [11, 12], 77: []})
        self.assertEqual(variants["forward"], {20: [], 42: [], 77: []})
        with self.assertRaises(ValueError):
            generate_candidates(seq, ranges, requests, {}, 31)
