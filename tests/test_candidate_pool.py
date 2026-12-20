import unittest

from src.candidate_pool import analyze_query
from src.metrics import get_metrics


class CandidatePoolTest(unittest.TestCase):
    def test_limit_and_overlaps(self):
        lists = [list(range(100)), [99, 100], [100, 101], [101, 102], [103]]
        (top, old, full), parts = analyze_query(lists, {99, 100, 101, 102, 103})
        self.assertEqual([top["hits"], old["hits"], full["hits"]], [1, 3, 5])
        self.assertEqual(top["oracle"], get_metrics({99,100,101,102,103}, lists[0])["Oracle NDCG@10"])
        self.assertEqual(full["size"], 104)
        self.assertEqual(full["oracle"], 1)
        self.assertEqual([part["unique_hits"] for part in parts], [0, 0, 0, 1, 1])

    def test_empty_and_last_hit(self):
        (_, _, full), parts = analyze_query([[], [], [], [], []], {1})
        self.assertEqual(full["recall"], 0)
        self.assertFalse(any(part["last_hit"] for part in parts))
        (_, _, full), parts = analyze_query([[1], [], [], [], [2]], {2, 3})
        self.assertEqual(full["recall"], .5)
        self.assertTrue(parts[-1]["last_hit"])
        self.assertEqual(parts[-1]["lost_recall"], .5)

    def test_oracle_caps_at_ten(self):
        targets = set(range(20))
        (_, _, full), _ = analyze_query([[], [], [], list(range(10)), []], targets)
        self.assertEqual(full["oracle"], 1)
        self.assertEqual(full["recall"], .5)
