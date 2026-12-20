import unittest

from src.rrf import fuse, fuse_one, reciprocal_ranks


class TestRRF(unittest.TestCase):
    def test_duplicates_and_ties(self):
        lists = (list("ABCD"), list("BCDF"), list("CBEG"))
        self.assertEqual(fuse_one(lists, [reciprocal_ranks(10, 1)] * 3), list("BCDAEFG"))

    def test_k_and_history_weight(self):
        sources = ({42: ["A"]}, {42: list(range(79)) + ["B"]},
                   {42: list(range(100, 189)) + ["B"]})
        self.assertEqual(fuse(sources, 1)[42][0], "A")
        self.assertEqual(fuse(sources, 100)[42][0], "B")
        self.assertEqual(fuse(sources, 100, (2, 1, 1))[42][0], "A")
        self.assertEqual(len(fuse(sources, 100)[42]), 100)

    def test_fixed_prefix_uses_original_ranks(self):
        sources = ({7: [4, 3]}, {7: [3, 4, 8]}, {7: [9]})
        self.assertEqual(fuse(sources, 1, history_first=True)[7], [4, 3, 9, 8])
        self.assertEqual(fuse(sources, 1, (1, 1, 0.25), True)[7], [4, 3, 8, 9])

    def test_empty_and_full(self):
        ids = list(range(100))
        sources = ({2: [], 8: ids}, {2: [], 8: [99]}, {2: [], 8: [99]})
        self.assertEqual(fuse(sources, 10, history_first=True), sources[0])

    def test_wrong_inputs(self):
        with self.assertRaises(ValueError):
            fuse(({1: []}, {}, {}), 10)
        with self.assertRaises(ValueError):
            reciprocal_ranks(-1, 1)
