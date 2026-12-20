import unittest

from experiments.stage13 import compare


class TransformerOverlap(unittest.TestCase):
    def test_duplicates_and_multiple_targets(self):
        row, common = compare({1, 2, 3}, [1, 3, 5], [[1, 2], [1, 4]])
        self.assertEqual(common, [(2, 1, 1), (2, 1, 1), (3, 1, 1)])
        self.assertEqual((row["base_hits"], row["hits"], row["added"]), (2, 2, 1))
        self.assertEqual(row["added"]/row["targets"], 1/3)

    def test_depth_and_empty_sources(self):
        row, _ = compare({10, 11, 50, 51}, list(range(1, 101)), [[]])
        self.assertEqual((row["added10"], row["added50"], row["added"]), (1, 3, 4))
        self.assertEqual(compare({2}, [], [[1]])[0]["added"], 0)

    def test_duplicate_prediction(self):
        with self.assertRaises(ValueError):
            compare({1}, [1, 1], [[]])
