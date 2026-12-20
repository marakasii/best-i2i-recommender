from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from experiments.stage18 import compare
from inference.verify import verify


class FinalChecks(unittest.TestCase):
    def test_compare(self):
        users = pd.Series([1, 1, 2], index=["a", "b", "c"])
        scores = pd.Series([0., .3, .6], index=users.index)
        table = compare(users, scores, [("new", scores.iloc[::-1] + .1, .6)])
        self.assertAlmostEqual(table.loc["new", "delta_vs_blend"], .1)
        for invalid in [scores.iloc[:2], scores.rename(index={"b": "a"}), scores * 2]:
            with self.assertRaises(ValueError):
                compare(users, scores, [("new", invalid, .6)])

    def test_verify(self):
        with TemporaryDirectory() as tmp:
            a, b = Path(tmp)/"a", Path(tmp)/"b"
            header = b"request_id,item_ids\n"
            for d in (a, b):
                d.mkdir()
                (d/"answer.csv").write_bytes(header+b"r1,4 5\n")
                (d/"answer_extra.csv").write_bytes(header+b"r2,\nr1,4 5\n")
            verify(a,b)
            with self.assertRaises(ValueError):
                verify(a,a)
            (b/"answer.csv").write_bytes(header+b"r1,4 5\r\n")
            with self.assertRaisesRegex(ValueError, "строка 2"):
                verify(a,b)
            for d in (a,b):
                (d/"answer.csv").write_bytes(header+b"r1,5 4\n")
            with self.assertRaisesRegex(ValueError, "общих"):
                verify(a,b)
