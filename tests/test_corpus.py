import unittest
from io import StringIO
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.corpus import VARIANTS, write_bucket
from src.corpus_search import embedding_rows, find_neighbours, predict, prepare_sources
from src.data import CUTOFF, HOUR_US, TIME_COL


class CorpusTest(unittest.TestCase):
    def test_group_before_gap_and_filter_before_split(self):
        # Между двумя просмотрами A прошло 25 часов. Избранное разбивает паузу.
        events = pd.DataFrame({
            "user_id": [1, 1, 1, 1, 1, 1, 2],
            "microcat_id": [1, 2, 1, 1, 1, 1, 1],
            "item_id": [-2, 9, -2, 3, 4, 4, 6],
            TIME_COL: np.array([0, 1, 12, 25, 33, 33, 34]) * HOUR_US,
            "kind": [0, 0, 1, 0, 0, 2, 0],
        })
        files = {name: StringIO() for name in VARIANTS}
        counts = write_bucket(events.iloc[::-1], files)
        self.assertEqual(files["5.1"].getvalue(), "-2 3 4\n9\n6\n")
        self.assertEqual(files["5.2_24"].getvalue(), "-2\n3 4\n9\n6\n")
        self.assertEqual(files["5.2_8"].getvalue(), files["5.2_24"].getvalue())
        self.assertEqual(files["5.4"].getvalue(), "-2 -2f 3 4 4m\n9\n6\n")
        self.assertEqual(counts["5.4"], (7, 3, 2))

    def test_gap_strictly_greater(self):
        data = pd.DataFrame({"user_id": 1, "microcat_id": 1, "item_id": [2, 3, 4],
                             TIME_COL: [0, 9 * HOUR_US, 33 * HOUR_US], "kind": 0})
        files = {name: StringIO() for name in VARIANTS}
        write_bucket(data, files)
        self.assertEqual(files["5.2_8"].getvalue(), "2\n3\n4\n")
        self.assertEqual(files["5.2_24"].getvalue(), "2 3 4\n")

    def test_typed_search(self):
        model = SimpleNamespace(key_to_index={"1": 0, "1m": 1, "2m": 2, "3m": 3, "4m": 4},
                                vectors=np.float32([[1, 0], [1, 0], [0, 1], [1, 1], [1, 0]]))
        items = pd.DataFrame({"item_id": [1, 2, 3, 4], "microcat_id": 3, "region_id": [2, 2, 2, 4]})
        req = pd.DataFrame({"request_id": [42], "anchor_item_id": 1, "user_id": 11,
                            "microcat_id": 3, "region_id": 2})
        positive = pd.DataFrame({"user_id": [11], "item_id": [1], TIME_COL: [CUTOFF-1]})
        views = embedding_rows(items, model, "")
        sources, history = prepare_sources(req, views, positive)
        group = find_neighbours(model, sources, embedding_rows(items, model, "m"))
        self.assertEqual(group[3, 2][1][0].tolist(), [3, 2])
        result = predict(req, group, history, {11: {3}}, {42: [2, 5]}, {})
        self.assertEqual(result[42], [2, 5])
        self.assertEqual(predict(req, {}, history, {}, {42: [5]}, {}), {42: [5]})
