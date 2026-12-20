import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd

from experiments.stage13_train import Experiment
from experiments.stage13_rows import Transformer


class RankTest(unittest.TestCase):
    def test_scoring_and_pool(self):
        ext = Transformer.__new__(Transformer)
        ext.items = pd.Index([33, 11, 22])
        ext.requests = pd.Index([4, 2])
        ext.query = np.eye(2, dtype="float32")
        ext.vectors = np.array([[0,1],[1,0],[.6,.8]], dtype="float32")
        ext.lookup = np.array([1,4,5])
        ext.scores = {2:[1],4:[.6]}
        rows = pd.DataFrame(dict(request_id=[2,4,4],item_id=[33,11,22],
            source_count=[2,3,1],rank_transformer=[1,np.nan,1]))
        frame = ext.enrich(rows,2)
        np.testing.assert_allclose(frame.transformer_score,[1,1,.6])
        self.assertEqual(frame.transformer_unk.tolist(),[1,0,0])
        with patch("experiments.stage13_train.paths",return_value=[]), \
             patch("experiments.stage13_train.batches",return_value=[frame]):
            eight = next(Experiment("scores").frames(26,False,None))
            nine = next(Experiment("nine").frames(26,False,None))
        self.assertEqual(eight.source_count.tolist(),[1,3])
        self.assertEqual(nine.source_count.tolist(),[2,3,1])
        self.assertNotIn("rank_transformer",Experiment("scores").columns)
        self.assertNotIn("from_eight",Experiment("nine").columns)
