import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from experiments.audit import check_columns, check_labels, check_slice, load_config
from experiments.registry import digest
from inference.bundle import export, files, verify
from inference.ranking import Ranker
from src.data import ANCHOR_WINDOW, TARGET_WINDOW, TIME_COL


class AuditTests(unittest.TestCase):
    def test_time_boundaries(self):
        q = pd.DataFrame(dict(request_id=[1], user_id=[2], anchor_item_id=[3],
                              anchor_time=[-ANCHOR_WINDOW], targets=[[4]]))
        past = pd.DataFrame(dict(user_id=[2], item_id=[8], message_time=[-1]))
        goals = check_slice(q, past, 0)
        check_labels(goals, goals.assign(**{TIME_COL: 0}), 0)
        for t in [-1, TARGET_WINDOW]:
            with self.assertRaises(ValueError):
                check_labels(goals, goals.assign(**{TIME_COL: t}), 0)
        for invalid in [past.assign(message_time=0), past.assign(item_id=4)]:
            with self.assertRaises(ValueError):
                check_slice(q, invalid, 0)
        with self.assertRaises(ValueError):
            check_slice(q.assign(anchor_time=0), past, 0)

    def test_schema_and_split(self):
        for cols in [["target"], ["future_count"], ["a", "a"]]:
            with self.assertRaises(ValueError):
                check_columns(cols)
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"bad.json"
            p.write_text(json.dumps({"train_days": [26, 27], "validation_day": 27}))
            with self.assertRaises(ValueError):
                load_config(p)

    def test_equal_scores(self):
        ranker = Ranker.__new__(Ranker)
        ranker.model = unittest.mock.Mock()
        ranker.model.predict.return_value = [1., 1., 1.]
        ranker.columns = ["rank_history", "rank_covis"]
        rows = pd.DataFrame(dict(request_id=["r"]*3, item_id=[7, 9, 8],
                                 rank_history=[None, 2, 1], rank_covis=[1, 2, None]))
        for frame in (rows, rows.iloc[::-1]):
            self.assertEqual(ranker.top(frame, ["r"]).iloc[0], [8, 9, 7])


class BundleTests(unittest.TestCase):
    def test_complete_export(self):
        with TemporaryDirectory(dir=".") as name:
            root = Path(name).resolve().relative_to(Path.cwd())
            folder = root/"weights"
            folder.mkdir()
            for model in ("typed", "original"):
                (root/model).mkdir()
                for suffix in ("kv", "kv.vectors.npy"):
                    (root/model/f"vectors.{suffix}").write_bytes(b"vectors")
            path = folder/"model.cbm"
            path.write_bytes(b"example")
            columns = folder/"columns.json"
            columns.write_text('["rank_history"]')
            entry = {"status": "ready", "config": {"model_dir": str(folder)},
                     "models": [{"path": str(path), "sha256": digest(path), "columns": ["rank_history"]}],
                     "columns_sha256": digest(columns), "metrics": {}}
            (root/"manifest.json").write_text(json.dumps({
                "runs": {"test": entry}, "protocol": {}, "environment_at_scan": {}}))
            dest = root/"out"
            with patch("inference.bundle.REGISTRY", root), patch("inference.bundle.OUT", root):
                export("test", dest)
                self.assertEqual(len(verify(dest)["files"]), 7)
                with self.assertRaises(FileExistsError):
                    export("test", dest)
                (dest/path).write_bytes(b"broken")
                with self.assertRaises(ValueError):
                    verify(dest)
                path.write_bytes(b"modified")
                with self.assertRaises(ValueError):
                    export("test", root/"other")
                self.assertFalse((root/"other").exists())

    def test_refuse_pending(self):
        with self.assertRaises(ValueError):
            files({"status": "pending"}, False)
