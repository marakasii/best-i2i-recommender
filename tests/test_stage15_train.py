import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd
from experiments import profiles, stage15, stage15_run as queue
from experiments.mining import training_frames, MODES
from experiments.stage15_train import fit_sample, validate, specification


class Stage15Test(unittest.TestCase):
    def test_choice_and_report(self):
        with TemporaryDirectory() as tmp, patch.object(queue,"ROOT",Path(tmp)), patch.object(queue,"OUT",Path(tmp)):
            root = Path(tmp)
            for name,value in [("classifiers/full/E",.1),("stage14/full/relative",.13),("stage14/full/all",.12)]:
                folder = root/name
                folder.mkdir(parents=True)
                (folder/"metrics.parquet").touch()
                (folder/"result.json").write_text(json.dumps({"NDCG@10":value}))
            choice = queue.choose()
            self.assertEqual(choice["variant"],"relative")
            folder = root/"full/relative/mix40"
            folder.mkdir(parents=True)
            (folder/"result.json").write_text(json.dumps({"NDCG@10":.14,"delta":.01}))
            queue.report(choice)
            self.assertEqual(json.loads((root/"best.json").read_text())["model_dir"],str(folder))

    def test_feature_sets(self):
        # Для проверки схемы достаточно 27 микрокатегорий с нулевыми статистиками.
        stats = profiles.BEHAVIOR + ["rare_rate", "views_per_item", "n_conversions", "n_items"]
        table = pd.DataFrame(0., index=range(27), columns=stats)
        with TemporaryDirectory() as tmp, patch.object(profiles, "OUT", Path(tmp)):
            table.assign(day=24, microcat_id=range(27), cluster=0).to_parquet(
                Path(tmp)/"clusters.parquet", index=False)
            self.assertEqual([len(specification(k)[1]) for k in ("E","relative","all")], [87,93,120])

    def test_models(self):
        frame = pd.DataFrame(dict(request_id=[1]*60+[2]*60,item_id=list(range(60))*2,
                                  target=([0]*59+[1])*2,feature=list(range(60))*2))
        q = pd.DataFrame({"targets":[[59],[59]]},index=[1,2])
        with TemporaryDirectory() as tmp, patch.object(stage15,"OUT",Path(tmp)), \
             patch("experiments.classifiers.batches",return_value=[frame]):
            path = Path(tmp)/"oof/day26"
            path.mkdir(parents=True)
            (path/"count").write_text("1")
            frame.drop(columns="feature").assign(score=frame.feature).to_parquet(path/"0.parquet",index=False)
            for mode in MODES:
                folder = Path(tmp)/mode
                folder.mkdir()
                model = fit_sample(folder,["feature"],training_frames(26,mode,spec=(1,)),120,iterations=2)
                data = json.loads((folder/"train.json").read_text())
                self.assertEqual(data["upweighted"],40 if mode.startswith("weight") else 0)
                self.assertEqual(data["positives"],2)
                self.assertEqual(len(validate(model,["feature"],[frame],q)),2)
                self.assertTrue((folder/"model.cbm").exists())
                self.assertFalse((folder/"train.f32").exists())
