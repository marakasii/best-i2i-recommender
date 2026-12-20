import unittest
from pathlib import Path
from unittest.mock import patch
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from inference import candidates as c
from src.ranking_build import train_vectors, vectors
from src.data import TIME_COL as T, GROUP_COLS as G


class FinalCandidates(unittest.TestCase):
    def test_pipeline(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            q = pd.DataFrame({"request_id":["r_3_1","r_4_2","r_3_7"],"user_id":[3,4,3],
                              "anchor_item_id":[1,2,7],"microcat_id":[4,4,5],"region_id":[9]*3})
            cat = pd.DataFrame({"item_id":[1,2,3,4,-5,6,7],"microcat_id":[4]*6+[5],
                                "region_id":[9]*7,"location_id":[8]*7})
            ev = pd.DataFrame({"user_id":[3,3,3,3,4,4,4,4,3],"item_id":[1,2,2,3,2,1,4,4,7],
                               T:np.arange(-9,0),"kind":[1,1,2,3,1,1,1,3,1]})
            stats = pd.DataFrame({"item_id":[1,2,3,4,7],"decaypop_score":[5,7,3,4,1],
                                  "fresh_time":[np.nan,-8,-6,-3,-1],"trend_24h":[1,1,2,0,1]})
            prefs = pd.DataFrame({"user_id":[3],"microcat_id":[4],"region_id":[9],
                                  "location_id":[8],"view":[2],"first_text_message":[1]})
            cat.to_parquet(root/"catalog.parquet",index=False)
            stats.to_parquet(root/"items-0.parquet",index=False)
            for i in range(2):
                folder = root/f"user-{i}"
                folder.mkdir()
                h = ev.loc[ev.user_id%2==i]
                past = h.loc[h.kind==3].rename(columns={T:"message_time"})
                past.to_parquet(folder/"past.parquet",index=False)
                own = h.loc[(h.kind==1)&~h.item_id.isin(past.item_id)].merge(cat,on="item_id").assign(history_score=1.)
                own.to_parquet(folder/"personal.parquet",index=False)
            for name in ("typed","original"):
                (root/f"{name}.txt").write_text("1 2 3 4 2m 3m 4m\n"*50)
                train_vectors(root,name,True,lambda:None)
            with patch.multiple(c,OUT=root,WORK=root/"gen",DEST=root/"pool",USER_PARTS=2,
                                ITEM_PARTS=1,N=1,preferences=lambda *_:prefs), \
                 patch("prepare_inference.read_part",return_value=ev.copy()):
                for _ in range(2):
                    c.split(q)
                    c.generate(q)
                    c.pack(q)
                rows = pd.read_parquet(sorted((root/"pool").glob("*.parquet")))
                first = rows[rows.request_id=="r_3_1"].set_index("item_id")
                self.assertEqual(set(first.index),{2,4,6,-5})
                self.assertEqual(first.at[2,"rank_history"],1)
                self.assertEqual(first.at[2,"rank_covis"],1)
                self.assertEqual(first.at[2,"covis_score"],2)
                self.assertEqual(first.at[2,"covis_favorite"],1)
                self.assertTrue(np.isfinite(first.at[2,"cosine_i2v"]))
                self.assertEqual(first.rank_geomix.count(),2)
                self.assertEqual(first.at[2,"rank_fresh"],2)
                self.assertEqual(first.at[2,"rank_trending"],1)
                self.assertTrue(rows.loc[rows.request_id=="r_3_7","item_id"].isna().all())
                self.assertFalse(rows.duplicated(["request_id","item_id"]).any())
