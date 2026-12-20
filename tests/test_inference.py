import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd
import numpy as np

from inference.data import requests, KEY, REQ
from inference.answers import publish,validate_csv
from inference.ranking import Ranker
from prepare_inference import item_stats, buyers
from src.data import TIME_COL as T, HOUR_US, DAY_US


class TestInference(unittest.TestCase):
    def setUp(self):
        self.cat = pd.DataFrame({"item_id":[1,2,-3,4,5],"region_id":[7,7,7,8,7],
                                 "microcat_id":[8,8,8,8,9]})
        self.extra = pd.DataFrame([["r_12_1",12,1,-1],["r_42_2",42,2,-2]],columns=REQ)
        self.q = requests(self.extra.iloc[[1]],self.extra,self.cat)
        self.past = pd.MultiIndex.from_tuples([(12,2)],names=KEY)

    def test_request_mismatch(self):
        with self.assertRaises(ValueError):
            requests(self.extra.assign(user_id=99),self.extra,self.cat)

    def test_answer_files(self):
        with TemporaryDirectory() as tmp:
            publish(pd.Series({"r_42_2":[],"r_12_1":[-3]}),self.q,self.cat.set_index("item_id"),self.past,tmp)
            self.assertEqual((Path(tmp)/"answer.csv").read_text(),"request_id,item_ids\nr_42_2,\n")
            self.assertEqual((Path(tmp)/"answer_extra.csv").read_text(),"request_id,item_ids\nr_12_1,-3\nr_42_2,\n")

    def test_reject_invalid(self):
        with TemporaryDirectory() as tmp:
            for ids in [[2],[1],[-3,-3],[4],[5],[777],list(range(11))]:
                with self.subTest(ids=ids),self.assertRaises(ValueError):
                    publish(pd.Series({"r_42_2":[],"r_12_1":ids}),self.q,self.cat.set_index("item_id"),self.past,tmp)
            self.assertFalse((Path(tmp)/"answer.csv").exists())

    def test_cutoff(self):
        events = pd.DataFrame({"user_id":[12]*6,"item_id":[-3,-3,-3,2,1,-3],"kind":[1,1,2,3,1,3],
                               T:[-8*DAY_US,-DAY_US,-HOUR_US,-10,-1,0],"microcat_id":[8]*6})
        items,_ = item_stats(events)
        row = items.set_index("item_id").loc[-3]
        self.assertEqual(row.item_views,2)
        self.assertEqual(row.item_views_24h,1)
        self.assertEqual(row.item_messages,0)
        self.assertTrue(np.isnan(row.fresh_time))
        res = buyers(events,self.q.iloc[:1],self.cat.set_index("item_id"))
        self.assertEqual(res["past"].item_id.tolist(),[2])
        self.assertEqual(res["personal"].set_index("item_id").loc[-3,"user_item_favorites"],1)

    def test_ranker_order_and_missing_feature(self):
        class Model:
            def predict(self,x,**kw):
                return x[:,0]
        r = Ranker.__new__(Ranker)
        r.columns = ["b","a"]
        r.model = Model()
        rows = pd.DataFrame({"request_id":["X"]*3,"item_id":[4,3,2],"a":[9,5,0],"b":[1,2,2]})
        self.assertEqual(r.top(rows,["X","Y"]).tolist(),[[3,2,4],[]])
        with self.assertRaises(KeyError):
            r.top(rows.drop(columns="a"),["X"])

    def test_predict_resume(self):
        import predict
        from unittest.mock import patch
        from types import SimpleNamespace
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"ready").touch()
            (root/"config.json").write_text('{"model_dir":"test"}')
            source = root/"candidates"
            source.mkdir()
            rows = pd.DataFrame({"request_id":["r_12_1","r_42_2","r_42_2"],
                                 "item_id":pd.array([None,-3,1],dtype="Int32"),"value":[0,1,2]})
            rows.to_parquet(source/"block.parquet",index=False)
            ranker = Ranker.__new__(Ranker)
            ranker.columns = ["value"]
            ranker.model = SimpleNamespace(predict=lambda x,**kw:x[:,0])
            data = SimpleNamespace(catalog=self.cat.set_index("item_id"),past=self.past,
                                   assemble=lambda q,rows:rows)
            with patch.multiple(predict, OUT=root, initialize=lambda:self.q,
                                Features=lambda _:data, Ranker=lambda _:ranker,
                                cache_key=lambda c,f,m:str(m)):
                def run(main):
                    predict.run(root/"config.json",source,root,main)
                run(True)
                self.assertFalse((root/"answer_extra.csv").exists())
                run(False)
                from inference.verify import verify
                repeat = root/"repeat"
                with patch.object(predict, "cache_key", side_effect=AssertionError):
                    predict.run(root/"config.json",source,repeat,False,no_cache=True)
                verify(root, repeat)
                # Есть кандидат только из дополнительного списка. Остальные ответы сохраняются.
                rows["rank_history"] = [np.nan, 1, 2]
                rows["rank_fresh"] = [1, np.nan, np.nan]
                rows.loc[0,"item_id"] = -3
                rows.to_parquet(source/"block.parquet",index=False)
                data.assemble = lambda q, rows: rows.dropna(subset=["rank_history"])
                predict.run(root/"config.json",source,repeat,False,no_cache=True)
                verify(root, repeat)
                run(False)
                data.assemble = None
                run(False)
                self.assertEqual((root/"answer_extra.csv").read_text(),
                                 "request_id,item_ids\nr_12_1,\nr_42_2,1 -3\n")
