import unittest
import pandas as pd
from experiments.mining import MODES, select, teachers


class Mining(unittest.TestCase):
    def setUp(self):
        self.f = pd.DataFrame({"request_id":[1]*122+[2]*122,"item_id":list(range(122))*2,
                               "score":list(range(122))*2,"target":[1,1]+[0]*242})

    def test_budgets(self):
        for mode, (hard,random) in MODES.items():
            r = select(self.f,mode,day=26,teacher_days=teachers(26))
            self.assertEqual(len(r),244 if random is None else 2+2*(hard+random))
            self.assertEqual(r.target.sum(),2)
            self.assertEqual(r.hard.sum(),hard)
            self.assertTrue(r.loc[r.hard,"request_id"].eq(1).all())
            self.assertEqual(set(r.loc[r.hard,"item_id"]),set(range(122-hard,122)))
            self.assertTrue(r.loc[r.target==1,"weight"].eq(1).all())
            if random is None:
                self.assertTrue(r.loc[r.hard,"weight"].eq(int(mode[-1])).all())

    def test_time_and_random(self):
        for d,days in [(27,(24,)),(25,(24,25)),(26,()),(26,(27,))]:
            with self.assertRaises(ValueError):
                select(self.f,"mix40",day=d,teacher_days=days)
        a = select(self.f,"mix40",day=24)
        b = select(self.f.sample(frac=1,random_state=5),"random40",day=24)
        self.assertFalse(a.hard.any())
        self.assertEqual(set(map(tuple,a.values)),set(map(tuple,b.values)))

    def test_tiny(self):
        tiny = self.f.iloc[:3]
        r = select(tiny,"hard40",day=25,teacher_days=(24,))
        self.assertEqual(r.hard.tolist(),[False,False,True])
