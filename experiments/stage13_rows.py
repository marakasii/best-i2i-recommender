"""Общий кэш 13.3 и 13.4. Первые строки каждого блока в точности повторяют пул этапа 12."""
import sys
import numpy as np
import pandas as pd

from .stage12_rows import build
from .stage13_unk import RANK, LOCAL, DATA


class Transformer:
    columns = ["rank_transformer"]

    def __init__(self, day):
        self.out = RANK/f"day{day}"
        table = pd.read_parquet(LOCAL/f"day{day}.parquet").set_index("request_id")
        assert table.index.is_unique
        self.sources = [table.ids.to_dict()]
        self.query = np.stack(table.vector.values)
        self.requests = table.index
        self.items = pd.Index(np.load(DATA/"item.npy"))
        self.vectors = np.load(RANK/"items.npy",mmap_mode="r")
        self.lookup = np.load(DATA/"lookup.npy",mmap_mode="r")
        active = np.load(DATA/"active.npy",mmap_mode="r")
        # Словарь заморожен в конце дня 22. На всех четырёх срезах векторы одинаковы.
        assert not ((self.lookup>1)&(active>24)).any()
        assert len(self.vectors)==len(self.items)
        self.scores = table.scores.to_dict()

    def enrich(self, rows, n_old):
        i = self.items.get_indexer(rows.item_id)
        q = self.requests.get_indexer(rows.request_id)
        assert i.min()>=0 and q.min()>=0
        score = np.empty(len(rows),"float32")
        for start in range(0,len(rows),32768):
            s = slice(start,start+32768)
            score[s] = np.einsum("ij,ij->i",self.query[q[s]],self.vectors[i[s]])
        rows["transformer_score"] = score
        rows["transformer_unk"] = (self.lookup[i]==1).astype("uint8")
        rows["from_eight"] = np.arange(len(rows)) < n_old
        # Сравнение с исходными скорами поиска проверяет соответствие ID и векторов.
        found = rows.loc[rows.rank_transformer.notna()]
        expected = [self.scores[r][int(rank)-1] for r,rank in zip(found.request_id,found.rank_transformer)]
        np.testing.assert_allclose(found.transformer_score,expected,atol=2e-6)
        assert rows.transformer_score.notna().all()
        return rows


if __name__=="__main__":
    day = int(sys.argv[1])
    build(day, "--smoke" in sys.argv, extension=Transformer(day))
