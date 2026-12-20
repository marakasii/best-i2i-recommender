import unittest
from unittest.mock import patch

import pandas as pd

from inference import sequence_graph as sg


class SequenceGraphTests(unittest.TestCase):
    def test_transitions_require_two_buyers_and_same_group(self):
        # Два просмотра одного покупателя дают только один голос за переход.
        data = []
        for user in (1, 2):
            data.extend([(user, 3, 4, 10, -5, "view"), (user, 3, 4, 10, -4, "view"),
                         (user, 3, 5, 11, -3, "view"), (user, 3, 4, 12, -1, "first_text_message")])
        data.append((1, 3, 4, 13, -2, "view"))
        events = pd.DataFrame(data, columns=sg.PAIR + [sg.T, "event_type"])
        with patch.object(pd, "read_parquet", return_value=events) as read:
            counts, _, _ = sg.transitions(0)
        self.assertEqual(counts.to_dict(), {(10, 12): 2})
        self.assertIn((sg.T, "<", 0), read.call_args.kwargs["filters"])

    def test_recent_views_ignore_anchor_repeats_and_future(self):
        events = pd.DataFrame([(1, 3, 4, item, time, 1)
                               for item, time in [(9, -5), (10, -4), (10, -3), (12, -2), (13, 0)]],
                              columns=sg.PAIR + [sg.T, "kind"])
        queries = pd.DataFrame([(1, 3, 4, 12)], columns=sg.KEY + ["anchor_item_id"])
        self.assertEqual(sg.recent_views(events, queries, 0).iloc[0].tolist(), [10, 9])
