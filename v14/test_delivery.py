import os
from pathlib import Path
import unittest
import numpy as np
import pandas as pd


@unittest.skipUnless(os.getenv("V14_RUN"), "requires complete review")
class Delivery(unittest.TestCase):
    def test_orders(self):
        out = Path(os.environ["V14_RUN"])
        rows = pd.read_csv(out/"decisions.csv.gz")
        self.assertEqual(len(rows), 1096*8)
        self.assertFalse(rows.duplicated(["asset_id","decision_time"]).any())
        self.assertTrue((pd.to_datetime(rows.data_available_until)<=pd.to_datetime(rows.decision_time)).all())
        self.assertTrue(((rows.reason_code=="NO_TRADE")==(rows.order_qty==0)).all())
        self.assertTrue((rows.fill_qty.abs()<=rows.order_qty.abs()+1e-9).all())
        trace = pd.read_csv(out/"main.csv.gz")
        for name, group in rows.groupby("asset_id"):
            np.testing.assert_array_equal(group.fill_qty, trace["qty_"+name])
            np.testing.assert_array_equal(group.target_weight, trace["target_"+name])

    def test_trials(self):
        out = Path(os.environ["V14_RUN"])
        t = pd.read_csv(out/"trials.csv.gz")
        self.assertTrue(t.trial_id.is_unique)
        self.assertEqual(t.trial_id.str.startswith("fit/").sum(),720)
        self.assertEqual(t.trial_id.str.startswith("null/").sum(),600)
        summary = pd.read_csv(out/"randomized/summary.csv")
        self.assertEqual(summary.seed.nunique(),6)
        self.assertEqual(t.trial_id.str.startswith("controls/").sum(),summary.generated.sum())
        sr = pd.read_csv(out/"scenarios.csv").set_index("name").loc["main","sharpe"]
        np.testing.assert_allclose(summary.observed, sr, rtol=0, atol=1e-10)
