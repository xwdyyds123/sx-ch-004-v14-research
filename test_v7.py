import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from v6.verify import check_files

RUN = sorted(Path("runs").glob("v7-*"))[-1]
PRIMARY = ["cash_slice", "no_selection", "equal_alloc"]


class V7Checks(unittest.TestCase):
    def test_run_ledger_and_hashes(self):
        events = [json.loads(line) for line in (RUN / "ledger.jsonl").read_text().splitlines()
                  if line.strip()]
        done = {e["step"] for e in events if e.get("status") == "completed"}
        self.assertEqual(done, {"study", "stress", "randomized"})
        check_files(RUN, ("study", "stress", "randomized"))

    def test_registered_ablations(self):
        table = pd.read_csv(RUN / "study" / "paired.csv")
        for seed in range(20260917, 20260923):
            block = table[(table.seed == seed) & (table.block == 20)].set_index("control")
            mechanisms = block.loc[PRIMARY]
            np.testing.assert_array_equal(
                (mechanisms.holm <= 0.05) & (mechanisms.lower > 0), mechanisms.passed)
            self.assertTrue(mechanisms.passed.any())
            self.assertTrue(bool(block.loc["cash_slice", "passed"]))
            self.assertLessEqual(block.loc["cash_slice", "holm"], 0.05)
            self.assertGreater(block.loc["cash_slice", "lower"], 0)
            self.assertFalse(bool(block.loc["no_selection", "passed"]))
            self.assertFalse(bool(block.loc["equal_alloc", "passed"]))
            self.assertTrue(np.isnan(block.loc["confirm", "holm"]))
        cash = table[table.control == "cash_slice"]
        self.assertEqual(len(cash), 18)
        self.assertTrue(((cash.holm <= 0.05) & (cash.lower > 0)).all())
        confirm = table[(table.control == "confirm") & (table.block == 20)]
        self.assertTrue((confirm.p > 0.05 / 3).all())

    def test_main_equals_v6(self):
        v7 = pd.read_csv(RUN / "study" / "metrics.csv").set_index("name")
        v6_runs = [p.parent for p in Path("runs").glob("v6-*/study/metrics.csv")]
        if not v6_runs:
            self.skipTest("no V6 run")
        v6 = pd.read_csv(v6_runs[0] / "metrics.csv").set_index("name")
        for key in ("sharpe", "cagr", "event_mdd", "final"):
            self.assertAlmostEqual(v7.loc["joint", key], v6.loc["joint", key], delta=1e-9)
        self.assertEqual(v7.loc["joint", "residual"], 0.0)

    def test_randomized_replay(self):
        summary = pd.read_csv(RUN / "randomized" / "summary.csv")
        self.assertEqual(len(summary), 6)
        self.assertTrue((summary["null_ge"] == 0).all())
        self.assertTrue(np.allclose(summary["null_p"], 1 / 101, atol=1e-6))
        self.assertTrue((summary["valid"] >= 200).all())
        self.assertTrue((summary["p"] <= 0.05).all())


if __name__ == "__main__":
    unittest.main()
