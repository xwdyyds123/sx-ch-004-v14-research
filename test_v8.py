import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from v6.verify import check_files

RUN = next((d for d in sorted(Path("runs").glob("v8-*"), reverse=True)
            if (d/"study"/"metrics.csv").exists() and (d/"randomized"/"summary.csv").exists()),
           Path("runs/v8-20261216T161859Z-1b53fe98"))
PRIMARY = ["cash_slice", "no_selection", "equal_alloc"]


class V8Checks(unittest.TestCase):
    def test_ledger_and_hashes(self):
        events = [json.loads(line) for line in (RUN / "ledger.jsonl").read_text().splitlines()
                  if line.strip()]
        done = {e["step"] for e in events if e.get("status") == "completed"}
        self.assertEqual(done, {"study", "stress", "randomized"})
        check_files(RUN, ("study", "stress", "randomized"))

    def test_terminal_exit_and_capacity(self):
        rows = pd.read_csv(RUN / "stress" / "scenarios.csv").set_index("name")
        for name in ("joint", "30000", "100000", "cost2", "delay", "old_etf", "new_etf"):
            self.assertAlmostEqual(float(rows.loc[name, "residual"]), 0.0, delta=1e-10)
        self.assertGreater(float(rows.loc["100000", "final"]), 100000.0)
        self.assertGreater(float(rows.loc["100000", "delta"]), 0.0)
        self.assertLessEqual(float(rows.loc["100000", "event_mdd"]), 0.08)
        self.assertGreater(float(rows.loc["30000", "delta"]), 0.0)
        params = rows.loc[rows.index.str.contains("=")]
        self.assertEqual(len(params), 26)
        self.assertTrue((params["delta"] > 0).all())
        self.assertTrue((params["final"] > 10000.0).all())

    def test_registered_ablations(self):
        table = pd.read_csv(RUN / "study" / "paired.csv")
        for seed in range(20260917, 20260923):
            block = table[(table.seed == seed) & (table.block == 20)].set_index("control")
            mech = block.loc[PRIMARY]
            np.testing.assert_array_equal((mech.holm <= 0.05) & (mech.lower > 0), mech.passed)
            self.assertTrue(bool(block.loc["cash_slice", "passed"]))
            self.assertLessEqual(block.loc["cash_slice", "holm"], 0.05)
            self.assertGreater(block.loc["bstar", "lower"], 0.0)
            self.assertTrue(np.isnan(block.loc["confirm", "holm"]))
        cash = table[table.control == "cash_slice"]
        self.assertEqual(len(cash), 18)
        self.assertTrue(((cash.holm <= 0.05) & (cash.lower > 0)).all())

    def test_main_metrics_and_random(self):
        t = pd.read_csv(RUN / "study" / "metrics.csv").set_index("name")
        self.assertAlmostEqual(float(t.loc["joint", "sharpe"]), 1.6603356096379263, delta=1e-6)
        self.assertAlmostEqual(float(t.loc["joint", "cagr"]), 0.0957, delta=5e-4)
        self.assertLessEqual(float(t.loc["joint", "event_mdd"]), 0.05)
        self.assertGreaterEqual(float(t.loc["joint", "concentration"]), 0.0)
        self.assertGreaterEqual(int(t.loc["joint", "profitable_assets"]), 3)
        rand = pd.read_csv(RUN / "randomized" / "summary.csv")
        self.assertEqual(len(rand), 6)
        self.assertTrue((rand["null_p"] <= 0.05).all())
        self.assertTrue((rand["p"] <= 0.05).all())
        self.assertTrue((rand["valid"] >= 200).all())


if __name__ == "__main__":
    unittest.main()
