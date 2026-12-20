import gzip
import hashlib
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import v3.data as D
from market import CLOSE, DIV, HIGH, LOW, OK, OPEN, PX, SPLIT, Market
from metrics import summary as metric_summary


class V3DataChecks(unittest.TestCase):
    def test_archive_manifest_hashes(self):
        rows = D.archive_manifest()
        self.assertEqual([r["symbol"] for r in rows], list(D.RESERVE_V3))
        for row in rows:
            gz = D.V3_RAW / f"{row['symbol']}-daily.json.gz"
            digest = hashlib.sha256(gzip.decompress(gz.read_bytes())).hexdigest()
            self.assertEqual(digest, row["sha256"])
            self.assertTrue(row["url"].startswith(
                "https://query1.finance.yahoo.com/v8/finance/chart/"))

    def test_reserve_market_invariants(self):
        m = D.reserve_market()
        base = Market.load()
        self.assertEqual(m.ids, ("BTCUSDT", "ETHUSDT") + D.RESERVE_V3)
        self.assertEqual(list(m.kind), [1, 2, 0, 0, 0, 0, 0])
        self.assertEqual(list(m.equity),
                         [False, False, False, True, True, True, False])
        self.assertTrue(np.array_equal(m.bars[:, :2, :], base.bars[:, :2, :],
                                       equal_nan=True))
        self.assertTrue(np.array_equal(m.marks, base.marks))
        self.assertTrue(np.array_equal(m.fx, base.fx))
        self.assertTrue(np.array_equal(m.calendar, base.calendar))
        for j, symbol in enumerate(D.RESERVE_V3):
            bars = m.bars[:, 2 + j, :]
            valid = bars[:, OK] == 1
            self.assertEqual(int(valid.sum()), 1484)
            self.assertTrue(np.isfinite(bars[valid][:, [OPEN, HIGH, LOW, CLOSE, PX]]).all())
            self.assertTrue((bars[valid, CLOSE] > 0).all())
            self.assertTrue((bars[valid, HIGH] >= bars[valid][:, [OPEN, CLOSE]].max(axis=1)
                             - 1e-9).all())
            self.assertTrue((bars[valid, LOW] <= bars[valid][:, [OPEN, CLOSE]].min(axis=1)
                             + 1e-9).all())
            self.assertTrue(np.isfinite(bars[valid, DIV]).all())
            self.assertTrue(np.isfinite(bars[valid, SPLIT]).all())


class V3ResultChecks(unittest.TestCase):
    def test_migration_outputs(self):
        path = Path("v3-results/migration.json")
        if not path.exists():
            self.skipTest("migration output not present")
        data = json.loads(path.read_text(encoding="utf8"))
        self.assertEqual(tuple(data["reserve"]), D.RESERVE_V3)
        curve = pd.read_csv("v3-results/migration_curve.csv", index_col=0, parse_dates=True)
        self.assertEqual(len(curve), 366)
        self.assertEqual(str(curve.index[0].date()), "2025-11-30")
        self.assertEqual(str(curve.index[-1].date()), "2026-11-30")
        eq = curve.iloc[:, 0].to_numpy(float)
        self.assertAlmostEqual(data["stats"]["net_return"], eq[-1] / eq[0] - 1.0, delta=1e-6)
        self.assertAlmostEqual(data["stats"]["mdd"],
                               float(np.max(1 - eq / np.maximum.accumulate(eq))),
                               delta=1e-6)

    def test_study_outputs_consistent(self):
        summary = json.loads(Path("v3-results/summary.json").read_text(encoding="utf8"))
        curves = pd.read_csv("v3-results/curves.csv.gz", index_col=0, parse_dates=True)
        self.assertIn("v3_main", curves.columns)
        recomputed = metric_summary(curves["v3_main"])
        for key in ("sharpe", "cagr", "mdd", "calmar", "positive_ratio",
                    "positive_concentration"):
            self.assertAlmostEqual(summary["stats"][key], recomputed[key], delta=1e-6,
                                   msg=key)
        self.assertEqual(len(summary["stress"]), 24)
        self.assertTrue(all(row["cagr"] > 0 for row in summary["stress"]))
        self.assertTrue(any(row["label"] == "cost2" for row in summary["stress"]))
        self.assertEqual({row["block"] for row in summary["bootstrap"]},
                         {10, 20, 40})
        self.assertEqual(summary["dsr"]["T"], 1096)
        stress = pd.read_csv("v3-results/stress.csv")
        self.assertEqual(len(stress), 24)

    def test_randomized_outputs(self):
        path = Path("v3-results/randomized.csv")
        if not path.exists():
            self.skipTest("randomized output not present")
        table = pd.read_csv(path)
        self.assertEqual(len(table), 6)
        self.assertTrue((table["valid"] >= 200).all())
        self.assertTrue((table["count"] <= 10000).all())
        for _, row in table.iterrows():
            expected_p = (1 + row["null_ge"]) / 101.0
            self.assertAlmostEqual(row["null_p"], expected_p, delta=1e-6)
            self.assertAlmostEqual(row["control_p"], (1 + row["ge"]) / (1 + row["valid"]),
                                   delta=1e-6)
        null = pd.read_csv("v3-results/null.csv")
        self.assertEqual(len(null), 600)
        self.assertEqual(null["seed"].nunique(), 6)


if __name__ == "__main__":
    unittest.main()
