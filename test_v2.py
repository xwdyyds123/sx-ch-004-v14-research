import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import v2.data as D
from market import DAYS, PRIMARY as ASSETS, SCORE, Market
from v2.kernel import simulator
from v2.selection import allocations, cap, research_targets, state_adjust, states


class V2DataChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = Market.load()

    def test_readiness_and_payment_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            m = D.load(out)
            readiness = json.loads((out / "readiness.json").read_text(encoding="utf8"))
            self.assertFalse(readiness["official_eligible"])
            self.assertEqual(readiness["early_closes"], 10)
            self.assertEqual(readiness["unresolved"], 25)
            self.assertIn("official F0 and independent review", readiness["missing"])
            payments = pd.read_csv(out / "payments.csv")
            self.assertEqual(payments.status.value_counts().to_dict(),
                             {"matched": 386, "existing": 48, "source_only": 24,
                              "amount_conflict": 1})
            self.assertEqual(len(payments), 459)
            crosscheck = pd.read_csv(out / "crosscheck.csv")
            self.assertEqual(len(crosscheck), 16302)
            self.assertEqual(crosscheck.asset.nunique(), 13)
            self.assertTrue(crosscheck.price_ok.sum() == 15291)

    def test_open_time_is_local_0930_not_close_minus_392(self):
        data = D.clock_inputs(self.m)["etf"]
        execution = data[3]
        instant = pd.Timestamp("2024-11-29 00:15", tz="UTC")
        self.assertIn(instant, execution.index)
        self.assertEqual(execution.loc[instant],
                         pd.Timestamp("2024-11-29 14:30", tz="UTC"))
        self.assertTrue((execution > execution.index).all())


class V2KernelAndSelectionChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = Market.load()

    def test_zero_target_wealth_conserved(self):
        m = self.m.subset(ASSETS)
        run = simulator(m)
        target = np.zeros((len(DAYS), len(m.ids)))
        equity, turnover, exposure = run(target, start=SCORE, stop=SCORE + 5)
        self.assertEqual(len(equity), 6)
        self.assertEqual(equity[0], 10000.0)
        fx = self.m.fx
        expected = 8000.0 + 0.2 * 10000.0 / fx[SCORE - 1] * fx[SCORE:SCORE + 5]
        self.assertTrue(np.allclose(equity[1:], expected, atol=1e-8))
        self.assertEqual((turnover, exposure), (0.0, 0.0))
        with self.assertRaises(ValueError):
            run(np.zeros((1, 3)))

    def test_state_adjust_and_allocations(self):
        signal = np.full((3, 1), 8.0)
        state = np.array([[False, False], [False, True], [True, False]], dtype=bool)
        np.testing.assert_allclose(state_adjust(signal, "T", state)[:, 0], [4.0, 8.0, 3.0])
        np.testing.assert_allclose(state_adjust(signal, "R", state)[:, 0], [8.0, 4.0, 6.0])
        capped = cap(np.array([0.7, 0.2, 0.1]))
        self.assertAlmostEqual(float(capped.sum()), 1.0, delta=1e-12)
        self.assertLessEqual(float(capped.max()), 0.4 + 1e-12)
        rng = np.random.default_rng(7)
        r = rng.normal(0.0, 0.01, size=(4, 240))
        exposure = np.abs(rng.normal(0.3, 0.05, size=(4, 240)))
        table = allocations(r, exposure)
        self.assertEqual(set(table), set("ABCDE"))
        for weights in table.values():
            self.assertEqual(weights.shape, (4,))
            self.assertTrue((weights >= 0).all())
            self.assertAlmostEqual(float(weights.sum()), 1.0, delta=1e-12)

    def test_research_targets_shapes(self):
        plans = research_targets(self.m)
        self.assertEqual(len(plans), 12)
        self.assertEqual(set(plans), {f"{family}{j:02d}" for family in "BFPD"
                                      for j in (1, 2, 3)})
        for name, weights in plans.items():
            self.assertEqual(weights.shape, (len(DAYS), len(self.m.ids)), name)
            self.assertTrue(np.isfinite(weights).all(), name)
            self.assertTrue(np.abs(weights).sum() > 0, name)
            if name.startswith("F"):
                self.assertTrue((weights[:, 2:] == 0).all(), name)
            if name.startswith("B"):
                self.assertTrue((weights[:, 2:] >= 0).all(), name)


class V2RunArtifactsChecks(unittest.TestCase):
    def test_ledgers_and_output_hashes(self):
        ledgers = sorted(Path("runs").glob("v2-*/ledger.jsonl"))
        self.assertEqual(len(ledgers), 4)
        steps = set()
        for ledger in ledgers:
            events = [json.loads(line) for line in
                      ledger.read_text(encoding="utf8").splitlines() if line.strip()]
            done = [event for event in events if event.get("status") == "completed"]
            self.assertTrue(done, ledger)
            for event in done:
                steps.add(event["step"])
                outdir = ledger.parent / event["step"]
                for name, digest in event["outputs"].items():
                    blob = (outdir / name).read_bytes()
                    self.assertEqual(hashlib.sha256(blob).hexdigest(), digest,
                                     (str(ledger), name))
        self.assertEqual(steps, {"study", "randomized", "factors", "robustness"})

    def test_frozen_output_shapes(self):
        root = Path("runs")
        study = next(root.glob("v2-*/study"))
        summary = pd.read_csv(study / "summary.csv").set_index("name")
        self.assertIn("A_state", summary.index)
        self.assertAlmostEqual(float(summary.loc["A_state", "sharpe"]), 0.8372, delta=5e-4)
        selections = pd.read_csv(study / "selections.csv")
        self.assertEqual(len(selections), 49)
        self.assertEqual(int((selections["month"] >= "2023-12").sum()), 36)
        rand = pd.read_csv(next(root.glob("v2-*/randomized")).__str__() + "/summary.csv")
        self.assertEqual(len(rand), 6)
        self.assertTrue((rand["valid"] >= 200).all())
        factors = pd.read_csv(next(root.glob("v2-*/factors")) / "diagnostics.csv")
        self.assertEqual(len(factors), 712)
        self.assertEqual(factors["factor"].nunique(), 104)


if __name__ == "__main__":
    unittest.main()
