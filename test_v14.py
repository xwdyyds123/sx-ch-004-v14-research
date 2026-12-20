"""Check the latest completed V14 A review against its input and independent statistics."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from market import DAYS, PX, SCORE
from task7_analysis import resampled_annual_mean
from v1_baselines import schedules
from v2.kernel import simulator
from v2.selection import states
from v3.study import primary_market
from v6.policy import reversal
from v14 import policy, review


class V14Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        manifests = sorted(Path("runs").glob("a-v14-five-*/hashes.json")) or \
            sorted(Path("runs").glob("a-v14-*/hashes.json"))
        if not manifests:
            raise unittest.SkipTest("run python -m v14.review first")
        cls.out = Path(os.environ.get("V14_RUN", manifests[-1].parent))
        cls.nav = pd.read_csv(cls.out/"curves.csv.gz", index_col=0, parse_dates=True)

    def test_inputs_and_outputs(self):
        for manifest in (self.out/"hashes.json", self.out/"history"/"hashes.json"):
            for file, expected in json.loads(manifest.read_text()).items():
                self.assertEqual(review.digest(file), expected, file)
        config = json.loads((self.out/"config.json").read_text())
        self.assertEqual(config["priority"], "V14")
        self.assertEqual(config["exit_sessions"], 5)
        self.assertEqual(config["exit_rule"], "last_five_sessions")
        for name in ["main.csv.gz", "scenarios.csv", "curves.csv.gz", "paired.csv"]:
            self.assertIn((self.out/name).as_posix(), json.loads((self.out/"hashes.json").read_text()))
        self.assertEqual(review.digest(policy.__file__), config["policy_sha256"])
        self.assertTrue(self.nav.index.equals(DAYS[SCORE-1:]))
        if (self.out/"archive_errors.csv").exists():
            self.assertLess(pd.read_csv(self.out/"archive_errors.csv", index_col=0).max().max(), 1e-6)

    def test_switch_off_state_restores_original_targets(self):
        m = primary_market()
        run = simulator(m)
        pool, other = schedules(m)
        signal = reversal(m)
        original = policy.select(run, pool, signal)["joint"]
        with TemporaryDirectory() as tmp, patch.object(review, "state_adjust", lambda t, f, s: t):
            restored = review.state_branch(m, run, pool, signal, Path(tmp))
        np.testing.assert_array_equal(restored, original)
        self.assertFalse(self.nav.joint.equals(self.nav.with_state))
        cut = SCORE+700
        before = states(m)
        m.bars[cut:, m.ids.index("SPY"), PX] *= 10
        np.testing.assert_array_equal(states(m)[:cut+1], before[:cut+1])

    def test_three_distinct_controls_and_direction(self):
        tests = pd.read_csv(self.out/"paired.csv")
        main = tests.query("block == 20 and seed == 20260917").set_index("control")
        controls = ["no_selection", "no_adaptive", "no_confirm"]
        self.assertEqual(set(main.holm.dropna().index), set(controls))
        r = self.nav.pct_change().iloc[1:]
        for c in controls+["add_state", "bstar"]:
            d = r.with_state-r.joint if c == "add_state" else r.joint-r[c]
            self.assertGreater(d.std(), 0.)
            dist = resampled_annual_mean(d, 20, draws=10000, seed=20260917)
            self.assertAlmostEqual(main.loc[c, "lower"], np.percentile(dist, 5), places=10)
            self.assertAlmostEqual(main.loc[c, "p"], (1+(dist >= 730*d.mean()).sum())/10001)
        ordered = main.loc[controls].sort_values("p")
        np.testing.assert_allclose(ordered.holm, np.minimum(1, np.maximum.accumulate(ordered.p*[3, 2, 1])))
        self.assertEqual(len(tests), 6*3*7)

    def test_scenario_baselines_and_timing(self):
        t = pd.read_csv(self.out/"scenarios.csv").set_index("name")
        panel = pd.read_csv(self.out/"all_curves.csv.gz", header=[0, 1], index_col=0)
        b = pd.read_csv(self.out/"bstar_monthly.csv.gz")
        self.assertEqual(b.scenario.nunique(), 33)
        self.assertTrue((b.groupby("scenario").month.nunique() == 36).all())
        self.assertTrue((b.train_start < b.validation_start).all() and (b.validation_start < b.month).all())
        self.assertTrue((t.max_nav_diff < .01).all() and (t.max_ledger_diff < .01).all())
        self.assertTrue((t.event_mdd >= t.mdd-1e-10).all())
        self.assertEqual(t.neighbour_pass.count(), 28)
        for name in ("equal=0.32", "equal=0.48"):
            self.assertFalse(panel[name].joint.equals(panel["main"].joint))
        for name, _, _ in review.jobs():
            r = panel[name].pct_change().iloc[1:]
            sr = r.mean()/r.std()*np.sqrt(365)
            self.assertAlmostEqual(t.loc[name, "delta_sr"], sr.joint-sr.bstar)
            self.assertTrue((panel[name].no_trade == panel[name].no_trade.iloc[0]).all())
        np.testing.assert_allclose(panel["months=1"].joint, self.nav.no_confirm)
        val = pd.read_csv(self.out/"validation.csv.gz", index_col=0, parse_dates=True)
        self.assertTrue((val.index < pd.to_datetime(val.month)).all())
        self.assertEqual(val.month.nunique(), 36)
