import unittest

import numpy as np

from v4 import factors


class FactorTests(unittest.TestCase):
    def test_perp_probe_only_changes_crypto(self):
        parent = np.array([[.1, -.1, .22]])
        factor = np.array([[-.1, 0., 0.]])
        result = factors.combine(parent, factor, "perp")
        np.testing.assert_allclose(result, [[0., -.05, .22]])
        np.testing.assert_allclose(parent, [[.1, -.1, .22]])

    def test_etf_cash_control_removes_only_replaced_budget(self):
        parent = np.array([[.1, -.1, .25]])
        np.testing.assert_allclose(factors.combine(parent, np.zeros_like(parent), "etf"),
                                   [[.1, -.1, .20]])

    def test_migration_corrections_touch_only_pay_lags(self):
        from market import DIV, PAY
        from v3.data import reserve_market
        from v4.transfer import match_reserve
        m = reserve_market()
        raw = m.bars.copy()
        table = match_reserve(m)
        np.testing.assert_equal(np.delete(raw, PAY, 2), np.delete(m.bars, PAY, 2))
        self.assertEqual(len(table[table.amount > 0]), 131)
        self.assertTrue((table.groupby("asset").matched.sum() > 0).all())
        self.assertEqual(np.isfinite(m.bars[:, 2:, PAY]).sum(), table.matched.sum())
        self.assertTrue((m.bars[:, 2:, DIV][np.isfinite(m.bars[:, 2:, PAY])] > 0).all())

    def test_bootstrap_matches_direct_draws(self):
        import pandas as pd
        from market import DAYS, SCORE
        from task7_analysis import resampled_annual_mean
        series = pd.Series(np.random.default_rng(41).normal(size=len(DAYS)-SCORE),
                           index=DAYS[SCORE:])
        draws = resampled_annual_mean(series, 20, draws=20000, seed=20260917)
        lower, upper, p = factors.bootstrap([series.to_numpy()])[0]
        np.testing.assert_allclose([lower, upper], np.percentile(draws, [5, 95])/365, atol=1e-6)
        self.assertAlmostEqual(p, (1 + (draws >= 730*series.mean()).sum())/20001, places=5)

    def test_future_signal_does_not_change_decisions(self):
        import pandas as pd
        from market import DAYS, SCORE, Market
        m = Market.load()
        data = pd.DataFrame(np.random.default_rng(99).normal(size=(len(DAYS), 2)),
                            index=DAYS, columns=m.ids[:2])
        before = factors.daily_schedule(data, "perp", "TS", 5, m)
        cut = SCORE + 400
        data.iloc[cut:] += 1000
        after = factors.daily_schedule(data, "perp", "TS", 5, m)
        np.testing.assert_array_equal(before[:cut], after[:cut])
        self.assertFalse(np.array_equal(before[cut:], after[cut:]))
