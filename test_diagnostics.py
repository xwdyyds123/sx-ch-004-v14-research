import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

import run_diagnostics as R
from factors import diagnostic_folds
from fetch_etf import CORE
from market import (CLOSE, DAYS, END_SLOT, HIGH, LOW, OPEN, PX, QUOTE, SESSION, TOTAL, Market)


class Diagnostics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = Market.load()
        cls.data = R.inputs(cls.m)

    def test_etf_clock_and_inputs(self):
        bars, available, price, execution, known = self.data["etf"]
        clock = bars["close"].index
        self.assertEqual(len(clock), 1254)
        self.assertEqual(list(price.columns), list(CORE))
        self.assertEqual(list(bars), ["open", "high", "low", "close", "turnover"])
        self.assertTrue((clock.hour == 0).all() and (clock.minute == 15).all())
        self.assertEqual(str(clock[0]), "2021-12-01 00:15:00+00:00")
        self.assertEqual(str(clock[-1]), "2026-11-30 00:15:00+00:00")
        self.assertTrue(clock.is_monotonic_increasing and clock.is_unique)
        # available before decision, execution after decision, known at/after execution.
        self.assertTrue((available <= clock).all() and available.notna().all())
        self.assertTrue((execution > clock).all())
        self.assertTrue((known >= execution).all())
        self.assertTrue(execution.is_monotonic_increasing and execution.is_unique)
        self.assertTrue((price > 0).all().all())
        # Row 100 (a session day) reads the previous session's bar and prices the same
        # day's adjusted open.
        row = 100
        day = clock[row].normalize()
        day_row = DAYS.get_loc(day)
        sessions = np.flatnonzero(self.m.calendar[:, SESSION] == 1)
        prev = sessions[sessions < day_row][-1]
        self.assertEqual(available.iloc[row], DAYS[prev] + pd.Timedelta(
            minutes=(int(self.m.calendar[prev, END_SLOT]) + 1) * 15))
        close_min = (int(self.m.calendar[day_row, END_SLOT]) + 1) * 15
        self.assertEqual(known.iloc[row], day + pd.Timedelta(minutes=close_min))
        self.assertEqual(execution.iloc[row], day + pd.Timedelta(minutes=close_min - 390))
        for j, symbol in enumerate(CORE):
            i = self.m.ids.index(symbol)
            b = self.m.bars[prev, i, :]
            self.assertAlmostEqual(bars["close"].iloc[row, j], b[PX], delta=1e-9)
            self.assertAlmostEqual(bars["open"].iloc[row, j], b[OPEN] * b[TOTAL], delta=1e-9)
            self.assertAlmostEqual(bars["high"].iloc[row, j], b[HIGH] * b[TOTAL], delta=1e-9)
            self.assertAlmostEqual(bars["low"].iloc[row, j], b[LOW] * b[TOTAL], delta=1e-9)
            self.assertAlmostEqual(bars["turnover"].iloc[row, j], b[QUOTE], delta=1e-3)
            now = self.m.bars[day_row, i, :]
            self.assertAlmostEqual(price.iloc[row, j], now[OPEN] * now[TOTAL], delta=1e-9)
        self.assertTrue(bars["close"].notna().all().all())

    def test_perp_clock_and_inputs(self):
        bars, available, price, execution, known = self.data["perp"]
        clock = bars["close"].index
        self.assertEqual(len(clock), 1826)
        self.assertEqual(list(price.columns), ["BTCUSDT", "ETHUSDT"])
        self.assertEqual(list(bars), ["open", "high", "low", "close", "turnover", "funding", "gap"])
        self.assertTrue((clock.hour == 0).all() and (clock.minute == 15).all())
        self.assertEqual(str(clock[0]), "2021-12-01 00:15:00+00:00")
        self.assertEqual(str(clock[-1]), "2026-11-30 00:15:00+00:00")
        self.assertTrue((available <= clock).all())
        self.assertTrue((execution == clock + pd.Timedelta(minutes=15)).all())
        self.assertTrue((known == execution).all())
        self.assertTrue((price > 0).all().all())
        row = 40
        day = clock[row].normalize()
        d = DAYS.get_loc(day)
        for j in range(2):
            prev = self.m.bars[d - 1, j, :]
            self.assertAlmostEqual(bars["close"].iloc[row, j], prev[PX], delta=1e-9)
            self.assertAlmostEqual(bars["open"].iloc[row, j], prev[OPEN], delta=1e-9)
            self.assertAlmostEqual(bars["turnover"].iloc[row, j], prev[QUOTE], delta=1e-3)
            rates = self.m.funding[d - 1, :, j]
            self.assertAlmostEqual(bars["funding"].iloc[row, j],
                                   rates[np.isfinite(rates)].sum(), delta=1e-12)
            self.assertAlmostEqual(bars["gap"].iloc[row, j],
                                   self.m.trades[d - 1, 95, j] / self.m.marks[d - 1, 95, j] - 1,
                                   delta=1e-12)
            self.assertEqual(price.iloc[row, j], self.m.trades[d, 1, j])
        for frame in bars.values():
            self.assertTrue(frame.notna().all().all())

    def test_month_folds_and_no_lookahead(self):
        bars, available, price, execution, known = self.data["etf"]
        first = diagnostic_folds("2024-01-01", "etf", bars, available, price, execution, known)
        self.assertEqual(len(first), 448)
        self.assertTrue((first.end_exclusive <= pd.Timestamp("2024-01-01", tz="UTC")).all())
        self.assertTrue((first.valid_units > 0).all())
        self.assertEqual(first.factor.nunique(), 28)
        # Changing inputs at/after the fold end must not change that month's diagnostics.
        cutoff = pd.Timestamp("2024-01-01", tz="UTC")
        later = price.index >= cutoff
        changed_price = price.copy()
        changed_price.loc[later] *= 10
        changed_bars = {k: v.copy() for k, v in bars.items()}
        for frame in changed_bars.values():
            frame.loc[later] *= 3
        changed_known = known.copy()
        changed_known.loc[later] += pd.Timedelta(days=1)
        again = diagnostic_folds("2024-01-01", "etf", changed_bars, available, changed_price,
                                 execution, changed_known)
        assert_frame_equal(first, again)
        perp = diagnostic_folds("2024-01-01", "perp", *self.data["perp"])
        self.assertEqual(len(perp), 384)
        self.assertEqual(perp.factor.nunique(), 24)
        self.assertTrue((perp.valid_units > 0).all())

    def test_saved_outputs(self):
        folds = pd.read_csv("factor-diagnostics.csv.gz")
        self.assertEqual(len(folds), 36 * 832)
        self.assertEqual(folds.scoring_month.nunique(), 36)
        counts = folds.groupby(["scoring_month", "market"]).size().unstack()
        self.assertTrue((counts["etf"] == 448).all() and (counts["perp"] == 384).all())
        self.assertEqual(sorted(folds.horizon.unique()), [1, 5, 10, 20])
        self.assertEqual(folds.factor.nunique(), 32)
        self.assertTrue(folds.rank_ic.notna().all())
        self.assertTrue(folds.groupby("scoring_month").size().eq(832).all())
        summary = pd.read_csv("factor-monthly-summary.csv.gz")
        self.assertEqual(len(summary), 36 * 208)
        self.assertTrue((summary.valid_folds == 4).all())
        self.assertEqual(summary.groupby("market").size().to_dict(), {"etf": 36 * 112,
                                                                     "perp": 36 * 96})
        overview = pd.read_csv("factor-overview.csv")
        self.assertEqual(len(overview), 208)
        self.assertTrue((overview.complete_months == 36).all())
        self.assertTrue(overview.mean_rank_ic.between(-1, 1).all())


if __name__ == "__main__":
    unittest.main()
