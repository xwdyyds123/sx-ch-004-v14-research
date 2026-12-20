import unittest
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from factors import (CATALOG, ROOT, calculate, correlations, diagnostic_folds,
                     labels, redundancy, research_plan, summarize, windows)


def sample(market):
    dates = pd.date_range("2021-12-01", "2024-01-01", freq="B" if market == "etf" else "D",
                          tz="UTC") + pd.Timedelta(minutes=15)
    random = np.random.default_rng(20260917)

    def noise():
        return pd.DataFrame(random.normal(size=(len(dates), n)), index=dates, columns=list("abcdef")[:n])

    n = 6 if market == "etf" else 2
    c = 100 * np.exp(noise().cumsum() * 0.01)
    o = c*(1+noise()*0.002)
    bars = dict(close=c, open=o, high=np.maximum(o,c)*(1+noise().abs()*0.003),
                low=np.minimum(o,c)*(1-noise().abs()*0.003),
                turnover=1000*np.exp(noise()))
    if market == "perp":
        bars.update(funding=noise()*0.0001, gap=noise()*0.001)
    available = dates.to_series() - pd.Timedelta(minutes=1)
    execution = dates.to_series() + pd.Timedelta(hours=15 if market == "etf" else 0.5)
    return bars, available, c*1.001, execution, execution+pd.Timedelta(minutes=1)


class FactorChecks(unittest.TestCase):
    def test_plan(self):
        plan = research_plan()
        assert_frame_equal(plan, pd.read_csv(ROOT / "factor-plan.csv"))
        self.assertEqual(len(CATALOG), 32)
        self.assertEqual(CATALOG.index.str[0].nunique(), 8)
        self.assertEqual(len(plan.drop_duplicates()), 208)
        self.assertEqual(plan.target.value_counts().to_dict(), {"return": 160, "risk": 48})
        self.assertEqual(set(plan[plan.market == "perp"]["mode"]), {"TS"})

    def test_prefix_and_rename(self):
        for market in ("etf", "perp"):
            bars, seen, *_ = sample(market)
            full = calculate(bars, market, seen)
            self.assertEqual(set(full), set(research_plan().query("market == @market").factor))
            prefix = {k: v.iloc[:250, ::-1].add_prefix("anon") for k, v in bars.items()}
            changed = calculate(prefix, market, seen.iloc[:250])
            for key, matrix in full.items():
                self.assertTrue(matrix.notna().any().all(), key)
                assert_frame_equal(changed[key], matrix.iloc[:250, ::-1].add_prefix("anon"),
                                   check_exact=False, atol=1e-9, obj=key)

    def test_invalid_times(self):
        bars, seen, price, execution, known = sample("perp")
        seen.iloc[5] = execution.iloc[5]
        with self.assertRaises(ValueError):
            calculate(bars, "perp", seen)
        with self.assertRaises(ValueError):
            labels(price, price.index.to_series(), known, 1, known.iloc[-1])

    def test_maturity_and_late_data(self):
        _, _, price, execution, known = sample("perp")
        cutoff = known.iloc[50]
        result = labels(price, execution, known, 5, cutoff)
        self.assertEqual(len(result["return"]), 30)
        self.assertAlmostEqual(result["return"].iloc[0, 0], price.iloc[5, 0] / price.iloc[0, 0] - 1)
        returns = price.iloc[:6, 0].pct_change().dropna()
        self.assertAlmostEqual(result["risk"].iloc[0, 0], np.sqrt((returns**2).mean()))
        known.iloc[1] = cutoff
        self.assertEqual(len(labels(price, execution, known, 1, cutoff)["return"]), 28)

    def test_ic_with_ties_and_missing(self):
        x = pd.DataFrame({"a": [1, 2, 2, 4]*10, "b": [1]*40})
        y = -x.copy()
        y.iloc[1, 0] = np.nan
        stats = correlations(x, y, "TS")
        self.assertEqual(stats.loc["a", "n"], 39)
        self.assertAlmostEqual(stats.loc["a", "rank_ic"], -1)
        self.assertTrue(pd.isna(stats.loc["b", "ic"]))
        self.assertTrue(correlations(x, y, "XS").rank_ic.isna().all())

    def test_midpoint_is_not_a_signal(self):
        bars, seen, *_ = sample("perp")
        bars["high"], bars["low"] = bars["close"] * 1.02, bars["close"] * 0.98
        signal = calculate(bars, "perp", seen)["R04"]
        self.assertTrue((signal == 0).all().all())
        self.assertTrue(correlations(signal, bars["close"], "TS").rank_ic.isna().all())

    def test_zero_and_peer_exclusion(self):
        bars, seen, *_ = sample("etf")
        bars["turnover"].iloc[-1, 0] = 0
        got = calculate(bars, "etf", seen)
        self.assertTrue(pd.isna(got["L02"].iloc[-1, 0]))
        self.assertAlmostEqual(got["A04"].iloc[-1, 0],
                               bars["close"].pct_change().iloc[-1, 1:].mean())
        self.assertAlmostEqual(got["M01"].iloc[-1, 0],
                               bars["close"].iloc[-1, 0]/bars["close"].iloc[-21, 0]-1)

    def test_no_compressed_horizon(self):
        bars, seen, prices, times, known = sample("perp")
        with self.assertRaises(ValueError):
            diagnostic_folds("2023-12", "perp", bars, seen, prices.iloc[1:], times, known)

    def test_redundancy(self):
        _, _, p, *_ = sample("etf")
        scores = redundancy({"a": p, "inverted": -p, "flat": p*0})
        self.assertAlmostEqual(scores.loc["a", "inverted"], 1.0)
        self.assertTrue(pd.isna(scores.loc["a", "flat"]))

    def test_monthly_folds(self):
        for month in pd.date_range("2023-12-01", periods=36, freq="MS"):
            folds = list(windows(str(month.date())))
            self.assertEqual(len(folds), 4)
            self.assertEqual(folds[0][0], month.tz_localize("UTC") - pd.DateOffset(months=24))
            self.assertEqual(folds[-1][-1], month.tz_localize("UTC"))
        for market, count in (("etf", 112), ("perp", 96)):
            args = sample(market)
            args[1].iloc[-1] = pd.NaT  # Outside this training window.
            result = diagnostic_folds("2023-12", market, *args)
            self.assertEqual(len(result), count*4)
            self.assertTrue((result.valid_units > 0).all())
            self.assertTrue((result.end_exclusive <= pd.Timestamp("2023-12-01", tz="UTC")).all())
            self.assertEqual(len(summarize(result)), count)
            with self.assertRaises(ValueError):
                summarize(pd.concat([result, result]))
