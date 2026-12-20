import unittest
from dataclasses import replace

import numpy as np
import pandas as pd

import strategies as S
from market import DAYS, PX, Market
from strategies import MAIN, MAIN_ETF


class StrategyChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = Market.load()
        cls.book = S.StrategyBook(cls.m)

    def test_config_registry(self):
        self.assertEqual(len(S.CONFIG_IDS), 20)
        self.assertEqual(len(set(S.CONFIG_IDS)), 20)
        self.assertEqual(S.config_spec("T01"), ("T", 1))
        self.assertEqual(S.config_spec("T05"), ("T", 12))
        self.assertEqual(S.config_spec("R03"), ("R", 7))
        self.assertEqual(S.config_spec("X03"), ("X", 3))
        self.assertEqual(S.config_spec("C05"), ("C", 5))
        self.assertEqual(set(S.FAMILY_CONFIGS), set("TRXC"))

    def test_no_lookahead_future_rows_ignored(self):
        d = DAYS.get_loc("2024-06-03")
        bars = self.m.bars.copy()
        bars[d + 1:, :, PX] *= 10.0
        altered = replace(self.m, bars=bars)
        other = S.StrategyBook(altered)
        for name in S.ALL_NAMES:
            self.assertEqual(self.book.targets(name, d), other.targets(name, d), name)

    def test_t_family_signs_gross_and_risk_normalisation(self):
        d = DAYS.get_loc("2024-03-15")
        book = self.book
        weights = book.targets("T01", d)
        bucket = book._month(d)
        expected = {}
        for symbol in MAIN:
            ret = book.monthly_return(bucket, symbol, 1)
            if not np.isfinite(ret) or ret == 0:
                continue
            sign = 1 if ret > 0 else -1
            if book.market.kind[book.ids.index(symbol)] == 0 and sign < 0:
                continue
            expected[symbol] = sign
        self.assertEqual(set(weights), set(expected))
        for symbol, sign in expected.items():
            self.assertEqual(np.sign(weights[symbol]), sign)
        self.assertAlmostEqual(sum(abs(v) for v in weights.values()),
                               len(weights) / 8, delta=1e-12)
        vol = book.vol60().iloc[d]
        risk = [abs(weights[s]) * float(vol[s]) for s in weights]
        self.assertLess(max(risk) - min(risk), 1e-9 * max(risk))

    def test_rsi_and_r_family(self):
        up = pd.Series(np.arange(1.0, 12.0))
        rsi = S.wilder_rsi(up, 2)
        self.assertTrue(rsi.iloc[:2].isna().all())
        self.assertTrue((rsi.iloc[2:] == 100.0).all())
        down = pd.Series(np.arange(12.0, 1.0, -1.0))
        self.assertTrue((S.wilder_rsi(down, 2).iloc[2:] == 0.0).all())
        flat = pd.Series(np.ones(8))
        self.assertTrue((S.wilder_rsi(flat, 2).iloc[2:] == 50.0).all())

        saw_short = False
        for d in range(DAYS.get_loc("2022-01-03"),
                       DAYS.get_loc("2026-06-01"), 5):
            weights = self.book.targets("R05", d)
            for symbol, value in weights.items():
                prefix = abs(value)
                self.assertIn(symbol, MAIN)
                self.assertAlmostEqual(prefix, 0.125, delta=1e-12)
                if self.m.kind[self.book.ids.index(symbol)] == 0:
                    self.assertGreaterEqual(value, 0.0)
                elif value < 0:
                    saw_short = True
        self.assertTrue(saw_short)

    def test_x_ranking_and_c_calendar(self):
        d = DAYS.get_loc("2023-12-01")
        book = self.book
        bucket = book._month(d)
        ranked = sorted(((book.monthly_return(bucket, s, 3), book.ids.index(s), s)
                         for s in MAIN_ETF if np.isfinite(book.monthly_return(bucket, s, 3))),
                        key=lambda item: (-item[0], item[1]))
        expected = {ranked[0][2]: 0.5, ranked[1][2]: 0.5}
        self.assertEqual(book.targets("X03", d), expected)

        active3 = book.active_turn(3)
        active1 = book.active_turn(1)
        nov30, dec1, dec4, dec5, dec6 = (DAYS.get_loc(x) for x in
                                         ("2023-11-30", "2023-12-01", "2023-12-04",
                                          "2023-12-05", "2023-12-06"))
        self.assertTrue(active3[nov30] and active3[dec1] and active3[dec4]
                        and active3[dec5] and not active3[dec6])
        self.assertTrue(active1[nov30] and active1[dec1] and not active1[dec4])
        self.assertEqual(book.targets("C01", nov30), {"SPY": 1.0})
        self.assertEqual(book.targets("C01", dec1), {"SPY": 1.0})
        self.assertEqual(book.targets("C01", dec4), {})
        self.assertEqual(book.targets("C03", DAYS.get_loc("2024-03-15")), {})

    def test_migration_universe_subset(self):
        mig = ("VNQ", "EFA", "HYG", "TLT", "SLV")
        book = S.StrategyBook(self.m, universe=mig)
        day = DAYS.get_loc("2024-03-15")
        for name in ("T01", "R01", "X03", "C01"):
            weights = book.targets(name, day)
            self.assertTrue(set(weights).issubset(set(mig)), name)
        self.assertTrue(any(book.targets("T05", d) for d in range(1500, 1530)))
        self.assertTrue(any(book.targets("X03", d) for d in range(1500, 1530)))
        with self.assertRaises(ValueError):
            S.StrategyBook(self.m, universe=("NOT_AN_ASSET",))

    def test_originals_and_family_equal(self):
        d = DAYS.get_loc("2024-03-15")
        book = self.book
        bucket = book._month(d)
        ret12 = book.monthly_return(bucket, "SPY", 12)
        vol = float(book.ewma_vol().iloc[d]["SPY"])
        expected_spy = (1 if ret12 > 0 else -1) * (0.40 / vol) / 8
        self.assertAlmostEqual(book.targets("original_T", d)["SPY"], expected_spy, delta=1e-9)
        original_r = book.targets("original_R", d)
        self.assertTrue(all(v > 0 for v in original_r.values()))
        self.assertTrue(all(abs(v - 0.125) < 1e-12 for v in original_r.values()))
        etfs = [s for s in book.ids if book.market.kind[book.ids.index(s)] == 0]
        ranked = sorted(((book.monthly_return(bucket, s, 3), book.ids.index(s), s)
                         for s in etfs if np.isfinite(book.monthly_return(bucket, s, 3))),
                        key=lambda item: (-item[0], item[1]))
        self.assertEqual(book.targets("original_X", d),
                         {ranked[0][2]: 0.5, ranked[1][2]: 0.5})
        self.assertEqual(book.targets("original_C", DAYS.get_loc("2023-11-30")),
                         {s: 0.2 for s in ("SPY", "VNQ", "EEM", "EFA", "XLE")})
        originals = {name: book.targets(name, d) for name in S.ORIGINAL_IDS}
        merged = {}
        for weights in originals.values():
            for symbol, value in weights.items():
                merged[symbol] = merged.get(symbol, 0.0) + value / 4
        expected_family = {s: v for s, v in merged.items() if v != 0}
        got = book.targets("family_equal", d)
        self.assertEqual(set(got), set(expected_family))
        for symbol in got:
            self.assertAlmostEqual(got[symbol], expected_family[symbol], delta=1e-12)


if __name__ == "__main__":
    unittest.main()
