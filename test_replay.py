import math
import unittest

import numpy as np
import pandas as pd

from accounts import commission_fee, perp_tick, tick_price
from market import (BTC_TICK, CAT, CLOSE, DAYS, DIV, OK, OPEN, QUOTE, SESSION, SETTLE, VOLUME,
                    Market)
from replay import K0, Portfolio, run
from accounts import PERP_LOT


class ReplayChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = Market.load()
        cls.start = DAYS.get_loc("2023-12-01")
        cls.stop = cls.start + 70

    def test_initial_split_conversion_and_reserve(self):
        m = self.m
        pf = Portfolio(m, K0, start_row=self.start)
        self.assertEqual(pf.etf.cash, 0.80 * K0)
        fx0 = float(m.fx[self.start - 1])
        self.assertAlmostEqual(pf.perp.cash, 0.20 * K0 / fx0, delta=1e-9)
        self.assertEqual(pf.reserve, 0.10 * K0)
        self.assertAlmostEqual(pf.initial_fx, fx0)
        stressed = Portfolio(m, K0, start_row=self.start, fx_cost_bp=10.0)
        self.assertAlmostEqual(stressed.perp.cash, 0.20 * K0 * 0.999 / fx0, delta=1e-9)

    def test_two_account_equity_independent_recalc(self):
        m, start, stop = self.m, self.start, self.stop
        spy = m.ids.index("SPY")

        def planner(day, pf):
            if day == start:
                return [("SPY", "buy", 10)], [("BTCUSDT", "buy", 0.02)]
            return None

        result = run(m, start, stop, planner)
        self.assertEqual(len(result.equity), stop - start)
        self.assertEqual(result.equity.index[0], DAYS[start])
        self.assertEqual(result.equity.index[-1], DAYS[stop - 1])
        self.assertTrue(np.isfinite(result.equity).all())
        self.assertTrue(np.isfinite(result.fills[0]["filled"]))
        self.assertEqual([(f["book"], f["asset"], f["status"]) for f in result.fills],
                         [("etf", "SPY", "filled"), ("perp", "BTCUSDT", "filled")])
        self.assertEqual(result.portfolio.etf.shares[result.portfolio.etf.symbols.index("SPY")], 10)
        self.assertAlmostEqual(result.portfolio.perp.qty[0], 0.02, delta=1e-12)

        # Independent recomputation from Market rows only.
        open0 = float(m.bars[start, spy, OPEN])
        etf_price = tick_price(open0, "buy")
        etf_value = 10 * etf_price
        etf_comm = commission_fee(10, etf_value)
        etf_cat = 10 * float(m.calendar[start, CAT])
        etf_cash = 0.80 * K0 - etf_value - etf_comm - etf_cat
        ex_rows = [r for r in range(start, stop) if m.bars[r, spy, DIV] > 0]
        div_net = sum(10 * float(m.bars[r, spy, DIV]) for r in ex_rows)
        last_close = np.nan
        closes = {}
        for r in range(start, stop):
            if m.bars[r, spy, OK] == 1:
                last_close = float(m.bars[r, spy, CLOSE])
            closes[r] = last_close

        usdt0 = 0.20 * K0 / float(m.fx[start - 1])
        btc_price = perp_tick(float(m.trades[start, 1, 0]), float(m.calendar[start, BTC_TICK]),
                              "buy")
        fee0 = 0.02 * btc_price * 5e-4
        perp_cash = usdt0 - fee0
        for r in range(start, stop):
            qty_prev = 0.0 if r == start else 0.02
            if qty_prev:
                perp_cash -= qty_prev * float(m.marks[r - 1, 95, 0]) * float(m.funding[r, 0, 0])
            if r >= start:
                for slot in (32, 64):
                    perp_cash -= 0.02 * float(m.marks[r, slot - 1, 0]) * float(m.funding[r, slot, 0])
            accrued = div_net if (ex_rows and r >= ex_rows[0]) else 0.0
            etf_eq = etf_cash + 10 * closes[r] + accrued
            perp_eq = (perp_cash + 0.02 * (float(m.marks[r, 95, 0]) - btc_price)) * float(m.fx[r])
            expected = etf_eq + perp_eq
            self.assertAlmostEqual(result.equity.loc[DAYS[r]], expected, delta=1e-6)

        with_initial = result.equity_with_initial()
        self.assertEqual(with_initial.index[0], DAYS[start - 1])
        self.assertEqual(with_initial.iloc[0], K0)
        self.assertEqual(len(with_initial), stop - start + 1)

    def test_no_trade_cash_marks_and_statement(self):
        m, start, stop = self.m, self.start, self.start + 10
        result = run(m, start, stop, None)
        usdt0 = 0.20 * K0 / float(m.fx[start - 1])
        for r in range(start, stop):
            expected = 0.80 * K0 + usdt0 * float(m.fx[r])
            self.assertAlmostEqual(result.equity.loc[DAYS[r]], expected, delta=1e-9)
        statement = result.portfolio.statement(stop - 1)
        self.assertAlmostEqual(statement["equity"], result.equity.iloc[-1], delta=1e-9)
        self.assertAlmostEqual(statement["etf"]["cash"], 0.80 * K0)
        self.assertAlmostEqual(statement["perp"]["equity_usdt"], usdt0)

    def test_weekend_order_rejected_and_deterministic(self):
        m = self.m
        start, stop = self.start, self.start + 5

        def planner(day, pf):
            if day == start + 1:  # Saturday 2023-12-02
                return [("SPY", "buy", 1)], []
            return None

        result = run(m, start, stop, planner)
        self.assertEqual(len(result.fills), 1)
        self.assertEqual((result.fills[0]["status"], result.fills[0]["reason"]),
                         ("rejected", "no_session_or_bar"))
        again = run(m, start, stop, planner)
        self.assertTrue(np.array_equal(result.equity.to_numpy(), again.equity.to_numpy()))

    def test_close_all_flat(self):
        m, start = self.m, self.start

        def planner(day, pf):
            if day == start:
                return [("SPY", "buy", 10)], [("BTCUSDT", "buy", 0.02)]
            return None

        pf = Portfolio(m, K0, start_row=start)
        pf.begin_day(start)
        pf.submit(start, *planner(start, pf))
        pf.end_day(start)
        close_day = None
        for day in range(start + 1, start + 6):
            pf.begin_day(day)
            if int(m.calendar[day, SESSION]) == 1 and close_day is None:
                close_day = day
                records = pf.close_all(day)
                break
            pf.end_day(day)
        self.assertIsNotNone(close_day)
        self.assertEqual({r["status"] for r in records}, {"filled"})
        self.assertTrue((pf.etf.shares == 0).all())
        self.assertTrue((pf.perp.qty == 0).all())
        self.assertGreater(pf.etf.fees["commission"] + pf.perp.fees, 0)
        equity = pf.end_day(close_day)
        self.assertTrue(np.isfinite(equity))


if __name__ == "__main__":
    unittest.main()
