import unittest

import numpy as np
import pandas as pd

import metrics
from accounts import EtfAccount, commission_fee, tick_price
from market import (CAT, CLOSE, DAYS, DIV, OPEN, PAY, SEC, SETTLE, TAF, TAF_CAP, VOLUME, Market)


class HelperChecks(unittest.TestCase):
    def test_tick_price(self):
        self.assertEqual(tick_price(45.91999816894531, "buy"), 45.92)
        self.assertEqual(tick_price(45.91999816894531, "sell"), 45.91)
        self.assertEqual(tick_price(45.92, "buy"), 45.92)
        self.assertEqual(tick_price(45.92, "sell"), 45.92)
        self.assertEqual(tick_price(510.2099914550781, "buy"), 510.21)
        self.assertEqual(tick_price(510.2099914550781, "sell"), 510.20)
        with self.assertRaises(ValueError):
            tick_price(0.5, "buy")

    def test_commission_fee(self):
        self.assertEqual(commission_fee(100, 4500.0), 1.0)
        self.assertEqual(commission_fee(1000, 45000.0), 5.0)
        self.assertAlmostEqual(commission_fee(5000, 225000.0), 25.0)
        self.assertEqual(commission_fee(4, 100.0), 1.0)
        self.assertEqual(commission_fee(100, 4500.0, double_friction=True), 2.0)
        self.assertEqual(commission_fee(1000, 45000.0, double_friction=True), 10.0)
        self.assertEqual(commission_fee(4, 100.0, double_friction=True), 2.0)


class AccountChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = Market.load()
        cls.bars = cls.m.bars
        cls.cal = cls.m.calendar

    def row(self, day):
        return DAYS.get_loc(day)

    def test_buy_sell_ledger_and_settlement(self):
        m = self.m
        spy = m.ids.index("SPY")
        d0, d1 = self.row("2023-12-01"), self.row("2023-12-04")
        account = EtfAccount(m, 10_000.0)
        account.begin_day(d0)
        buy = account.fill(d0, "SPY", "buy", 10)
        self.assertEqual((buy["status"], buy["filled"], buy["price"]), ("filled", 10, 455.77))
        self.assertEqual(buy["value"], 4557.70)
        self.assertEqual(buy["commission"], 1.0)
        self.assertEqual(buy["cat"], 10 * self.cal[d0, CAT])
        self.assertEqual(account.shares[account.symbols.index("SPY")], 10)
        self.assertAlmostEqual(account.cash, 10_000 - 4557.70 - 1.0 - buy["cat"])
        equity = account.end_day(d0)
        self.assertAlmostEqual(equity, account.cash + 10 * self.bars[d0, spy, CLOSE])

        account.begin_day(d1)
        cash_before = account.cash
        sell = account.fill(d1, "SPY", "sell", 4)
        self.assertEqual((sell["status"], sell["filled"], sell["price"]), ("filled", 4, 455.60))
        value = 4 * 455.60
        self.assertAlmostEqual(sell["value"], value)
        self.assertEqual(sell["commission"], 1.0)
        self.assertAlmostEqual(sell["sec"], value * self.cal[d1, SEC])
        self.assertAlmostEqual(sell["taf"], min(4 * self.cal[d1, TAF], self.cal[d1, TAF_CAP]))
        self.assertAlmostEqual(sell["cat"], 4 * self.cal[d1, CAT])
        proceeds = value - sell["commission"] - sell["sec"] - sell["taf"] - sell["cat"]
        settle_row = int(round(self.cal[d1, SETTLE]))
        self.assertEqual(settle_row - d1, 2)  # T+2 in December 2023
        self.assertEqual(account.receivable, {settle_row: proceeds})
        self.assertEqual(account.cash, cash_before)  # not spendable until settlement
        self.assertEqual(account.shares[account.symbols.index("SPY")], 6)
        for row in range(d1 + 1, settle_row):
            account.begin_day(row)
            self.assertEqual(account.cash, cash_before)
        account.begin_day(settle_row)
        self.assertEqual(account.receivable, {})
        self.assertAlmostEqual(account.cash, cash_before + proceeds)

    def test_rejections_and_participation_cap(self):
        m = self.m
        spy = m.ids.index("SPY")
        d0 = self.row("2023-12-01")
        saturday = self.row("2023-12-02")
        closed = EtfAccount(m, 10_000.0)
        closed.begin_day(saturday)
        rejected = closed.fill(saturday, "SPY", "sell", 1)
        self.assertEqual((rejected["status"], rejected["reason"]), ("rejected", "no_session_or_bar"))

        poor = EtfAccount(m, 100.0)
        poor.begin_day(d0)
        rejected = poor.fill(d0, "SPY", "buy", 1)
        self.assertEqual(rejected["reason"], "insufficient_cash")
        self.assertEqual(poor.cash, 100.0)
        self.assertEqual(poor.shares[0], 0)

        rich = EtfAccount(m, 1e9)
        rich.begin_day(d0)
        capacity = int(0.01 * self.bars[d0, spy, VOLUME])
        big = rich.fill(d0, "SPY", "buy", capacity + 50)
        self.assertEqual((big["status"], big["filled"], big["reason"]),
                         ("partial", capacity, "capped"))
        self.assertEqual(rich.shares[rich.symbols.index("SPY")], capacity)

        small = EtfAccount(m, 1e6)
        small.begin_day(d0)
        small.fill(d0, "SPY", "buy", 2)
        small.end_day(d0)
        d1 = self.row("2023-12-04")
        small.begin_day(d1)
        over = small.fill(d1, "SPY", "sell", 5)
        self.assertEqual((over["status"], over["filled"]), ("partial", 2))
        self.assertEqual(small.shares[small.symbols.index("SPY")], 0)
        empty = EtfAccount(m, 1e6)
        empty.begin_day(d1)
        none = empty.fill(d1, "SPY", "sell", 1)
        self.assertEqual((none["status"], none["reason"]), ("rejected", "no_position"))

    def test_dividend_accrual_payment_and_withholding(self):
        m = self.m
        spy = m.ids.index("SPY")
        before, ex = self.row("2024-03-14"), self.row("2024-03-15")
        amount = 1.595
        self.assertAlmostEqual(self.bars[ex, spy, DIV], amount)
        lag = int(round(self.bars[ex, spy, PAY]))
        pay_row = ex + lag
        for withhold in (0.0, 0.30):
            account = EtfAccount(m, 10_000.0, withhold=withhold)
            account.begin_day(before)
            account.fill(before, "SPY", "buy", 10)
            account.end_day(before)
            cash_before = account.cash
            account.begin_day(ex)
            net = 10 * amount * (1 - withhold)
            self.assertAlmostEqual(account.dividends_net, net)
            self.assertEqual(account.dividend_receivable, {pay_row: net})
            self.assertEqual(account.cash, cash_before)
            for row in range(ex + 1, pay_row):
                account.begin_day(row)
                self.assertEqual(account.cash, cash_before)
                self.assertIn(pay_row, account.dividend_receivable)
            account.begin_day(pay_row)
            self.assertEqual(account.dividend_receivable, {})
            self.assertAlmostEqual(account.cash, cash_before + net)

    def test_missing_pay_lag_and_xle_split(self):
        m = self.m
        ief = m.ids.index("IEF")
        buy_day, ex = self.row("2024-01-31"), self.row("2024-02-01")
        self.assertAlmostEqual(self.bars[ex, ief, DIV], 0.236)
        self.assertTrue(np.isnan(self.bars[ex, ief, PAY]))
        account = EtfAccount(m, 10_000.0)
        account.begin_day(buy_day)
        account.fill(buy_day, "IEF", "buy", 10)
        account.end_day(buy_day)
        with self.assertRaises(ValueError):
            account.begin_day(ex)
        assumed = EtfAccount(m, 10_000.0, default_pay_lag=7)
        assumed.begin_day(buy_day)
        assumed.fill(buy_day, "IEF", "buy", 10)
        assumed.end_day(buy_day)
        assumed.begin_day(ex)
        self.assertEqual(assumed.dividend_receivable, {ex + 7: 10 * 0.236})

        xle = m.ids.index("XLE")
        account = EtfAccount(m, 10_000.0)
        d0 = self.row("2025-12-03")
        account.begin_day(d0)
        bought = account.fill(d0, "XLE", "buy", 3)
        self.assertEqual(bought["status"], "filled")
        account.end_day(d0)
        for row in (self.row("2025-12-04"), self.row("2025-12-05")):
            account.begin_day(row)
            equity = account.end_day(row)
            self.assertAlmostEqual(account.cash + account.shares[account.symbols.index("XLE")]
                                   * self.bars[row, xle, CLOSE], equity)
        self.assertEqual(account.shares[account.symbols.index("XLE")], 6)
        splits = [e for e in account.events if e["kind"] == "split"]
        self.assertEqual(len(splits), 1)
        self.assertEqual((splits[0]["shares"], splits[0]["day"]),
                         (3, self.row("2025-12-05")))
        self.assertAlmostEqual(account.cost[account.symbols.index("XLE")], 3 * bought["price"] + 1.0)
        after = self.row("2025-12-08")
        account.begin_day(after)
        sold = account.fill(after, "XLE", "sell", 6)
        self.assertEqual((sold["status"], sold["filled"]), ("filled", 6))
        self.assertEqual(account.shares[account.symbols.index("XLE")], 0)

    def test_smoke_spy_buy_and_hold(self):
        m = self.m
        spy = m.ids.index("SPY")
        start, stop = self.row("2023-12-01"), len(DAYS)
        account = EtfAccount(m, 10_000.0)
        equity = {}
        for row in range(start, stop):
            account.begin_day(row)
            if row == start:
                result = account.fill(row, "SPY", "buy", 10)
                self.assertEqual(result["status"], "filled")
                buy_total = result["value"] + result["commission"] + result["cat"]
            value = account.end_day(row)
            equity[DAYS[row]] = value
        curve = pd.Series(equity)
        self.assertEqual(len(curve), stop - start)
        self.assertTrue(np.isfinite(curve).all() and (curve > 0).all())
        self.assertEqual(account.shares[account.symbols.index("SPY")], 10)
        self.assertEqual(int(account.shares.sum()), 10)
        ex_rows = np.flatnonzero((self.bars[:, spy, DIV] > 0) & (DAYS >= DAYS[start]) & (DAYS < DAYS[-1] + pd.Timedelta(days=1)))
        expected_net = 10 * float(self.bars[ex_rows, spy, DIV].sum())
        self.assertAlmostEqual(account.dividends_net, expected_net, delta=1e-9)
        outstanding = sum(account.dividend_receivable.values())
        self.assertAlmostEqual(account.cash, 10_000 - buy_total + expected_net - outstanding,
                               delta=1e-6)
        self.assertAlmostEqual(curve.iloc[-1],
                               account.cash + outstanding + 10 * self.bars[stop - 1, spy, CLOSE],
                               delta=1e-6)
        table = metrics.summary(curve)
        self.assertTrue(0 < table["mdd"] < 1)
        self.assertTrue(np.isfinite(table["sharpe"]))
        self.assertGreater(table["positive_months"], 0)


if __name__ == "__main__":
    unittest.main()
