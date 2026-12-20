import math
import unittest
from dataclasses import replace

import numpy as np
import pandas as pd

from accounts import PerpAccount, perp_tick
from market import DAYS, BTC_MIN, BTC_TICK, ETH_MIN, ETH_MM, Market


class PerpAccountChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = Market.load()
        cls.d = DAYS.get_loc("2024-01-02")
        cls.d2 = DAYS.get_loc("2024-01-03")

    def test_tick_rounding(self):
        self.assertEqual(perp_tick(44679.40000000001, 0.1, "buy"), 44679.4)
        self.assertEqual(perp_tick(44679.44, 0.1, "buy"), 44679.5)
        self.assertEqual(perp_tick(44679.44, 0.1, "sell"), 44679.4)
        self.assertEqual(perp_tick(2374.001, 0.01, "buy"), 2374.01)
        self.assertEqual(perp_tick(2374.009, 0.01, "sell"), 2374.0)

    def test_buy_and_daily_accounting(self):
        m, d = self.m, self.d
        account = PerpAccount(m, 5000.0)
        account.begin_day(d)
        result = account.fill(d, "BTCUSDT", "buy", 0.1)
        self.assertEqual((result["status"], result["filled"]), ("filled", 0.1))
        price = perp_tick(float(m.trades[d, 1, 0]), float(m.calendar[d, BTC_TICK]), "buy")
        self.assertEqual(result["price"], price)
        fee = 0.1 * price * 5e-4
        self.assertAlmostEqual(result["fee"], fee, delta=1e-12)
        self.assertAlmostEqual(result["value"], 0.1 * price, delta=1e-9)
        self.assertAlmostEqual(account.cash, 5000.0 - fee, delta=1e-9)
        self.assertAlmostEqual(account.avg[0], price, delta=1e-9)
        equity = account.end_day(d)
        cash = 5000.0 - fee
        for slot in (32, 64):
            cash -= 0.1 * m.marks[d, slot - 1, 0] * m.funding[d, slot, 0]
        self.assertAlmostEqual(account.cash, cash, delta=1e-8)
        mark95 = float(m.marks[d, 95, 0])
        self.assertAlmostEqual(account.equity_usdt(), cash + 0.1 * (mark95 - price), delta=1e-8)
        self.assertAlmostEqual(equity, account.equity_usdt() * float(m.fx[d]), delta=1e-8)
        self.assertAlmostEqual(account.gross_notional(d), 0.1 * mark95, delta=1e-9)
        self.assertTrue(account.margin_ok(d))
        self.assertAlmostEqual(account.maintenance(d),
                               0.1 * mark95 * account.btc_maintenance, delta=1e-9)
        # Next UTC day: 00:00 funding on the carried position uses the prior close mark.
        before = account.cash
        account.begin_day(d + 1)
        self.assertAlmostEqual(account.cash,
                               before - 0.1 * mark95 * m.funding[d + 1, 0, 0], delta=1e-9)
        slots = [e["note"].split(";")[0] for e in account.events if e["kind"] == "funding"]
        self.assertEqual(slots, ["slot=32", "slot=64", "slot=0"])

    def test_round_trip_short_and_flip(self):
        m, d, d2 = self.m, self.d, self.d2
        account = PerpAccount(m, 5000.0)
        account.begin_day(d)
        first = account.fill(d, "BTCUSDT", "buy", 0.1)
        account.end_day(d)
        cash_after_d = account.cash
        account.begin_day(d2)
        funding = 0.1 * m.marks[d, 95, 0] * m.funding[d2, 0, 0]
        close = account.fill(d2, "BTCUSDT", "sell", 0.1)
        self.assertEqual((close["status"], account.qty[0], account.avg[0]), ("filled", 0.0, 0.0))
        realized = 0.1 * (close["price"] - first["price"])
        self.assertAlmostEqual(close["realized"], realized, delta=1e-9)
        self.assertAlmostEqual(account.cash,
                               cash_after_d - funding + realized - close["fee"], delta=1e-8)
        self.assertAlmostEqual(account.realized, realized, delta=1e-9)

        short = PerpAccount(m, 5000.0)
        short.begin_day(d)
        opening = short.fill(d, "BTCUSDT", "sell", 0.05)
        self.assertEqual((opening["status"], short.qty[0]), ("filled", -0.05))
        short.end_day(d)
        short.begin_day(d2)
        reduce_ = short.fill(d2, "BTCUSDT", "buy", 0.02)
        expected = 0.02 * (opening["price"] - reduce_["price"])
        self.assertAlmostEqual(reduce_["realized"], expected, delta=1e-9)
        self.assertAlmostEqual(short.qty[0], -0.03, delta=1e-12)
        self.assertAlmostEqual(short.avg[0], opening["price"], delta=1e-9)
        flip = short.fill(d2, "BTCUSDT", "buy", 0.05)
        expected_flip = 0.03 * (opening["price"] - flip["price"])
        self.assertAlmostEqual(flip["realized"], expected_flip, delta=1e-9)
        self.assertAlmostEqual(short.qty[0], 0.02, delta=1e-12)
        self.assertAlmostEqual(short.avg[0], flip["price"], delta=1e-9)

    def test_rejections_and_caps(self):
        m, d = self.m, self.d
        small = PerpAccount(m, 5000.0)
        small.begin_day(d)
        tiny = small.fill(d, "BTCUSDT", "buy", 0.0004)
        self.assertEqual((tiny["status"], tiny["reason"]), ("rejected", "below_lot"))
        eth = small.fill(d, "ETHUSDT", "buy", 0.001)
        self.assertEqual((eth["status"], eth["reason"]), ("rejected", "below_min_notional"))
        self.assertLess(0.001 * float(m.trades[d, 1, 1]), float(m.calendar[d, ETH_MIN]))

        poor = PerpAccount(m, 1000.0)
        poor.begin_day(d)
        capped = poor.fill(d, "BTCUSDT", "buy", 0.1)
        self.assertEqual((capped["status"], capped["reason"]), ("rejected", "notional_cap"))
        self.assertEqual(poor.qty[0], 0.0)

        volumes = m.volumes.copy()
        volumes[d, 1, 0] = 0.0
        zero = PerpAccount(replace(m, volumes=volumes), 5000.0)
        zero.begin_day(d)
        empty = zero.fill(d, "BTCUSDT", "buy", 0.1)
        self.assertEqual((empty["status"], empty["reason"]), ("rejected", "no_liquidity"))

        volumes = m.volumes.copy()
        volumes[d, 1, 0] = 0.5
        thin = PerpAccount(replace(m, volumes=volumes), 5000.0)
        thin.begin_day(d)
        partial = thin.fill(d, "BTCUSDT", "buy", 0.1)
        self.assertEqual((partial["status"], partial["filled"], partial["reason"]),
                         ("partial", 0.005, "participation_cap"))
        self.assertAlmostEqual(thin.qty[0], 0.005)

        rounded = PerpAccount(m, 5000.0)
        rounded.begin_day(d)
        order = rounded.fill(d, "ETHUSDT", "buy", 0.0105)
        self.assertEqual((order["status"], order["filled"], order["reason"]),
                         ("partial", 0.01, "lot_rounded"))

    def test_funding_over_days_and_margin(self):
        m, d = self.m, self.d
        account = PerpAccount(m, 5000.0)
        account.begin_day(d)
        order = account.fill(d, "BTCUSDT", "buy", 0.1)
        account.end_day(d)
        for day in range(d + 1, d + 5):
            account.begin_day(day)
            account.end_day(day)
        self.assertAlmostEqual(account.qty[0], 0.1, delta=1e-12)
        self.assertAlmostEqual(account.cash, 5000.0 - account.fees - account.funding, delta=1e-8)
        mark = float(m.marks[d + 4, 95, 0])
        self.assertAlmostEqual(account.equity_usdt(),
                               account.cash + 0.1 * (mark - order["price"]), delta=1e-8)
        self.assertAlmostEqual(account.maintenance(d + 4),
                               0.1 * mark * account.btc_maintenance, delta=1e-9)
        self.assertTrue(account.margin_ok(d + 4))

    def test_ether_tick_and_min_notional_change(self):
        m, d = self.m, self.d
        account = PerpAccount(m, 5000.0)
        account.begin_day(d)
        order = account.fill(d, "ETHUSDT", "buy", 0.02)
        self.assertEqual(order["status"], "filled")
        raw = float(m.trades[d, 1, 1])
        self.assertAlmostEqual(order["price"], math.ceil(raw / 0.01 - 1e-9) * 0.01, delta=1e-9)
        self.assertGreaterEqual(order["value"], float(m.calendar[d, ETH_MIN]))
        self.assertAlmostEqual(account.maintenance(d),
                               0.02 * float(m.marks[d, 95, 1]) * float(m.calendar[d, ETH_MM]),
                               delta=1e-9)


if __name__ == "__main__":
    unittest.main()
