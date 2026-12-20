import math
import unittest

import numpy as np
import pandas as pd

import risk
from market import CLOSE, DAYS, PX, Market
from replay import K0, Portfolio, run


class RiskChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = Market.load()

    def warm(self, day, offset=4):
        """Portfolio warmed with closed sessions strictly before ``day``."""
        start = day - offset
        pf = Portfolio(self.m, K0, start_row=start)
        for r in range(start, day):
            pf.begin_day(r)
            pf.end_day(r)
        return pf

    def test_forecast_matches_manual_and_missing(self):
        m = self.m
        d = DAYS.get_loc("2024-01-02")
        spy, btc = m.ids.index("SPY"), m.ids.index("BTCUSDT")
        rows = slice(d - 61, d)
        p_spy = pd.Series(m.bars[:, spy, PX], dtype=float).ffill().to_numpy()[rows]
        p_btc = m.bars[:, btc, PX][rows]
        r_spy = p_spy[1:] / p_spy[:-1] - 1
        r_btc = p_btc[1:] / p_btc[:-1] - 1
        cov = np.cov(np.vstack([r_spy, r_btc]), ddof=1) * 365
        cov = 0.8 * cov + 0.2 * np.diag(np.diag(cov))
        w = np.array([0.20, -0.10])
        expected = math.sqrt(float(w @ cov @ w))
        got = risk.forecast_volatility(m, d, {"SPY": 0.20, "BTCUSDT": -0.10})
        self.assertAlmostEqual(got, expected, delta=1e-12)
        self.assertEqual(risk.forecast_volatility(m, d, {}), 0.0)
        self.assertIsNone(risk.forecast_volatility(m, DAYS.get_loc("2021-01-20"), {"IEF": 0.1}))
        self.assertIsNone(risk.forecast_volatility(m, 5, {"BTCUSDT": 0.1}))

    def test_cap_weights(self):
        w = pd.Series({"SPY": 0.5, "IEF": 0.4, "BTCUSDT": -0.6})
        scaled = risk.cap_weights(w, 0.16)
        self.assertTrue(np.allclose(scaled.to_numpy(), [0.15, 0.15, -0.15], atol=1e-12))
        below = risk.cap_weights(w, 0.04)
        self.assertTrue(np.allclose(below.to_numpy(), [0.30, 0.30, -0.30], atol=1e-12))
        self.assertTrue((risk.cap_weights(w, None) == 0).all())
        four = pd.Series({"SPY": 0.3, "IEF": 0.3, "TIP": 0.3, "LQD": 0.3})
        capped = risk.cap_weights(four, 0.08)
        self.assertAlmostEqual(float(capped.abs().sum()), 1.0, delta=1e-12)
        self.assertTrue(np.allclose(capped.to_numpy(), [0.25] * 4, atol=1e-12))

    def test_orders_sizing_caps_and_band(self):
        m = self.m
        d = DAYS.get_loc("2024-01-03")
        pf = self.warm(d)
        overlay = risk.RiskOverlay(m, K0)
        pf.begin_day(d)
        target = {"SPY": 0.20, "IEF": 0.15, "BTCUSDT": -0.08}
        etf_orders, perp_orders = overlay.orders(d, pf, target)
        info = overlay.decisions[-1]
        self.assertFalse(info["halted"])
        self.assertGreater(info["forecast_vol"], 0)
        wf = info["weights_final"]
        self.assertLessEqual(max(abs(v) for v in wf.values()), 0.30 + 1e-12)
        self.assertLessEqual(sum(abs(v) for v in wf.values()), 1.0 + 1e-12)
        self.assertLessEqual(-wf["BTCUSDT"] * info["equity"], info["perp_equity_usd"] + 1e-6)
        equity = info["equity"]
        # ETF buy sizes use the previous session raw close.
        for symbol, side, qty in etf_orders:
            j = pf.etf.symbols.index(symbol)
            price = pf.etf.last_price[j]
            expected = int(math.floor(wf[symbol] * equity / price + 1e-9))
            self.assertEqual((side, qty), ("buy", expected), symbol)
        # Perp size is floor to lot of target USD / (fx_prev * mark).
        fx_prev = float(m.fx[d - 1])
        expected_lots = math.floor(abs(wf["BTCUSDT"]) * equity / fx_prev
                                   / (float(pf.perp.mark[0]) * pf.perp.lot) + 1e-9)
        self.assertEqual(perp_orders, [("BTCUSDT", "sell", round(expected_lots * pf.perp.lot, 10))])
        fills = pf.submit(d, etf_orders, perp_orders)
        self.assertTrue(all(f["status"] == "filled" for f in fills), fills)
        eq = pf.end_day(d)
        overlay.observe(d, eq)
        self.assertEqual(pf.etf.shares[pf.etf.symbols.index("SPY")],
                         int(math.floor(wf["SPY"] * equity / pf.etf.last_price[
                             pf.etf.symbols.index("SPY")] + 1e-9)))
        self.assertAlmostEqual(pf.perp.qty[0], -expected_lots * pf.perp.lot, delta=1e-12)
        # Next day: same target only trades if the move clears the 2% band.
        d2 = d + 1
        pf.begin_day(d2)
        o2_etf, o2_perp = overlay.orders(d2, pf, target)
        info2 = overlay.decisions[-1]
        self.assertFalse(info2["breach"])
        band = overlay.trade_band * info2["equity"]
        for symbol, side, qty in o2_etf:
            j = pf.etf.symbols.index(symbol)
            self.assertGreater(qty * pf.etf.last_price[j], band - 1e-6)
        for symbol, side, qty in o2_perp:
            p = pf.perp.symbols.index(symbol)
            self.assertGreater(qty * pf.perp.mark[p] * float(m.fx[d2 - 1]), band - 1e-6)

    def test_short_etf_target_is_floored(self):
        m = self.m
        d = DAYS.get_loc("2024-01-03")
        pf = self.warm(d)
        overlay = risk.RiskOverlay(m, K0)
        pf.begin_day(d)
        etf_orders, _ = overlay.orders(d, pf, {"SPY": -0.20})
        self.assertEqual(etf_orders, [])
        self.assertEqual(overlay.decisions[-1]["weights_final"].get("SPY", 0.0), 0.0)

    def test_perp_account_cap_and_etf_reserve_budget(self):
        m = self.m
        d = DAYS.get_loc("2024-01-03")
        pf = self.warm(d)
        overlay = risk.RiskOverlay(m, K0)
        pf.begin_day(d)
        _, perp_orders = overlay.orders(d, pf, {"BTCUSDT": -0.50, "ETHUSDT": -0.50})
        info = overlay.decisions[-1]
        wf = info["weights_final"]
        self.assertLessEqual(abs(wf["BTCUSDT"]) + abs(wf["ETHUSDT"]), 0.30 + 1e-9)
        self.assertLessEqual((abs(wf["BTCUSDT"]) + abs(wf["ETHUSDT"])) * info["equity"],
                             info["perp_equity_usd"] + 1e-6)
        self.assertEqual({o[1] for o in perp_orders}, {"sell"})
        fills = pf.submit(d, [], perp_orders)
        self.assertTrue(all(f["status"] == "filled" for f in fills), fills)
        pf.end_day(d)

        pf2 = self.warm(d)
        overlay2 = risk.RiskOverlay(m, K0)
        pf2.begin_day(d)
        six = {s: 0.25 for s in ("SPY", "IEF", "TIP", "LQD", "GLD", "PDBC")}
        etf_orders, perp_orders2 = overlay2.orders(d, pf2, six)
        self.assertEqual(perp_orders2, [])
        cash_before = pf2.etf.cash
        self.assertLess(cash_before, 0.80 * K0 + 1e-9)
        fills2 = pf2.submit(d, etf_orders, [])
        self.assertTrue(all(f["status"] == "filled" for f in fills2), fills2)
        pf2.end_day(d)
        self.assertGreaterEqual(pf2.etf.cash, pf2.reserve - 1e-9)
        spent = cash_before - pf2.etf.cash
        self.assertGreater(spent, 0)
        self.assertLessEqual(spent, (cash_before - pf2.reserve) + 1e-9)

    def test_drawdown_halt_liquidation_and_cooldown(self):
        m = self.m
        d0 = DAYS.get_loc("2024-01-03")
        pf = self.warm(d0)
        overlay = risk.RiskOverlay(m, K0, cooldown_sessions=20)
        pf.begin_day(d0)
        etf_orders, perp_orders = overlay.orders(d0, pf, {"SPY": 0.10, "BTCUSDT": 0.05})
        self.assertFalse(overlay.halted)
        pf.submit(d0, etf_orders, perp_orders)
        eq0 = pf.end_day(d0)
        overlay.observe(d0, eq0)
        self.assertFalse(overlay.halted)
        self.assertGreater(pf.etf.shares.sum(), 0)
        self.assertGreater(abs(pf.perp.qty[0]), 0)
        # A 5% drawdown at close triggers the halt and records the event.
        overlay.observe(d0, 0.95 * K0)
        self.assertTrue(overlay.halted)
        self.assertEqual(len(overlay.halts), 1)
        halt_until = overlay.halt_until
        self.assertEqual(halt_until, overlay._sessions(d0) + 20)
        # Next day: forced liquidation of both books regardless of target weights.
        d1 = d0 + 1
        pf.begin_day(d1)
        o_e, o_p = overlay.orders(d1, pf, {"SPY": 0.10, "BTCUSDT": 0.05})
        info = overlay.decisions[-1]
        self.assertTrue(info["halted"])
        self.assertTrue(all(v == 0 for v in info["weights_final"].values()))
        self.assertTrue(any(o[1] == "sell" for o in o_e))
        self.assertTrue(any(o[1] == "sell" for o in o_p))
        fills = pf.submit(d1, o_e, o_p)
        self.assertTrue(all(f["status"] == "filled" for f in fills), fills)
        self.assertEqual(int(pf.etf.shares.sum()), 0)
        self.assertEqual(float(np.abs(pf.perp.qty).sum()), 0.0)
        eq1 = pf.end_day(d1)
        overlay.observe(d1, eq1)
        self.assertTrue(overlay.halted)  # never re-arms early
        resumed = None
        for r in range(d1 + 1, d1 + 40):
            pf.begin_day(r)
            oe, op = overlay.orders(r, pf, {"SPY": 0.10, "BTCUSDT": 0.05})
            info = overlay.decisions[-1]
            if not info["halted"]:
                resumed = r
                self.assertTrue(oe or op)
                break
            pf.submit(r, oe, op)
            eq = pf.end_day(r)
            overlay.observe(r, eq)
        self.assertIsNotNone(resumed)
        self.assertEqual(overlay._sessions(resumed), halt_until)
        self.assertLess(overlay._sessions(resumed - 1), halt_until)

    def test_resume_after_cooldown_while_below_old_peak(self):
        m = self.m
        d0 = DAYS.get_loc("2024-06-03")
        pf = self.warm(d0)
        overlay = risk.RiskOverlay(m, K0, cooldown_sessions=20)
        pf.begin_day(d0)
        e_o, p_o = overlay.orders(d0, pf, {"SPY": 0.10})
        pf.submit(d0, e_o, p_o)
        eq0 = pf.end_day(d0)
        overlay.observe(d0, eq0)
        overlay.observe(d0, 1.10 * K0)  # peak rises to 11,000
        overlay.observe(d0, 1.05 * K0)  # -4.545% from the phase peak -> halt
        self.assertTrue(overlay.halted)
        halt_until = overlay.halt_until
        d1 = d0 + 1
        pf.begin_day(d1)
        oe, op = overlay.orders(d1, pf, {"SPY": 0.10})
        self.assertTrue(oe and any(o[1] == "sell" for o in oe))
        pf.submit(d1, oe, op)
        eq = pf.end_day(d1)
        overlay.observe(d1, eq)
        resumed = None
        for r in range(d1 + 1, d1 + 80):
            pf.begin_day(r)
            oe, op = overlay.orders(r, pf, {"SPY": 0.10})
            info = overlay.decisions[-1]
            if not info["halted"]:
                resumed = r
                self.assertTrue(oe or op)
                self.assertLess(overlay.phase_peak, 1.10 * K0)
                self.assertEqual(overlay.peak, 1.10 * K0)
                break
            pf.submit(r, oe, op)
            eq = pf.end_day(r)
            overlay.observe(r, eq)
        self.assertIsNotNone(resumed)
        self.assertGreaterEqual(overlay._sessions(resumed), halt_until)
        self.assertLess(overlay._sessions(resumed - 1), halt_until)

    def test_replay_integration_with_overlay(self):
        m = self.m
        d0 = DAYS.get_loc("2024-01-03")
        overlay = risk.RiskOverlay(m, K0)
        target = {"SPY": 0.10, "IEF": 0.05, "BTCUSDT": -0.05}

        def planner(day, pf):
            return overlay.orders(day, pf, target)

        result = run(m, d0, d0 + 6, planner, after_close=overlay.observe)
        self.assertEqual(len(result.equity), 6)
        self.assertTrue(np.isfinite(result.equity).all())
        self.assertEqual(len(overlay.decisions), 6)
        self.assertTrue(any(f["book"] == "etf" for f in result.fills))
        self.assertTrue(any(f["book"] == "perp" for f in result.fills))


if __name__ == "__main__":
    unittest.main()
