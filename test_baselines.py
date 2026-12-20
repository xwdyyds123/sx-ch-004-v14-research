import unittest

import numpy as np
import pandas as pd

import baselines as B
import metrics
from market import CLOSE, DAYS, Market
from replay import K0


class BaselineChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = Market.load()

    def test_solver_diagonal_and_general(self):
        cov = np.diag([0.04, 0.01, 0.0025])
        weights = B.equal_risk_weights(cov)
        self.assertTrue(np.allclose(weights, [1 / 7, 2 / 7, 4 / 7], atol=1e-6))
        rng = np.random.default_rng(7)
        a = rng.normal(size=(4, 4))
        cov = a @ a.T + 0.5 * np.eye(4)
        weights = B.equal_risk_weights(cov)
        self.assertTrue((weights > 0).all())
        self.assertAlmostEqual(float(weights.sum()), 1.0, delta=1e-12)
        rc = weights * (cov @ weights)
        self.assertLess((rc.max() - rc.min()) / rc.mean(), 1e-6)
        self.assertIsNone(B.equal_risk_weights(np.array([[1.0, 0.0], [0.0, 0.0]])))
        self.assertIsNone(B.equal_risk_weights(np.array([[np.nan, 0.0], [0.0, 1.0]])))
        self.assertIsNone(B.equal_risk_weights(np.ones((2, 3))))

    def test_risk_parity_from_market_and_fallback(self):
        m = self.m
        day = DAYS.get_loc("2023-12-01")
        weights = B.risk_parity_weights(m, day)
        self.assertEqual(tuple(weights.index), B.MAIN_ASSETS)
        self.assertAlmostEqual(float(weights.sum()), 1.0, delta=1e-12)
        self.assertTrue((weights > 0).all())
        matrix = B.return_matrix(m, day, B.MAIN_ASSETS)
        manual = B.equal_risk_weights(B.shrunk_covariance(matrix))
        self.assertTrue(np.allclose(weights.to_numpy(), manual, atol=1e-12))
        rc = weights.to_numpy() * (B.shrunk_covariance(matrix) @ weights.to_numpy())
        self.assertLess((rc.max() - rc.min()) / rc.mean(), 1e-6)
        later = B.risk_parity_weights(m, DAYS.get_loc("2024-01-01"))
        self.assertGreater(float(np.abs(later.to_numpy() - weights.to_numpy()).max()), 1e-4)
        early = B.risk_parity_weights(m, DAYS.get_loc("2021-01-20"))
        self.assertTrue(np.allclose(early.to_numpy(), np.full(8, 1 / 8), atol=1e-12))

    def test_buy_hold_replay(self):
        m = self.m
        start = DAYS.get_loc("2023-12-01")
        result, overlay = B.replay_baseline(m, "buy_hold", start, start + 45)
        self.assertEqual(len(result.equity), 45)
        self.assertTrue(np.isfinite(result.equity).all() and (result.equity > 0).all())
        self.assertEqual(len(overlay.decisions), 45)
        info = overlay.decisions[0]
        self.assertTrue(np.allclose(list(info["weights_in"].values()), [1 / 8] * 8))
        wf = info["weights_final"]
        self.assertLessEqual(max(abs(v) for v in wf.values()), 0.30 + 1e-9)
        self.assertLessEqual(sum(abs(v) for v in wf.values()), 1.0 + 1e-9)
        perp_gross = abs(wf["BTCUSDT"]) + abs(wf["ETHUSDT"])
        self.assertLessEqual(perp_gross * info["equity"], info["perp_equity_usd"] + 1e-6)
        self.assertTrue(any(f["book"] == "etf" and f["status"] == "filled" for f in result.fills))
        self.assertTrue(any(f["book"] == "perp" and f["status"] == "filled" for f in result.fills))
        self.assertEqual(result.fills[0]["book"], "etf")

    def test_risk_parity_replay_monthly_update(self):
        m = self.m
        start = DAYS.get_loc("2023-12-01")
        stop = DAYS.get_loc("2024-01-02")  # includes 2024-01-01 decision
        result, overlay = B.replay_baseline(m, "risk_parity", start, stop)
        self.assertEqual(len(overlay.decisions), stop - start)
        december = B.risk_parity_weights(m, start).to_dict()
        january = B.risk_parity_weights(m, DAYS.get_loc("2024-01-01")).to_dict()
        first = overlay.decisions[0]
        self.assertTrue(np.allclose(list(first["weights_in"].values()),
                                    list(december.values()), atol=1e-12))
        mid = overlay.decisions[DAYS.get_loc("2023-12-15") - start]
        self.assertTrue(np.allclose(list(mid["weights_in"].values()),
                                    list(december.values()), atol=1e-12))
        jan_row = DAYS.get_loc("2024-01-01")
        jan_decision = overlay.decisions[jan_row - start]
        self.assertTrue(np.allclose(list(jan_decision["weights_in"].values()),
                                    list(january.values()), atol=1e-12))
        self.assertGreater(float(np.max(np.abs(np.array(list(january.values()))
                                                - np.array(list(december.values()))))), 1e-4)
        self.assertTrue(np.isfinite(result.equity).all())
        self.assertTrue(any(f["status"] == "filled" for f in result.fills))
        self.assertTrue(overlay.halts == [] or all(h["dd"] >= 0.04 for h in overlay.halts))

    def test_no_trade_and_choice(self):
        m = self.m
        start = DAYS.get_loc("2023-12-04")
        result, overlay = B.replay_baseline(m, "no_trade", start, start + 5)
        self.assertIsNone(overlay)
        self.assertTrue((result.equity == K0).all())
        self.assertTrue(np.isnan(B.segment_sharpe(result.equity_with_initial(),
                                                  DAYS[start], DAYS[start + 5])))
        best, values = B.choose_baseline({"buy_hold": 0.4, "risk_parity": 0.4})
        self.assertEqual(best, "risk_parity")
        self.assertEqual(values, {"risk_parity": 0.4, "buy_hold": 0.4})
        best, values = B.choose_baseline({"no_trade": None, "buy_hold": -0.2})
        self.assertEqual(best, "no_trade")
        self.assertEqual(values, {"buy_hold": -0.2, "no_trade": 0.0})
        best, _ = B.choose_baseline({"no_trade": None, "buy_hold": 0.3})
        self.assertEqual(best, "buy_hold")
        self.assertEqual(B.choose_baseline({"buy_hold": None, "risk_parity": np.nan}),
                         (None, {}))
        order = B.BASELINE_ORDER
        self.assertLess(order.index("original_T"), order.index("family_equal"))
        self.assertLess(order.index("risk_parity"), order.index("buy_hold"))
        self.assertEqual(order[-1], "no_trade")

    def test_strategy_baselines_replay(self):
        m = self.m
        start = DAYS.get_loc("2024-01-02")
        for name in ("original_X", "original_C", "family_equal"):
            result, overlay = B.replay_baseline(m, name, start, start + 10)
            self.assertEqual(len(result.equity), 10)
            self.assertTrue(np.isfinite(result.equity).all())
            self.assertEqual(len(overlay.decisions), 10)
            self.assertGreater(len(result.fills), 0)
        with self.assertRaises(ValueError):
            B.replay_baseline(m, "does_not_exist", start, start + 2)

    def test_segment_sharpe_and_windows(self):
        m = self.m
        begin, split, end = B.window_rows("2024-01-01")
        self.assertEqual(begin, DAYS.get_loc("2022-01-01"))
        self.assertEqual(split, DAYS.get_loc("2023-07-01"))
        self.assertEqual(end, DAYS.get_loc("2024-01-01"))
        with self.assertRaises(ValueError):
            B.window_rows("2024-01-02")
        with self.assertRaises(ValueError):
            B.window_rows("2020-01-01")
        values = 100 * np.exp(np.linspace(0, 0.2, 200) + 0.002 * np.sin(np.arange(200)))
        index = DAYS[100:300]
        equity = pd.Series(values, index=index)
        got = B.segment_sharpe(equity, DAYS[150], DAYS[250])
        returns = equity.pct_change()
        window = returns[(returns.index >= DAYS[150]) & (returns.index < DAYS[250])].dropna()
        self.assertAlmostEqual(got, metrics.annualized_sharpe(window), delta=1e-12)
        scores, best, table = B.bstar_scores(m, "2024-01-01", names=("no_trade",))
        self.assertEqual((scores, best), ({"no_trade": None}, "no_trade"))
        self.assertEqual(table, {"no_trade": 0.0})


if __name__ == "__main__":
    unittest.main()
