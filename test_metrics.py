import unittest

import numpy as np
import pandas as pd

import metrics


def series(values, start="2024-01-01"):
    index = pd.date_range(start, periods=len(values), freq="D", tz="UTC")
    return pd.Series(values, index=index, dtype=float)


class MetricsChecks(unittest.TestCase):
    def test_daily_returns_and_cagr(self):
        equity = series([100.0, 110.0, 99.0])
        returns = metrics.daily_returns(equity)
        self.assertAlmostEqual(returns.iloc[1], 0.10)
        self.assertAlmostEqual(returns.iloc[2], -0.10)
        self.assertTrue(np.isnan(returns.iloc[0]))
        self.assertAlmostEqual(metrics.cagr(equity), 0.99 ** (365 / 2) - 1)
        year = pd.Series([100.0, 110.0],
                         index=pd.DatetimeIndex(["2023-01-01", "2024-01-01"], tz="UTC"))
        self.assertAlmostEqual(metrics.cagr(year), 0.10)

    def test_sharpe_and_sortino(self):
        returns = pd.Series([0.01, -0.01, 0.02])
        expected = returns.mean() / returns.std(ddof=1) * np.sqrt(365)
        self.assertAlmostEqual(metrics.annualized_sharpe(returns), expected)
        self.assertTrue(np.isnan(metrics.annualized_sharpe(pd.Series([0.0, 0.0, 0.0]))))
        downside = np.sqrt(np.mean(np.minimum(returns, 0) ** 2))
        self.assertAlmostEqual(metrics.sortino(returns),
                               returns.mean() * np.sqrt(365) / downside)
        self.assertTrue(np.isnan(metrics.sortino(pd.Series([0.01, 0.02]))))

    def test_drawdown_and_calmar(self):
        equity = series([100.0, 120.0, 90.0, 110.0])
        self.assertAlmostEqual(metrics.max_drawdown(equity), 0.25)
        self.assertAlmostEqual(metrics.calmar(equity), metrics.cagr(equity) / 0.25)
        rising = series([100.0, 105.0])
        self.assertEqual(metrics.max_drawdown(rising), 0.0)
        self.assertEqual(metrics.calmar(rising), float("inf"))
        flat = series([100.0, 100.0])
        self.assertTrue(np.isnan(metrics.calmar(flat)))

    def test_positive_month_stats(self):
        ends = pd.DatetimeIndex(["2023-12-31", "2024-01-31", "2024-02-29", "2024-03-31"],
                                tz="UTC")
        equity = pd.Series([100.0, 110.0, 99.0, 105.0], index=ends)
        stats = metrics.positive_month_stats(equity)
        self.assertEqual((stats["months"], stats["positive_months"]), (3, 2))
        self.assertAlmostEqual(stats["positive_ratio"], 2 / 3)
        jan, mar = 0.10, 105 / 99 - 1
        self.assertAlmostEqual(stats["positive_concentration"], jan / (jan + mar))
        falling = pd.Series([100.0, 95.0, 90.0], index=ends[:3])
        stats = metrics.positive_month_stats(falling)
        self.assertEqual(stats["positive_ratio"], 0.0)
        self.assertEqual(stats["positive_concentration"], 1.0)

    def test_summary_keys(self):
        values = [100.0 + 0.1 * k for k in range(60)]
        equity = series(values, start="2024-01-01")
        table = metrics.summary(equity)
        for key in ("cagr", "sharpe", "mdd", "calmar", "sortino", "positive_ratio",
                    "positive_concentration", "annualized_mean_daily"):
            self.assertIn(key, table)
        self.assertAlmostEqual(table["annualized_mean_daily"],
                               equity.pct_change().mean() * 365)


if __name__ == "__main__":
    unittest.main()
