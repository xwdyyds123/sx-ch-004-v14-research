import unittest

import numpy as np
import pandas as pd

import redundancy_check as RC
import run_diagnostics as R
from market import Market


class RedundancyCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.market = Market.load()
        cls.data = R.inputs(cls.market)

    def test_saved_matrices(self):
        for name, size in (("etf", 28), ("perp", 24)):
            table = pd.read_csv(f"factor-redundancy-{name}.csv", index_col=0)
            self.assertEqual(table.shape, (size, size))
            self.assertEqual(set(table.index), set(table.columns))
            square = table.reindex(index=table.columns, columns=table.columns)
            self.assertTrue(np.allclose(square, square.T, atol=1e-12))
            self.assertTrue(np.allclose(np.diag(square), 1.0, atol=1e-12))
            values = square.to_numpy()
            self.assertTrue((values >= -1e-12).all() and (values <= 1 + 1e-12).all())

    def test_recompute_matches_files(self):
        for name in ("etf", "perp"):
            fresh = RC.matrix(self.market, name, self.data)
            saved = pd.read_csv(f"factor-redundancy-{name}.csv", index_col=0)
            aligned = saved.reindex(index=fresh.index, columns=fresh.columns)
            self.assertTrue(np.allclose(fresh.to_numpy(), aligned.to_numpy(), atol=1e-9))

    def test_training_slice_bounds(self):
        for name in ("etf", "perp"):
            computed = RC.signals(self.market, name, self.data)
            for frame in computed.values():
                self.assertGreaterEqual(frame.index.min(), pd.Timestamp("2021-12-01", tz="UTC"))
                self.assertLess(frame.index.max(), pd.Timestamp("2023-12-01", tz="UTC"))

    def test_flagged_pairs(self):
        expected = {
            "etf": {("M01", "T01"): 0.734, ("M04", "T01"): 0.603, ("R03", "T03"): 0.470,
                    ("R01", "R03"): 0.416, ("M01", "T03"): 0.976},
            "perp": {("M01", "T01"): 0.719, ("M04", "T01"): 0.719, ("R03", "T03"): 0.446,
                     ("R01", "R03"): 0.378, ("M01", "M04"): 1.000},
        }
        for name, pairs in expected.items():
            table = pd.read_csv(f"factor-redundancy-{name}.csv", index_col=0)
            for (a, b), value in pairs.items():
                self.assertAlmostEqual(table.loc[a, b], value, delta=0.002, msg=(name, a, b))
                self.assertAlmostEqual(table.loc[b, a], value, delta=0.002, msg=(name, a, b))

    def test_pairs_listing(self):
        for name, count, factors in (("etf", 378, 28), ("perp", 276, 24)):
            pairs = pd.read_csv(f"factor-redundancy-pairs-{name}.csv")
            self.assertEqual(len(pairs), count)
            self.assertEqual(factors * (factors - 1) // 2, count)
            self.assertTrue((pairs.factor_a != pairs.factor_b).all())
            self.assertTrue(pairs.median_abs_spearman.is_monotonic_decreasing)
            self.assertTrue(pairs.median_abs_spearman.between(0, 1).all())


if __name__ == "__main__":
    unittest.main()
