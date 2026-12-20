import unittest

import numpy as np
import pandas as pd

import null_test as NT
from market import (CLOSE, DAYS, DIV, HIGH, LOW, OK, OPEN, PAY, PX, QUOTE, SPLIT, TOTAL,
                    VOLUME, Market)


class NullGeneratorChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = Market.load()
        cls.null = NT.make_null_market(cls.m, 0)

    def test_shapes_and_invariants(self):
        m, n = self.m, self.null
        self.assertEqual(n.bars.shape, m.bars.shape)
        self.assertEqual(n.marks.shape, m.marks.shape)
        self.assertEqual(n.trades.shape, m.trades.shape)
        self.assertEqual(n.volumes.shape, m.volumes.shape)
        self.assertEqual(n.funding.shape, m.funding.shape)
        self.assertTrue((n.funding[:, [0, 32, 64], :] == 0.0).all())
        self.assertTrue(np.isnan(n.funding[:, [1, 2, 30, 95], :]).all())
        for i, symbol in enumerate(m.ids):
            if m.kind[i] == 0:
                valid = m.bars[:, i, OK] == 1
                self.assertTrue((n.bars[valid, i, OK] == 1).all())
                self.assertTrue((n.bars[~valid, i, OK] == 0).all())
                self.assertTrue(np.isnan(n.bars[~valid, i, CLOSE]).all())
                self.assertTrue((n.bars[valid, i, DIV] == 0).all())
                self.assertTrue((n.bars[valid, i, SPLIT] == 1).all())
                self.assertTrue((n.bars[valid, i, TOTAL] == 1).all())
                self.assertTrue((n.bars[valid, i, PAY] == 0).all())
                close = n.bars[valid, i, CLOSE]
                self.assertTrue((close > 0).all())
                self.assertTrue(np.allclose(n.bars[valid, i, PX], close))
                self.assertTrue(np.allclose(n.bars[valid, i, QUOTE],
                                            close * n.bars[valid, i, VOLUME], rtol=1e-12))
                first = np.flatnonzero(valid)[0]
                self.assertEqual(n.bars[first, i, CLOSE], m.bars[first, i, CLOSE])
                prev = close[:-1]
                ratios = close[1:] / prev - 1.0
                self.assertLessEqual(np.abs(ratios).max(), 0.20 + 1e-9)
                self.assertTrue(np.allclose(n.bars[valid, i, HIGH],
                                            np.maximum(n.bars[valid, i, OPEN], close)))
                self.assertTrue(np.allclose(n.bars[valid, i, LOW],
                                            np.minimum(n.bars[valid, i, OPEN], close)))
            else:
                p = i
                self.assertTrue((n.bars[:, i, OK] == 1).all())
                self.assertTrue((n.bars[:, i, CLOSE] > 0).all())
                self.assertTrue(np.allclose(n.marks[:, :, p], n.bars[:, i, CLOSE][:, None]))
                self.assertTrue(np.allclose(n.trades[:, :, p], n.bars[:, i, OPEN][:, None]))
                self.assertTrue((n.volumes[:, :, p] >= 0).all())
                perp_returns = n.bars[1:, i, CLOSE] / n.bars[:-1, i, CLOSE] - 1.0
                self.assertLessEqual(np.abs(perp_returns).max(), 0.20 + 1e-9)

    def test_train_anchor_and_determinism(self):
        m = self.m
        same = NT.make_null_market(m, 0)
        self.assertTrue(np.array_equal(np.nan_to_num(self.null.bars, nan=-1),
                                       np.nan_to_num(same.bars, nan=-1), equal_nan=True))
        other = NT.make_null_market(m, 1)
        self.assertFalse(np.allclose(self.null.bars[1000:, 2, CLOSE],
                                     other.bars[1000:, 2, CLOSE]))
        for i, symbol in enumerate(m.ids):
            valid = m.bars[:, i, OK] == 1 if m.kind[i] == 0 else np.ones(len(DAYS), bool)
            first = np.flatnonzero(valid)[0]
            self.assertEqual(self.null.bars[first, i, CLOSE], m.bars[first, i, CLOSE])
            self.assertEqual(self.null.bars[first, i, OPEN], m.bars[first, i, CLOSE])

    def test_fx_calendar_and_equity_preserved(self):
        self.assertTrue(np.array_equal(self.null.fx, self.m.fx, equal_nan=True))
        self.assertTrue(np.array_equal(self.null.calendar, self.m.calendar))
        self.assertTrue(np.array_equal(self.null.ids, self.m.ids))
        self.assertTrue(np.array_equal(self.null.kind, self.m.kind))
        self.assertTrue(np.array_equal(self.null.equity, self.m.equity))

    def test_pool_bounds_and_closed_day_zero(self):
        rets = NT._real_daily_returns(self.m)
        pool = rets[NT.POOL_START:NT.POOL_STOP]
        self.assertEqual(pool.shape, (730, len(self.m.ids)))
        self.assertTrue(np.isfinite(pool).all())
        # closed-day ETF components in the pool are zero
        for i, symbol in enumerate(self.m.ids):
            if self.m.kind[i] == 0:
                closed = self.m.bars[NT.POOL_START:NT.POOL_STOP, i, CLOSE]
                self.assertTrue((pool[~np.isfinite(closed), i] == 0.0).all())


if __name__ == "__main__":
    unittest.main()
