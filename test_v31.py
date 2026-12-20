import unittest

import numpy as np

from market import DIV, PAY, PRIMARY, SCORE, Market
from v3 import study


class SettlementTests(unittest.TestCase):
    def test_scored_distributions_are_payable(self):
        old = Market.load().subset(PRIMARY).bars[SCORE:]
        new = study.primary_market().bars[SCORE:]
        dividends = old[:, :, DIV] > 0
        self.assertEqual((dividends & np.isnan(old[:, :, PAY])).sum(), 101)
        self.assertTrue((new[:, :, PAY][dividends] > 0).all())
        np.testing.assert_equal(np.delete(old, PAY, axis=2), np.delete(new, PAY, axis=2))

    def test_delay_moves_month_switch_and_starts_flat(self):
        signal = np.array([[8.], [1.], [1.], [-1.], [-1.]])
        shifted = study.delayed(signal, 1)
        np.testing.assert_equal(shifted[:, 0], [0., 0., 1., 1., -1.])

    def test_old_results_are_protected(self):
        from v3 import migration, randomized
        for step in (study, migration, randomized):
            with self.assertRaises(FileExistsError):
                step.main("v3-results")

    def test_all_cash_month_remains_in_random_training_grid(self):
        from strategies import CONFIG_IDS
        from v2.kernel import simulator
        m = study.primary_market()
        pool = {k: np.zeros((study.END, len(m.ids))) for k in CONFIG_IDS}
        data = study.blend_select(m, simulator(m), pool, first=SCORE, record=True)
        self.assertEqual(len(data["vectors"]), 36)
        self.assertFalse(any(v.any() for v in data["vectors"]))
