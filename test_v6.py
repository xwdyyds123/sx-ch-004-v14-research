import unittest
import numpy as np
from market import DAYS, SCORE, SESSION
from v3.study import primary_market
from v6.policy import liquidate, reversal, combine


class JointChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = primary_market()

    def test_original_five_day_signal_and_no_future_prices(self):
        from v2.library import library
        from v2.data import clock_inputs
        from v2.factors import daily_schedule
        from dataclasses import replace
        bars, avail, *_ = clock_inputs(self.m)["perp"]
        signals, _ = library(bars, "perp", avail)
        original = daily_schedule(signals["R12"], "perp", "TS", 5, self.m)
        target = reversal(self.m)
        np.testing.assert_equal(target[SCORE:], original[SCORE:])
        cut = SCORE+500
        new = replace(self.m, bars=self.m.bars.copy())
        new.bars[cut:, :2, :] = 1.
        np.testing.assert_equal(reversal(new)[:cut+1], target[:cut+1])

    def test_flatten_uses_last_session_and_preserves_earlier_targets(self):
        t = np.ones((len(DAYS), 5))
        cal = self.m.calendar.copy()
        cal[-1, SESSION] = 0
        exit_day = np.flatnonzero(cal[:, SESSION])[-1]
        result = liquidate(t, cal)
        self.assertTrue(result[:exit_day].all())
        self.assertFalse(result[exit_day:, 2:].any())
        self.assertTrue(result[-2, :2].all())
        self.assertFalse(result[-1].any())
        self.assertTrue(t.all())

    def test_overlay_replaces_only_contracts(self):
        raw = np.array([[.2, -.1, .25]])
        signal = np.array([[-.1, .1, 0.]])
        np.testing.assert_allclose(combine(raw, signal), [[.05, 0., .25]])

    def test_winner_uses_training_only_and_no_trade_wins_negative_validation(self):
        from v6.study import baseline
        from v1_search import WINDOWS, SPANS
        i, j = next((i, j) for i, j in SPANS if i == SCORE)
        split = WINDOWS[i][1][2]
        one = np.zeros((len(DAYS), 2))
        one[:, 0] = 1.
        two = 2*one
        def run(t, start, end):
            step = np.arange(start, end)
            score = np.where(step < split, 3-t[start:end, 0], -1.)
            return (np.r_[1., (1 + (score + .02*(step % 2))*.001).cumprod()],)
        result, _, rows = baseline(run, {"a": one, "b": two},
                                   {"no_trade": one*0, "train_winner": one*0}, [(i, j)])
        self.assertEqual(rows[0]["config"], "a")
        self.assertEqual(rows[0]["chosen"], "no_trade")
        self.assertFalse(result.any())

    def test_one_day_order_delay_freezes_quantity_across_weekend(self):
        from v2.kernel import simulator
        m = self.m
        begin = DAYS.get_loc("2024-05-24")
        end = begin+6
        target = np.zeros(m.bars.shape[:2])
        target[begin:, 0] = .08
        target[begin:, 2] = .13
        def fills(delay):
            a = np.zeros((end-begin, 4*len(m.ids)+6))
            simulator(m, delay=delay)(target, begin, end, a)
            return a[:, :len(m.ids)]
        original, queued = fills(False), fills(True)
        self.assertGreater(original[0, 0], 0)
        self.assertGreater(original[0, 2], 0)
        self.assertFalse(queued[0].any())
        self.assertEqual(queued[1, 0], original[0, 0])
        self.assertFalse(queued[:4, 2].any())
        self.assertEqual(queued[4, 2], original[0, 2])
        flat = liquidate(target, m.calendar, delay=1)
        self.assertFalse(flat[-4:, 2:].any())
        self.assertFalse(flat[-2:, :2].any())

    def test_rejected_delayed_buy_does_not_open_a_short(self):
        from dataclasses import replace
        from v2.kernel import simulator
        begin = SCORE
        volumes = self.m.volumes.copy()
        volumes[begin+1, 1, 0] = 0.
        t = np.zeros(self.m.bars.shape[:2])
        t[begin, 0] = .1
        trace = np.zeros((4, 4*len(self.m.ids)+6))
        simulator(replace(self.m, volumes=volumes), delay=True)(t, begin, begin+4, trace)
        self.assertFalse(trace[:, 0].any())

    def test_roundoff_in_delayed_reduction_does_not_block_stop(self):
        from v1_baselines import schedules
        from v2.kernel import simulator
        from v2.study import trace_frame
        from v6.policy import select
        m = self.m
        engine = simulator(m, delay=True)
        pool, _ = schedules(m)
        paths, _, _ = select(engine, pool, reversal(m))
        frame, _ = trace_frame(m, engine, liquidate(paths['joint'], m.calendar, delay=1))
        # A sum of ETH fills differing from an exact lot by ~1e-16 is flat.
        self.assertAlmostEqual(frame.qty_ETHUSDT.sum(), 0., places=9)
        self.assertAlmostEqual(frame.exposure.iat[-1], 0., places=9)
