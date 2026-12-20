import unittest

import numpy as np

from v5.selection import confirm, paired, matched


class SelectionChecks(unittest.TestCase):
    def test_challenger_must_repeat_unless_incumbent_ineligible(self):
        one, two = {"T": "T01"}, {"T": "T02"}
        scores = {"T01": .4, "T02": .6}
        self.assertEqual(confirm(one, one, two, scores), one)
        self.assertEqual(confirm(one, two, two, scores), two)
        self.assertEqual(confirm(one, one, two, dict(scores, T01=0)), two)
        self.assertEqual(confirm(one, one, {}, scores), {})
        self.assertEqual(confirm({}, {}, two, scores), two)

    def test_top_two_uses_positive_scores_and_stable_ties(self):
        weights = paired({"T01": 1., "T02": 1., "T03": 1., "X02": .3,
                          "X03": np.nan, "R01": -3., "R02": 0.})
        self.assertEqual(weights, {"T01": .25, "T02": .25, "X02": .5})
        self.assertEqual(paired({}), {})

    def test_both_turnover_and_exposure_have_to_match(self):
        self.assertTrue(matched(1., .54, 1., .5))
        self.assertFalse(matched(1.2, .54, 1., .5))
        self.assertFalse(matched(1., .6, 1., .5))
        self.assertFalse(matched(0., 0., 0., 0.))

    def test_switch_replay_preserves_prefix(self):
        from v5.study import alternatives
        t = np.array([[1.], [2.], [3.], [4.], [5.]])
        pool = {"T01": np.ones_like(t)}
        old, reweighted = alternatives(t, pool, 2, 4, {"T01": .3}, {"T01": .6})
        np.testing.assert_equal(old.ravel(), [1., 2., .3, .3, 5.])
        np.testing.assert_equal(reweighted.ravel(), [1., 2., .6, .6, 5.])
        self.assertEqual(t[2, 0], 3.)

    def test_monthly_replays_parent_and_ignores_future(self):
        from market import DAYS, SCORE
        from v1_baselines import schedules
        from v2.kernel import simulator
        from v3.study import primary_market, blend_select
        from v5.selection import schedules as variants
        m = primary_market()
        pool, _ = schedules(m)
        run = simulator(m)
        parent = blend_select(m, run, pool, first=SCORE)["signal"]
        plans, decisions, _, _ = variants(run, pool, SCORE)
        np.testing.assert_allclose(plans["monthly"], parent, atol=1e-14)
        cut = DAYS.get_loc("2026-10-01")
        for sig in pool.values():
            sig[cut:] = 0.
        changed, _, _, _ = variants(run, pool, SCORE)
        for key in plans:
            np.testing.assert_equal(plans[key][:cut], changed[key][:cut])
        self.assertTrue((decisions.iloc[:, 2:].sum(axis=1) <= 1.0000001).all())

    def test_reversal_event_uses_prior_close_and_next_execution(self):
        from v5.reversal import describe
        # A decline in spot between decisions must not enter the first signal.
        inputs = dict(close=104., yesterday=100., turnover=200., median_turnover=100.,
                      spot=103., buyer_fraction=.4, oi=90., prior_oi=100., funding=.0002)
        event = describe(-1, 105., 102., **inputs)
        self.assertAlmostEqual(event["direction_return"], 3./105.)
        self.assertAlmostEqual(event["shock"], .04)
        self.assertAlmostEqual(event["oi_change"], -.1)
        self.assertAlmostEqual(event["basis"], 104./103.-1)
        self.assertAlmostEqual(event["relative_volume"], 2.)
        self.assertAlmostEqual(event["aligned_flow"], .2)
        self.assertTrue(np.isnan(describe(1, 105., 102., **dict(inputs, prior_oi=np.nan))["oi_change"]))
