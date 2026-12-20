import unittest
import numpy as np

from market import DAYS,SCORE
from task7_analysis import resampled_annual_mean
from .half import half_target,reference
from .review_half import blocks


class HalfBenchmark(unittest.TestCase):
    def test_budget(self):
        before=np.zeros((len(DAYS),8))
        before[SCORE:]=.04
        signal=np.zeros_like(before)
        signal[SCORE:,:2]=[.10,-.10]
        actual=half_target(before,signal)
        np.testing.assert_allclose(actual[SCORE,:2],[.015,.065])
        np.testing.assert_array_equal(actual[:,2:],before[:,2:])
        np.testing.assert_array_equal(actual[:SCORE],before[:SCORE])
        np.testing.assert_array_equal(half_target(before,signal*0),before)

    def test_reference(self):
        ref=reference()
        self.assertTrue(ref.index.equals(DAYS[SCORE-1:]))
        self.assertAlmostEqual(ref.nav.iat[0],10000.)
        self.assertAlmostEqual(ref.nav.iat[-1],13132.602279009596)
        self.assertTrue(ref.risk_scale.between(.65,1.).all())

    def test_bootstrap(self):
        r=reference().nav.pct_change().iloc[1:]
        year=r.index.year+(r.index.month==12)
        sample=blocks(r.to_numpy()[:,None],year,20,20260917)[:,0]
        expected=resampled_annual_mean(r,20,draws=10000,seed=20260917)
        np.testing.assert_allclose(sample*365/len(r),expected,atol=1e-12)
