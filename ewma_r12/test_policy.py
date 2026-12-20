import unittest
from types import SimpleNamespace
import numpy as np

from market import DAYS,SCORE
from .policy import H,fit_month,hold,labels,MONTHS,resize


class SizingTests(unittest.TestCase):
    def test_only_r12_changes(self):
        signal=np.zeros((len(DAYS),8))
        signal[SCORE:,:2]=[.1,-.1]
        plan=np.full_like(signal,.025)
        a=np.full((len(signal),2),1.5)
        np.testing.assert_array_equal(resize(plan,signal,np.ones_like(a)),plan)
        change=resize(plan,signal,a)-plan
        np.testing.assert_allclose(change[SCORE:,:2],signal[SCORE:,:2]*.25)
        np.testing.assert_array_equal(change[:SCORE],0.)
        np.testing.assert_array_equal(change[:,2:],0.)

    def test_phase_crosses_month(self):
        v=np.arange(len(DAYS))
        expected=SCORE+(v[SCORE:]-SCORE)//H*H
        np.testing.assert_array_equal(hold(v)[SCORE:],expected)

    def test_training_cutoff_and_missing(self):
        rng=np.random.default_rng(20260917)
        x=rng.normal(size=(len(DAYS),2,9))
        y=rng.normal(size=(len(DAYS),2))
        for delay in [0,1]:
            i,j=MONTHS[13]
            old=fit_month(x,y,i,j,delay)
            altered=y.copy()
            altered[i-H-delay:]=1000.
            new=fit_month(x,altered,i,j,delay)
            np.testing.assert_array_equal(new[3],old[3])
            np.testing.assert_array_equal(new[1],old[1])
        x[i,0]=np.nan
        np.testing.assert_array_equal(fit_month(x,y,i,j)[3][:,0,0],1.)

    def test_funding_is_held_interval_only(self):
        arr=np.full((15,96,2),100.)
        m=SimpleNamespace(trades=arr,marks=arr,funding=np.zeros_like(arr))
        side=np.tile([1.,-1.],(15,1))
        m.funding[2,0]=1.
        m.funding[2,32]=.0003
        m.funding[7,0]=.0001
        m.funding[7,32]=1.
        for d in [0,1]:
            _,raw=labels(m,side,np.ones_like(side),delay=d)
            np.testing.assert_allclose(raw[2-d],[-.0044,-.0036])
            self.assertTrue(np.isnan(raw[-H-d:]).all())
            _,raw=labels(m,side,np.ones_like(side),cost=2.,delay=d)
            np.testing.assert_allclose(raw[2-d],[-.0088,-.0078])
