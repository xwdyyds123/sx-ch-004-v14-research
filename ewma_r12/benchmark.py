"""Priority research benchmark. Do not import the earlier trial's fitted outputs."""
import numpy as np
import pandas as pd

from market import DAYS, PX, SCORE
from v1_kernel import inputs
from v8.policy import liquidate


def risk_inputs(m):
    r = pd.DataFrame(m.bars[:, :, PX], index=DAYS, columns=m.ids).ffill().pct_change(fill_method=None)
    lag = r.pow(2).shift(1)
    ratio = lag.ewm(halflife=14, adjust=True).mean() / lag.rolling(60).mean().clip(lower=1e-14)
    return inputs(m)[7], ratio.to_numpy().clip(1e-14)


def ewma(plan, calendar, risk, delay=False):
    target = liquidate(plan, calendar, int(delay))
    cov, ratio = risk
    w = target[SCORE:]

    def vol(v):
        return np.sqrt(np.maximum(0, np.einsum('ti,tij,tj->t', v, cov[SCORE:], v)))

    fast = vol(w * np.sqrt(ratio[SCORE:]))
    size = np.divide(vol(w), fast, out=np.ones_like(fast), where=fast > 1e-14).clip(.65, 1.)
    if not np.isfinite(size).all():
        raise ValueError('nonfinite risk multiplier')
    target[SCORE:] *= size[:, None]
    return target, size
