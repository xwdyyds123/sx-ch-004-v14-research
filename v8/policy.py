"""V8 execution rule: uniform terminal ETF liquidation over the last five sessions."""
import numpy as np

from market import SESSION


def liquidate(plan, calendar, delay=0, exit_sessions=5):
    out = plan.copy()
    sessions = np.flatnonzero(calendar[:, SESSION])
    cut = sessions[-int(exit_sessions) - int(delay)]
    out[cut:, 2:] = 0.0
    out[len(out) - 1 - int(delay):, :2] = 0.0
    return out
