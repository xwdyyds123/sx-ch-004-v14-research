"""V9 pre-registered allocation rule: k=0.5 equal + active-day inverse vol (k=0.6/0.7 diagnostics only)."""
import numpy as np

import v5.selection as V5
import v6.policy as _v6_policy
import v6.study as _v6_study
from v2.selection import allocations

K_BLEND = 0.5


def make_weights(k=K_BLEND):
    def weights(chosen, r, exp, adaptive=True):
        ids = list(chosen.values())
        if not ids:
            return {}
        equal = [1.0 / len(ids)] * len(ids)
        if not adaptive:
            return dict(zip(ids, equal))
        rr = np.array([r[c] for c in ids])
        xx = np.array([exp[c] for c in ids])
        if np.all(rr.std(axis=1) > 0):
            inv = allocations(rr, xx)["C"]
            blended = [k * e + (1.0 - k) * float(v) for e, v in zip(equal, inv)]
        else:
            blended = equal
        total = sum(blended)
        return dict(zip(ids, [v / total for v in blended]))
    return weights


def install(k=K_BLEND):
    weights = make_weights(k)
    _v6_policy.weights = weights
    V5.weights = weights
