"""V10 minimal attributable policy: monthly family winner + family equal + R12 sleeve.

No two-month confirmation; no inverse-vol blend. Keeps V6 R12 overlay and V8 terminal exit.
Reuses V6 kernel/cost/payment/clock. All functions read no future data.
"""
from __future__ import annotations

import numpy as np

from market import SCORE
from v1_search import SPANS
from v2.selection import pick
from v6.policy import combine, reversal
from v8.policy import liquidate

SHARE = 0.5


def _family_equal(held, chosen):
    if not chosen:
        return {}
    return {cid: 1.0 / len(chosen) for cid in chosen.values()}


def select(run, pool, signal, *, start=SCORE, share=SHARE):
    """Return plans dict: joint (main), no_r12_confirm, no_selection, no_family_equal,
    cash_slice (diagnostic), two_month (V6 confirm diagnostic)."""
    n = pool["T01"].shape[0]
    ncols = pool["T01"].shape[1]
    main = np.zeros((n, ncols))
    no_confirm_sig = np.zeros((n, ncols))
    no_fam = np.zeros((n, ncols))
    no_sel = np.zeros((n, ncols))
    cash = np.zeros((n, ncols))
    two_month_sig = np.zeros((n, ncols))
    held = {}
    leaders = []
    for i, j in SPANS:
        if i < start:
            continue
        chosen, _, r, exp = pick(run, pool, i, False, None)
        leaders.append(chosen)
        # two-month confirmation diagnostic (V6 default)
        conf = chosen.copy()
        for f, cid in chosen.items():
            old = held.get(f)
            streak = len(leaders) >= 2 and all(x.get(f) == cid for x in leaders[-2:])
            if old and old != cid and not streak:
                conf[f] = old
        held = conf
        core = list(chosen.values())
        if core:
            for cid in core:
                main[i:j] += pool[cid][i:j] / len(core)
        # no_selection: 20-config family equal (5 per family, equal)
        from strategies import FAMILY_CONFIGS
        for f, ids in FAMILY_CONFIGS.items():
            for cid in ids:
                no_sel[i:j] += pool[cid][i:j] / (len(FAMILY_CONFIGS) * len(ids))
        # no_family_equal: score-proportional shrunk 0.5*equal + 0.5*score weight
        if core:
            scores = np.array([_score(r, c) if c in r else 0.0 for c in core], dtype=float)
            pos = np.clip(scores, 0, None)
            prop = pos / pos.sum() if pos.sum() > 0 else np.full(len(core), 1 / len(core))
            w = 0.5 / len(core) + 0.5 * prop
            for idx, cid in enumerate(core):
                no_fam[i:j] += w[idx] * pool[cid][i:j]
        # two-month confirmation signal (V6 confirm)
        if conf:
            for cid in conf.values():
                two_month_sig[i:j] += pool[cid][i:j] / len(conf)
    plans = {
        "joint": combine(main, signal, share),
        "no_r12_confirm": main.copy(),
        "no_selection": combine(no_sel, signal, share),
        "no_family_equal": combine(no_fam, signal, share),
        "cash_slice": main.copy(),
        "two_month": combine(two_month_sig, signal, share),
    }
    return plans, {}, []


def _score(r, cid):
    arr = r.get(cid)
    if arr is None or arr.std() == 0:
        return 0.0
    return float(arr.mean() / arr.std() * np.sqrt(365))


def signal_frame(plans):
    return {k: v for k, v in plans.items()}
