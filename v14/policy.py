"""V14: V6 structure (no state) + weak-family pruning (drop confirmed family if score<TH)."""
from __future__ import annotations
import numpy as np
from market import DAYS, SCORE
from strategies import FAMILY_CONFIGS
from v1_search import SPANS, WINDOWS
from v2.selection import pick, allocations
from v6.policy import combine, reversal, liquidate

SHARE, EQUAL, MONTHS = 0.5, 0.4, 2
TH = 0.25


def select(run, pool, signal, *, start=SCORE, share=SHARE, equal=EQUAL, months=MONTHS):
    n, ncols = pool["T01"].shape
    plans = {k: np.zeros((n, ncols)) for k in
             ("joint", "no_selection", "no_adaptive", "no_state", "bstar_parent")}
    held, leaders = {}, []
    for i, j in SPANS:
        if i < start:
            continue
        detail = []
        top, _, r, exp = pick(run, pool, i, False, detail)
        scores = {row[1]: row[-1] if r[row[1]].std() > 0 else np.nan for row in detail}
        leaders.append(top)
        conf = top.copy()
        for f, cid in top.items():
            old = held.get(f)
            streak = len(leaders) >= months and all(x.get(f) == cid for x in leaders[-months:])
            if old and old != cid and not streak:
                conf[f] = old
        held = conf
        core = [c for c in conf.values() if scores.get(c, 0.0) >= TH] or list(conf.values())
        if core:
            w = allocations(np.array([r[c] for c in core]), np.array([exp[c] for c in core]))["C"]
            wb = {c: equal / len(core) + (1 - equal) * float(w[k]) for k, c in enumerate(core)}
            for c in core:
                plans["joint"][i:j] += wb[c] * pool[c][i:j]
                plans["no_adaptive"][i:j] += (1.0 / len(core)) * pool[c][i:j]
        plans["no_selection"][i:j] = sum(pool[c][i:j] for ids in FAMILY_CONFIGS.values()
                                         for c in ids) / 20.0
    plans["joint"] = combine(plans["joint"], signal, share)
    plans["no_selection"] = combine(plans["no_selection"], signal, share)
    plans["no_adaptive"] = combine(plans["no_adaptive"], signal, share)
    plans["no_state"] = plans["joint"].copy()
    return plans
