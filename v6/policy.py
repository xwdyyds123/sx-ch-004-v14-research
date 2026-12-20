"""Frozen trial 4ac18db. Only the two perpetual columns receive the R12 overlay."""
import numpy as np
import pandas as pd

from market import DAYS, SCORE, PX, SESSION
from v1_search import SPANS, WINDOWS
from v2.selection import pick
from v5.selection import weights, mix


def reversal(m, period=5):
    close = pd.DataFrame(m.bars[:, :2, PX]).shift()
    r = close.pct_change(fill_method=None)
    sd = r.rolling(20).std().shift()
    z = -r/sd.where(sd != 0)
    ref = z.shift().rolling(120, min_periods=100)
    side = (z > ref.quantile(.8)).astype(float) - (z < ref.quantile(.2)).astype(float)
    refresh = (side.index-SCORE) % period == 0
    t = np.zeros(m.bars.shape[:2])
    t[:, :2] = .1*side[refresh].reindex(side.index, method="ffill").fillna(0).to_numpy()
    return t


def combine(parent, signal, share=.5):
    out = parent.copy()
    out[:, :2] = (1-share)*parent[:, :2] + share*signal[:, :2]
    return out


def liquidate(plan, calendar, delay=0):
    out = plan.copy()
    last = np.flatnonzero(calendar[:, SESSION])[-1-int(delay)]
    out[last:, 2:] = 0.
    out[len(out)-1-delay:, :2] = 0.
    return out


def choose(held, leaders, score, months):
    chosen = leaders[-1].copy()
    for family, cid in chosen.items():
        old = held.get(family)
        streak = len(leaders) >= months and all(x.get(family) == cid for x in leaders[-months:])
        if old and score[old] > 0 and not streak:
            chosen[family] = old
    return chosen


def select(run, pool, signal, *, start=SCORE, share=.5, equal=.4, months=2,
           vectors=False, controls=False):
    parent = np.zeros_like(signal)
    original = np.zeros_like(signal)
    flat = np.zeros_like(signal)
    leaders, history, records, held = [], [], [], {}
    for i, j in SPANS:
        if i < start:
            continue
        detail = []
        top, _, r, exp = pick(run, pool, i, False, detail)
        scores = {row[1]: row[-1] if r[row[1]].std() > 0 else np.nan for row in detail}
        leaders.append(top)
        held = choose(held, leaders, scores, months)
        w = weights(held, r, exp)
        if equal != .4:
            w = {k: equal/len(w)+(1-equal)*(v-.4/len(w))/.6 for k, v in w.items()}
        parent[i:j] = mix(pool, w, i, j)
        if vectors:
            begin = WINDOWS[i][0]
            history.append(combine(mix(pool, w, begin, i), signal[begin:i], share))
        if controls:
            original[i:j] = mix(pool, weights(top, r, exp), i, j)
            flat[i:j] = mix(pool, weights(held, r, exp, False), i, j)
            records.extend(dict(month=DAYS[i].strftime("%Y-%m"), cid=k, score=v,
                                top=k in top.values(), weight=w.get(k, 0.)) for k, v in scores.items())
    plans = {"joint": combine(parent, signal, share)}
    if controls:
        from v3.audit import equal_pool
        plans.update(confirm=parent, monthly=original, no_confirm=combine(original, signal, share),
                     no_selection=combine(equal_pool(pool), signal, share),
                     equal_alloc=combine(flat, signal, share),
                     cash_slice=combine(parent, np.zeros_like(signal), share))
    return plans, records, history
