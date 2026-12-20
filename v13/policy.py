"""V13: V6 structure + symmetric state module (low-vol up-weight, high-vol down-weight)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from market import DAYS, SCORE, PX
from v1_search import SPANS, WINDOWS, FIRST
from v2.selection import pick
from v6.policy import combine, choose, reversal, liquidate

SHARE, EQUAL, MONTHS = 0.5, 0.4, 2
UP, DOWN = 1.15, 0.75
P_HIGH, P_LOW = 0.70, 0.30


def state_scale(m):
    """Per-day multiplier: 1.15 low-vol (<=30th pct), 0.75 high-vol (>=70th pct), else 1.0."""
    px = pd.DataFrame(m.bars[:, :, PX], columns=m.ids).ffill()
    price = px.SPY if "SPY" in px else (1 + px.iloc[:, 2:].pct_change().mean(axis=1)).cumprod()
    vol = price.pct_change().rolling(60).std(ddof=1).shift()
    scale = np.ones(len(DAYS))
    for i, j in SPANS:
        if i < FIRST:
            continue
        begin = WINDOWS[i][0]
        window = vol.iloc[begin:i].dropna()
        if len(window) < 20:
            continue
        hi, lo = float(window.quantile(P_HIGH)), float(window.quantile(P_LOW))
        v = vol.iloc[i:j].to_numpy()
        s = np.ones(len(v))
        s[v >= hi] = DOWN
        s[v <= lo] = UP
        scale[i:j] = s
    return scale


def _weights(ids, r, exp):
    from v5.selection import weights as w5
    return w5(dict(enumerate(ids)), r, exp)


def select(run, pool, signal, *, start=SCORE, share=SHARE, equal=EQUAL, months=MONTHS):
    n, ncols = pool["T01"].shape
    m = _market()
    sc = state_scale(m)
    plans = {k: np.zeros((n, ncols)) for k in
             ("parent_state", "parent_nostate", "no_sel_state", "no_sel_nostate",
              "no_adapt_state", "no_adapt_nostate")}
    held, leaders = {}, []
    for i, j in SPANS:
        if i < start:
            continue
        top, _, r, exp = pick(run, pool, i, False, None)
        leaders.append(top)
        chosen = top.copy()
        for f, cid in top.items():
            old = held.get(f)
            streak = len(leaders) >= months and all(x.get(f) == cid for x in leaders[-months:])
            if old and old != cid and not streak:
                chosen[f] = old
        held = chosen
        fams = list(chosen.items())
        core = [cid for _, cid in fams]
        w = _weights(core, r, exp)
        w_blend = {cid: EQUAL / len(core) + (1 - EQUAL) * w.get(cid, 0.0) for cid in core}
        w_eq = {cid: 1.0 / len(core) for cid in core}
        s = sc[i:j][:, None]
        base_blend = np.zeros((j - i, ncols)); base_eq = np.zeros((j - i, ncols))
        for f, cid in fams:
            base_blend += w_blend[cid] * pool[cid][i:j]
            base_eq += w_eq[cid] * pool[cid][i:j]
        plans["parent_nostate"][i:j] = base_blend
        plans["parent_state"][i:j] = base_blend * s
        plans["no_adapt_nostate"][i:j] = base_eq
        plans["no_adapt_state"][i:j] = base_eq * s
        from strategies import FAMILY_CONFIGS
        ns = sum(pool[cid][i:j] for ids in FAMILY_CONFIGS.values() for cid in ids) / 20.0
        plans["no_sel_nostate"][i:j] = ns
        plans["no_sel_state"][i:j] = ns * s
    plans["joint"] = combine(plans["parent_state"], signal, share)
    plans["no_state"] = combine(plans["parent_nostate"], signal, share)
    plans["no_selection"] = combine(plans["no_sel_state"], signal, share)
    plans["no_adaptive"] = combine(plans["no_adapt_state"], signal, share)
    plans["cash_slice"] = combine(plans["parent_nostate"], np.zeros_like(signal), share)
    plans["confirm"] = plans["parent_nostate"].copy()
    plans["no_confirm"] = plans["joint"].copy()
    return plans


def _market():
    from market import Market, DATA
    return Market.load(DATA / "market.npz")
