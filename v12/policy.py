"""V12: V6 structure + light high-vol-only state module (no directional tilt).

State: for each scoring month, threshold = median of SPY 60-natural-day rolling
annualized vol over the previous 24 months; if current (prior-day) 60d vol >=
threshold -> high-vol state, all enabled family signals x0.75; else x1.0.
No directional R/T/X tilt, no extra cash timing. Everything else = V6 + V8 exit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from market import DAYS, SCORE, PX
from v1_search import SPANS, WINDOWS, FIRST
from v2.selection import pick
from v6.policy import combine, choose, reversal, liquidate

SHARE, EQUAL, MONTHS = 0.5, 0.4, 2


def high_vol_flags(m):
    """Boolean high-vol flag per day segment (prior-day 60d SPY vol vs prior 24m median)."""
    px = pd.DataFrame(m.bars[:, :, PX], columns=m.ids).ffill()
    price = px.SPY if "SPY" in px else (1 + px.iloc[:, 2:].pct_change().mean(axis=1)).cumprod()
    vol = price.pct_change().rolling(60).std(ddof=1).shift()
    flags = np.zeros(len(DAYS), dtype=bool)
    for i, j in SPANS:
        if i < FIRST:
            continue
        begin = WINDOWS[i][0]
        window = vol.iloc[begin:i]
        if not np.isfinite(window.dropna()).any():
            continue
        thr = float(window.median())
        flags[i:j] = (vol.iloc[i:j] >= thr).to_numpy()
    flags = pd.Series(flags).fillna(False).to_numpy()
    return flags


def _weights(ids, r, exp):
    from v5.selection import weights as w5
    return w5(dict(enumerate(ids)), r, exp)


def select(run, pool, signal, *, start=SCORE, share=SHARE, equal=EQUAL, months=MONTHS):
    n, ncols = pool["T01"].shape
    m = _market()
    hv = high_vol_flags(m)
    plans = {k: np.zeros((n, ncols)) for k in
             ("parent_state", "parent_nostate", "no_sel_state", "no_sel_nostate",
              "no_adapt_state", "no_adapt_nostate", "monthly_state", "monthly_nostate")}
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
        scale = np.where(hv[i:j], 0.75, 1.0)[:, None]
        base_blend = np.zeros((j - i, ncols))
        base_eq = np.zeros((j - i, ncols))
        for f, cid in fams:
            base_blend += w_blend[cid] * pool[cid][i:j]
            base_eq += w_eq[cid] * pool[cid][i:j]
        plans["parent_nostate"][i:j] = base_blend
        plans["parent_state"][i:j] = base_blend * scale
        plans["no_adapt_nostate"][i:j] = base_eq
        plans["no_adapt_state"][i:j] = base_eq * scale
        # no_selection: 20-config family equal
        from strategies import FAMILY_CONFIGS
        ns = sum(pool[cid][i:j] for ids in FAMILY_CONFIGS.values() for cid in ids) / 20.0
        plans["no_sel_nostate"][i:j] = ns
        plans["no_sel_state"][i:j] = ns * scale
    plans["joint"] = combine(plans["parent_state"], signal, share)
    plans["no_state"] = combine(plans["parent_nostate"], signal, share)
    plans["no_selection"] = combine(plans["no_sel_state"], signal, share)
    plans["no_adaptive"] = combine(plans["no_adapt_state"], signal, share)
    plans["cash_slice"] = combine(plans["parent_nostate"], np.zeros_like(signal), share)
    plans["confirm"] = plans["parent_nostate"].copy()
    plans["no_confirm"] = combine(plans["parent_state"], signal, share)
    return plans


def _market():
    from market import Market, DATA
    return Market.load(DATA / "market.npz")
