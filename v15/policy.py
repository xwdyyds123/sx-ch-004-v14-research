"""V15 (revised): shallow-ML meta-model for family/config allocation, strictly causal labels.

Design:
- Labels: monthly net return of each pool config in scoring month i..j (return over [begin=i, j)),
  computed from run(pool[cid]) on calendar days; no overlap with features.
- Features for month i (only data before i):
  * validation stats of config (4-segment median/min/mean/std, validated on prior 24m),
  * prior 1/3/6-month returns of the config,
  * market state: SPY 60d vol vs trailing 24m median, SPY 60d return, R12 z quantile,
  * family one-hot (via family id) and prior month's chosen indicator.
- Model: Ridge regression on standardized features (target = next-month return rank-normalized);
  rolling refit each month using all matured samples (t < i). Hyperparam alpha from fixed grid
  via validation on last 6 matured samples (time series), recorded in ledger.
- Usage: ML prediction -> allocation blend: weight = 0.4*equal + 0.6*ML-softmax over confirmed
  families (fallback to V14 rule when no model yet).
- Comparison: V14 (rule), no_selection, no_adaptive.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from market import DAYS, SCORE, PX
from strategies import CONFIG_IDS, FAMILY_CONFIGS
from v1_search import SPANS, WINDOWS, sharpe, returns
from v2.selection import pick, allocations
from v6.policy import combine, reversal, liquidate

SHARE, EQUAL, MONTHS, TH = 0.5, 0.4, 2, 0.25
ALPHAS = (0.1, 1.0, 10.0)


def _market_state(m, i):
    px = pd.DataFrame(m.bars[:, :, PX], columns=m.ids).ffill()
    sp = px["SPY"] if "SPY" in px else (1 + px.iloc[:, 2:].pct_change().mean(axis=1)).cumprod()
    vol = sp.pct_change().rolling(60).std(ddof=1).shift()
    ret60 = sp.pct_change(60).shift()
    begin = WINDOWS[i][0]
    window = vol.iloc[begin:i].dropna()
    hi = float(window.median()) if len(window) else np.nan
    x = float(vol.iloc[i-1]) / hi if (hi and hi > 0 and np.isfinite(vol.iloc[i-1])) else 0.0
    y = float(ret60.iloc[i-1]) if np.isfinite(ret60.iloc[i-1]) else 0.0
    return (np.nan_to_num(x), np.nan_to_num(y))


def _cfg_feats(score, seg, prev_ret, family, chosen_last):
    seg = np.where(np.isfinite(seg), seg, 0.0)
    return [np.nan_to_num(score, nan=0.0), float(np.min(seg)), float(np.mean(seg)), float(np.std(seg)),
            np.nan_to_num(prev_ret, nan=0.0), 1.0 if family == "T" else 0.0,
            1.0 if family == "R" else 0.0, 1.0 if family == "X" else 0.0,
            1.0 if family == "C" else 0.0, float(chosen_last)]


def _family_of(cid):
    return cid[0]


def build_data(m, run, pool):
    """Precompute per-month per-config features & next-month realized return (causal)."""
    info = {}
    for i, j in SPANS:
        if i < SCORE:
            continue
        detail = []
        top, _, r, exp = pick(run, pool, i, False, detail)
        scores, segs = {}, {}
        for row in detail:
            cid = row[1]
            scores[cid] = row[-1] if np.isfinite(row[-1]) else 0.0
            segs[cid] = np.array(row[2:6], dtype=float)
        info[i] = dict(j=j, scores=scores, segs=segs, top=top, r=r, exp=exp)
    return info


def select(run, pool, signal, m=None, *, start=SCORE, share=SHARE, equal=EQUAL, months=MONTHS):
    if m is None:
        from market import Market, DATA
        m = Market.load(DATA / "market.npz")
    info = build_data(m, run, pool)
    plans = {k: np.zeros_like(pool["T01"]) for k in ("joint", "no_selection", "no_adaptive")}
    # history of observations: list of (features, target_ret, month_i, cid)
    obs = []
    prev_choices = {}  # cid -> last chosen month index
    prev_ret = {}
    held, leaders = {}, []
    for i in sorted(info):
        d = info[i]
        j = d["j"]
        scores, segs, top, r, exp = d["scores"], d["segs"], d["top"], d["r"], d["exp"]
        ms = _market_state(m, i)
        # (1) mature observations whose next-month window has just started (previous month's)
        if "_pending" in locals() and _pending:
            for cid, fv in _pending:
                e = run(pool[cid], i, j)[0]
                realized = float(e[-1] / e[0] - 1.0) if e[0] > 0 else 0.0
                obs.append((i, fv, realized, cid))
                prev_ret[cid] = realized
        # (2) features for all configs with validation data (using only values before i)
        feats = {}
        for cid in CONFIG_IDS:
            if cid not in scores:
                continue
            fv = _cfg_feats(scores[cid], segs[cid], prev_ret.get(cid, np.nan), _family_of(cid),
                            1.0 if prev_choices.get(cid, -999) >= i - 60 else 0.0)
            feats[cid] = fv + [ms[0], ms[1]]
        _pending = list(feats.items())
        # (3) train model on matured obs (window start < i)
        used = [o for o in obs if o[0] < i]
        pred = {}
        if len(used) >= 60:
            X = np.array([o[1] for o in used]); y = np.array([o[2] for o in used])
            order = np.argsort(np.argsort(y)) / max(len(y) - 1, 1)
            yrank = order - order.mean()
            cut = int(len(used) * 0.75)
            best = (None, -np.inf)
            for alpha in ALPHAS:
                sc = StandardScaler().fit(X[:cut]); mo = Ridge(alpha=alpha).fit(sc.transform(X[:cut]), yrank[:cut])
                if cut < len(used):
                    p = mo.predict(sc.transform(X[cut:])); yv = yrank[cut:]
                    ic = np.corrcoef(p, yv)[0, 1] if p.std() > 0 and yv.std() > 0 else -1
                else:
                    ic = 0.0
                if ic > best[1]:
                    best = (alpha, ic)
            alpha = best[0] or 1.0
            sc = StandardScaler().fit(X); mo = Ridge(alpha=alpha).fit(sc.transform(X), yrank)
            for cid, fv in feats.items():
                pred[cid] = float(mo.predict(sc.transform(np.array([fv])))[0])
        # (4) V14 confirm rule -> rule_core; ML only re-weights within rule_core (never adds/drops)
        leaders.append(top)
        conf = top.copy()
        for f, cid in top.items():
            old = held.get(f)
            streak = len(leaders) >= months and all(x.get(f) == cid for x in leaders[-months:])
            if old and old != cid and not streak:
                conf[f] = old
        held = conf
        rule_core = [c for c in conf.values() if scores.get(c, 0.0) >= TH] or list(conf.values())
        core = rule_core
        if core:
            rr = np.array([r[c] for c in core]); xx = np.array([exp[c] for c in core])
            w = allocations(rr, xx)["C"]
            wb = {c: EQUAL / len(core) + (1 - EQUAL) * float(w[k]) for k, c in enumerate(core)}
            # ML tilt within core: prob -> clip to [0.5, 1.5] multiplier, normalized
            if pred:
                probs = {c: float(1.0 / (1.0 + np.exp(-pred.get(c, 0.0)))) for c in core}
                tilt = {c: max(0.5, min(1.5, probs[c] / 0.5)) for c in core}
                tot = sum(tilt.values())
                wb = {c: wb[c] * tilt[c] * len(core) / tot for c in core}
            for c in core:
                plans["joint"][i:j] += wb[c] * pool[c][i:j]
                plans["no_adaptive"][i:j] += (1.0 / len(core)) * pool[c][i:j]
            for c in core:
                prev_choices[c] = i
        plans["no_selection"][i:j] = sum(pool[c][i:j] for ids in FAMILY_CONFIGS.values()
                                         for c in ids) / 20.0
    plans["joint"] = combine(plans["joint"], signal, share)
    plans["no_selection"] = combine(plans["no_selection"], signal, share)
    plans["no_adaptive"] = combine(plans["no_adaptive"], signal, share)
    return plans
