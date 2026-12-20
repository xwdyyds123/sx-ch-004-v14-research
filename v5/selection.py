"""V5 policy schedules. Scoring uses only the 24 months preceding each decision."""
import numpy as np
import pandas as pd

from market import DAYS
from strategies import FAMILY_CONFIGS, CONFIG_IDS
from v1_search import SPANS, WINDOWS, sharpe
from v2.selection import allocations, pick
from v3.study import BLEND_A


def confirm(held, previous, chosen, scores):
    result = chosen.copy()
    for family, cid in chosen.items():
        old = held.get(family)
        if old and scores[old] > 0 and previous.get(family) != cid:
            result[family] = old
    return result


def paired(scores):
    enabled = []
    for ids in FAMILY_CONFIGS.values():
        positive = [c for c in ids if scores.get(c, 0.) > 0]
        if positive:
            enabled.append(sorted(positive, key=lambda c: (-scores[c], c))[:2])
    return {c: 1./(len(enabled)*len(group)) for group in enabled for c in group}


def matched(turn, exposure, ref_turn, ref_exposure):
    return (ref_turn > 0 and ref_exposure > 0 and
            abs(turn/ref_turn-1) <= .1+1e-12 and abs(exposure/ref_exposure-1) <= .1+1e-12)


def weights(chosen, r, exp, adaptive=True):
    ids = list(chosen.values())
    if not ids:
        return {}
    equal = np.full(len(ids), 1./len(ids))
    if not adaptive:
        return dict(zip(ids, equal))
    rr = np.array([r[c] for c in ids])
    xx = np.array([exp[c] for c in ids])
    if np.all(rr.std(axis=1) > 0):
        inv = allocations(rr, xx)["C"]
    else:
        # A frozen config can go inactive. Its budget stays in the equal allocation.
        return dict(zip(ids, equal))
    return dict(zip(ids, BLEND_A*equal + (1-BLEND_A)*inv))


def mix(pool, allocation, i, j):
    out = np.zeros_like(pool["T01"][i:j])
    for cid, weight in allocation.items():
        out += weight*pool[cid][i:j]
    return out


def trimmed(r, edges, best):
    parts = []
    for a, b in zip(edges, edges[1:]):
        dates = DAYS[a:b]
        values = r[a-edges[0]:b-edges[0]]
        keep = dates.strftime("%Y-%m") != best
        parts.append(sharpe(values[keep]))
    return np.nanmedian(parts) if np.isfinite(parts).sum() >= 3 else np.nan


def schedules(run, pool, start):
    plans, decisions, scores_out, changes = {}, [], [], []
    previous, held, last = {}, {}, {}
    standalone = {c: run(pool[c], start)[0] for c in CONFIG_IDS}
    spans = [(i, j) for i, j in SPANS if i >= start]
    for k, (i, j) in enumerate(spans):
        details = []
        chosen, _, r, exp = pick(run, pool, i, False, details)
        scores = {row[1]: row[-1] if r[row[1]].std() > 0 else np.nan for row in details}
        month = DAYS[i].strftime("%Y-%m")
        held = confirm(held, previous, chosen, scores)
        current = weights(chosen, r, exp)
        if k == 0:
            first, fixed = chosen.copy(), current
        if k % 3 == 0:
            quarterly = current
        if k % 6 == 0:
            semi = current
        variants = dict(monthly=current, fixed=fixed, fixed_blend=weights(first, r, exp),
                        fixed_equal=weights(first, r, exp, False), monthly_equal=weights(chosen, r, exp, False),
                        all_equal={c: 1./len(CONFIG_IDS) for c in CONFIG_IDS},
                        quarterly=quarterly, semi=semi, confirm=weights(held, r, exp), pair=paired(scores))
        for name, allocation in variants.items():
            if name not in plans:
                plans[name] = np.zeros_like(pool["T01"])
            plans[name][i:j] = mix(pool, allocation, i, j)
            decisions.append(dict(month=month, policy=name, **allocation))
        if k:
            changed = {f: (previous.get(f, "-")+"->"+chosen.get(f, "-"))
                       for f in FAMILY_CONFIGS if previous.get(f) != chosen.get(f)}
            changes.append((i, j, last, weights(previous, r, exp), changed))

        # Ex-post diagnostics are kept out of all policies.
        edges = WINDOWS[i][1]
        dates = DAYS[edges[0]:i].strftime("%Y-%m")
        for c, value in scores.items():
            validation = pd.Series(1+r[c], index=dates)
            best = validation.groupby(level=0).prod().idxmax()
            path = standalone[c]
            scores_out.append(dict(month=month, family=c[0], cid=c, score=value,
                                   winner=chosen.get(c[0]) == c, best_month=best,
                                   trimmed=trimmed(r[c], edges, best),
                                   next_return=path[j-start]/path[i-start]-1))
        previous, last = chosen, current
    return plans, pd.DataFrame(decisions).fillna(0.), pd.DataFrame(scores_out), changes
