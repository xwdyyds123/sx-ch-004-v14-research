"""V11: V6 policy + V2 state module; official §5.3 three ablations prespecified."""
from __future__ import annotations

import numpy as np

from market import DAYS, SCORE
from strategies import FAMILY_CONFIGS, CONFIG_IDS
from v1_search import SPANS, WINDOWS
from v2.selection import pick, states, state_adjust
from v6.policy import combine, choose, reversal, liquidate

SHARE = 0.5
EQUAL = 0.4


def _mix(pool, allocation, i, j):
    out = np.zeros_like(pool["T01"][i:j])
    for cid, w in allocation.items():
        out += w * pool[cid][i:j]
    return out


def _weights(chosen_ids, r, exp):
    ids = list(chosen_ids)
    if not ids:
        return {}
    from v5.selection import weights as w5
    return w5(dict(enumerate(ids)), r, exp)


def _apply_state(signal, families, state_ij):
    """signal[months, assets] for one month; families list aligned with core families."""
    out = np.zeros_like(signal)
    for idx, (family, block) in enumerate(families):
        out += state_adjust(block, family, state_ij)
    return out


def select(run, pool, signal, *, start=SCORE, share=SHARE, equal=EQUAL, months=2):
    """Return plans: joint (V6 policy + state), no_selection, no_state, no_adaptive,
    plus diagnostics: no_confirm (V6 自选), equal_alloc_v6, cash_slice, confirm, monthly."""
    n = pool["T01"].shape[0]
    ncols = pool["T01"].shape[1]
    state_full = states(_m_from_pool(pool))

    def st(i, j):
        return state_full[i:j]

    plans = {k: np.zeros((n, ncols)) for k in
             ("parent_state", "parent_nostate", "no_sel_state", "no_sel_nostate",
              "no_adapt_state", "no_adapt_nostate", "confirm_parent_state",
              "confirm_parent_nostate", "monthly_state", "monthly_nostate",
              "winner_state", "winner_nostate")}
    held = {}
    leaders = []
    for i, j in SPANS:
        if i < start:
            continue
        top, _, r, exp = pick(run, pool, i, False, None)
        leaders.append(top)
        held_now = choose(held, leaders, top, months) if False else _confirm(held, leaders, top, r)
        held = held_now
        # monthly (no confirm) uses top; confirm uses held
        for tag, chosen in (("confirm", held), ("monthly", top)):
            if not chosen:
                continue
            fams = list(chosen.items())
            core = [cid for _, cid in fams]
            w = _weights(core, r, exp)
            # parent blend: 40% equal + 60% active inv vol (V6)
            w_blend = {}
            for k, cid in enumerate(core):
                w_blend[cid] = EQUAL / len(core) + (1 - EQUAL) * w.get(cid, 0.0)
            # no_adaptive: fixed equal
            w_eq = {cid: 1.0 / len(core) for cid in core}
            base_blend = np.zeros((j - i, ncols))
            base_eq = np.zeros((j - i, ncols))
            state_blend = np.zeros((j - i, ncols))
            state_eq = np.zeros((j - i, ncols))
            for f, cid in fams:
                blk = pool[cid][i:j]
                base_blend += w_blend[cid] * blk
                base_eq += w_eq[cid] * blk
                state_blend += state_adjust(w_blend[cid] * blk, f, st(i, j))
                state_eq += state_adjust(w_eq[cid] * blk, f, st(i, j))
            if tag == "confirm":
                plans["parent_state"][i:j] = state_blend
                plans["parent_nostate"][i:j] = base_blend
                plans["no_adapt_state"][i:j] = state_eq
                plans["no_adapt_nostate"][i:j] = base_eq
                plans["winner_state"][i:j] = state_adjust(pool[list(chosen.values())[0]][i:j] if chosen else 0 * base_blend, "T", st(i, j))
            else:
                plans["monthly_state"][i:j] = state_blend
                plans["monthly_nostate"][i:j] = base_blend

        # no_selection: all 20 configs family equal (5 per family), with and without state
        blocks_state = []
        blocks_no = []
        for f, ids in FAMILY_CONFIGS.items():
            blk = sum(pool[cid][i:j] for cid in ids) / (len(FAMILY_CONFIGS) * len(ids))
            blocks_state.append((f, blk))
            blocks_no.append((f, blk))
        no_sel_no = sum(b for _, b in blocks_no)
        no_sel_st = sum(state_adjust(b, f, st(i, j)) for f, b in blocks_state)
        plans["no_sel_nostate"][i:j] = no_sel_no
        plans["no_sel_state"][i:j] = no_sel_st

    plans["joint"] = combine(plans["parent_state"], signal, share)
    plans["no_state"] = combine(plans["parent_nostate"], signal, share)
    plans["no_selection"] = combine(plans["no_sel_state"], signal, share)
    plans["no_adaptive"] = combine(plans["no_adapt_state"], signal, share)
    plans["no_confirm"] = combine(plans["monthly_state"], signal, share)
    plans["cash_slice"] = combine(plans["parent_nostate"], np.zeros_like(signal), share)
    plans["confirm"] = plans["parent_nostate"].copy()
    plans["monthly"] = combine(plans["monthly_nostate"], signal, share) if False else plans["monthly_nostate"].copy()
    plans["equal_alloc_v6"] = combine(plans["no_adapt_nostate"], signal, share)
    return plans, {}, []


def _confirm(held, leaders, top, r):
    months = 2
    chosen = top.copy()
    for f, cid in top.items():
        old = held.get(f)
        streak = len(leaders) >= months and all(x.get(f) == cid for x in leaders[-months:])
        if old and old != cid and not streak:
            chosen[f] = old
    return chosen


def _m_from_pool(pool):
    """states() only needs m.bars/m.ids for SPY vol/direction; derive from a light Market."""
    from market import Market, DATA
    return Market.load(DATA / "market.npz")
