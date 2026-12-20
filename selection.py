"""Monthly rolling selection and composite targets (F0 §4).

For a scoring month m the training window is [m-24m, m): the first 12 months
initialise state and the last 12 months split into four consecutive 3-month
validation segments. Each of the 20 pool configs is replayed through the same
accounts/risk rules over the full 24-month window; its score is the median of
its computable segment net Sharpes, eligible only with >=3 computable segments
and score > 0. Per family the highest-scoring eligible config is chosen (ties
by fixed config id order). Enabled families are allocated by inverse
volatility of their validation daily net returns (zero vol -> no allocation;
all zero -> NO_TRADE). The same scores pick the single best config used by the
same-budget training-winner baseline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from baselines import PAY_LAG_ASSUMPTION, window_rows
from market import DAYS
from metrics import annualized_sharpe
from replay import run
from risk import RiskOverlay
from strategies import CONFIG_IDS, FAMILY_CONFIGS, StrategyBook

CAPITAL = 10_000.0
VALID_OFFSETS = (12, 9, 6, 3, 0)


def _stamp(month):
    stamp = pd.Timestamp(month)
    stamp = stamp.tz_localize("UTC") if stamp.tz is None else stamp.tz_convert("UTC")
    if stamp.day != 1 or stamp != stamp.normalize():
        raise ValueError("month must be the first UTC instant of a month")
    return stamp


def validation_edges(month):
    """Rows of validation boundaries m-12, m-9, m-6, m-3, m (five rows)."""
    stamp = _stamp(month)
    return [int(DAYS.get_loc(stamp - pd.DateOffset(months=o))) for o in VALID_OFFSETS]


def run_with_targets(market, target_fn, start, stop, *, capital=CAPITAL,
                     overlay_kwargs=None, etf_kwargs=None, perp_kwargs=None,
                     observer=None, delay=0):
    """Replay a target-weight callable through the shared accounts and risk rules.

    ``delay`` shifts the target-weight decision input back by that many UTC days
    (execution-delay stress: orders on day D use the signal of day D-delay)."""
    overlay = RiskOverlay(market, capital, **(overlay_kwargs or {}))
    account_args = dict(etf_kwargs={"default_pay_lag": PAY_LAG_ASSUMPTION, **(etf_kwargs or {})})
    if perp_kwargs:
        account_args["perp_kwargs"] = perp_kwargs

    def planner(day, portfolio):
        source = day - int(delay)
        weights = target_fn(source) if source >= 0 else {}
        return overlay.orders(day, portfolio, weights)

    result = run(market, start, stop, planner, capital=capital, after_close=overlay.observe,
                 observer=observer, **account_args)
    return result, overlay


def evaluate_config(market, book, name, month, *, capital=CAPITAL, overlay_kwargs=None,
                    etf_kwargs=None, perp_kwargs=None, delay=0):
    """Replay one config over [m-24m, m) and score its last four 3-month segments."""
    begin_row, _, month_row = window_rows(month)
    edges = validation_edges(month)
    if edges[-1] != month_row or edges[0] > month_row:
        raise ValueError("inconsistent month edges")
    result, overlay = run_with_targets(
        market, lambda day: book.targets(name, day), begin_row, month_row,
        capital=capital, overlay_kwargs=overlay_kwargs, etf_kwargs=etf_kwargs,
        perp_kwargs=perp_kwargs, delay=delay)
    returns = result.equity_with_initial().pct_change()
    segments = []
    for left, right in zip(edges[:-1], edges[1:]):
        piece = returns[(returns.index >= DAYS[left]) & (returns.index < DAYS[right])].dropna()
        segments.append(annualized_sharpe(piece) if len(piece) >= 2 else np.nan)
    valid = sum(int(np.isfinite(x)) for x in segments)
    median = float(np.median([x for x in segments if np.isfinite(x)])) if valid >= 3 else np.nan
    window_returns = returns[(returns.index >= DAYS[edges[0]])
                             & (returns.index < DAYS[month_row])].dropna()
    vol = float(window_returns.std(ddof=1)) if len(window_returns) >= 2 else np.nan
    return dict(name=name, segments=segments, valid=valid, median=median, vol=vol,
                result=result, overlay=overlay)


def family_decisions(evaluations):
    """Pure selection rule from per-config summaries to family picks and winner.

    ``evaluations`` maps config id -> dict with at least segments/median/vol.
    Returns ``(families, winner)``; families maps enabled family -> dict with
    config, median, vol, alloc (0 when zero/non-finite vol)."""
    def eligible(cid):
        ev = evaluations.get(cid)
        if not ev:
            return False
        valid = ev.get("valid", sum(int(np.isfinite(x)) for x in ev.get("segments", [])))
        median = ev.get("median", np.nan)
        return valid >= 3 and np.isfinite(median) and median > 0.0

    families = {}
    for family, ids in FAMILY_CONFIGS.items():
        picks = sorted(((evaluations[cid]["median"], cid) for cid in ids if eligible(cid)),
                       key=lambda item: (-item[0], item[1]))
        if not picks:
            continue
        median, cid = picks[0]
        families[family] = dict(config=cid, median=float(median),
                                segments=list(evaluations[cid]["segments"]),
                                vol=float(evaluations[cid].get("vol", np.nan)), alloc=0.0)
    inverse = {}
    for family, info in families.items():
        vol = info["vol"]
        inverse[family] = 1.0 / vol if np.isfinite(vol) and vol > 0 else 0.0
    total = sum(inverse.values())
    if total > 0:
        for family, info in families.items():
            info["alloc"] = inverse[family] / total
    else:
        for info in families.values():
            info["alloc"] = 0.0
    winner_pool = sorted(((evaluations[cid]["median"], cid) for cid in evaluations if eligible(cid)),
                         key=lambda item: (-item[0], item[1]))
    winner = winner_pool[0][1] if winner_pool else None
    return families, winner


def select_month(market, book, month, *, configs=CONFIG_IDS, capital=CAPITAL,
                 evaluator=None, overlay_kwargs=None, etf_kwargs=None, perp_kwargs=None,
                 delay=0):
    """Evaluate all configs on the 24-month window and return the month's selection."""
    evaluator = evaluator or evaluate_config
    evaluations = {}
    for cid in configs:
        if evaluator is evaluate_config:
            raw = evaluate_config(market, book, cid, month, capital=capital,
                                  overlay_kwargs=overlay_kwargs, etf_kwargs=etf_kwargs,
                                  perp_kwargs=perp_kwargs, delay=delay)
        else:
            raw = evaluator(market, book, cid, month)
        evaluations[cid] = {key: raw.get(key) for key in ("segments", "valid", "median", "vol")}
    families, winner = family_decisions(evaluations)
    allocations = {family: info["alloc"] for family, info in families.items() if info["alloc"] > 0}
    return dict(month=str(_stamp(month).date())[:7], families=families,
                allocations=allocations, winner=winner, evaluations=evaluations)


def composite_targets(book, selection, day):
    """Merge enabled family targets: sum_f alloc_f * targets(config_f, day)."""
    merged = {}
    for family, alloc in selection.get("allocations", {}).items():
        if alloc <= 0:
            continue
        info = selection["families"][family]
        for symbol, weight in book.targets(info["config"], day).items():
            merged[symbol] = merged.get(symbol, 0.0) + alloc * weight
    return {s: v for s, v in merged.items() if abs(v) > 1e-15}


def winner_targets(book, selection, day):
    """Targets of the same-budget training-winner single config (or empty)."""
    winner = selection.get("winner")
    if not winner:
        return {}
    return book.targets(winner, day)


def month_start_key(day):
    stamp = DAYS[day]
    return f"{stamp.year:04d}-{stamp.month:02d}-01"


def cached_selection(market, book, key, cache):
    """Selection for month key, stored in ``cache``; empty selection before the clock."""
    if key not in cache:
        try:
            cache[key] = select_month(market, book, key)
        except ValueError:
            cache[key] = dict(month=key[:7], families={}, allocations={}, winner=None,
                              evaluations={})
    return cache[key]


def train_winner_target_fn(market, book, cache=None):
    """Target callable for the train_winner baseline; caches selections by month."""
    cache = {} if cache is None else cache

    def target_fn(day):
        selection = cached_selection(market, book, month_start_key(day), cache)
        return winner_targets(book, selection, day)

    return target_fn


def family_portfolio_target_fn(market, book, cache=None):
    """Target callable for the composite family portfolio; caches by month."""
    cache = {} if cache is None else cache

    def target_fn(day):
        selection = cached_selection(market, book, month_start_key(day), cache)
        return composite_targets(book, selection, day)

    return target_fn
