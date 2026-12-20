"""Mandatory baselines and per-month B* validation selection (standard V2.0 §5).

All baselines run through the same replay accounts, risk overlay and cost rules
with K0 capital. Signals are target-weight functions fed to RiskOverlay daily:
  buy_hold     equal notional 1/8 across the 8 main-pool assets from day one
  risk_parity  monthly positive equal-risk-contribution weights on the 60
               natural-day covariance shrunk 20% toward its diagonal
  no_trade     constant K0 (net return 0, Sharpe NA, comparison value 0)
The strategy-driven baselines (original T/R/X/C versions, family equal weight,
same-budget training winner) are added by the strategy module; their ids are
already fixed in BASELINE_ORDER for tie-breaking.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from market import DAYS
from metrics import annualized_sharpe
from replay import K0, ReplayResult, run
from risk import RiskOverlay, return_matrix

MAIN_ASSETS = ("SPY", "IEF", "TIP", "LQD", "GLD", "PDBC", "BTCUSDT", "ETHUSDT")
BASELINE_ORDER = ("original_T", "original_R", "original_X", "original_C",
                  "family_equal", "risk_parity", "buy_hold", "train_winner", "no_trade")
NO_TRADE_ID = "no_trade"
SHRINK = 0.20
# Evidence gap (数据组装.md): PAY is archived only for SPY/XLE. Until one-hand
# payable-date evidence exists, all baselines share this explicit placeholder
# calendar-day lag for the other ETFs; it is never applied where PAY is known.
PAY_LAG_ASSUMPTION = 7


# ----- positive equal-risk-contribution solver --------------------------------
def shrunk_covariance(matrix, shrink=SHRINK):
    cov = np.atleast_2d(np.cov(matrix, ddof=1)) * 365.0
    return (1.0 - shrink) * cov + shrink * np.diag(np.diag(cov))


def equal_risk_weights(cov, tol=1e-12, max_iter=10000):
    """Solve min 0.5 w'Σw - Σ (1/n) log w_i (w>0) by cyclic coordinate descent.

    Returns weights summing to one, or None when a diagonal is not positive or
    the iteration does not converge (caller applies the frozen equal fallback).
    """
    cov = np.asarray(cov, dtype=float)
    n = cov.shape[0]
    if cov.shape != (n, n) or n == 0 or not np.isfinite(cov).all():
        return None
    if n == 1:
        return np.array([1.0]) if cov[0, 0] > 0 else None
    if (np.diag(cov) <= 0).any():
        return None
    budget = 1.0 / n
    w = np.full(n, 1.0 / n)
    for _ in range(max_iter):
        change = 0.0
        for i in range(n):
            a = float(cov[i, i])
            c = float(cov[i] @ w - a * w[i])
            new = (-c + math.sqrt(max(c * c + 4.0 * a * budget, 0.0))) / (2.0 * a)
            change = max(change, abs(new - w[i]))
            w[i] = new
        if change < tol:
            break
    else:
        return None
    if not np.isfinite(w).all() or (w <= 0).any():
        return None
    return w / w.sum()


def risk_parity_weights(market, day, symbols=MAIN_ASSETS):
    """Monthly risk-parity targets; equal-weight fallback when data/求解缺失."""
    symbols = list(symbols)
    fallback = pd.Series(1.0 / len(symbols), index=symbols, dtype=float)
    matrix = return_matrix(market, day, symbols)
    if matrix is None:
        return fallback
    weights = equal_risk_weights(shrunk_covariance(matrix))
    if weights is None:
        return fallback
    return pd.Series(weights, index=symbols, dtype=float)


# ----- baseline target-weight schedules ---------------------------------------
def buy_hold_targets():
    base = {symbol: 1.0 / len(MAIN_ASSETS) for symbol in MAIN_ASSETS}
    return lambda day: dict(base)


def risk_parity_targets(market, symbols=MAIN_ASSETS):
    cache = {}

    def weights(day):
        key = (DAYS[day].year, DAYS[day].month)
        if key not in cache:
            cache[key] = risk_parity_weights(market, day, symbols).to_dict()
        return dict(cache[key])

    return weights


def replay_baseline(market, name, start, stop, *, capital=K0, overlay_kwargs=None,
                    etf_kwargs=None, perp_kwargs=None, selection_cache=None):
    """Replay a baseline over [start, stop) with the shared accounts/risk rules.

    Returns ``(ReplayResult, RiskOverlay | None)``; ``no_trade`` returns a flat
    constant-capital series and no overlay.
    """
    if name == NO_TRADE_ID:
        index = pd.DatetimeIndex(DAYS[start:stop])
        return ReplayResult(pd.Series(capital, index=index, dtype=float), float(capital),
                            start, None, []), None
    if name == "buy_hold":
        targets = buy_hold_targets()
    elif name == "risk_parity":
        targets = risk_parity_targets(market)
    else:
        from strategies import ALL_NAMES, StrategyBook
        book = StrategyBook(market)
        if name in ALL_NAMES:
            targets = lambda day, _name=name, _book=book: _book.targets(_name, day)
        elif name == "train_winner":
            from selection import train_winner_target_fn
            targets = train_winner_target_fn(market, book,
                                             {} if selection_cache is None else selection_cache)
        else:
            raise ValueError(f"unknown baseline {name!r}")
    overlay = RiskOverlay(market, capital, **(overlay_kwargs or {}))
    account_args = dict(etf_kwargs={"default_pay_lag": PAY_LAG_ASSUMPTION})
    if etf_kwargs:
        account_args["etf_kwargs"] = {"default_pay_lag": PAY_LAG_ASSUMPTION, **etf_kwargs}
    if perp_kwargs:
        account_args["perp_kwargs"] = perp_kwargs

    def planner(day, portfolio):
        return overlay.orders(day, portfolio, targets(day))

    result = run(market, start, stop, planner, capital=capital, after_close=overlay.observe,
                 **account_args)
    return result, overlay


# ----- validation segment and B* choice ---------------------------------------
def window_rows(month):
    """Rows of (24m window start, 6m validation start, scoring month start)."""
    stamp = pd.Timestamp(month)
    stamp = stamp.tz_localize("UTC") if stamp.tz is None else stamp.tz_convert("UTC")
    if stamp.day != 1 or stamp != stamp.normalize():
        raise ValueError("month must be the first UTC instant of a month")
    begin = stamp - pd.DateOffset(months=24)
    split = stamp - pd.DateOffset(months=6)
    try:
        return int(DAYS.get_loc(begin)), int(DAYS.get_loc(split)), int(DAYS.get_loc(stamp))
    except KeyError as error:
        raise ValueError(f"window outside the data clock: {month}") from error


def segment_sharpe(equity, begin, end):
    """Annualised net Sharpe of daily returns in [begin, end); NA if undefined."""
    returns = equity.pct_change()
    mask = (returns.index >= begin) & (returns.index < end) & returns.notna()
    if mask.sum() < 2:
        return np.nan
    return annualized_sharpe(returns[mask])


def choose_baseline(scores, order=BASELINE_ORDER, no_trade=NO_TRADE_ID):
    """Pick the highest validation score; No Trade scores 0, undefined excluded.

    Ties resolve by the fixed ``order`` (earlier id wins).
    """
    values = {}
    for name in order:
        if name not in scores:
            continue
        if name == no_trade:
            values[name] = 0.0
        else:
            value = scores[name]
            if value is not None and np.isfinite(value):
                values[name] = float(value)
    if not values:
        return None, values
    best = max(values, key=lambda name: (values[name], -order.index(name)))
    return best, values


def bstar_scores(market, month, names=("risk_parity", "buy_hold", "no_trade"),
                 capital=K0, overlay_kwargs=None):
    """Validation net Sharpe for each named baseline and the B* pick."""
    start_row, split_row, month_row = window_rows(month)
    scores = {}
    for name in names:
        if name == NO_TRADE_ID:
            scores[name] = None
            continue
        result, _ = replay_baseline(market, name, start_row, month_row, capital=capital,
                                    overlay_kwargs=overlay_kwargs)
        scores[name] = segment_sharpe(result.equity_with_initial(), DAYS[split_row],
                                      DAYS[month_row])
    best, values = choose_baseline(scores, order=BASELINE_ORDER)
    return scores, best, values
