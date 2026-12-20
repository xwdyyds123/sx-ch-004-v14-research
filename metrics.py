"""Net equity metrics per SX-CH-004 evaluation standard V2.0 §4.2.

All functions take USD equity indexed by UTC timestamps on *consecutive natural
days* (closed-market valuations carried) and never drop a natural day.
Annualization uses sqrt(365)/365-day compounding as the standard requires;
daily return standard deviation uses ddof=1. Cash interest and risk-free
benchmark are zero in the main scoring scenario.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def daily_returns(equity):
    """Net daily return: end equity / previous end equity - 1."""
    return equity / equity.shift(1) - 1.0


def cagr(equity):
    """365-day compound growth over the actual number of natural days."""
    days = (equity.index[-1] - equity.index[0]).total_seconds() / 86400.0
    if days <= 0:
        raise ValueError("need at least two dated observations")
    return float((equity.iloc[-1] / equity.iloc[0]) ** (365.0 / days) - 1.0)


def annualized_sharpe(returns):
    """Mean daily net return / sample std (ddof=1) * sqrt(365); zero std -> NA."""
    values = pd.Series(returns).dropna()
    sd = values.std(ddof=1)
    if not np.isfinite(sd) or sd == 0:
        return np.nan
    return float(values.mean() / sd * np.sqrt(365.0))


def max_drawdown(equity):
    """Largest decline from any earlier equity peak over all valuation events."""
    return float((1.0 - equity / equity.cummax()).max())


def calmar(equity):
    """CAGR / positive MDD; zero MDD with positive CAGR is infinite, otherwise NA."""
    mdd = max_drawdown(equity)
    growth = cagr(equity)
    if mdd == 0:
        return float("inf") if growth > 0 else np.nan
    return growth / mdd


def monthly_returns(equity):
    """Calendar-month net returns from month-end valuations (first month needs a prior peak)."""
    ends = equity.resample("ME").last()
    return ends.pct_change().dropna()


def positive_month_stats(equity):
    """Positive-month count/ratio and concentration H of positive month returns."""
    monthly = monthly_returns(equity)
    positive = monthly[monthly > 0]
    if len(monthly) == 0:
        raise ValueError("no complete calendar month in equity")
    ratio = float(len(positive) / len(monthly))
    concentration = float(positive.max() / positive.sum()) if len(positive) else 1.0
    return dict(months=int(len(monthly)), positive_months=int(len(positive)),
                positive_ratio=ratio, positive_concentration=concentration)


def sortino(returns):
    """Mean daily return * sqrt(365) / sqrt(mean(min(r, 0)^2) over all days)."""
    values = pd.Series(returns).dropna()
    downside = float(np.sqrt(np.mean(np.minimum(values.to_numpy(), 0.0) ** 2)))
    if downside == 0:
        return np.nan
    return float(values.mean() * np.sqrt(365.0) / downside)


def annualized_mean_daily(returns):
    """Annualized mean daily net return (used for paired incremental comparisons)."""
    return float(pd.Series(returns).dropna().mean() * 365.0)


def summary(equity):
    """All §4.2 headline statistics for one equity curve."""
    returns = daily_returns(equity)
    table = dict(cagr=cagr(equity), sharpe=annualized_sharpe(returns),
                 mdd=max_drawdown(equity), calmar=calmar(equity), sortino=sortino(returns),
                 annualized_mean_daily=annualized_mean_daily(returns))
    table.update(positive_month_stats(equity))
    return table
