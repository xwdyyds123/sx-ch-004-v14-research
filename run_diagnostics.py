"""Descriptive factor diagnostics on Market inputs. No selection, weighting or trading.

Decision clock: 00:15 UTC on every row. Diagnostics only use the registered folds of
factors.diagnostic_folds and never choose, reweight or trade a candidate (see
因子研究预登记.md). Run after assemble.py.

- ETF (main pool CORE): one row per NYSE session day D. Inputs are the previous
  completed session: total-return adjusted OHLC (raw OHLC * TOTAL), PX as close,
  QUOTE as turnover. Execution window is session D's regular open (09:30 New York);
  the research price proxy is session D's adjusted open. The open is treated as
  public at the session close (conservative daily-bar convention), so
  execution = open time and known = close time of session D.
- Perp: one row per UTC day D. Inputs are the previous completed UTC day: daily
  bars, the sum of that day's settled funding rates, and
  gap = last 15m contract close / mark close - 1 of that day. The execution window
  is the first complete 15m bar after the decision (00:15-00:30 UTC); the price
  proxy is its close, execution = known = 00:30 UTC.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from factors import diagnostic_folds, summarize
from fetch_etf import CORE
from market import (CLOSE, DAYS, END_SLOT, HIGH, LOW, OPEN, PX, QUOTE, SESSION, TOTAL, Market)

FIRST = pd.Timestamp("2021-12-01", tz="UTC")
LAST = pd.Timestamp("2026-12-01", tz="UTC")
DECISION = pd.Timedelta(minutes=15)
MONTHS = pd.date_range("2023-12-01", periods=36, freq="MS")


def _etf_inputs(market):
    calendar = market.calendar
    sessions = np.flatnonzero(calendar[:, SESSION] == 1)
    rows = sessions[(DAYS[sessions] >= FIRST) & (DAYS[sessions] < LAST)]
    pos = np.searchsorted(sessions, rows)
    if (pos == 0).any():
        raise ValueError("first ETF row lacks a previous session")
    prev = sessions[pos - 1]
    clock = DAYS[rows] + DECISION
    close_minute = (calendar[rows, END_SLOT].astype(int) + 1) * 15
    open_minute = close_minute - 390
    execution = pd.Series(DAYS[rows] + pd.to_timedelta(open_minute, unit="m"), index=clock)
    known = pd.Series(DAYS[rows] + pd.to_timedelta(close_minute, unit="m"), index=clock)

    def frame(values):
        return pd.DataFrame(values, index=clock, columns=list(CORE))

    def day_values(day_rows):
        out = {key: np.empty((len(day_rows), len(CORE))) for key in
               ("open", "high", "low", "close", "turnover")}
        for j, symbol in enumerate(CORE):
            bars = market.bars[day_rows, market.ids.index(symbol), :]
            total = bars[:, TOTAL]
            out["open"][:, j] = bars[:, OPEN] * total
            out["high"][:, j] = bars[:, HIGH] * total
            out["low"][:, j] = bars[:, LOW] * total
            out["close"][:, j] = bars[:, PX]
            out["turnover"][:, j] = bars[:, QUOTE]
        return out

    bars = {key: frame(value) for key, value in day_values(prev).items()}
    price = frame(day_values(rows)["open"])
    previous_close = DAYS[prev] + pd.to_timedelta(
        (calendar[prev, END_SLOT].astype(int) + 1) * 15, unit="m")
    available_at = pd.Series(previous_close, index=clock)
    return bars, available_at, price, execution, known


def _perp_inputs(market):
    rows = np.flatnonzero((DAYS >= FIRST) & (DAYS < LAST))
    prev = rows - 1
    if (prev < 0).any():
        raise ValueError("first perp row lacks a previous UTC day")
    clock = DAYS[rows] + DECISION
    columns = [name for name in market.ids if market.kind[market.ids.index(name)]]
    bars = {key: pd.DataFrame(np.empty((len(rows), len(columns))), index=clock, columns=columns)
            for key in ("open", "high", "low", "close", "turnover", "funding", "gap")}
    price = np.empty((len(rows), len(columns)))
    for j, symbol in enumerate(columns):
        i = market.ids.index(symbol)
        daily = market.bars[prev, i, :]
        bars["open"][symbol] = daily[:, OPEN]
        bars["high"][symbol] = daily[:, HIGH]
        bars["low"][symbol] = daily[:, LOW]
        bars["close"][symbol] = daily[:, PX]
        bars["turnover"][symbol] = daily[:, QUOTE]
        rates = market.funding[prev, :, j]
        if not (np.isfinite(rates).sum(axis=1) == 3).all():
            raise ValueError(f"{symbol} funding missing on an input day")
        bars["funding"][symbol] = rates[np.isfinite(rates)].reshape(len(prev), 3).sum(axis=1)
        bars["gap"][symbol] = market.trades[prev, 95, j] / market.marks[prev, 95, j] - 1
        price[:, j] = market.trades[rows, 1, j]
    execution = pd.Series(DAYS[rows] + pd.Timedelta(minutes=30), index=clock)
    known = execution.copy()
    available_at = pd.Series(DAYS[rows], index=clock)
    return bars, available_at, pd.DataFrame(price, index=clock, columns=columns), execution, known


def inputs(market):
    return {"etf": _etf_inputs(market), "perp": _perp_inputs(market)}


def run(market, months=MONTHS):
    data = inputs(market)
    parts = []
    for month in months:
        label = str(month.date())[:7]
        for name in ("etf", "perp"):
            result = diagnostic_folds(str(month.date()), name, *data[name])
            result.insert(0, "scoring_month", label)
            parts.append(result)
    return pd.concat(parts, ignore_index=True)


def monthly_summary(folds):
    rows = []
    for label, part in folds.groupby("scoring_month", sort=True):
        table = summarize(part)
        table.insert(0, "scoring_month", label)
        rows.append(table)
    return pd.concat(rows, ignore_index=True)


def overview(summary):
    keys = ["market", "factor", "horizon"]
    grouped = summary.groupby(keys, sort=True)
    table = grouped.agg(months=("mean_rank_ic", "count"),
                        mean_ic=("mean_ic", "mean"),
                        mean_rank_ic=("mean_rank_ic", "mean"),
                        median_rank_ic=("mean_rank_ic", "median"),
                        mean_positive_folds=("positive_folds", "mean"),
                        complete_months=("valid_folds", lambda x: int((x == 4).sum())),
                        complete_icir_months=("icir", lambda x: int(x.notna().sum())))
    return table.reset_index()


if __name__ == "__main__":
    market = Market.load()
    folds = run(market)
    counts = folds.groupby("scoring_month")["market"].value_counts().unstack()
    if not ((counts["etf"] == 112 * 4).all() and (counts["perp"] == 96 * 4).all()):
        raise ValueError("unexpected fold counts")
    if len(folds) != 36 * 832:
        raise ValueError("unexpected total rows")
    summary = monthly_summary(folds)
    if len(summary) != 36 * 208:
        raise ValueError("unexpected summary rows")
    folds.to_csv("factor-diagnostics.csv.gz", index=False, float_format="%g")
    summary.to_csv("factor-monthly-summary.csv.gz", index=False, float_format="%g")
    overview(summary).to_csv("factor-overview.csv", index=False, float_format="%g")
    print("folds", len(folds), "monthly summary", len(summary))
    print("rank_ic finite", int(folds["rank_ic"].notna().sum()), "of", len(folds))
    print(summary.groupby("market")[["valid_folds"]].mean().to_string())
