"""Zero-hypothesis calibration (测评标准 §6.3): 100 full-pipeline null runs.

Generator (frozen before runs):
- Pool = the 730 daily raw-return vectors of the initial 24-month window
  2021-12-01..2023-11-30 on the common calendar grid (ETF closed-day returns 0).
- For every target day draw one pool index (shared across assets -> preserves
  same-day cross-sectional dependence), clip each component to [-20%, +20%],
  then multiply the whole vector by one independent per-day +-1 sign; asset
  components that are closed or not yet listed on the target day are set to 0.
- Prices: P(t) = P(t-1) * (1 + r(t)) starting from each asset's real first
  available close (positive since 1+r >= 0.8).
- Synthetic daily bars: open = previous close, high/low = max/min(open, close);
  volume independently drawn from the training-window volume template; perp
  15m volumes from the training-window 15m volume template.
- Zero funding rates, zero distributions/splits (TOTAL=1), fx and calendar
  unchanged; non-negative trading friction (commissions, SEC/TAF/CAT fees) is
  retained by running the real account/risk engine unchanged.
- Seeds: numpy default_rng([20260917, run]) for run in 0..99.

Each run redoes the full 36 scoring-month selection (20 configs x 24-month
replay each), the composite 36-month test curve with K0=10,000 and records the
net Sharpe. p = (1 + #{null Sharpe >= real main Sharpe}) / 101.
"""
from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import replace

import numpy as np
import pandas as pd

import selection as SEL
from baselines import window_rows
from market import (CAT, CLOSE, DAYS, DIV, HIGH, LOW, OK, OPEN, PAY, PX, QUOTE, SPLIT, TOTAL,
                    TRAIN, VOLUME, Market)
from metrics import summary as metric_summary
from replay import K0
from strategies import StrategyBook

BASE_SEED = 20260917
POOL_START, POOL_STOP = TRAIN, TRAIN + 730  # 2021-12-01 .. 2023-11-30
SCORING_MONTHS = pd.date_range("2023-12-01", "2026-11-01", freq="MS")
SCORING_ROW = int(DAYS.get_loc("2023-12-01"))
CLIP = 0.20


def _real_daily_returns(market):
    prices = pd.DataFrame(market.bars[:, :, CLOSE].astype(float), index=DAYS,
                          columns=list(market.ids)).ffill()
    returns = prices.pct_change().fillna(0.0).to_numpy().copy()
    returns[:POOL_START] = 0.0
    for i in range(len(market.ids)):
        valid = np.isfinite(market.bars[:, i, CLOSE])
        if market.kind[i] == 0:
            returns[~valid] = 0.0
    return returns


def make_null_market(market, run):
    rng = np.random.default_rng([BASE_SEED, int(run)])
    n_days = len(DAYS)
    n_assets = len(market.ids)
    real_returns = _real_daily_returns(market)
    pool = real_returns[POOL_START:POOL_STOP]
    indices = rng.integers(0, pool.shape[0], size=n_days)
    signs = rng.choice(np.array([-1.0, 1.0]), size=n_days)
    sampled = np.clip(pool[indices], -CLIP, CLIP) * signs[:, None]  # (n_days, n_assets)

    bars = np.full_like(market.bars, np.nan)
    bars[:, :, OK] = 0.0
    marks = np.zeros_like(market.marks)
    trades = np.zeros_like(market.trades)
    volumes = np.zeros_like(market.volumes)
    funding = np.full_like(market.funding, np.nan)

    training_rows = np.arange(POOL_START, POOL_STOP)
    for i, symbol in enumerate(market.ids):
        is_etf = market.kind[i] == 0
        if is_etf:
            valid = market.bars[:, i, OK] == 1
        else:
            valid = np.ones(n_days, dtype=bool)
        first = int(np.flatnonzero(valid)[0])
        real_close = market.bars[:, i, CLOSE].astype(float)
        anchor = float(real_close[first])
        path = np.full(n_days, np.nan)
        path[first] = anchor
        for t in range(first + 1, n_days):
            if valid[t]:
                r = sampled[t, i] if not is_etf or valid[t] else 0.0
                path[t] = path[t - 1] * (1.0 + r)
            else:
                path[t] = path[t - 1]
        open_ = np.full(n_days, np.nan)
        open_[first] = anchor
        open_[first + 1:] = path[first:n_days - 1]

        # Volume template: training-window real volumes of this asset.
        if is_etf:
            volume_pool = market.bars[training_rows, i, VOLUME].astype(float)
            volume_pool = volume_pool[np.isfinite(volume_pool)]
        else:
            volume_pool = market.bars[training_rows, i, VOLUME].astype(float)
            volume_pool = volume_pool[np.isfinite(volume_pool)]
        valid_rows = np.flatnonzero(valid)
        draws = volume_pool[rng.integers(0, len(volume_pool), size=len(valid_rows))]

        rows = valid_rows
        close_vals = path[rows]
        open_vals = open_[rows]
        bars[rows, i, OPEN] = open_vals
        bars[rows, i, HIGH] = np.maximum(open_vals, close_vals)
        bars[rows, i, LOW] = np.minimum(open_vals, close_vals)
        bars[rows, i, CLOSE] = close_vals
        bars[rows, i, VOLUME] = draws
        bars[rows, i, QUOTE] = close_vals * draws
        bars[rows, i, PX] = close_vals
        bars[rows, i, DIV] = 0.0
        bars[rows, i, PAY] = 0.0
        bars[rows, i, SPLIT] = 1.0
        bars[rows, i, TOTAL] = 1.0
        bars[rows, i, OK] = 1.0

        if not is_etf:
            p = i  # perp order in marks/trades/volumes/funding axes == first two ids (BTC, ETH)
            marks[:, :, p] = path[:, None]
            trades[:, :, p] = open_[:, None]
            slot_pool = market.volumes[training_rows, :, p].astype(float).ravel()
            slot_pool = slot_pool[np.isfinite(slot_pool)]
            slot_draws = slot_pool[rng.integers(0, len(slot_pool), size=n_days)]
            volumes[:, :, p] = slot_draws[:, None]
            funding[:, :, p] = np.nan
            funding[:, [0, 32, 64], p] = 0.0

    return replace(market, bars=bars, marks=marks, trades=trades, volumes=volumes,
                   funding=funding)


def run_null(market, run, *, collect=False):
    null_market = make_null_market(market, run)
    book = StrategyBook(null_market)
    selections = {}
    for month in SCORING_MONTHS:
        key = str(month.date())
        selections[key] = SEL.select_month(null_market, book, key)
    score_row = SCORING_ROW
    stop = len(DAYS)

    def target(day):
        return SEL.composite_targets(book, selections[SEL.month_start_key(day)], day)

    result, overlay = SEL.run_with_targets(null_market, target, score_row, stop, capital=K0)
    equity = result.equity_with_initial()
    stats = metric_summary(equity)
    record = dict(run=int(run), sharpe=stats["sharpe"], cagr=stats["cagr"], mdd=stats["mdd"],
                  final_equity=float(equity.iloc[-1]), positive_months=stats["positive_months"],
                  families_enabled=int(sum(1 for sel in selections.values()
                                           if sel.get("families"))),
                  winners=";".join(sel.get("winner") or "none" for sel in selections.values()))
    if collect:
        record["selections"] = selections
        record["equity"] = equity
    return record


def _init_worker():
    global _WORKER_MARKET
    _WORKER_MARKET = Market.load()


def _worker(run):
    started = time.time()
    record = run_null(_WORKER_MARKET, run)
    record["seconds"] = round(time.time() - started, 1)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--workers", type=int, default=min(14, max(1, (os.cpu_count() or 2) - 2)))
    parser.add_argument("--out", default="null-results.csv")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    done = {}
    if args.resume and os.path.exists(args.out):
        old = pd.read_csv(args.out)
        done = {int(r["run"]): r.to_dict() for _, r in old.iterrows()}
    pending = [r for r in range(args.runs) if r not in done]
    columns = ["run", "sharpe", "cagr", "mdd", "final_equity", "positive_months",
               "families_enabled", "winners", "seconds"]

    def write(rows):
        frame = pd.DataFrame(rows)
        for col in columns:
            if col not in frame:
                frame[col] = np.nan
        frame[columns].sort_values("run").to_csv(args.out, index=False, float_format="%g")

    if args.resume and done:
        write(list(done.values()))
    if not pending:
        print("no pending runs", flush=True)
        return

    from multiprocessing import Pool
    started = time.time()
    rows = list(done.values()) if done else []
    try:
        with Pool(processes=args.workers, initializer=_init_worker) as pool:
            for record in pool.imap_unordered(_worker, pending):
                rows.append(record)
                write(rows)
                print(f"null run {record['run']:3d} sharpe={record['sharpe']:.3f} "
                      f"cagr={record['cagr']:.3f} mdd={record['mdd']:.3f} "
                      f"({record['seconds']}s) done={len(rows)}/{args.runs} "
                      f"elapsed={time.time() - started:.0f}s", flush=True)
    finally:
        write(rows)

    null_sharpes = np.array([r["sharpe"] for r in rows
                             if r.get("sharpe") is not None and np.isfinite(r["sharpe"])],
                            dtype=float)
    real = pd.read_csv("performance-summary.csv").set_index("method").loc["main", "sharpe"]
    count = int((null_sharpes >= float(real)).sum())
    p = (1 + count) / 101.0
    print(f"real main Sharpe {real:.4f}; null finite {len(null_sharpes)}/{len(rows)}; "
          f">= {count}; p={p:.4f}; null mean={null_sharpes.mean():.3f} "
          f"median={np.median(null_sharpes):.3f}", flush=True)


if __name__ == "__main__":
    main()
