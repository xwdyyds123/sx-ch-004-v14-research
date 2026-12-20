"""Random same-turnover control (测评标准 §6.4).

Reference = real main strategy over the 36 scoring months (K0=10,000, same
accounts/costs/risk overlay). Training-segment target behaviour = the daily
composite target vectors produced by the saved monthly selections over
2022-11-01..2023-11-30 (395 days; only training data before scoring).

A random strategy for candidate j (rng = default_rng([20260917, j])):
- start from the training target sequence with a random cyclic shift;
- randomly permute ETF symbols among the 6 main ETFs and the two perps among
  BTC/ETH (direction constraints preserved: ETF long-only, perp signed);
- with a random hold probability p in [0, 0.55] keep the previous day's target
  vector (lengthens holding period / lowers turnover).
It never reads test returns. Candidates are run on the real market with the
same accounts/risk rules; a candidate is valid when its actual two-way
turnover (sum of filled order value / mean equity) AND mean daily gross
exposure are both within +-10% of the real strategy's values. Generate up to
10,000 candidates, keep 1,000 valid (at least 200 required).
p = (1 + #{valid Sharpe >= real Sharpe}) / (1 + n_valid); gate <= 0.05.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

import selection as SEL
import strategies as S
from market import DAYS, Market
from metrics import summary as metric_summary
from replay import K0

SEED = 20260917
SCORE_ROW = int(DAYS.get_loc("2023-12-01"))
STOP = len(DAYS)
TRAIN_ROWS = range(int(DAYS.get_loc("2022-11-01")), int(DAYS.get_loc("2023-12-01")))
ETF_MAIN = ("SPY", "IEF", "TIP", "LQD", "GLD", "PDBC")
PERPS = ("BTCUSDT", "ETHUSDT")
TOL = 0.10

_W = {}


def _exposure_observer(market, bucket):
    def observe(day, portfolio):
        fx = float(market.fx[day])
        equity = portfolio.etf.equity() + portfolio.perp.equity_usdt() * fx
        etf_marks = np.where(np.isfinite(portfolio.etf.last_price),
                             portfolio.etf.last_price, 0.0)
        etf_gross = float(np.sum(portfolio.etf.shares * etf_marks))
        perp_gross = float(np.sum(np.abs(portfolio.perp.qty) * portfolio.perp.mark)) * fx
        bucket.append((etf_gross + perp_gross) / equity if equity > 0 else np.nan)
    return observe


def measure(market, target_fn):
    exposures = []
    result, _ = SEL.run_with_targets(market, target_fn, SCORE_ROW, STOP, capital=K0,
                                     observer=_exposure_observer(market, exposures))
    equity = result.equity_with_initial()
    stats = metric_summary(equity)
    fills = [f for f in result.fills if f.get("status") in ("filled", "partial")]
    turnover = float(sum(f["value"] for f in fills) / equity.mean())
    mean_exposure = float(np.mean(exposures))
    return dict(sharpe=stats["sharpe"], cagr=stats["cagr"], mdd=stats["mdd"],
                turnover=turnover, mean_exposure=mean_exposure, fills=len(fills))


SCORING_MONTHS = [str(m.date()) for m in pd.date_range("2023-12-01", "2026-11-01", freq="MS")]


def training_vectors(market, book, selections):
    """Daily composite target sequences of the 36 scoring months' 24-month
    training windows (2021-12..2025-11) -- experience in the training segments,
    never touching test-period target schedules or returns."""
    from baselines import window_rows
    windows = []
    for key in SCORING_MONTHS:
        begin, _, end = window_rows(key)
        sel = selections[key]
        seq = []
        for row in range(begin, end):
            weights = SEL.composite_targets(book, sel, row)
            seq.append({s: float(round(v, 10)) for s, v in weights.items() if abs(v) > 0})
        windows.append(seq)
    return windows


def candidate_schedule(run, windows):
    rng = np.random.default_rng([SEED, int(run)])
    window = windows[int(rng.integers(0, len(windows)))]
    n = len(window)
    shift = int(rng.integers(0, n))
    etf_perm = rng.permutation(len(ETF_MAIN))
    perp_perm = rng.permutation(len(PERPS))
    mapping = {ETF_MAIN[i]: ETF_MAIN[etf_perm[i]] for i in range(len(ETF_MAIN))}
    mapping.update({PERPS[i]: PERPS[perp_perm[i]] for i in range(len(PERPS))})
    p_hold = float(rng.uniform(0.0, 0.10))
    length = STOP - SCORE_ROW
    schedule = []
    for k in range(length):
        raw = window[(shift + k) % n]
        mapped = {}
        for symbol, value in raw.items():
            target = mapping.get(symbol, symbol)
            mapped[target] = mapped.get(target, 0.0) + value
        if schedule and rng.random() < p_hold:
            mapped = schedule[-1]
        schedule.append(mapped)

    def target_fn(day):
        return schedule[day - SCORE_ROW]

    return target_fn


def _init_worker(market, vectors, main_ref):
    _W["market"] = market
    _W["vectors"] = vectors
    _W["main"] = main_ref


def _eval_candidate(run):
    market = _W["market"]
    stats = measure(market, candidate_schedule(run, _W["vectors"]))
    ref = _W["main"]
    valid = (np.isfinite(stats["sharpe"])
             and abs(stats["turnover"] / ref["turnover"] - 1.0) <= TOL
             and abs(stats["mean_exposure"] / ref["mean_exposure"] - 1.0) <= TOL)
    return dict(run=int(run), sharpe=stats["sharpe"], turnover=stats["turnover"],
                mean_exposure=stats["mean_exposure"], valid=bool(valid))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-valid", type=int, default=1000)
    parser.add_argument("--max-candidates", type=int, default=10000)
    parser.add_argument("--batch", type=int, default=200)
    parser.add_argument("--workers", type=int,
                        default=min(14, max(1, (os.cpu_count() or 2) - 2)))
    args = parser.parse_args()

    market = Market.load()
    book = S.StrategyBook(market)
    with open("strategy-selections.json", encoding="utf8") as handle:
        selections = json.load(handle)
    vectors = training_vectors(market, book, selections)
    main_ref = measure(
        market, lambda day: SEL.composite_targets(book, selections[SEL.month_start_key(day)], day))
    print("main reference:", {k: (round(v, 4) if isinstance(v, float) else v)
                              for k, v in main_ref.items()}, flush=True)
    with open("random-control-main.json", "w", encoding="utf8") as handle:
        json.dump(main_ref, handle, indent=2)

    from multiprocessing import Pool
    rows = []
    valid_rows = []
    generated = 0
    started = time.time()
    with Pool(processes=args.workers, initializer=_init_worker,
              initargs=(market, vectors, main_ref)) as pool:
        while generated < args.max_candidates and len(valid_rows) < args.target_valid:
            batch = list(range(generated, min(generated + args.batch, args.max_candidates)))
            generated += len(batch)
            for record in pool.imap_unordered(_eval_candidate, batch):
                rows.append(record)
                if record["valid"]:
                    valid_rows.append(record)
            pd.DataFrame(rows).to_csv("random-control-candidates.csv", index=False,
                                      float_format="%g")
            pd.DataFrame(valid_rows).to_csv("random-control-valid.csv", index=False,
                                            float_format="%g")
            print(f"generated {generated} valid {len(valid_rows)} "
                  f"elapsed {time.time() - started:.0f}s", flush=True)

    valid = pd.DataFrame(valid_rows)
    n = len(valid)
    if n > 0:
        count = int((valid["sharpe"] >= main_ref["sharpe"]).sum())
        p = (1 + count) / (1 + n)
    else:
        count, p = 0, 1.0
    summary = dict(main=main_ref, generated=generated, valid=int(n),
                   count_ge_main=int(count), p_value=float(p),
                   valid_sharpe_mean=float(valid["sharpe"].mean()) if n else None,
                   valid_sharpe_median=float(valid["sharpe"].median()) if n else None,
                   valid_sharpe_max=float(valid["sharpe"].max()) if n else None)
    with open("random-control-summary.json", "w", encoding="utf8") as handle:
        json.dump(summary, handle, indent=2)
    print("summary:", summary, flush=True)


if __name__ == "__main__":
    main()
