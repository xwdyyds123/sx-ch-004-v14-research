"""Execute the registered monthly selection over the full history and produce the
main strategy, baseline and B* equity curves plus summary statistics.

Steps
1. Compute monthly selection for every month 2022-11..2026-11 (49 months; the
   earliest month whose 24-month window starts inside the data clock without a
   prior-day clock edge) and cache to strategy-selections.json.
2. Run the main family portfolio continuously over the 36 scoring months
   (2023-12-01 .. 2026-11-30), K0=10,000 at 2023-11-30.
3. Run every mandatory baseline continuously over the same span.
4. For each scoring month m run each candidate baseline over [m-24m, m) and pick
   B* by validation net Sharpe in the last 6 months (No Trade scores 0), then run
   the resulting monthly-switched B* portfolio continuously.
"""
from __future__ import annotations

import json
import math
import time

import numpy as np
import pandas as pd

import baselines as B
import selection as SEL
from market import DAYS, Market
from metrics import summary as metric_summary
from replay import K0
from strategies import StrategyBook

SELECTION_START = "2022-11-01"
SCORING_START = "2023-12-01"
SELECTION_MONTHS = pd.date_range(SELECTION_START, "2026-11-01", freq="MS")
SCORING_MONTHS = pd.date_range(SCORING_START, "2026-11-01", freq="MS")
BASE_NAMES = ("original_T", "original_R", "original_X", "original_C", "family_equal",
              "risk_parity", "buy_hold", "train_winner", "no_trade")


def sanitize(value):
    if isinstance(value, dict):
        return {str(k): sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(v) for v in value]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value


def selection_summary_rows(selections):
    rows = []
    for key in sorted(selections):
        sel = selections[key]
        for family, info in sorted(sel.get("families", {}).items()):
            rows.append(dict(month=key[:7], family=family, config=info["config"],
                             median=info["median"], vol=info["vol"], alloc=info["alloc"]))
        if not sel.get("families"):
            rows.append(dict(month=key[:7], family="", config="", median=np.nan,
                             vol=np.nan, alloc=0.0))
    return pd.DataFrame(rows)


def build_providers(market, book, selections):
    rp = B.risk_parity_targets(market)
    bh = B.buy_hold_targets()
    tw = SEL.train_winner_target_fn(market, book, selections)

    def provider(name):
        if name == "no_trade":
            return lambda day: {}
        if name == "risk_parity":
            return rp
        if name == "buy_hold":
            return bh
        if name == "train_winner":
            return tw
        return lambda day, _n=name: book.targets(_n, day)

    return provider


def main(resume=False):
    market = Market.load()
    book = StrategyBook(market)
    selections = {}
    path = "strategy-selections.json"
    if resume:
        try:
            with open(path, encoding="utf8") as handle:
                stored = json.load(handle)
            selections = {k: stored[k] for k in stored}
            print("resumed selections", len(selections), flush=True)
        except OSError:
            selections = {}

    for month in SELECTION_MONTHS:
        key = str(month.date())
        if key in selections:
            continue
        t0 = time.time()
        selections[key] = SEL.select_month(market, book, key)
        print(f"selection {key[:7]} {time.time() - t0:.1f}s families="
              f"{ {f: v['config'] for f, v in selections[key]['families'].items()} } "
              f"alloc={ {f: round(v, 3) for f, v in selections[key]['allocations'].items()} } "
              f"winner={selections[key]['winner']}", flush=True)
        with open(path, "w", encoding="utf8") as handle:
            json.dump(sanitize(selections), handle)

    score_row = int(DAYS.get_loc(SCORING_START))
    stop = len(DAYS)
    provider = build_providers(market, book, selections)

    def main_target(day):
        return SEL.composite_targets(book, selections[SEL.month_start_key(day)], day)

    t0 = time.time()
    main_result, _ = SEL.run_with_targets(market, main_target, score_row, stop, capital=K0)
    curves = {"main": main_result.equity_with_initial()}
    print("main curve done", round(time.time() - t0, 1), flush=True)

    for name in BASE_NAMES:
        t0 = time.time()
        if name == "no_trade":
            curves[name] = pd.Series(K0, index=DAYS[score_row - 1:stop], dtype=float)
        else:
            result, _ = SEL.run_with_targets(market, provider(name), score_row, stop, capital=K0)
            curves[name] = result.equity_with_initial()
        print("baseline", name, round(time.time() - t0, 1), flush=True)

    # B* monthly validation selection.
    rows = []
    chosen = {}
    for month in SCORING_MONTHS:
        month_ts = month.tz_localize("UTC")
        begin, _, end = B.window_rows(str(month.date()))
        scores = {}
        for name in BASE_NAMES:
            if name == "no_trade":
                scores[name] = None
                continue
            result, _ = SEL.run_with_targets(market, provider(name), begin, end, capital=K0)
            scores[name] = B.segment_sharpe(result.equity_with_initial(),
                                            month_ts - pd.DateOffset(months=6), month_ts)
        best, values = B.choose_baseline(scores)
        chosen[str(month.date())] = best
        rows.append(dict(scoring_month=str(month.date())[:7], chosen=best,
                         **{f"score_{n}": scores.get(n) for n in BASE_NAMES}))
        print("bstar", month.date(), "->", best,
              {k: (round(v, 3) if isinstance(v, float) else v) for k, v in values.items()},
              flush=True)
    bstar_table = pd.DataFrame(rows)
    bstar_table.to_csv("bstar-monthly.csv", index=False, float_format="%g")

    def bstar_target(day):
        name = chosen.get(SEL.month_start_key(day), "no_trade")
        return provider(name)(day)

    result, _ = SEL.run_with_targets(market, bstar_target, score_row, stop, capital=K0)
    curves["bstar"] = result.equity_with_initial()

    frame = pd.DataFrame(curves)
    frame.index.name = "date"
    frame.to_csv("equity-curves.csv.gz", float_format="%g")

    stats = []
    for method, series in frame.items():
        row = dict(method=method, **metric_summary(series))
        stats.append(row)
    summary_frame = pd.DataFrame(stats)
    summary_frame.to_csv("performance-summary.csv", index=False, float_format="%g")

    selection_summary_rows(selections).to_csv("strategy-selections-summary.csv", index=False,
                                              float_format="%g")
    print(summary_frame[["method", "cagr", "sharpe", "mdd", "calmar", "positive_ratio",
                         "positive_concentration"]].to_string(index=False), flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    import sys
    main(resume="--resume" in sys.argv)
