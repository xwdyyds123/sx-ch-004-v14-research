"""Stress / capacity / in-domain migration runs (测评标准 §7).

Each job re-runs the frozen pipeline from training to test with the changed
working condition:
- 2x friction: double_friction on ETF and perp accounts (commission, min fee,
  cap, perp fee/slippage x2; statutory SEC/TAF/CAT unchanged) plus funding
  stress (payments x2, receipts x0.5);
- execution delay: orders on day D use the target decision of day D-1;
- parameter neighbourhood: one RiskOverlay hyper-parameter perturbed +-20%
  (discrete cooldown 16/24, vol_window 48/72; reserve 800/1200);
- capacity: capital 3K0 and 10K0 (selection and test both re-run);
- in-domain migration: frozen pipeline on 5 reserve ETFs (VNQ, EFA, HYG, TLT,
  SLV), 24-month training (2023-12..2025-11) and 12-month test (2025-12..2026-11).
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

import selection as SEL
from market import DAYS, Market
from metrics import summary as metric_summary
from strategies import StrategyBook

CAPITAL = 10_000.0
SCORING_MONTHS = pd.date_range("2023-12-01", "2026-11-01", freq="MS")
MIGRATION_MONTHS = pd.date_range("2025-12-01", "2026-11-01", freq="MS")
MIGRATION_UNIVERSE = ("VNQ", "EFA", "HYG", "TLT", "SLV")


def run_pipeline(market, *, capital=CAPITAL, months=SCORING_MONTHS, start="2023-12-01",
                 overlay_kwargs=None, etf_kwargs=None, perp_kwargs=None, delay=0,
                 universe=None):
    book = StrategyBook(market, universe=universe)
    selections = {}
    for month in months:
        key = str(month.date())
        selections[key] = SEL.select_month(
            market, book, key, capital=capital, overlay_kwargs=overlay_kwargs,
            etf_kwargs=etf_kwargs, perp_kwargs=perp_kwargs, delay=delay)
    start_row = int(DAYS.get_loc(start))
    stop_row = len(DAYS)

    def target(day):
        sel = selections.get(SEL.month_start_key(day))
        if not sel or not sel.get("allocations"):
            return {}
        return SEL.composite_targets(book, sel, day)

    result, overlay = SEL.run_with_targets(
        market, target, start_row, stop_row, capital=capital, overlay_kwargs=overlay_kwargs,
        etf_kwargs=etf_kwargs, perp_kwargs=perp_kwargs, delay=delay)
    equity = result.equity_with_initial()
    stats = metric_summary(equity)
    stats["final_equity"] = float(equity.iloc[-1])
    stats["net_return"] = float(equity.iloc[-1] / capital - 1.0)
    stats["halts"] = len(overlay.halts)
    return stats, selections, equity


def build_jobs():
    jobs = []
    variants = {
        "max_asset": (0.24, 0.36),
        "max_gross": (0.80, 1.20),
        "target_vol": (0.064, 0.096),
        "halt_dd": (0.032, 0.048),
        "cooldown_sessions": (16, 24),
        "trade_band": (0.016, 0.024),
        "buy_buffer": (0.016, 0.024),
        "reserve": (800.0, 1200.0),
        "shrink": (0.16, 0.24),
        "vol_window": (48, 72),
    }
    for name, values in variants.items():
        for value in values:
            jobs.append(dict(kind="param", label=f"{name}={value}",
                             kwargs=dict(overlay_kwargs={name: value})))
    jobs.append(dict(kind="friction2", label="2x_friction_funding",
                     kwargs=dict(etf_kwargs={"double_friction": True},
                                 perp_kwargs={"double_friction": True,
                                              "stress_funding": True})))
    jobs.append(dict(kind="delay", label="delay_1_day", kwargs=dict(delay=1)))
    jobs.append(dict(kind="capacity", label="3K0", kwargs=dict(capital=3 * CAPITAL)))
    jobs.append(dict(kind="capacity", label="10K0", kwargs=dict(capital=10 * CAPITAL)))
    jobs.append(dict(kind="migration", label="reserve_5etfs",
                     kwargs=dict(months=MIGRATION_MONTHS, start="2025-12-01",
                                 universe=MIGRATION_UNIVERSE)))
    return jobs


_W = {}


def _init_worker():
    _W["market"] = Market.load()


def _run_job(job):
    started = time.time()
    market = _W["market"]
    stats, selections, equity = run_pipeline(market, **job["kwargs"])
    record = dict(kind=job["kind"], label=job["label"],
                  sharpe=stats["sharpe"], cagr=stats["cagr"], mdd=stats["mdd"],
                  calmar=stats["calmar"], net_return=stats["net_return"],
                  final_equity=stats["final_equity"], positive_ratio=stats["positive_ratio"],
                  positive_concentration=stats["positive_concentration"],
                  halts=stats["halts"], seconds=round(time.time() - started, 1))
    if job["kind"] == "migration":
        record["winners"] = ";".join(sel.get("winner") or "none"
                                     for sel in selections.values())
        record["families_enabled"] = int(sum(1 for sel in selections.values()
                                             if sel.get("families")))
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int,
                        default=min(14, max(1, (os.cpu_count() or 2) - 2)))
    parser.add_argument("--out", default="stress-results.csv")
    args = parser.parse_args()
    jobs = build_jobs()
    from multiprocessing import Pool
    rows = []
    started = time.time()
    with Pool(processes=args.workers, initializer=_init_worker) as pool:
        for record in pool.imap_unordered(_run_job, jobs):
            rows.append(record)
            pd.DataFrame(rows).to_csv(args.out, index=False, float_format="%g")
            print(f"{record['kind']:10s} {record['label']:22s} "
                  f"sharpe={record['sharpe']:.3f} cagr={record['cagr']:.4f} "
                  f"mdd={record['mdd']:.4f} net={record['net_return']:.4f} "
                  f"({record['seconds']}s) {len(rows)}/{len(jobs)} "
                  f"elapsed={time.time() - started:.0f}s", flush=True)
    print("stress done", flush=True)


if __name__ == "__main__":
    main()
