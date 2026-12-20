"""Scenario-wise refits, with no choice of best parameter and no changes to the main run."""
import numpy as np
import pandas as pd

from market import MIGRATE, SESSION
from strategies import StrategyBook
from task7_analysis import bootstrap_record
from v1_baselines import schedules
from v1_search import stats, targets
from v2.kernel import simulator
from v2.robustness import parameters
from v2.selection import bstar
from v3.data import RESERVE_V3, reserve_market
from v3.study import primary_market, blend_select
from v4.transfer import match_reserve
from v5.reserve import TICKERS, load_group
from v6.policy import select, reversal, liquidate
from v6.study import build, replay


def scenarios():
    yield "cost2", {"cost": 2.}, {}
    yield "delay", {"delay": True}, {}
    for capital in (30000., 100000.):
        yield str(int(capital)), {"capital": capital}, {}
    for key, value in parameters():
        yield f"{key}={value}", {key: value}, {}
    for key, values in dict(equal=(.32, .48), share=(.4, .6), months=(1, 3), period=(4, 6)).items():
        for v in values:
            yield f"{key}={v}", {}, {key: v}


def main(out):
    m = primary_market()
    pool, other = schedules(m)
    run = simulator(m)
    plans, _, _, _ = build(m, run, pool, other)
    main_eq, main_row, pnl = replay(out, "joint", m, run, plans["joint"])
    results = [main_row]
    # Secondary comparison under the old V3.1 reference, without changing V6 gates.
    legacy = bstar(run, other, blend_select(m, run, pool)["winner"])[0]
    old, row, _ = replay(out, "legacy", m, run, legacy)
    results.append(row)
    sensitivity = []
    for name in ("legacy", "bstar", "risk_parity"):
        ref = old if name == "legacy" else replay(out, name, m, run, plans[name])[0]
        diff = (main_eq.pct_change()-ref.pct_change()).iloc[1:]
        for length in (10, 20, 40):
            sensitivity.append(bootstrap_record(name, diff, block=length))
    pd.DataFrame(sensitivity).to_csv(out/"reference_check.csv", index=False)

    best = max(pnl, key=pnl.get)
    keep = [s for s in m.ids if s != best]
    reduced = m if best in m.ids[:2] else m.subset(keep)
    reduced_run = simulator(reduced)
    small = targets(reduced, StrategyBook(reduced, universe=keep))
    signal = reversal(reduced)
    if best in m.ids[:2]:
        signal[:, m.ids.index(best)] = 0.
    reduced_plan = select(reduced_run, small, signal)[0]["joint"]
    results.append(replay(out, "without_"+best, reduced, reduced_run, reduced_plan)[1])
    old_group = reserve_market()
    match_reserve(old_group).to_csv(out/"old_payments.csv", index=False)
    for label, group, ids in [("old_etf", old_group, RESERVE_V3),
                              ("new_etf", load_group(out), tuple(TICKERS))]:
        engine = simulator(group)
        grid = targets(group, StrategyBook(group, universe=ids))
        plan = select(engine, grid, np.zeros_like(grid["T01"]), start=MIGRATE)[0]["joint"]
        if plan[:, :2].any():
            raise ValueError("non-ETF position")
        results.append(replay(out, label, group, engine, plan, start=MIGRATE)[1])

    selections = []
    for label, opts, policy in scenarios():
        engine = simulator(m, **opts)
        paths, _, table, _ = build(m, engine, pool, other, **policy)
        selections.extend(dict(scenario=label, **row) for row in table)
        delay = int(opts.get("delay", False))
        ref = stats(engine(liquidate(paths["bstar"], m.calendar, delay))[0])
        if "=" in label:
            detail = dict(name=label, **stats(engine(liquidate(paths["joint"], m.calendar))[0]))
        else:
            _, detail, _ = replay(out, label, m, engine, paths["joint"], **opts)
        if label == "100000":
            # Post-hoc liquidity diagnostic. The registered last-day test remains above.
            gradual = paths["joint"].copy()
            gradual[np.flatnonzero(m.calendar[:, SESSION])[-5]:, 2:] = 0.
            check = replay(out, "early_exit_100000", m, engine, gradual, **opts)[1]
            pd.DataFrame([check]).to_csv(out/"posthoc_exit.csv", index=False)
        detail.update(bstar=ref["sharpe"], delta=detail["sharpe"]-ref["sharpe"],
                      positive=detail["final"] > opts.get("capital", 10000.) and
                               detail["sharpe"] > ref["sharpe"])
        results.append(detail)
        print(label, round(detail["sharpe"], 4), round(detail["delta"], 4), flush=True)
    pd.DataFrame(results).to_csv(out/"scenarios.csv", index=False)
    pd.DataFrame(selections).to_csv(out/"baseline.csv", index=False)
