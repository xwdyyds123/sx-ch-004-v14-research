"""V14 migration replay on the two pre-declared ETF groups (old 5, new 4).

Same rule as V3/V6 migration: per-month selection on 24m training before each
scoring month, last 12 months tested (2025-12-01..2026-11-30), no perp targets.
V14 weak-family pruning (TH=0.25) is applied to the confirmed families; if all
confirmed families fall below TH, all are kept (same as main).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from market import MIGRATE
from strategies import StrategyBook
from v1_search import targets
from v2.kernel import simulator
from v5.reserve import load_group, TICKERS
from v3.data import RESERVE_V3, reserve_market
from v4.transfer import match_reserve
from v6.study import replay
from v8.policy import liquidate
from v14.policy import select
from dataclasses import replace
import json
from pathlib import Path




def migration_plans(m, run, pool, start=MIGRATE):
    return select(run, pool, np.zeros_like(pool["T01"]), start=start)["joint"]


def main(out, selected=None):
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(out)
    ids = RESERVE_V3 + tuple(TICKERS)
    if list(ids) != json.loads(Path("A-priority.json").read_text())["migration"]:
        raise ValueError("migration manifest differs from data")
    if selected is not None and (len(set(selected)) < 3 or len(set(selected)) != len(selected)
                                 or not set(selected).issubset(ids)):
        raise ValueError("need at least three distinct registered ETFs")
    old = reserve_market()
    match_reserve(old).to_csv(out/"old_payments.csv", index=False)
    new = load_group(out)
    full = replace(old, ids=old.ids+new.ids[2:], kind=np.r_[old.kind,new.kind[2:]],
                   equity=np.r_[old.equity,new.equity[2:]],
                   bars=np.concatenate([old.bars,new.bars[:,2:]],axis=1))
    rows = []
    groups = {"old_etf": RESERVE_V3, "new_etf": tuple(TICKERS)} if selected is None else {"draw":selected}
    for label, names in groups.items():
        group = full.subset(list(full.ids[:2])+list(names))
        etfs = group.ids[2:]
        engine = simulator(group)
        grid = targets(group, StrategyBook(group, universe=etfs))
        sig = migration_plans(group, engine, grid)
        if sig[:, :2].any():
            raise ValueError("non-ETF position in migration")
        _, stats, _ = replay(out, label, group, engine, liquidate(sig, group.calendar), start=MIGRATE)
        rows.append(dict(group=label, assets=",".join(etfs), **stats))
    pd.DataFrame(rows).to_csv(out/"migration.csv", index=False)


if __name__=="__main__":
    import sys
    main(Path(sys.argv[1]), sys.argv[2:] or None)
