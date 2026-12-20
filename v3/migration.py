"""In-domain migration test on five fresh reserve ETFs (24m train before test, 12m test)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import v1_search as V1
from market import DAYS
from strategies import StrategyBook
from v2.kernel import simulator
from v2.selection import allocations, pick
from v3.data import RESERVE_V3, archive_manifest, reserve_market

END = V1.END
SPANS = V1.SPANS
FIRST = V1.FIRST
TEST_START = int(DAYS.get_loc("2025-12-01"))
BLEND_A = 0.4


def migration_signal(m, run, pool, start_row=TEST_START):
    signal = np.zeros((END, len(m.ids)))
    picks = []
    for i, j in SPANS:
        if i < start_row or i < FIRST:
            continue
        chosen, winner, r, exp = pick(run, pool, i, False, None)
        picks.append(dict(month=str(DAYS[i].date())[:7], chosen=dict(chosen), winner=winner))
        if not chosen:
            continue
        core = list(chosen.values())
        w = allocations(np.array([r[x] for x in core]), np.array([exp[x] for x in core]))
        for idx, cid in enumerate(core):
            weight = BLEND_A / len(core) + (1 - BLEND_A) * w["C"][idx]
            signal[i:j] += weight * pool[cid][i:j]
    return signal, picks


def main(out_dir):
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(out)
    m = reserve_market()
    book = StrategyBook(m, universe=RESERVE_V3)
    pool = V1.targets(m, book)
    run = simulator(m)
    signal, picks = migration_signal(m, run, pool)
    equity, turnover, exposure = run(signal, start=TEST_START, stop=END)
    eq = pd.Series(equity, index=DAYS[TEST_START - 1:])
    rets = eq.pct_change().dropna()
    stats = dict(
        net_return=float(equity[-1] / equity[0] - 1.0),
        sharpe=float(rets.mean() / rets.std(ddof=1) * np.sqrt(365)) if rets.std(ddof=1) > 0 else None,
        mdd=float(np.max(1.0 - equity / np.maximum.accumulate(equity))),
        final=float(equity[-1]), turnover=float(turnover), exposure=float(exposure))
    eq.index.name = "date"
    eq.to_csv(out / "migration_curve.csv", float_format="%.15g")
    pd.DataFrame(picks).to_csv(out / "migration_selections.csv", index=False)
    payload = dict(stats=stats, picks=picks, reserve=list(RESERVE_V3),
                   test_start=str(DAYS[TEST_START].date()),
                   test_end=str(DAYS[END - 1].date()),
                   manifest=archive_manifest())
    (out / "migration.json").write_text(json.dumps(payload, indent=2, default=float),
                                        encoding="utf8")
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in stats.items()})


if __name__ == "__main__":
    from v3.run import run_steps
    run_steps(["migration"])
