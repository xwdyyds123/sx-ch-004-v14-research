"""Rerun all monthly fits on synthetic markets. Match controls on turnover and exposure only."""
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd

import null_test as nt
from strategies import StrategyBook
from v1_search import SEEDS, targets, stats
from v2.kernel import simulator
from v3.randomized import plan_v3
from v3.study import primary_market
from v5.selection import matched
from v6.policy import select, reversal, liquidate


def setup(m):
    global REAL
    REAL = m


def null(key):
    seed, k = key
    nt.BASE_SEED = seed
    m = nt.make_null_market(REAL, k)
    m = replace(m, fx=np.ones_like(m.fx))
    run = simulator(m)
    plans, _, _ = select(run, targets(m, StrategyBook(m)), reversal(m))
    e, turn, exposure = run(liquidate(plans["joint"], m.calendar))
    return dict(seed=seed, trial=k, **stats(e), turnover=turn, exposure=exposure)


def main(out):
    m = primary_market()
    run = simulator(m)
    plans, _, history = select(run, targets(m, StrategyBook(m)), reversal(m), vectors=True)
    e, turn, exposure = run(liquidate(plans["joint"], m.calendar))
    sr = stats(e)["sharpe"]
    rows = []
    with Pool(5, initializer=setup, initargs=(m,)) as workers:
        for seed in SEEDS:
            tests = list(workers.imap(null, [(seed, k) for k in range(100)]))
            pd.DataFrame(tests).to_csv(out/f"null-{seed}.csv", index=False)
            n = sum(x["sharpe"] >= sr for x in tests)
            valid = ge = 0
            controls = []
            for k in range(10000):
                fake = plan_v3(seed, k, history)
                path, tt, xx = run(liquidate(fake, m.calendar))
                score = stats(path)["sharpe"]
                ok = np.isfinite(score) and matched(tt, xx, turn, exposure)
                controls.append(dict(seed=seed, trial=k, sharpe=score, turnover=tt, exposure=xx, valid=ok))
                valid += int(ok)
                ge += int(ok and score >= sr)
                if (k+1) % 1000 == 0 and valid >= 200:
                    break
            pd.DataFrame(controls).to_csv(out/f"controls-{seed}.csv", index=False)
            rows.append(dict(seed=seed, observed=sr, turnover=turn, exposure=exposure,
                             null_ge=n, null_p=(1+n)/101, generated=len(controls), valid=valid,
                             ge=ge, p=(1+ge)/(1+valid) if valid >= 200 else np.nan))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(out/"summary.csv", index=False)
