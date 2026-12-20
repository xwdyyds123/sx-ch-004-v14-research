"""Reconcile V3.1 fills. Separate the three mechanism tests from legacy comparisons."""
import numpy as np
import pandas as pd

from market import DAYS, SCORE
from strategies import FAMILY_CONFIGS, StrategyBook
from task7_analysis import resampled_annual_mean
from v1_baselines import schedules
from v1_search import targets, SEEDS
from v2.audit import reconcile
from v2.factors import holm
from v2.kernel import simulator
from v2.selection import bstar
from v2.study import trace_frame, GZ
from v3.study import blend_select, delayed, primary_market


def equal_pool(pool):
    return sum(sum(pool[c] for c in ids)/len(ids)
               for ids in FAMILY_CONFIGS.values()) / len(FAMILY_CONFIGS)


def main(out):
    m = primary_market()
    pool, other = schedules(m)
    run = simulator(m)
    sel = blend_select(m, run, pool)
    rows, contributions = [], []
    curves = pd.DataFrame(index=DAYS[SCORE-1:])

    def check(name, t, engine=run, market=m, capital=10000., cost=1.):
        frame, detail = trace_frame(market, engine, t)
        audit, pnl = reconcile(market, frame, capital, cost)
        frame.to_csv(out/(name+".csv.gz"), compression=GZ)
        curves[name] = np.r_[capital, frame.nav]
        pos = [v for v in pnl.values() if v > 0]
        rows.append(dict(name=name, **detail, **audit, positive_assets=len(pos),
                         concentration=max(pos)/sum(pos) if pos else np.nan,
                         calmar_event=detail["cagr"]/audit["event_mdd"],
                         pending_end=frame.pending.iloc[-1]))
        contributions.append(dict(name=name, **pnl))

    check("main", sel["signal"])
    check("bstar", bstar(run, other, sel["winner"])[0])
    check("no_selection", equal_pool(pool))
    check("no_gate", blend_select(m, run, pool, require_positive=False)["signal"])
    check("equal_alloc", sel["A"])
    check("delay", delayed(sel["signal"]))
    for name, capital, cost in [("3K0", 30000., 1.), ("10K0", 100000., 1.), ("cost2", 10000., 2.)]:
        engine = simulator(m, capital, cost)
        check(name, blend_select(m, engine, pool)["signal"], engine, m, capital, cost)

    best = max(contributions[0].keys()-{"name"}, key=contributions[0].get)
    ids = [s for s in m.ids if s != best]
    ex = m.subset(ids) if best not in m.ids[:2] else m
    engine = simulator(ex)
    reduced = targets(ex, StrategyBook(ex, universe=ids))
    check("without_"+best, blend_select(ex, engine, reduced)["signal"], engine, ex)
    pd.DataFrame(rows).to_csv(out/"audit.csv", index=False)
    pd.DataFrame(contributions).to_csv(out/"assets.csv", index=False)
    curves.to_csv(out/"curves.csv.gz", compression=GZ)

    ret = curves.pct_change().iloc[1:]
    diff = ret[["no_selection", "no_gate", "equal_alloc"]].rsub(ret.main, axis=0)
    diff.to_csv(out/"differences.csv")
    tests = []
    for seed in SEEDS:
        for name, series in diff.items():
            obs = series.mean()*365
            draws = resampled_annual_mean(series, 20, seed=seed)
            p = (1+np.sum(draws-obs >= obs))/(len(draws)+1)
            tests.append(dict(seed=seed, name=name, observed=obs, p=p, lower=np.percentile(draws, 5)))
        for row, adj in zip(tests[-3:], holm(np.array([r["p"] for r in tests[-3:]]))):
            row["holm"] = adj
            row["passed"] = adj <= .05 and row["lower"] > 0
    pd.DataFrame(tests).to_csv(out/"mechanisms.csv", index=False)
    print(pd.DataFrame(rows)[["name","sharpe","cagr","event_mdd","max_nav_diff"]])
