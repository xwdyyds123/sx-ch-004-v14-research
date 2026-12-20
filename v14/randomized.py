"""V14 randomized: in-process null (6 seeds x 100) + same-turnover controls."""
import numpy as np, pandas as pd
from dataclasses import replace
import null_test as nt
from strategies import StrategyBook
from v1_search import SEEDS, targets, stats, SPANS, WINDOWS
from v2.kernel import simulator
from v3.randomized import plan_v3
from v3.study import primary_market
from v5.selection import matched
from v6.policy import reversal, combine
from v8.policy import liquidate
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from market import SCORE
import v14.policy as P
from v2.selection import pick


def run_seed(out, seed):
    m = primary_market(); run = simulator(m)
    pool = targets(m, StrategyBook(m)); sig = reversal(m)
    plans = P.select(run, pool, sig)
    e, turn, exposure = run(liquidate(plans["joint"], m.calendar))
    sr = stats(e)["sharpe"]
    hist = []
    for i, j in SPANS:
        if i < SCORE:
            continue
        chosen, _, r, exp = pick(run, pool, i, False, None)
        begin = WINDOWS[i][0]
        t = np.zeros_like(pool["T01"][begin:i])
        if chosen:
            for cid in chosen.values():
                t += pool[cid][begin:i] / len(chosen)
        hist.append(combine(t, sig[begin:i], P.SHARE))
    tests = []
    for k in range(100):
        nt.BASE_SEED = seed
        nm = replace(nt.make_null_market(m, k), fx=np.ones_like(m.fx))
        nrun = simulator(nm)
        nplans = P.select(nrun, targets(nm, StrategyBook(nm)), reversal(nm))
        ee, tt, xx = nrun(liquidate(nplans["joint"], nm.calendar))
        tests.append(dict(seed=seed, trial=k, **stats(ee), turnover=tt, exposure=xx))
    pd.DataFrame(tests).to_csv(out / f"null-{seed}.csv", index=False)
    n = sum(x["sharpe"] >= sr for x in tests)
    valid = ge = 0; controls = []
    for k in range(10000):
        fake = plan_v3(seed, k, hist)
        path, tt, xx = run(liquidate(fake, m.calendar))
        score = stats(path)["sharpe"]
        ok = bool(np.isfinite(score) and matched(tt, xx, turn, exposure))
        controls.append(dict(seed=seed, trial=k, sharpe=score, turnover=tt, exposure=xx, valid=ok))
        valid += int(ok); ge += int(ok and score >= sr)
        if (k + 1) % 1000 == 0 and valid >= 200:
            break
    pd.DataFrame(controls).to_csv(out / f"controls-{seed}.csv", index=False)
    return dict(seed=seed, observed=sr, turnover=turn, exposure=exposure,
                     null_ge=n, null_p=(1 + n) / 101, generated=len(controls), valid=valid,
                ge=ge, p=(1 + ge) / (1 + valid) if valid >= 200 else np.nan)



def main(out):
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(out)
    with ProcessPoolExecutor(max_workers=len(SEEDS)) as workers:
        jobs = [workers.submit(run_seed, out, seed) for seed in SEEDS]
        rows = [job.result() for job in jobs]
    print(rows, flush=True)
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)


if __name__ == "__main__":
    import sys
    main(Path(sys.argv[1]))
