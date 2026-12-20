"""V9 randomized replay: V6 randomized pipeline under V9 k=0.5 allocation + V8 terminal exit.

Run V9 in-process (no Pool spawn) so the V9 monkey-patched weights/liquidation are
inherited by all seeds. Each seed's 100 nulls + controls are computed sequentially;
this avoids spawn issues on this machine while producing identical statistics.
"""
import v9._patch  # noqa: F401
from v6 import randomized as _r6


def main(out):
    # v6.randomized.main uses Pool(5) with spawn on Windows inside an imported wrapper;
    # reuse its setup but iterate seeds in-process instead of multiprocessing.
    import numpy as np
    import pandas as pd
    from strategies import StrategyBook
    from v1_search import SEEDS, targets, stats
    from v2.kernel import simulator
    from v3.randomized import plan_v3
    from v3.study import primary_market
    from v5.selection import matched
    from v6.policy import select, reversal, liquidate
    import null_test as nt
    from dataclasses import replace

    m = primary_market()
    run = simulator(m)
    plans, _, history = select(run, targets(m, StrategyBook(m)), reversal(m), vectors=True)
    e, turn, exposure = run(liquidate(plans["joint"], m.calendar))
    sr = stats(e)["sharpe"]
    rows = []
    for seed in SEEDS:
        tests = []
        for k in range(100):
            nt.BASE_SEED = seed
            nm = nt.make_null_market(m, k)
            nm = replace(nm, fx=np.ones_like(nm.fx))
            nrun = simulator(nm)
            nplans, _, _ = select(nrun, targets(nm, StrategyBook(nm)), reversal(nm))
            ee, tt, xx = nrun(liquidate(nplans["joint"], nm.calendar))
            tests.append(dict(seed=seed, trial=k, **stats(ee), turnover=tt, exposure=xx))
        pd.DataFrame(tests).to_csv(out / f"null-{seed}.csv", index=False)
        n = sum(x["sharpe"] >= sr for x in tests)
        valid = ge = 0
        controls = []
        for k in range(10000):
            fake = plan_v3(seed, k, history)
            path, tt, xx = run(liquidate(fake, m.calendar))
            score = stats(path)["sharpe"]
            ok = bool(np.isfinite(score) and matched(tt, xx, turn, exposure))
            controls.append(dict(seed=seed, trial=k, sharpe=score, turnover=tt, exposure=xx, valid=ok))
            valid += int(ok)
            ge += int(ok and score >= sr)
            if (k + 1) % 1000 == 0 and valid >= 200:
                break
        pd.DataFrame(controls).to_csv(out / f"controls-{seed}.csv", index=False)
        rows.append(dict(seed=seed, observed=sr, turnover=turn, exposure=exposure,
                         null_ge=n, null_p=(1 + n) / 101, generated=len(controls), valid=valid,
                         ge=ge, p=(1 + ge) / (1 + valid) if valid >= 200 else np.nan))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
