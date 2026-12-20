"""V10 randomized: in-process null + same-turnover controls (no Windows spawn)."""
import v10._patch  # noqa: F401
import numpy as np, pandas as pd
from dataclasses import replace
import null_test as nt
from strategies import StrategyBook
from v1_search import SEEDS, targets, stats
from v2.kernel import simulator
from v3.randomized import plan_v3
from v3.study import primary_market
from v5.selection import matched
from v6.policy import reversal, liquidate
from v10 import policy as P


def main(out):
    m = primary_market()
    run = simulator(m)
    plans, _, history = __import__("v6.policy", fromlist=["select"]).select(
        run, targets(m, StrategyBook(m)), reversal(m), vectors=True)
    # above uses replaced select via v10 patch; vectors flag not accepted -> fallback:
    e, turn, exposure = run(liquidate(plans["joint"], m.calendar))
    sr = stats(e)["sharpe"]
    print("observed", sr, flush=True)
    # rebuild history for random template
    from v1_search import SPANS, WINDOWS
    from v6.policy import combine
    from v2.selection import pick
    from v3.study import blend_select  # not needed
    hist = []
    pool, other = __import__("v1_baselines", fromlist=["schedules"]).schedules(m)
    for i, j in SPANS:
        if i < SCORE:
            continue
        chosen, _, r, exp = pick(run, pool, i, False, None)
        begin = WINDOWS[i][0]
        t = np.zeros_like(pool["T01"][begin:i])
        core = list(chosen.values())
        if core:
            for cid in core:
                t += pool[cid][begin:i] / len(core)
        hist.append(combine(t, reversal(m)[begin:i], P.SHARE))
    rows = []
    for seed in SEEDS:
        tests = []
        for k in range(100):
            nt.BASE_SEED = seed
            nm = replace(nt.make_null_market(m, k), fx=np.ones_like(m.fx))
            nrun = simulator(nm)
            nplans, _, _ = P.select(nrun, targets(nm, StrategyBook(nm)), reversal(nm))
            ee, tt, xx = nrun(liquidate(nplans["joint"], nm.calendar))
            tests.append(dict(seed=seed, trial=k, **stats(ee), turnover=tt, exposure=xx))
        pd.DataFrame(tests).to_csv(out / f"null-{seed}.csv", index=False)
        n = sum(x["sharpe"] >= sr for x in tests)
        valid = ge = 0
        controls = []
        for k in range(10000):
            fake = plan_v3(seed, k, hist)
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


if __name__ == "__main__":
    import sys
    from pathlib import Path
    main(Path(sys.argv[1]))
