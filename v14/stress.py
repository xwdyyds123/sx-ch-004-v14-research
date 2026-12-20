"""V14 stress replay: cost2, delay, 3K0/10K0, parameter neighbourhood, migration (old/new ETF)."""
import numpy as np, pandas as pd
from market import DAYS, SCORE, MIGRATE
from v1_baselines import schedules
from v2.kernel import simulator
from v6.policy import reversal, liquidate
from v3.study import primary_market
from metrics import summary as MS
from v2.robustness import parameters
import v14.policy as P


def main(out):
    m = primary_market(); pool, other = schedules(m); sig = reversal(m)
    rows = []
    jobs = [("joint", {}), ("cost2", dict(cost=2.0)), ("delay", dict(delay=True)),
            ("30000", dict(capital=30000.0)), ("100000", dict(capital=100000.0))] + \
           [(f"{k}={v}", {k: v}) for k, v in parameters()]
    for label, opts in jobs:
        eng = simulator(m, **opts)
        pp = P.select(eng, pool, sig)
        d = int(opts.get("delay", False))
        t = liquidate(pp["joint"], m.calendar, d)
        e, tt, xx = eng(t)
        s = MS(pd.Series(e, index=DAYS[SCORE - 1:]))
        rows.append(dict(name=label, sharpe=s["sharpe"], cagr=s["cagr"], mdd=s["mdd"],
                         event_mdd=s["mdd"], final=float(e[-1])))
        print(label, round(s["sharpe"], 4), round(s["cagr"], 4), flush=True)
    pd.DataFrame(rows).to_csv(out / "scenarios.csv", index=False)


if __name__ == "__main__":
    import sys
    from pathlib import Path
    main(Path(sys.argv[1]))
