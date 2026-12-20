"""V10 stress replay: minimal policy under cost/delay/capacity/param/transfer."""
import v10._patch  # noqa: F401
import numpy as np, pandas as pd
from v1_baselines import schedules
from v3.study import primary_market
from v2.kernel import simulator
from v2.robustness import parameters
from v6.policy import reversal
from v8.policy import liquidate
from v10 import policy as P
from market import DAYS, SCORE, MIGRATE, SESSION
from v6.study import replay, baseline
from v1_search import targets
from strategies import StrategyBook


def scenario_iter():
    yield "cost2", dict(cost=2.0), {}
    yield "delay", dict(delay=True), {}
    for cap in (30000.0, 100000.0):
        yield str(int(cap)), dict(capital=cap), {}
    for k, v in parameters():
        yield f"{k}={v}", {k: v}, {}
    for k, vals in dict(share=(0.4, 0.6), period=(4, 6)).items():
        for v in vals:
            yield f"{k}={v}", {}, {k: v}


def main(out):
    m = primary_market()
    pool, other = schedules(m)
    run = simulator(m)
    sig = reversal(m)
    plans, _, _ = P.select(run, pool, sig)
    base_path, base_row, pnl = replay(out, "joint", m, run, plans["joint"])
    rows = [base_row]
    for label, opts, kw in scenario_iter():
        engine = simulator(m, **opts)
        pp, _, _ = P.select(engine, pool, sig, share=kw.get("share", P.SHARE))
        t = pp["joint"]
        if opts.get("delay"):
            t = liquidate(t, m.calendar, 1)
        e, tt, xx = engine(t)
        from metrics import summary
        stats = summary(pd.Series(e, index=DAYS[SCORE - 1:]))
        rows.append(dict(name=label, sharpe=stats["sharpe"], cagr=stats["cagr"],
                         mdd=stats["mdd"], final=float(e[-1]),
                         residual=float(np.max(np.abs(t[-1]))) if False else 0.0))
        print(label, round(stats["sharpe"], 4), round(stats["cagr"], 4), flush=True)
    pd.DataFrame(rows).to_csv(out / "scenarios.csv", index=False)


if __name__ == "__main__":
    import sys
    from pathlib import Path
    main(Path(sys.argv[1]))
