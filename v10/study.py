"""V10 confirmation replay: minimal policy + original three prespecified ablations."""
import v10._patch  # noqa: F401
import v6.study as _s
from v1_search import SPANS, WINDOWS, SEEDS, returns, sharpe
from v1_baselines import schedules
from v2.kernel import simulator
from v2.factors import holm
from v3.study import primary_market
from task7_analysis import resampled_annual_mean, dsr_stats, annual_groups
from v6.policy import reversal
from v8.policy import liquidate
import numpy as np
import pandas as pd
from market import DAYS, SCORE

ABL = ["no_r12_confirm", "no_selection", "no_family_equal"]
DIAG = ["two_month", "cash_slice", "bstar"]


def main(out):
    m = primary_market()
    pool, other = schedules(m)
    run = simulator(m)
    sig = reversal(m)
    plans, _, _ = _s.select(run, pool, sig)
    # add mandatory baselines via V6 builder's candidates? reuse baseline() for B*
    cands = {**pool, **{c + "_R12": _s.combine(t, sig, .5) for c, t in pool.items()}}
    switched, winner, table = _s.baseline(run, cands, other)
    plans.update(other, train_winner=winner, bstar=switched)
    # replay all
    nav = pd.DataFrame(index=DAYS[SCORE - 1:])
    reports, profits = [], []
    for name, t in plans.items():
        if name == "no_trade":
            nav[name] = 10000.
            continue
        path, row, pnl = _s.replay(out, name, m, run, t)
        nav[name] = path
        profits.append(dict(name=name, **pnl))
        reports.append(row)
    pd.DataFrame(profits).to_csv(out / "profits.csv", index=False)
    report = pd.DataFrame(reports)
    report.to_csv(out / "metrics.csv", index=False)
    print(report[["name", "sharpe", "cagr", "event_mdd", "final", "residual"]], flush=True)
    # paired tests: main vs ablations (Holm on 3), diagnostics separate, plus B*
    ret = nav.pct_change().iloc[1:]
    diff = ret[ABL + DIAG].rsub(ret.joint, axis=0)
    diff.to_csv(out / "differences.csv")
    rows = []
    for seed in SEEDS:
        for block in (20, 10, 40):
            group = []
            for control in ABL + DIAG:
                x = diff[control]
                obs = x.mean() * 365
                draws = resampled_annual_mean(x, block, draws=10000, seed=seed)
                p = (1 + np.sum(draws - obs >= obs)) / (len(draws) + 1)
                group.append(dict(control=control, seed=seed, block=block,
                                  delta_sr=sharpe(ret.joint) - sharpe(ret[control]),
                                  observed=obs, lower=np.percentile(draws, 5), p=p))
            mech = [r for r in group if r["control"] in ABL]
            for r, adj in zip(mech, holm(np.array([r["p"] for r in mech]))):
                r.update(holm=adj, passed=bool(adj <= 0.05 and r["lower"] > 0))
            rows.extend(group)
    table = pd.DataFrame(rows)
    table.to_csv(out / "paired.csv", index=False)
    print(table[(table.seed == 20260917) & (table.block == 20)].round(5).to_string(index=False), flush=True)
    # DSR over pools
    trial_cols = [c for c in nav.columns if c not in ("joint", "no_trade")]
    trials = ret[trial_cols]
    trials = trials.loc[:, trials.std() > 0]
    d = dsr_stats(ret.joint, trials)
    (out / "dsr.json").write_text(__import__("json").dumps(d, indent=2, default=float))
    annual = annual_groups(nav.joint)
    annual.to_csv(out / "annual.csv", index=False)
    monthly = nav.resample("ME").last().pct_change().iloc[1:]
    monthly.to_csv(out / "monthly.csv")
    nav.to_csv(out / "curves.csv.gz", float_format="%.15g")
    pd.DataFrame(table).to_csv(out / "baseline.csv", index=False)


if __name__ == "__main__":
    import sys
    from pathlib import Path
    main(Path(sys.argv[1]))
