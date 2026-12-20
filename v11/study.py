"""V11 confirmation replay: V6 policy + V2 state module; official §5.3 ablations."""
import numpy as np, pandas as pd, json
from market import DAYS, SCORE
from v1_baselines import schedules
from v2.kernel import simulator
from v6.policy import reversal, liquidate
from v3.study import primary_market
from metrics import summary as MS
from task7_analysis import resampled_annual_mean, dsr_stats, annual_groups
from v1_search import SEEDS, sharpe
from v2.factors import holm
import v11.policy as P
import v6.study as _s
from v6.study import replay, baseline

ABL = ["no_selection", "no_state", "no_adaptive"]
DIAG = ["no_confirm", "confirm", "cash_slice", "monthly", "equal_alloc_v6"]
BASELINES = ["bstar", "risk_parity", "buy_hold", "train_winner", "original_T", "original_R",
             "original_X", "original_C", "family_equal"]


def main(out):
    m = primary_market()
    pool, other = schedules(m)
    run = simulator(m)
    sig = reversal(m)
    plans, _, _ = P.select(run, pool, sig)
    cands = {**pool, **{c + "_R12": _s.combine(t, sig, .5) for c, t in pool.items()}}
    switched, winner, table = baseline(run, cands, other)
    plans.update(other, train_winner=winner, bstar=switched)
    nav = pd.DataFrame(index=DAYS[SCORE - 1:])
    reports, profits = [], []
    for name, t in plans.items():
        if name == "no_trade":
            nav[name] = 10000.
            continue
        path, row, pnl = replay(out, name, m, run, t)
        nav[name] = path
        profits.append(dict(name=name, **pnl))
        reports.append(row)
    pd.DataFrame(profits).to_csv(out / "profits.csv", index=False)
    report = pd.DataFrame(reports)
    report.to_csv(out / "metrics.csv", index=False)
    print(report[["name", "sharpe", "cagr", "event_mdd", "final", "residual"]].to_string(), flush=True)
    ret = nav.pct_change().iloc[1:]
    cols = ABL + DIAG + ["bstar"]
    diff = ret[cols].rsub(ret.joint, axis=0)
    rows = []
    for seed in SEEDS:
        for block in (20, 10, 40):
            group = []
            for control in cols:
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
    trial_cols = [c for c in nav.columns if c not in ("joint", "no_trade")]
    tr = ret[trial_cols]
    tr = tr.loc[:, tr.std() > 0]
    (out / "dsr.json").write_text(json.dumps(dsr_stats(ret.joint, tr), indent=2, default=float))
    annual_groups(nav.joint).to_csv(out / "annual.csv", index=False)
    nav.resample("ME").last().pct_change().iloc[1:].to_csv(out / "monthly.csv")
    nav.to_csv(out / "curves.csv.gz", float_format="%.15g")


if __name__ == "__main__":
    import sys
    from pathlib import Path
    main(Path(sys.argv[1]))
