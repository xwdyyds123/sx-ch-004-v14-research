"""V14 full study: policy replay, official three ablations, paired bootstrap (6 seeds x 3 blocks x 10000)."""
import numpy as np, pandas as pd, json
from market import DAYS, SCORE
from v1_baselines import schedules
from v2.kernel import simulator
from v6.policy import reversal
from v3.study import primary_market
from metrics import summary as MS
from task7_analysis import resampled_annual_mean, dsr_stats, annual_groups
from v1_search import SEEDS, sharpe, returns
from v2.factors import holm
import v14.policy as P
import v6.policy as _p6
from v6.study import replay, baseline

ABL = ["no_selection", "no_adaptive", "no_state"]
DIAG = ["bstar", "risk_parity", "buy_hold"]


def main(out):
    m = primary_market()
    pool, other = schedules(m)
    run = simulator(m)
    sig = reversal(m)
    plans = P.select(run, pool, sig)
    # bstar via v6 baseline on extended candidates (pool + R12-combined)
    cands = {**pool, **{c + "_R12": _p6.combine(t, sig, .5) for c, t in pool.items()}}
    switched, winner, table = baseline(run, cands, other)
    plans.update(other, train_winner=winner, bstar=switched)
    # V6-style month-end-equity B* from other only? use baseline() output as bstar
    nav = pd.DataFrame(index=DAYS[SCORE - 1:])
    reports, profits = [], []
    for name, t in plans.items():
        if name == "no_trade":
            nav[name] = 10000.
            continue
        e = run(_p6.liquidate(t, m.calendar))[0]
        nav[name] = e
        s = MS(pd.Series(e, index=DAYS[SCORE - 1:]))
        reports.append(dict(name=name, **{k: s[k] for k in ("sharpe", "cagr", "mdd", "calmar",
                          "positive_ratio", "positive_concentration")}, final=float(e[-1])))
    rep = pd.DataFrame(reports).set_index("name")
    rep.to_csv(out / "metrics.csv")
    print(rep[["sharpe", "cagr", "mdd", "final"]].round(4).to_string(), flush=True)
    ret = nav.pct_change().iloc[1:]
    cols = ABL + ["bstar", "risk_parity", "buy_hold"]
    diff = ret[cols].rsub(ret.joint, axis=0)
    rows = []
    for seed in SEEDS:
        for block in (20, 10, 40):
            group = []
            for control in cols:
                x = diff[control]
                obs = x.mean() * 365
                d = resampled_annual_mean(x, block, draws=10000, seed=seed)
                p = (1 + np.sum(d - obs >= obs)) / (len(d) + 1)
                group.append(dict(control=control, seed=seed, block=block,
                                  delta_sr=sharpe(ret.joint) - sharpe(ret[control]),
                                  observed=obs, lower=float(np.percentile(d, 5)), p=float(p)))
            mech = [r for r in group if r["control"] in ABL]
            for r, adj in zip(mech, holm(np.array([r["p"] for r in mech]))):
                r.update(holm=float(adj), passed=bool(adj <= 0.05 and r["lower"] > 0))
            rows.extend(group)
    table = pd.DataFrame(rows)
    table.to_csv(out / "paired.csv", index=False)
    print(table[(table.seed == 20260917) & (table.block == 20)].round(5).to_string(index=False), flush=True)
    tc = [c for c in nav.columns if c not in ("joint", "no_trade")]
    tr = ret[tc]; tr = tr.loc[:, tr.std() > 0]
    (out / "dsr.json").write_text(json.dumps(dsr_stats(ret.joint, tr), indent=2, default=float))
    annual_groups(nav.joint).to_csv(out / "annual.csv", index=False)
    nav.resample("ME").last().pct_change().iloc[1:].to_csv(out / "monthly.csv")
    nav.to_csv(out / "curves.csv.gz", float_format="%.15g")


if __name__ == "__main__":
    import sys
    from pathlib import Path
    main(Path(sys.argv[1]))
