"""Closed-book V6 comparison, same-budget B*, registered paired tests and sensitivity."""
import json
from math import e, sqrt
from statistics import NormalDist

import numpy as np
import pandas as pd

from baselines import choose_baseline
from market import DAYS, SCORE, SESSION
from metrics import summary
from task7_analysis import dsr_stats, annual_groups, resampled_annual_mean
from v1_baselines import schedules
from v1_search import SPANS, WINDOWS, SEEDS, returns, sharpe
from v2.audit import reconcile
from v2.factors import holm
from v2.kernel import simulator
from v2.selection import states
from v2.study import trace_frame, GZ
from v3.study import primary_market
from v6.policy import select, combine, liquidate, reversal


def baseline(run, candidates, other, spans=SPANS):
    switched = np.zeros_like(other["no_trade"])
    winner = np.zeros_like(switched)
    rows = []
    for i, j in spans:
        if i < SCORE:
            continue
        begin, edges = WINDOWS[i]
        split = edges[2]
        fit = {k: sharpe(returns(run(t, begin, split)[0])) for k, t in candidates.items()}
        valid = [k for k, value in fit.items() if np.isfinite(value)]
        config = min(valid, key=lambda k: (-fit[k], k), default=None)
        picked = candidates[config] if config else other["no_trade"]
        winner[i:j] = picked[i:j]
        paths = dict(other, train_winner=picked)
        scores = {k: 0. if k == "no_trade" else sharpe(returns(run(t, split, i)[0]))
                  for k, t in paths.items()}
        best, _ = choose_baseline(scores)
        switched[i:j] = paths[best][i:j]
        rows.append(dict(month=DAYS[i].date(), train_start=DAYS[begin].date(),
                         validation_start=DAYS[split].date(), config=config, chosen=best,
                         **scores, **{"fit_"+k: v for k, v in fit.items()}))
    return switched, winner, rows


def build(m, run, pool, other, period=5, **settings):
    signal = reversal(m, period)
    plans, choices, _ = select(run, pool, signal, controls=True, **settings)
    candidates = {**pool, **{c+"_R12": combine(t, signal, settings.get("share", .5))
                             for c, t in pool.items()}}
    switched, winner, table = baseline(run, candidates, other)
    plans.update(other, train_winner=winner, bstar=switched)
    return plans, choices, table, candidates


def replay(out, name, m, run, t, *, start=SCORE, capital=10000., cost=1., delay=0):
    orders = liquidate(t, m.calendar, delay)
    trace, metrics = trace_frame(m, run, orders, start)
    audit, pnl = reconcile(m, trace, capital, cost)
    trace.to_csv(out/(name+".csv.gz"), compression=GZ)
    path = pd.Series(np.r_[capital, trace.nav], index=DAYS[start-1:])
    info = summary(path)
    fee = trace.filter(like="fee_").to_numpy()
    last = np.flatnonzero(m.calendar[:, SESSION])[-1]-start
    closing = fee[last, 2:].sum()+fee[-1, :2].sum()*m.fx[-1]
    pos = [v for v in pnl.values() if v > 0]
    row = dict(name=name, **metrics, **audit, positive_months=info["positive_months"],
               positive_ratio=info["positive_ratio"], concentration=info["positive_concentration"],
               event_calmar=info["cagr"]/audit["event_mdd"] if audit["event_mdd"] else np.nan,
               profitable_assets=len(pos), top_share=max(pos)/sum(pos) if pos else np.nan,
               last_fees=closing, residual=trace.exposure.iloc[-1], pending=trace.pending.iloc[-1],
               open_final=run(t, start)[0][-1])
    return path, row, pnl


def paired(out, nav):
    cols = ["bstar", "no_selection", "no_confirm", "equal_alloc", "confirm", "cash_slice", "monthly"]
    ret = nav.pct_change().iloc[1:]
    diff = ret[cols].rsub(ret.joint, axis=0)
    diff.to_csv(out/"differences.csv")
    rows = []
    for seed in SEEDS:
        for block in (20, 10, 40):
            group = []
            for control in cols:
                x = diff[control]
                obs = x.mean()*365
                draws = resampled_annual_mean(x, block, draws=10000, seed=seed)
                p = (1+np.sum(draws-obs >= obs))/(len(draws)+1)
                group.append(dict(control=control, seed=seed, block=block,
                                  delta_sr=sharpe(ret.joint)-sharpe(ret[control]),
                                  observed=obs, lower=np.percentile(draws, 5), p=p))
            tests = group[1:4]
            for row, adj in zip(tests, holm(np.array([r["p"] for r in tests]))):
                row.update(holm=adj, passed=adj <= .05 and row["lower"] > 0)
            rows.extend(group)
    table = pd.DataFrame(rows)
    table.to_csv(out/"paired.csv", index=False)
    print(table.head(7).round(5).to_string(index=False), flush=True)


def deflation(out, returns_table):
    trials = returns_table.loc[:, returns_table.std() > 0]
    detail = dsr_stats(returns_table.joint, trials)
    trials.corr().to_csv(out/"correlations.csv")
    # Count-only sensitivity. Keep this run's estimated SR variance constant.
    n = detail["trial_count_raw"]+412
    nd = NormalDist()
    gamma = .5772156649015329
    hurdle = sqrt(detail["trial_sharpe_variance_daily"])*(
        (1-gamma)*nd.inv_cdf(1-1/n)+gamma*nd.inv_cdf(1-1/(n*e)))
    sr = detail["sr_daily"]
    denom = sqrt(1-detail["skew"]*sr+(detail["kurtosis_raw"]-1)*sr*sr/4)
    detail.update(count_plus_v4=n, sr0_plus_v4=hurdle, dsr_plus_v4=nd.cdf(
        (sr-hurdle)*sqrt(detail["T"]-1)/denom))
    (out/"dsr.json").write_text(json.dumps(detail, indent=2), encoding="utf8")


def main(out):
    m = primary_market()
    pool, other = schedules(m)
    run = simulator(m)
    plans, choices, table, trials = build(m, run, pool, other)
    pd.DataFrame(choices).to_csv(out/"choices.csv", index=False)
    pd.DataFrame(table).to_csv(out/"baseline.csv", index=False)
    nav = pd.DataFrame(index=DAYS[SCORE-1:])
    reports, profits = [], []
    for name, t in plans.items():
        if name == "no_trade":
            nav[name] = 10000.
            continue
        path, row, pnl = replay(out, name, m, run, t)
        nav[name] = path
        profits.append(dict(name=name, **pnl))
        reports.append(row)
    pd.DataFrame(profits).to_csv(out/"profits.csv", index=False)
    report = pd.DataFrame(reports)
    report.to_csv(out/"metrics.csv", index=False)
    print(report[["name", "sharpe", "cagr", "event_mdd", "final", "residual"]], flush=True)
    for key, t in trials.items():
        nav[key] = run(liquidate(t, m.calendar))[0]
    nav.to_csv(out/"curves.csv.gz", compression=GZ)
    paired(out, nav)
    ret = nav.pct_change().iloc[1:]
    deflation(out, ret)
    annual = annual_groups(nav.joint)
    annual.to_csv(out/"annual.csv", index=False)
    monthly = nav.resample("ME").last().pct_change().iloc[1:]
    monthly.to_csv(out/"monthly.csv")
    best = annual.loc[annual.group_return.idxmax()]
    best_month = monthly.joint.idxmax()
    high, directional = states(m)[SCORE:].T
    ret[["joint", "bstar", "buy_hold"]].groupby([pd.Series(high, index=ret.index, name="high"),
        pd.Series(directional, index=ret.index, name="directional")]).agg(["sum", "size"]).to_csv(out/"states.csv")
    masks = {"year": (ret.index < pd.Timestamp(best.start, tz="UTC")) |
                     (ret.index > pd.Timestamp(best.end, tz="UTC")),
             "month": ret.index.strftime("%Y-%m") != best_month.strftime("%Y-%m")}
    pd.DataFrame([dict(removed=k, n=int(mask.sum()), sharpe=sharpe(ret.joint[mask]),
                       mean=365*ret.joint[mask].mean(), delta_mean=365*(ret.joint-ret.bstar)[mask].mean())
                  for k, mask in masks.items()]).to_csv(out/"exclusions.csv", index=False)
