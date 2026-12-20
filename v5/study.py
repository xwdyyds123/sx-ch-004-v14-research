"""Continuous strategy comparisons and one-month holding counterfactuals."""
import numpy as np
import pandas as pd

from market import DAYS, MIGRATE, SCORE
from strategies import StrategyBook
from task7_analysis import resampled_annual_mean
from v1_search import targets, SPANS, stats
from v2.audit import reconcile
from v2.factors import holm
from v2.kernel import simulator
from v2.selection import states
from v2.study import trace_frame, GZ
from v3.data import reserve_market, RESERVE_V3
from v3.study import primary_market, blend_select
from v4.transfer import match_reserve
from v5.selection import schedules, mix, matched


def alternatives(plan, pool, i, j, last, update):
    old, reweighted = plan.copy(), plan.copy()
    old[i:j] = mix(pool, last, i, j)
    reweighted[i:j] = mix(pool, update, i, j)
    return old, reweighted


def switches(out, engines, plans, pool, changes, start):
    rows = []
    plan = plans["monthly"]
    for i, j, last, update, changed in changes:
        old, reweighted = alternatives(plan, pool, i, j, last, update)
        row = dict(month=DAYS[i].strftime("%Y-%m"), changes=len(changed), **changed)
        for cost in (0, 1, 2):
            actual, hold, adjust = [engines[cost](t, start, j)[0] for t in (plan, old, reweighted)]
            k = i-start
            np.testing.assert_equal(actual[:k+1], hold[:k+1])
            np.testing.assert_equal(actual[:k+1], adjust[:k+1])
            row[f"total_{cost}"] = (actual[-1]-hold[-1])/actual[k]
            row[f"select_{cost}"] = (actual[-1]-adjust[-1])/actual[k]
            row[f"weight_{cost}"] = (adjust[-1]-hold[-1])/actual[k]
            if cost == 1:
                row.update(nav_start=actual[k], end_actual=actual[-1],
                           end_hold=hold[-1], end_adjust=adjust[-1])
        rows.append(row)
    pd.DataFrame(rows).to_csv(out/"switches.csv", index=False)


def ranks(scores):
    rows = []
    for (month, family), g in scores.groupby(["month", "family"]):
        valid = g.dropna(subset=["score", "next_return"])
        ic = np.nan
        if len(valid) >= 3 and min(valid.score.nunique(), valid.next_return.nunique()) > 1:
            ic = valid.score.rank().corr(valid.next_return.rank())
        best = g[g.winner]
        eligible = g[g.trimmed > 0].sort_values(["trimmed", "cid"], ascending=[False, True])
        chosen = best.cid.iloc[0] if len(best) else "-"
        reduced = eligible.cid.iloc[0] if len(eligible) else "-"
        rows.append(dict(month=month, family=family, n=len(valid), ic=ic, winner=chosen,
                         trimmed=reduced, changed=chosen != reduced,
                         surplus=best.next_return.mean()-g.next_return.mean()))
    return pd.DataFrame(rows)


def inference(out, ret):
    pairs = [("monthly", c) for c in ("fixed", "all_equal", "quarterly", "semi")]
    pairs += [(c, "monthly") for c in ("confirm", "pair")]
    tests = []
    for block in (20, 10, 40):
        for a, b in pairs:
            diff = ret[a]-ret[b]
            obs = diff.mean()*365
            dist = resampled_annual_mean(diff, block, draws=10000, seed=20260917)
            p = (1+np.count_nonzero(dist-obs >= obs))/(len(dist)+1)
            tests.append(dict(policy=a, control=b, block=block, observed=obs, p=p,
                              lower=np.percentile(dist, 5)))
        batch = tests[-len(pairs):]
        for row, adj in zip(batch, holm(np.array([r["p"] for r in batch]))):
            row["holm"] = adj
            row["passed"] = row["lower"] > 0 and adj <= .05
    pd.DataFrame(tests).to_csv(out/"paired.csv", index=False)


def monthly_rows(m, t, nav, start):
    q = t.filter(like="qty_").to_numpy()
    p = t.filter(like="px_").to_numpy()
    vol = abs(q*p)
    vol[:, :2] *= m.fx[start:, None]
    rows = []
    for i, j in SPANS:
        if i < start:
            continue
        a, b = i-start, j-start
        rows.append(dict(month=DAYS[i].strftime("%Y-%m"), net=nav[b]/nav[a]-1,
                         exposure=t.exposure.iloc[a:b].mean(),
                         turnover=vol[a:b].sum()/nav[a:b+1].mean()))
    return rows


def compare(out, m, start, universe=None):
    pool = targets(m, StrategyBook(m, universe=universe) if universe else StrategyBook(m))
    engines = {cost: simulator(m, cost=cost) for cost in (1, 0, 2)}
    run = engines[1]
    plans, choices, scores, changes = schedules(run, pool, start)
    original = blend_select(m, run, pool, first=start)["signal"]
    np.testing.assert_allclose(plans["monthly"], original, rtol=0, atol=1e-14)
    choices.to_csv(out/"allocations.csv", index=False)
    scores.to_csv(out/"scores.csv", index=False)
    ranks(scores).to_csv(out/"ranks.csv", index=False)
    switches(out, engines, plans, pool, changes, start)
    nav = pd.DataFrame(index=DAYS[start-1:])
    summary, months, assets = [], [], []
    for name, plan in plans.items():
        if universe and plan[start:, :2].any():
            raise ValueError("crypto in migration plan")
        t, detail = trace_frame(m, run, plan, start=start)
        audit, pnl = reconcile(m, t)
        assets.append(dict(policy=name, **pnl))
        t.to_csv(out/(name+".csv.gz"), compression=GZ)
        e = np.r_[10000., t.nav]
        nav[name] = e
        row = dict(policy=name, **detail, **audit, net_return=e[-1]/e[0]-1)
        for cost in (0, 2):
            alt = engines[cost](plan, start)[0]
            row[f"cagr_{cost}"] = stats(alt)["cagr"]
        monthly = monthly_rows(m, t, e, start)
        if name == "monthly":
            ref, reference = row, monthly
        row["matched"] = matched(row["turnover"], row["exposure"], ref["turnover"], ref["exposure"])
        for part, base in zip(monthly, reference, strict=True):
            part["matched"] = matched(part["turnover"], part["exposure"], base["turnover"], base["exposure"])
            part["delta"] = part["net"]-base["net"]
            months.append(dict(policy=name, **part))
        summary.append(row)
    nav.to_csv(out/"curves.csv.gz", compression=GZ)
    pd.DataFrame(assets).to_csv(out/"assets.csv", index=False)
    pd.DataFrame(months).to_csv(out/"months.csv", index=False)
    table = pd.DataFrame(summary)
    table.to_csv(out/"summary.csv", index=False)
    print(out.name, table[["policy", "sharpe", "cagr", "event_mdd", "turnover", "exposure"]], flush=True)
    ret = nav.pct_change().iloc[1:]
    sel = .5*((ret.monthly_equal-ret.fixed_equal)+(ret.monthly-ret.fixed_blend))
    alloc = .5*((ret.fixed_blend-ret.fixed_equal)+(ret.monthly-ret.monthly_equal))
    np.testing.assert_allclose(sel+alloc, ret.monthly-ret.fixed_equal, atol=1e-14)
    high, direction = states(m)[start:].T
    attribution = pd.DataFrame(dict(selection=sel, allocation=alloc, total=sel+alloc,
                                     monthly=ret.monthly, fixed=ret.fixed,
                                     high_vol=high, directional=direction))
    attribution.to_csv(out/"attribution.csv")
    attribution.groupby(["high_vol", "directional"]).agg(
        days=("selection", "size"), selection_sum=("selection", "sum"),
        allocation_sum=("allocation", "sum"), monthly_sum=("monthly", "sum"),
        fixed_sum=("fixed", "sum")).to_csv(out/"regimes.csv")
    if start == SCORE:
        inference(out, ret)
        # The fixed-target stress above isolates execution. Refit the three main
        # policies as well to include any change in validation rankings.
        refit = schedules(engines[2], pool, start)[0]
        stress = []
        for policy in ("monthly", "confirm", "pair"):
            trace, detail = trace_frame(m, engines[2], refit[policy])
            audit, _ = reconcile(m, trace, cost=2.)
            stress.append(dict(policy=policy, **detail, **audit))
        pd.DataFrame(stress).to_csv(out/"refit_cost2.csv", index=False)


def main(out):
    primary, transfer = out/"main", out/"transfer"
    primary.mkdir()
    transfer.mkdir()
    compare(primary, primary_market(), SCORE)
    m = reserve_market()
    match_reserve(m).to_csv(transfer/"payments.csv", index=False)
    compare(transfer, m, MIGRATE, RESERVE_V3)
