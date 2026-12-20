"""One fixed, single-factor overlay per registered return endpoint."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from market import DAYS, SCORE
from v1_baselines import schedules
from v1_search import stats, returns
from v2.data import clock_inputs
from v2.factors import daily_schedule, bootstrap, holm
from v2.kernel import simulator
from v2.library import library
from v2.run import sha
from v2.selection import bstar
from v2.study import GZ, trace_frame
from v2.audit import reconcile
from task7_analysis import annual_groups
from v3.study import primary_market, blend_select

SOURCE = Path("runs/v2-20261216T110215Z-cf0ac7ed")


def combine(parent, factor, market):
    cols, weight = {"perp": (slice(2), .5), "etf": (slice(2, None), .2)}[market]
    out = parent.copy()
    out[:, cols] = (1-weight)*parent[:, cols] + weight*factor[:, cols]
    return out


def prior():
    ledger = [json.loads(s) for s in (SOURCE/"ledger.jsonl").read_text().splitlines()]
    hashes = next(r["outputs"] for r in ledger if r.get("step") == "factors"
                  and r["status"] == "completed")
    for name in ("catalogue.csv", "diagnostics.csv"):
        if sha(SOURCE/"factors"/name) != hashes[name]:
            raise ValueError("V2 evidence changed")
    table = pd.read_csv(SOURCE/"factors/diagnostics.csv")
    catalogue = pd.read_csv(SOURCE/"factors/catalogue.csv")
    if (len(catalogue), len(table), (table.target == "return").sum()) != (104, 712, 412):
        raise ValueError("unexpected V2 endpoint count")
    return table.merge(catalogue[["factor", "name", "formula"]], on="factor",
                       how="left", validate="many_to_one")


def main(out):
    evidence = prior()
    evidence.to_csv(out/"evidence.csv", index=False)
    m = primary_market()
    pool, baselines = schedules(m)
    run, stress = simulator(m), simulator(m, cost=2.)
    sel = blend_select(m, run, pool)
    parent = sel["signal"]
    stressed = blend_select(m, stress, pool)["signal"]
    ref = bstar(run, baselines, sel["winner"])[0]
    nav = {"parent": run(parent)[0], "bstar": run(ref)[0]}
    cost2 = {"parent": stress(stressed)[0]}
    rows, diffs, schedules_by_market = [], [], {}
    for market, (bars, available, *_) in clock_inputs(m).items():
        signals, info = library(bars, market, available)
        schedules_by_market[market] = signals
        cash = combine(parent, np.zeros_like(parent), market)
        nav[market+"_cash"] = run(cash)[0]
        trials = evidence[(evidence.market == market) & (evidence.target == "return")]
        for row in trials.itertuples():
            code = f"{market}_{row.factor}_{row.horizon}"
            if info.loc[row.factor, "mode"] != row.mode:
                raise ValueError(code)
            t = daily_schedule(signals[row.factor], market, row.mode, row.horizon, m)
            original = stats(run(t)[0])
            if abs(original["final"] - row.final) > 1e-6:
                raise ValueError("V2 replay mismatch " + code)
            trace = np.zeros((len(DAYS)-SCORE, 4*len(m.ids)+6))
            e, turnover, exposure = run(combine(parent, t, market), trace=trace)
            nav[code] = e
            cost2[code] = stress(combine(stressed, t, market))[0]
            for control in ("parent", market+"_cash"):
                diffs.append(returns(e)-returns(nav[control]))
            result = stats(e)
            rows.append(dict(code=code, market=market, factor=row.factor, horizon=row.horizon,
                             **result, turnover=turnover, exposure=exposure,
                             funding_debit_usdt=trace[:, -2].sum(), stress_cagr=stats(cost2[code])["cagr"],
                             delta_sr=result["sharpe"]-stats(nav["parent"])["sharpe"],
                             delta_bstar=result["sharpe"]-stats(nav["bstar"])["sharpe"]))
        print(market, len(rows), flush=True)
    if len(rows) != 412 or len(cost2) != 413:
        raise ValueError("incomplete or duplicate trials")
    for name, paths in [("nav", nav), ("cost2", cost2)]:
        pd.DataFrame(paths, index=DAYS[SCORE-1:]).to_csv(out/(name+".csv.gz"), compression=GZ)
    table = pd.DataFrame(rows)
    result = bootstrap(diffs)
    adjusted = holm(result[:, 2])
    keep = (table.delta_sr > 0) & (table.stress_cagr > max(0., stats(cost2["parent"])["cagr"]))
    for i, other in enumerate(("parent", "cash")):
        table["mean_"+other] = np.mean(diffs[i::2], axis=1)*365
        table["lower_"+other] = result[i::2, 0]*365
        table["p_"+other] = result[i::2, 2]
        table["holm_"+other] = adjusted[i::2]
        keep &= (table["lower_"+other] > 0) & (table["holm_"+other] <= .05)
    table["continue_research"] = keep
    table.to_csv(out/"increment.csv", index=False)
    # Post-screen risk attribution only. This never changes the registered decisions.
    audit, yearly = [], []
    for item in table[(table.lower_parent > 0) & (table.lower_cash > 0)].itertuples():
        meta = evidence[(evidence.market == item.market) & (evidence.factor == item.factor)].iloc[0]
        values = schedules_by_market[item.market][item.factor]
        factor = daily_schedule(values, item.market, meta["mode"], item.horizon, m)
        frame, _ = trace_frame(m, run, combine(parent, factor, item.market))
        np.testing.assert_allclose(frame.nav, nav[item.code][1:], rtol=0., atol=1e-8)
        detail, pnl = reconcile(m, frame)
        frame.to_csv(out/(item.code+".csv.gz"), compression=GZ)
        audit.append(dict(code=item.code, **detail, **pnl))
        years = annual_groups(pd.Series(nav[item.code], index=DAYS[SCORE-1:]))
        yearly.append(years.assign(code=item.code))
    if audit:
        pd.DataFrame(audit).to_csv(out/"posthoc.csv", index=False)
        pd.concat(yearly).to_csv(out/"posthoc_years.csv", index=False)
    print(table.groupby("market").continue_research.agg(["size", "sum"]))
