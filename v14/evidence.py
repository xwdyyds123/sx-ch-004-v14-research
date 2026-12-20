"""Export order intent separately from matching and audit alternative price inputs."""
import json
import numpy as np
import pandas as pd
from market import DAYS, SCORE, OPEN, CLOSE, PX, SPLIT, SESSION, Market
from v1_baselines import schedules
from v1_search import stats
from v2.kernel import simulator
from v2.study import GZ
from v3.study import primary_market
from v6.policy import reversal, combine
from v6.study import baseline
from v8.policy import liquidate
from v14 import policy


def decisions(out, m, run, t):
    n = len(m.ids)
    trace = np.zeros((len(DAYS)-SCORE, 5*n+6))
    eq = run(t, trace=trace)[0]
    daily = pd.read_csv(out/"main.csv.gz", index_col=0)
    np.testing.assert_allclose(eq[1:], daily.nav, rtol=0, atol=1e-8)
    frames = []
    for i, asset in enumerate(m.ids):
        order, fill = trace[:, 4*n+6+i], trace[:, i]
        active = order != 0
        closed = (i >= 2) & (m.calendar[SCORE:, SESSION] == 0)
        status = np.select([~active, fill == 0, abs(fill-order) > 1e-9],
                           ["NO_ORDER", "REJECTED", "PARTIAL"], default="FILLED")
        scale = trace[:, 4*n+3]
        days = DAYS[SCORE:]
        frames.append(pd.DataFrame(dict(
            decision_time=days+pd.Timedelta(minutes=15), data_available_until=days,
            asset_id=asset, target_weight=trace[:, 3*n+i], strategy_id="V14-five",
            reason_code=np.select([~active, scale==0], ["NO_TRADE","HALT_EXIT"], default="REBALANCE"),
            risk_state=np.select([scale==0, scale==.5], ["HALT","RECOVERY"], default="NORMAL"),
            session_open=~closed, order_qty=order, fill_qty=fill, status=status,
            fill_price=trace[:, n+i], explicit_fee=trace[:, 2*n+i])))
    result = pd.concat(frames).sort_values(["decision_time", "asset_id"])
    result.to_csv(out/"decisions.csv.gz", compression=GZ, index=False)


def audit_prices(out):
    frame = pd.read_csv(out/"crosscheck.csv")
    full = Market.load()
    issues = frame.loc[~frame.price_ok].copy()
    for k, row in issues.iterrows():
        d = DAYS.get_loc(row.date)
        i = full.ids.index(row.asset)
        split = full.bars[d+1:,i,SPLIT]
        factor = np.prod(split[np.isfinite(split) & (split>0)])
        issues.loc[k, "split_factor"] = factor
        for col, key in [(OPEN, "open"), (CLOSE, "close")]:
            price = full.bars[d,i,col]
            other = price - row[key+"_error"]
            issues.loc[k, key+"_original"] = price
            issues.loc[k, key+"_other"] = other
            issues.loc[k, key+"_normalized_error"] = price/factor-other
    issues.to_csv(out/"price_issues.csv", index=False)
    m = primary_market()
    hits = issues[issues.asset.isin(m.ids)]
    if (hits.split_factor != 1).any() or hits[["open_other","close_other"]].isna().any().any():
        raise ValueError("need explicit price basis for main pool")
    for row in hits.itertuples():
        d = DAYS.get_loc(row.date)
        b = m.bars[d,m.ids.index(row.asset)]
        b[PX] *= row.close_other / b[CLOSE]
        b[OPEN], b[CLOSE] = row.open_other, row.close_other
    pool, other = schedules(m)
    run = simulator(m)
    sig = reversal(m)
    target = policy.select(run, pool, sig)["joint"]
    nav = run(liquidate(target, m.calendar))[0]
    candidates = dict(pool, **{k+"_R12": combine(t,sig,policy.SHARE) for k,t in pool.items()})
    star = baseline(run, candidates, other)[0]
    result = stats(nav)
    result["delta_sr"] = result["sharpe"]-stats(run(liquidate(star,m.calendar))[0])["sharpe"]
    result["main_rows_changed"] = len(hits)
    result["max_equity_change"] = float(np.max(np.abs(nav-pd.read_csv(out/"curves.csv.gz").joint)))
    result["unexplained_prices"] = int((issues[["open_normalized_error","close_normalized_error"]]
                                         .abs().fillna(np.inf).max(axis=1)>.011).sum())
    result["scope"] = "Open, close and signal price only. Keep original liquidity, high/low and corporate actions."
    (out/"quote_sensitivity.json").write_text(json.dumps(result, indent=2))
