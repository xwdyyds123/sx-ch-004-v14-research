"""Post-run checks. Retain every discrepancy, including unavailable independent volumes."""
from pathlib import Path
import math
import sys
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from market import Market, DAYS, OPEN, CLOSE, VOLUME, SPLIT, BTC_TICK, BTC_MIN, ETH_MIN
from v1_kernel import inputs
from v3.study import primary_market


def check(run, out):
    out.mkdir(parents=True)
    m = primary_market()
    _, cal, _, _, trades, volume, *_ = inputs(m,60,.2)
    rejected = pd.read_csv(run/"decisions.csv.gz").query("status=='REJECTED'").copy()
    for k,row in rejected.iterrows():
        i = m.ids.index(row.asset_id)
        d = DAYS.get_loc(pd.Timestamp(row.decision_time).normalize())
        assert i<2 and volume[d,i]>0
        lots = min(math.floor(abs(row.order_qty)*1000+1e-9),math.floor(volume[d,i]*10+1e-9))
        assert lots>0
        slip = (15+5*np.sqrt(lots/10/volume[d,i]))/1e4
        tick = cal[d,BTC_TICK] if i==0 else .01
        p = trades[d,i]*(1+np.sign(row.order_qty)*slip)/tick
        price = round((math.ceil(p-1e-9) if row.order_qty>0 else math.floor(p+1e-9))*tick,10)
        floor = cal[d,BTC_MIN if i==0 else ETH_MIN]
        if lots*price/1000>=floor-1e-9:
            raise ValueError("unexplained rejection "+row.decision_time)
        rejected.loc[k,["notional","minimum","reject_reason"]] = [lots*price/1000,floor,"MIN_NOTIONAL"]
    rejected.to_csv(out/"rejected.csv",index=False)
    full = Market.load()
    table = pd.read_csv(run/"crosscheck.csv")
    days = DAYS.get_indexer(pd.to_datetime(table.date,utc=True))
    ids = np.array([full.ids.index(x) for x in table.asset])
    if (days<0).any():
        raise ValueError("date outside input")
    splits = full.bars[:,:,SPLIT]
    factor = np.cumprod(np.where(splits>0,splits,1)[::-1],axis=0)[::-1]
    ratio = np.vstack([factor[1:],np.ones(factor.shape[1])])[days,ids]
    table["split_factor"] = ratio
    table["scope"] = np.where(table.asset.isin(m.ids),"primary","legacy")
    table["price_fail"] = ~table.has_bar
    for label,col in [("open",OPEN),("close",CLOSE)]:
        original = full.bars[days,ids,col]
        reference = original-table[label+"_error"]
        normalized = original/ratio
        table["price_fail"] |= (~np.isfinite(reference) | ~np.isfinite(normalized) |
            (abs(normalized-reference)>np.maximum(.01,.001*abs(normalized))))
    vol = full.bars[days,ids,VOLUME]
    other = vol-table.volume_diff
    table["volume_missing"] = ~(np.isfinite(other)&(vol>0)&np.isfinite(vol))
    table["volume_relative_error"] = abs(vol*ratio-other)/(vol*ratio)
    table["volume_flag"] = ~table.volume_missing & (table.volume_relative_error>.01)
    table.to_csv(out/"crosscheck_normalized.csv.gz",index=False)
    totals = table.groupby(["scope","asset"]).agg(rows=("date","size"),price_fail=("price_fail","sum"),
               volume_missing=("volume_missing","sum"),volume_flag=("volume_flag","sum"))
    totals.to_csv(out/"by_asset.csv")
    print(totals.groupby(level=0).sum())
    from v1_baselines import schedules
    from v1_search import stats
    from v2.kernel import simulator
    from v6.policy import combine, reversal
    from v6.study import baseline
    from v8.policy import liquidate
    from v14 import policy
    from market import SCORE
    base = pd.read_csv(run/"curves.csv.gz")
    results = []
    for stress in ("lower_volume","zero_missing"):
        m = primary_market()
        for k, row in table[table.scope=="primary"].iterrows():
            i = m.ids.index(row.asset)
            if row.volume_flag:
                m.bars[days[k],i,VOLUME] = min(vol[k],other[k]/ratio[k])
            if stress=="zero_missing" and row.volume_missing:
                m.bars[days[k],i,VOLUME] = 0.
        pool,other_plans = schedules(m)
        signal = reversal(m)
        engine = simulator(m)
        plan = policy.select(engine,pool,signal)["joint"]
        star = baseline(engine,{**pool,**{key+"_R12":combine(v,signal,policy.SHARE)
                                         for key,v in pool.items()}},other_plans)[0]
        nav = engine(liquidate(plan,m.calendar))[0]
        control = engine(liquidate(star,m.calendar))[0]
        results.append(dict(stress=stress,**stats(nav),delta_sr=stats(nav)["sharpe"]-stats(control)["sharpe"],
                            max_nav_diff=float(np.max(np.abs(nav-base.joint)))))
        pd.DataFrame(dict(joint=nav,bstar=control),index=DAYS[SCORE-1:]).to_csv(out/(stress+".csv"))
    pd.DataFrame(results).to_csv(out/"volume_stress.csv",index=False)



if __name__=="__main__":
    check(Path(sys.argv[1]),Path(sys.argv[2]))
