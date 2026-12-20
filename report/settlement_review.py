"""Post-history diagnostics only. Never change inputs or decisions of the frozen candidate."""
from dataclasses import replace
from pathlib import Path
from hashlib import sha256
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from market import DAYS, SCORE, VOLUME, SESSION, SPLIT, CLOSE
from v1_baselines import schedules
from v1_search import stats
from v2.kernel import simulator
from v2.audit import reconcile
from v2.study import trace_frame
from v3.study import primary_market
from v6.policy import combine, reversal
from v6.study import baseline
from v8.policy import liquidate
from v14 import policy

SLOTS = [0,32,64]
MAIN = ROOT/"runs/a-v14-five-20261217T104830936330Z"


def get_payments(m,folder):
    events = []
    files = json.loads((folder/"input_hashes.json").read_text())
    grid = pd.date_range(DAYS[0],periods=3*len(DAYS),freq="8h")
    for i,c in enumerate(m.ids[:2]):
        records = []
        for name,h in sorted(files.items()):
            if not name.startswith("raw/evidence/payments-"+c+"-") or not name.endswith(".json"):
                continue
            data = (folder/"private"/name).read_bytes()
            if sha256(data).hexdigest()!=h:
                raise ValueError(name)
            records.extend(dict(x,source=name) for x in json.loads(data))
        a = pd.DataFrame(records).sort_values("fundingTime").reset_index(drop=True)
        a["event_time"] = pd.to_datetime(a.fundingTime,unit="ms",utc=True)
        a["boundary"] = a.event_time.dt.floor("8h")
        if not pd.DatetimeIndex(a.boundary).equals(grid) or not a.symbol.eq(c).all():
            raise ValueError("payment grid or contract changed")
        if (a.event_time-a.boundary).max()>=pd.Timedelta(minutes=15):
            raise ValueError("payment crossed the modeled decision time")
        np.testing.assert_array_equal(a.fundingRate.astype(float),m.funding[:,SLOTS,i].ravel())
        a["proxy"] = np.roll(m.marks[:,:,i].ravel(),1)[::32]
        a.loc[0,"proxy"] = np.nan
        a["actual"] = pd.to_numeric(a.markPrice.replace("",np.nan),errors="raise")
        a["relative_error"] = a.actual/a.proxy-1
        if not a.loc[a.boundary>=DAYS[SCORE],"actual"].gt(0).all():
            raise ValueError("missing scored payment mark")
        events.append(a)
    return pd.concat(events,ignore_index=True)


def funding_variant(m, events, shift):
    # Preserve the valuation time series. The kernel multiplies by the preceding mark.
    # Only the cashflow coefficient is changed; strategies still receive the original rates.
    rates = m.funding.copy()
    for i,c in enumerate(m.ids[:2]):
        e = events.loc[events.symbol==c]
        factor = (e.actual/e.proxy).fillna(1+shift).to_numpy().reshape(-1,3)
        rates[:,SLOTS,i] *= factor
    return rates


def cashflows(trace, events, ids):
    scored = events[events.boundary>=DAYS[SCORE]].copy()
    totals = np.zeros(len(trace))
    for c in ids[:2]:
        q = trace["qty_"+c].cumsum().round(8)
        held = np.column_stack((q.shift(fill_value=0),q,q))
        ix = scored.symbol==c
        scored.loc[ix,"position"] = held.ravel()
        flow = held.ravel()*scored.loc[ix,"actual"]*scored.loc[ix,"fundingRate"].astype(float)
        totals += flow.to_numpy().reshape(-1,3).sum(axis=1)
    np.testing.assert_allclose(totals,trace.funding,atol=1e-9,rtol=0)
    scored["delta_usdt"] = scored.position*scored.fundingRate.astype(float)*(scored.actual-scored.proxy)
    return scored


def main(folder,out):
    out.mkdir(parents=True)
    m = primary_market()
    events = get_payments(m,folder)
    events.to_csv(out/"funding_events.csv.gz",index=False)
    measures = []
    for c, data in events.groupby("symbol"):
        for scope,subset in [("all",data),("score",data[data.boundary>=DAYS[SCORE]])]:
            measures.append(dict(contract=c,period=scope,n=len(subset),missing=int(subset.actual.isna().sum()),
                 max_abs_bps=subset.relative_error.abs().max()*10000,
                 mean_abs_bps=subset.relative_error.abs().mean()*10000))
    pd.DataFrame(measures).to_csv(out/"coverage.csv",index=False)
    pool,other = schedules(m)
    sig = reversal(m)
    options = dict(pool,**{k+"_R12":combine(t,sig,policy.SHARE) for k,t in pool.items()})
    ref = pd.read_csv(MAIN/"curves.csv.gz")
    rows, curves, exits = [], {}, []
    experiments = [("frozen",None,1.,10000),("actual",0.,1.,10000),
                   ("early_plus",.01,1.,10000),("early_minus",-.01,1.,10000)]
    for factor in [1.,.5,.1,.01]:
        for capital in (10000,30000,100000):
            if factor==1 and capital==10000:
                continue
            experiments.append((f"auction_{factor}_{capital}",0.,factor,capital))
    for name,shift,factor,cap in experiments:
        rates = m.funding if shift is None else funding_variant(m,events,shift)
        alt = replace(m,bars=m.bars.copy(),funding=rates)
        # Scale only the historical volume input to the execution proxy, not signal inputs.
        alt.bars[:,2:,VOLUME] *= factor
        run = simulator(alt,capital=cap)
        target = policy.select(run,pool,sig)["joint"]
        star,_,table = baseline(run,options,other)
        pd.DataFrame(table).to_csv(out/(name+"_baseline.csv"),index=False)
        trace,record = trace_frame(alt,run,liquidate(target,m.calendar))
        audit,_ = reconcile(alt,trace,cap)
        sessions = np.flatnonzero(m.calendar[:,SESSION])[-5:]
        for i,c in enumerate(m.ids[2:],2):
            split = m.bars[SCORE:,i,SPLIT]
            shares = 0.
            for d,fill in enumerate(trace["qty_"+c].to_numpy()):
                shares *= split[d] if split[d]>0 else 1.
                if d+SCORE in sessions:
                    past = np.flatnonzero(m.calendar[:d+SCORE,SESSION])[-20:]
                    daily = np.median(m.bars[past,i,VOLUME])
                    exits.append(dict(name=name,capital=cap,asset=c,date=DAYS[d+SCORE].date(),
                                      held_before=shares,fill=fill,held_after=shares+fill,
                                      median_volume=daily,limit=int(np.floor(.0001*factor*daily)),
                                      auction_needed_for_full_exit=100*shares,
                                      remaining_usd=(shares+fill)*m.bars[d+SCORE,i,CLOSE]))
                shares += fill
        nav = np.r_[float(cap),trace.nav]
        bench = run(liquidate(star,m.calendar))[0]
        if name=="frozen":
            for x,y in [(nav,ref.joint),(bench,ref.bstar)]:
                np.testing.assert_allclose(x,y,rtol=0,atol=1e-8)
        if name=="actual":
            flow = cashflows(trace,events,m.ids)
            flow.to_csv(out/"funding_cashflows.csv.gz",index=False)
        curves[name] = nav
        curves[name+"_bstar"] = bench
        record.update(name=name,capital=cap,window_pct_of_median=factor,early_shift=shift,
                      delta_sr=record["sharpe"]-stats(bench)["sharpe"],**audit,
                      residual=trace.exposure.iat[-1],pending=trace.pending.iat[-1],
                      final_nav_delta_vs_frozen_10k=nav[-1]-ref.joint.iat[-1] if cap==10000 else None)
        rows.append(record)
        print(name,record["cagr"],audit["event_mdd"],record["delta_sr"],record["residual"],flush=True)
    pd.DataFrame(exits).to_csv(out/"exit_capacity.csv",index=False)
    pd.DataFrame(rows).to_csv(out/"results.csv",index=False)
    pd.DataFrame(curves,index=DAYS[SCORE-1:]).to_csv(out/"nav.csv.gz")


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
