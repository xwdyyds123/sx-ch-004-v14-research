"""L3. Cross-check the previous full-day proxy on the original six ETFs."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/"dist/provenance-004"
sys.path[:0] = [str(ROOT),str(BASE/"l3-tools")]
import duckdb
from market import DAYS,SCORE,TRAIN,SESSION,END_SLOT,OPEN,HIGH,LOW,CLOSE,VOLUME
from report.day_execution import engines, check_timing
from report.settlement_review import funding_variant,get_payments
from report.minute_source import REV
from v1_baselines import schedules
from v1_search import stats
from v2.study import trace_frame
from v3.study import primary_market
from v6.policy import reversal,combine
from v6.study import baseline
from v8.policy import liquidate
from v14 import policy


def daily(m):
    days = np.flatnonzero((m.calendar[:,SESSION]==1)&(np.arange(len(DAYS))>=TRAIN))
    start = (DAYS[days].tz_localize(None)+pd.Timedelta(hours=9,minutes=30)).tz_localize(
        "America/New_York").tz_convert("UTC")
    stop = DAYS[days]+pd.to_timedelta((1+m.calendar[days,END_SLOT])*15,unit="min")
    cal = pd.DataFrame(dict(d=days,begin_utc=start,stop_utc=stop))
    con = duckdb.connect(config={"threads":2})
    con.register("calendar_utc",cal)
    frames = []
    for i,symbol in enumerate(m.ids[2:],2):
        path = BASE/"minutes"/(symbol+".parquet")
        meta = json.loads(path.with_suffix(".json").read_text())
        digest = sha256(path.read_bytes()).hexdigest()
        assert meta["revision"]==REV and digest==meta["sha256"]
        assert digest==json.loads(path.with_suffix(".publisher.json").read_text())["lfs"]["oid"]
        # Join on the UTC date before filtering out extended hours and early closes.
        data = con.execute("""
            WITH c AS (SELECT *, (begin_utc AT TIME ZONE 'UTC')::DATE AS utc_day FROM calendar_utc),
            t AS (SELECT *, (ts AT TIME ZONE 'UTC')::DATE AS utc_day FROM read_parquet(?))
            SELECT d, count(*) AS n, count(distinct ts) AS stamps,
                   count(*) FILTER (WHERE symbol<>? OR NOT coalesce(low>0 AND high>=greatest(open,close)
                     AND low<=least(open,close) AND isfinite(open+high+low+close+volume),false)
                     OR date_trunc('minute',ts)<>ts) AS bad,
                   min(date_diff('minute',begin_utc,ts)) AS first_offset,
                   min(date_diff('minute',ts,stop_utc)) AS last_offset,
                   arg_min(open,ts) AS first_price, arg_max(close,ts) AS last_price,
                   sum(volume) AS vol, sum(volume*(open+high+low+close)/4)/sum(volume) AS proxy,
                   sum(volume*low)/sum(volume) AS bottom, sum(volume*high)/sum(volume) AS top
            FROM t JOIN c USING (utc_day)
            WHERE ts>=begin_utc AND ts<stop_utc AND volume>0 GROUP BY d ORDER BY d
        """,[str(path),symbol]).df().set_index("d").reindex(days)
        data["date"] = DAYS[days].strftime("%Y-%m-%d")
        data["asset"],data["idx"] = symbol,i
        data["scored"] = days>=SCORE
        data["minutes"] = (stop-start).total_seconds()/60
        data["n"] = data.n.fillna(0)
        data["coverage"] = data.n/data.minutes
        for col,k in [("day_open",OPEN),("day_close",CLOSE),("day_vol",VOLUME)]:
            data[col] = m.bars[days,i,k]
        data["open_diff"] = data.first_price-data.day_open
        data["close_diff"] = data.last_price-data.day_close
        data["volume_diff"] = data.vol/data.day_vol-1
        data["mid"] = (data.day_open+data.day_close)/2
        data["bps"] = (data.proxy/data.mid-1)*10000
        data["status"] = np.select([data.n==0,(data.stamps!=data.n)|(data.bad>0),
            (data.first_offset>=5)|(data.last_offset>5),data.coverage<.8,
            data.open_diff.abs()>np.maximum(.01,.01*data.day_open),~(data.day_vol>0)],
            ["absent","invalid","boundary","sparse","opening","daily_missing"],default="used")
        frames.append(data)
    con.close()
    return pd.concat(frames).rename_axis("d").reset_index()


def compare(a,out):
    fills = []
    for cap in (10000,30000,100000):
        trace = pd.read_csv(BASE/f"L2/mid_{cap}.csv.gz",index_col=0)
        for asset,b in a[a.scored].groupby("asset"):
            q = trace["qty_"+asset].to_numpy()
            b = b.copy()
            b["qty"] = q[b.d-SCORE]
            b = b[b.qty!=0].copy()
            b["capital"] = cap
            b["dollars"] = b.qty.abs()*b.mid
            b["adverse_bps"] = np.sign(b.qty)*b.bps
            b["cost_change"] = b.qty*(b.proxy-b.mid)
            fills.append(b)
    f = pd.concat(fills,ignore_index=True)
    f.to_csv(out/"original_trades.csv",index=False)
    rows = []
    for cap,g in f.groupby("capital"):
        for asset,b in [("ALL",g),*g.groupby("asset")]:
            u = b[b.status=="used"]
            w = u.dollars.sum()
            rows.append(dict(capital=cap,asset=asset,fills=len(b),used=len(u),
                       coverage=w/b.dollars.sum(),notional=w,
                       mae_bps=(u.dollars*u.bps.abs()).sum()/w,
                       signed_bps=u.cost_change.sum()/w*10000,
                       abs_p95=u.bps.abs().quantile(.95),extra_usd=u.cost_change.sum()))
    pd.DataFrame(rows).to_csv(out/"price_errors.csv",index=False)


def execution_inputs(m,a,mode):
    alt = replace(m,bars=m.bars.copy())
    used = a[a.status=="used"]
    d,i = used.d.to_numpy(),used.idx.to_numpy()
    # The L2 engine with adverse=1 reads its HIGH/LOW slots only during matching.
    # Populate those execution slots on a private copy after all signals are built.
    if mode!="missing_edge":
        for k in (HIGH,LOW):
            alt.bars[:,2:,k] = (m.bars[:,2:,OPEN]+m.bars[:,2:,CLOSE])/2
    if mode!="control":
        alt.bars[d,i,HIGH] = used.top if mode=="minute_edge" else used.proxy
        alt.bars[d,i,LOW] = used.bottom if mode=="minute_edge" else used.proxy
        alt.bars[d,i,VOLUME] = np.minimum(used.vol,used.day_vol)
    return alt


def main(out):
    out.mkdir(parents=True)
    m = primary_market()
    a = daily(m)
    a.to_csv(out/"sessions.csv",index=False)
    compare(a,out)
    print(pd.crosstab(a[a.scored].asset,a[a.scored].status),flush=True)
    pool,other = schedules(m)
    sig = reversal(m)
    options = dict(pool,**{k+"_R12":combine(t,sig,policy.SHARE) for k,t in pool.items()})
    engine,book = engines(out)
    market = replace(m,funding=funding_variant(m,get_payments(m,BASE),0.))
    ref = pd.read_csv(BASE/"L2/nav.csv.gz")
    rows,curves = [],{}
    for mode,capitals in [("control",[10000]),("minute",[10000,30000,100000]),
                          ("minute_edge",[10000,30000]),("missing_edge",[10000,30000])]:
        alt = execution_inputs(market,a,mode)
        for cap in capitals:
            tag = f"{mode}_{cap}"
            run = engine.simulator(alt,capital=cap,adverse=1.)
            target = liquidate(policy.select(run,pool,sig)["joint"],m.calendar)
            star,_,monthly = baseline(run,options,other)
            trace,row = trace_frame(alt,run,target)
            checks,_ = book.reconcile(alt,trace,cap,adverse=1.)
            bench = run(liquidate(star,m.calendar))[0]
            nav = np.r_[float(cap),trace.nav]
            if mode=="control":
                np.testing.assert_allclose(nav,ref.mid_10000,rtol=0,atol=1e-8)
                np.testing.assert_allclose(bench,ref.mid_10000_bstar,rtol=0,atol=1e-8)
            if tag=="minute_10000":
                check_timing(engine,alt,target)
            included = a[a.scored & (a.status=="used")]
            qty = trace[["qty_"+s for s in m.ids[2:]]].to_numpy()
            matched = np.count_nonzero(qty[included.d-SCORE,included.idx-2])
            row.update(**checks,mode=mode,capital=cap,delta_sr=row["sharpe"]-stats(bench)["sharpe"],
                       etf_fills=np.count_nonzero(qty),covered_fills=matched,
                       residual=trace.exposure.iat[-1],pending=trace.pending.iat[-1])
            trace.to_csv(out/(tag+".csv.gz"))
            pd.DataFrame(monthly).to_csv(out/(tag+"_baseline.csv"),index=False)
            curves[tag],curves[tag+"_bstar"] = nav,bench
            rows.append(row)
            print(tag,row["cagr"],row["event_mdd"],row["delta_sr"],flush=True)
    pd.DataFrame(rows).to_csv(out/"results.csv",index=False)
    pd.DataFrame(curves,index=DAYS[SCORE-1:]).to_csv(out/"nav.csv.gz")
    files = [Path(__file__),*(ROOT/"report"/name for name in ["minute_source.py","minute_design.md",
             "day_execution.py","reduce_only.py","settlement_review.py"]),BASE/"L2/nav.csv.gz",
             *sorted((BASE/"minutes").glob("*.*")),*sorted(out.glob("*.*"))]
    (out/"sha256.txt").write_text("".join(
        f"{sha256(f.read_bytes()).hexdigest()}  {f.resolve().relative_to(ROOT).as_posix()}\n"
        for f in files),encoding="utf8")


if __name__=="__main__":
    main(Path(sys.argv[1]))
