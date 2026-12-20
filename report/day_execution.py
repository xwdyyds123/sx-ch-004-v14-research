"""L2. Full-session ETF execution sensitivity, using the frozen daily bars."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from market import DAYS, SCORE, VOLUME, HIGH, LOW, OPEN, CLOSE, SESSION
from report.reduce_only import variant
from report.settlement_review import funding_variant, get_payments
from v1_baselines import schedules
from v1_search import stats
from v2 import kernel, audit
from v2.study import trace_frame
from v3.study import primary_market
from v6.policy import reversal, combine
from v6.study import baseline
from v8.policy import liquidate
from v14 import policy


def fork(out,name,changes):
    original = (ROOT/"v2"/(name+".py")).read_text(encoding="utf8")
    text = original
    for old,new in changes:
        if text.count(old)!=1:
            raise ValueError(old)
        text = text.replace(old,new)
    return variant(out,name,original,text)


def engines(out):
    # The book's stress parameter is passed separately for independent fill checks.
    engine = fork(out,"kernel",[
        ("from v1_kernel import inputs, fee","from v1_kernel import inputs, fee\nfrom market import HIGH, LOW, CLOSE"),
        ("window_volume(m))","kw.pop('adverse'))"),
        ("rates, auctions = data","rates, adverse = data"),
        ("q = min(abs(orders[i]),math.floor(.01*auctions[d,i]))",
         "limit = bar[VOLUME]/1000\n                q = min(abs(orders[i]),math.floor(limit))"),
        ("math.sqrt(q/(.01*auctions[d,i])))/1e4",
         """math.sqrt(q/limit))/1e4
                mid = (bar[OPEN]+bar[CLOSE])*.5
                edge = bar[HIGH] if orders[i]>0 else bar[LOW]
                ref = mid+adverse*(edge-mid)"""),
        ("bar[OPEN]*(1+slip)","ref*(1+slip)"),("bar[OPEN]*(1-slip)","ref*(1-slip)")])
    book = fork(out,"audit",[
        ("def reconcile(m,df,capital=10000.,cost=1.):",
         "from market import HIGH, LOW\n\ndef reconcile(m,df,capital=10000.,cost=1.,adverse=0.):"),
        ("limit = np.median(m.bars[past,i,VOLUME])*.0001","limit = bar[j,VOLUME]*.001"),
        ("expected = sign*math.ceil(sign*bar[j,OPEN]*(1+sign*slip)/.01-1e-9)/100",
         """edge = bar[j,HIGH] if signed>0 else bar[j,LOW]
            ref = (1-adverse)*np.mean(bar[j,[OPEN,CLOSE]]) + adverse*edge
            expected = sign*math.ceil(sign*ref*(1+sign*slip)/.01-1e-9)/100"""),
        ("etf[op:end] = cash+sum(due.values())+shares@quotes","etf[op:end] = pre_fill")])
    return engine,book


def check_timing(engine,m,target):
    # Keep orders observable even if the day later turns out to have no volume.
    n = len(m.ids)
    def replay(data):
        trace = np.zeros((len(DAYS)-SCORE,5*n+6))
        engine.simulator(data,adverse=0.)(target,trace=trace)
        return trace
    normal = replay(m)
    j = np.flatnonzero((normal[:,2:n]!=0).any(axis=1))[0]
    d = SCORE+j
    changed = replace(m,bars=m.bars.copy())
    changed.bars[d,2:,VOLUME] = 0.
    changed.bars[d,2:,OPEN] *= 1.1
    changed.bars[d,2:,CLOSE] *= .9
    stressed = replay(changed)
    np.testing.assert_array_equal(normal[:j],stressed[:j])
    np.testing.assert_array_equal(normal[j,4*n+6:],stressed[j,4*n+6:])
    np.testing.assert_array_equal(stressed[j,2:n],0.)
    return DAYS[d]


def main(out):
    out.mkdir(parents=True)
    folder = ROOT/"dist/provenance-004"
    ref = pd.read_csv(folder/"review2/nav.csv.gz")
    m = primary_market()
    pool,other = schedules(m)
    sig = reversal(m)
    options = dict(pool,**{k+"_R12":combine(t,sig,policy.SHARE) for k,t in pool.items()})
    alt = replace(m,funding=funding_variant(m,get_payments(m,folder),0.))
    bars = m.bars[m.calendar[:,SESSION]==1,2:]
    active = bars[:,:,VOLUME]>0
    if not np.isfinite(bars[active][:,[OPEN,HIGH,LOW,CLOSE]]).all():
        raise ValueError("incomplete OHLC")
    engine,book = engines(out)
    rows,curves = [],{}
    for name,adverse,cost,delay in [("control",None,1.,False),("mid",0.,1.,False),
                    ("quarter",.25,1.,False),("edge",1.,1.,False),
                    ("double",0.,2.,False),("delay",0.,1.,True)]:
        for cap in [10000,30000,100000]:
            if (cap>10000 and name=="control") or (cap==100000 and name!="mid"):
                continue
            tag = f"{name}_{cap}"
            kw = {} if adverse is None else dict(adverse=adverse)
            sim,ledger = (kernel,audit) if adverse is None else (engine,book)
            run = sim.simulator(alt,capital=cap,cost=cost,delay=delay,**kw)
            target = liquidate(policy.select(run,pool,sig)["joint"],m.calendar)
            star,_,monthly = baseline(run,options,other)
            trace,row = trace_frame(alt,run,target)
            checks,_ = ledger.reconcile(alt,trace,cap,cost=cost,**kw)
            bench = run(liquidate(star,m.calendar))[0]
            nav = np.r_[float(cap),trace.nav]
            if name=="control":
                np.testing.assert_allclose(nav,ref.actual,rtol=0,atol=1e-8)
                np.testing.assert_allclose(bench,ref.actual_bstar,rtol=0,atol=1e-8)
            if tag=="mid_10000":
                print("timing and zero volume passed",check_timing(engine,alt,target),flush=True)
            fills = np.abs(trace[["qty_"+s for s in m.ids[2:]]].to_numpy())
            vols = m.bars[SCORE:,2:,VOLUME]
            usage = np.divide(fills,vols,out=np.zeros_like(fills),where=vols>0)
            row.update(**checks,name=name,capital=cap,delta_sr=row["sharpe"]-stats(bench)["sharpe"],
                       residual=trace.exposure.iat[-1],pending=trace.pending.iat[-1],
                       max_day_share=usage.max())
            rows.append(row)
            trace.to_csv(out/(tag+".csv.gz"))
            pd.DataFrame(monthly).to_csv(out/(tag+"_baseline.csv"),index=False)
            curves[tag],curves[tag+"_bstar"] = nav,bench
            print(tag,row["cagr"],row["event_mdd"],row["delta_sr"],flush=True)
    pd.DataFrame(rows).to_csv(out/"results.csv",index=False)
    pd.DataFrame(curves,index=DAYS[SCORE-1:]).to_csv(out/"nav.csv.gz")
    files = [Path(__file__), Path(__file__).with_name("day_execution_design.md"),
             ROOT/"report/reduce_only.py",ROOT/"report/settlement_review.py",
             folder/"review2/nav.csv.gz",*sorted(out.glob("*.*"))]
    (out/"sha256.txt").write_text("".join(
        f"{sha256(f.read_bytes()).hexdigest()}  {f.resolve().relative_to(ROOT).as_posix()}\n"
        for f in files),encoding="utf8")


if __name__=="__main__":
    main(Path(sys.argv[1]))
