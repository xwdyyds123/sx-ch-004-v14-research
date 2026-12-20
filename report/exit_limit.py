"""L1. Post-history ETF position limit, isolated from the frozen V14 kernel."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from market import DAYS, SCORE, SESSION, SPLIT, VOLUME, CLOSE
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


def limits(m):
    # The standard volume proxy already includes a 1% multiplier.
    grid = 4*np.floor(kernel.window_volume(m)*.001)
    sessions = np.flatnonzero(m.calendar[:,SESSION])
    for j in range(20,len(sessions)):
        past = m.bars[sessions[j-20:j],2:,VOLUME]
        np.testing.assert_array_equal(grid[sessions[j],2:],
                                      4*np.floor(np.nan_to_num(np.median(past,axis=0))/100000))
    grid.setflags(write=False)
    return grid


def check_positions(m,trace,grid,label,exits):
    sessions = np.flatnonzero(m.calendar[:,SESSION])[-5:]
    for i,symbol in enumerate(m.ids[2:],2):
        held = 0.
        for d,qty in enumerate(trace["qty_"+symbol],SCORE):
            split = m.bars[d,i,SPLIT]
            held *= split if split>0 else 1.
            if qty>0 and held+qty>grid[d,i]:
                raise ValueError((label,symbol,DAYS[d],held,qty,grid[d,i]))
            if d in sessions:
                exits.append(dict(name=label,asset=symbol,date=DAYS[d].date(),before=held,
                                  fill=qty,after=held+qty,limit=grid[d,i],
                                  value=(held+qty)*m.bars[d,i,CLOSE]))
            held += qty


def main(out):
    folder = ROOT/"dist/provenance-004"
    ref = pd.read_csv(folder/"review2/nav.csv.gz")
    out.mkdir(parents=True)
    m = primary_market()
    rates = funding_variant(m,get_payments(m,folder),0.)
    limited = variant(out,"kernel","orders[i] = q\n                if q>0:",
                      "orders[i] = min(q, share_limit[d,i]-projected)\n"
                      "                q = orders[i]\n                if q>0:")
    # Numba binds this immutable constant once, before any scenario changes matching.
    limited.share_limit = limits(m)
    pool,other = schedules(m)
    sig = reversal(m)
    options = dict(pool,**{k+"_R12":combine(t,sig,policy.SHARE) for k,t in pool.items()})
    rows,exits,curves = [],[],{}
    for factor in (1.,.5,.1,.01):
        alt = replace(m,bars=m.bars.copy(),funding=rates)
        alt.bars[:,2:,VOLUME] *= factor
        for capital in (10000,30000,100000):
            name = "actual" if (factor,capital)==(1.,10000) else f"auction_{factor}_{capital}"
            for mode,engine in [("control",kernel),("L1",limited)]:
                label = mode+"_"+name
                run = engine.simulator(alt,capital=capital)
                target = policy.select(run,pool,sig)["joint"]
                star,_,monthly = baseline(run,options,other)
                trace,row = trace_frame(alt,run,liquidate(target,m.calendar))
                checks,_ = audit.reconcile(alt,trace,capital)
                bench = run(liquidate(star,m.calendar))[0]
                nav = np.r_[float(capital),trace.nav]
                if mode=="control":
                    np.testing.assert_allclose(nav,ref[name],rtol=0,atol=1e-8)
                    np.testing.assert_allclose(bench,ref[name+"_bstar"],rtol=0,atol=1e-8)
                else:
                    check_positions(m,trace,limited.share_limit,label,exits)
                row.update(**checks,mode=mode,capital=capital,window_pct=factor,
                           delta_sr=row["sharpe"]-stats(bench)["sharpe"],
                           residual=trace.exposure.iat[-1],pending=trace.pending.iat[-1])
                rows.append(row)
                curves[label],curves[label+"_bstar"] = nav,bench
                trace.to_csv(out/(label+".csv.gz"))
                pd.DataFrame(monthly).to_csv(out/(label+"_baseline.csv"),index=False)
                print(label,row["cagr"],row["event_mdd"],row["residual"],flush=True)
    pd.DataFrame(rows).to_csv(out/"results.csv",index=False)
    pd.DataFrame(exits).to_csv(out/"exits.csv",index=False)
    pd.DataFrame(curves,index=DAYS[SCORE-1:]).to_csv(out/"nav.csv.gz")
    files = [Path(__file__),Path(__file__).with_name("exit_limit_design.md"),
             ROOT/"report/reduce_only.py",ROOT/"report/settlement_review.py",
             folder/"review2/nav.csv.gz",*sorted(out.glob("*.*"))]
    (out/"sha256.txt").write_text("".join(
        f"{sha256(f.read_bytes()).hexdigest()}  {f.resolve().relative_to(ROOT).as_posix()}\n"
        for f in files),encoding="utf8")


if __name__=="__main__":
    main(Path(sys.argv[1]))
