"""Supplementary historical diagnostics. Run from the repository root into a fresh folder."""
from pathlib import Path
import sys, json, hashlib
from datetime import datetime, timezone
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from market import DAYS,SCORE,PX
from task7_analysis import resampled_annual_mean
from v1_baselines import schedules
from v1_search import stats
from v2.kernel import simulator
from v2.audit import reconcile
from v2.study import trace_frame,GZ
from v3.study import primary_market
from v6.policy import reversal,combine
from v8.policy import liquidate as exit_five
from v6.study import baseline
from v14.policy import select

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main(out):
    out.mkdir()
    import os
    src=ROOT/os.environ.get("V14_MAIN_ARCHIVE","runs/a-v14-five-20261217T104830936330Z")
    ref=pd.read_csv(src/"curves.csv.gz",index_col=0,parse_dates=True)
    m=primary_market()
    pool,other=schedules(m)
    run=simulator(m)
    curves=pd.DataFrame(index=DAYS[SCORE-1:])
    rows=[]
    def record(name,engine,plan,cost=1):
        t=datetime.now(timezone.utc).isoformat()
        a,row=trace_frame(m,engine,exit_five(plan,m.calendar))
        audit,pnl=reconcile(m,a,10000.,cost)
        curves[name]=np.r_[10000.,a.nav]
        a.to_csv(out/(name+".csv.gz"),compression=GZ)
        rows.append(dict(trial=name,parent="main",start=t,end=datetime.now(timezone.utc).isoformat(),
                         cost=cost,**row,**audit,residual=a.exposure.iloc[-1]))
        return rows[-1]
    for name,t in pool.items():
        record(name,run,t)
    sig=reversal(m)
    daily=reversal(m,1)
    for offset in range(5):
        idx=np.arange(len(daily))
        last=idx-(idx-SCORE-offset)%5
        shifted=daily[last.clip(min=0)].copy()
        shifted[last<0]=0
        if offset==0:
            np.testing.assert_array_equal(shifted,sig)
        record("phase"+str(offset),run,select(run,pool,shifted)["joint"])
    np.testing.assert_allclose(curves.phase0,ref.joint,rtol=0,atol=1e-6)
    record("unfilled",run,select(run,pool,sig*0)["joint"])
    record("parent",run,select(run,pool,sig,share=0)["joint"])
    r=curves.pct_change().iloc[1:]
    delta=r.phase0-r.unfilled
    sample=resampled_annual_mean(delta,20,draws=10000,seed=20260917)
    obs=365*delta.mean()
    (out/"r12.json").write_text(json.dumps(dict(mean=obs,lower=np.percentile(sample,5),
                            p=float((1+np.sum(sample>=2*obs))/10001)),indent=2))
    candidates={**pool,**{k+"_R12":combine(t,sig) for k,t in pool.items()}}
    for c in [3,4,5,6]:
        engine=simulator(m,cost=float(c))
        star,_,table=baseline(engine,candidates,other)
        name="cost"+str(c)
        pd.DataFrame(table).to_csv(out/(name+"_choice.csv"),index=False)
        a=record(name,engine,select(engine,pool,sig)["joint"],c)
        b=record(name+"_star",engine,star,c)
        a["delta_sr"]=a["sharpe"]-b["sharpe"]
        print(name,a["cagr"],a["delta_sr"],flush=True)
    curves.to_csv(out/"nav.csv.gz",compression=GZ)
    results=pd.DataFrame(rows).set_index("trial")
    results.to_csv(out/"metrics.csv")
    print(results.loc["phase0":,["sharpe","cagr","event_mdd","delta_sr"]].round(4))
    files=[Path(__file__),Path(__file__).with_name("补充分析登记.md"),ROOT/"A-priority.json",
           ROOT/"data/market.npz",src/"hashes.json",*sorted(out.iterdir())]
    (out/"hashes.json").write_text(json.dumps({p.relative_to(ROOT).as_posix():sha(p) for p in files},indent=2))

if __name__=="__main__":
    main(Path(sys.argv[1]).resolve())
