"""Volume-only sensitivity on all seven flagged days. Raw OHLC and prices unchanged."""
from dataclasses import replace
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from market import DAYS, VOLUME
from v1_baselines import schedules
from v1_search import stats
from v2 import kernel, audit
from v2.study import trace_frame
from v3.study import primary_market
from v6.policy import reversal, combine
from v6.study import baseline
from v8.policy import liquidate
from v14 import policy


def main(folder):
    q = pd.read_csv(folder/"quarters.csv",parse_dates=["time_utc"])
    q["day"] = q.time_utc.dt.normalize()
    m = primary_market()
    ref = pd.read_csv(folder.parent/"review2/nav.csv.gz")
    results = []
    for source in ("original","aggregate","minute"):
        alt = replace(m,bars=m.bars.copy(),volumes=m.volumes.copy())
        for (symbol,day),block in q.groupby(["asset","day"]):
            i,d = m.ids.index(symbol),DAYS.get_loc(day)
            assert block.time_utc.tolist()==list(pd.date_range(day,periods=96,freq="15min"))
            np.testing.assert_allclose(block.original,m.volumes[d,:,i],rtol=0,atol=1e-8)
            if source!="original":
                alt.volumes[d,:,i] = block[source]
                alt.bars[d,i,VOLUME] = block[source].sum()
        pool,other = schedules(alt)
        sig = reversal(alt)
        options = dict(pool,**{k+"_R12":combine(t,sig,policy.SHARE) for k,t in pool.items()})
        run = kernel.simulator(alt)
        target = policy.select(run,pool,sig)["joint"]
        star,_,_ = baseline(run,options,other)
        trace,row = trace_frame(alt,run,liquidate(target,m.calendar))
        checks,_ = audit.reconcile(alt,trace)
        nav = np.r_[10000.,trace.nav]
        bench = run(liquidate(star,m.calendar))[0]
        if source=="original":
            np.testing.assert_allclose(nav,ref.frozen,rtol=0,atol=1e-8)
            np.testing.assert_allclose(bench,ref.frozen_bstar,rtol=0,atol=1e-8)
            original = target.copy()
        row.update(**checks,source=source,delta_sr=row["sharpe"]-stats(bench)["sharpe"],
                   target_change=np.max(np.abs(target-original)),
                   nav_change=np.max(np.abs(nav-ref.frozen)),
                   star_change=np.max(np.abs(bench-ref.frozen_bstar)))
        results.append(row)
        print(source,row["target_change"],row["nav_change"],row["star_change"],flush=True)
    pd.DataFrame(results).to_csv(folder/"volume_replay.csv",index=False,mode="x")


if __name__=="__main__":
    main(Path(sys.argv[1]))
