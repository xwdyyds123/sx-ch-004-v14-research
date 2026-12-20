"""Post-history order-type sensitivity. Use an isolated kernel; never edit frozen modules."""
from pathlib import Path
import importlib.util
import json
import sys
from hashlib import sha256
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from market import BTC_MIN, ETH_MIN, SCORE
from v1_baselines import schedules
from v1_search import stats
from v2 import kernel,audit
from v2.study import trace_frame
from v3.study import primary_market
from v6.policy import reversal,combine
from v6.study import baseline
from v8.policy import liquidate
from v14 import policy
from report.settlement_review import MAIN


def variant(out, name, original, substitute):
    source = ROOT/"v2"/(name+".py")
    hashes = json.loads((MAIN/"hashes.json").read_text())
    if sha256(source.read_bytes()).hexdigest()!=hashes["v2/"+name+".py"]:
        raise ValueError("source changed")
    text = source.read_text(encoding="utf8")
    if text.count(original)!=1:
        raise ValueError("unexpected code")
    dest = out/("diagnostic_"+name+".py")
    dest.write_text(text.replace(original,substitute).replace("@njit(cache=True)","@njit(cache=False)"),
                    encoding="utf8",newline="\n")
    spec = importlib.util.spec_from_file_location("diagnostic_"+name,dest)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check(out):
    out.mkdir(parents=True)
    # The exception applies to the submitted change, never to a reversal whose first fill reduces risk.
    alt = variant(out,"kernel","if value<row[BTC_MIN if i==0 else ETH_MIN]-1e-9 or",
                  "if (value<row[BTC_MIN if i==0 else ETH_MIN]-1e-9 and not "
                  "(pos[i]*change<0 and abs(change)<=abs(pos[i])+1e-10)) or")
    alt_audit = variant(out,"audit","and size*prices[p]>=minimum-1e-9,",
                        "and (size*prices[p]>=minimum-1e-9 or "
                        "(qty[p]*q[p]<0 and size<=abs(qty[p])+1e-10)),")
    m = primary_market()
    pool,other = schedules(m)
    sig = reversal(m)
    options = dict(pool,**{k+"_R12":combine(t,sig,policy.SHARE) for k,t in pool.items()})
    reference = pd.read_csv(MAIN/"scenarios.csv").set_index("name")
    rows,exceptional = [],[]
    for cap,label in [(10000,"main"),(30000,"30000"),(100000,"100000")]:
        for mode,engine,book in [("ordinary",kernel,audit),("reduce_only",alt,alt_audit)]:
            run = engine.simulator(m,capital=cap)
            target = policy.select(run,pool,sig)["joint"]
            star,_,monthly = baseline(run,options,other)
            t = liquidate(target,m.calendar)
            trace,record = trace_frame(m,run,t)
            checks,_ = book.reconcile(m,trace,cap)
            bench = run(liquidate(star,m.calendar))[0]
            record.update(**checks,capital=cap,mode=mode,delta_sr=record["sharpe"]-stats(bench)["sharpe"],
                          residual=trace.exposure.iat[-1])
            if mode=="ordinary":
                for field in ["sharpe","cagr","delta_sr","event_mdd","final","fills"]:
                    np.testing.assert_allclose(record[field],reference.loc[label,field],rtol=0,atol=1e-8)
            extended = np.zeros((len(trace),5*len(m.ids)+6))
            run(t,trace=extended)
            for i,c in enumerate(m.ids[:2]):
                orders = extended[:,4*len(m.ids)+6+i]
                fills = trace["qty_"+c]
                previous = (fills.cumsum()-fills).round(10)
                pure = (orders*previous<0)&(abs(orders)<=abs(previous)+1e-10)
                minimum = m.calendar[SCORE:,BTC_MIN if i==0 else ETH_MIN]
                value = fills.abs()*trace["px_"+c]
                small = (fills!=0)&(value<minimum-1e-9)
                if (small&~pure).any() or (mode=="ordinary" and small.any()):
                    raise ValueError("unexpected exemption")
                for j in np.flatnonzero(small|((orders!=0)&(fills==0))):
                    exceptional.append(dict(capital=cap,mode=mode,asset=c,day=trace.index[j],prior=previous.iat[j],
                        requested=orders[j],filled=fills.iat[j],pure_reduction=pure.iat[j],minimum=minimum[j],
                        below_minimum_fill=small.iat[j]))
            trace.to_csv(out/f"{mode}-{cap}.csv.gz")
            pd.DataFrame(monthly).to_csv(out/f"{mode}-{cap}-baseline.csv",index=False)
            rows.append(record)
    pd.DataFrame(rows).to_csv(out/"results.csv",index=False)
    pd.DataFrame(exceptional).to_csv(out/"exceptions.csv",index=False)


if __name__=="__main__":
    check(Path(sys.argv[1]))
