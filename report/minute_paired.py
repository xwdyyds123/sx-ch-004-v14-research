"""Post-history paired checks for L2 and L3 using the V14 review protocol."""
from pathlib import Path
import json
import sys
from hashlib import sha256
from dataclasses import replace
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from report.minute_check import (BASE,primary_market,schedules,reversal,combine,policy,baseline,
    funding_variant,get_payments,execution_inputs,engines,liquidate,trace_frame,DAYS,SCORE)
from v14.review import paired,state_branch
from metrics import positive_month_stats


def main(out):
    out.mkdir(parents=True)
    m = primary_market()
    pool,other = schedules(m)
    sig = reversal(m)
    options = dict(pool,**{k+"_R12":combine(t,sig,policy.SHARE) for k,t in pool.items()})
    engine,book = engines(out)
    market = replace(m,funding=funding_variant(m,get_payments(m,BASE),0.))
    sessions = pd.read_csv(BASE/"L3/sessions.csv")
    ref = pd.read_csv(BASE/"L3/nav.csv.gz")
    controls = json.loads((ROOT/"runs/a-v14-five-20261217T104830936330Z/config.json").read_text())["ablations"]
    rows = []
    for mode in ["control","minute"]:
        sub = out/mode
        sub.mkdir()
        alt = execution_inputs(market,sessions,mode)
        run = engine.simulator(alt,adverse=1.)
        plans = policy.select(run,pool,sig)
        paths = {k:plans[k] for k in ("joint","no_selection","no_adaptive")}
        paths["no_confirm"] = policy.select(run,pool,sig,months=1)["joint"]
        paths["with_state"] = state_branch(m,run,pool,sig,sub)
        paths["bstar"] = baseline(run,options,other)[0]
        paths.update({k:other[k] for k in ["risk_parity","buy_hold"]})
        nav = pd.DataFrame(index=DAYS[SCORE-1:])
        for label,t in paths.items():
            trace,row = trace_frame(alt,run,liquidate(t,m.calendar))
            checks,_ = book.reconcile(alt,trace,adverse=1.)
            nav[label] = np.r_[10000.,trace.nav]
            row.update(mode=mode,path=label,**checks,**positive_month_stats(nav[label]),
                       calmar_event=row["cagr"]/checks["event_mdd"])
            rows.append(row)
        for col,suffix in [("joint",""),("bstar","_bstar")]:
            np.testing.assert_allclose(nav[col],ref[mode+"_10000"+suffix],atol=1e-8,rtol=0)
        nav.to_csv(sub/"nav.csv.gz")
        paired(nav,controls,sub)
    pd.DataFrame(rows).to_csv(out/"paths.csv",index=False)
    files = [Path(__file__),BASE/"L3/sha256.txt",ROOT/"v14/review.py",
             ROOT/"ewma_r12/review_half.py",*sorted(out.rglob("*.*"))]
    (out/"sha256.txt").write_text("".join(
        f"{sha256(f.read_bytes()).hexdigest()}  {f.resolve().relative_to(ROOT).as_posix()}\n"
        for f in files if f.is_file()),encoding="utf8")


if __name__=="__main__":
    main(Path(sys.argv[1]))
