"""Check two previously specified equal-weight perturbations. Write to a fresh directory."""
from pathlib import Path
import hashlib
import json
import sys
from unittest.mock import patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from v14 import policy
from v1_baselines import schedules
from v1_search import stats
from v2.study import trace_frame
from v2.audit import reconcile
from v2.kernel import simulator
from v3.study import primary_market
from v6.policy import reversal, liquidate

def main(out):
    src = ROOT/"runs"/"a-v14-20261216T203013499463Z"
    out.mkdir()
    m = primary_market()
    run = simulator(m)
    pool, _ = schedules(m)
    signal = reversal(m)
    panel = pd.read_csv(src/"all_curves.csv.gz", index_col=0, header=[0,1])
    raw = pd.read_csv(src/"main.csv.gz",index_col=0)
    cols = raw.filter(like="target_").columns
    rows=[]
    # This coefficient applies only to the challenger. The training winner uses no family blend.
    star = panel["main"].bstar
    for w, key in [(.40,"main"),(.32,"equal=0.32"),(.48,"equal=0.48")]:
        old = pd.read_csv(src/(key+".csv.gz"),index_col=0)
        np.testing.assert_array_equal(raw[cols],old[cols])
        np.testing.assert_array_equal(star,panel[key].bstar)
        with patch.object(policy,"EQUAL",w):
            t = policy.select(run,pool,signal,equal=w)["joint"]
        frame, rec = trace_frame(m,run,liquidate(t,m.calendar))
        audit, _ = reconcile(m,frame)
        if w==.40:
            np.testing.assert_allclose(frame.nav,raw.nav,atol=1e-7,rtol=0)
        changed = (np.abs(frame[cols].values-raw[cols].values)>1e-10).any(axis=1).sum()
        if (w==.4) != (changed==0):
            raise ValueError("weight check failed")
        rows.append(dict(parent=key,equal=w,changed_days=changed,**rec,**audit,
                         delta_sr=rec["sharpe"]-stats(star.to_numpy())["sharpe"]))
        frame.to_csv(out/(key+".csv.gz"),compression={"method":"gzip","mtime":0})
    result=pd.DataFrame(rows)
    result.to_csv(out/"metrics.csv", index=False)
    sources=[Path(__file__),Path(policy.__file__),src/"hashes.json",src/"all_curves.csv.gz",
             ROOT/"data"/"market.npz",*sorted(out.iterdir())]
    (out/"hashes.json").write_text(json.dumps({p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                                              for p in sources},indent=2))
    print(result[["equal","changed_days","cagr","sharpe","event_mdd","delta_sr"]].to_string(index=False))

if __name__=="__main__":
    main(Path(sys.argv[1]).resolve())
