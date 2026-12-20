"""Replay just the priority benchmark with the original repository market cache."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import json

import numpy as np
import pandas as pd

from market import DAYS,SCORE
from v1_baselines import schedules
from v2.kernel import simulator
from v3.study import primary_market
from v6.policy import reversal
from v14.policy import select
from .benchmark import risk_inputs,ewma
from .context import digest
from .half import half_target,reference
from .run import frozen,now,replay


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true',help='Replay the earlier full-strength comparison')
    full=parser.parse_args().full
    name='fixed' if full else 'half'
    ref=frozen() if full else reference()
    out=Path('runs')/datetime.now(timezone.utc).strftime('priority-ewma-'+name+'-%Y%m%dT%H%M%S%fZ')
    out.mkdir()
    start=now()
    m=primary_market()
    run=simulator(m)
    signal=reversal(m)
    plan=select(run,schedules(m)[0],signal)['joint']
    if not full:
        plan=half_target(plan,signal)
    target,scale=ewma(plan,m.calendar,risk_inputs(m))
    eq,metrics,pnl=replay(out,m,run,{},name,target)
    assert eq.index.equals(ref.index)
    np.testing.assert_allclose(eq,ref.nav,rtol=0,atol=1e-8)
    np.testing.assert_allclose(scale,ref.risk_scale.iloc[1:],rtol=0,atol=1e-12)
    pd.DataFrame(target[SCORE:],index=DAYS[SCORE:],columns=m.ids).assign(
        ewma_multiplier=scale).to_csv(out/'pre_risk_targets.csv')
    pd.DataFrame([metrics]).to_csv(out/'metrics.csv',index=False)
    pd.DataFrame([pnl]).to_csv(out/'attribution.csv',index=False)
    log=dict(start=start,end=now(),version='V14-EWMA-14d-'+name+'-R12',
             max_nav_error=float((eq-ref.nav).abs().max()),
             source=digest(Path(__file__)),outputs={p.name:digest(p) for p in out.iterdir()})
    (out/'replay.json').write_text(json.dumps(log,indent=2))
    print(out,metrics['sharpe'],metrics['cagr'],metrics['event_mdd'],log['max_nav_error'])


if __name__=='__main__':
    main()
