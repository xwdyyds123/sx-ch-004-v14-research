"""Cross-check paired tests and isolate ETF migration performance with shared payment dates."""
import argparse
import json
from datetime import datetime,timezone
from pathlib import Path

import numpy as np
import pandas as pd

from task7_analysis import resampled_annual_mean
from .review_half import (digest,reference,stats, DAYS, SCORE, MIGRATE, reserve_market,RESERVE_V3,
                         match_reserve,simulator,migration_plans,StrategyBook,targets,trace_frame,
                         ewma,risk_inputs,liquidate,reconcile)


def verify(root):
    run=json.loads((root/'result.json').read_text())
    start=json.loads((root/'start.json').read_text())
    for name,h in run['outputs'].items():
        if digest(root/name)!=h:
            raise ValueError(name)
    for name,h in start['sources'].items():
        if digest(Path(name))!=h:
            raise ValueError(name)
    nav=pd.read_csv(root/'curves.csv.gz',index_col=0,parse_dates=True)
    assert nav.index.equals(DAYS[SCORE-1:])
    np.testing.assert_allclose(nav.half,reference().nav,atol=1e-8,rtol=0)
    metrics=pd.read_csv(root/'metrics.csv').set_index('name')
    assert metrics.residual.abs().max()<1e-10 and metrics.max_nav_diff.max()<.01
    for key,row in metrics.iterrows():
        trace=pd.read_csv(root/(key+'.csv.gz'))
        if key in nav:
            np.testing.assert_allclose(nav[key].iloc[1:],trace.nav,atol=1e-8,rtol=0)
        for k,v in stats(np.r_[30000. if key.endswith('_3k') else 10000.,trace.nav]).items():
            np.testing.assert_allclose(row[k],v,atol=1e-10)
    daily=nav.pct_change().iloc[1:]
    table=pd.read_csv(root/'paired.csv')
    for row in table[table.seed==20260917].itertuples():
        diff=daily.half-daily[row.control]
        sims=resampled_annual_mean(diff,row.block,draws=10000,seed=row.seed)
        np.testing.assert_allclose(np.percentile(sims,5),row.lower,atol=1e-12)
        np.testing.assert_allclose((1+(sims>=2*diff.mean()*365).sum())/10001,row.p)
    print(len(run['outputs']),'outputs verified')
    rows=[]
    m=reserve_market()
    payments=match_reserve(m)
    # Keep the full source audit. Check all dates from the start of this group's 24-month fit.
    window=payments[payments.ex>=DAYS[SCORE].date()]
    if not window.matched.all():
        raise ValueError('old reserve payment mismatch')
    engine=simulator(m)
    plan=migration_plans(m,engine,targets(m,StrategyBook(m,universe=RESERVE_V3)))
    for key,t in [('no_ewma',liquidate(plan,m.calendar)),('ewma',ewma(plan,m.calendar,risk_inputs(m))[0])]:
        trace,_=trace_frame(m,engine,t,MIGRATE)
        audit,pnl=reconcile(m,trace)
        if key=='ewma':
            np.testing.assert_allclose(trace.nav,pd.read_csv(root/'old_etf.csv.gz').nav,atol=1e-8,rtol=0)
        rows.append(dict(name=key,final=trace.nav.iat[-1],net=trace.nav.iat[-1]/10000-1,
                         event_mdd=audit['event_mdd'],cash_fx=audit['cash_fx'],**pnl))
    print(pd.DataFrame(rows).round(6).to_string(index=False))
    out=Path('runs')/datetime.now(timezone.utc).strftime('half-verified-%Y%m%dT%H%M%S%fZ')
    out.mkdir()
    pd.DataFrame(rows).to_csv(out/'old_group_attribution.csv',index=False)
    (out/'verification.json').write_text(json.dumps(dict(parent=root.name,files=len(run['outputs']),
        source=digest(Path(__file__)),payments=len(window),outside_unmatched=int((~payments.matched).sum()),reference=digest(root/'result.json'),
        attribution=digest(out/'old_group_attribution.csv')),indent=2))
    print(out)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    verify(parser.parse_args().root)
