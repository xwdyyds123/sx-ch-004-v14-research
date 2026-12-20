"""Read-only verification of the main trial. Write extra control replays separately."""
import argparse
import json
from datetime import datetime,timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from market import SCORE,DAYS,PX,QUOTE
from v1_baselines import schedules
from v1_search import stats
from v2.kernel import simulator
from v3.study import primary_market
from v6.policy import reversal
from v14.policy import select
from task7_analysis import resampled_annual_mean

from .benchmark import risk_inputs,ewma
from .context import digest,load
from .policy import FEATURES,H,MONTHS,hold,labels,features,resize,fit_month
from .run import JOBS,replay,frozen,now


def check_trial(root):
    ledger=[json.loads(line) for line in (root/'ledger.jsonl').read_text(encoding='utf8').splitlines()]
    assert ledger[-1]['status']=='completed'
    for f,h in ledger[0]['sources'].items():
        assert digest(Path(f))==h,f
    for f,h in ledger[-1]['outputs'].items():
        assert digest(root/f)==h,f
    print('verified',len(ledger[-1]['outputs']),'outputs')
    df=pd.read_csv(root/'metrics.csv')
    for job in JOBS:
        nav=pd.read_csv(root/job/'curves.csv',index_col=0,parse_dates=True)
        assert nav.index.equals(DAYS[SCORE-1:])
        trials=pd.read_csv(root/job/'trials.csv')
        assert len(trials)==36*3*4 and trials.selected.sum()==36*4
        assert (trials.last_exit<trials.valid_start).all()
        assert not trials.fallback.any()
        for row in df[df.scenario==job].itertuples():
            trace=pd.read_csv(root/job/(row.name+'.csv.gz'),index_col=0)
            np.testing.assert_allclose(trace.nav,nav[row.name].iloc[1:],rtol=0,atol=1e-8)
            for key,value in stats(nav[row.name].to_numpy()).items():
                np.testing.assert_allclose(getattr(row,key),value,atol=1e-10)
            assert abs(trace.exposure.iat[-1])<1e-10
            assert max(row.max_ledger_diff,row.max_nav_diff)<.01
    nav=pd.read_csv(root/'base/curves.csv',index_col=0,parse_dates=True)
    np.testing.assert_allclose(nav.fixed,frozen().nav,atol=1e-8,rtol=0)
    paired=pd.read_csv(root/'paired.csv')
    diff=nav.pct_change().iloc[1:]
    for row in paired.itertuples():
        np.testing.assert_allclose(row.annual_diff,365*(diff.dynamic-diff[row.control]).mean(),atol=1e-10)
    return Path(ledger[0]['data']),nav


def perturb(root,m,ctx):
    side,std,x=features(m,ctx)
    y,raw=labels(m,side,std)
    archive=np.column_stack([pd.read_csv(root/'base'/(s+'.csv')).dynamic for s in m.ids[:2]])
    # Fixed historic calendar, perturb the same day and every later input including exit prices.
    alt=SimpleNamespace(**{k:getattr(m,k).copy() for k in ('bars','funding','marks','trades')})
    altered={k:v.copy() for k,v in ctx.items()}
    for i,j in reversed(MONTHS):
        alt.bars[i:,:2,PX]*=1.7
        alt.bars[i:,:2,QUOTE]*=2
        alt.funding[i:]=.002
        alt.marks[i:]=1.
        alt.trades[i:]=1.
        for field in altered.values():
            field[i:]=1.
        u,sd,z=features(alt,altered)
        label,_=labels(alt,u,sd)
        np.testing.assert_allclose(x[:i+1],z[:i+1],atol=1e-12,rtol=0)
        np.testing.assert_allclose(y[:i-H],label[:i-H],atol=1e-12,rtol=0)
        a,loss,_,sizes=fit_month(x,y,i,j)
        b,l2,_,next_sizes=fit_month(z,label,i,j)
        assert a==b
        np.testing.assert_allclose(loss,l2,atol=1e-12,rtol=0)
        np.testing.assert_allclose(sizes[a,0],next_sizes[b,0],atol=1e-12,rtol=0)
        ds=np.arange(i,j)
        days=ds[(ds-SCORE)%H==0]
        np.testing.assert_allclose(archive[days-SCORE],np.where(side[days]!=0,sizes[a,days-i],1.))
    events=pd.read_csv(root/'base/events.csv')
    for event in events.itertuples():
        d=DAYS.get_loc(pd.Timestamp(event.date,tz='UTC'))
        c=m.ids.index(event.asset)
        # Independently enumerate settlement timestamps between the two fills.
        funding=0.
        for day in range(d,d+H+1):
            for slot in [0,32,64]:
                if d*96+1 < day*96+slot < (d+H)*96+1:
                    mark=m.marks[day,slot-1,c] if slot else m.marks[day-1,95,c]
                    funding+=mark*m.funding[day,slot,c]
        a,b=m.trades[[d,d+H],1,c]
        proxy=(event.side*(b-a-funding)-.002*(a+b))/a
        np.testing.assert_allclose(event.proxy_net,proxy,atol=1e-12)
        np.testing.assert_allclose(archive[d-SCORE:min(len(archive),d-SCORE+H),c],event.mult,atol=1e-12)
    print(len(MONTHS),'perturbed monthly fits and',len(events),'five-day events verified',flush=True)
    return x


def diagnostics(root,dest,m,x,base):
    # Post-hoc sensitivity only. No model selection or search.
    pool,_=schedules(m)
    signal=reversal(m)
    risk=risk_inputs(m)
    oi=x[:,:,FEATURES.index('oi_contraction')]
    rules={'half':np.full_like(oi,.5),
           'oi_rule':hold(np.where(np.isfinite(oi),np.where(oi>0,1.25,.75),1.))}
    rows=[]
    for job,opts in JOBS.items():
        run=simulator(m,**opts)
        raw=select(run,pool,signal)['joint']
        p=dest/job
        p.mkdir()
        for name,rule in rules.items():
            t,_=ewma(resize(raw,signal,rule),m.calendar,risk,opts.get('delay',False))
            eq,rec,pnl=replay(p,m,run,opts,name,t)
            if job=='base':
                np.testing.assert_allclose(eq,base[name],atol=1e-8,rtol=0)
            rows.append(dict(scenario=job,**rec))
    results=pd.DataFrame(rows)
    results.to_csv(dest/'control_stress.csv',index=False)
    print(results[['scenario','name','sharpe','cagr','event_mdd','residual']].round(5).to_string(index=False))
    daily=base.pct_change().iloc[1:]
    records=[]
    for name in ('half','oi_rule','dynamic','fixed_ewma','zero'):
        d=daily[name]-daily.fixed
        for block in (20,10,40):
            draws=resampled_annual_mean(d,block,draws=10000,seed=20260917)
            records.append(dict(name=name,block=block,mean=d.mean()*365,lower=np.percentile(draws,5),
                                upper=np.percentile(draws,95)))
    pd.DataFrame(records).to_csv(dest/'control_pairs.csv',index=False)
    print(pd.DataFrame(records).query('block==20').round(6).to_string(index=False))


def main(root):
    data,nav=check_trial(root)
    m=primary_market()
    x=perturb(root,m,load(data,m))
    dest=Path('runs')/datetime.now(timezone.utc).strftime('r12-check-%Y%m%dT%H%M%S%fZ')
    dest.mkdir()
    print(dest,flush=True)
    start=now()
    diagnostics(root,dest,m,x,nav)
    meta=dict(parent=root.name,started=start,end=now(),script=digest(Path(__file__)),
        outputs={p.relative_to(dest).as_posix():digest(p) for p in dest.rglob('*') if p.is_file()})
    (dest/'checks.json').write_text(json.dumps(meta,indent=2),encoding='utf8')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('root',type=Path)
    main(cli.parse_args().root)
