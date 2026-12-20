"""Local evidence for the selected half-strength path. Not an official submission."""
from datetime import datetime,timezone
from pathlib import Path
import json
import subprocess

import numpy as np
import pandas as pd

from market import SCORE,DAYS,MIGRATE
from strategies import StrategyBook
from task7_analysis import annual_groups
from v1_baselines import schedules
from v1_search import targets,stats
from v2.audit import reconcile
from v2.factors import holm
from v2.kernel import simulator
from v2.selection import states
from v2.study import trace_frame
from v3.data import RESERVE_V3,reserve_market
from v3.study import primary_market
from v4.transfer import match_reserve
from v5.reserve import load_group,TICKERS
from v6.policy import combine,reversal
from v6.study import baseline
from v8.policy import liquidate
from v14.policy import select
from v14.migration import migration_plans
from .benchmark import risk_inputs,ewma
from .context import digest
from .half import half_target,reference
from .run import replay,now

ABLATIONS=['no_selection','no_ewma','no_adaptive']


def build(m,run,pool,other,risk,signal):
    plans=select(run,pool,signal)
    paths={}
    for k,label in [('joint','half'),('no_selection','no_selection'),('no_adaptive','no_adaptive')]:
        plan=half_target(plans[k],signal)
        paths[label]=ewma(plan,m.calendar,risk)[0]
        if k=='joint':
            paths['no_ewma']=liquidate(plan,m.calendar)
    candidates={**pool,**{k+'_half':combine(t,signal*.5,.5) for k,t in pool.items()}}
    switched,winner,table=baseline(run,candidates,other)
    comparisons=dict(other,train_winner=winner,bstar=switched)
    paths.update({k:liquidate(t,m.calendar) for k,t in comparisons.items()})
    return paths,table


def blocks(values,years,length,seed):
    rng=np.random.default_rng(seed)
    sums=np.zeros((10000,values.shape[1]))
    for group in np.unique(years):
        a=values[years==group]
        size=len(a)
        starts=rng.integers(size,size=(len(sums),(size+length-1)//length))
        cs=np.vstack((np.zeros(a.shape[1]),np.cumsum(np.vstack((a,a[:length])),axis=0)))
        for j,start in enumerate(starts.T):
            stop=start+min(length,size-j*length)
            sums+=cs[stop]-cs[start]
    return sums


def compare(nav,out):
    r=nav.pct_change().iloc[1:]
    names=ABLATIONS+['bstar','risk_parity','buy_hold']
    diff=r[names].rsub(r.half,axis=0)
    diff.to_csv(out/'differences.csv')
    years=r.index.year+(r.index.month==12)
    n=len(r)
    values=np.column_stack((r.half,r.half**2,diff))
    sr=np.sqrt(365)*r.mean()/r.std()
    rows=[]
    for seed in range(20260917,20260923):
        for block in (20,10,40):
            s=blocks(values,years,block,seed)
            sd=np.sqrt((s[:,1]-s[:,0]**2/n)/(n-1))
            low=np.percentile(np.sqrt(365)*s[:,0]/n/sd,5)
            tests=[]
            for j,name in enumerate(names):
                draws=365*s[:,j+2]/n
                observed=365*diff[name].mean()
                p=(1+(draws>=2*observed).sum())/10001
                tests.append(dict(control=name,seed=seed,block=block,delta_sr=sr.half-sr[name],
                                  mean_diff=observed,lower=np.percentile(draws,5),p=p,sr_lower=low))
            for row,adj in zip(tests[:3],holm(np.array([a['p'] for a in tests[:3]]))):
                row.update(holm=adj,passed=bool(adj<=.05 and row['lower']>0))
            rows.extend(tests)
    table=pd.DataFrame(rows)
    table.to_csv(out/'paired.csv',index=False)
    print(table.head(6).round(6).to_string(index=False),flush=True)


def migration(out):
    rows=[]
    for label,m,ids in [('old_etf',reserve_market(),RESERVE_V3),
                        ('new_etf',load_group(out),tuple(TICKERS))]:
        if label=='old_etf':
            match_reserve(m).to_csv(out/'old_payments.csv',index=False)
        run=simulator(m)
        grid=targets(m,StrategyBook(m,universe=ids))
        plan=migration_plans(m,run,grid)
        if plan[:,:2].any():
            raise ValueError('unexpected non-ETF target')
        t,_=ewma(plan,m.calendar,risk_inputs(m))
        trace,_=trace_frame(m,run,t,MIGRATE)
        audit,pnl=reconcile(m,trace)
        trace.to_csv(out/(label+'.csv.gz'))
        rows.append(dict(name=label,universe=','.join(ids),**stats(np.r_[10000.,trace.nav]),
                         **audit,residual=trace.exposure.iat[-1]))
    pd.DataFrame(rows).to_csv(out/'migration.csv',index=False)
    print(pd.DataFrame(rows)[['name','sharpe','cagr','event_mdd','residual']].to_string(index=False))


def main():
    out=Path('runs')/datetime.now(timezone.utc).strftime('half-review-%Y%m%dT%H%M%S%fZ')
    out.mkdir()
    print(out,flush=True)
    sources=[Path(__file__),Path('ewma_r12/priority.json'),Path('v6/study.py'),
             Path('v14/migration.py'),Path('ewma_r12/半强度登记.md')]
    meta=dict(start=now(),version='V14-EWMA-14d-half-R12',
              git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              sources={p.as_posix():digest(p) for p in sources})
    (out/'start.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    ref=reference()
    m=primary_market()
    pool,other=schedules(m)
    risk=risk_inputs(m)
    signal=reversal(m)
    nav=pd.DataFrame(index=DAYS[SCORE-1:])
    rows,attr=[],[]
    for capital in (10000.,30000.):
        opts={'capital':capital}
        run=simulator(m,**opts)
        plans,table=build(m,run,pool,other,risk,signal)
        pd.DataFrame(table).to_csv(out/f'baseline_{int(capital)}.csv',index=False)
        for name in (plans if capital==10000 else ['half','bstar']):
            if name=='no_trade':
                nav[name]=capital
                continue
            key=name if capital==10000 else name+'_3k'
            eq,row,pnl=replay(out,m,run,opts,key,plans[name])
            if row['residual']>1e-10:
                raise ValueError(key)
            if capital==10000:
                nav[key]=eq
            rows.append(row)
            attr.append(pnl)
        if capital==10000:
            np.testing.assert_allclose(nav.half,ref.nav,atol=1e-8,rtol=0)
            nav.to_csv(out/'curves.csv.gz')
            annual=annual_groups(nav.half)
            annual.to_csv(out/'annual.csv',index=False)
            nav.resample('ME').last().pct_change().iloc[1:].to_csv(out/'monthly.csv')
            daily=nav.pct_change().iloc[1:]
            high,directional=states(m)[SCORE:].T
            daily[['half','bstar','buy_hold']].groupby([pd.Series(high,index=daily.index,name='high'),
                    pd.Series(directional,index=daily.index,name='directional')]).agg(['sum','size']).to_csv(out/'states.csv')
            compare(nav,out)
            win=annual.loc[annual.group_return.idxmax()]
            keep=(daily.index<pd.Timestamp(win.start,tz='UTC')) | (daily.index>pd.Timestamp(win.end,tz='UTC'))
            rest=daily.half[keep]
            pd.DataFrame([dict(excluded=win.group,days=len(rest),sr=np.sqrt(365)*rest.mean()/rest.std(),
                annual_mean=365*rest.mean(),diff=365*(rest-daily.bstar[keep]).mean())]).to_csv(out/'omit_year.csv',index=False)
            main_pnl={k:v for k,v in attr[0].items() if k!='name'}
            best=max(main_pnl,key=main_pnl.get)
            ids=[s for s in m.ids if s!=best]
            if best in m.ids[:2]:
                raise ValueError('unexpected winner in frozen reference')
            sub=m.subset(ids)
            eng=simulator(sub)
            sig=reversal(sub)
            raw=select(eng,targets(sub,StrategyBook(sub,universe=ids)),sig)['joint']
            t=ewma(half_target(raw,sig),sub.calendar,risk_inputs(sub))[0]
            _,row,pnl=replay(out,sub,eng,{},'without_'+best,t)
            rows.append(row)
            attr.append(pnl)
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    pd.DataFrame(attr).to_csv(out/'profits.csv',index=False)
    print(pd.DataFrame(rows)[['name','sharpe','cagr','event_mdd']].round(6).to_string(index=False),flush=True)
    migration(out)
    result=dict(end=now(),outputs={p.name:digest(p) for p in out.iterdir()})
    (out/'result.json').write_text(json.dumps(result,indent=2),encoding='utf8')


if __name__=='__main__':
    main()
