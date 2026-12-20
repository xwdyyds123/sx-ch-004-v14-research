"""Append-only experiment: python -B -m ewma_r12.run --data runs/r12-data-..."""
import argparse
import hashlib
import json
from datetime import datetime,timezone
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from market import DAYS,SCORE
from v1_baselines import schedules
from v1_search import stats
from v2.audit import reconcile
from v2.factors import holm
from v2.kernel import simulator
from v2.study import trace_frame
from v3.study import primary_market
from v6.policy import reversal
from v8.policy import liquidate
from v14.policy import select
from task7_analysis import resampled_annual_mean

from .benchmark import risk_inputs,ewma
from .context import digest,load
from .policy import (FEATURES,H,MONTHS,WINDOWS,features,labels,hold,schedule,
                     resize,fit,predict)

HERE = Path(__file__).resolve().parent
JOBS = {'base':{},'cost2':dict(cost=2.),'delay':dict(delay=True),
        '30000':dict(capital=30000.),'100000':dict(capital=100000.)}


def now():
    return datetime.now(timezone.utc).isoformat()


def frozen():
    meta=json.loads((HERE/'freeze.json').read_text())
    for f,h in meta['hashes'].items():
        if digest(Path(f))!=h:
            raise ValueError(f'changed reference dependency: {f}')
    return pd.read_csv(HERE/'reference.csv',index_col=0,parse_dates=True)


def events(out,side,x,y,raw,values,coeff):
    # Fixed monthly lambda for diagnostic leave-one-feature-out refits.
    table = {str(r['month']):r['alpha'] for r in coeff}
    obs = []
    for i,j in MONTHS:
        a = table.get(str(DAYS[i].date()))
        begin = WINDOWS[i][0]
        preds = {}
        for removed in [None,*FEATURES]:
            keep = [k for k,name in enumerate(FEATURES) if name!=removed]
            model = fit(x[begin:i-H,:,keep],y[begin:i-H],a) if a is not None else None
            name = 'full' if removed is None else 'without_'+removed
            preds[name] = predict(model,x[i:j,:,keep]) if model is not None else np.full((j-i,2),np.nan)
        for d in range(i,j):
            if (d-SCORE)%H:
                continue
            for c,symbol in enumerate(('BTCUSDT','ETHUSDT')):
                if side[d,c]==0:
                    continue
                obs.append(dict(date=DAYS[d].date(),asset=symbol,side=side[d,c],alpha=a,
                   feature_last=DAYS[d-1].date(),exit=DAYS[d+H].date() if d+H<len(DAYS) else None,
                   mult=values['dynamic'][d,c],complete=np.isfinite(x[d,c]).all(),
                   proxy_net=raw[d,c],target=y[d,c],**dict(zip(FEATURES,x[d,c])),
                   **{key:v[d-i,c] for key,v in preds.items()}))
    frame = pd.DataFrame(obs)
    frame.to_csv(out/'events.csv',index=False)
    frame['bucket'] = pd.cut(frame.mult,[-np.inf,.8333333333,1.1666666667,np.inf],
                             labels=['low','middle','high'])
    frame.groupby(['asset','side','bucket'],observed=True).proxy_net.agg(
        ['size','mean','median']).to_csv(out/'event_buckets.csv')
    err = {key:((frame[key]-frame.target)**2).mean() for key in preds}
    pd.DataFrame([dict(model=k,mse=v,added_loss=v-err['full']) for k,v in err.items()]).to_csv(
        out/'features.csv',index=False)


def paired(out,nav):
    r=nav.pct_change().iloc[1:]
    cols=['no_selection','fixed','no_adaptive','oi_rule','zero','V14']
    diff=r[cols].rsub(r.dynamic,axis=0)
    diff.to_csv(out/'differences.csv')
    records=[]
    for seed in range(20260917,20260923):
        for block in (20,10,40):
            rows=[]
            for k in cols:
                v=diff[k].mean()*365
                draws=resampled_annual_mean(diff[k],block,draws=10000,seed=seed)
                rows.append(dict(control=k,seed=seed,block=block,annual_diff=v,
                    lower=np.percentile(draws,5),p=(1+(draws>=2*v).sum())/10001))
            for row,adj in zip(rows[:3],holm(np.array([r['p'] for r in rows[:3]]))):
                row.update(holm=adj,passed=bool(adj<=.05 and row['lower']>0))
            records.extend(rows)
    df=pd.DataFrame(records)
    df.to_csv(out/'paired.csv',index=False)
    print(df.head(6).round(6).to_string(index=False),flush=True)
    return bool(records[1]['passed'])


def replay(out,m,engine,opts,name,target):
    capital = opts.get('capital',10000.)
    trace,trade=trace_frame(m,engine,target,SCORE)
    audit,pnl=reconcile(m,trace,capital,opts.get('cost',1.))
    eq=pd.Series(np.r_[capital,trace.nav],index=DAYS[SCORE-1:])
    months=eq.resample('ME').last().pct_change().iloc[1:]
    record=dict(name=name,**stats(eq.to_numpy()),**audit,exposure=trade['exposure'],
        turnover=trade['turnover'],funding_usdt=trace.funding.sum(),positive=int((months>0).sum()),
        concentration=months.max()/months[months>0].sum(),residual=trace.exposure.iat[-1],
        **{f'year{k+1}':(1+months.iloc[k*12:(k+1)*12]).prod()-1 for k in range(3)})
    record['calmar']=record['cagr']/record['event_mdd']
    trace.to_csv(out/(name+'.csv.gz'))
    return eq,record,dict(name=name,**pnl)


def scenario(out,job,m,pool,risk,side,std,x,signal,ref):
    out.mkdir()
    opts=JOBS[job]
    delay=int(opts.get('delay',False))
    run=simulator(m,**opts)
    plans=select(run,pool,signal)
    y,raw=labels(m,side,std,opts.get('cost',1.),delay)
    values,trials,coeff=schedule(side,x,y,delay)
    pd.DataFrame(trials).to_csv(out/'trials.csv',index=False)
    pd.DataFrame(coeff).to_csv(out/'coeff.csv',index=False)
    full=values['dynamic']
    one=np.ones_like(full)
    mult={'fixed':one,'dynamic':full}
    if job=='base':
        events(out,side,x,y,raw,values,coeff)
        oi=x[:,:,FEATURES.index('oi_contraction')]
        rule=hold(np.where(np.isfinite(oi),np.where(oi>0,1.25,.75),1.))
        mult.update(values)
        mult.update(V14=one,half=.5*one,boost=1.5*one,zero=one*0,oi_rule=rule,
                     mild=(one+full)/2,fixed_ewma=full,no_selection=full,no_adaptive=full)
    for k,asset in enumerate(m.ids[:2]):
        frame=pd.DataFrame({key:val[SCORE:,k] for key,val in mult.items()},index=DAYS[SCORE:])
        frame['r12_raw']=signal[SCORE:,k]
        frame['r12_dynamic']=.5*frame.r12_raw*frame.dynamic
        frame.to_csv(out/(asset+'.csv'))
    eq=pd.DataFrame(index=DAYS[SCORE-1:])
    scales=pd.DataFrame(index=DAYS[SCORE:])
    rows,attrib=[],[]
    for name,a in mult.items():
        path=resize(plans[name] if name in ('no_selection','no_adaptive') else plans['joint'],signal,a)
        if name in ('V14','fixed_ewma'):
            t=liquidate(path,m.calendar,delay)
            s=scales.fixed.to_numpy() if name=='fixed_ewma' else np.ones(len(scales))
            t[SCORE:]*=s[:,None]
        else:
            t,s=ewma(path,m.calendar,risk,delay)
        scales[name]=s
        series,row,pnl=replay(out,m,run,opts,name,t)
        eq[name]=series
        if job=='base' and name=='fixed':
            assert series.index.equals(ref.index)
            np.testing.assert_allclose(series,ref.nav,atol=1e-8,rtol=0)
            np.testing.assert_allclose(s,ref.risk_scale.iloc[1:],atol=1e-12,rtol=0)
        rows.append(dict(scenario=job,**row))
        attrib.append(pnl)
    pd.DataFrame(attrib).to_csv(out/'attribution.csv',index=False)
    eq.to_csv(out/'curves.csv')
    scales.to_csv(out/'scales.csv')
    print(job,pd.DataFrame(rows)[['name','sharpe','cagr','event_mdd','residual']].round(6).to_string(index=False),flush=True)
    return rows,eq

def main(data):
    ref=frozen()
    out=Path('runs')/datetime.now(timezone.utc).strftime('ewma-r12-%Y%m%dT%H%M%S%fZ')
    out.mkdir()
    print(out,flush=True)
    def log(**items):
        with (out/'ledger.jsonl').open('a',encoding='utf8') as f:
            print(json.dumps(dict(time=now(),**items),ensure_ascii=False),file=f)
    src=[*HERE.glob('*.py'),HERE/'登记.md',HERE/'freeze.json',data/'SHA256SUMS']
    log(trial_id=out.name,parent='fdff98d',git=subprocess.check_output(
        ['git','rev-parse','HEAD'],text=True).strip(),data=data.as_posix(),
        sources={f.as_posix() if not f.is_absolute() else f.relative_to(Path.cwd()).as_posix():digest(f) for f in src},
        seeds=list(range(20260917,20260923)),status='started')
    try:
        m=primary_market()
        ctx=load(data,m)
        h=hashlib.sha256()
        for a in [m.bars,m.calendar,m.funding,m.marks,m.trades,m.volumes,m.fx]:
            h.update(a.tobytes())
        log(market=h.hexdigest(),factors=FEATURES)
        risk=risk_inputs(m)
        pool,_=schedules(m)
        signal=reversal(m)
        side,std,x=features(m,ctx)
        np.testing.assert_array_equal(hold(side*.1)[SCORE:],signal[SCORE:,:2])
        records=[]
        for key in JOBS:
            log(scenario=key,status='running')
            rows,curve=scenario(out/key,key,m,pool,risk,side,std,x,signal,ref)
            if key=='base':
                main_curve=curve
            records.extend(rows)
            log(scenario=key,status='finished')
        df=pd.DataFrame(records)
        df.to_csv(out/'metrics.csv',index=False)
        significant=paired(out,main_curve)
        r=df[df.scenario=='base'].set_index('name')
        d,b=r.loc['dynamic'],r.loc['fixed']
        gate=dict(sharpe=bool(d.sharpe>=b.sharpe+.05),growth=bool(d.cagr>=b.cagr),
                  drawdown=bool(d.event_mdd<=b.event_mdd),significant=significant)
        log(status='completed',gates=gate,eligible=all(gate.values()),
            outputs={p.relative_to(out).as_posix():digest(p) for p in out.rglob('*')
                     if p.is_file() and p.name!='ledger.jsonl'})
        print(gate)
    except Exception as error:
        log(status='failed',reason=repr(error))
        raise


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--data',type=Path,required=True)
    main(cli.parse_args().data)
