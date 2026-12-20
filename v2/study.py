"""Fixed V2 simulation and paired inference. Research outputs only."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

from market import DAYS, SCORE, PRIMARY as ASSETS
from v1_search import SEEDS, END, stats
from task7_analysis import resampled_annual_mean, dsr_stats, annual_groups
from v2.data import load
from v2.kernel import simulator
from v2.selection import scenario, PRIMARY

GZ = dict(method='gzip',mtime=0)


def paired(eq):
    ret = eq.pct_change().iloc[1:]
    tests = [('R_confirm','R'),('main_confirm',PRIMARY),(PRIMARY,'bstar'),
             (PRIMARY,'no_selection'),(PRIMARY,'A'),(PRIMARY,'B_state')]
    rows = []
    for seed in SEEDS:
        for main,other in tests:
            diff = ret[main]-ret[other]
            observed = diff.mean()*365
            for block in ((10,20,40) if other=='bstar' else (20,)):
                dist = resampled_annual_mean(diff,block,seed=seed)
                p = (1+np.sum(dist-observed>=observed))/(len(dist)+1)
                rows.append(dict(seed=seed,main=main,other=other,block=block,
                                 delta_sharpe=stats(eq[main].values)['sharpe']-stats(eq[other].values)['sharpe'],
                                 observed=observed,lower=np.percentile(dist,5),p=p))
        adj = 0.
        for k,row in enumerate(sorted(rows[-3:],key=lambda x:x['p'])):
            adj = max(adj,min(1.,(3-k)*row['p']))
            row['holm'] = adj
    return pd.DataFrame(rows)


def trace_frame(m,run,t,start=SCORE):
    n = len(m.ids)
    trace = np.zeros((END-start,4*n+6))
    e,turn,exposure = run(t,start,END,trace)
    names = [kind+'_'+s for kind in ['qty','px','fee','target'] for s in m.ids]
    df = pd.DataFrame(trace,index=DAYS[start:],columns=names+['cash','pending','perp','scale','funding','exposure'])
    df['nav'] = e[1:]
    return df,dict(**stats(e),turnover=turn,exposure=exposure)


def main(out):
    m = load(out).subset(ASSETS)
    run = simulator(m)
    sig,picks,bs,detail,val,pool,base = scenario(m,run,full=True)
    pd.DataFrame(picks).to_csv(out/'selections.csv',index=False)
    pd.DataFrame(bs).to_csv(out/'bstar.csv',index=False)
    pd.DataFrame(detail,columns=['month','id','q1','q2','q3','q4','median']).to_csv(out/'folds.csv',index=False)
    pd.concat(val).to_csv(out/'validation.csv.gz',compression=GZ)
    paths = {**sig,**pool,**{k:v for k,v in base.items() if k not in ('train_winner','no_trade')}}
    rows = []
    eq = pd.DataFrame(index=DAYS[SCORE-1:])
    for k,t in paths.items():
        frame,summary = trace_frame(m,run,t)
        eq[k] = np.r_[10000.,frame.nav.to_numpy()]
        if k in sig:
            frame.to_csv(out/f'{k}.csv.gz',compression=GZ)
        rows.append(dict(name=k,**summary))
    eq['no_trade'] = 10000.
    eq.to_csv(out/'curves.csv.gz',compression=GZ)
    pd.DataFrame(rows).to_csv(out/'summary.csv',index=False)
    paired(eq).to_csv(out/'paired.csv',index=False)
    annual_groups(eq[PRIMARY]).to_csv(out/'annual.csv',index=False)
    eq[[PRIMARY,'bstar','A','B','expanded','main_confirm']].resample('ME').last().pct_change().iloc[1:].to_csv(out/'monthly.csv')
    r = eq.pct_change().iloc[1:]
    trials = r.drop(columns=[PRIMARY,'bstar','no_trade'])
    trials.corr().to_csv(out/'correlation.csv')
    (out/'dsr.json').write_text(json.dumps(dsr_stats(r[PRIMARY],trials),indent=2))
    print(pd.DataFrame(rows).set_index('name').loc[[PRIMARY,'bstar','R','R_confirm','main_confirm']].to_string(),flush=True)

