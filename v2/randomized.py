"""Null searches and real-market turnover controls with causal training windows."""
from multiprocessing import Pool
import numpy as np
import pandas as pd
import null_test as nt
from market import SCORE, PRIMARY as ASSETS
from strategies import StrategyBook
from v1_controls import random_plan
from v1_search import targets, SEEDS, SPANS, WINDOWS, stats
from v2.kernel import simulator
from v2.selection import select, PRIMARY, state_adjust, states
from v2.data import load


def init(real):
    global REAL
    REAL = real


def one(key):
    seed,k = key
    nt.BASE_SEED = seed
    m = nt.make_null_market(REAL,k)
    run = simulator(m)
    sig,selected = select(m,run,targets(m,StrategyBook(m)))
    e,turn,exp = run(sig[PRIMARY])
    return dict(seed=seed,trial=k,**stats(e),turnover=turn,exposure=exp,
                winners=';'.join(x['winner'] or '-' for x in selected))


def windows(pool,picks,state):
    data = []
    for (i,j),chosen in zip([(i,j) for i,j in SPANS if i>=SCORE],picks,strict=True):
        start = WINDOWS[i][0]
        a = np.zeros_like(pool['T01'][start:i])
        active = [f for f in 'TRXC' if f in chosen]
        for f in active:
            a += state_adjust(pool[chosen[f]][start:i],f,state[start:i])/len(active)
        data.append(a)
    return data


def main(out):
    m = load().subset(ASSETS)
    run = simulator(m)
    pool = targets(m,StrategyBook(m))
    sig,picks = select(m,run,pool)
    e,x,y = run(sig[PRIMARY])
    ref = stats(e)['sharpe']
    vectors = windows(pool,picks,states(m))
    nulls,controls,summary = [],[],[]
    with Pool(5,initializer=init,initargs=(m,)) as workers:
        for seed in SEEDS:
            ge = valid = 0
            for k in range(10000):
                test,turn,exp = run(random_plan(seed,k,vectors))
                sr = stats(test)['sharpe']
                ok = np.isfinite(sr) and abs(turn/x-1)<=.1 and abs(exp/y-1)<=.1
                valid += int(ok)
                ge += int(ok and sr>=ref)
                controls.append([seed,k,sr,turn,exp,ok])
                if (k+1)%1000==0 and valid>=200:
                    break
            pd.DataFrame(controls,columns=['seed','trial','sharpe','turnover','exposure','valid']).to_csv(
                out/'controls.csv',index=False)
            rows = []
            for row in workers.imap_unordered(one,[(seed,j) for j in range(100)]):
                rows.append(row)
                if len(rows)%25==0:
                    print(seed,len(rows),flush=True)
            if not np.isfinite([r['sharpe'] for r in rows]).all():
                raise ValueError('undefined null Sharpe')
            nulls.extend(rows)
            pd.DataFrame(nulls).sort_values(['seed','trial']).to_csv(out/'null.csv',index=False)
            n = sum(r['sharpe']>=ref for r in rows)
            summary.append(dict(seed=seed,observed=ref,turnover=x,exposure=y,null_ge=n,null_p=(n+1)/101,
                                count=k+1,valid=valid,ge=ge,control_p=(ge+1)/(valid+1)))
            pd.DataFrame(summary).to_csv(out/'summary.csv',index=False)
            print(summary[-1],flush=True)
