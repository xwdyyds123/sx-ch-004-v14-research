"""Causal, monthly training-only replacement for the quarantined controls."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from market import Market, SCORE, DAYS
from strategies import StrategyBook
from random_control import training_vectors
from v1_search import OUT, SEEDS, END, SPANS, WINDOWS, simulator, stats
import selection as sel


def random_plan(seed, k, vectors, initial=SCORE):
    rng = np.random.default_rng([seed,k])
    shift = int(rng.integers(730))
    remap = np.r_[rng.permutation(2),rng.permutation(6)+2]
    hold = rng.uniform(0.,.10)
    schedule = np.zeros((END,vectors[0].shape[1]))
    for (i,j),v in zip([(i,j) for i,j in SPANS if i>=initial],vectors,strict=True):
        begin = WINDOWS[i][0]
        if len(v)!=i-begin:
            raise ValueError('training window must end before scoring month')
        source = (np.arange(i,j)-initial+shift)%len(v)
        schedule[i:j,remap] = v[source,:8]
    ix = np.arange(initial,END)
    ix[1:][rng.random(len(ix)-1)<hold] = initial
    schedule[initial:] = schedule[np.maximum.accumulate(ix)]
    return schedule


def control_suite():
    m = Market.load()
    book = StrategyBook(m)
    run = simulator(m)
    selections = json.loads(Path('strategy-selections.json').read_text())
    vectors = [pd.DataFrame(s).reindex(columns=m.ids).fillna(0.).to_numpy(dtype=float)
               for s in training_vectors(m,book,selections)]
    t = np.zeros((END,len(m.ids)))
    for d in range(SCORE,END):
        for symbol,v in sel.composite_targets(book,selections[sel.month_start_key(d)],d).items():
            t[d,m.ids.index(symbol)] = v
    main,x,y = run(t)
    observed = stats(main)['sharpe']
    results = []
    for seed in SEEDS:
        rows = []
        valid = ge = 0
        for k in range(10000):
            plan = random_plan(seed,k,vectors)
            e,turn,exp = run(plan)
            sr = stats(e)['sharpe']
            if k==0:
                ref,_ = sel.run_with_targets(m,lambda d:dict(zip(m.ids,plan[d])),SCORE,END)
                np.testing.assert_allclose(e,ref.equity_with_initial(),atol=1e-6,rtol=0)
            ok = np.isfinite(sr) and abs(turn/x-1)<=.1 and abs(exp/y-1)<=.1
            valid += int(ok)
            ge += int(ok and sr>=observed)
            rows.append((seed,k,sr,turn,exp,ok))
            if (k+1)%1000==0 and valid>=200:
                break
        frame = pd.DataFrame(rows,columns=['seed','run','sharpe','turnover_usd','exposure','valid'])
        frame.to_csv(OUT/f'controls-{seed}.csv.gz',index=False,compression={'method':'gzip','mtime':0})
        p = (ge+1)/(valid+1)
        results.append(dict(seed=seed,generated=len(rows),valid=valid,ge=ge,p=p,passed=valid>=200 and p<=.05,
                            main_sharpe=observed,main_turnover=x,main_exposure=y))
        print(results[-1],flush=True)
    pd.DataFrame(results).to_csv(OUT/'controls.csv',index=False)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    control_suite()
