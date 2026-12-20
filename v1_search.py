"""Run the unchanged 20-config selection on the full natural-day grid."""
from pathlib import Path
from multiprocessing import Pool
import json
import sys
import numpy as np
import pandas as pd
import null_test as nt
import selection as sel
from market import DAYS, SCORE, TRAIN, Market
from strategies import CONFIG_IDS, StrategyBook, config_spec
from v1_kernel import inputs, batch

OUT = Path('v1')
SEEDS = range(20260917, 20260923)
END = len(DAYS)
FIRST = DAYS.get_loc('2022-11-01')
MONTH = np.r_[0, np.flatnonzero(DAYS.day == 1)[1:], END]
SPANS = [(int(i),int(j)) for i,j in zip(MONTH[:-1],MONTH[1:])]
WINDOWS = {i:(sel.window_rows(DAYS[i])[0],sel.validation_edges(DAYS[i])) for i,j in SPANS if i>=FIRST}


def targets(m, book):
    result = {}
    for name in CONFIG_IDS:
        a = np.zeros((END,len(m.ids)))
        family,param = config_spec(name)
        if family in ('T','X'):
            for i,j in SPANS:
                for s,v in book.targets(name,i).items():
                    a[i:j,m.ids.index(s)] = v
        elif family=='R':
            for s in book.universe:
                p = m.ids.index(s)
                a[:,p] = book.r_states(s,param,'ma5',m.kind[p]!=0) / len(book.universe)
        else:
            cols = [m.ids.index(s) for s in book.universe if m.equity[m.ids.index(s)] and not m.kind[m.ids.index(s)]]
            if cols:
                a[:,cols] = book.active_turn(param)[:,None]/len(cols)
        result[name] = a
    return result


def sharpe(r):
    sd = r.std(ddof=1)
    return r.mean()/sd*np.sqrt(365) if sd>0 else np.nan


def returns(e):
    return e[1:]/e[:-1]-1


def stats(e):
    return dict(sharpe=sharpe(returns(e)), cagr=(e[-1]/e[0])**(365/(len(e)-1))-1,
                mdd=np.max(1-e/np.maximum.accumulate(e)), final=e[-1])


def search(run, schedules, first=SCORE, collect=None):
    combined = np.zeros_like(schedules['T01'])
    winner = np.zeros_like(combined)
    picks = []
    for i,j in SPANS:
        if i<first:
            continue
        start,edges = WINDOWS[i]
        ev = {}
        for name in CONFIG_IDS:
            r = returns(run(schedules[name],start,i)[0])
            x = np.array([sharpe(r[l-start:h-start]) for l,h in zip(edges,edges[1:])])
            valid = np.isfinite(x).sum()
            ev[name] = dict(valid=valid,segments=x,median=np.nanmedian(x) if valid>=3 else np.nan,
                            vol=r[edges[0]-start:].std(ddof=1))
            if collect is not None:
                collect[(i,name)] = r[edges[0]-start:]
        families, best = sel.family_decisions(ev)
        if best:
            winner[i:j] = schedules[best][i:j]
        for f in families.values():
            combined[i:j] += f['alloc']*schedules[f['config']][i:j]
        picks.append(best or 'none')
    combined[np.abs(combined)<=1e-15] = 0.
    return combined,winner,';'.join(picks)


def simulator(m, capital=10000., **kw):
    data = inputs(m, kw.pop('vol_window',60), kw.pop('shrink',.2))
    params = dict(max_asset=.30,max_gross=1.,target_vol=.08,halt_dd=.04,cooldown_sessions=20,
                  trade_band=.02,buy_buffer=.02,reserve=-1.)
    params.update(kw)
    return lambda t,i=SCORE,j=END: batch(data,t,i,j,capital,*params.values())


def null_job(key):
    seed,k = key
    nt.BASE_SEED = seed
    m = nt.make_null_market(REAL,k)
    run = simulator(m)
    signal,_,picks = search(run,targets(m,StrategyBook(m)))
    return dict(seed=seed,run=k,winners=picks,**stats(run(signal)[0]))


def init():
    global REAL
    REAL = Market.load()


def compare_reference():
    init()
    book = StrategyBook(REAL)
    run = simulator(REAL)
    t,_,picks = search(run,targets(REAL,book))
    s = json.loads(Path('strategy-selections.json').read_text())
    ref,_ = sel.run_with_targets(REAL,lambda d:sel.composite_targets(book,s[sel.month_start_key(d)],d),SCORE,END)
    e,x,y = run(t)
    err = abs(ref.equity_with_initial().to_numpy()-e).max()
    print(stats(e),x,y,'max daily difference',err,flush=True)
    if err>1e-6:
        raise ValueError('main replay mismatch')
    return err


def null_suite():
    compare_reference()
    old = pd.read_csv('null-results.csv').set_index('run')
    rows = []
    with Pool(7,initializer=init) as pool:
        for seed in SEEDS:
            for row in pool.imap_unordered(null_job,[(seed,k) for k in range(100)]):
                rows.append(row)
                if seed==SEEDS[0]:
                    original = old.loc[row['run']]
                    if original.winners!=row['winners'] or abs(original.sharpe-row['sharpe'])>5.1e-6:
                        print('mismatch',row,original,flush=True)
                        raise ValueError('inherited null replay mismatch')
                if len(rows)%20==0:
                    pd.DataFrame(rows).sort_values(['seed','run']).to_csv(OUT/'null.csv',index=False)
                    print(len(rows),'of 600',flush=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    if sys.argv[1]=='null':
        null_suite()
    else:
        compare_reference()
