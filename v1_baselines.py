"""Paired scenario-specific B*, including the same-budget winner and continuous holdings."""
import numpy as np
import pandas as pd
import baselines as b
from market import DAYS, Market, SCORE
from strategies import StrategyBook, MAIN
from stress import build_jobs
from v1_search import OUT, END, FIRST, SPANS, WINDOWS, stats, sharpe, search, simulator, targets, returns


def schedules(m):
    book = StrategyBook(m)
    pool = targets(m,book)
    other = {}
    for name in b.BASELINE_ORDER:
        a = np.zeros_like(pool['T01'])
        if name=='no_trade' or name=='train_winner':
            other[name] = a
            continue
        fn = {'risk_parity': b.risk_parity_targets(m), 'buy_hold': b.buy_hold_targets()}.get(
            name,lambda d: book.targets(name,d))
        for d in range(WINDOWS[SCORE][0],END):
            for symbol,value in fn(d).items():
                a[d,m.ids.index(symbol)] = value
        other[name] = a
    return pool,other


def scenario(m,pool,other,label,kw,collect=None):
    capital = kw.get('capital',10000.)
    run = simulator(m,capital,**kw.get('overlay_kwargs',{}))
    main,winner,_ = search(run,pool,FIRST,collect)
    signals = {**other,'train_winner':winner}
    switched = np.zeros_like(main)
    rows = []
    for i,j in SPANS:
        if i<SCORE:
            continue
        begin,edges = WINDOWS[i]
        split = edges[2]
        scores = {}
        for name,t in signals.items():
            if name=='no_trade':
                scores[name] = 0.
            else:
                e = run(t,begin,i)[0]
                scores[name] = sharpe(returns(e)[split-begin:])
        best,_ = b.choose_baseline(scores)
        switched[i:j] = signals[best][i:j]
        rows.append(dict(label=label,month=str(DAYS[i].date())[:7],chosen=best,**scores))
    eq = run(main)[0]
    beq = run(switched)[0]
    s = stats(eq)
    bs = stats(beq)['sharpe']
    delta = s['sharpe']-bs
    return dict(label=label,**s,bstar=bs,delta=delta,positive=eq[-1]>capital and delta>0),rows,eq,beq,main


def main():
    m = Market.load()
    pool,other = schedules(m)
    old = pd.read_csv('stress-results.csv').set_index('label')
    jobs = [dict(kind='reference',label='K0',kwargs={})]
    jobs.extend(x for x in build_jobs() if x['kind'] in ('param','capacity'))
    for key,value in [('vol_window',59),('vol_window',61),('cooldown_sessions',19),('cooldown_sessions',21)]:
        jobs.append(dict(kind='adjacent',label=f'{key}={value}',kwargs=dict(overlay_kwargs={key:value})))
    table,records = [],[]
    for job in jobs:
        label = job['label']
        collect = {} if label=='K0' else None
        r,rows,e,be,t = scenario(m,pool,other,label,job['kwargs'],collect)
        if label=='K0':
            saved = pd.read_csv('bstar-monthly.csv')
            if [x['chosen'] for x in rows]!=list(saved.chosen):
                raise ValueError('baseline selection mismatch')
            pd.DataFrame({'main':e,'bstar':be},index=DAYS[SCORE-1:]).to_csv(OUT/'equity.csv')
            validation = []
            for i in sorted({k[0] for k in collect if k[0]>=SCORE}):
                df = pd.DataFrame({name:x for (d,name),x in collect.items() if i==d},
                                  index=DAYS[WINDOWS[i][1][0]:i])
                df.insert(0,'scoring_month',str(DAYS[i].date())[:7])
                validation.append(df)
            pd.concat(validation).to_csv(OUT/'validation.csv.gz',compression={'method':'gzip','mtime':0})
        elif label in old.index:
            np.testing.assert_allclose([r[k] for k in ('sharpe','cagr','mdd')],
                                       old.loc[label,['sharpe','cagr','mdd']].to_numpy(float),
                                       rtol=5.1e-6,atol=1e-10,err_msg=label)
        r['kind'] = job['kind']
        r['registered_limits'] = label not in ('max_asset=0.36','max_gross=1.2')
        r['adjacent_rule'] = label not in ('vol_window=48','vol_window=72','cooldown_sessions=16','cooldown_sessions=24')
        table.append(r)
        records.extend(rows)
        print(label,r['delta'],flush=True)
    main_pool = m.subset(MAIN)
    r,rows,_,_,_ = scenario(main_pool,*schedules(main_pool),'main_pool_only',{})
    table.append(dict(r,kind='isolation'))
    records.extend(rows)
    pd.DataFrame(table).to_csv(OUT/'paired.csv',index=False)
    pd.DataFrame(records).to_csv(OUT/'bstar-monthly.csv',index=False)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    main()
