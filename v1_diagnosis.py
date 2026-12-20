"""Post-run attribution. These outputs cannot change V1 positions."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import task7_analysis as a
from market import Market, DAYS, SCORE, CLOSE
from strategies import StrategyBook
import selection as sel


def main():
    out = Path('diagnosis')
    out.mkdir(exist_ok=True)
    m = Market.load()
    book = StrategyBook(m)
    selected = json.loads(Path('strategy-selections.json').read_text())
    eq = pd.read_csv('v1/trials.csv.gz',index_col=0,parse_dates=True)
    monthly = eq[['main','bstar','risk_parity','ablation_equal_alloc']].resample('ME').last().pct_change().iloc[1:]
    monthly.to_csv(out/'monthly.csv')
    diff = eq.main.pct_change().iloc[1:]-eq.bstar.pct_change().iloc[1:]
    pd.DataFrame([dict(group=str(i),annual_mean=part.mean()*365,
                       realized_vol=part.std()*np.sqrt(365),worst=part.min(),best=part.max())
                  for i,part in diff.groupby([(d.year+(d.month==12)) for d in diff.index])]).to_csv(
                      out/'relative.csv',index=False)
    rows,weight = [],[]
    for mode,s in [('main',selected),('equal',a.derived_selection(selected,'equal_alloc'))]:
        for d in range(SCORE,len(DAYS)):
            key = sel.month_start_key(d)
            for family in 'TRXC':
                alloc = s[key]['allocations'].get(family,0.)
                sig = book.targets(s[key]['families'][family]['config'],d) if alloc else {}
                weight.append(dict(mode=mode,date=str(DAYS[d].date()),family=family,budget=alloc,
                                   active=bool(sig),raw_gross=alloc*sum(map(abs,sig.values()))))
        def observe(d,p):
            nav = p.statement(d)['equity']
            gross = p.etf.statement()['holdings']+p.perp.gross_notional()*m.fx[d]
            rows.append(dict(mode=mode,date=str(DAYS[d].date()),nav=nav,exposure=gross/nav))
        result,_ = sel.run_with_targets(m,a.selection_target_fn(book,s),SCORE,len(DAYS),observer=observe)
        col = 'main' if mode=='main' else 'ablation_equal_alloc'
        np.testing.assert_allclose(result.equity_with_initial(),eq[col],rtol=0,atol=1e-6)
    df = pd.DataFrame(rows)
    df.to_csv(out/'exposure.csv',index=False)
    pd.DataFrame(weight).groupby(['mode','family'])[['budget','active','raw_gross']].mean().to_csv(out/'allocation.csv')
    print(df.groupby('mode').exposure.mean())
    marks = pd.DataFrame(m.bars[:,2:,CLOSE]).ffill().fillna(0.).to_numpy()
    drift,reason = [],[]
    for scenario in ['K0','3K0','10K0','delay','friction2','migration','income_stress','slippage15']:
        path = Path('v1')/scenario
        for line in (path/'closing.jsonl').read_text().splitlines():
            r = json.loads(line)
            d = r['day']
            values = np.r_[np.abs(r['qty'])*m.marks[d,95]*m.fx[d],marks[d]*r['shares']]
            i = int(values.argmax())
            if values[i]/r['equity']>.300000001:
                drift.append(dict(case=scenario,date=r['date'],symbol=m.ids[i],exposure=values[i]/r['equity']))
        orders = pd.read_json(path/'orders.jsonl',lines=True)
        for (b,status,why),n in orders.groupby(['book','status','reason']).size().items():
            reason.append(dict(case=scenario,book=b,status=status,reason=why,n=n))
    pd.DataFrame(drift).to_csv(out/'drift.csv',index=False)
    pd.DataFrame(reason).to_csv(out/'orders.csv',index=False)
    # Additional check on concentration with both exclusions applied.
    ex = pd.read_csv('v1/counterfactuals.csv').set_index('case')
    best = ex.loc['mask_12m']
    from v1_search import search, targets, simulator, stats
    from strategies import MAIN
    run = simulator(m)
    t,_,_ = search(run,targets(m,StrategyBook(m,universe=[s for s in MAIN if s!='GLD'])))
    x = pd.Series(run(t)[0],index=eq.index).pct_change().dropna()
    x.loc[best.start:best.end] = 0.
    pd.DataFrame([stats(10000*np.r_[1.,(1+x).cumprod()])]).to_csv(out/'joint-exclusion.csv',index=False)


if __name__=='__main__':
    main()
