"""Full precision incremental tests, fixed V1 counterfactuals and attribution."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import task7_analysis as a
from market import Market, SCORE, DAYS, PX
from strategies import StrategyBook, MAIN
from v1_search import OUT, SEEDS, SPANS, WINDOWS, search, targets, simulator, stats
from v1_baselines import schedules


def statistics(curves):
    r = curves.pct_change().iloc[1:]
    null = pd.read_csv(OUT/'null.csv')
    controls = pd.read_csv(OUT/'controls.csv').set_index('seed')
    rows,abls = [],[]
    for seed in SEEDS:
        diff = r.main-r.bstar
        sub = null[null.seed==seed]
        if set(sub.run)!=set(range(100)) or len(sub)!=100 or not np.isfinite(sub.sharpe).all():
            raise ValueError('null samples')
        ge = int((sub.sharpe>=a.annualized_sharpe(r.main)).sum())
        row = dict(seed=seed,null_n=len(sub),null_ge=ge,null_p=(1+ge)/101,
                   control_p=controls.loc[seed,'p'],control_valid=controls.loc[seed,'valid'])
        for block in a.BLOCKS:
            sample = a.resampled_annual_mean(diff,block,seed=seed)
            row[f'lower_{block}'] = np.percentile(sample,5)
        tests = []
        for name in ['ablation_pool_equal','ablation_no_gate','ablation_equal_alloc']:
            delta = r.main-r[name]
            dist = a.resampled_annual_mean(delta,20,seed=seed)
            observed = delta.mean()*365
            p = (1+np.sum(dist-observed>=observed))/(len(dist)+1)
            tests.append(dict(seed=seed,name=name,mean_diff=observed,p=p,lower=np.percentile(dist,5),
                              **stats(curves[name].to_numpy())))
        adj = 0
        for k,t in enumerate(sorted(tests,key=lambda x:x['p'])):
            adj = max(adj,min(1.,(3-k)*t['p']))
            t['holm_p'] = adj
            t['pass_holm'] = adj<=.05 and t['lower']>0
            abls.append(t)
        row['holm_passes'] = sum(t['pass_holm'] for t in tests)
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/'seeds.csv',index=False)
    pd.DataFrame(abls).to_csv(OUT/'holm.csv',index=False)
    trials = r.drop(columns=['main','bstar'])
    trials.corr().to_csv(OUT/'trial-correlation.csv')
    result = a.dsr_stats(r.main,trials)
    (OUT/'dsr.json').write_text(json.dumps(result,indent=2))
    curves.to_csv(OUT/'trials.csv.gz',compression={'method':'gzip','mtime':0})


def counterfactuals(m,eq,t,run):
    x = eq.pct_change().dropna()
    groups = a.annual_groups(eq)
    groups.to_csv(OUT/'annual.csv',index=False)
    best = groups.loc[groups.group_return.idxmax()]
    months = eq.resample('ME').last().pct_change().dropna()
    rows = []
    for length in (1,3,12):
        if length==12:
            left = pd.Timestamp(best.start,tz='UTC')
            right = pd.Timestamp(best.end,tz='UTC')
        else:
            right = (1+months).rolling(length).apply(np.prod).idxmax()
            left = right+pd.Timedelta(days=1)-pd.DateOffset(months=length)
        mask = (x.index>=left)&(x.index<=right)
        masked = 10000*np.r_[1.,(1+x.mask(mask,0)).cumprod()]
        rows.append(dict(case=f'mask_{length}m',start=str(left.date()),end=str(right.date()),
                         retained_days=int((~mask).sum()),retained_sharpe=a.annualized_sharpe(x[~mask]),
                         **stats(masked)))
    other = StrategyBook(m,universe=[s for s in MAIN if s!='GLD'])
    ex,_,_ = search(run,targets(m,other))
    variants = {'no_GLD_retrain':ex,'no_GLD_fixed':t.copy(),'no_short':np.maximum(t,0),
                'no_ETF':t.copy(),'no_perps':t.copy()}
    variants['no_GLD_fixed'][:,m.ids.index('GLD')] = 0
    variants['no_ETF'][:,2:] = 0
    variants['no_perps'][:,:2] = 0
    for name,signal in variants.items():
        rows.append(dict(case=name,**stats(run(signal)[0])))
    pd.DataFrame(rows).to_csv(OUT/'counterfactuals.csv',index=False)


def states(m,eq):
    px = pd.DataFrame(m.bars[:,:,PX],index=DAYS,columns=m.ids).ffill()
    vol = px.SPY.pct_change().rolling(60).std().shift(1)*np.sqrt(365)
    strength = px.SPY.pct_change(60).abs().shift(1)
    r = eq.pct_change()
    rows = []
    for i,j in SPANS:
        if i<SCORE:
            continue
        begin = WINDOWS[i][0]
        vt,st = (a.iloc[begin:i].median() for a in (vol,strength))
        for d in range(i,j):
            rows.append(dict(date=str(DAYS[d].date()),vol=vol.iloc[d],strength=strength.iloc[d],
                             vol_cut=vt,strength_cut=st,high_vol=vol.iloc[d]>=vt,
                             directional=strength.iloc[d]>=st,net=r.iloc[d-SCORE+1]))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/'state-daily.csv',index=False)
    df.groupby(['high_vol','directional']).net.agg(['size','mean','sum','std']).to_csv(OUT/'states.csv')
    # Descriptive ex-post beta attribution only.
    factors = px[['SPY','BTCUSDT','IEF']].pct_change().loc[eq.index[1:]]
    design = np.column_stack([np.ones(len(factors)),factors])
    y = r.dropna().to_numpy()
    beta = np.linalg.lstsq(design,y,rcond=None)[0]
    res = y-design@beta
    pd.DataFrame([dict(intercept_daily=beta[0],spy=beta[1],btc=beta[2],ief=beta[3],
                       r2=1-res.var()/y.var())]).to_csv(OUT/'betas.csv',index=False)


def main():
    m = Market.load()
    run = simulator(m)
    pool,other = schedules(m)
    t,winner,_ = search(run,pool)
    other['train_winner'] = winner
    other.pop('no_trade')
    s = json.loads(Path('strategy-selections.json').read_text())
    curves = pd.read_csv(OUT/'equity.csv',index_col=0,parse_dates=True)
    np.testing.assert_allclose(curves.main,run(t)[0],rtol=0,atol=1e-6)
    for name,signal in {**pool,**other}.items():
        curves[name] = run(signal)[0]
    curves['ablation_pool_equal'] = run(sum(pool.values())/len(pool))[0]
    for mode in ('equal_alloc','no_gate'):
        fn = a.selection_target_fn(StrategyBook(m),a.derived_selection(s,mode))
        curves['ablation_'+mode] = a.run_curve(m,fn)
    statistics(curves)
    counterfactuals(m,curves.main,t,run)
    states(m,curves.main)


if __name__=='__main__':
    main()
