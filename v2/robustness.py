"""Prespecified V2 stresses and post-screen checks. Never promote a result to primary."""
import numpy as np
import pandas as pd
from factors import labels,calculate
from market import SCORE, PRIMARY as ASSETS, DAYS, MIGRATE
from strategies import StrategyBook
from stress import MIGRATION_UNIVERSE
from v1_search import SPANS,WINDOWS,FIRST,SEEDS,END,targets,stats
from v1_baselines import schedules
from v2.data import load,clock_inputs
from v2.factors import contributions,daily_schedule
from v2.kernel import simulator
from v2.selection import PRIMARY,select,bstar,states,state_adjust
from v2.study import GZ,trace_frame
from v2.audit import reconcile
from task7_analysis import resampled_annual_mean


def precision(daily,seed):
    # Equivalent block sums to the annual circular paired bootstrap, without a giant index matrix.
    rng = np.random.default_rng(seed)
    after = DAYS[SCORE:]
    sums = np.zeros(200000)
    counts = np.zeros_like(sums)
    for year in (2024,2025,2026):
        data = daily[(after.year+(after.month==12))==year]
        size = len(data)
        starts = rng.integers(size,size=(len(sums),(size+19)//20))
        for v,out in [(np.nan_to_num(data),sums),(np.isfinite(data),counts)]:
            cs = np.r_[0,np.cumsum(np.r_[v,v[:20]])]
            for j,col in enumerate(starts.T):
                n = min(20,size-j*20)
                out += cs[col+n]-cs[col]
    obs = np.nanmean(daily)
    dist = sums/counts
    hits = int((dist>=2*obs).sum())
    return dict(seed=seed,observed=obs,draws=len(dist),hits=hits,p=(hits+1)/(len(dist)+1),
                bonferroni=min(1.,712*(hits+1)/(len(dist)+1)),lower=np.percentile(dist,5))


def probe(m):
    bars,avail,price,execution,known = clock_inputs(m)['etf']
    x = calculate(bars,'etf',avail)['X01']
    y = labels(price,execution,known,1,pd.Timestamp('2026-12-01',tz='UTC'))['return'].loc['2023-12':]
    path = np.full(END-SCORE,np.nan)
    path[DAYS.get_indexer(y.index.normalize())-SCORE] = contributions(x.loc[y.index].to_numpy(),y.to_numpy(),1)[0]
    return x,path


def parameters():
    for name,value in dict(max_asset=.28,max_gross=1.,target_vol=.08,halt_dd=.04,
                           trade_band=.02,buy_buffer=.02,reserve=1000.,shrink=.2).items():
        for factor in (.8,1.2):
            if name in ('max_asset','max_gross') and factor>1:
                continue
            yield name,round(value*factor,8)
    for name,value in [('cooldown',20),('vol_window',60)]:
        yield name,value-1
        yield name,value+1


def main(out):
    all_data = load()
    m = all_data.subset(ASSETS)
    run = simulator(m)
    pool,base = schedules(m)
    results,attr,curves,baselines = [],[],{},[]
    x,score = probe(m)
    signal = daily_schedule(x,'etf','XS',1,m)
    pd.DataFrame([precision(score,s) for s in SEEDS]).to_csv(out/'X01-precision.csv',index=False)

    def record(name,t,engine=run,market=m,capital=10000.,cost=1.,start=SCORE,kind='diagnostic'):
        df,row = trace_frame(market,engine,t,start)
        details,pnl = reconcile(market,df,capital,cost)
        df.to_csv(out/(name+'.csv.gz'),compression=GZ)
        attr.append(dict(name=name,**pnl))
        results.append(dict(name=name,kind=kind,**row,**details))
        if start==SCORE:
            curves[name] = np.r_[capital,df.nav.to_numpy()]
        print(name,round(row['sharpe'],4),round(row['cagr'],5),flush=True)
        return results[-1]

    sig,picks = select(m,run,pool,FIRST,full=True)
    t = sig[PRIMARY]
    record(PRIMARY,t)
    for name in ('A','B','C','D','E','R','R_confirm','main_confirm','no_selection','B_state','expanded'):
        record(name,sig[name])
    record('bstar',bstar(run,base,sig['winner'])[0])
    record('X01_daily',signal)
    record('X04_monthly',pool['X04'])
    state = states(m)
    parts = {f:np.zeros_like(t) for f in 'TRXC'}
    monthly = np.zeros_like(t)
    replacement = t.copy()
    by_month = {p['month']:p for p in picks}
    for i,j in SPANS:
        if i<SCORE:
            continue
        p = by_month[str(DAYS[i].date())]
        enabled = [f for f in 'TRXC' if f in p]
        for f in enabled:
            raw = pool[p[f]][i:j]
            part = state_adjust(raw,f,state[i:j])/len(enabled)
            parts[f][i:j] = part
            if f=='X':
                monthly[i:j] = raw
                replacement[i:j] += state_adjust(signal[i:j],f,state[i:j])/len(enabled)-part
    record('X_winner',monthly)
    record('X01_replace',replacement)
    for f in parts:
        residual = t-parts[f]
        residual[np.abs(residual)<1e-14] = 0.
        record('without_'+f,residual,kind='family')
    for s in m.ids:
        names = [k for k in m.ids if k!=s]
        market = m if s in m.ids[:2] else m.subset(names)
        engine = simulator(market)
        p = targets(market,StrategyBook(market,universe=names))
        minus,_ = select(market,engine,p)
        record('without_'+s,minus[PRIMARY],engine,market,kind='asset')
        if s in m.ids[2:]:
            record('X01_without_'+s,daily_schedule(x.drop(columns=s),'etf','XS',1,market),
                   engine,market,kind='X01_asset')
    migration = all_data.subset([*m.ids[:2],*MIGRATION_UNIVERSE])
    engine = simulator(migration)
    mig_pool = targets(migration,StrategyBook(migration,universe=MIGRATION_UNIVERSE))
    mig,_ = select(migration,engine,mig_pool,MIGRATE)
    record('migration',mig[PRIMARY],engine,migration,start=MIGRATE,kind='transfer')

    def stress(name,kind,**kw):
        engine = simulator(m,**kw)
        s,_ = select(m,engine,pool,FIRST,full=name=='cost2')
        ref,bs = bstar(engine,base,s['winner'])
        baselines.extend(dict(scenario=name,**row) for row in bs)
        a = stats(engine(s[PRIMARY])[0])
        b = stats(engine(ref)[0])
        if kind=='parameter':
            row = dict(name=name,kind=kind,**a)
            results.append(row)
        else:
            row = record(name,s[PRIMARY],engine,capital=kw.get('capital',10000.),
                         cost=kw.get('cost',1.),kind=kind)
        row.update(bstar=b['sharpe'],delta=a['sharpe']-b['sharpe'])
        if name=='cost2':
            for label,plan in [('X01_cost2',signal),('R_confirm_cost2',s['R_confirm']),
                               ('main_confirm_cost2',s['main_confirm'])]:
                record(label,plan,engine,cost=2.)
    stress('cost2','stress',cost=2.)
    stress('3K0','capacity',capital=30000.)
    stress('10K0','capacity',capital=100000.)
    # Shift the complete decision by one day, including the month switch.
    delayed = np.zeros_like(t)
    delayed[SCORE+1:] = t[SCORE:-1]
    record('delay',delayed,kind='stress')
    for k,v in parameters():
        stress(k+'='+str(v),'parameter',**{k:v})
    frame = pd.DataFrame(curves,index=DAYS[SCORE-1:])
    frame.to_csv(out/'curves.csv.gz',compression=GZ)
    pd.DataFrame(results).to_csv(out/'scenarios.csv',index=False)
    pd.DataFrame(attr).to_csv(out/'asset-pnl.csv',index=False)
    pd.DataFrame(baselines).to_csv(out/'stress-bstar.csv',index=False)
    r = frame.pct_change().iloc[1:]
    compare = []
    for lhs,rhs in [('X01_daily','X04_monthly'),('X01_daily','X_winner'),('X01_replace',PRIMARY)]:
        diff = r[lhs]-r[rhs]
        for seed in SEEDS:
            dist = resampled_annual_mean(diff,20,seed=seed)
            compare.append(dict(lhs=lhs,rhs=rhs,seed=seed,observed=diff.mean()*365,lower=np.percentile(dist,5)))
    pd.DataFrame(compare).to_csv(out/'X01-increment.csv',index=False)
    mask_rows = []
    for key in (PRIMARY,'X01_daily'):
        monthly = frame[key].resample('ME').last().pct_change().dropna()
        for n in (1,3,12):
            growth = (1+monthly).rolling(n).apply(np.prod)
            if n==12:
                growth = growth.iloc[11::12]
            right = growth.idxmax()
            left = right+pd.Timedelta(days=1)-pd.DateOffset(months=n)
            path = r[key].copy()
            path.loc[left:right] = 0
            mask_rows.append(dict(name=key,months=n,start=left,end=right,**stats(10000*np.r_[1.,(1+path).cumprod()])))
    pd.DataFrame(mask_rows).to_csv(out/'masked.csv',index=False)
