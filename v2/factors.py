"""Fixed diagnostic family, 20-day purge, annual circular blocks, no portfolio selection."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from factors import labels,HORIZONS
from market import DAYS, SCORE, PRIMARY, TRAIN
from v1_search import END,stats
from v2.data import clock_inputs,load
from v2.library import library
from v2.selection import states
from v2.kernel import simulator

DRAWS = 20000


def standardized(x,axis):
    valid = np.isfinite(x)
    count = valid.sum(axis=axis,keepdims=True)
    mean = np.nansum(x,axis=axis,keepdims=True)/np.maximum(count,1)
    z = x-mean
    std = np.sqrt(np.nansum(z*z,axis=axis,keepdims=True)/np.maximum(count,1))
    return np.divide(z,std,out=np.full(x.shape,np.nan),where=(std>0)&(count>=(4 if axis==1 else 10)))


def contributions(x,y,axis,rank=True):
    common = np.isfinite(x)&np.isfinite(y)
    def z(v):
        a = np.where(common,v,np.nan)
        return standardized(rankdata(a,axis=axis,nan_policy='omit') if rank else a,axis)
    prod = z(x)*z(y)
    n = np.isfinite(prod).sum(axis=1)
    return np.divide(np.nansum(prod,axis=1),n,out=np.full(len(n),np.nan),where=n>0),prod


def daily_schedule(signal,market,mode,h,m):
    if mode=='XS':
        w = (signal.rank(axis=1,ascending=False,method='first')<=2).astype(float)*.5
    else:
        ref = signal.shift(1).rolling(120,min_periods=100)
        w = (signal>ref.quantile(.8)).astype(float)
        if market=='perp':
            w -= (signal<ref.quantile(.2)).astype(float)
            w *= .1
        else:
            w /= len(w.columns)
    w = w.loc[w.index>=DAYS[SCORE]].iloc[::h].copy()
    w.index = w.index.normalize()
    schedule = w.reindex(DAYS,method='ffill').fillna(0).reindex(columns=m.ids,fill_value=0.)
    return np.ascontiguousarray(schedule.to_numpy())


def holm(p):
    order = np.argsort(p)
    out = np.empty(len(p))
    out[order] = np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return out


def bootstrap(scores):
    # Multiplicity weights give the same paired day indices for every factor.
    rng = np.random.default_rng(20260917)
    after = DAYS[SCORE:]
    weights = np.zeros((DRAWS,len(after)),np.float32)
    for year in (2024,2025,2026):
        idx = np.flatnonzero((after.year+(after.month==12))==year)
        size = len(idx)
        offsets = rng.integers(size,size=(DRAWS,(size+19)//20))
        draw = ((offsets[:,:,None]+np.arange(20))%size).reshape(DRAWS,-1)[:,:size]
        np.add.at(weights,(np.arange(DRAWS)[:,None],idx[draw]),1.)
    results = []
    for left in range(0,len(scores),48):
        block = np.array(scores[left:left+48]).T
        obs = np.nanmean(block,axis=0)
        numer = weights@np.nan_to_num(block).astype('f')
        denom = weights@np.isfinite(block).astype('f')
        if np.any(denom==0):
            raise ValueError('unidentified bootstrap')
        sample = numer/denom
        p = (1+(sample-obs>=obs).sum(axis=0))/(DRAWS+1)
        q = np.percentile(sample,[5,95],axis=0)
        results.extend(zip(q[0],q[1],p))
    return np.asarray(results)


def main(out):
    m = load().subset(PRIMARY)
    run,free,stress = simulator(m),simulator(m,cost=0.),simulator(m,cost=2.)
    state = states(m)
    summary,paths,details,phases,metadata = [],[],[],[],[]
    for market,(bars,avail,prices,execution,known) in clock_inputs(m).items():
        sig,info = library(bars,market,avail)
        metadata.append(info)
        # Initial fit only. Correlation diagnostics cannot remove trials.
        matrix = []
        for symbol in prices.columns:
            data = pd.DataFrame({k:v[symbol] for k,v in sig.items()})
            matrix.append(data.loc[data.index<DAYS[SCORE]].corr(method='spearman',min_periods=30).abs())
        pd.concat(matrix).groupby(level=0).median().to_csv(out/f'redundancy-{market}.csv')
        for h in HORIZONS:
            lab = labels(prices,execution,known,h,pd.Timestamp('2026-12-01',tz='UTC'))
            for name,values in sig.items():
                meta = info.loc[name]
                y = lab[meta.target].loc['2023-12':]
                rows = DAYS.get_indexer(y.index.normalize())
                a,b = values.loc[y.index].to_numpy(),y.to_numpy()
                axis = int(meta['mode']=='XS')
                scores,prod = contributions(a,b,axis)
                daily = np.full(END-SCORE,np.nan)
                daily[rows-SCORE] = scores
                paths.append(daily)
                dates = DAYS[rows]
                groups = dates.year+(dates.month==12)
                bucket = state[rows]@np.array([2,1])
                key = (market,name,h)
                pearson = contributions(a,b,axis,False)[0]
                rec = dict(market=market,factor=name,horizon=h,target=meta.target,mode=meta['mode'],
                           n=int(np.isfinite(scores).sum()),rank_ic=np.nanmean(scores),ic=np.nanmean(pearson))
                monthly = pd.Series(scores,index=dates).resample('ME').mean()
                rec.update(icir=monthly.mean()/monthly.std() if monthly.std()>0 else np.nan,
                           positive_months=int((monthly>0).sum()))
                for label,g in [('year',groups),('state',bucket)]:
                    for v in np.unique(g):
                        sub = g==v
                        details.append([*key,label,v,int(sub.sum()),np.nanmean(scores[sub])])
                for j,s in enumerate(prices.columns):
                    details.append([*key,'asset',s,int(np.isfinite(prod[:,j]).sum()),np.nanmean(prod[:,j])])
                phase_ic = []
                for offset in range(h):
                    z,_ = contributions(a[offset::h],b[offset::h],axis)
                    avg = np.nanmean(z) if np.isfinite(z).any() else np.nan
                    phase_ic.append(avg)
                    phases.append([*key,offset,int(np.isfinite(z).sum()),avg])
                rec['positive_phases'] = int(sum(v>0 for v in phase_ic))
                # Outcome means by within-asset (TS) or within-date (XS) rank quintile.
                valid = np.isfinite(a)&np.isfinite(b)
                rank = rankdata(np.where(valid,a,np.nan),axis=axis,nan_policy='omit')
                qt = np.ceil(rank/np.maximum(1,valid.sum(axis=axis,keepdims=True))*5)
                for j in range(1,6):
                    rec['q'+str(j)] = np.mean(b[qt==j]) if np.any(qt==j) else np.nan
                if meta.target=='return':
                    t = daily_schedule(values,market,meta['mode'],h,m)
                    trace = np.zeros((END-SCORE,4*len(m.ids)+6))
                    e,turn,exp = run(t,trace=trace)
                    rec.update(stats(e),turnover=turn,exposure=exp,funding_usdt=trace[:,-2].sum(),
                               low_cost_cagr=stats(free(t)[0])['cagr'],stress_cagr=stats(stress(t)[0])['cagr'])
                summary.append(rec)
            print(market,h,len(summary),flush=True)
    catalogue = pd.concat(metadata)
    catalogue = catalogue[~catalogue.index.duplicated()].sort_index()
    if len(catalogue)!=104 or len(summary)!=712:
        raise ValueError((len(catalogue),len(summary)))
    catalogue.to_csv(out/'catalogue.csv')
    frame = pd.DataFrame(summary)
    frame[['lower','upper','p']] = bootstrap(paths)
    frame['holm'] = holm(frame.p.to_numpy())
    frame['positive_evidence'] = (frame.holm<=.05)&(frame.lower>0)
    frame['needs_increment_test'] = frame.positive_evidence&(frame.cagr>0)&(frame.stress_cagr>0)
    frame['disposition'] = np.select([~frame.positive_evidence,frame.target=='risk',~frame.needs_increment_test],
                                    ['insufficient_predictive_evidence','risk_only','cost_failure'],
                                    'requires_separate_increment_trial')
    frame.to_csv(out/'diagnostics.csv',index=False)
    columns = ['market','factor','horizon']
    pd.DataFrame(details,columns=columns+['dimension','key','n','rank_product']).to_csv(out/'groups.csv',index=False)
    pd.DataFrame(phases,columns=columns+['phase','n','rank_ic']).to_csv(out/'phases.csv',index=False)
    print(frame.groupby(['target','disposition']).size(),flush=True)
