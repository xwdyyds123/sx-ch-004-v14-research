"""V2 frozen comparison: four production families, four research-only families."""
import numpy as np
import pandas as pd
from baselines import equal_risk_weights, shrunk_covariance, choose_baseline
from market import DAYS, SCORE, PX, SESSION, CLOSE, HIGH, LOW
from strategies import StrategyBook, CONFIG_IDS, FAMILY_CONFIGS
from v1_search import SPANS, WINDOWS, FIRST, END, targets, sharpe, returns
from v1_baselines import schedules
from v2.kernel import simulator

PRIMARY = 'A_state'
EXTRA = dict(B=(20,55,100),F=(3,7,14),P=(5,10,20),D=(20,60,120))
EXTENDED = {**FAMILY_CONFIGS,**{k:[f'{k}{j:02d}' for j in (1,2,3)] for k in EXTRA}}


def research_targets(m):
    # These are mechanism probes. No claim of replicating a published strategy.
    etf = pd.DataFrame(m.bars[:,2:,PX]).ffill()
    px = pd.DataFrame(m.bars[:,:,PX]).ffill()
    fund = pd.DataFrame(m.funding[:,[0,32,64],:].sum(axis=1))
    plans = {}
    for family,params in EXTRA.items():
        for j,n in enumerate(params,1):
            a = np.zeros(px.shape)
            if family=='B':
                last = px.shift()
                upper = px.shift(2).rolling(n).max()
                lower = px.shift(2).rolling(n).min()
                side = (last>upper).astype(float).mask(last<lower,-1.)
                side.iloc[:,2:] = side.iloc[:,2:].clip(lower=0)
                a[:] = side/px.shape[1]
            elif family=='F':
                a[:,:2] = -np.sign(fund.rolling(n).mean().shift().fillna(0))*.1
            else:
                score = (etf.pct_change(n) if family=='P' else etf.pct_change().rolling(n).std()).shift()
                rank = score.rank(axis=1,method='first')
                chosen = rank<=2
                if family=='P':
                    chosen &= score.lt(score.mean(axis=1),axis=0)
                a[:,2:] = chosen.to_numpy()*.5
            plans[f'{family}{j:02d}'] = a
    return plans


def states(m):
    px = pd.DataFrame(m.bars[:,:,PX],columns=m.ids).ffill()
    price = px.SPY if 'SPY' in px else (1+px.iloc[:,2:].pct_change().mean(axis=1)).cumprod()
    vol = price.pct_change().rolling(60).std().shift()
    strength = price.pct_change(60).abs().shift()
    result = np.zeros((END,2),bool)
    for i,j in SPANS:
        if i<FIRST:
            continue
        begin = WINDOWS[i][0]
        for k,v in enumerate((vol,strength)):
            result[i:j,k] = v.iloc[i:j]>=v.iloc[begin:i].median()
    return result


def confirmation(m):
    out = np.zeros((END,len(m.ids)))
    for i in range(len(m.ids)):
        px = pd.Series(m.bars[:,i,PX]).dropna()
        x = (px.rolling(20).mean()-px)/px.rolling(20).std()
        out[:,i] = x.reindex(range(END)).ffill().shift().fillna(0)
    return out


def state_adjust(signal,family,state):
    a = signal.copy()
    high,directional = state.T
    if family=='R':
        a[directional] *= .5
    if family in 'TX':
        a[~directional] *= .5
    a[high] *= .75
    return a


def cap(w):
    w = w/w.sum()
    limit = max(.4,1/len(w))
    for _ in w:
        over = w>limit
        if not over.any():
            break
        remain = 1-limit*over.sum()
        w[over] = limit
        under = w<limit
        if under.any():
            w[under] *= (remain-limit*((~over)&(~under)).sum())/w[under].sum()
    return w/w.sum()


def allocations(r,exp):
    n = len(r)
    equal = np.ones(n)/n
    sd = r.std(axis=1,ddof=1)
    inv = 1/np.maximum(sd,1e-10)
    active = np.array([x[y>1e-12].std(ddof=1) if (y>1e-12).sum()>=30 else sigma
                       for x,y,sigma in zip(r,exp,sd)])
    active = 1/np.where(active>1e-10,active,sd)
    cov = shrunk_covariance(r)
    parity = equal_risk_weights(cov) if n>=3 else None
    corr = np.atleast_2d(np.corrcoef(r))
    penalized = inv/(1+np.maximum(corr-np.eye(n),0.).sum(axis=1))
    return dict(A=equal,B=inv/inv.sum(),C=active/active.sum(),
                D=cap(parity) if parity is not None else equal,E=penalized/penalized.sum())


def pick(run,pool,i,extended,detail,require_positive=True):
    begin,edges = WINDOWS[i]
    r,exp,eligible = {},{},{}
    trace = np.zeros((i-begin,4*pool['T01'].shape[1]+6))
    for name in (EXTENDED_IDS if extended else CONFIG_IDS):
        y = returns(run(pool[name],begin,i,trace)[0])
        scores = np.array([sharpe(y[a-begin:b-begin]) for a,b in zip(edges,edges[1:])])
        valid = np.isfinite(scores).sum()
        score = np.nanmedian(scores) if valid>=3 else np.nan
        r[name] = y[edges[0]-begin:]
        exp[name] = trace[edges[0]-begin:,-1].copy()
        if np.isfinite(score) and (score>0 or not require_positive) and r[name].std()>0:
            eligible[name] = score
        if detail is not None:
            detail.append([str(DAYS[i].date()),name,*scores,score])
    def winner(ids):
        candidates = [x for x in ids if x in eligible]
        return min(candidates,key=lambda x:(-eligible[x],x),default=None)
    chosen = {f:winner(ids) for f,ids in (EXTENDED if extended else FAMILY_CONFIGS).items()}
    return {f:x for f,x in chosen.items() if x},winner(CONFIG_IDS),r,exp


EXTENDED_IDS = tuple(x for ids in EXTENDED.values() for x in ids)


def select(m,run,pool,first=SCORE,full=False,detail=None,validation=None,extra=False):
    state = states(m)
    empty = np.zeros_like(pool['T01'])
    variants = [PRIMARY,'winner']
    if full:
        variants += [k+s for k in 'ABCDE' for s in ('','_state','_matched') if k+s!=PRIMARY]
        variants += ['R','R_confirm','main_confirm','no_selection','expanded']
        confirm = confirmation(m)
    signals = {k:empty.copy() for k in variants}
    selections = []
    for i,j in SPANS:
        if i<first:
            continue
        chosen,winner,r,exp = pick(run,pool,i,extra,detail)
        core = {f:x for f,x in chosen.items() if f in FAMILY_CONFIGS}
        if validation is not None and i>=SCORE:
            frame = pd.DataFrame(r,index=DAYS[WINDOWS[i][1][0]:i])
            frame.insert(0,'month',str(DAYS[i].date()))
            validation.append(frame)
        selections.append(dict(month=str(DAYS[i].date()),winner=winner,**chosen))
        if winner:
            signals['winner'][i:j] = pool[winner][i:j]
        if full:
            for f,ids in FAMILY_CONFIGS.items():
                raw = sum(pool[cid][i:j] for cid in ids)/len(ids)
                signals['no_selection'][i:j] += state_adjust(raw,f,state[i:j])/4
            for f,cid in chosen.items():
                signals['expanded'][i:j] += state_adjust(pool[cid][i:j],f,state[i:j])/len(chosen)
        if not core:
            continue
        if full:
            rr = np.array([r[x] for x in core.values()])
            xx = np.array([exp[x] for x in core.values()])
            w = allocations(rr,xx)
            budget = {k:float(v@xx.mean(axis=1)) for k,v in w.items()}
            floor = min(budget.values())
        for idx,(f,cid) in enumerate(core.items()):
            raw = pool[cid][i:j]
            adjusted = state_adjust(raw,f,state[i:j])
            signals[PRIMARY][i:j] += adjusted/len(core)
            if not full:
                continue
            if f=='R':
                mask = raw*confirm[i:j]>0
                signals['R'][i:j] = raw
                signals['R_confirm'][i:j] = raw*mask
                adjusted_r = adjusted*mask
            else:
                adjusted_r = adjusted
            signals['main_confirm'][i:j] += adjusted_r/len(core)
            for k,v in w.items():
                signals[k][i:j] += v[idx]*raw
                if k!='A':
                    signals[k+'_state'][i:j] += v[idx]*adjusted
                signals[k+'_matched'][i:j] += v[idx]*raw*floor/max(budget[k],1e-12)
                selections[-1][k+'_'+f] = v[idx]
    return signals,selections


def bstar(run,other,winner):
    switched = np.zeros_like(winner)
    table = []
    for i,j in SPANS:
        if i<SCORE:
            continue
        begin,edges = WINDOWS[i]
        base = {**other,'train_winner':winner}
        values = {}
        for name,t in base.items():
            values[name] = 0. if name=='no_trade' else sharpe(returns(run(t,begin,i)[0])[edges[2]-begin:])
        best,_ = choose_baseline(values)
        switched[i:j] = base[best][i:j]
        table.append(dict(month=str(DAYS[i].date()),chosen=best,**values))
    return switched,table


def scenario(m,run,full=False,delay=False):
    pool,base = schedules(m)
    if full:
        pool.update(research_targets(m))
    if delay:
        for a in [*pool.values(),*base.values()]:
            a[1:] = a[:-1].copy()
            a[0] = 0
    detail,validation = [],[]
    sig,picks = select(m,run,pool,FIRST,full,detail if full else None,validation if full else None,full)
    sig['bstar'],bs = bstar(run,base,sig['winner'])
    return sig,picks,bs,detail,validation,pool,base
