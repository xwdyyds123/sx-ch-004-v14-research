"""Causal event context, forward-only training labels and five-day position schedule."""
import numpy as np
import pandas as pd

from market import DAYS, PX, QUOTE, SCORE
from v1_search import SPANS, WINDOWS

ALPHA = (.1,1.,10.)
FEATURES = ('shock','volume','oi_contraction','flow','basis','carry','trend','vol_ratio','common')
H = 5
MONTHS = [(i,j) for i,j in SPANS if i>=SCORE]


def features(m,context):
    close = pd.DataFrame(m.bars[:,:2,PX]).shift()
    r = close.pct_change(fill_method=None)
    std = r.rolling(20).std().shift()
    z = -r/std.where(std>0)
    ref = z.shift().rolling(120,min_periods=100)
    side = (z>ref.quantile(.8)).astype(float)-(z<ref.quantile(.2)).astype(float)
    turnover = pd.DataFrame(m.bars[:,:2,QUOTE]).shift()
    oi = pd.DataFrame(context['oi']).shift()
    carry = pd.DataFrame(m.funding[:,[0,32,64],:].sum(axis=1)).shift()
    fields = [z.abs(),np.log(turnover/turnover.shift().rolling(20).median()),
              -np.log(oi/oi.shift()),-side*pd.DataFrame(context['flow']).shift(),
              -side*pd.DataFrame(context['basis']).shift(),-side*carry.rolling(3).sum(),
              side*r.shift().rolling(20).sum()/(std*np.sqrt(20)),
              np.log(r.rolling(5).std()/r.rolling(60).std()),
              side*z.to_numpy()[:,::-1]]
    x = np.stack(fields,axis=2)
    return side.to_numpy(),std.to_numpy(),x


def labels(m,side,std,cost=1.,delay=0):
    # The 00:00 funding on entry is excluded. Exit morning funding is still owed.
    prices = m.trades[:,1,:]
    marks = np.stack([np.roll(m.marks[:,95],1,axis=0),m.marks[:,31],m.marks[:,63]],axis=1)
    payments = m.funding[:,[0,32,64],:]*marks
    count = len(prices)-H-delay
    idx = np.arange(count)+delay
    entry,exit_px = prices[idx],prices[idx+H]
    signed = side[:count]
    fees = np.zeros_like(entry)
    for k in range(H):
        for slot in (1,2,0):
            debit = signed*payments[idx+k+int(slot==0),slot,:]
            fees += debit*np.where(debit>0,cost,1/cost)
    raw = np.full_like(side,np.nan)
    raw[:count] = (signed*(exit_px-entry)-fees-.002*cost*(entry+exit_px))/entry
    raw[side==0] = np.nan
    return np.clip(raw/(std*np.sqrt(H)),-3,3),raw


def fit(x,y,alpha):
    ok = np.isfinite(x).all(2) & np.isfinite(y)
    if ok.sum()<x.shape[-1]+2:
        return None
    w = np.broadcast_to(1/ok.sum(1,keepdims=True).clip(1),ok.shape)[ok]
    w /= w.sum()
    a = x[ok]
    mu = w@a
    scale = np.sqrt(w@((a-mu)**2)).clip(1e-10)
    z = ((a-mu)/scale).clip(-4,4)
    zmean = w@z
    z -= zmean
    yc = w@y[ok]
    b = np.linalg.solve((z.T*w)@z+alpha*np.eye(z.shape[1]),(z.T*w)@(y[ok]-yc))
    train_pred = z@b + yc
    return mu,scale,zmean,b,yc,np.sort(train_pred)


def predict(model,x):
    mu,scale,zmean,b,yc,ref = model
    return (((x-mu)/scale).clip(-4,4)-zmean)@b+yc


def multiplier(model,x):
    if model is None or np.ptp(model[-1])<1e-10:
        return np.ones(x.shape[:2])
    ref = model[-1]
    v = predict(model,x)
    u = (np.searchsorted(ref,v,'left')+np.searchsorted(ref,v,'right'))/(2*len(ref))
    return np.where(np.isfinite(v),.5+u,1.)


def fit_month(x,y,i,j,delay=0):
    begin,edges = WINDOWS[i]
    gap = H+delay
    scores = []
    for lo,hi in zip(edges,edges[1:]):
        sl = slice(lo,hi-gap)
        valid = np.isfinite(y[sl]) & np.isfinite(x[sl]).all(2)
        cols = []
        for a in ALPHA:
            train = slice(begin,lo-gap)
            model = fit(x[train],y[train],a)
            if model is None or not valid.any():
                cols.append(np.inf)
                continue
            errors = (predict(model,x[sl])-y[sl])**2
            daily = np.where(valid,errors,0).sum(1)/valid.sum(1).clip(1)
            cols.append(daily[valid.any(1)].mean())
        scores.append(cols)
    errors = np.array(scores)
    mean = errors.mean(0)
    best = min(range(len(ALPHA)),key=lambda k:(mean[k],-ALPHA[k]))
    train = slice(begin,i-gap)
    models = [fit(x[train],y[train],a) for a in ALPHA]
    if not np.isfinite(mean[best]):
        models = [None]*len(ALPHA)
    values = [multiplier(model,x[i:j]) for model in models]
    return best,errors,models,np.array(values)


def hold(v):
    idx = np.arange(len(v))
    return v[np.maximum(0,idx-(idx-SCORE)%H)]


def schedule(side,x,y,delay=0,feature_names=FEATURES):
    values = {k:np.ones_like(side) for k in ['dynamic',*[f'L2_{a:g}' for a in ALPHA]]}
    trials,coeff = [],[]
    for i,j in MONTHS:
        k,errors,models,scales = fit_month(x,y,i,j,delay)
        values['dynamic'][i:j] = scales[k]
        begin,edges = WINDOWS[i]
        for a,alpha in enumerate(ALPHA):
            values[f'L2_{alpha:g}'][i:j] = scales[a]
            for fold,(lo,hi) in enumerate(zip(edges,edges[1:])):
                trials.append(dict(month=DAYS[i].date(),alpha=alpha,selected=a==k,fold=fold+1,
                    train_start=DAYS[begin].date(),last_signal=DAYS[lo-H-delay-1].date(),
                    last_exit=DAYS[lo-1].date(),valid_start=DAYS[lo].date(),valid_end=DAYS[hi-1].date(),
                    mse=errors[fold,a],average=errors[:,a].mean(),fallback=models[a] is None))
        if models[k] is not None:
            coeff.append(dict(month=DAYS[i].date(),alpha=ALPHA[k],n=len(models[k][-1]),
                              **dict(zip(feature_names,models[k][3]))))
    for key,v in values.items():
        values[key] = hold(np.where(side!=0,v,1.))
    return values,trials,coeff


def resize(plan,signal,mult):
    # Only the R12 leg changes. Do not recompute (1-share)*parent.
    out = plan.copy()
    out[SCORE:,:2] += .5*signal[SCORE:,:2]*(mult[SCORE:]-1.)
    return out
