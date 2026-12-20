"""Compiled batch replay for frozen V1 only. Reference engine remains the audit source."""
import math
import numpy as np
import pandas as pd
from numba import njit
from market import (SESSION, SETTLE, CAT, TAF, TAF_CAP, SEC, BTC_MIN, BTC_TICK, ETH_MIN,
                    CLOSE, DIV, OPEN, PAY, PX, SPLIT, VOLUME, OK)


def inputs(m, vol_window=60, shrink=.2):
    if m.ids[:2] != ('BTCUSDT','ETHUSDT') or np.any(m.kind[2:]):
        raise ValueError('V1 contract columns')
    close = pd.DataFrame(m.bars[:,:,CLOSE]).ffill().fillna(0).to_numpy()
    r = pd.DataFrame(m.bars[:,:,PX]).ffill().pct_change().to_numpy()
    cov = np.full((len(r), r.shape[1], r.shape[1]), np.nan)
    for d in range(vol_window + 1, len(r)):
        c = np.cov(r[d-vol_window:d].T) * 365
        cov[d] = (1-shrink)*c + shrink*np.diag(np.diag(c))
    rates = np.nan_to_num(m.funding[:,[0,32,64],:]) * np.stack(
        [np.roll(m.marks[:,95],1,axis=0), m.marks[:,31], m.marks[:,63]],axis=1)
    return (m.bars, m.calendar, m.fx, np.ascontiguousarray(m.marks[:,95]),
            np.ascontiguousarray(m.trades[:,1]), np.ascontiguousarray(m.volumes[:,1]),
            close, cov, np.ascontiguousarray(rates))


@njit(cache=True)
def fee(q,p):
    return min(.01*q*p, max(1., .005*q))


@njit(cache=True)
def batch(data, target, start, stop, capital=10000., max_asset=.30, max_gross=1.,
          target_vol=.08, halt_dd=.04, cooldown_sessions=20, trade_band=.02,
          buy_buffer=.02, reserve=-1.):
    bars, cal, fx, marks, trades, volumes, close, cov, rates = data
    n = target.shape[1]
    pos = np.zeros(n)
    orders = np.zeros(n)
    cash = .8*capital
    perp = .2*capital/fx[start-1]  # marked wealth, including unrealized P&L
    peak = capital
    if reserve < 0:
        reserve = .1*capital
    due = np.zeros(len(cal)+1)
    pending = 0.
    sessions = 0
    until = -1
    equity = np.empty(stop-start+1)
    equity[0] = capital
    turnover = exposure = 0.
    for d in range(start,stop):
        row = cal[d]
        sessions += int(row[SESSION])
        cash += due[d]
        pending -= due[d]
        gross = largest = etf = 0.
        for i in range(2,n):
            if pos[i]==0:
                continue
            bar = bars[d,i]
            if bar[OK]==1:
                if np.isfinite(bar[SPLIT]):
                    pos[i] *= bar[SPLIT]
                    if abs(pos[i]-round(pos[i]))>1.e-9:
                        raise ValueError('fractional split')
                if bar[DIV]>0:
                    amount = bar[DIV]*pos[i]
                    lag = int(round(bar[PAY])) if np.isfinite(bar[PAY]) else 7
                    due[min(d+lag,len(cal))] += amount
                    pending += amount
            held = pos[i]*close[d-1,i]
            largest = max(largest,held)
            etf += held
        for i in range(2):
            perp -= pos[i]*rates[d,0,i]
            held = abs(pos[i])*marks[d-1,i]*fx[d-1]
            largest = max(largest,held)
            gross += held
        usd = perp*fx[d-1]
        total = cash + pending + etf + usd
        if until>=0 and sessions>=until:
            until = -1
            peak = total
        peak = max(peak,total)
        if until<0 and 1-total/peak >= halt_dd:
            until = sessions+cooldown_sessions
        force = (until>=0 or largest/total>max_asset+1e-9 or gross>usd+1e-9
                 or gross+etf>max_gross*total+1e-9)
        w = target[d].copy()
        s = 0.
        for i in range(n):
            w[i] = max(-max_asset if i<2 else 0., min(w[i],max_asset))
            s += abs(w[i])
        if s>max_gross:
            w *= max_gross/s
        g = (abs(w[0])+abs(w[1]))*total
        if g>0 and g>usd:
            w[:2] *= max(usd,0.)/g
        var = 0.
        for i in range(n):
            if w[i]!=0:
                for j in range(n):
                    if w[j]!=0:
                        var += w[i]*cov[d,i,j]*w[j]
        if until>=0 or not np.isfinite(var):
            w[:] = 0.
        elif var>target_vol**2:
            w *= target_vol/math.sqrt(var)
        band = trade_band*total
        if row[SESSION]:
            # All sells settle later. Today's buys can only use settled cash.
            budget = max(0.,cash-reserve)/(1+buy_buffer)
            cost = 0.
            for i in range(2,n):
                p = close[d-1,i]
                q = math.floor(w[i]*total/p+1e-9)-pos[i] if p>0 else -pos[i]
                if w[i]>0 and not force and pos[i]>0 and abs(q)*p<=band:
                    q = 0.
                orders[i] = q
                if q>0:
                    cost += q*p+fee(q,p)+q*row[CAT]
            if cost>budget:
                scale = budget/cost
                while True:
                    cost = big = 0.
                    k = 0
                    for i in range(2,n):
                        if orders[i]>0:
                            q = math.floor(orders[i]*scale+1e-9)
                            orders[i] = q
                            p = close[d-1,i]
                            cost += q*p+fee(q,p)+q*row[CAT]
                            if q*p>big:
                                big,k = q*p,i
                    if cost<=budget+1e-9:
                        break
                    orders[k] -= 1
                    scale = 1.
            for i in range(2,n):
                bar = bars[d,i]
                if orders[i]==0 or bar[OK]!=1 or not bar[VOLUME]>0:
                    continue
                q = min(abs(orders[i]),math.floor(.01*bar[VOLUME]))
                if q==0:
                    continue
                if orders[i]>0:
                    p = math.ceil(bar[OPEN]/.01-1e-9)/100
                    cost = q*p+fee(q,p)+q*row[CAT]
                    if cost>cash+1e-9:
                        continue
                    cash -= cost
                    pos[i] += q
                else:
                    p = math.floor(bar[OPEN]/.01+1e-9)/100
                    proceeds = q*p-fee(q,p)-q*p*row[SEC]-min(q*row[TAF],row[TAF_CAP])-q*row[CAT]
                    pending += proceeds
                    due[min(int(row[SETTLE]),len(cal))] += proceeds
                    pos[i] -= q
                turnover += q*p
        orders[:2] = 0.
        for phase in range(2):
            for i in range(2):
                if phase==1 and orders[i]==1:
                    continue
                mark = marks[d-1,i]
                lots = math.floor(abs(w[i]*total/fx[d-1])/(mark*.001)+1e-9)
                change = round(math.copysign(lots*.001,w[i])-pos[i],10)
                if change==0 or (w[i]!=0 and not force and pos[i]!=0 and abs(change)*mark*fx[d-1]<=band):
                    continue
                orders[i] = int(pos[i]*change<0)
                if (pos[i]*change<0)!=(phase==0) or not volumes[d,i]>0:
                    continue
                q = min(math.floor(abs(change)/.001+1e-9),math.floor(.01*volumes[d,i]/.001+1e-9))
                delta = math.copysign(round(q*.001,10),change)
                tick = row[BTC_TICK] if i==0 else .01
                units = trades[d,i]/tick
                price = round((math.ceil(units-1e-9) if delta>0 else math.floor(units+1e-9))*tick,10)
                value = abs(delta)*price
                if value<row[BTC_MIN if i==0 else ETH_MIN]-1e-9 or abs(pos[i]+delta)*price>perp+1e-9:
                    continue
                perp += delta*(mark-price)-value*.0005
                pos[i] += delta
                if abs(pos[i])<.0005:
                    pos[i] = 0.
                turnover += value*fx[d]
        gross = etf = 0.
        for i in range(2):
            perp += pos[i]*(marks[d,i]-marks[d-1,i]-rates[d,1,i]-rates[d,2,i])
            gross += abs(pos[i])*marks[d,i]*fx[d]
        for i in range(2,n):
            etf += close[d,i]*pos[i]
        total = cash+pending+etf+perp*fx[d]
        if not total>0:
            raise ValueError('invalid wealth')
        equity[d-start+1] = total
        exposure += (gross+etf)/total
        peak = max(peak,total)
        if until<0 and 1-total/peak >= halt_dd:
            until = sessions+cooldown_sessions
    return equity,turnover/equity.mean(),exposure/(stop-start)
