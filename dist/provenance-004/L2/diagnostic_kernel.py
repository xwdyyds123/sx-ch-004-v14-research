"""V2 batch execution forked from the immutable V1 kernel at bef7cfb.
All ex-ante order sizes use prior marks. Window prices only enter matching.
Trace columns are signed fills, executed prices, explicit fees, target weights,
cash, unsettled amounts, marked USDT wealth, risk scale and funding debit.
"""
import math
from numba import njit
import numpy as np
import pandas as pd
from market import (SESSION, SETTLE, CAT, TAF, TAF_CAP, SEC, BTC_MIN, BTC_TICK, ETH_MIN,
                    DIV, OPEN, PAY, SPLIT, VOLUME, OK, DAYS, SCORE)
from v1_kernel import inputs, fee
from market import HIGH, LOW, CLOSE


def window_volume(m):
    vol = m.bars[:,:,VOLUME]
    proxy = np.zeros_like(vol)
    sessions = m.calendar[:,SESSION]==1
    proxy[sessions,2:] = (pd.DataFrame(vol[sessions,2:]).rolling(20).median()
                          .shift(1).fillna(0).to_numpy()*.01)
    return proxy


@njit(cache=False)
def risk_scale(d,until,cooldown):
    if d<until:
        return 0.
    return .5 if d<until+cooldown else 1.


def simulator(m, capital=10000., cost=1., **kw):
    shared = (*inputs(m,kw.pop('vol_window',60),kw.pop('shrink',.2)),kw.pop('adverse'))
    opts = dict(max_asset=.28,max_gross=1.,target_vol=.08,halt_dd=.04,cooldown=20,
                trade_band=.02,buy_buffer=.02,reserve=.1*capital,delay=False)
    if set(kw)-opts.keys():
        raise KeyError(set(kw)-opts.keys())
    opts.update(kw)
    def run(t,start=SCORE,stop=len(DAYS),trace=None):
        if not (0<start<stop<=len(DAYS)) or t.shape!=(len(DAYS),len(m.ids)):
            raise ValueError('bad grid')
        if trace is None:
            trace = np.empty((0,0))
        elif trace.shape not in ((stop-start,4*len(m.ids)+6), (stop-start,5*len(m.ids)+6)):
            raise ValueError('bad trace shape')
        return batch(shared,t,start,stop,capital,cost,trace,*opts.values())
    return run


@njit(cache=False)
def batch(data,target,start,stop,capital,cost_mult,trace,max_asset,max_gross,target_vol,
          halt_dd,cooldown,trade_band,buy_buffer,reserve,delay=False):
    bars, cal, fx, marks, trades, volumes, close, cov, rates, adverse = data
    log = len(trace)>0
    n = target.shape[1]
    pos = np.zeros(n)
    orders = np.zeros(n)
    queued = np.zeros(n)
    perp_due = np.zeros(2)
    expected = np.zeros(n)
    cash = .8*capital
    perp = .2*capital/fx[start-1]  # marked wealth, including unrealized P&L
    peak = capital
    due = np.zeros(len(cal)+1)
    pending = 0.
    until = -10000
    equity = np.empty(stop-start+1)
    equity[0] = capital
    turnover = exposure = 0.
    for d in range(start,stop):
        row = cal[d]
        kday = d-start
        debit = 0.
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
                    if delay:
                        queued[i] *= bar[SPLIT]
                        expected[i] *= bar[SPLIT]
                    if abs(pos[i]-round(pos[i]))>1.e-9:
                        raise ValueError('fractional split')
                if bar[DIV]>0:
                    amount = bar[DIV]*pos[i]/max(1.,cost_mult)
                    lag = int(round(bar[PAY])) if np.isfinite(bar[PAY]) else len(cal)
                    due[min(d+lag,len(cal))] += amount
                    pending += amount
            held = pos[i]*close[d-1,i]/(bar[SPLIT] if bar[SPLIT]>0 else 1.)
            largest = max(largest,held)
            etf += held
        for i in range(2):
            charge = pos[i]*rates[d,0,i]
            charge *= max(1.,cost_mult) if charge>0 else 1/max(1.,cost_mult)
            debit += charge
            perp -= charge
            held = abs(pos[i])*marks[d-1,i]*fx[d-1]
            largest = max(largest,held)
            gross += held
        usd = perp*fx[d-1]
        total = cash + pending + etf + usd
        if d==until:
            peak = total
        peak = max(peak,total)
        if d>=until and 1-total/peak >= halt_dd:
            until = d+cooldown
        force = (d<until or largest/total>max_asset+1e-9 or gross>usd+1e-9
                 or gross+etf>max_gross*total+1e-9)
        w = target[d].copy()
        phase_budget = risk_scale(d,until,cooldown)
        s = 0.
        for i in range(n):
            if not np.isfinite(w[i]):
                raise ValueError("invalid target")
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
        if d<until or not np.isfinite(var):
            w[:] = 0.
        elif var>target_vol**2:
            w *= target_vol/math.sqrt(var)
        w *= phase_budget
        if log:
            trace[kday,3*n:4*n] = w
        band = trade_band*total
        if row[SESSION]:
            if delay:
                for i in range(2,n):
                    if pos[i]!=expected[i] or (force and queued[i]>0):
                        queued[i] = 0.
            # All sells settle later. Today's buys can only use settled cash.
            budget = max(0.,cash-reserve)/(1+buy_buffer)
            cost = 0.
            for i in range(2,n):
                split = bars[d,i,SPLIT]
                p = close[d-1,i]/(split if split>0 else 1.)
                # Submissions precede today's fills. Account for outstanding orders
                # without observing today's execution price or volume.
                projected = pos[i]+queued[i] if delay else pos[i]
                q = math.floor(w[i]*total/p+1e-9)-projected if p>0 else -projected
                if w[i]>0 and not force and projected>0 and abs(q)*p<=band:
                    q = 0.
                orders[i] = q
                if q>0:
                    cost += q*p+cost_mult*fee(q,p)+q*row[CAT]
            if cost>budget:
                scale = budget/cost
                while True:
                    cost = big = 0.
                    k = 0
                    for i in range(2,n):
                        if orders[i]>0:
                            q = math.floor(orders[i]*scale+1e-9)
                            orders[i] = q
                            split = bars[d,i,SPLIT]
                            p = close[d-1,i]/(split if split>0 else 1.)
                            cost += q*p+cost_mult*fee(q,p)+q*row[CAT]
                            if q*p>big:
                                big,k = q*p,i
                    if cost<=budget+1e-9:
                        break
                    orders[k] -= 1
                    scale = 1.
            if delay:
                for i in range(2,n):
                    due_order = queued[i]
                    queued[i] = orders[i]
                    orders[i] = max(-pos[i],due_order)
                    expected[i] = pos[i]+orders[i]
            for i in range(2,n):
                bar = bars[d,i]
                if log and trace.shape[1]==5*n+6:
                    trace[kday,4*n+6+i] = orders[i]
                if orders[i]==0 or bar[OK]!=1 or not bar[VOLUME]>0:
                    continue
                limit = bar[VOLUME]/1000
                q = min(abs(orders[i]),math.floor(limit))
                if q==0:
                    continue
                slip = cost_mult*(5+5*math.sqrt(q/limit))/1e4
                mid = (bar[OPEN]+bar[CLOSE])*.5
                edge = bar[HIGH] if orders[i]>0 else bar[LOW]
                ref = mid+adverse*(edge-mid)
                if orders[i]>0:
                    p = math.ceil(ref*(1+slip)/.01-1e-9)/100
                    cost = q*p+cost_mult*fee(q,p)+q*row[CAT]
                    if cost>cash+1e-9:
                        continue
                    cash -= cost
                    pos[i] += q
                else:
                    p = math.floor(ref*(1-slip)/.01+1e-9)/100
                    proceeds = q*p-cost_mult*fee(q,p)-q*p*row[SEC]-min(q*row[TAF],row[TAF_CAP])-q*row[CAT]
                    pending += proceeds
                    due[min(int(row[SETTLE]),len(cal))] += proceeds
                    pos[i] -= q
                if log:
                    trace[kday,i] = math.copysign(q,orders[i])
                    trace[kday,n+i] = p
                    trace[kday,2*n+i] = cost-q*p if orders[i]>0 else q*p-proceeds
                turnover += q*p
        if delay:
            for i in range(2):
                mark = marks[d-1,i]
                lots = math.floor(abs(w[i]*total/fx[d-1])/(mark*.001)+1e-9)
                # Cancel dependent orders after a partial fill or rejection.
                if abs(pos[i]-expected[i])>1e-9:
                    queued[i] = 0.
                # Compare integer lots. An exact close must not look like a
                # reversal because the accumulated position has float residue.
                current_lots = round(pos[i]*1000)
                after_lots = current_lots + round(queued[i]*1000)
                if force and (abs(after_lots)>abs(current_lots) or current_lots*after_lots<0):
                    queued[i] = 0.
                projected = pos[i]+queued[i]
                expected[i] = projected
                delta = round(math.copysign(lots*.001,w[i])-projected,10)
                if w[i]!=0 and not force and projected!=0 and abs(delta)*mark*fx[d-1]<=band:
                    delta = 0.
                perp_due[i] = queued[i]
                queued[i] = delta
        orders[:2] = 0.
        for phase in range(2):
            for i in range(2):
                if phase==1 and orders[i]==1:
                    continue
                mark = marks[d-1,i]
                lots = math.floor(abs(w[i]*total/fx[d-1])/(mark*.001)+1e-9)
                change = round(math.copysign(lots*.001,w[i])-pos[i],10)
                if delay:
                    change = perp_due[i]
                if change==0 or (not delay and w[i]!=0 and not force and pos[i]!=0 and abs(change)*mark*fx[d-1]<=band):
                    continue
                orders[i] = int(pos[i]*change<0)
                if (pos[i]*change<0)!=(phase==0):
                    continue
                if log and trace.shape[1]==5*n+6:
                    trace[kday,4*n+6+i] = change
                if not volumes[d,i]>0:
                    continue
                q = min(math.floor(abs(change)/.001+1e-9),math.floor(.01*volumes[d,i]/.001+1e-9))
                delta = math.copysign(round(q*.001,10),change)
                tick = row[BTC_TICK] if i==0 else .01
                if q<=0:
                    continue
                slip = cost_mult*(15+5*math.sqrt(abs(delta)/(.01*volumes[d,i])))/1e4
                units = trades[d,i]*(1+math.copysign(slip,delta))/tick
                price = round((math.ceil(units-1e-9) if delta>0 else math.floor(units+1e-9))*tick,10)
                value = abs(delta)*price
                fee_perp = value*.0005*cost_mult
                new_perp = perp+delta*(mark-price)-fee_perp
                combined = abs(pos[i]+delta)*mark+abs(pos[1-i])*marks[d-1,1-i]
                if value<row[BTC_MIN if i==0 else ETH_MIN]-1e-9 or (combined>new_perp+1e-9 and abs(pos[i]+delta)>=abs(pos[i])):
                    continue
                if log:
                    trace[kday,i] = delta
                    trace[kday,n+i] = price
                    trace[kday,2*n+i] = fee_perp
                perp = new_perp
                pos[i] += delta
                if abs(pos[i])<.0005:
                    pos[i] = 0.
                turnover += value*fx[d]
        gross = etf = 0.
        for i in range(2):
            perp += pos[i]*(marks[d,i]-marks[d-1,i])
            for j in (1,2):
                charge = pos[i]*rates[d,j,i]
                charge *= max(1.,cost_mult) if charge>0 else 1/max(1.,cost_mult)
                perp -= charge
                debit += charge
            gross += abs(pos[i])*marks[d,i]*fx[d]
        for i in range(2,n):
            etf += close[d,i]*pos[i]
        total = cash+pending+etf+perp*fx[d]
        if not total>0:
            raise ValueError('invalid wealth')
        if log:
            trace[kday,4*n] = cash
            trace[kday,4*n+1] = pending
            trace[kday,4*n+2] = perp
            trace[kday,4*n+3] = phase_budget
            trace[kday,4*n+4] = debit
            trace[kday,4*n+5] = (gross+etf)/total
        equity[d-start+1] = total
        exposure += (gross+etf)/total
        peak = max(peak,total)
        if d>=until and 1-total/peak >= halt_dd:
            until = d+1+cooldown
    return equity,turnover/equity.mean(),exposure/(stop-start)
