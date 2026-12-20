"""Reconstruct holdings, settlement, cash and mark-to-market from fills, independently of Numba."""
from collections import defaultdict
import math
import numpy as np
import pandas as pd
from market import (DAYS, END_SLOT, SESSION, SETTLE, OPEN, CLOSE, DIV, SPLIT, PAY, CAT,
                    TAF, TAF_CAP, SEC, BTC_MIN, ETH_MIN, BTC_TICK, ETH_MM, VOLUME)


def require(ok,detail):
    if not ok:
        raise ValueError(detail)


from market import HIGH, LOW

def reconcile(m,df,capital=10000.,cost=1.,adverse=0.):
    first = DAYS.get_loc(df.index[0])
    require(df.index.equals(DAYS[first:first+len(df)]),'ledger clock')
    n = len(m.ids)
    prior = pd.DataFrame(m.bars[:first,2:,CLOSE]).ffill().iloc[-1].to_numpy(copy=True)
    qty,shares = np.zeros(2),np.zeros(n-2)
    cash = capital*.8
    start_wallet = capital*.2/m.fx[first-1]
    wallet = start_wallet
    pnl = np.zeros(n)
    due = defaultdict(float)
    peak,dd,err,worst = capital,0.,0.,0.
    margin = math.inf
    max_single = max_gross = 0.
    trades = drift = 0
    opening = (DAYS.tz_localize(None).normalize().tz_localize('America/New_York')+
               pd.Timedelta(hours=9,minutes=30)).tz_convert('UTC')
    sessions = np.flatnonzero(m.calendar[:,SESSION])
    worst_day = None

    def mark(seq):
        nonlocal peak,dd,worst_day
        a = np.atleast_1d(seq)
        require(np.isfinite(a).all() and a.min()>0,'invalid event equity')
        loss = np.max(1-a/np.maximum.accumulate(np.r_[peak,a])[1:])
        if loss>dd:
            worst_day = str(DAYS[d].date())
            dd = loss
        peak = max(peak,a.max())

    for offset,row in enumerate(df.to_numpy()):
        d = first+offset
        cal,bar = m.calendar[d],m.bars[d,2:]
        q,prices,fees = row[:n],row[n:2*n],row[2*n:3*n]
        trades += np.count_nonzero(q)
        require(np.isfinite(row).all() and (fees>=-1e-9).all(),'nonfinite or negative fees')
        require(np.all(prices[q==0]==0) and np.all(fees[q==0]==0),'fee without fill')
        cash += due.pop(d,0.)
        ratio = np.where(bar[:,SPLIT]>0,bar[:,SPLIT],1.)
        shares *= ratio
        prior /= ratio
        for j in np.flatnonzero((bar[:,DIV]>0)&(shares>0)):
            amount = shares[j]*bar[j,DIV]/max(1,cost)
            due[d+int(bar[j,PAY]) if np.isfinite(bar[j,PAY]) else len(DAYS)] += amount
            pnl[j+2] += amount
        settled = cash+sum(due.values())
        before = settled+shares@prior
        active = cal[SESSION]==1
        op = opening[d].hour*4+2
        end = int(cal[END_SLOT])+1
        fx = m.fx[d-1]
        etf = np.full(96,before)
        if active:
            quotes = np.where(np.isfinite(bar[:,OPEN]),bar[:,OPEN],prior)
            pre_fill = settled+shares@quotes
            prior = np.where(np.isfinite(bar[:,CLOSE]),bar[:,CLOSE],prior)
        for j in np.flatnonzero(q[2:]):
            i = j+2
            signed = q[i]
            size = abs(signed)
            past = sessions[sessions<d][-20:]
            limit = bar[j,VOLUME]*.001
            require(active and size==round(size) and size<=limit+1e-9 and bar[j,VOLUME]>0,'invalid ETF fill')
            slip = cost*(5+5*math.sqrt(size/limit))/1e4
            sign = np.sign(signed)
            edge = bar[j,HIGH] if signed>0 else bar[j,LOW]
            ref = (1-adverse)*np.mean(bar[j,[OPEN,CLOSE]]) + adverse*edge
            expected = sign*math.ceil(sign*ref*(1+sign*slip)/.01-1e-9)/100
            value = prices[i]*size
            fee = min(.01*value,max(1.,.005*size))*cost+size*cal[CAT]
            if signed<0:
                fee += value*cal[SEC]+min(cal[TAF_CAP],size*cal[TAF])
            require(abs(prices[i]-expected)<1e-8 and abs(fees[i]-fee)<1e-7,'ETF fee or tick')
            change = -signed*prices[i]-fee
            if signed<0:
                due[int(cal[SETTLE])] += change
            else:
                cash += change
            pnl[i] += change
            shares[j] += signed
            require(cash>=-1e-7 and shares[j]>=0,'ETF settlement')
        if active:
            etf[op:end] = pre_fill
            etf[end:] = cash+sum(due.values())+shares@prior
        changes = np.zeros(96)
        held = np.tile(qty,(96,1))
        held[1:] += q[:2]
        for p in np.flatnonzero(q[:2]):
            size = abs(q[p])
            limit = m.volumes[d,1,p]*.01
            tick = cal[BTC_TICK] if p==0 else .01
            minimum = cal[BTC_MIN] if p==0 else cal[ETH_MIN]
            require(size<=limit+1e-9 and abs(size*1000-round(size*1000))<1e-8
                    and size*prices[p]>=minimum-1e-9,'invalid perpetual fill')
            sign = np.sign(q[p])
            slip = cost*(15+5*math.sqrt(size/limit))/1e4
            expected = sign*math.ceil(sign*m.trades[d,1,p]*(1+sign*slip)/tick-1e-9)*tick
            fee = size*prices[p]*.0005*cost
            require(abs(prices[p]-expected)<1e-7 and abs(fees[p]-fee)<1e-7,'perp fee or tick')
            change = -q[p]*prices[p]-fee
            pnl[p] += change
            changes[1] += change
        debit = 0.
        for slot in (0,32,64):
            px = m.marks[d,slot-1] if slot else m.marks[d-1,-1]
            payment = held[slot]*m.funding[d,slot]*px
            payment *= np.where(payment>0,max(1,cost),1/max(1,cost))
            debit += payment.sum()
            changes[slot] -= payment.sum()
            pnl[:2] -= payment
        balances = wallet+changes.cumsum()
        wealth = balances+(held*m.marks[d]).sum(axis=1)
        margin = min(margin,np.min(wealth-(np.abs(held)*m.marks[d])@np.array([.004,cal[ETH_MM]])))
        mark(before+(balances[0]+qty@m.marks[d-1,-1])*fx)
        mark(etf[0]+wealth[0]*fx)
        mark(etf[0]+(balances[0]+qty@m.marks[d,1])*fx)
        for left,right in ((1,32),(32,op),(op,64),(64,end),(end,96)):
            if left==op and active:
                mark(pre_fill+wealth[op-1]*fx)
            if left!=1:
                mark(etf[left]+(balances[left]+held[left]@m.marks[d,left-1])*fx)
            mark(etf[left:right]+wealth[left:right]*fx)
        wallet,qty = balances[-1],np.round(held[-1],10)
        nav = etf[-1]+wealth[-1]*m.fx[d]
        mark(nav)
        err = max(err,abs(row[-1]-nav))
        worst = max(worst,abs(row[4*n]-cash),abs(row[4*n+1]-sum(due.values())),
                    abs(row[4*n+2]-wealth[-1]),abs(row[4*n+4]-debit))
        w = np.r_[np.abs(qty)*m.marks[d,-1]*m.fx[d],shares*prior]/nav
        max_single = max(max_single,w.max())
        max_gross = max(max_gross,w.sum())
        drift += int(w.max()>.300000001 or w.sum()>1.000000001)
    require(err<=capital*1e-6 and worst<1e-6,'ledger discrepancy')
    pnl[:2] = (pnl[:2]+qty*m.marks[d,-1])*m.fx[d]
    pnl[2:] += shares*prior
    fx_gain = start_wallet*m.fx[d]-capital*.2
    require(abs(pnl.sum()+fx_gain+capital-nav)<1e-6,'attribution residual')
    return dict(event_mdd=dd,trough=worst_day,min_margin=margin,max_single=max_single,
                max_gross=max_gross,drift_days=drift,fills=trades,max_nav_diff=err,
                max_ledger_diff=worst,cash_fx=fx_gain),dict(zip(m.ids,pnl))
