"""Independent replay from JSONL orders/events and market columns, no simulator imports."""
from collections import defaultdict, Counter
from pathlib import Path
import json
import math
import sys
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from market import (Market, DAYS, SESSION, END_SLOT, SETTLE, CAT, TAF, TAF_CAP, SEC,
                    BTC_MIN, BTC_TICK, ETH_MIN, ETH_MM, CLOSE, OPEN, PAY, DIV, SPLIT, OK, VOLUME)

NY = ZoneInfo('America/New_York')


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def read(path,name):
    result = defaultdict(list)
    with (path/f'{name}.jsonl').open(encoding='utf8') as f:
        for ix,line in enumerate(f):
            row = json.loads(line)
            require(row['id']==ix and row['date']==str(DAYS[row['day']].date()),'id/date mismatch')
            result[row['day']].append(row)
    return result


def audit(path,m):
    setup = json.loads((path/'initial.json').read_text())
    start,capital,label = setup['start'],setup['capital'],setup['label']
    multiplier = 2 if label in ('friction2','income_stress') else 1
    orders,events,closing,decisions = (read(path,x) for x in ('orders','events','closing','decisions'))
    span = set(range(start,len(DAYS)))
    require(set(closing)==span==set(decisions) and set(orders)<=span and set(events)<=span,'calendar')
    cash = .8*capital
    usdt = .2*capital/m.fx[start-1]
    # The derivatives book uses signed cumulative turnover plus marked positions.
    synthetic = usdt
    qty = np.zeros(2)
    shares = np.zeros(len(m.ids)-2)
    last = pd.DataFrame(m.bars[:start,2:,CLOSE]).ffill().iloc[-1].fillna(0).to_numpy(copy=True)
    sales,div = defaultdict(float),defaultdict(float)
    diff = peak_diff = 0.
    nav = [capital]
    intraday = []
    peak = capital
    peak_when = 'initial'
    worst = 0.
    worst_pair = []
    margin = math.inf
    per_asset = np.zeros(len(m.ids))
    statuses = Counter()
    funding_total = fees_usd = fees_usdt = 0.
    exposure_breaches = 0
    max_single = max_gross = 0.
    pnl = []

    def record(value,when):
        nonlocal peak,peak_when,worst,worst_pair
        require(np.isfinite(value) and value>0,'invalid event equity')
        if value>peak:
            peak,peak_when = value,when
        if 1-value/peak>worst:
            worst,worst_pair = 1-value/peak,[peak_when,when]
        intraday.append(value)

    for d in range(start,len(DAYS)):
        day = str(DAYS[d].date())
        cal = m.calendar[d]
        bars = m.bars[d,2:]
        [control] = closing[d]
        [decision] = decisions[d]
        expected = [(b,s,side,q) for b in ('etf','perp') for s,side,q in decision[b+'_orders']]
        require(expected==[(f['book'],f['asset'],f['side'],f['requested']) for f in orders[d]],'planner mismatch')
        ev = list(events[d])

        def event(kind,amount,symbol='',slot=None):
            for idx,item in enumerate(ev):
                if item['kind']==kind and item['asset']==symbol and (
                        slot is None or item['note'].startswith(f'slot={slot};')):
                    require(abs(item['amount']-amount)<1e-7,day+' '+kind+' amount')
                    ev.pop(idx)
                    return
            raise ValueError(day+' missing '+kind)

        for due,name in [(sales,'settle_sale'),(div,'dividend_payment')]:
            release = due.pop(d,0.)
            if release:
                event(name,release)
                cash += release
        for j in np.flatnonzero(shares):
            bar = bars[j]
            if bar[OK]!=1:
                continue
            ratio = bar[SPLIT]
            if np.isfinite(ratio) and ratio!=1:
                event('split',0.,m.ids[j+2])
                shares[j] *= ratio
                last[j] /= ratio
            if bar[DIV]>0:
                amount = shares[j]*bar[DIV]*(.5 if label=='income_stress' else 1.)
                event('dividend_accrual',amount,m.ids[j+2])
                div[d+(round(bar[PAY]) if np.isfinite(bar[PAY]) else 7)] += amount
                per_asset[j+2] += amount

        def fund(slot):
            nonlocal synthetic,usdt,funding_total
            for p in range(2):
                rate = m.funding[d,slot,p]
                if abs(qty[p])<1e-10 or not np.isfinite(rate):
                    continue
                mark = m.marks[d,slot-1,p] if slot else m.marks[d-1,95,p]
                amount = qty[p]*mark*rate
                amount *= multiplier if amount>0 else 1/multiplier
                event('funding',amount,m.ids[p],slot)
                synthetic -= amount
                usdt -= amount
                per_asset[p] -= amount
                funding_total += amount

        def submit(book):
            nonlocal cash,usdt,synthetic,fees_usd,fees_usdt
            for f in orders[d]:
                if f['book']!=book:
                    continue
                statuses[f['status']] += 1
                q = f['filled']
                if f['status']=='rejected':
                    require(q==0 and f['value']==0 and f['reason'],'rejection')
                    continue
                require(0<q<=f['requested']+1e-9 and f['status'] in ('partial','filled'),'fill')
                s = f['asset']
                p = m.ids.index(s)
                sign = 1 if f['side']=='buy' else -1
                price,value = f['price'],f['value']
                require(abs(price*q-value)<1e-8,'trade value')
                if book=='perp':
                    tick = cal[BTC_TICK] if p==0 else .01
                    raw = m.trades[d,1,p]*(1+sign*(.0015 if label=='slippage15' else 0.))
                    require(abs(sign*math.ceil(sign*raw/tick-1e-9)*tick-price)<1e-8,'perp price')
                    require(abs(q*1000-round(q*1000))<1e-7 and q<=m.volumes[d,1,p]*.01+1e-9
                            and value>=cal[BTC_MIN if p==0 else ETH_MIN]-1e-9,'perp constraint')
                    fee = value*.0005*multiplier
                    require(abs(fee-f['fee'])<1e-8,'perp fee')
                    event('trade',f['realized']-fee,s)
                    fees_usdt += fee
                    usdt += f['realized']-fee
                    qty[p] = round(qty[p]+sign*q,10)
                    synthetic -= sign*value+fee
                    per_asset[p] -= sign*value+fee
                else:
                    j = p-2
                    bar = bars[j]
                    require(cal[SESSION] and bar[OK]==1 and q==int(q) and q<=bar[VOLUME]*.01,'ETF constraint')
                    require(abs(sign*math.ceil(sign*bar[OPEN]/.01-1e-9)/100-price)<1e-8,'ETF price')
                    fees = [min(.01*value,max(1.,.005*q))*multiplier,q*cal[CAT],
                            value*cal[SEC] if sign<0 else 0.,min(q*cal[TAF],cal[TAF_CAP]) if sign<0 else 0.]
                    require(max(abs(x-f[k]) for x,k in zip(fees,['commission','cat','sec','taf']))<1e-8,'ETF fees')
                    fees_usd += sum(fees)
                    net = -sign*value-sum(fees)
                    event(f['side'],net,s)
                    if sign>0:
                        cash += net
                    else:
                        sales[round(cal[SETTLE])] += net
                    shares[j] += sign*q
                    per_asset[p] += net
                    require(cash>=-1e-8 and shares[j]>=0,'unsettled cash or negative shares')

        def etf_net():
            return cash+sum(sales.values())+sum(div.values())+last@shares

        def mark_values(a,b):
            nonlocal margin
            if a>=b:
                return
            marks = m.marks[d,a:b]
            crypto = synthetic+marks@qty
            required = marks@(np.abs(qty)*[.004,cal[ETH_MM]])
            margin = min(margin,float(np.min(crypto-required)))
            values = etf_net()+crypto*m.fx[d-1]
            for k,v in enumerate(values,a):
                record(v,f'{day} slot {k}')

        fund(0)
        record(etf_net()+(synthetic+m.marks[d-1,95]@qty)*m.fx[d-1],day+' 00:00')
        mark_values(0,1)
        submit('perp')
        end = int(cal[END_SLOT])
        opening = (9-int(DAYS[d].tz_convert(NY).utcoffset().total_seconds()/3600))*4+2
        cursor = 1
        for slot,kind in sorted([(32,'fund'),(64,'fund'),(opening,'open'),(end+1,'close')]):
            mark_values(cursor,slot)
            cursor = slot
            if kind=='fund':
                fund(slot)
            elif cal[SESSION]:
                col = OPEN if kind=='open' else CLOSE
                valid = (bars[:,OK]==1)&np.isfinite(bars[:,col])&(bars[:,col]>0)
                last[valid] = bars[valid,col]
                if kind=='open':
                    record(etf_net()+(synthetic+m.marks[d,slot-1]@qty)*m.fx[d-1],day+' pre-fill')
                    submit('etf')
            record(etf_net()+(synthetic+m.marks[d,slot-1]@qty)*m.fx[d-1],day+' '+kind+str(slot))
        if not cal[SESSION]:
            submit('etf')
        mark_values(cursor,96)
        require(not ev,f'unmatched events {ev[:1]}')
        value = etf_net()+(synthetic+m.marks[d,95]@qty)*m.fx[d]
        nav.append(value)
        record(value,day+' FX close')
        diff = max(diff,abs(value-control['equity']))
        checks = [abs(cash-control['etf']),abs(usdt-control['usdt']),abs(sum(sales.values())-control['sales']),
                  abs(sum(div.values())-control['div']),max(abs(shares-control['shares'])),max(abs(qty-control['qty']))]
        peak_diff = max(peak_diff,max(checks))
        assets = np.r_[abs(qty)*m.marks[d,95]*m.fx[d],shares*last]/value
        max_single,max_gross = max(max_single,assets.max()),max(max_gross,assets.sum())
        exposure_breaches += int(assets.max()>.300000001 or assets.sum()>1.000000001)
        attr = per_asset.copy()
        attr[:2] = (attr[:2]+qty*m.marks[d,95])*m.fx[d]
        attr[2:] += shares*last
        fx_pnl = .2*capital*(m.fx[d]/m.fx[start-1]-1)
        require(abs(attr.sum()+fx_pnl-value+capital)<1e-6,'attribution')
        pnl.append([day,value,fx_pnl,*attr])
    require(diff<=capital*1e-6 and peak_diff<1.e-6,'audit mismatch')
    pd.DataFrame(pnl,columns=['date','equity','cash_fx',*m.ids]).to_csv(path/'audit-daily.csv',index=False)
    nav = np.array(nav)
    r = np.diff(nav)/nav[:-1]
    cagr = (nav[-1]/capital)**(365/len(r))-1
    return dict(label=label,days=len(r),marks=len(intraday),**statuses,max_usd_error=diff,
                max_balance_error=peak_diff,final=nav[-1],cagr=cagr,sharpe=r.mean()/r.std(ddof=1)*np.sqrt(365),
                daily_mdd=max(1-nav/np.maximum.accumulate(nav)),event_mdd=worst,calmar=cagr/worst,
                peak=worst_pair[0],trough=worst_pair[1],min_margin_usdt=margin,
                max_single=max_single,max_gross=max_gross,drift_days=exposure_breaches,
                fees_usd=fees_usd,fees_usdt=fees_usdt,funding_paid_usdt=funding_total,cash_fx=fx_pnl)


if __name__=='__main__':
    market = Market.load()
    labels = sys.argv[1:] or ['K0','3K0','10K0','migration','delay','friction2','slippage15','income_stress']
    rows = []
    for name in labels:
        rows.append(audit(Path('v1')/name,market))
        print(rows[-1],flush=True)
    if not sys.argv[1:]:
        pd.DataFrame(rows).to_csv('v1/audit.csv',index=False)
