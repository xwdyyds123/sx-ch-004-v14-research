"""Point-in-time inputs for V2. Never write to the V1 snapshot."""
from hashlib import sha256
from html import unescape
import json
from pathlib import Path

from bs4 import BeautifulSoup
import numpy as np
import pandas as pd

from market import (Market, DATA, DAYS, TRAIN, OPEN, CLOSE, VOLUME, DIV, PAY,
                    OK, SESSION, END_SLOT)
import run_diagnostics

RAW = DATA.parent / 'raw' / 'evidence'
HASH = '2f62af2f0a327468d14291da68dae077b4df74608384d48776ebb85ee195ff54'


def verified(name):
    path = RAW / name
    meta = json.loads(Path(str(path)+'.meta').read_text(encoding='utf8'))
    raw = path.read_bytes()
    if sha256(raw).hexdigest()!=meta['sha256']:
        raise ValueError('changed archive '+name)
    return raw.decode('utf8'),meta['url']


def distributions(s):
    if s in ('SPY','GLD','XLE','SLV'):
        return
    if s=='PDBC':
        text,url = verified('PDBC-div.json')
        for r in json.loads(text)['data']['dividends']['rows']:
            if r['currency']!='USD':
                raise ValueError('unexpected currency')
            yield r['exOrEffDate'],r['paymentDate'],float(r['amount'].strip('$')),url
    elif s=='VNQ':
        text,url = verified('vnq-etf.html')
        for row in BeautifulSoup(text,'html.parser').select('table tbody tr'):
            cells = [x.get_text(' ',strip=True) for x in row.select('td')]
            if len(cells)>=3 and 'USD' in cells[2]:
                yield cells[0],cells[1],float(cells[2].split()[0]),url
    else:
        text,url = verified(s.lower()+'.html')
        decoded = unescape(text)
        data,_ = json.JSONDecoder().raw_decode(decoded[decoded.index('{"exDate":'):])
        for ex,pay,amt in zip(*(data[k]['value'] for k in ('exDate','payableDate','totalDistribution')),strict=True):
            if amt and float(amt)>0:
                yield str(ex),str(pay),float(amt),url


def match(m):
    rows = []
    for i,s in enumerate(m.ids[2:],2):
        table = {}
        for ex,pay,amount,url in distributions(s):
            date = pd.Timestamp(ex,tz='UTC')
            if not DAYS[0]<=date<=DAYS[-1]:
                continue
            day = DAYS.get_loc(date)
            lag = (pd.Timestamp(pay,tz='UTC')-date).days
            if lag<=0 or lag>180 or day in table:
                raise ValueError((s,ex,pay))
            table[day] = lag,amount,url
        for d in sorted(set(np.flatnonzero(m.bars[:,i,DIV]>0))|set(table)):
            old = m.bars[d,i,DIV]
            lag,amt,url = table.get(d,(np.nan,np.nan,''))
            status = 'unmatched'
            if np.isfinite(m.bars[d,i,PAY]) and old>0:
                status = 'existing'
                lag = m.bars[d,i,PAY]
            elif old>0 and np.isfinite(amt) and abs(old-amt)<=.00051:
                m.bars[d,i,PAY] = lag
                status = 'matched'
            elif np.isfinite(amt):
                status = 'amount_conflict' if old>0 else 'source_only'
            rows.append(dict(asset=s,ex=str(DAYS[d].date()),amount=old,source_amount=amt,
                             source_lag=lag,lag=m.bars[d,i,PAY],status=status,url=url))
    return pd.DataFrame(rows)


def clock_inputs(m):
    data = run_diagnostics.inputs(m)
    bars,avail,price,_,known = data['etf']
    index = price.index
    local = index.tz_localize(None).normalize().tz_localize('America/New_York')
    execution = pd.Series((local+pd.Timedelta(hours=9,minutes=30)).tz_convert('UTC'),index=index)
    if not ((avail<=index)&(execution>index)&(execution<known)).all():
        raise ValueError('invalid availability')
    data['etf'] = bars,avail,price,execution,known
    return data


def independent_prices(m):
    rows = []
    for s in m.ids[2:]:
        if not (RAW/(s+'-history.json')).exists():
            continue
        text,url = verified(s+'-history.json')
        i = m.ids.index(s)
        for row in json.loads(text)['data']['tradesTable']['rows'] or []:
            date = pd.Timestamp(row['date'],tz='UTC')
            if not DAYS[TRAIN]<=date<=DAYS[-1]:
                continue
            d = DAYS.get_loc(date)
            bar = m.bars[d,i]
            def number(name):
                return float(row[name].replace('$','').replace(',','')) if row[name] not in ('N/A','',None) else np.nan
            rows.append(dict(asset=s,date=str(date.date()),source=url,
                             open_error=bar[OPEN]-number('open'),close_error=bar[CLOSE]-number('close'),
                             volume_diff=bar[VOLUME]-number('volume'),has_bar=bool(bar[OK])))
    frame = pd.DataFrame(rows)
    frame['price_ok'] = (frame.open_error.abs()<=.011)&(frame.close_error.abs()<=.011)&frame.has_bar
    return frame


def load(out=None):
    if sha256((DATA/'market.npz').read_bytes()).hexdigest()!=HASH:
        raise ValueError('unexpected V1 market input')
    m = Market.load()
    payments = match(m)
    if out is not None:
        payments.to_csv(out/'payments.csv',index=False)
        independent_prices(m).to_csv(out/'crosscheck.csv',index=False)
        b = m.bars[TRAIN:,:8]
        if not (np.isfinite(m.fx[TRAIN-1:]).all() and np.isfinite(m.marks[TRAIN-1:]).all()
                and np.isfinite(m.funding[TRAIN:][:,[0,32,64],:]).all()
                and (b[:,2:,OK]==m.calendar[TRAIN:,SESSION,None]).all()):
            raise ValueError('incomplete quotes or funding')
        report = dict(official_eligible=False,early_closes=int(np.sum(
            (m.calendar[TRAIN:,SESSION]==1)&(m.calendar[TRAIN:,END_SLOT]<75))),
            unresolved=payments.loc[~payments.status.isin(['existing','matched'])].shape[0],
            missing=['ETF open auction volume','historical spreads and price impact',
                     'licences and account permissions','official F0 and independent review'])
        (out/'readiness.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    return m
