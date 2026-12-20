"""Export unrounded V1 decisions, fills, account events and closing controls."""
from multiprocessing import Pool
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import selection as sel
from market import Market, SCORE, DAYS
from strategies import StrategyBook
from stress import build_jobs, run_pipeline
from run_mainline import sanitize
from v1_search import OUT, END, search, targets, simulator

JOBS = {j['kind']:j['kwargs'] for j in build_jobs() if j['kind'] in ('delay','friction2','migration')}
JOBS['slippage15'] = {'perp_kwargs':{'slippage_bp':15.}}
JOBS['income_stress'] = {**JOBS['friction2'],'etf_kwargs':{'double_friction':True,'withhold':.5}}


def as_native(x):
    if isinstance(x,np.ndarray):
        return x.tolist()
    if isinstance(x,np.generic):
        return x.item()
    raise TypeError(type(x))


def export(label):
    m = Market.load()
    args = JOBS.get(label,{}).copy()
    book = StrategyBook(m,universe=args.get('universe'))
    start = DAYS.get_loc(args.get('start','2023-12-01'))
    cap = {'3K0':30000.,'10K0':100000.}.get(label,10000.)
    path = OUT/label
    path.mkdir(exist_ok=True)
    if label in JOBS:
        _,s,_ = run_pipeline(m,**args)
        (path/'selections.json').write_text(json.dumps(sanitize(s)),encoding='utf8')
    elif label=='K0':
        s = json.loads(Path('strategy-selections.json').read_text())
    else:
        t,_,_ = search(simulator(m,cap),targets(m,book))
    def target(d):
        if label in ('3K0','10K0'):
            return dict(zip(m.ids,t[d]))
        return sel.composite_targets(book,s.get(sel.month_start_key(d),{}),d)

    controls = []
    def observe(day,p):
        controls.append(dict(day=int(day),etf=p.etf.cash,sales=sum(p.etf.receivable.values()),
                             div=sum(p.etf.dividend_receivable.values()),shares=p.etf.shares.copy(),
                             usdt=p.perp.cash,qty=p.perp.qty.copy(),equity=p.statement(day)['equity']))
    r,o = sel.run_with_targets(m,target,start,END,capital=cap,observer=observe,
                               **{k:v for k,v in args.items() if k in ('delay','etf_kwargs','perp_kwargs')})
    events = [dict(book=b,**ev) for b,acc in [('etf',r.portfolio.etf),('perp',r.portfolio.perp)] for ev in acc.events]
    for name,obj in [('orders',r.fills),('events',events),('closing',controls),('decisions',o.decisions)]:
        with (path/f'{name}.jsonl').open('w',encoding='utf8',newline='\n') as f:
            for ix,row in enumerate(obj):
                f.write(json.dumps(dict(id=ix,date=str(DAYS[row['day']].date()),**row),
                                   default=as_native,allow_nan=False)+'\n')
    (path/'initial.json').write_text(json.dumps(dict(start=int(start),capital=cap,label=label)),encoding='utf8')
    print(label,r.equity.iloc[-1],flush=True)


if __name__=='__main__':
    with Pool(5) as p:
        p.map(export, sys.argv[1:] or ['K0','3K0','10K0',*JOBS])
