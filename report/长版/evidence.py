"""Generate long-report exhibits and audit extracts from fixed local archives."""
import json, sys, hashlib
from pathlib import Path
from itertools import groupby
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.colors import LinearSegmentedColormap
from shutil import copyfile
H=Path(__file__).resolve().parent
ROOT=H.parents[1]
sys.path.insert(0,str(ROOT))
from v3.study import primary_market
from v1_baselines import schedules
from v2.kernel import simulator
from v2.selection import allocations,pick
from v1_search import SPANS
from v6.policy import reversal,combine
from v14.policy import select
from market import SCORE,DAYS,DIV,SPLIT,CLOSE,PX,SESSION,OPEN
from task7_analysis import dsr_stats
P=ROOT/'runs/a-v14-five-20261217T104830936330Z'
HIST=P/'history'
V=ROOT/'runs/v4-20261216T145231Z-acb063ed/factors'
OLD=P
S=ROOT/'runs/v14-five-supplement-final'
E=H/'evidence'
F=ROOT/'dist'/'long-diagnostics'
E.mkdir(exist_ok=True)
F.mkdir(exist_ok=True,parents=True)
def read(f):return pd.read_csv(f,index_col=0,parse_dates=True)
def save(name,frame):
    frame.to_csv(E/(name+'.csv'))
def rows(name,data):
    lines=[' & '.join(map(str,row))+r'\\' for row in data]
    (E/(name+'.tex')).write_text('\n'.join(lines)+'\n',encoding='utf8')
def pct(x):return f'{x*100:.2f}'
def num(x):return f'{x:.3f}'
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
for rel,expected in json.loads((P/'hashes.json').read_text()).items():
    if digest(ROOT/rel)!=expected:
        raise ValueError(rel)
nav=read(P/'curves.csv.gz')
d=nav.pct_change().iloc[1:]
t=read(P/'main.csv.gz')
mo=nav.resample('ME').last().pct_change().iloc[1:]
s=pd.read_csv(P/'scenarios.csv').set_index('name')
a=pd.read_csv(S/'metrics.csv').set_index('trial')
sup=read(S/'nav.csv.gz')
r=sup.pct_change().iloc[1:]
assert d.index.equals(t.index) and d.index.equals(r.index)
raw=read(HIST/'returns.csv.gz')
cat=pd.read_csv(HIST/'catalog.csv',index_col=0)
_sens={}
for nm,x in [('all_nonconstant',raw),('distinct_paths',raw[cat.canonical.dropna().unique()])]:
    res=dsr_stats(d.joint,x)
    _sens[nm]=res
    print('DSR',nm,{k:round(float(v),6) for k,v in res.items()})
save('daily_check',t[['cash','pending','perp','funding','nav','exposure','scale']])
save('monthly',mo)
year=d.index.year+(d.index.month==12)
yr=(1+d).groupby(year).prod()-1
save('years',yr)
save('correlation',d.corr())
for family in 'TRXC':
    rows('pool'+family,[(k,num(v.sharpe),pct(v.cagr),pct(v.event_mdd),f'{v.turnover:.2f}',int(v.fills))
                            for k,v in a.iterrows() if k.startswith(family)])
rows('phase',[(j,num(v.sharpe),pct(v.cagr),pct(v.event_mdd),f'{v.turnover:.2f}',int(v.fills))
              for j,v in enumerate(a.iloc[20:25].itertuples())])
apy=(1+r).groupby(year).prod()-1
save('supplement_years',apy)
rows('phaseyear',[(j,*[pct(x) for x in apy['phase'+str(j)]]) for j in range(5)])
q=s.loc[s.index.str.contains('=')].copy()
assert len(q)==28 and (q.cagr>0).all() and (q.delta_sr>0).all()
save('perturbations',q)
for i in range(2):
    rows('pert'+str(i),[(k.replace('_',r'\_'),num(v.sharpe),pct(v.cagr),pct(v.event_mdd),num(v.delta_sr))
                       for k,v in q.iloc[14*i:14*(i+1)].iterrows()])
cost=pd.concat([s.loc[['main','cost2']],a.loc[['cost3','cost4','cost5','cost6']]])[['cagr','sharpe','event_mdd','delta_sr','turnover','fills']]
save('cost',cost)
rows('cost',[(j+1,pct(v.cagr),pct(v.event_mdd),num(v.sharpe),num(v.delta_sr),int(v.fills)) for j,v in enumerate(cost.itertuples())])
for j in range(3):
    rows('monthly'+str(j),[(k.strftime('%Y.%m'),*[pct(v[c]) for c in ['joint','bstar','risk_parity','no_selection','no_confirm']])
                          for k,v in mo.iloc[12*j:12*(j+1)].iterrows()])
fac=pd.read_csv(ROOT/'factor-overview.csv')
summary=pd.read_csv(ROOT/'factor-monthly-summary.csv.gz')
defs=pd.read_csv(ROOT/'factors.csv').set_index('id')
for ix,mkt in enumerate(['etf','perp']):
    sub=fac[fac.market==mkt]
    table=sub.pivot(index='factor',columns='horizon',values='mean_rank_ic')
    for j in range(2):
        rows('ic'+str(ix)+str(j),[(k,defs.loc[k,'name'],*[num(y) for y in v]) for k,v in table.iloc[j*14:(j+1)*14].iterrows()])
    imp=pd.read_csv(ROOT/('factor-redundancy-pairs-'+mkt+'.csv'))
    rows('redundant'+str(ix),[(x.factor_a,x.factor_b,num(x.median_abs_spearman)) for x in imp.head(5).itertuples()])
for j in range(2):
    rows('defs'+str(j),[(k,x['name'],x['formula'].replace(';',',').replace('^2','$^2$')) for k,x in defs.iloc[j*16:(j+1)*16].iterrows()])
fsel=[('etf','R02'),('etf','M01'),('etf','X01'),('perp','R02'),('perp','F01'),('perp','M01')]
irows=[]
for market,k in fsel:
    tmp=summary.query("market==@market and factor==@k and horizon==5")
    irows.append([market.upper(),k,num(tmp.mean_ic.mean()),num(tmp.mean_rank_ic.mean()),num(tmp.icir.median()),(tmp.mean_rank_ic>0).sum()])
rows('icir',irows)
m=primary_market()
pool,other=schedules(m)
run=simulator(m)
held,prev={},{}
selected=[]
parent=np.zeros_like(pool['T01'])
for i,j in SPANS:
    if i<SCORE:continue
    detail=[]
    top,_,rets,exp=pick(run,pool,i,False,detail)
    scores={x[1]:x[-1] if rets[x[1]].std()>0 else np.nan for x in detail}
    held={f:held[f] if f in held and held[f]!=c and prev.get(f)!=c else c for f,c in top.items()}
    prev=top
    live=[c for c in held.values() if scores[c]>=.25] or list(held.values())
    inv=allocations(np.array([rets[c] for c in live]),np.array([exp[c] for c in live]))['C']
    weights={c:.4/len(live)+.6*inv[k] for k,c in enumerate(live)}
    for c,wt in weights.items():parent[i:j]+=wt*pool[c][i:j]
    selected.append(dict(month=DAYS[i],**{f:next((c for c in live if c.startswith(f)),'') for f in 'TRXC'},
                     **{'weight_'+f:weights.get(held.get(f),0) for f in 'TRXC'}))
sig=reversal(m)
np.testing.assert_allclose(combine(parent,sig),select(run,pool,sig)['joint'],atol=1e-12,rtol=0)
sel=pd.DataFrame(selected).set_index('month')
save('selection',sel)
print(sel.head(3).to_string(),sel.iloc[:,:4].ne('').sum().to_dict())
print('raw',parent[DAYS.get_loc('2024-01-02')],sig[DAYS.get_loc('2024-01-02')])
for j in range(2):
    rows('sel'+str(j),[(k.strftime('%Y.%m'),*[v[f]+' / '+f'{v["weight_"+f]*100:.1f}' if v[f] else '--' for f in 'TRXC'])
                          for k,v in sel.iloc[18*j:18*(j+1)].iterrows()])
# Perpetual position cash flows. Attribute closing of the old side before opening the new side.
pnl=[]
for h,asset in enumerate(m.ids[:2]):
    held=0.
    flows=np.zeros((2,3))
    for day,rec in enumerate(t.itertuples(),SCORE):
        q=getattr(rec,'qty_'+asset)
        px=getattr(rec,'px_'+asset)
        fee=getattr(rec,'fee_'+asset)
        new=round(held+q,10)
        for side,sign in enumerate([1,-1]):
            oldpos=sign*max(0,sign*held)
            newpos=sign*max(0,sign*new)
            flows[side,0]-=(newpos-oldpos)*px
            flows[side,1]+=fee*abs(newpos-oldpos)/abs(q) if q else 0.
            flows[side,2]+=oldpos*m.funding[day,0,h]*m.marks[day-1,-1,h]+sum(newpos*m.funding[day,b,h]*m.marks[day,b-1,h] for b in [32,64])
        held=new
    for side,(gross,fees,charges) in zip(['long','short'],flows):
        pnl.append(dict(asset=asset,side=side,gross=gross,fees=fees,funding=charges,net=gross-fees-charges))
sides=pd.DataFrame(pnl)
save('sides',sides)
attr=pd.read_csv(P/'assets.csv',index_col=0).net_usd
np.testing.assert_allclose(sides.groupby('asset').net.sum()*m.fx[-1],attr.iloc[:2],atol=1e-6)
rows('sides',[(x.asset[:3],('多头' if x.side=='long' else '空头'),*[f'{z:,.2f}' for z in [x.gross,x.fees,x.funding,x.net]]) for x in sides.itertuples()])
print(sides.round(3).to_string(index=False),m.fx[-1])
print('asset',attr.iloc[:2].sum(),attr.iloc[2:].sum())
print('main vs star',d.joint.corr(d.bstar),d.joint.cov(d.buy_hold)/d.buy_hold.var(),d.joint.corr(d.buy_hold))
print('monthly',mo.joint[mo.joint>0].mean(),mo.joint[mo.joint<0].mean(),mo.joint.median())
print('bands',t.exposure.quantile([.1,.5,.9]))

# Diagnostics only. Group dates without resetting the historical book.
states=read(P/'states.csv')
state=d[['joint','bstar','with_state']].join(states).groupby(['high_vol','directional']).mean()*10000
save('states_bp',state)
print('icir',irows)
print('state',state.round(3))
print('cost',cost.round(4))
print('winners', pd.read_csv(P/'bstar_monthly.csv.gz').query("scenario=='main'").chosen.value_counts())
print('fees',t.filter(like='fee').sum().round(3))
print('gaps',t.loc['2024-01-02',['cash','pending','nav']])
print('best',d.groupby(year).apply(lambda x:(x.joint-x.bstar).mean()*365).values)
print('beta',d.joint.std()*365**.5,d.bstar.std()*365**.5,d.buy_hold.std()*365**.5)
print('active',sel.iloc[:,:4].ne('').sum(axis=1).value_counts().to_dict())
print('count',len(list(E.iterdir())))
ink,teal,red,grey,gold='#153650','#087866','#AE472F','#546A7A','#AA7023'
mpl.rcParams.update({'font.family':'Microsoft YaHei','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0,'text.color':ink,'xtick.color':grey,
    'ytick.color':grey,'font.size':10.5,'pdf.fonttype':42,'axes.axisbelow':True,'grid.color':'#DBE5E9','grid.linewidth':.65})
def start(height=2.8):
    return plt.subplots(figsize=(8.5,height))[1]
def done(name):
    plt.savefig(F/(name+'.pdf'),bbox_inches='tight',pad_inches=.05,metadata={'CreationDate':None})
    plt.close()
def legend(ax):
    ax.legend(ncol=5,frameon=False,loc='lower left',bbox_to_anchor=(0,1.01),borderaxespad=0)
def date(ax):
    ticks=pd.date_range('2023-12-01','2026-12-01',freq='6MS',tz='UTC')
    ax.set_xticks(ticks,[v.strftime('%Y.%m') for v in ticks])
    ax.set_xlim(ticks[0],ticks[-1]);ax.grid(axis='y')
def series(name,data,labels,percent=True):
    ax=start()
    for k,(col,label) in enumerate(zip(data,labels)):
        ax.plot(data.index,data[col],lw=1.3,color=[teal,ink,gold,red,grey][k],label=label)
    date(ax); legend(ax)
    if percent:ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    done(name)
for f in 'TRXC':
    sub=sup[[k for k in sup if k.startswith(f)]]
    series('paths'+f,sub/10000-1,list(sub))
series('phase',sup.iloc[:,20:25]/10000-1,['原起点','偏移 1 天','偏移 2 天','偏移 3 天','偏移 4 天'])
series('holdout',sup[['phase0','unfilled','parent']]/10000-1,['原组合','移除反转且不回填','恢复母组合'])
series('without',nav[['joint','without_GLD']]/10000-1,['原组合','黄金目标置零'])
series('state',nav[['joint','with_state']]/10000-1,['原组合','引入状态缩放'])
series('risk',pd.DataFrame({'actual':d.joint.rolling(60).std()*365**.5,'limit':.08},index=d.index),['滚动 60 日实现波动','预测波动目标'])
series('gross',t[['exposure']],['日末毛名义敞口占权益比例'])
series('wallet',t[['cash','pending']],['ETF 可用现金（美元）','待交收与其他应收（美元）'],False)
series('relative',d[['bstar','risk_parity','buy_hold']].rsub(d.joint,axis=0).cumsum(),['相对逐月基线','相对风险平价','相对买入持有'])
ax=start()
ax.stackplot(np.arange(36),sel.iloc[:,4:].values.T,colors=[teal,gold,ink,'#91B5C8'],labels=['趋势','反转','相对强弱','月界'],step='mid')
ax.set_xticks(range(0,36,5),[v.strftime('%Y.%m') for v in sel.index[::5]])
ax.set_ylim(0,1);ax.set_xlim(0,35);ax.yaxis.set_major_formatter(PercentFormatter(1,0));legend(ax);done('allocation')
ax=start()
ax.bar(np.arange(1,7),cost.cagr,color=[teal if c>0 else red for c in cost.cagr],width=.44)
ax.axhline(0,c=ink,lw=.7)
for n,v in enumerate(cost.cagr,1):
    ax.text(n,v+(.003 if v>=0 else -.003),f'{100*v:.2f}%',ha='center',va='bottom' if v>=0 else 'top')
ax.set_ylim(-.046,.131);ax.grid(axis='y');ax.yaxis.set_major_formatter(PercentFormatter(1,0))
ax.set_xticks(range(1,7),[str(n)+' 倍' for n in range(1,7)]);done('cost')
ax=start(3.1)
x=pd.read_csv(V/'increment.csv')
for label,color,nm in [('etf',ink,'ETF'),('perp',teal,'永续')]:
    ax.hist(x.loc[x.market==label,'delta_sr'],bins=np.arange(-4,1.1,.12),alpha=.68,color=color,label=nm)
ax.axvline(0,c=red,lw=1.1);ax.grid(axis='y');legend(ax);done('screen')
print('hist min max',x.delta_sr.min(),x.delta_sr.max())
ax=start(3)
for j,(mk,code) in enumerate(fsel[:3]+[fsel[3]]):
    a1=fac.query('market==@mk and factor==@code')
    ax.plot(range(4),a1.mean_rank_ic,'o-',color=[teal,red,gold,ink][j],label=mk.upper()+' '+code,ms=5)
ax.grid(axis='y');ax.set_xticks(range(4),['1 期','5 期','10 期','20 期']);ax.axhline(0,color=grey,lw=.7);legend(ax);done('ic')
ax=start()
x=np.arange(36)
diff=mo.joint-mo.bstar
ax.bar(x,diff,color=[teal if v>0 else red for v in diff],width=.68)
ax.axhline(0,c=grey,lw=.7);ax.set_xticks(x[::5],[v.strftime('%Y.%m') for v in mo.index[::5]])
ax.yaxis.set_major_formatter(PercentFormatter(1,0));ax.grid(axis='y');done('monthdiff')
ax=start(3.4)
qq=pd.read_csv(E/'perturbations.csv',index_col=0).sort_values('delta_sr')
ax.scatter(qq.event_mdd*100,qq.cagr*100,s=35,color=teal,alpha=.62,edgecolors='none')
for k,label,offset in [('period=6','六日更新',(-58,1)),('period=4','四日更新',(-52,2)),('months=1','一月确认',(4,3))]:
    v=qq.loc[k]
    ax.annotate(label,(v.event_mdd*100,v.cagr*100),xytext=offset,textcoords='offset points',color=ink)
ax.scatter([s.loc['main','event_mdd']*100],[s.loc['main','cagr']*100],marker='*',s=160,color=red)
ax.set_xlabel('事件回撤（%）');ax.set_ylabel('年化净收益（%）');ax.grid();done('neighbours')
rnd=pd.read_csv(OLD/'randomized/summary.csv')
rows('rnd',[(int(x.seed),int(x.null_ge),int(x.generated),int(x.valid),int(x.ge),f'{x.p:.4f}') for x in rnd.itertuples()])
tests=pd.read_csv(P/'paired.csv')
for j,c in enumerate(['no_selection','no_adaptive','no_confirm','bstar']):
    tab=tests.query('control==@c')
    rows('test'+str(j),[(int(k),pct(g.lower.min()),pct(g.lower.max()),f'{g.p.min():.4f}',f'{g.p.max():.4f}',int(g.passed.sum())) for k,g in tab.groupby('block')])
# Human-readable data sheets for reviewers.
for tag,src in [('scenarios',P/'scenarios.csv'),('paired',P/'paired.csv'),('assets',P/'assets.csv'),('factors',ROOT/'factors.csv'),
                ('overview',ROOT/'factor-overview.csv'),('history_index',HIST/'catalog.csv'),('trial_index',ROOT/'v14-results/trials.csv'),
                ('dsr',HIST/'sensitivity.json'),('migration',OLD/'migration/migration.csv'),('random',OLD/'randomized/summary.csv'),
                ('screen',V/'increment.csv'),('config',ROOT/'A-priority.json')]:
    copyfile(src,E/(tag+src.suffix))
