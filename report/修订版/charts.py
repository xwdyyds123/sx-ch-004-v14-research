"""Rebuild the five figures from the archived net series. No strategy or parameter search."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, font_manager
from matplotlib.ticker import PercentFormatter, StrMethodFormatter
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "figs"
OUT.mkdir(exist_ok=True)
RUN = HERE.parents[1] / "runs" / "a-v14-20261216T203013499463Z"
nav = pd.read_csv(RUN/"curves.csv.gz", index_col=0, parse_dates=True)
states = pd.read_csv(RUN/"states.csv", index_col=0, parse_dates=True)
sc = pd.read_csv(RUN/"scenarios.csv").set_index("name")
mo = nav.resample('ME').last().pct_change().iloc[1:]
r = nav.pct_change().iloc[1:]
assert len(nav)==1097 and len(mo)==36 and r.index.equals(states.index)
ink, teal, red, grey, gold = "#142F48", "#007769", "#B14A34", "#576E80", "#B07C25"
mpl.rcParams.update({"font.family":"Microsoft YaHei","axes.spines.top":False, "axes.spines.right":False,
    "axes.spines.left":False,"axes.spines.bottom":False,"xtick.major.size":0,"ytick.major.size":0,
    "text.color":ink,"xtick.color":grey,"ytick.color":grey,"font.size":10.5,"pdf.fonttype":42,
    "axes.axisbelow":True, "grid.color":"#DBE5E9","grid.linewidth":.65})
font_manager.findfont("Microsoft YaHei", fallback_to_default=False)

def save(name):
    plt.savefig(OUT/(name+".pdf"),bbox_inches="tight",pad_inches=.04,metadata={"CreationDate":None})
    plt.close()

def dates(ax):
    ticks = pd.date_range('2023-12-01', '2026-12-01',freq='6MS',tz="UTC")
    ax.set_xticks(ticks, [t.strftime('%Y.%m') for t in ticks])
    ax.set_xlim(ticks[0],ticks[-1])
    ax.grid(axis="y")

fig,ax=plt.subplots(figsize=(8.8,3.12))
for key,label,color,weight in [('joint','候选组合',teal,1.65),('risk_parity','风险平价',gold,1.05),('bstar','逐月基线 B*',ink,1.1)]:
    ax.plot(nav.index,nav[key],color=color,lw=weight,label=label)
    ax.annotate(f'{nav[key].iat[-1]:,.0f}',(nav.index[-1],nav[key].iat[-1]),(6,0),textcoords='offset points',color=color,va='center')
dates(ax)
ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
ax.legend(loc='upper left',ncol=3,frameon=False,bbox_to_anchor=(0,1.17),borderaxespad=0)
save("capital")

fig,ax=plt.subplots(figsize=(8.8,2.36))
values=100*mo.joint.to_numpy().reshape(3,12)
ax.imshow(values,cmap=LinearSegmentedColormap.from_list('returns',[red,'#F7F7F3',teal]),vmin=-4,vmax=4,aspect='auto')
for (i,j), value in np.ndenumerate(values):
    ax.text(j,i,f'{value:+.2f}',ha='center',va='center',color='white' if abs(value)>2.35 else ink,fontsize=10)
ax.set_xticks(range(12),["12 月"]+[f'{i} 月' for i in range(1,12)])
ax.xaxis.tick_top()
ax.set_yticks(range(3),["2023/24","2024/25","2025/26"])
for k in range(1,12):ax.axvline(k-.5,color="white",lw=2)
for k in range(1,3):ax.axhline(k-.5,color="white",lw=2)
save("months")

fig,ax=plt.subplots(figsize=(8.8,2.3))
dd=nav.joint/nav.joint.cummax()-1
ax.fill_between(dd.index,dd,0,color='#F6E4DE')
ax.plot(dd.index,dd,lw=1,color=red)
ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
ax.axhline(-.04,ls='--',lw=.9,color=grey)
ax.annotate('4 月 8 日    −3.996%',(dd.idxmin(),dd.min()),(-23,-23),textcoords='offset points',color=red)
ax.set_ylim(-.051,.001)
dates(ax)
save('dd')

fig,ax=plt.subplots(figsize=(8.8,2.85))
pnl=pd.read_csv(RUN/"assets.csv",index_col=0).net_usd.sort_values()
ax.barh(range(len(pnl)),pnl,color=[teal if x>0 else red for x in pnl],height=.56)
ax.axvline(0,lw=.7,color=ink)
for i,v in enumerate(pnl):
    ax.text(v+(18 if v>=0 else -18),i,f'{v:+,.2f}',va='center',ha='left' if v>=0 else 'right',fontsize=10)
ax.set_yticks(range(len(pnl)),[x.replace('USDT',' 永续') for x in pnl.index])
ax.set_xlim(-340,1470)
ax.set_xticks([])
save('assets')

fig,ax=plt.subplots(figsize=(8.8,2.65))
for col,label,c in [('joint','候选组合',teal),('no_selection','去筛选',ink),('no_confirm','去两月确认',gold)]:
    x=nav[col]/nav[col].iat[0]-1
    ax.plot(nav.index,x*100,label=label,color=c,lw=1.45)
dates(ax)
ax.yaxis.set_major_formatter(PercentFormatter(100,0))
ax.legend(frameon=False,ncol=3,loc='upper left',bbox_to_anchor=(0,1.19),borderaxespad=0)
save("mechanism")

# Keep supporting calculations machine readable alongside the drawings.
data=r[['joint','bstar','with_state']].join(states)
table=data.groupby(['high_vol','directional']).agg(days=('joint','size'),main=('joint','mean'),
    star=('bstar','mean'),state_variant=('with_state','mean'))
table.to_csv(HERE/'state_daily.csv')
mo[['joint','bstar','no_selection','no_adaptive','no_confirm']].to_csv(HERE/'monthly.csv')
print(table.round(7))
