"""Draw the color figures from the V14 study's archived outputs."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, StrMethodFormatter
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
E = HERE.parent / '长版' / 'evidence'
S = HERE.parents[1] / 'runs' / 'v14-five-supplement-final'
RUN = HERE.parents[1] / 'runs' / 'a-v14-five-20261217T104830936330Z'
OUT = HERE / 'figs'
OUT.mkdir(exist_ok=True)
mpl.rcParams.update({'font.family': ['Times New Roman', 'SimSun'], 'font.size': 11,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .65,
    'axes.axisbelow': True, 'grid.color': '.83', 'grid.linewidth': .45,
    'xtick.major.size': 3, 'ytick.major.size': 3, 'pdf.fonttype': 42,
    'legend.frameon': False, 'legend.handlelength': 3.2, 'legend.columnspacing': 1.4})

def read(path):
    return pd.read_csv(path, index_col=0, parse_dates=True)

def axes(height=2.9):
    return plt.subplots(figsize=(8.55, height))[1]

def finish(ax, name):
    ax.figure.savefig(OUT / (name + '.pdf'), bbox_inches='tight', pad_inches=.045,
                      metadata={'CreationDate': None})
    plt.close(ax.figure)

def legend(ax):
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1), ncol=5, borderaxespad=.2)

def dates(ax):
    ticks = pd.date_range('2023-12-01', '2026-12-01', freq='6MS', tz='UTC')
    ax.set_xticks(ticks, [v.strftime('%Y.%m') for v in ticks])
    ax.set_xlim(ticks[0], ticks[-1])
    ax.grid(axis='y')

styles = ['-', (0,(6,2)), '-.', (0,(1,1.4)), (0,(9,2,2,2))]
blue, ochre, teal, purple, rust = '#245888', '#BF792C', '#178579', '#79609B', '#B34E38'
tones = [blue, ochre, teal, purple, rust]
markers = ['o', 's', '^', 'D', 'v']

def series(name, data, labels, pct=True):
    ax = axes()
    for i, (key,label) in enumerate(zip(data,labels,strict=True)):
        ax.plot(data.index, data[key], ls=styles[i], color=tones[i], lw=1.25 if not i else 1,
                marker=markers[i] if len(labels)>=3 else None, ms=4, mfc='white',
                markevery=(11*i+6,85), label=label, zorder=8-i)
        if name=='capital':
            ax.annotate(f'{data[key].iat[-1]:,.0f}',(data.index[-1],data[key].iat[-1]),
                        (6,0),textcoords='offset points',va='center')
    dates(ax)
    legend(ax)
    ax.yaxis.set_major_formatter(PercentFormatter(1,0) if pct else StrMethodFormatter('{x:,.0f}'))
    finish(ax,name)

nav = read(RUN/'curves.csv.gz')
sup = read(S/'nav.csv.gz')
mo = read(E/'monthly.csv')
sel = read(E/'selection.csv')
acct = read(E/'daily_check.csv')
d = nav.pct_change().iloc[1:]
np.testing.assert_allclose(sup.phase0, nav.joint, rtol=0, atol=1e-6)
np.testing.assert_allclose(mo,nav.resample('ME').last().pct_change().iloc[1:],atol=1e-12)
series('capital',nav[['joint','risk_parity','bstar']],['候选组合','风险平价','逐月基线 B*'],False)
series('mechanism',nav[['joint','no_selection','no_confirm']]/10000-1,['候选组合','去筛选','去两月确认'])
for family in 'TRXC':
    paths=sup.filter(regex='^'+family+'0[1-5]$')
    series('paths'+family,paths/10000-1,list(paths))
series('phase',sup[['phase'+str(i) for i in range(5)]]/10000-1,['原起点']+[f'偏移 {i} 天' for i in range(1,5)])
series('holdout',sup[['phase0','unfilled','parent']]/10000-1,['原组合','移除反转且不回填','恢复母组合'])
series('without',nav[['joint','without_GLD']]/10000-1,['原组合','黄金目标置零'])
series('state',nav[['joint','with_state']]/10000-1,['原组合','引入状态缩放'])
series('risk',pd.DataFrame({'actual':d.joint.rolling(60).std()*365**.5,'limit':.08},index=d.index),['滚动 60 日实现波动','预测波动目标'])
series('gross',acct[['exposure']],['日末毛名义敞口占权益比例'])
series('wallet',acct[['cash','pending']],['ETF 可用现金（美元）','待交收与其他应收（美元）'],False)
series('relative',d[['bstar','risk_parity','buy_hold']].rsub(d.joint,axis=0).cumsum(),['相对逐月基线','相对风险平价','相对买入持有'])

ax=axes(2.3)
m=100*mo.joint.to_numpy().reshape(3,12)
returns = mpl.colors.LinearSegmentedColormap.from_list('returns',[rust,'#FAFAF8',blue])
heat = ax.imshow(m,cmap=returns,norm=mpl.colors.TwoSlopeNorm(0,-2.5,4),aspect='auto')
for (i,j),v in np.ndenumerate(m):
    rgb = np.array(heat.to_rgba(v)[:3])
    luminance = ((rgb + .055) / 1.055)**2.4 @ [.2126,.7152,.0722]
    ax.text(j,i,f'{v:+.2f}',ha='center',va='center',color='white' if luminance<.18 else 'black',size=10)
ax.set_xticks(range(12),['12 月']+[f'{j} 月' for j in range(1,12)])
ax.xaxis.tick_top()
ax.set_yticks(range(3),['2023/24','2024/25','2025/26'])
ax.spines[:].set_visible(False)
ax.tick_params(length=0)
for k in range(1,12): ax.axvline(k-.5,color='white',lw=1.2)
for k in range(1,3): ax.axhline(k-.5,color='white',lw=1.2)
finish(ax,'months')

ax=axes(2.45)
dd=nav.joint/nav.joint.cummax()-1
ax.fill_between(dd.index,dd,0,color='#F3DED7')
ax.plot(dd.index,dd,lw=.9,color=rust)
ax.yaxis.set_major_formatter(PercentFormatter(1,0))
ax.axhline(-.04,ls='--',lw=.9,color='.3')
ax.annotate(dd.idxmin().strftime('%Y.%m.%d')+f'   {dd.min():.3%}',(dd.idxmin(),dd.min()),(-44,-18),textcoords='offset points')
ax.set_ylim(-.053,.001)
dates(ax)
finish(ax,'dd')

ax=axes(3)
pnl=pd.read_csv(E/'assets.csv',index_col=0).net_usd.sort_values()
ax.barh(range(len(pnl)),pnl,color=[blue if x>0 else rust for x in pnl],height=.52)
ax.axvline(0,lw=.6,color='black')
for i,v in enumerate(pnl):
    ax.text(v+(18 if v>=0 else -18),i,f'{v:+,.2f}',va='center',ha='left' if v>=0 else 'right')
ax.set_yticks(range(len(pnl)),[x.replace('USDT',' 永续') for x in pnl.index])
ax.set_xlim(-340,1470)
ax.set_xticks([])
ax.spines[:].set_visible(False)
ax.tick_params(length=0)
finish(ax,'assets')

ax=axes()
ax.stackplot(np.arange(36),sel.filter(like='weight_').values.T,colors=[blue,'#E2AF69',teal,'#CBDCEB'],
             labels=['趋势','反转','相对强弱','月界'],step='mid',edgecolor='white',lw=.4)
ax.set_xticks(range(0,36,5),[v.strftime('%Y.%m') for v in sel.index[::5]])
ax.set_ylim(0,1)
ax.set_xlim(0,35)
ax.yaxis.set_major_formatter(PercentFormatter(1,0))
legend(ax)
finish(ax,'allocation')

for name,values in [('cost',pd.read_csv(E/'cost.csv').cagr),('monthdiff',mo.joint-mo.bstar)]:
    ax=axes()
    x=np.arange(len(values))
    ax.bar(x,values,color=[blue if v>0 else rust for v in values],width=.55)
    ax.axhline(0,c='black',lw=.65)
    if name=='cost':
        for j,v in enumerate(values):
            ax.text(j,v+(.003 if v>=0 else -.003),f'{100*v:.2f}%',ha='center',va='bottom' if v>=0 else 'top')
        ax.set_ylim(-.046,.131)
        ax.set_xticks(x,[f'{j+1} 倍' for j in x])
    else:
        ax.set_xticks(x[::5],[v.strftime('%Y.%m') for v in mo.index[::5]])
    ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    ax.grid(axis='y')
    finish(ax,name)

ax=axes()
screen=pd.read_csv(E/'screen.csv')
ax.hist([screen.loc[screen.market==k,'delta_sr'] for k in ['etf','perp']],
        bins=np.arange(-4,1.1,.12),color=[blue,'#DDA25A'],edgecolor='white',lw=.25,label=['ETF','永续'])
ax.axvline(0,c='black',ls='--',lw=.85)
ax.grid(axis='y')
legend(ax)
finish(ax,'screen')

ax=axes()
fac=pd.read_csv(E/'overview.csv')
for j,(mk,code) in enumerate([('etf','R02'),('etf','M01'),('etf','X01'),('perp','R02')]):
    q=fac.query('market==@mk and factor==@code').sort_values('horizon')
    ax.plot(range(4),q.mean_rank_ic,ls=styles[j],color=tones[j],marker=markers[j],label=mk.upper()+' '+code,ms=5)
ax.grid(axis='y')
ax.set_xticks(range(4),['1 期','5 期','10 期','20 期'])
ax.axhline(0,color='black',lw=.7)
legend(ax)
finish(ax,'ic')

ax=axes(3.25)
q=pd.read_csv(E/'perturbations.csv',index_col=0)
ax.scatter(q.event_mdd*100,q.cagr*100,s=31,facecolor='#DFECF5',edgecolor=blue,linewidth=.85)
for k,label,offset in [('period=6','六日更新',(-58,1)),('period=4','四日更新',(-52,2)),('months=1','一月确认',(5,3))]:
    v=q.loc[k]
    ax.annotate(label,(v.event_mdd*100,v.cagr*100),xytext=offset,textcoords='offset points')
s=pd.read_csv(E/'scenarios.csv',index_col='name').loc['main']
ax.scatter(s.event_mdd*100,s.cagr*100,marker='*',s=158,color=rust,zorder=5)
ax.set_xlabel('事件回撤（%）')
ax.set_ylabel('年化净收益（%）')
ax.grid()
finish(ax,'neighbours')

# ---- 图：研究设计与证据链（第 2 页流程图）----
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch as _FAP
import matplotlib.font_manager as _fm
_fm.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
_f0,_ax=plt.subplots(figsize=(9.1,2.85),dpi=240); _ax.set_xlim(0,100); _ax.set_ylim(0,32); _ax.axis('off')
_INK='#193A57'; _TEAL='#0E7568'; _RUST='#A9472C'; _GREY='#637782'; _LINE='#C8D4DB'; _WASH='#F5F8FA'; _WHITE='#FFFFFF'
_ax.text(0.6,30.2,'研究设计与证据链',ha='left',va='center',fontsize=11,color=_INK,weight='bold')
_ax.text(99.4,30.2,'DATA  →  DECISION  →  EXECUTION  →  EVIDENCE',ha='right',va='center',fontsize=7.1,color=_GREY)
_ax.plot([0.6,99.4],[28.4,28.4],color=_LINE,lw=0.65)
_Y=18.0; _W=16.6; _POS=[0.6,20.6,40.6,60.6,80.6]
_stages=[('01','公开数据','Yahoo · SSGA · Binance','日线 · 分红 · 资金费'),
('02','公开策略池','四个家族 × 5 配置','T / R / X / C'),
('03','逐月筛选','24 月 · 四段验证','两月确认 · 弱信号裁剪'),
('04','组合构建','40% 等权 + 60% 逆波动','叠加 R12 永续袖套'),
('05','执行与账本','成本 · 风控 · 交收','双账户逐日对账')]
for (num,name,l1,l2),x in zip(_stages,_POS):
    cx=x+_W/2
    _ax.add_patch(FancyBboxPatch((x,_Y+5.9),2.7,2.5,boxstyle='round,pad=0,rounding_size=0.2',facecolor=_TEAL,edgecolor=_TEAL,lw=0,zorder=4))
    _ax.text(x+1.35,_Y+7.15,num,ha='center',va='center',fontsize=7.8,color=_WHITE,weight='bold',zorder=5)
    _ax.text(cx,_Y+6.7,name,ha='center',va='center',fontsize=10,color=_INK,weight='bold',zorder=4)
    _ax.text(cx,_Y+4.0,l1,ha='center',va='center',fontsize=7.9,color=_GREY,zorder=4)
    _ax.text(cx,_Y+1.8,l2,ha='center',va='center',fontsize=7.9,color=_GREY,zorder=4)
    _ax.plot([x,x+_W],[_Y+0.2,_Y+0.2],color=_LINE,lw=0.6,zorder=2)
for i in range(4):
    _ax.add_patch(_FAP((_POS[i]+_W+0.5,_Y+4.6),(_POS[i+1]-0.5,_Y+4.6),arrowstyle='-|>',mutation_scale=9,lw=0.85,color=_TEAL,shrinkA=0,shrinkB=0,zorder=3))
_EX=_POS[4]+_W/2
_ax.plot([_EX,_EX],[_Y+0.2,14.0],color=_RUST,lw=0.8,zorder=2)
_ax.plot([12,90],[14.0,14.0],color=_RUST,lw=0.8,zorder=2)
_ax.text(0.6,14.75,'',ha='left',va='center',fontsize=7.9,color=_RUST)
_EV=[(0.6,'历史六项','Sharpe · CAGR · 回撤 · Calmar'),(25.1,'主增量','对逐月 B* 的配对单侧下限'),
(49.6,'核心消融','去筛选经 Holm 校正过线'),(74.1,'随机与稳健','Null · 同换手 · 成本 · 容量')]
for x,t,s in _EV:
    cx=x+11.75
    _ax.add_patch(FancyBboxPatch((x,5.4),23.5,6.4,boxstyle='round,pad=0,rounding_size=0.2',facecolor=_WASH,edgecolor=_LINE,lw=0.65,zorder=3))
    _ax.text(cx,9.4,t,ha='center',va='center',fontsize=9.4,color=_INK,weight='bold',zorder=4)
    _ax.text(cx,7.2,s,ha='center',va='center',fontsize=7.8,color=_GREY,zorder=4)
    _ax.add_patch(_FAP((cx,14.0),(cx,11.8),arrowstyle='-|>',mutation_scale=9,lw=0.8,color=_RUST,shrinkA=0,shrinkB=0,zorder=3))
_ax.text(50,2.3,'下月重新筛选时，只使用决策日前已经完成的验证数据。',ha='center',va='center',fontsize=7.2,color=_GREY)
_f0.savefig(OUT/'design.pdf',bbox_inches='tight',pad_inches=0.045,metadata={'CreationDate':None}); plt.close(_f0)
