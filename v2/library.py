"""The V1 catalogue plus 72 frozen hypotheses. All arrays use prior completed bars."""
import numpy as np
import pandas as pd
from factors import CATALOG, calculate, ratio


def library(bars,market,available):
    x = calculate(bars,market,available)
    info = {k:CATALOG.loc[k].to_dict() for k in x}
    c,o,h,l,q = [bars[k] for k in ('close','open','high','low','turnover')]
    q = q.where(q>0)
    r = c.pct_change(fill_method=None)
    a = r.abs()
    gap = o/c.shift()-1
    intraday = c/o-1
    spread = (h-l)/c
    std = r.rolling(20).std()
    ma = c.rolling(20).mean()
    dv = np.log(q).diff()
    lower = r.clip(upper=0)
    def add(key,name,formula,values,risk=False,scope='both',mode='TS'):
        if key in x:
            raise ValueError(key)
        x[key] = values.replace([np.inf,-np.inf],np.nan)
        info[key] = dict(name=name,formula=formula,scope=scope,mode=mode,
                         target='risk' if risk else 'return',
                         hypothesis='数值越高，预期未来波动越大' if risk else '数值越高，预期未来收益越高')
    for j,n in enumerate((5,60,120),5):
        add(f'M{j:02d}',f'{n}期动量',f'C/C[-{n}]-1',c/c.shift(n)-1)
    add('M08','加速度','r10-r10[-10]',c/c.shift(10)-c.shift(10)/c.shift(20))
    add('M09','波动调整动量','r20/sd20(r)',ratio(c/c.shift(20)-1,std))
    add('M10','隔夜方向','sum20(log(O/C[-1]))',np.log(o/c.shift()).rolling(20).sum())
    for j,n in enumerate((2,3,5),5):
        add(f'R{j:02d}',f'{n}期反转',f'1-C/C[-{n}]',1-c/c.shift(n))
    add('R08','盘中回补','1-C/O',-intraday)
    add('R09','跳空回补','1-O/C[-1]',-gap)
    add('R10','中值偏离','(median20(C)-C)/sd20(C)',ratio(c.rolling(20).median()-c,c.rolling(20).std()))
    add('R11','区间超跌','(max14(H)-C)/(max14(H)-min14(L))',
        ratio(h.rolling(14).max()-c,h.rolling(14).max()-l.rolling(14).min()))
    add('R12','异常冲击','-r/sd20(r)[-1]',ratio(-r,std.shift()))
    for j,n in enumerate((5,60),5):
        add(f'V{j:02d}',f'{n}期波动',f'sd{n}(r)',r.rolling(n).std(),True)
    add('V07','波动扩张','sd5(r)/sd60(r)',ratio(r.rolling(5).std(),r.rolling(60).std()),True)
    add('V08','波动的不稳定度','sd20(sd20(r))',std.rolling(20).std(),True)
    add('V09','隔夜波动','sd20(O/C[-1]-1)',gap.rolling(20).std(),True)
    add('V10','盘中波动','sd20(C/O-1)',intraday.rolling(20).std(),True)
    add('L05','成交额加权偏离','C/sum20(CQ)*sum20(Q)-1',ratio(c*q.rolling(20).sum(),(c*q).rolling(20).sum())-1)
    add('L06','放量回补','-r*Q/mean20(Q)',ratio(-r*q,q.rolling(20).mean()))
    add('L07','累积收盘压力','sum20((2C-H-L)Q/(H-L))/sum20(Q)',
        ratio((ratio(2*c-h-l,h-l)*q).rolling(20).sum(),q.rolling(20).sum()))
    add('L08','放量波动','corr20(abs(r),dlogQ)',a.rolling(20).corr(dv),True)
    add('L09','成交额增速','mean5(Q)/mean60(Q)',ratio(q.rolling(5).mean(),q.rolling(60).mean()),True)
    add('L10','量价方向差','mean10(sign(r)*sign(dlogQ))',(np.sign(r)*np.sign(dv)).rolling(10).mean())
    add('T05','均线斜率','mean20(C)/mean20(C)[-10]-1',ma/ma.shift(10)-1)
    add('T06','均线多头排列','sign(MA5-MA20)+sign(MA20-MA60)',
        np.sign(c.rolling(5).mean()-ma)+np.sign(ma-c.rolling(60).mean()))
    add('T07','区间方向','(C-min60(L))/(max60(H)-min60(L))',
        ratio(c-l.rolling(60).min(),h.rolling(60).max()-l.rolling(60).min()))
    add('T08','趋势一致度','mean20(sign(C-MA20))',np.sign(c-ma).rolling(20).mean())
    illiq = ratio(a,q)
    add('Q01','短期非流动性','mean5(abs(r)/Q)',illiq.rolling(5).mean(),True)
    add('Q02','流动性恶化','mean5(ILLIQ)/mean60(ILLIQ)',ratio(illiq.rolling(5).mean(),illiq.rolling(60).mean()),True)
    add('Q03','振幅成交额比','mean20((H-L)/C/Q)',ratio(spread,q).rolling(20).mean(),True)
    add('Q04','成交额不稳定度','sd20(Q)/mean20(Q)',ratio(q.rolling(20).std(),q.rolling(20).mean()),True)
    add('Q05','成交额萎缩','-dlogQ',-dv,True)
    add('Q06','成交额集中度','max20(Q)/sum20(Q)',ratio(q.rolling(20).max(),q.rolling(20).sum()),True)
    add('Q07','下跌流动性压力','mean20(-min(r,0)/Q)',ratio(-lower,q).rolling(20).mean(),True)
    add('Q08','交易成本代理','median20((H-L)/C)',spread.rolling(20).median(),True)
    add('S01','方向持续性','corr60(r,r[-1])',r.rolling(60).corr(r.shift()))
    add('S02','绝对波动持续性','corr60(abs(r),abs(r[-1]))',a.rolling(60).corr(a.shift()),True)
    add('S03','趋势放大','abs(sum20(r))/sum20(abs(r))',ratio(r.rolling(20).sum().abs(),a.rolling(20).sum()),True)
    add('S04','近期振幅放大','mean5(range)/mean60(range)',ratio(spread.rolling(5).mean(),spread.rolling(60).mean()),True)
    add('S05','方向切换率','mean20(sign(r)!=sign(r[-1]))',(r*r.shift()<0).astype(float).where(r.shift().notna()).rolling(20).mean(),True)
    add('S06','波动相对位置','pctRank120(sd20(r))',std.rolling(120).rank(pct=True),True)
    add('S07','低波动趋势','sum20(r)/sd60(r)',ratio(r.rolling(20).sum(),r.rolling(60).std()))
    add('S08','上下行强弱','mean60(max(r,0))/mean60(-min(r,0))',
        ratio(r.clip(lower=0).rolling(60).mean(),-lower.rolling(60).mean()))
    add('K01','左尾冲击','-min20(r)',-r.rolling(20).min(),True)
    add('K02','右尾冲击','max20(r)',r.rolling(20).max(),True)
    add('K03','负偏度','-skew60(r)',-r.rolling(60).skew(),True)
    add('K04','厚尾','kurt60(r)',r.rolling(60).kurt(),True)
    add('K05','在险分位','-quantile60(r,.05)',-r.rolling(60).quantile(.05),True)
    add('K06','近期回撤','1-C/max60(C)',1-c/c.rolling(60).max(),True)
    add('K07','尾部冲击频率','mean60(abs(r)>2*sd20(r)[-1])',
        (a>2*std.shift()).astype(float).where(std.shift().notna()).rolling(60).mean(),True)
    add('K08','下行方差占比','sum60(min(r,0)^2)/sum60(r^2)',
        ratio(lower.pow(2).rolling(60).sum(),r.pow(2).rolling(60).sum()),True)
    if market=='perp':
        f,g = bars['funding'],bars['gap']
        for j,n in enumerate((3,7,14),5):
            add(f'F{j:02d}',f'{n}期资金费反向',f'-mean{n}(fund)',-f.rolling(n).mean(),scope=market)
        add('F08','费率变化','-diff(fund)',-f.diff(),scope=market)
        add('F09','费率波动','sd20(fund)',f.rolling(20).std(),True,market)
        add('F10','偏差反转','-mean5(gap)',-g.rolling(5).mean(),scope=market)
        add('F11','偏差波动','sd20(gap)',g.rolling(20).std(),True,market)
        add('F12','价格与费率背离','-corr20(r,fund)',-r.rolling(20).corr(f),scope=market)
    else:
        for j,n in enumerate((5,20,60),5):
            add(f'X{j:02d}',f'{n}期相对强弱',f'rank(C/C[-{n}])',
                (c/c.shift(n)).rank(axis=1,pct=True),scope=market,mode='XS')
        add('X08','截面反转','rank(-r)',(-r).rank(axis=1,pct=True),scope=market,mode='XS')
        peer = lambda z: z.rsub(z.sum(axis=1,min_count=len(z.columns)),axis=0)/(len(z.columns)-1)
        add('A05','同伴周收益','peerMean(r5)',peer(c/c.shift(5)-1),scope=market)
        add('A06','同伴中期收益','peerMean(r60)',peer(c/c.shift(60)-1),scope=market)
        add('A07','同伴风险','peerMean(sd20(r))',peer(std),True,market)
        add('A08','同伴下跌压力','peerMean(-min(r,0))',peer(-lower),True,market)
        add('A09','同伴相对回补','peerMean(r5)-r5',peer(c/c.shift(5)-1)-(c/c.shift(5)-1),scope=market)
        add('A10','同伴量能','peerMean(dlogQ)',peer(dv),True,market)
    return x,pd.DataFrame.from_dict(info,orient='index').rename_axis('factor')
