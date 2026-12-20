"""Post-hoc R02 example. Non-overlapping lag-5 observations per phase, no orders or tuning."""
from pathlib import Path
import pandas as pd
from factors import calculate, labels
from run_diagnostics import inputs
from market import Market


def main():
    rows = []
    for market,(bars,avail,price,execution,known) in inputs(Market.load()).items():
        if market=='etf':
            # Even on early-close days the regular opening time stays 09:30 New York.
            execution = pd.Series(price.index.tz_localize(None).normalize().tz_localize('America/New_York')
                                  +pd.Timedelta(hours=9,minutes=30),index=price.index).dt.tz_convert('UTC')
            if not (execution.dt.tz_convert('America/New_York').dt.hour==9).all():
                raise ValueError('local opening hour')
        x = calculate(bars,market,avail)['R02']
        y = labels(price,execution,known,5,pd.Timestamp('2026-12-01',tz='UTC'))['return']
        y = y.loc['2023-12':]
        for phase in range(5):
            phase_y = y.iloc[phase::5]
            for asset in y:
                paired = pd.concat([x[asset].reindex(phase_y.index),phase_y[asset]],axis=1).dropna()
                rank = paired.rank().corr().iloc[0,1]
                rows.append(dict(market=market,factor='R02',horizon=5,asset=asset,phase=phase,
                                 n=len(paired),rank_ic=rank))
    df = pd.DataFrame(rows)
    dest = Path('diagnosis')
    dest.mkdir(exist_ok=True)
    df.to_csv(dest/'r02-five-step.csv',index=False)
    print(df.groupby(['market','asset']).rank_ic.agg(['mean','min','max']))
    print(df.groupby(['market','phase']).rank_ic.mean())


if __name__=='__main__':
    main()
