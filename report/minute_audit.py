"""Recalculate volume windows and independently check main paired bootstrap by direct indexing."""
import numpy as np
import pandas as pd
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from report.minute_check import BASE,primary_market,END_SLOT,duckdb


def audit(out):
    out.mkdir(parents=True)
    a = pd.read_csv(BASE/"L3/sessions.csv")
    a = a[a.scored & (a.status=="used")].copy()
    a["cutoff"] = (primary_market().calendar[a.d,END_SLOT]+1)*15
    a["utc_day"] = pd.to_datetime(a.date).dt.date
    con = duckdb.connect(config={"threads":2})
    con.register("accepted",a)
    z = con.execute("""WITH u AS (SELECT symbol,ts at time zone 'UTC' AS t,volume FROM read_parquet(?))
        SELECT d,asset,sum(volume) AS utc_total,
        sum(volume) filter(where date_part('hour',t)*60+date_part('minute',t)=cutoff) AS next_minute
        FROM u JOIN accepted ON u.symbol=accepted.asset AND cast(t AS date)=accepted.utc_day
        GROUP BY d,asset""",[str(BASE/"minutes/*.parquet")]).df()
    a = a.merge(z,on=["d","asset"],validate="one_to_one",how="left")
    assert a.utc_total.notna().all()
    a["with_close"] = a.vol+a.next_minute.fillna(0)
    a[["date","asset","vol","day_vol","next_minute","with_close","utc_total"]].to_csv(
        out/"volume_windows.csv",index=False)
    for field in ("vol","with_close","utc_total"):
        diff = a[field]/a.day_vol-1
        print(field,(diff.abs()>.01).sum(),diff.abs().median())
    rows = []
    for mode in ("control","minute"):
        folder = BASE/"L3-paired"/mode
        x = pd.read_csv(folder/"nav.csv.gz",index_col=0,parse_dates=True).pct_change().iloc[1:]
        names = ["no_selection","no_adaptive","no_confirm","bstar"]
        diff = x[names].rsub(x.joint,axis=0)
        obs = 365*diff.mean().to_numpy()
        draws = np.zeros((10000,len(names)))
        rng = np.random.default_rng(20260917)
        for year,block in diff.groupby(x.index.year+(x.index.month==12)):
            n = len(block)
            starts = rng.integers(n,size=(10000,(n+19)//20))
            for j in range(0,10000,200):
                idx = ((starts[j:j+200,:,None]+np.arange(20))%n).reshape(200,-1)[:,:n]
                draws[j:j+200] += block.to_numpy()[idx].sum(axis=1)
            rows.append(dict(mode=mode,dec_to_nov_ending=year,**(365*block.mean()).to_dict()))
        draws *= 365/len(diff)
        lower = np.quantile(draws,.05,axis=0)
        raw_p = (1+((draws-obs)>=obs).sum(axis=0))/10001
        order = np.argsort(raw_p[:3])
        holm = np.minimum(1,np.maximum.accumulate(raw_p[order]*np.arange(3,0,-1)))[np.argsort(order)]
        r = pd.read_csv(folder/"paired.csv").query("seed==20260917 and block==20").set_index("control").loc[names]
        for x1,x2 in [(r.observed,obs),(r.lower,lower),(r.p,raw_p),(r.holm.iloc[:3],holm)]:
            np.testing.assert_allclose(x1,x2,atol=1e-10,rtol=0)
        print(mode,"bootstrap matched")
    pd.DataFrame(rows).to_csv(out/"annual_difference.csv",index=False)


if __name__=="__main__":
    audit(Path(sys.argv[1]))
