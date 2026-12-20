"""Reconcile previously flagged USD-M daily volumes against Binance's other files."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import sys
import urllib.request
import time
import numpy as np
import pandas as pd

BASE = "https://data.binance.vision/data/futures/um/daily/"
ROOT = Path(__file__).resolve().parents[1]


def download(path,url):
    if path.exists():
        return path.read_bytes()
    for i in range(3):
        try:
            with urllib.request.urlopen(url,timeout=45) as response:
                raw = response.read()
            break
        except OSError:
            if i==2:
                raise
            time.sleep(2**i)
    path.write_bytes(raw)
    path.with_suffix(path.suffix+".json").write_text(json.dumps(dict(
        url=url,received_utc=datetime.now(timezone.utc).isoformat(),sha256=sha256(raw).hexdigest())))
    return raw


def verify(args):
    out,asset,date,kind = args
    suffix = "1m" if kind=="klines" else kind
    name = f"{asset}-{suffix}-{date}.zip"
    url = BASE+kind+"/"+asset+"/"+("1m/" if kind=="klines" else "")+name
    checksum = download(out/(name+".CHECKSUM"),url+".CHECKSUM").decode().split()[0]
    raw = download(out/name,url)
    if sha256(raw).hexdigest()!=checksum:
        raise ValueError(name)
    ids = [0,5] if kind=="klines" else [0,2,5]
    df = pd.read_csv(out/name,header=None,usecols=ids,dtype=str)
    if not df.iloc[0,0].isdigit():
        df = df.iloc[1:]
    clock = df[0 if kind=="klines" else 5].astype('int64').to_numpy()
    start = pd.Timestamp(date,tz="UTC").value//10**6
    if not (np.all(np.diff(clock)>=0) and clock.min()>=start and clock.max()<start+86400000):
        raise ValueError("clock: "+name)
    gaps = np.count_nonzero(np.diff(df[0].astype('int64'))!=(60000 if kind=="klines" else 1))
    qty = df[5 if kind=="klines" else 2].astype(float).to_numpy()
    lots = np.rint(qty*1000)
    np.testing.assert_allclose(qty*1000,lots,rtol=0,atol=1e-6)
    volume = lots.astype('int64').sum()/1000
    buckets = np.bincount((clock-start)//900000,weights=lots,minlength=96)/1000
    print(name,len(df),volume,gaps,flush=True)
    return buckets,dict(asset=asset,date=date,source=suffix,volume=volume,rows=len(df),
                gaps=gaps,minutes=len(np.unique((clock-start)//60000)),url=url,sha256=checksum)


def main(out):
    out.mkdir(exist_ok=True,parents=True)
    prior = pd.read_csv(ROOT/"dist/provenance-004/checks2/perp_volume_exceptions.csv")
    jobs = [(out,r.asset,r.date,k) for r in prior.itertuples() for k in ("klines","aggTrades")]
    with ThreadPoolExecutor(2) as pool:
        buckets,records = zip(*pool.map(verify,jobs))
    checks = pd.DataFrame(records)
    groups = []
    for i,r in enumerate(prior.itertuples()):
        archive = ROOT/f"raw/evidence/{r.asset}-15m-{r.date[:7]}.zip"
        data = pd.read_csv(archive,header=None,usecols=[0,5],dtype=str)
        data = data[data[0].str.isdigit()].astype({0:"int64",5:"float64"})
        times = pd.date_range(r.date,periods=96,freq="15min",tz="UTC")
        volumes = data.set_index(0).loc[times.as_unit('ms').asi8,5].to_numpy()
        np.testing.assert_allclose(volumes.sum(),r.volume_15m,rtol=0,atol=1e-6)
        groups.append(pd.DataFrame(dict(asset=r.asset,time_utc=times,original=volumes,
                          minute=buckets[2*i],aggregate=buckets[2*i+1])))
    pd.concat(groups).to_csv(out/"quarters.csv",index=False)
    detail = checks.merge(prior,on=["asset","date"],validate="many_to_one")
    for interval in ("1d","15m"):
        detail["diff_"+interval] = detail.volume/detail["volume_"+interval]-1
    detail.to_csv(out/"reconciliation.csv",index=False)


if __name__=="__main__":
    main(Path(sys.argv[1]))
