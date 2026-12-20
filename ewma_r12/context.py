"""Assemble checked daily context. Missing exact OI snapshots remain missing."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from market import DAYS, TRAIN, CLOSE
from v3.study import primary_market
from v5.reversal import CACHE


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def checked(path, sources):
    data = path.read_bytes()
    h = sha256(data).hexdigest()
    if h != Path(str(path)+'.CHECKSUM').read_text().split()[0]:
        raise ValueError(f'archive mismatch: {path}')
    sources.append((path.as_posix(), h))
    return BytesIO(data)


def interest(asset, day, sources):
    stamp = day.strftime('%Y-%m-%d')
    p = CACHE/'interest'/f'{asset}-metrics-{stamp}.zip'
    if not p.exists():
        return np.nan
    with zipfile.ZipFile(checked(p,sources)) as z:
        prefix = f'{stamp} 23:00:00,{asset},'.encode()
        values = [line.split(b',')[2] for line in z.read(z.namelist()[0]).splitlines()
                  if line.startswith(prefix)]
    if len(values)!=1 or not values[0]:
        return np.nan
    val = float(values[0])
    return val if val > 0 else np.nan


def klines(folder, asset, sources):
    chunks = []
    for month in pd.date_range(DAYS[TRAIN],DAYS[-1],freq='MS'):
        p = folder/f'{asset}-15m-{month:%Y-%m}.zip'
        table = pd.read_csv(checked(p,sources),compression='zip',header=None,usecols=[0,4,7,10])
        table = table[table[0].astype(str)!='open_time'].astype(float)
        table.index = pd.to_datetime(table[0].astype('int64'),unit='us' if table[0].iat[0]>1e14 else 'ms',utc=True)
        chunks.append(table)
    raw = pd.concat(chunks)
    if raw.index.has_duplicates or not raw.index.is_monotonic_increasing:
        raise ValueError(asset)
    return raw.reindex(pd.date_range(DAYS[TRAIN],periods=(len(DAYS)-TRAIN)*96,freq='15min'))


def main():
    p = Path('runs')/datetime.now(timezone.utc).strftime('r12-data-%Y%m%dT%H%M%S%fZ')
    p.mkdir()
    print(p,flush=True)
    m = primary_market()
    sources = []
    result = {}
    for k,s in enumerate(m.ids[:2]):
        perp = klines(Path('raw/evidence'),s,sources)
        spot = klines(CACHE/'spot',s,sources)
        close = perp[4].to_numpy()[95::96]
        np.testing.assert_allclose(close,m.bars[TRAIN:,k,CLOSE],rtol=1e-7)
        turnover = perp[7].to_numpy().reshape(-1,96).sum(1)
        buy = perp[10].to_numpy().reshape(-1,96).sum(1)
        oi = [interest(s,d,sources) for d in DAYS[TRAIN:]]
        data = pd.DataFrame(dict(oi=oi,flow=2*buy/turnover-1,
                            basis=close/spot[4].to_numpy()[95::96]-1),index=DAYS[TRAIN:])
        print(s, data.count().to_dict(),flush=True)
        result[s] = data.reindex(DAYS)
    src = pd.DataFrame(sources,columns=['path','sha256'])
    src.to_csv(p/'archives.csv',index=False)
    np.savez_compressed(p/'context.npz',ids=m.ids[:2],days=DAYS.strftime('%Y-%m-%d').to_numpy(dtype=str),
                        **{key:np.column_stack([data[key] for data in result.values()]) for key in data})
    with (p/'SHA256SUMS').open('x') as f:
        for name in ['archives.csv','context.npz']:
            print(digest(p/name),name,file=f)
    print(len(sources),'archives checked',flush=True)


def load(folder,m):
    for line in (folder/'SHA256SUMS').read_text().splitlines():
        h,name = line.split()
        if digest(folder/name)!=h:
            raise ValueError(name)
    with np.load(folder/'context.npz',allow_pickle=False) as f:
        np.testing.assert_array_equal(f['days'],DAYS.strftime('%Y-%m-%d'))
        np.testing.assert_array_equal(f['ids'],m.ids[:2])
        return {k:f[k] for k in ('oi','flow','basis')}


if __name__=='__main__':
    main()
