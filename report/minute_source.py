"""Research only. Download six public files at a fixed revision. No data redistribution."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
import sys
from urllib.request import urlopen
from urllib.error import HTTPError
import time

REV = 'eff0dac55d843b3b83caec819efa213021a3e3e5'
BASE = 'https://huggingface.co/datasets/syncster-data/historical-market-data/'
SYMBOLS = 'PDBC SPY GLD IEF LQD TIP'.split()


def fetch(folder,name):
    dest = folder/name
    meta = dest.with_suffix('.json')
    if dest.is_file():
        assert sha256(dest.read_bytes()).hexdigest()==json.loads(meta.read_text())['sha256']
        return
    path = 'README.md' if name=='README.md' else 'data/stocks/1m/'+name[0]+'/'+name
    url = BASE+'resolve/'+REV+'/'+path
    for attempt in range(3):
        try:
            with urlopen(url,timeout=90) as response:
                data = response.read()
            break
        except OSError as e:
            if attempt==2 or isinstance(e,HTTPError) and e.code<500:
                raise
            time.sleep(3)
    if name.endswith('.parquet') and not (data[:4]==data[-4:]==b'PAR1'):
        raise ValueError(name)
    h = sha256(data).hexdigest()
    meta.write_text(json.dumps(dict(url=url,revision=REV,utc=datetime.now(timezone.utc).isoformat(),
        sha256=h,bytes=len(data),scope='internal research only; origin and further rights unverified'),indent=2))
    dest.write_bytes(data)
    print(name,len(data),flush=True)


if __name__=="__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda n:fetch(folder,n),['README.md']+[s+'.parquet' for s in SYMBOLS]))
