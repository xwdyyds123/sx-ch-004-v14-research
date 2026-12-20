"""Rebuild the public LFS metadata and verify the fixed minute source before replay."""
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen
import sys
from minute_source import REV,SYMBOLS


def verify(folder):
    for s in SYMBOLS:
        f = folder/(s+".parquet")
        sidecar = folder/(s+".publisher.json")
        path = f"data/stocks/1m/{s[0]}/{f.name}"
        if sidecar.exists():
            meta = json.loads(sidecar.read_text())
        else:
            url = ("https://huggingface.co/api/datasets/syncster-data/historical-market-data/tree/"
                   +REV+"/data/stocks/1m/"+s[0]+"?limit=1000")
            while True:
                with urlopen(url,timeout=40) as response:
                    meta = next((item for item in json.load(response) if item["path"]==path),None)
                    if meta:
                        break
                    link = response.headers.get("Link","")
                    if not link.startswith("<https://huggingface.co/api/"):
                        raise ValueError(path)
                    url = link.split(">")[0][1:]
        if meta["path"]!=path or meta["lfs"]["oid"]!=sha256(f.read_bytes()).hexdigest():
            raise ValueError(s)
        if not sidecar.exists():
            sidecar.write_text(json.dumps(meta))
        print(s,meta["lfs"]["oid"])


if __name__=="__main__":
    verify(Path(sys.argv[1]))
