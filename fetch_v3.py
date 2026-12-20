"""Fetch the five pre-declared V3 reserve ETFs from public Yahoo Finance chart API."""
import gzip
import json
import time
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

RAW = Path(__file__).resolve().parent / "raw" / "v3"
SYMBOLS = ("AGG", "EWJ", "XLV", "XLU", "DBC")


def fetch():
    RAW.mkdir(parents=True, exist_ok=True)
    for symbol in SYMBOLS:
        dest = RAW / f"{symbol}-daily.json.gz"
        if dest.exists():
            continue
        url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
               "?period1=1609459200&period2=1796083200&interval=1d"
               "&events=div%2Csplits%2CcapitalGains")
        with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=25) as r:
            body = r.read()
        obj = json.loads(body)["chart"]["result"][0]
        if obj["meta"]["symbol"] != symbol or not obj.get("timestamp"):
            raise ValueError(f"unexpected response {symbol}")
        dest.write_bytes(gzip.compress(body, mtime=0))
        dest.with_name(f"{symbol}-daily.source").write_text(
            f"{url}\n{sha256(body).hexdigest()}\n{datetime.now(timezone.utc).isoformat()}\n",
            "ascii")
        print(symbol, len(obj["timestamp"]), flush=True)
        time.sleep(2)


if __name__ == "__main__":
    fetch()
