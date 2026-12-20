"""Public daily candidate data only. Does not run any strategy."""
import gzip
import json
import time
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
CORE = "SPY IEF TIP LQD GLD PDBC".split()
EXTRA = "VNQ EEM EFA HYG UUP XLE TLT SLV".split()


def cached(symbol):
    name = f"{symbol}-daily.json.gz"
    old = ROOT.parent / "us-equity" / "raw" / name
    return old if old.exists() else RAW / name


def fetch():
    RAW.mkdir(exist_ok=True)
    for symbol in CORE + EXTRA:
        dest = cached(symbol)
        if dest.exists():
            continue
        url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
               "?period1=1609459200&period2=1796083200&interval=1d&events=div%2Csplits%2CcapitalGains")
        try:
            with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=25) as r:
                body = r.read()
            result = json.loads(body)["chart"]["result"][0]
            if result["meta"]["symbol"] != symbol or not result.get("timestamp"):
                raise ValueError("unexpected symbol or empty history")
        except (URLError, TimeoutError, ValueError, KeyError, TypeError) as error:
            print(symbol, error, flush=True)
            if getattr(error, "code", None) in (403, 429):
                break
        else:
            digest = sha256(body).hexdigest()
            now = datetime.now(timezone.utc).isoformat()
            dest.write_bytes(gzip.compress(body, mtime=0))
            dest.with_name(f"{symbol}-daily.source").write_text(f"{url}\n{digest}\n{now}\n", "ascii")
            print(symbol, len(result["timestamp"]), flush=True)
        time.sleep(2)


if __name__ == "__main__":
    fetch()
