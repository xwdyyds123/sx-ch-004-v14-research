"""Public market inputs. First retrieval is immutable. No broker credentials or trading APIs."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import json
import time

import requests

from fetch_etf import CORE, EXTRA, RAW

PUBLIC = RAW / "evidence"
BEGIN = date(2020, 10, 1)
STOP = date(2026, 12, 1)
COINS = ("BTCUSDT", "ETHUSDT")
ARCHIVE = "https://data.binance.vision/data/futures/um/monthly"
UTC = timezone.utc


def ms(day):
    return (day - date(1970, 1, 1)).days * 86400000


def read(name):
    path = PUBLIC / name
    body = path.read_bytes()
    info = json.loads(path.with_name(name + ".meta").read_text("utf8"))
    if sha256(body).hexdigest() != info["sha256"]:
        raise ValueError(f"Invalid source hash {name}")
    return body


def fetch(name, url):
    path = PUBLIC / name
    meta = path.with_name(name + ".meta")
    if path.exists():
        if json.loads(meta.read_text("utf8"))["url"] != url:
            raise ValueError("Changed source: " + name)
        return read(name)
    for attempt in range(4):
        try:
            r = requests.get(url, headers={"User-Agent": "Mozilla/5.0 (compatible; SX004Research/1.0)"},
                             timeout=(10, 45))
            r.raise_for_status()
            body = r.content
            if not body or body.lstrip().startswith(b"<") and not name.endswith("html"):
                raise ValueError("empty or unexpected content")
            if name.endswith(".json"):
                obj = r.json()
                if isinstance(obj, dict) and ("data" in obj and not obj["data"] or "code" in obj):
                    raise ValueError("No market data")
            break
        except (requests.RequestException, ValueError) as exc:
            if getattr(getattr(exc, "response", None), "status_code", 0) in (403, 404, 429) or attempt == 3:
                raise
            time.sleep(2**attempt)
    record = {"url": url, "sha256": sha256(body).hexdigest(), "acquired": datetime.now(UTC).isoformat()}
    with path.open("xb") as f:
        f.write(body)
    with meta.open("x", encoding="utf8") as f:
        json.dump(record, f, sort_keys=True)
    return body


def months():
    day = BEGIN
    while day < STOP:
        yield day.strftime("%Y-%m")
        day = (day + timedelta(days=32)).replace(day=1)


def exchange_jobs():
    for coin in COINS:
        for month in months():
            # Older 15m mark files complete the pre-training warmup.
            for typ, folder in [("15m", "klines"), ("fundingRate", "fundingRate"), ("mark", "markPriceKlines")]:
                if typ == "mark" and month >= "2021-12":
                    continue
                token = "15m" if typ == "mark" else typ
                zipname = f"{coin}-{token}-{month}.zip"
                local = ("warm-" if typ == "mark" else "") + zipname
                sub = "/15m" if token == "15m" else ""
                url = f"{ARCHIVE}/{folder}/{coin}{sub}/{zipname}"
                yield local, url
                yield local + ".CHECKSUM", url + ".CHECKSUM"
        day = BEGIN
        while day < STOP:
            end = min(day + timedelta(days=300), STOP)
            url = (f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={coin}"
                   f"&startTime={ms(day)}&endTime={ms(end)-1}&limit=1000")
            yield f"payments-{coin}-{day}.json", url
            day = end
    # Separate daily exchange file to check aggregates, including high and low.
    for month in months():
        if month >= "2021-12":
            for coin in COINS:
                name = f"{coin}-1d-{month}.zip"
                url = f"{ARCHIVE}/klines/{coin}/1d/{name}"
                yield name, url
                yield name + ".CHECKSUM", url + ".CHECKSUM"


def fund_jobs():
    for ticker in CORE + EXTRA:
        url = f"https://api.nasdaq.com/api/quote/{ticker}"
        yield f"{ticker}-history.json", (f"{url}/historical?assetclass=etf&fromdate={BEGIN}"
                                         f"&todate={STOP-timedelta(days=1)}&limit=2000")
        if ticker not in ("GLD", "SLV"):
            yield f"{ticker}-div.json", f"{url}/dividends?assetclass=etf&limit=200"


ISHARES = dict(IEF=239456, TIP=239467, LQD=239566, EEM=239637, EFA=239623, HYG=239565, TLT=239454)


def reference_jobs():
    for a, b in [(1, 2), (24, 28)]:
        yield f"warm-btc-{a}.json", ("https://fapi.binance.com/fapi/v1/markPriceKlines?symbol=BTCUSDT"
              f"&interval=15m&startTime={ms(date(2021,7,a))}&endTime={ms(date(2021,7,b))-1}&limit=1500")
    yield "vnq-etf.html", "https://www.digrin.com/stocks/detail/VNQ/"
    yield "vnq-slick.html", "https://www.slickcharts.com/symbol/VNQ/dividend"
    switch = ms(date(2023, 3, 16))
    yield "fx-spot.json", ("https://api.binance.us/api/v3/klines?symbol=USDTUSD&interval=1d"
                           f"&startTime={ms(BEGIN)}&endTime={switch-1}&limit=1000")
    yield "fx-index.json", ("https://fapi.binance.com/fapi/v1/indexPriceKlines?pair=USDTUSD&interval=1d"
                            f"&startTime={switch}&endTime={ms(STOP)-1}&limit=1500")
    yield "usdt-usd-venue.json", ("https://api-pub.bitfinex.com/v2/candles/trade:1D:tUSTUSD/hist"
                                 f"?start={ms(BEGIN)}&end={ms(STOP)-1}&limit=5000&sort=1")
    yield "ssga.xlsx", ("https://www.ssga.com/library-content/products/fund-data/etfs/us/"
                        "spdr-etf-historical-distributions.xlsx")
    for symbol, number in ISHARES.items():
        yield f"{symbol.lower()}.html", f"https://www.ishares.com/us/products/{number}/{symbol}"


def download(kind):
    PUBLIC.mkdir(parents=True, exist_ok=True)
    def worker(task):
        name, url = task
        try:
            if kind == "funds" and not (PUBLIC / name).exists():
                time.sleep(1)
            fetch(name, url)
        except (OSError, ValueError) as exc:
            print(name, str(exc)[:240], flush=True)
            return name
    jobs = list({"funds": fund_jobs, "exchange": exchange_jobs, "reference": reference_jobs}[kind]())
    with ThreadPoolExecutor(1 if kind == "funds" else 5) as pool:
        failed = [v for v in pool.map(worker, jobs) if v]
    print(f"{kind}: {len(jobs)-len(failed)}/{len(jobs)} files")
    if failed:
        raise RuntimeError(f"Missing inputs: {failed}")


if __name__ == "__main__":
    import sys
    for group in sys.argv[1:] or ["funds", "exchange", "reference"]:
        download(group)
