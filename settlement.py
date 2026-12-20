"""Check public mark-price archives and the USD valuation series, without trading."""
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile
import requests
from fetch_etf import RAW, ROOT

UTC = timezone.utc
START = datetime(2021, 12, 1, tzinfo=UTC)
END = datetime(2026, 12, 1, tzinfo=UTC)


def get(url, file):
    path = RAW / file
    if not path.exists() and "--fetch" in sys.argv:
        for attempt in range(3):
            try:
                response = requests.get(url, timeout=20)
                response.raise_for_status()
                path.write_bytes(response.content)
                path.with_suffix(path.suffix + ".source").write_text(
                    f"{url}\n{sha256(response.content).hexdigest()}\n{datetime.now(UTC).isoformat()}\n", "ascii")
                break
            except requests.RequestException as exc:
                if getattr(exc.response, "status_code", None) in (403, 429) or attempt == 2:
                    raise
                time.sleep(2 ** (attempt + 1))
    data = path.read_bytes()
    origin, digest, acquired = path.with_suffix(path.suffix + ".source").read_text("ascii").splitlines()
    if origin != url or sha256(data).hexdigest() != digest:
        raise ValueError(file)
    return data, digest, acquired


def jobs():
    day = START
    while day < END:
        stop = min(day + timedelta(days=250), END)
        yield "USDT-USD", day, stop
        day = stop
    day = START
    while day < END:
        stop = (day + timedelta(days=32)).replace(day=1)
        for symbol in ("BTCUSDT", "ETHUSDT"):
            yield symbol, day, stop
        day = stop


def check(job):
    symbol, day, stop = job
    result = dict(symbol=symbol, start=day.date(), end_exclusive=stop.date(), status="pending")
    try:
        if symbol == "USDT-USD":
            url = ("https://api.exchange.coinbase.com/products/USDT-USD/candles"
                   f"?granularity=86400&start={day.date()}&end={stop.date()}")
            body, digest, fetched = get(url, f"USDT-USD-{day.date()}.json")
            points = [(r[0], float(r[4])) for r in json.loads(body)
                      if day.timestamp() <= r[0] < stop.timestamp()]
            step = 86400
        else:
            name = f"{symbol}-15m-{day:%Y-%m}.zip"
            url = f"https://data.binance.vision/data/futures/um/monthly/markPriceKlines/{symbol}/15m/{name}"
            body, digest, fetched = get(url, "mark-" + name)
            checksum = get(url + ".CHECKSUM", "mark-" + name + ".CHECKSUM")[0]
            if checksum.decode().split()[0] != digest:
                raise ValueError("exchange checksum mismatch")
            with ZipFile(BytesIO(body)) as archive:
                rows = csv.reader(archive.read(archive.namelist()[0]).decode().splitlines())
                points = [(int(r[0]) / 1000, float(r[4])) for r in rows if r[0] != "open_time"]
            step = 900
        expected = range(int(day.timestamp()), int(stop.timestamp()), step)
        missing = sorted(set(expected) - {t for t, _ in points})
        result.update(original_rows=len(points), missing_before=len(missing))
        if step == 900 and missing and missing[-1] - missing[0] < 1500 * step:
            start_ms, end_ms = missing[0] * 1000, (missing[-1] + step) * 1000 - 1
            api = ("https://fapi.binance.com/fapi/v1/markPriceKlines"
                   f"?symbol={symbol}&interval=15m&startTime={start_ms}&endTime={end_ms}&limit=1500")
            result["gap_url"] = api
            try:
                extra, result["gap_hash"], _ = get(api, f"gap-{symbol}-{start_ms}.json")
                points.extend((r[0] / 1000, float(r[4])) for r in json.loads(extra)
                              if r[0] / 1000 in missing)
                if len(missing) == 1 and not json.loads(extra):
                    minute_api = api.replace("interval=15m", "interval=1m")
                    result["minute_url"] = minute_api
                    body, result["minute_hash"], _ = get(minute_api, f"minute-{symbol}-{start_ms}.json")
                    minute = json.loads(body)
                    result["minute_count"] = len(minute)
                    if [r[0] for r in minute] == list(range(start_ms, end_ms + 1, 60000)):
                        points.append((missing[0], float(minute[-1][4])))
            except (OSError, ValueError, IndexError, KeyError) as exc:
                result["gap_error"] = str(exc)
        good = sorted(t for t, price in points if price > 0) == list(expected) and len(points) == len(expected)
        result.update(status="ok" if good else "check", rows=len(points), expected=len(expected),
                      sha256=digest, source=url, fetched=fetched)
    except (OSError, ValueError, KeyError, IndexError) as exc:
        result.update(status=str(exc))
    return result


if __name__ == "__main__":
    RAW.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool, (ROOT / "settlement.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, ("symbol start end_exclusive status rows expected sha256 source fetched "
                                 "original_rows missing_before gap_url gap_hash gap_error "
                                 "minute_url minute_hash minute_count").split())
        out.writeheader()
        for row in pool.map(check, jobs()):
            out.writerow(row)
            f.flush()
            if row["status"] != "ok":
                print(row["symbol"], row["start"], row["status"], flush=True)
