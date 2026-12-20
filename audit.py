"""Offline coverage checks for the December 2026 F0 draft. No performance calculation."""
import gzip
import json
from hashlib import sha256
import pandas as pd
from fetch_etf import CORE, EXTRA, ROOT, cached

START = pd.Timestamp("2021-12-01", tz="UTC")
END = pd.Timestamp("2026-12-01", tz="UTC")
FUTURES = ROOT.parent / "lao-emo-research" / "data"
# NYSE full closures in this window, including the 2025 national day of mourning.
# Sources in F0.md. This is not the broker settlement or intraday session calendar.
CLOSED = {
    2021: "1224",
    2022: "0117 0221 0415 0530 0620 0704 0905 1124 1226",
    2023: "0102 0116 0220 0407 0529 0619 0704 0904 1123 1225",
    2024: "0101 0115 0219 0329 0527 0619 0704 0902 1128 1225",
    2025: "0101 0109 0120 0217 0418 0526 0619 0704 0901 1127 1225",
    2026: "0101 0119 0216 0403 0525 0619 0703 0907 1126",
}
HOLIDAYS = pd.to_datetime([f"{year}{day}" for year, days in CLOSED.items() for day in days.split()],
                          format="%Y%m%d", utc=True)
SESSIONS = pd.date_range(START, END, freq="B", inclusive="left").difference(HOLIDAYS)


def coverage(times, expected):
    return dict(rows=len(times), first=str(times.min()), last=str(times.max()),
                months=len(times.strftime("%Y-%m").unique()),
                missing=len(expected.difference(times)), extra=len(times.difference(expected)),
                duplicates=int(times.duplicated().sum()), ordered=times.is_monotonic_increasing)


def audit_etf(symbol):
    path = cached(symbol)
    if not path.exists():
        return {"note": "missing file"}
    payload = gzip.decompress(path.read_bytes())
    url, digest, *stamp = path.with_name(f"{symbol}-daily.source").read_text("ascii").splitlines()
    series = json.loads(payload)["chart"]["result"][0]
    if sha256(payload).hexdigest() != digest or series["meta"]["symbol"] != symbol:
        raise ValueError(f"{symbol} wrong symbol or hash")
    dates = pd.to_datetime(series["timestamp"], unit="s", utc=True).normalize()
    frame = pd.DataFrame(series["indicators"]["quote"][0], index=dates)
    frame = frame[(dates >= START) & (dates < END)]
    stats = coverage(frame.index, SESSIONS)
    events = series.get("events", {})
    for key in ("dividends", "capitalGains", "splits"):
        stats[key] = sum(START.timestamp() <= e["date"] < END.timestamp()
                         for e in events.get(key, {}).values())
    stats.update(invalid=int((frame.isna().any(axis=1) | (frame <= 0).any(axis=1) |
                             (frame.high < frame[["open", "close", "low"]].max(axis=1)) |
                             (frame.low > frame[["open", "close"]].min(axis=1))).sum()),
                 sha256=digest, source=url, fetched=stamp[0] if stamp else "legacy, unknown",
                 note="dates vs NYSE full closures")
    return stats


def audit_futures(symbol, kind, manifest):
    path = FUTURES / f"{symbol}-{kind}.csv.gz"
    data = pd.read_csv(path)
    times = pd.to_datetime(data.iloc[:, 0], unit="ms", utc=True)
    frame = data[(times >= START) & (times < END)]
    times = pd.DatetimeIndex(times.loc[frame.index])
    if kind == "funding":
        # Compare to the nominal grid only. Settlement must use actual timestamps.
        grid = times.round("8h")
        stats = coverage(grid, pd.date_range(START, END, freq="8h", inclusive="left"))
        stats.update(max_offset_seconds=abs(times - grid).max().total_seconds(),
                     invalid=int((frame.funding_rate.isna() | (frame.funding_interval_hours != 8)).sum()))
    else:
        stats = coverage(times, pd.date_range(START, END, freq="15min", inclusive="left"))
        zero = (frame.volume == 0) | (frame.quote_volume == 0)
        stats.update(zero_volume=int(zero.sum()),
                     invalid=int((frame.isna().any(axis=1) | (frame.low <= 0) |
                                 (frame.volume < 0) | (frame.quote_volume < 0) |
                                 (frame.high < frame[["open", "low", "close"]].max(axis=1)) |
                                 (frame.low > frame[["open", "close"]].min(axis=1)) |
                                 (frame.close_ms != frame.open_ms + 899999)).sum()))
    files = manifest[(manifest.symbol == symbol) & (manifest.series == kind) &
                     manifest.month_utc.between("2021-12", "2026-11")]
    actual = pd.Series(times.strftime("%Y-%m")).value_counts().sort_index()
    expected = files.set_index("month_utc").rows.sort_index()
    stats.update(manifest_match=actual.equals(expected), sha256=sha256(path.read_bytes()).hexdigest(),
                 source="../lao-emo-research/data/source-manifest.csv", note="local gzip hash")
    return stats


if __name__ == "__main__":
    records = []
    for symbol in CORE + EXTRA:
        info = audit_etf(symbol)
        records.append(dict(symbol=symbol, series="1d", group="main" if symbol in CORE else "reserve", **info))
    manifest = pd.read_csv(FUTURES / "source-manifest.csv")
    for symbol in ("BTCUSDT", "ETHUSDT"):
        for kind in ("15m", "funding"):
            records.append(dict(symbol=symbol, series=kind, group="main",
                                **audit_futures(symbol, kind, manifest)))
    result = pd.DataFrame(records)
    result.to_csv(ROOT / "coverage.csv", index=False, float_format="%g")
    print(result.drop(columns=["source", "sha256", "fetched", "first", "last"]).to_string(index=False))
