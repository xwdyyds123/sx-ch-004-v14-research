"""Assemble data/market.npz from the archived public inputs. No strategy or order logic.

Column contract of Market.bars, per UTC day and asset (float64, NaN when absent):

  OPEN HIGH LOW CLOSE   raw trading prices in the quote currency, split-unadjusted
  VOLUME                raw traded units: ETF shares, perp base contracts
  QUOTE                 quote-currency turnover; perp exchange quote_volume,
                        ETF approximate CLOSE_raw * VOLUME (marked approximate)
  PX                    research total-return price proxy: ETF split- and
                        distribution-adjusted close, perp contract close
  LIQ                   prior 60-session median QUOTE (never same-day)
  DIV                   gross distribution per unit on ex-date, raw traded units
  PAY                   calendar days from ex-date to payable date (NaN = not archived)
  SPLIT                 split ratio on ex-date (1.0 otherwise)
  TOTAL                 PX / CLOSE, so adjusted OHLC = raw OHLC * TOTAL
  OK                    1.0 where the bar is complete and usable, else 0.0

Market.marks / Market.trades / Market.funding are [day, 15-minute slot, perp] arrays on
the 96-slot UTC grid: mark-price close, contract trade close, and funding settlement
rate. Market.fx is the daily USD value of one USDT used for end-of-day marking
(Coinbase Exchange close, NaN before the scoring window). Market.calendar is the
11-column output of market.trading_calendar().
"""
from __future__ import annotations

import gzip
import io
import json
import zipfile
from datetime import datetime

import numpy as np
import pandas as pd

from fetch_etf import RAW, cached
from market import (CLOSE, DATA, DAYS, DIV, HIGH, LIQ, LOW, OK, OPEN, PAY, PRIMARY, PX, QUOTE,
                    RESERVE, SPLIT, TOTAL, VOLUME, Market, trading_calendar)
from sources import COINS

EVIDENCE = RAW / "evidence"
N_DAYS = len(DAYS)
D0_MS = int(DAYS[0].timestamp()) * 1000
DAY_MS = 86_400_000
SLOT_MS = 900_000
N_SLOTS = 96
ASSETS = tuple(PRIMARY) + tuple(RESERVE)
ETF_SYMBOLS = tuple(s for s in ASSETS if s not in COINS)
N_COLS = OK + 1


def _months(first="2020-10", last="2026-11"):
    month = pd.Period(first, "M")
    stop = pd.Period(last, "M")
    while month <= stop:
        yield str(month)
        month += 1


def _zip_csv(path):
    with zipfile.ZipFile(path) as archive:
        names = [n for n in archive.namelist() if n.endswith(".csv")]
        if len(names) != 1:
            raise ValueError(f"unexpected archive contents {path}")
        return archive.read(names[0]).decode()


def _load_csv(path, usecols):
    """Read a monthly archive; newer files carry a header row, older ones do not."""
    lines = _zip_csv(path).splitlines()
    if not lines or not lines[0][:1].isdigit() and lines[0][:1] != "-":
        lines = lines[1:]
    matrix = np.loadtxt(io.StringIO("\n".join(lines)), delimiter=",", usecols=usecols, ndmin=2)
    return matrix


def _number(value):
    return 0.0 if value in (None, "") else float(value)


def _ssga_table():
    """Payable lag and gross distribution per share from the archived SSGA table."""
    from openpyxl import load_workbook
    book = load_workbook(EVIDENCE / "ssga.xlsx", read_only=True, data_only=True)
    sheet = book[book.sheetnames[0]]
    rows = sheet.iter_rows(values_only=True)
    next(rows)
    table = {s: {} for s in ETF_SYMBOLS}
    for row in rows:
        ticker = row[1]
        if ticker not in table:
            continue
        ex = pd.Timestamp(datetime.strptime(row[3], "%m/%d/%Y"), tz="UTC").normalize()
        pay = pd.Timestamp(datetime.strptime(row[5], "%m/%d/%Y"), tz="UTC").normalize()
        gross = _number(row[6]) + _number(row[7]) + _number(row[8])
        table[ticker][ex] = ((pay - ex).days, gross)
    return table


def _etf_inputs(symbol):
    payload = json.loads(gzip.decompress(cached(symbol).read_bytes()))["chart"]["result"][0]
    if payload["meta"]["symbol"] != symbol:
        raise ValueError(f"{symbol} wrong symbol")
    dates = pd.to_datetime(payload["timestamp"], unit="s", utc=True).normalize()
    if dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError(f"{symbol} date order")
    quote = pd.DataFrame(payload["indicators"]["quote"][0], index=dates)
    adjclose = pd.Series(payload["indicators"]["adjclose"][0]["adjclose"], index=dates)
    events = payload.get("events", {})
    # All splits in the response matter: the quote series is adjusted for every split so far.
    splits = sorted((pd.Timestamp(v["date"], unit="s", tz="UTC").normalize(),
                     v["numerator"] / v["denominator"])
                    for v in events.get("splits", {}).values())
    dividends = sorted((pd.Timestamp(v["date"], unit="s", tz="UTC").normalize(), v["amount"])
                       for v in events.get("dividends", {}).values())
    keep = (dates >= DAYS[0]) & (dates <= DAYS[-1])
    return quote[keep], adjclose[keep], splits, dividends


def _etf_layer(symbol, ssga):
    quote, adjclose, splits, dividends = _etf_inputs(symbol)
    rows = DAYS.get_indexer(quote.index)
    if (rows < 0).any():
        raise ValueError(f"{symbol} outside clock")
    bars = np.full((N_DAYS, N_COLS), np.nan)
    bar_ok = np.zeros(N_DAYS, bool)

    def split_factor(date):
        factor = 1.0
        for ex, ratio in splits:
            if ex > date:
                factor *= ratio
        return factor

    for k, (date, r) in enumerate(zip(quote.index, rows)):
        o, h, l, c = (quote[a].iloc[k] for a in ("open", "high", "low", "close"))
        v, a = quote["volume"].iloc[k], adjclose.iloc[k]
        if not all(np.isfinite([o, h, l, c, v, a])) or min(o, h, l, c) <= 0 or v < 0:
            continue
        s = split_factor(date)
        o, h, l, c, v = o * s, h * s, l * s, c * s, v / s
        if h < max(o, l, c) or l > min(o, h, c):
            raise ValueError(f"{symbol} {date} OHLC inconsistent")
        bars[r, [OPEN, HIGH, LOW, CLOSE]] = o, h, l, c
        bars[r, VOLUME] = v
        bars[r, QUOTE] = c * v  # approximate: ETF files carry no verified dollar volume
        bars[r, PX] = a
        bars[r, TOTAL] = a / c
        bars[r, SPLIT] = 1.0
        bar_ok[r] = True

    for ex, ratio in splits:
        if ex in DAYS:
            r = DAYS.get_loc(ex)
            if not bar_ok[r]:
                raise ValueError(f"{symbol} split on unusable day {ex}")
            bars[r, SPLIT] = ratio

    for ex, amount in dividends:
        if not (DAYS[0] <= ex <= DAYS[-1]) or not (ex in DAYS):
            continue
        r = DAYS.get_loc(ex)
        if not bar_ok[r]:
            raise ValueError(f"{symbol} distribution on unusable day {ex}")
        raw = amount * split_factor(ex)
        table = ssga.get(symbol, {}).get(ex)
        if table is not None and not np.isclose(table[1], raw, rtol=5e-3, atol=0.012):
            raise ValueError(f"{symbol} {ex} SSGA amount {table[1]} vs Yahoo {raw}")
        bars[r, DIV] = raw if not np.isfinite(bars[r, DIV]) else bars[r, DIV] + raw
        if table is not None:
            bars[r, PAY] = float(table[0])

    valid = bar_ok.copy()
    bars[valid & np.isnan(bars[:, DIV]), DIV] = 0.0
    bars[:, OK] = bar_ok.astype(float)
    # Prior 60 sessions' median turnover; zero-turnover sessions count as missing.
    session = pd.Series(np.where(bars[valid, QUOTE] > 0, bars[valid, QUOTE], np.nan),
                        index=DAYS[valid])
    liquidity = session.shift(1).rolling(60, min_periods=60).median()
    bars[valid, LIQ] = liquidity.to_numpy()
    return bars


def _perp_layer(coin, asset_index, bars, marks, trades, volumes, funding):
    raw = []
    for month in _months():
        path = EVIDENCE / f"{coin}-15m-{month}.zip"
        if not path.exists():
            raise FileNotFoundError(path)
        raw.append(_load_csv(path, (0, 1, 2, 3, 4, 5, 7)))
    board = np.vstack(raw)
    stamp = board[:, 0].astype(np.int64)
    if not (np.diff(stamp) > 0).all():
        raise ValueError(f"{coin} 15m order")
    offset = stamp - D0_MS
    day = offset // DAY_MS
    if day.min() < 0 or day.max() >= N_DAYS:
        raise ValueError(f"{coin} 15m outside clock")
    trade_grid = np.full((N_DAYS, N_SLOTS), np.nan)
    volume_grid = np.full((N_DAYS, N_SLOTS), np.nan)
    slot = (offset % DAY_MS) // SLOT_MS
    if np.isfinite(trade_grid[day, slot]).any():
        raise ValueError(f"{coin} duplicate 15m bar")
    trade_grid[day, slot] = board[:, 4]
    volume_grid[day, slot] = board[:, 5]
    if not np.isfinite(trade_grid).all() or (trade_grid <= 0).any():
        raise ValueError(f"{coin} 15m contract grid incomplete")
    if not np.isfinite(volume_grid).all() or (volume_grid < 0).any():
        raise ValueError(f"{coin} 15m volume grid incomplete")
    trades[:, :, asset_index] = trade_grid
    volumes[:, :, asset_index] = volume_grid
    frame = pd.DataFrame(dict(day=day, o=board[:, 1], h=board[:, 2], l=board[:, 3],
                              c=board[:, 4], v=board[:, 5], q=board[:, 6]))
    traded = frame[frame.v > 0]
    daily = traded.groupby("day").agg(o=("o", "first"), h=("h", "max"), l=("l", "min"),
                                       c=("c", "last"), v=("v", "sum"), q=("q", "sum"))
    if len(daily) != N_DAYS:
        raise ValueError(f"{coin} daily coverage {len(daily)}")
    # The separate 1d monthly files check the aggregation where both exist. Prices
    # must agree; the archives disagree on volume/quote for a few days (recorded).
    checks = []
    for month in _months("2021-12", "2026-11"):
        path = EVIDENCE / f"{coin}-1d-{month}.zip"
        check = _load_csv(path, (0, 1, 2, 3, 4, 5, 7))
        d = ((check[:, 0].astype(np.int64) - D0_MS) // DAY_MS).astype(int)
        ref = daily.loc[d]
        price_ref = ref[["o", "h", "l", "c"]].to_numpy()
        if not np.allclose(check[:, 1:5], price_ref, rtol=1e-9, atol=0):
            raise ValueError(f"{coin} {month} 15m/1d price mismatch")
        for col, name in enumerate(("volume", "quote")):
            got = check[:, 5 + col]
            want = ref[["v", "q"]].iloc[:, col].to_numpy()
            bad = ~np.isclose(got, want, rtol=1e-6, atol=0)
            for day, g, w in zip(d[bad], got[bad], want[bad]):
                checks.append(dict(coin=coin, day=str(DAYS[day].date()), field=name,
                                   from_15m=float(w), from_1d=float(g)))
    mismatch = pd.DataFrame(checks)

    view = np.full((N_DAYS, N_COLS), np.nan)
    view[daily.index.to_numpy(), OPEN] = daily.o
    view[daily.index.to_numpy(), HIGH] = daily.h
    view[daily.index.to_numpy(), LOW] = daily.l
    view[daily.index.to_numpy(), CLOSE] = daily.c
    view[daily.index.to_numpy(), VOLUME] = daily.v
    view[daily.index.to_numpy(), QUOTE] = daily.q
    view[daily.index.to_numpy(), PX] = daily.c
    view[daily.index.to_numpy(), DIV] = 0.0
    view[daily.index.to_numpy(), PAY] = 0.0
    view[daily.index.to_numpy(), SPLIT] = 1.0
    view[daily.index.to_numpy(), TOTAL] = 1.0
    view[daily.index.to_numpy(), OK] = 1.0
    turnover = pd.Series(daily.q.to_numpy(), index=DAYS)
    view[:, LIQ] = turnover.shift(1).rolling(60, min_periods=60).median().to_numpy()
    bars[:, asset_index, :] = view

    grid = np.full((N_DAYS, N_SLOTS), np.nan)
    for month in _months():
        path = (EVIDENCE / f"warm-{coin}-15m-{month}.zip" if month < "2021-12"
                else RAW / f"mark-{coin}-15m-{month}.zip")
        if not path.exists():
            raise FileNotFoundError(path)
        arr = _load_csv(path, (0, 4))
        offset = arr[:, 0].astype(np.int64) - D0_MS
        d, s = offset // DAY_MS, (offset % DAY_MS) // SLOT_MS
        if d.min() < 0 or d.max() >= N_DAYS:
            raise ValueError(f"{coin} mark outside clock {month}")
        if np.isfinite(grid[d, s]).any():
            raise ValueError(f"{coin} duplicate mark {month}")
        grid[d, s] = arr[:, 1]
    # Archived warm-up months 2021-07 are missing from the monthly mark files; the
    # reference API responses fetched for that gap cover them exactly.
    if coin == "BTCUSDT":
        for path in sorted(EVIDENCE.glob("warm-btc-*.json")):
            for row in json.loads(path.read_bytes()):
                offset = int(row[0]) - D0_MS
                d, s = offset // DAY_MS, (offset % DAY_MS) // SLOT_MS
                if np.isfinite(grid[d, s]):
                    raise ValueError(f"{coin} duplicate warm mark {path.name}")
                grid[d, s] = float(row[4])
    for path in sorted(RAW.glob(f"gap-{coin}-*.json")):
        for row in json.loads(path.read_bytes()):
            offset = int(row[0]) - D0_MS
            grid[offset // DAY_MS, (offset % DAY_MS) // SLOT_MS] = float(row[4])
    for path in sorted(RAW.glob(f"minute-{coin}-*.json")):
        rows = json.loads(path.read_bytes())
        offset = int(path.stem.rsplit("-", 1)[1]) - D0_MS
        grid[offset // DAY_MS, (offset % DAY_MS) // SLOT_MS] = float(rows[-1][4])
    if not np.isfinite(grid).all() or (grid <= 0).any():
        raise ValueError(f"{coin} mark grid incomplete")
    marks[:, :, asset_index] = grid

    rates = np.full((N_DAYS, N_SLOTS), np.nan)
    count = np.zeros(N_DAYS, int)
    for month in _months():
        path = EVIDENCE / f"{coin}-fundingRate-{month}.zip"
        if not path.exists():
            raise FileNotFoundError(path)
        arr = _load_csv(path, (0, 1, 2))
        offset = arr[:, 0].astype(np.int64) - D0_MS
        if (arr[:, 1] != 8).any():
            raise ValueError(f"{coin} {month} unexpected funding interval")
        if ((offset % SLOT_MS) > 60_000).any():
            raise ValueError(f"{coin} {month} funding off the 15m grid")
        d, s = offset // DAY_MS, (offset % DAY_MS) // SLOT_MS
        if d.min() < 0 or d.max() >= N_DAYS:
            raise ValueError(f"{coin} funding outside clock {month}")
        if np.isfinite(rates[d, s]).any():
            raise ValueError(f"{coin} duplicate funding {month}")
        rates[d, s] = arr[:, 2]
        count += np.bincount(d, minlength=N_DAYS)
    funding[:, :, asset_index] = rates
    return count, mismatch


def _fx_layer():
    """USDT/USD daily close: Bitfinex reference archive for warm-up days, Coinbase
    Exchange for the scoring window from 2021-12-01 (1,826 days)."""
    fx = np.full(N_DAYS, np.nan)
    for row in json.loads((EVIDENCE / "usdt-usd-venue.json").read_bytes()):
        offset = int(row[0]) - D0_MS
        if offset % DAY_MS:
            raise ValueError("fx venue candle off UTC midnight")
        i = offset // DAY_MS
        if 0 <= i < N_DAYS:
            if np.isfinite(fx[i]):
                raise ValueError("duplicate fx venue day")
            fx[i] = float(row[4])
    if not np.isfinite(fx).all():
        raise ValueError("fx warm-up reference incomplete")
    start = DAYS.get_loc("2021-12-01")
    seen = set()
    for path in sorted(RAW.glob("USDT-USD-*.json")):
        for row in json.loads(path.read_bytes()):
            offset = int(row[0]) - D0_MS // 1000
            if offset % 86400:
                raise ValueError("fx candle off UTC midnight")
            i = offset // 86400
            if 0 <= i < N_DAYS and i not in seen:
                seen.add(i)
                fx[i] = float(row[4])
    if seen != set(range(start, N_DAYS)):
        raise ValueError("fx coinbase coverage mismatch")
    if (fx <= 0).any():
        raise ValueError("non-positive fx rate")
    return fx


def build():
    bars = np.full((N_DAYS, len(ASSETS), N_COLS), np.nan)
    marks = np.full((N_DAYS, N_SLOTS, len(COINS)), np.nan)
    trades = np.full((N_DAYS, N_SLOTS, len(COINS)), np.nan)
    volumes = np.full((N_DAYS, N_SLOTS, len(COINS)), np.nan)
    funding = np.full((N_DAYS, N_SLOTS, len(COINS)), np.nan)
    ssga = _ssga_table()
    for symbol in ETF_SYMBOLS:
        bars[:, ASSETS.index(symbol), :] = _etf_layer(symbol, ssga)
    counts, checks = {}, []
    for p, coin in enumerate(COINS):
        counts[coin], issue = _perp_layer(coin, ASSETS.index(coin), bars, marks, trades,
                                          volumes, funding)
        checks.append(issue)
    fx = _fx_layer()
    calendar = trading_calendar()
    equity = np.array([name in ("SPY", "VNQ", "EEM", "EFA", "XLE") for name in ASSETS], bool)
    kind = np.array([1 if name == "BTCUSDT" else 2 if name == "ETHUSDT" else 0
                     for name in ASSETS], np.int8)
    market = Market(ids=ASSETS, equity=equity, kind=kind, bars=bars, marks=marks, trades=trades,
                    volumes=volumes, funding=funding, fx=fx, calendar=calendar)
    return market, counts, pd.concat(checks, ignore_index=True)


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    market, counts, checks = build()
    path = DATA / "market.npz"
    market.save(path)
    for coin, count in counts.items():
        print(coin, "funding events", int(count.sum()), "days at 3:", int((count == 3).sum()),
              "of", N_DAYS)
    print("15m/1d volume archive disagreements:\n", checks.to_string(index=False))
    print("saved", path, path.stat().st_size, "bytes")
