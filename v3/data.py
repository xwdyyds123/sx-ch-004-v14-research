"""V3 data layer.

Main research universe is the eight primary assets of the frozen V1/V2 market
(2 perps + 6 core ETFs). Five pre-declared reserve ETFs (AGG, EWJ, XLV, XLU,
DBC) were fetched from Yahoo Finance on 2026-12-16 into raw/v3/ for the
in-domain migration test; they were never used by V1/V2 code or baselines.
Bars are built with the same column contract and split adjustment as assemble.py,
with PAY left missing (issuer payment calendars not archived) and PX = adjclose.
"""
from __future__ import annotations

import gzip
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from market import (CLOSE, DATA, DAYS, DIV, HIGH, LIQ, LOW, OK, OPEN, PAY, PX, QUOTE, SPLIT,
                    TOTAL, VOLUME, Market)

ROOT = Path(__file__).resolve().parent.parent
V3_RAW = ROOT / "raw" / "v3"
RESERVE_V3 = ("AGG", "EWJ", "XLV", "XLU", "DBC")
RESERVE_EQUITY = {"EWJ", "XLV", "XLU"}  # equity-type ETFs for family C calendar rule
MAIN_V3 = ("SPY", "IEF", "TIP", "LQD", "GLD", "PDBC", "BTCUSDT", "ETHUSDT")


def _verified(symbol):
    gz = V3_RAW / f"{symbol}-daily.json.gz"
    meta = (V3_RAW / f"{symbol}-daily.source").read_text(encoding="utf8").splitlines()
    raw = gzip.decompress(gz.read_bytes())
    digest = sha256(raw).hexdigest()
    if digest != meta[1]:
        raise ValueError(f"changed V3 archive {symbol}")
    payload = json.loads(raw)["chart"]["result"][0]
    if payload["meta"]["symbol"] != symbol:
        raise ValueError(f"wrong symbol {symbol}")
    return payload, meta[0]


def _etf_bars(symbol, payload=None):
    if payload is None:
        payload, _ = _verified(symbol)
    dates = pd.to_datetime(payload["timestamp"], unit="s", utc=True).normalize()
    quote = pd.DataFrame(payload["indicators"]["quote"][0], index=dates)
    adjclose = pd.Series(payload["indicators"]["adjclose"][0]["adjclose"], index=dates)
    events = payload.get("events", {})
    splits = sorted((pd.Timestamp(v["date"], unit="s", tz="UTC").normalize(),
                     v["numerator"] / v["denominator"])
                    for v in events.get("splits", {}).values())
    dividends = sorted((pd.Timestamp(v["date"], unit="s", tz="UTC").normalize(), v["amount"])
                       for v in events.get("dividends", {}).values())
    keep = (dates >= DAYS[0]) & (dates <= DAYS[-1])
    quote, adjclose = quote[keep], adjclose[keep]
    rows = DAYS.get_indexer(quote.index)
    if (rows < 0).any():
        raise ValueError(f"{symbol} outside clock")
    bars = np.full((len(DAYS), 13), np.nan)
    ok = np.zeros(len(DAYS), dtype=bool)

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
        bars[r, QUOTE] = c * v
        bars[r, PX] = a
        bars[r, TOTAL] = a / c
        bars[r, SPLIT] = 1.0
        ok[r] = True
    for ex, ratio in splits:
        if ex in DAYS:
            r = DAYS.get_loc(ex)
            if not ok[r]:
                raise ValueError(f"{symbol} split on unusable day {ex}")
            bars[r, SPLIT] = ratio
    for ex, amount in dividends:
        if ex in DAYS:
            r = DAYS.get_loc(ex)
            if not ok[r]:
                raise ValueError(f"{symbol} distribution on unusable day {ex}")
            raw = amount * split_factor(ex)
            bars[r, DIV] = raw if not np.isfinite(bars[r, DIV]) else bars[r, DIV] + raw
    bars[ok & np.isnan(bars[:, DIV]), DIV] = 0.0
    bars[:, OK] = ok.astype(float)
    session = pd.Series(np.where(bars[ok, QUOTE] > 0, bars[ok, QUOTE], np.nan), index=DAYS[ok])
    bars[ok, LIQ] = session.shift(1).rolling(60, min_periods=60).median().to_numpy()
    return bars


def reserve_market(base=None):
    """BTC/ETH columns from the frozen market + five fresh reserve ETFs."""
    base = Market.load(DATA / "market.npz") if base is None else base
    ids = ("BTCUSDT", "ETHUSDT") + RESERVE_V3
    bars = np.full((len(DAYS), len(ids), 13), np.nan)
    bars[:, :2, :] = base.bars[:, :2, :]
    for j, symbol in enumerate(RESERVE_V3):
        bars[:, 2 + j, :] = _etf_bars(symbol)
    kind = np.array([1, 2, 0, 0, 0, 0, 0], dtype=np.int8)
    equity = np.array([False, False] + [s in RESERVE_EQUITY for s in RESERVE_V3])
    return Market(ids=ids, equity=equity, kind=kind, bars=bars, marks=base.marks,
                  trades=base.trades, volumes=base.volumes, funding=base.funding,
                  fx=base.fx, calendar=base.calendar)


def archive_manifest():
    rows = []
    for symbol in RESERVE_V3:
        meta = (V3_RAW / f"{symbol}-daily.source").read_text(encoding="utf8").splitlines()
        rows.append(dict(symbol=symbol, url=meta[0], sha256=meta[1], fetched_utc=meta[2],
                         bytes=(V3_RAW / f"{symbol}-daily.json.gz").stat().st_size))
    return rows
