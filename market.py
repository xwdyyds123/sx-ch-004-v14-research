"""Frozen trading inputs. All dates denote the UTC day of execution, never of the signal."""
from dataclasses import dataclass, replace
from datetime import timedelta
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

from fetch_etf import CORE, ROOT
from sources import BEGIN, STOP, COINS

DAYS = pd.date_range(BEGIN, STOP, inclusive="left", tz="UTC")
TRAIN = DAYS.get_loc("2021-12-01")
SCORE = DAYS.get_loc("2023-12-01")
MIGRATE = DAYS.get_loc("2025-12-01")
PRIMARY = list(COINS) + CORE
RESERVE = "VNQ EEM EFA HYG XLE TLT SLV".split()
US_EQUITY = {"SPY", "VNQ", "EEM", "EFA", "XLE"}
# Column positions of the typed arrays passed to the replay kernel.
OPEN, HIGH, LOW, CLOSE, VOLUME, QUOTE, PX, LIQ, DIV, PAY, SPLIT, TOTAL, OK = range(13)
SESSION, END_SLOT, SETTLE, SEC, TAF, TAF_CAP, CAT, BTC_TICK, BTC_MIN, ETH_MIN, ETH_MM = range(11)
DATA = ROOT / "data"


def trading_calendar(days=DAYS):
    from audit import HOLIDAYS
    closed = set(HOLIDAYS.strftime("%Y-%m-%d"))
    closed.update(("2020-11-26 2020-12-25 2021-01-01 2021-01-18 2021-02-15 2021-04-02 "
                   "2021-05-31 2021-07-05 2021-09-06 2021-11-25 2026-12-25").split())
    early = set(("2020-11-27 2020-12-24 2021-11-26 2022-11-25 2023-07-03 2023-11-24 "
                 "2024-07-03 2024-11-29 2024-12-24 2025-07-03 2025-11-28 2025-12-24 "
                 "2026-11-27").split())

    def clearing(d):
        if d.isoformat() == "2025-01-09":
            return True
        bank_holiday = (d.month == 10 and d.weekday() == 0 and 8 <= d.day <= 14) or (
            d.month == 11 and (d.day == 11 or (d.day == 12 and d.weekday() == 0)))
        return d.weekday() < 5 and d.isoformat() not in closed and not bank_holiday

    def fee(day, table):
        return next(value for since, value in reversed(table) if day >= since)

    result = np.empty((len(days), 11))
    ny = ZoneInfo("America/New_York")
    for i, dt in enumerate(days):
        day = dt.date().isoformat()
        session = dt.weekday() < 5 and day not in closed
        close = pd.Timestamp(dt.date(), tz=ny).replace(hour=13 if day in early else 16)
        lag = 2 if day < "2024-05-28" else 1
        settle = dt.date()
        while lag:
            settle += timedelta(days=1)
            lag -= int(clearing(settle))
        sec = fee(day, [("2020", 22.1), ("2021-02-25", 5.1), ("2022-05-14", 22.9),
                        ("2023-02-27", 8), ("2024-05-22", 27.8), ("2025-05-14", 0),
                        ("2026-04-04", 20.6)])
        taf, cap = fee(day, [("2020", (.000119, 5.95)), ("2022", (.000130, 6.49)),
                             ("2023", (.000145, 7.27)), ("2024", (.000166, 8.30)),
                             ("2026", (.000195, 9.79)), ("2026-10-01", (0, 0))])
        cat = fee(day, [("2020", 0), ("2024-09-01", 35), ("2024-10-01", 48),
                        ("2025", 35), ("2025-07-01", 22), ("2025-12-01", 0), ("2026-05-01", 3)])
        # 00:15 UTC decisions precede the intraday rule changes, so use the next day.
        btc_min = fee(day, [("2020", 5), ("2023-11-03", 100), ("2026-04-15", 50)])
        eth_mm = fee(day, [("2020", .005), ("2022-09-13", .0065), ("2023-12-25", .004)])
        result[i] = (session, close.tz_convert("UTC").hour*4-1, (settle-days[0].date()).days,
                     sec/1e6, taf, cap, cat/1e6, .1 if day >= "2022-02-16" else .01,
                     btc_min, 20 if day >= "2023-11-03" else 5, eth_mm)
    return result


@dataclass
class Market:
    ids: tuple
    equity: np.ndarray
    # risk class 0=ETF, 1=BTC contract specification, 2=ETH specification
    kind: np.ndarray
    bars: np.ndarray
    marks: np.ndarray
    trades: np.ndarray
    volumes: np.ndarray
    funding: np.ndarray
    fx: np.ndarray
    calendar: np.ndarray

    @property
    def nperp(self):
        return int(np.count_nonzero(self.kind))

    def subset(self, names):
        # Keep stable economic order for execution and ties, independent of request order.
        if len(set(names)) != len(names) or not set(names).issubset(self.ids):
            raise ValueError("unknown or duplicate asset identity")
        ix = [i for i, v in enumerate(self.ids) if v in names]
        p = [i for i in ix if self.kind[i]]
        return replace(self, ids=tuple(self.ids[i] for i in ix), kind=self.kind[ix],
                       equity=self.equity[ix], bars=np.ascontiguousarray(self.bars[:, ix]),
                       marks=np.ascontiguousarray(self.marks[:, :, p]),
                       trades=np.ascontiguousarray(self.trades[:, :, p]),
                       volumes=np.ascontiguousarray(self.volumes[:, :, p]),
                       funding=np.ascontiguousarray(self.funding[:, :, p]))

    def save(self, path):
        np.savez_compressed(path, **vars(self))

    @classmethod
    def load(cls, path=DATA / "market.npz"):
        with np.load(path, allow_pickle=False) as packet:
            fields = dict(packet)
        fields["ids"] = tuple(map(str, fields["ids"]))
        return cls(**fields)
