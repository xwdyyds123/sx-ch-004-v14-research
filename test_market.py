import gzip
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from fetch_etf import RAW, cached
from market import (CLOSE, DAYS, DIV, END_SLOT, HIGH, LIQ, LOW, MIGRATE, OK, OPEN, PAY, PX,
                    QUOTE, SCORE, SEC, SESSION, SETTLE, SPLIT, TAF, TAF_CAP, TOTAL, TRAIN, VOLUME,
                    Market)

FIRST_DAY = DAYS[0]
WINDOW = DAYS >= pd.Timestamp("2021-12-01", tz="UTC")
DIV_COUNTS = {"SPY": 20, "IEF": 60, "TIP": 46, "LQD": 60, "GLD": 0, "PDBC": 6, "VNQ": 20,
              "EEM": 11, "EFA": 11, "HYG": 60, "XLE": 20, "TLT": 60, "SLV": 0}


class MarketFile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = Market.load()
        cls.b = cls.m.bars
        cls.ids = cls.m.ids

    def column(self, symbol, col):
        return self.b[:, self.ids.index(symbol), col]

    def test_layout(self):
        m = self.m
        self.assertEqual(m.ids, ("BTCUSDT", "ETHUSDT", "SPY", "IEF", "TIP", "LQD", "GLD", "PDBC",
                                 "VNQ", "EEM", "EFA", "HYG", "XLE", "TLT", "SLV"))
        self.assertEqual(m.bars.shape, (2252, 15, 13))
        self.assertEqual(m.marks.shape, (2252, 96, 2))
        self.assertEqual(m.trades.shape, (2252, 96, 2))
        self.assertEqual(m.volumes.shape, (2252, 96, 2))
        self.assertEqual(m.funding.shape, (2252, 96, 2))
        self.assertEqual(m.fx.shape, (2252,))
        self.assertEqual(m.calendar.shape, (2252, 11))
        self.assertEqual(m.bars.dtype, np.float64)
        self.assertEqual(list(m.kind), [1, 2] + [0] * 13)
        self.assertEqual(m.nperp, 2)
        self.assertEqual([s for s, e in zip(m.ids, m.equity) if e],
                         ["SPY", "VNQ", "EEM", "EFA", "XLE"])
        self.assertNotIn("UUP", m.ids)
        self.assertEqual((TRAIN, SCORE, MIGRATE),
                         (DAYS.get_loc("2021-12-01"), DAYS.get_loc("2023-12-01"),
                          DAYS.get_loc("2025-12-01")))

    def test_trading_calendar(self):
        cal = self.m.calendar
        row = DAYS.get_loc
        self.assertEqual(int(cal[TRAIN:, SESSION].sum()), 1254)
        self.assertEqual(int(cal[row("2025-01-09"), SESSION]), 0)
        self.assertEqual(int(cal[row("2025-11-28"), END_SLOT]), 71)  # 13:00 EST
        self.assertEqual(int(cal[row("2024-07-03"), END_SLOT]), 67)  # 13:00 EDT
        self.assertEqual(int(cal[row("2025-07-03"), END_SLOT]), 67)
        self.assertEqual(int(cal[row("2026-11-27"), END_SLOT]), 71)
        self.assertEqual(int(cal[row("2024-01-02"), END_SLOT]), 83)  # 16:00 EST
        self.assertEqual(int(cal[row("2024-07-05"), END_SLOT]), 79)  # 16:00 EDT
        # Settlement: 2024-05-23 T+2 to 05-28; 05-24 and 05-28 T+1 to 05-29.
        for day, gap in (("2024-05-23", 5), ("2024-05-24", 5), ("2024-05-28", 1)):
            self.assertEqual(int(cal[row(day), SETTLE]) - row(day), gap)
        self.assertAlmostEqual(cal[row("2024-01-02"), SEC], 8e-6)
        self.assertAlmostEqual(cal[row("2025-05-14"), SEC], 0.0)
        self.assertAlmostEqual(cal[row("2026-04-06"), SEC], 20.6e-6)
        self.assertAlmostEqual(cal[row("2026-09-30"), TAF], 0.000195)
        self.assertAlmostEqual(cal[row("2026-09-30"), TAF_CAP], 9.79)
        self.assertAlmostEqual(cal[row("2026-10-01"), TAF], 0.0)
        self.assertAlmostEqual(cal[row("2026-10-01"), TAF_CAP], 0.0)

    def test_etf_bars_complete_in_window(self):
        sessions = WINDOW & (self.m.calendar[:, SESSION] == 1)
        self.assertEqual(int(sessions.sum()), 1254)
        for symbol in self.ids[2:]:
            bars = self.b[:, self.ids.index(symbol), :]
            self.assertTrue((bars[sessions, OK] == 1).all(), symbol)
            for col in (OPEN, HIGH, LOW, CLOSE, VOLUME, QUOTE, PX, TOTAL, SPLIT, DIV):
                self.assertTrue(np.isfinite(bars[sessions, col]).all(), (symbol, col))
            o, h, l, c = (bars[sessions, k] for k in (OPEN, HIGH, LOW, CLOSE))
            self.assertTrue(((h >= np.maximum(o, c)) & (l <= np.minimum(o, c)) & (l > 0)).all())
            self.assertTrue(np.allclose(bars[sessions, QUOTE], c * bars[sessions, VOLUME],
                                        rtol=1e-12))
            self.assertTrue(np.allclose(bars[sessions, PX], c * bars[sessions, TOTAL], rtol=1e-12))
            self.assertTrue((bars[sessions, SPLIT] >= 1).all())
        # Non-session rows stay empty for ETFs; perps keep their UTC daily bars.
        saturday = DAYS.get_loc("2023-01-07")
        self.assertTrue(np.isnan(self.b[saturday, 2:, CLOSE]).all())
        self.assertTrue((self.b[saturday, 2:, OK] == 0).all())
        self.assertTrue(np.isfinite(self.b[saturday, :2, CLOSE]).all())
        early = DAYS.get_loc("2020-12-01")
        self.assertTrue(np.isnan(self.column("IEF", CLOSE)[early]))
        self.assertTrue(np.isfinite(self.column("SPY", CLOSE)[early]))

    def test_warmup_coverage_asymmetry(self):
        # SPY/XLE were cached from the older 2020-10 series; the other 12 ETFs start 2021-01-04.
        for symbol in self.ids[2:]:
            first = np.flatnonzero(self.column(symbol, OK) == 1)[0]
            expected = "2020-10-01" if symbol in ("SPY", "XLE") else "2021-01-04"
            self.assertEqual(str(DAYS[first].date()), expected, symbol)

    def test_xle_split_reconstruction(self):
        row = DAYS.get_loc
        before, on = row("2025-12-04"), row("2025-12-05")
        raw = self.column("XLE", CLOSE)
        self.assertAlmostEqual(raw[before] / raw[on], 2.0, delta=0.02)
        self.assertEqual(self.column("XLE", SPLIT)[on], 2.0)
        self.assertEqual(self.column("XLE", SPLIT)[before], 1.0)
        total = self.column("XLE", TOTAL)
        self.assertAlmostEqual(total[on] / total[before], 2.0, delta=0.02)
        px = self.column("XLE", PX)
        self.assertLess(abs(px[on] / px[before] - 1), 0.01)
        volume = self.column("XLE", VOLUME)
        self.assertLess(volume[before] / volume[on], 1.0)  # raw pre-split shares are fewer
        # Raw close equals the Yahoo split-adjusted close only after undoing the split.
        payload = json.loads(gzip.decompress(cached("XLE").read_bytes()))["chart"]["result"][0]
        stamps = pd.to_datetime(payload["timestamp"], unit="s", utc=True).normalize()
        quote = pd.Series(payload["indicators"]["quote"][0]["close"], index=stamps)
        self.assertAlmostEqual(raw[before], quote[DAYS[before]] * 2, delta=0.02)
        self.assertAlmostEqual(raw[on], quote[DAYS[on]], delta=0.01)

    def test_distributions(self):
        sessions = WINDOW & (self.m.calendar[:, SESSION] == 1)
        for symbol, count in DIV_COUNTS.items():
            div = self.column(symbol, DIV)
            self.assertEqual(int((div[sessions] > 0).sum()), count, symbol)
            self.assertTrue((div[sessions] >= 0).all())
        xle = self.column("XLE", DIV)
        # Pre-split distribution is stored in the raw units of its ex-date (0.749 -> 0.373 post).
        self.assertAlmostEqual(xle[DAYS.get_loc("2025-09-22")], 0.7487, delta=0.002)
        self.assertAlmostEqual(xle[DAYS.get_loc("2025-12-22")], 0.373, delta=0.001)
        pay = self.column("XLE", PAY)
        self.assertEqual(pay[DAYS.get_loc("2025-12-22")], 2.0)
        spy_pay = self.column("SPY", PAY)
        spy_rows = np.flatnonzero(np.isfinite(spy_pay))
        self.assertTrue((spy_pay[spy_rows] >= 40).all() and (spy_pay[spy_rows] <= 50).all())
        for symbol, count in ((s, 0) for s in DIV_COUNTS if s not in ("SPY", "XLE")):
            self.assertEqual(int(np.isfinite(self.column(symbol, PAY)).sum()), count, symbol)

    def test_liquidity_is_trailing(self):
        for symbol in ("IEF", "SPY"):
            bars = self.b[:, self.ids.index(symbol), :]
            ok = np.flatnonzero(bars[:, OK] == 1)
            quote = bars[ok, QUOTE]
            liq = bars[ok, LIQ]
            self.assertTrue(np.isnan(liq[:60]).all())
            self.assertTrue(np.isfinite(liq[60:]).all())
            for k in (60, 75, len(ok) - 1):
                self.assertAlmostEqual(liq[k], np.median(quote[k - 60:k]), delta=1e-6)
            self.assertTrue(np.isnan(bars[0, LIQ]))
        # Perp liquidity uses the previous 60 UTC days of daily quote turnover.
        bars = self.b[:, 0, :]
        self.assertTrue(np.isnan(bars[:60, LIQ]).all())
        self.assertAlmostEqual(bars[100, LIQ], np.median(bars[40:100, QUOTE]), delta=1e-3)

    def test_perp_bars_marks_funding(self):
        for p, symbol in enumerate(self.ids[:2]):
            bars = self.b[:, p, :]
            self.assertTrue((bars[:, OK] == 1).all())
            self.assertTrue(np.isfinite(bars[:, :7]).all())
            self.assertTrue(np.allclose(bars[:, PX], bars[:, CLOSE]))
            self.assertTrue((bars[:, TOTAL] == 1).all() and (bars[:, DIV] == 0).all())
            self.assertTrue((bars[:, SPLIT] == 1).all())
            o, h, l, c = (bars[:, k] for k in (OPEN, HIGH, LOW, CLOSE))
            self.assertTrue(((h >= np.maximum(o, c)) & (l <= np.minimum(o, c)) & (l > 0)).all())
            marks = self.m.marks[:, :, p]
            self.assertTrue(np.isfinite(marks).all() and (marks > 0).all())
            trades = self.m.trades[:, :, p]
            self.assertTrue(np.isfinite(trades).all() and (trades > 0).all())
            volumes = self.m.volumes[:, :, p]
            self.assertTrue(np.isfinite(volumes).all() and (volumes >= 0).all())
            self.assertTrue(np.allclose(volumes.sum(axis=1), bars[:, VOLUME]))
            self.assertEqual(int((volumes[WINDOW] == 0).sum()), 12 if p == 0 else 7)
            # Daily close equals the last 15-minute contract close of the UTC day.
            self.assertTrue(np.allclose(bars[:, CLOSE], trades[:, 95]))
            rates = self.m.funding[:, :, p]
            self.assertEqual(int(np.isfinite(rates).sum()), 2252 * 3)
            filled = np.argwhere(np.isfinite(rates))
            self.assertEqual(sorted(set(filled[:, 1].tolist())), [0, 32, 64])
            self.assertEqual(set(np.unique(np.isfinite(rates).sum(axis=1)).tolist()), {3})
            self.assertLess(np.abs(rates[np.isfinite(rates)]).max(), 0.01)
        # A gap-filled mark slot matches the archived gap response.
        gap = json.loads((RAW / "gap-BTCUSDT-1659225600000.json").read_bytes())
        r = DAYS.get_loc("2022-07-31")
        self.assertEqual(self.m.marks[r, 0, 0], float(gap[0][4]))
        # The special 2023-11-10 03:45 slot is rebuilt from the 15-minute minute series.
        minute = json.loads((RAW / "minute-BTCUSDT-1699587900000.json").read_bytes())
        r = DAYS.get_loc("2023-11-10")
        self.assertEqual(self.m.marks[r, 15, 0], float(minute[-1][4]))

    def test_fx_valuation_series(self):
        fx = self.m.fx
        self.assertTrue(np.isfinite(fx).all())
        self.assertEqual(int(np.isfinite(fx).sum()), 2252)
        self.assertGreater(fx.min(), 0.95)
        self.assertLess(fx.max(), 1.05)
        # Warm-up days come from the archived venue reference; Coinbase takes over
        # from the scoring window start.
        venue = json.loads((RAW / "evidence" / "usdt-usd-venue.json").read_bytes())
        self.assertEqual(fx[0], float(venue[0][4]))
        self.assertEqual(fx[TRAIN - 1], float(venue[TRAIN - 1][4]))
        self.assertAlmostEqual(fx[TRAIN], 1.0005, delta=1e-9)

    def test_subset_and_roundtrip(self):
        part = self.m.subset(["SPY", "BTCUSDT"])
        self.assertEqual(part.ids, ("BTCUSDT", "SPY"))
        self.assertEqual(part.bars.shape, (2252, 2, 13))
        self.assertEqual(part.marks.shape, (2252, 96, 1))
        self.assertEqual(part.trades.shape, (2252, 96, 1))
        self.assertEqual(part.volumes.shape, (2252, 96, 1))
        self.assertEqual(part.nperp, 1)
        self.assertEqual(list(part.kind), [1, 0])
        self.assertTrue(np.array_equal(part.bars[:, 1], self.b[:, self.ids.index("SPY")],
                                       equal_nan=True))
        for bad in (["SPY", "SPY"], ["NOPE"]):
            with self.assertRaises(ValueError):
                self.m.subset(bad)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "market.npz"
            self.m.save(path)
            again = Market.load(path)
            self.assertTrue(np.array_equal(again.bars, self.m.bars, equal_nan=True))
            self.assertTrue(np.array_equal(again.marks, self.m.marks, equal_nan=True))
            self.assertTrue(np.array_equal(again.trades, self.m.trades, equal_nan=True))
            self.assertTrue(np.array_equal(again.volumes, self.m.volumes, equal_nan=True))
            self.assertTrue(np.array_equal(again.fx, self.m.fx, equal_nan=True))
            self.assertEqual(again.ids, self.m.ids)


if __name__ == "__main__":
    unittest.main()
