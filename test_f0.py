import csv
import unittest
from datetime import date
import pandas as pd
from audit import coverage, SESSIONS, ROOT


def read(name):
    with (ROOT / name).open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


class F0Checks(unittest.TestCase):
    def test_missing_bar_cannot_be_hidden_by_duplicate(self):
        dates = SESSIONS[:3]
        result = coverage(dates[[0, 0, 2]], dates)
        self.assertEqual((result["missing"], result["duplicates"]), (1, 1))

    def test_calendar(self):
        self.assertEqual(len(SESSIONS), 1254)
        self.assertNotIn(pd.Timestamp("2025-01-09", tz="UTC"), SESSIONS)
        self.assertIn(pd.Timestamp("2025-11-28", tz="UTC"), SESSIONS)

    def test_window(self):
        rows = read("coverage.csv")
        self.assertEqual(len(rows), 18)
        for r in rows:
            self.assertEqual(r["months"], "60", r)
            self.assertEqual(r["ordered"], "True", r)
            for key in ("missing", "extra", "duplicates", "invalid"):
                self.assertEqual(r[key], "0", r)
            if r["series"] != "1d":
                self.assertEqual(r["manifest_match"], "True")
        self.assertEqual(sum(int(r["zero_volume"] or 0) for r in rows), 19)
        self.assertEqual(next(r["splits"] for r in rows if r["symbol"] == "XLE"), "1")

    def test_settlement(self):
        rows = read("settlement.csv")
        for symbol, n in (("BTCUSDT", 175296), ("ETHUSDT", 175296), ("USDT-USD", 1826)):
            group = [r for r in rows if r["symbol"] == symbol]
            start = date(2021, 12, 1)
            for row in group:
                self.assertEqual(row["status"], "ok", row)
                self.assertEqual(date.fromisoformat(row["start"]), start)
                start = date.fromisoformat(row["end_exclusive"])
            self.assertEqual(start, date(2026, 12, 1))
            self.assertEqual(sum(int(r["rows"]) for r in group), n)
        self.assertEqual(sum(int(r["missing_before"]) for r in rows), 674)
        self.assertEqual([r["minute_count"] for r in rows if r["minute_url"]], ["15", "15"])
