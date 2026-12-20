import unittest

import numpy as np
import pandas as pd

import selection as SEL
import strategies as S
from market import DAYS, Market


class SelectionChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = Market.load()
        cls.book = S.StrategyBook(cls.m)

    def test_validation_edges(self):
        edges = SEL.validation_edges("2024-01-01")
        expected = [DAYS.get_loc(x) for x in ("2023-01-01", "2023-04-01", "2023-07-01",
                                              "2023-10-01", "2024-01-01")]
        self.assertEqual(edges, expected)
        with self.assertRaises(ValueError):
            SEL.validation_edges("2024-01-02")

    def fake_evaluations(self):
        ev = {cid: dict(segments=[np.nan] * 4, valid=0, median=np.nan, vol=np.nan)
              for cid in S.CONFIG_IDS}
        ev["T02"] = dict(segments=[0.4, 0.6, -0.1, 0.7], valid=4, median=0.5, vol=0.10)
        ev["T03"] = dict(segments=[0.5, 0.5, 0.5, 0.5], valid=4, median=0.5, vol=0.20)
        ev["R01"] = dict(segments=[-0.1, -0.2, 0.3, 0.1], valid=4, median=0.0, vol=0.10)
        ev["R02"] = dict(segments=[0.2, 0.3, np.nan, np.nan], valid=2, median=np.nan, vol=0.10)
        ev["X01"] = dict(segments=[0.2, 0.2, 0.2, 0.2], valid=4, median=0.2, vol=0.0)
        ev["C01"] = dict(segments=[0.1, 0.2, 0.1, 0.2], valid=4, median=0.15, vol=0.05)
        return ev

    def test_family_rules(self):
        families, winner = SEL.family_decisions(self.fake_evaluations())
        self.assertEqual(set(families), {"T", "X", "C"})
        self.assertEqual(families["T"]["config"], "T02")  # tie at 0.5 resolved by config id
        self.assertAlmostEqual(families["T"]["median"], 0.5)
        self.assertAlmostEqual(families["T"]["alloc"], 1.0 / 3.0, delta=1e-12)
        self.assertAlmostEqual(families["C"]["alloc"], 2.0 / 3.0, delta=1e-12)
        self.assertEqual(families["X"]["alloc"], 0.0)  # zero validation vol gets no allocation
        self.assertEqual(winner, "T02")

    def test_no_positive_or_zero_vol_means_no_trade(self):
        ev = {cid: dict(segments=[np.nan] * 4, valid=0, median=np.nan, vol=np.nan)
              for cid in S.CONFIG_IDS}
        families, winner = SEL.family_decisions(ev)
        self.assertEqual((families, winner), ({}, None))
        ev["X01"] = dict(segments=[0.2] * 4, valid=4, median=0.2, vol=0.0)
        families, winner = SEL.family_decisions(ev)
        self.assertEqual(families["X"]["alloc"], 0.0)
        self.assertEqual(winner, "X01")

    def test_select_month_orchestration_and_targets(self):
        def fake(market, book, cid, month):
            value = 0.2 if cid == "T02" else (0.15 if cid == "C01" else -0.1)
            return dict(segments=[value] * 4, valid=4 if value > 0 else 4,
                        median=value, vol=0.1 if value > 0 else np.nan)

        sel = SEL.select_month(self.m, self.book, "2024-01-01",
                               configs=("T02", "C01", "T01"), evaluator=fake)
        self.assertEqual(sel["month"], "2024-01")
        self.assertEqual(sel["families"]["T"]["config"], "T02")
        self.assertEqual(sel["families"]["C"]["config"], "C01")
        self.assertAlmostEqual(sel["allocations"]["T"], 0.5)
        self.assertAlmostEqual(sel["allocations"]["C"], 0.5)
        self.assertEqual(sel["winner"], "T02")
        day = DAYS.get_loc("2023-11-30")
        merged = SEL.composite_targets(self.book, sel, day)
        expected = {}
        for family, alloc in sel["allocations"].items():
            for symbol, value in self.book.targets(sel["families"][family]["config"], day).items():
                expected[symbol] = expected.get(symbol, 0.0) + alloc * value
        for symbol, value in expected.items():
            self.assertAlmostEqual(merged[symbol], value, delta=1e-12)
        self.assertEqual(set(merged), set(expected))
        winner = SEL.winner_targets(self.book, sel, day)
        self.assertEqual(winner, self.book.targets("T02", day))

    def test_evaluate_config_real_smoke(self):
        ev = SEL.evaluate_config(self.m, self.book, "C03", "2024-01-01")
        self.assertEqual(len(ev["segments"]), 4)
        self.assertEqual(ev["valid"], 4)
        self.assertTrue(np.isfinite(ev["median"]))
        self.assertTrue(np.isfinite(ev["vol"]))
        self.assertEqual(len(ev["result"].equity), 730)
        self.assertTrue(np.isfinite(ev["result"].equity).all())


if __name__ == "__main__":
    unittest.main()
