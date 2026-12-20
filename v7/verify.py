"""Read-only checks of an archived V7 run (study, stress, randomized in one folder)."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from v6.verify import check_files

PRIMARY = ["cash_slice", "no_selection", "equal_alloc"]


def check(folder):
    check_files(folder, ("study", "stress", "randomized"))
    study, stress, rng = folder / "study", folder / "stress", folder / "randomized"
    nav = pd.read_csv(study / "curves.csv.gz", index_col=0, parse_dates=True)
    assert len(nav) == 1097
    assert nav.index.equals(pd.date_range("2023-11-30", periods=1097, tz="UTC"))
    t = pd.read_csv(study / "metrics.csv").set_index("name")
    for name, row in t.iterrows():
        trace = pd.read_csv(study / (name + ".csv.gz"), index_col=0)
        np.testing.assert_allclose(trace.nav, nav[name].iloc[1:], rtol=0, atol=1e-8)
        np.testing.assert_allclose(row.final, nav[name].iat[-1], rtol=0, atol=1e-8)
        if not (row.max_nav_diff <= .01 and row.max_ledger_diff <= .01
                and abs(row.residual) <= 1e-10):
            raise ValueError(f"ledger or closure error {name}")
    daily = nav.joint.pct_change().iloc[1:]
    sr = np.sqrt(365) * daily.mean() / daily.std()
    monthly = nav.joint.resample("ME").last().pct_change().iloc[1:]
    np.testing.assert_allclose(
        [sr, (nav.joint.iat[-1] / 10000) ** (365 / 1096) - 1,
         (monthly > 0).mean(),
         monthly.max() / monthly[monthly > 0].sum()],
        t.loc["joint", ["sharpe", "cagr", "positive_ratio", "concentration"]].to_numpy(float))
    tests = pd.read_csv(study / "paired.csv")
    primary = tests[(tests.seed == 20260917) & (tests.block == 20)].set_index("control")
    mechanisms = primary.loc[PRIMARY]
    rejected = (mechanisms.holm <= .05) & (mechanisms.lower > 0)
    np.testing.assert_array_equal(rejected, mechanisms.passed)
    if not rejected.any():
        raise ValueError("no pre-registered ablation passes")
    cash = tests[tests.control == "cash_slice"]
    if not ((cash.holm <= .05) & (cash.lower > 0)).all():
        raise ValueError("cash_slice ablation not robust across seeds/blocks")
    diff = pd.read_csv(study / "differences.csv", index_col=0)
    expected = nav.pct_change().iloc[1:]
    np.testing.assert_allclose(diff, expected[diff.columns].rsub(expected.joint, axis=0),
                               atol=1e-12)
    np.testing.assert_allclose(primary.loc[diff.columns, "observed"],
                               diff.mean() * 365, atol=1e-12)
    rows = pd.read_csv(stress / "scenarios.csv").set_index("name")
    np.testing.assert_allclose(rows.loc["joint", "final"], nav.joint.iat[-1])
    for name in ["joint", "30000", "delay", "cost2", "old_etf", "new_etf"]:
        if not abs(rows.loc[name, "residual"]) <= 1e-10:
            raise ValueError(f"residual exposure {name}")
    summary = pd.read_csv(rng / "summary.csv")
    np.testing.assert_array_equal(summary.seed, np.arange(20260917, 20260923))
    for row in summary.itertuples():
        null = pd.read_csv(rng / f"null-{row.seed}.csv")
        paths = pd.read_csv(rng / f"controls-{row.seed}.csv")
        np.testing.assert_array_equal(null.trial, np.arange(100))
        np.testing.assert_array_equal(paths.trial, np.arange(row.generated))
        valid = ((paths.turnover / row.turnover - 1).abs() <= .1 + 1e-12) & (
            (paths.exposure / row.exposure - 1).abs() <= .1 + 1e-12) & np.isfinite(paths.sharpe)
        np.testing.assert_array_equal(valid, paths.valid)
        np.testing.assert_allclose(
            [sr, valid.sum(), (1 + (null.sharpe >= sr).sum()) / 101,
             (1 + (paths.sharpe[valid] >= sr).sum()) / (1 + valid.sum())],
            [row.observed, row.valid, row.null_p, row.p])
    print("paired mechanisms (seed 20260917, block 20):")
    print(mechanisms[["delta_sr", "observed", "lower", "p", "holm", "passed"]].round(5))
    print("cash_slice robust seeds/blocks:", len(cash), "all pass:",
          bool(((cash.holm <= .05) & (cash.lower > 0)).all()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    check(cli.parse_args().folder)
