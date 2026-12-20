"""Read-only checks of two archived V6 runs. Paths are the two run roots."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd


def check_files(folder, steps):
    ledger = [json.loads(line) for line in (folder/"ledger.jsonl").read_text().splitlines()]
    finished = [r for r in ledger if r.get("status") == "completed"]
    if {r["step"] for r in finished} != set(steps):
        raise ValueError("incomplete steps")
    n = 0
    for item in finished:
        for file, expected in item["outputs"].items():
            path = folder/item["step"]/file
            if sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"changed output {path}")
            n += 1
    print(folder.name, ledger[0]["git"][:7], n, "files checked")


def check(main, random):
    if main.resolve() == random.resolve():
        check_files(main, ("study", "stress", "randomized"))
    else:
        check_files(main, ("study", "stress"))
        check_files(random, ("randomized",))
    study, stress, rng = main/"study", main/"stress", random/"randomized"
    nav = pd.read_csv(study/"curves.csv.gz", index_col=0, parse_dates=True)
    if len(nav) != 1097 or not nav.index.equals(pd.date_range("2023-11-30", periods=1097, tz="UTC")):
        raise ValueError("missing dates")
    t = pd.read_csv(study/"metrics.csv").set_index("name")
    for name, row in t.iterrows():
        trace = pd.read_csv(study/(name+".csv.gz"), index_col=0)
        np.testing.assert_allclose(trace.nav, nav[name].iloc[1:], rtol=0, atol=1e-8)
        np.testing.assert_allclose(row.final, nav[name].iat[-1], rtol=0, atol=1e-8)
        if not (row.max_nav_diff <= .01 and row.max_ledger_diff <= .01 and abs(row.residual) <= 1e-10):
            raise ValueError(f"ledger or closure error {name}")
    daily = nav.joint.pct_change().iloc[1:]
    sr = np.sqrt(365)*daily.mean()/daily.std()
    monthly = nav.joint.resample("ME").last().pct_change().iloc[1:]
    np.testing.assert_allclose([sr, (nav.joint.iat[-1]/10000)**(365/1096)-1,
                                (monthly > 0).mean(), monthly.max()/monthly[monthly > 0].sum()],
                               t.loc["joint", ["sharpe", "cagr", "positive_ratio", "concentration"]].to_numpy(float))
    tests = pd.read_csv(study/"paired.csv")
    primary = tests[(tests.seed == 20260917) & (tests.block == 20)].set_index("control")
    mechanisms = primary.loc[["no_selection", "no_confirm", "equal_alloc"]]
    rejected = (mechanisms.holm <= .05) & (mechanisms.lower > 0)
    np.testing.assert_array_equal(rejected, mechanisms.passed)
    diff = pd.read_csv(study/"differences.csv", index_col=0)
    expected = nav.pct_change().iloc[1:]
    np.testing.assert_allclose(diff, expected[diff.columns].rsub(expected.joint, axis=0), atol=1e-12)
    np.testing.assert_allclose(primary.loc[diff.columns, "observed"], diff.mean()*365, atol=1e-12)
    stress_rows = pd.read_csv(stress/"scenarios.csv").set_index("name")
    np.testing.assert_allclose(stress_rows.loc["joint", "final"], nav.joint.iat[-1])
    for name in ["joint", "30000", "delay", "cost2", "old_etf", "new_etf"]:
        if not abs(stress_rows.loc[name, "residual"]) <= 1e-10:
            raise ValueError(f"residual exposure {name}")
    large = pd.read_csv(stress/"100000.csv.gz")
    early = pd.read_csv(stress/"early_exit_100000.csv.gz")
    np.testing.assert_allclose(large.exposure.iat[-1], stress_rows.loc["100000", "residual"])
    print("100k residual PDBC shares", large.qty_PDBC.sum(), "early exit exposure", early.exposure.iat[-1])
    params = stress_rows.loc[stress_rows.index.str.contains("=")]
    if len(params) != 26:
        raise ValueError("parameter grid incomplete")
    summary = pd.read_csv(rng/"summary.csv")
    np.testing.assert_array_equal(summary.seed, np.arange(20260917, 20260923))
    for row in summary.itertuples():
        null = pd.read_csv(rng/f"null-{row.seed}.csv")
        paths = pd.read_csv(rng/f"controls-{row.seed}.csv")
        np.testing.assert_array_equal(null.trial, np.arange(100))
        np.testing.assert_array_equal(paths.trial, np.arange(row.generated))
        valid = ((paths.turnover/row.turnover-1).abs() <= .1+1e-12) & (
            (paths.exposure/row.exposure-1).abs() <= .1+1e-12) & np.isfinite(paths.sharpe)
        np.testing.assert_array_equal(valid, paths.valid)
        np.testing.assert_allclose([sr, valid.sum(), (1+(null.sharpe >= sr).sum())/101,
                                    (1+(paths.sharpe[valid] >= sr).sum())/(1+valid.sum())],
                                   [row.observed, row.valid, row.null_p, row.p])
    print("Main bootstrap lower", primary.loc["bstar", "lower"],
          "Holm passes", int(rejected.sum()), "of 3",
          "positive perturbations", int(((params.delta > 0) & (params.final > 10000)).sum()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("main", type=Path)
    cli.add_argument("random", type=Path)
    args = cli.parse_args()
    check(args.main, args.random)
