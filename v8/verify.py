"""Read-only checks of an archived V8 run: V7 ablation gate plus zero residual at 100k."""
import argparse
from pathlib import Path

import pandas as pd

from v7.verify import check as _check


def check(folder):
    _check(folder)
    rows = pd.read_csv(folder / "stress" / "scenarios.csv").set_index("name")
    residual = float(rows.loc["100000", "residual"])
    if abs(residual) > 1e-10:
        raise ValueError(f"100000 terminal exposure not zero: {residual}")
    for name in ("30000", "cost2", "delay", "joint", "old_etf", "new_etf"):
        if abs(float(rows.loc[name, "residual"])) > 1e-10:
            raise ValueError(f"residual exposure {name}")
    print("100000 residual", residual, "final", float(rows.loc["100000", "final"]),
          "sharpe", float(rows.loc["100000", "sharpe"]),
          "cagr", float(rows.loc["100000", "cagr"]),
          "event_mdd", float(rows.loc["100000", "event_mdd"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    check(cli.parse_args().folder)
