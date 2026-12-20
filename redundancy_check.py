"""Factor redundancy check on the first 24-month training slice (pre-registration §5).

For every pair of factors in the same market, compute the Spearman rank correlation
across time per asset on the training slice 2021-12-01..2023-11-30 (rows strictly
before the first scoring month 2023-12), take absolute values, and take the median
across assets. The check is descriptive: it does not eliminate any factor.

Inputs come from run_diagnostics.inputs(); no future rows enter the slice.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import run_diagnostics as R
from factors import calculate, redundancy
from market import Market

TRAIN_START = pd.Timestamp("2021-12-01", tz="UTC")
TRAIN_END = pd.Timestamp("2023-12-01", tz="UTC")


def signals(market, name, data):
    bars, available, *_ = data[name]
    clock = bars["close"].index
    idx = clock[(clock >= TRAIN_START) & (clock < TRAIN_END)]
    sliced = {key: value.loc[idx] for key, value in bars.items()}
    return calculate(sliced, name, available.loc[idx])


def matrix(market, name, data):
    return redundancy(signals(market, name, data))


def top_pairs(table):
    table = table.reindex(index=table.columns, columns=table.columns)
    upper = table.where(np.triu(np.ones(table.shape, bool), 1))
    stacked = upper.stack().dropna().sort_values(ascending=False).rename("median_abs_spearman")
    return stacked.reset_index().rename(columns={"level_0": "factor_a", "level_1": "factor_b"})


def group_means(pairs):
    frame = pairs.dropna().assign(a=lambda x: x.factor_a.str[0], b=lambda x: x.factor_b.str[0])
    means = frame.groupby(["a", "b"]).median_abs_spearman.mean()
    letters = sorted(set(frame.a) | set(frame.b))
    table = pd.DataFrame(np.nan, index=letters, columns=letters)
    for a in letters:
        for b in letters:
            key = (a, b) if (a, b) in means.index else (b, a)
            if key in means.index:
                table.loc[a, b] = means.loc[key]
    return table.round(3)


if __name__ == "__main__":
    market = Market.load()
    data = R.inputs(market)
    for name in ("etf", "perp"):
        table = matrix(market, name, data)
        table.to_csv(f"factor-redundancy-{name}.csv", float_format="%g")
        pairs = top_pairs(table)
        pairs.to_csv(f"factor-redundancy-pairs-{name}.csv", index=False, float_format="%g")
        values = pairs["median_abs_spearman"].dropna()
        print(f"\n{name}: {table.shape[0]} factors, pairs={len(values)}, "
              f"median={values.median():.3f}, p90={values.quantile(0.9):.3f}, max={values.max():.3f}")
        print(pairs.head(8).to_string(index=False))
        print("group means:\n", group_means(pairs).to_string())
        for a, b in (("M01", "T01"), ("M04", "T01"), ("R03", "T03"), ("R01", "R03")):
            if a in table.index and b in table.index:
                print(f"  {a}-{b}: {table.loc[a, b]:.3f}")
