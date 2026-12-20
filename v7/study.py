"""V7 confirmation replay: identical V6 main policy; pre-registered module ablations."""
import numpy as np
import pandas as pd

from task7_analysis import resampled_annual_mean
from v1_search import SEEDS, sharpe
from v2.factors import holm
import v6.study as V6

CONTROLS = ["cash_slice", "no_selection", "equal_alloc", "confirm", "no_confirm",
            "monthly", "bstar"]
PRIMARY = ("cash_slice", "no_selection", "equal_alloc")


def paired(out, nav):
    ret = nav.pct_change().iloc[1:]
    diff = ret[CONTROLS].rsub(ret.joint, axis=0)
    diff.to_csv(out / "differences.csv")
    rows = []
    for seed in SEEDS:
        for block in (20, 10, 40):
            group = []
            for control in CONTROLS:
                x = diff[control]
                observed = x.mean() * 365
                draws = resampled_annual_mean(x, block, draws=10000, seed=seed)
                p = (1 + np.sum(draws - observed >= observed)) / (len(draws) + 1)
                group.append(dict(control=control, seed=seed, block=block,
                                  delta_sr=sharpe(ret.joint) - sharpe(ret[control]),
                                  observed=observed, lower=np.percentile(draws, 5), p=p))
            tests = [row for row in group if row["control"] in PRIMARY]
            for row, adjusted in zip(tests, holm(np.array([r["p"] for r in tests]))):
                row.update(holm=adjusted, passed=bool(adjusted <= 0.05 and row["lower"] > 0))
            rows.extend(group)
    table = pd.DataFrame(rows)
    table.to_csv(out / "paired.csv", index=False)
    print(table[(table.seed == 20260917) & (table.block == 20)].round(5).to_string(index=False),
          flush=True)


V6.paired = paired


def main(out):
    V6.main(out)
