"""V3 null searches and real-market turnover controls (six pre-registered seeds)."""
from __future__ import annotations

import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import null_test as nt
import v1_search as V1
from market import DAYS, SCORE
from metrics import summary as metric_summary
from strategies import StrategyBook
from v2.kernel import simulator
from v3.study import blend_select, curve_stats, primary_market

SEEDS = range(20260917, 20260923)


def plan_v3(seed, k, vectors, initial=SCORE):
    """Random same-turnover schedule on the 8-asset grid.

    Training-window target sequences from the 36 scoring months' 24m windows are
    cyclically shifted, ETF/perp labels randomly permuted, and with probability
    hold ~ Uniform(0.65, 0.85) the previous day's vector is kept. The hold range
    was calibrated only on matching turnover (no return information) so the
    already-matched turnover band is reachable within the 10,000 candidate cap.
    """
    rng = np.random.default_rng([seed, k])
    shift = int(rng.integers(730))
    remap = np.r_[rng.permutation(2), rng.permutation(6) + 2]
    hold = float(rng.uniform(0.65, 0.85))
    raw = np.zeros((V1.END, vectors[0].shape[1]))
    for (i, j), v in zip([(i, j) for i, j in V1.SPANS if i >= initial], vectors,
                         strict=True):
        source = (np.arange(i, j) - initial + shift) % len(v)
        raw[i:j, remap] = v[source, :]
    out = raw.copy()
    for t in range(initial + 1, V1.END):
        out[t] = out[t - 1] if rng.random() < hold else raw[t]
    return out


def _init(real):
    global REAL
    REAL = real


def _one_null(key):
    seed, k = key
    nt.BASE_SEED = seed
    m = nt.make_null_market(REAL, k)
    run = simulator(m)
    book = StrategyBook(m)
    pool = V1.targets(m, book)
    out = blend_select(m, run, pool, first=V1.FIRST, record=False)
    e, turn, expo = run(out["signal"])
    return dict(seed=seed, trial=k, **V1.stats(e), turnover=float(turn),
                exposure=float(expo))


def main(out_dir):
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(out)
    m = primary_market()
    book = StrategyBook(m)
    pool = V1.targets(m, book)
    run = simulator(m)
    base = blend_select(m, run, pool, first=V1.FIRST, record=True)
    e, turn_ref, exp_ref = run(base["signal"])
    ref = curve_stats(e)["sharpe"]
    vectors = base["vectors"]
    summary, controls_all, nulls_all = [], [], []
    with Pool(5, initializer=_init, initargs=(m,)) as workers:
        for seed in SEEDS:
            null_rows = []
            for row in workers.imap_unordered(_one_null, [(seed, k) for k in range(100)]):
                null_rows.append(row)
                if len(null_rows) % 25 == 0:
                    print("null", seed, len(null_rows), flush=True)
            n = sum(r["sharpe"] >= ref for r in null_rows)
            nulls_all.extend(null_rows)
            pd.DataFrame(nulls_all).sort_values(["seed", "trial"]).to_csv(
                out / "null.csv", index=False, float_format="%.17g")
            controls = []
            valid = ge = 0
            for k in range(10000):
                plan = plan_v3(seed, k, vectors)
                ee, tt, xx = run(plan)
                sr = V1.stats(ee)["sharpe"]
                ok = bool(np.isfinite(sr) and abs(tt / turn_ref - 1) <= 0.1
                          and abs(xx / exp_ref - 1) <= 0.1)
                valid += int(ok)
                ge += int(ok and sr >= ref)
                controls.append([seed, k, sr, tt, xx, ok])
                if (k + 1) % 1000 == 0 and valid >= 200:
                    break
            controls_all.extend(controls)
            pd.DataFrame(controls_all, columns=["seed", "trial", "sharpe", "turnover",
                                                "exposure", "valid"]).to_csv(
                out / "controls.csv", index=False, float_format="%.17g")
            summary.append(dict(seed=seed, observed=ref, turnover=turn_ref,
                                exposure=exp_ref, null_ge=int(n), null_p=(n + 1) / 101.0,
                                count=len(controls), valid=int(valid), ge=int(ge),
                                control_p=(ge + 1) / (valid + 1)))
            pd.DataFrame(summary).to_csv(out / "randomized.csv", index=False,
                                         float_format="%.17g")
            print(summary[-1], flush=True)
    (out / "randomized.json").write_text(json.dumps(summary, indent=2), encoding="utf8")


if __name__ == "__main__":
    from v3.run import run_steps
    run_steps(["randomized"])
