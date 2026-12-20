"""Post-history review of the archived V14 path. Run sequentially from the repo root."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from market import DAYS, SCORE
from metrics import positive_month_stats
from task7_analysis import annual_groups
from v1_baselines import schedules
from v1_search import SEEDS, WINDOWS, stats
from v2.audit import reconcile
from v2.factors import holm
from v2.kernel import simulator
from v2.robustness import parameters
from v2.selection import pick, states, state_adjust
from v2.study import GZ, trace_frame
from v3.study import primary_market
from v6.policy import combine, reversal, liquidate
from v6.study import baseline
from v8.policy import liquidate as exit_five
from ewma_r12.review_half import blocks
from v14 import policy


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def jobs():
    yield "main", {}, {}
    for key, opts in [("cost2", dict(cost=2.)), ("delay", dict(delay=True)),
                      ("30000", dict(capital=30000.)), ("100000", dict(capital=100000.))]:
        yield key, opts, {}
    for k, v in parameters():
        yield f"{k}={v}", {k: v}, {}
    for k, pair in dict(threshold=(.2, .3), equal=(.32, .48), share=(.4, .6),
                        months=(1, 3), period=(4, 6)).items():
        for v in pair:
            yield f"{k}={v}", {}, {k: v}


def state_branch(m, run, pool, signal, out):
    # V11 scaling applies after selection. Keep training on the unscaled pool.
    state = states(m)
    adjusted = {k: state_adjust(t, k[0], state) for k, t in pool.items()}
    folds, validation = [], []

    def original_fit(engine, _, i, extended, detail):
        result = pick(engine, pool, i, extended, detail)
        folds.extend(detail)
        frame = pd.DataFrame(result[2], index=DAYS[WINDOWS[i][1][0]:i])
        frame.insert(0, "month", DAYS[i])
        validation.append(frame)
        return result

    with patch.object(policy, "pick", original_fit):
        plan = policy.select(run, adjusted, signal)["joint"]
    pd.DataFrame(folds, columns=["month", "id", "q1", "q2", "q3", "q4", "median"]).to_csv(
        out/"folds.csv", index=False)
    pd.concat(validation).to_csv(out/"validation.csv.gz", compression=GZ)
    pd.DataFrame(state[SCORE:], index=DAYS[SCORE:], columns=["high_vol", "directional"]).to_csv(
        out/"states.csv")
    return plan


def paired(nav, ablations, out):
    r = nav.pct_change().iloc[1:]
    controls = ablations + ["bstar", "risk_parity", "buy_hold"]
    diff = r[controls].rsub(r.joint, axis=0)
    diff["add_state"] = r.with_state - r.joint
    diff.to_csv(out/"differences.csv")
    sr = np.sqrt(365)*r.mean()/r.std()
    rows = []
    for seed in SEEDS:
        for size in (20, 10, 40):
            draws = blocks(diff.to_numpy(), r.index.year+(r.index.month == 12), size, seed)
            draws *= 365/len(r)
            obs = diff.mean().to_numpy()*365
            p = (1+(draws >= 2*obs).sum(axis=0))/(len(draws)+1)
            adjusted = dict(zip(ablations, holm(p[:3])))
            for j, name in enumerate(diff):
                lower = np.percentile(draws[:, j], 5)
                delta = sr.with_state-sr.joint if name == "add_state" else sr.joint-sr[name]
                row = dict(control=name, seed=seed, block=size, delta_sr=delta, observed=obs[j],
                           lower=lower, p=p[j])
                if name in adjusted:
                    row.update(holm=adjusted[name], passed=adjusted[name] <= .05 and lower > 0)
                elif name == "bstar":
                    row.update(passed=delta >= .10 and lower > 0)
                rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(out/"paired.csv", index=False)
    print(table.head(len(diff)).round(6).to_string(index=False), flush=True)


def replay(out, name, m, run, orders, opts):
    capital = opts.get("capital", 10000.)
    trace, row = trace_frame(m, run, orders)
    audit, pnl = reconcile(m, trace, capital, opts.get("cost", 1.))
    trace.to_csv(out/(name+".csv.gz"), compression=GZ)
    eq = pd.Series(np.r_[capital, trace.nav], index=DAYS[SCORE-1:])
    row.update(name=name, **audit, **positive_month_stats(eq), residual=trace.exposure.iat[-1],
               pending=trace.pending.iat[-1], event_calmar=row["cagr"]/audit["event_mdd"])
    return eq, row, pnl


def main():
    from v14.review_five import main as five
    return five()


if __name__ == "__main__":
    main()
