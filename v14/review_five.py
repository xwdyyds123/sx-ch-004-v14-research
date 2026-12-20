"""Canonical V14 review with five-session ETF liquidation."""
import json
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from market import DAYS, SCORE
from metrics import positive_month_stats
from task7_analysis import annual_groups
from v1_baselines import schedules
from v1_search import SEEDS, stats
from v2.audit import reconcile
from v2.kernel import simulator
from v2.study import GZ, trace_frame
from v3.study import primary_market
from v6.policy import combine, reversal
from v6.study import baseline
from v8.policy import liquidate as exit_five
from v14 import policy, evidence
from v14.review import digest, jobs, paired, replay, state_branch


def main():
    config = json.loads(Path("A-priority.json").read_text())
    if config["exit_sessions"] != 5 or config["exit_rule"] != "last_five_sessions":
        raise ValueError("inconsistent terminal rule")
    ref = Path(config["archive"])/"study"/"curves.csv.gz"
    if digest(ref) != config["archive_curves_sha256"] or digest(policy.__file__) != config["policy_sha256"]:
        raise ValueError("V14 archive or policy mismatch")
    out = Path("runs")/datetime.now(timezone.utc).strftime("a-v14-five-%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    print(out, flush=True)
    (out/"config.json").write_text(json.dumps(dict(config, exit_rule="last_five_sessions"), indent=2))
    m = primary_market(out)
    pool, other = schedules(m)
    rows, decisions, panels = [], [], {}
    for name, opts, settings in jobs():
        run = simulator(m, **opts)
        sig = reversal(m, settings.pop("period", 5))
        with patch.object(policy, "TH", settings.pop("threshold", policy.TH)):
            plans = policy.select(run, pool, sig, **settings)
        candidates = {**pool, **{k+"_R12": combine(t, sig, settings.get("share", .5))
                                 for k, t in pool.items()}}
        star, winner, table = baseline(run, candidates, other)
        decisions.extend(dict(scenario=name, **x) for x in table)
        delay = int(opts.get("delay", False))
        paths = dict(other, train_winner=winner, bstar=star)
        nav = pd.DataFrame({k: opts.get("capital", 10000.) if k == "no_trade" else
                            run(exit_five(t, m.calendar, delay))[0] for k, t in paths.items()},
                           index=DAYS[SCORE-1:])
        eq, row, pnl = replay(out, name, m, run, exit_five(plans["joint"], m.calendar, delay), opts)
        nav["joint"] = eq
        row["bstar_sr"] = stats(nav.bstar.to_numpy())["sharpe"]
        row["delta_sr"] = row["sharpe"] - row["bstar_sr"]
        if "=" in name:
            row["neighbour_pass"] = row["cagr"] > 0 and row["delta_sr"] > 0
        rows.append(row)
        print(name, round(row["cagr"], 5), round(row["event_mdd"], 5), round(row["delta_sr"], 5), flush=True)
        if name == "main":
            evidence.decisions(out, m, run, exit_five(plans["joint"], m.calendar))
            controls = {k: plans[k] for k in ("no_selection", "no_adaptive")}
            controls["no_confirm"] = policy.select(run, pool, sig, months=1)["joint"]
            controls["with_state"] = state_branch(m, run, pool, sig, out)
            pd.Series(pnl, name="net_usd").to_csv(out/"assets.csv")
            best = max(pnl, key=pnl.get)
            omit = plans["joint"].copy()
            omit[:, m.ids.index(best)] = 0.
            controls["without_"+best] = omit
            for k, t in controls.items():
                nav[k], detail, _ = replay(out, k, m, run, exit_five(t, m.calendar), opts)
                rows.append(detail)
            annual_groups(eq).to_csv(out/"annual.csv", index=False)
            nav.to_csv(out/"curves.csv.gz", compression=GZ)
            paired(nav, config["ablations"], out)
        panels[name] = nav
    pd.DataFrame(rows).to_csv(out/"scenarios.csv", index=False)
    pd.concat(panels, axis=1).to_csv(out/"all_curves.csv.gz", compression=GZ)
    pd.DataFrame(decisions).to_csv(out/"bstar_monthly.csv.gz", index=False, compression=GZ)
    evidence.audit_prices(out)
    files = [*sorted(out.iterdir()), Path("A-priority.json"), Path("data/market.npz"), ref,
             Path("v14/policy.py"), Path("v14/review_five.py"), Path("v14/review.py"),
             Path("v8/policy.py"), Path("v6/study.py"), Path("v2/kernel.py")]
    (out/"hashes.json").write_text(json.dumps({p.as_posix(): digest(p) for p in files}, indent=2))
    print("done", out, flush=True)
    return out


if __name__ == "__main__":
    main()
