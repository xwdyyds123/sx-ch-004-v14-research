"""V3 main study: 40% equal-family + 60% active-day inverse-vol, no state layer.

Reuses the frozen V2 kernel/cost model and V1/V2 pool of 20 T/R/X/C configs. The
only strategy change vs V2 primary is the family allocation blend and dropping the
state control. History was already observed; this is historical research only.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import v1_baselines as VB
import v1_search as V1
from market import DAYS, PRIMARY, SCORE, DIV, PAY, TRAIN
from metrics import summary as metric_summary
from strategies import StrategyBook
from task7_analysis import bootstrap_record, centered_bootstrap_p, dsr_stats
from v2.kernel import simulator
from v2.selection import allocations, pick, state_adjust, states

END = V1.END
FIRST = V1.FIRST
SPANS = V1.SPANS
WINDOWS = V1.WINDOWS
BLEND_A = 0.4


def blend_select(m, run, pool, first=FIRST, record=False, require_positive=True):
    n = len(m.ids)
    sig = np.zeros((END, n))
    sig_a = np.zeros((END, n))
    sig_c = np.zeros((END, n))
    winner_sig = np.zeros((END, n))
    rows = []
    vectors = []
    state = states(m)
    for i, j in SPANS:
        if i < first:
            continue
        chosen, winner, r, exp = pick(run, pool, i, False, None, require_positive)
        rows.append(dict(month=str(DAYS[i].date())[:7], chosen=dict(chosen), winner=winner))
        if winner:
            winner_sig[i:j] = pool[winner][i:j]
        if not chosen:
            if record and i >= SCORE:
                vectors.append(np.zeros((i - WINDOWS[i][0], n)))
                rows[-1]["weights"] = {}
            continue
        core = list(chosen.values())
        rr = np.array([r[x] for x in core])
        xx = np.array([exp[x] for x in core])
        w = allocations(rr, xx)
        weights = [BLEND_A / len(core) + (1 - BLEND_A) * w["C"][idx]
                   for idx in range(len(core))]
        for idx, cid in enumerate(core):
            sig_a[i:j] += pool[cid][i:j] / len(core)
            sig_c[i:j] += w["C"][idx] * pool[cid][i:j]
            sig[i:j] += weights[idx] * pool[cid][i:j]
        if record and i >= SCORE:
            begin = WINDOWS[i][0]
            training = np.zeros((i - begin, n))
            for f, cid in chosen.items():
                idx = core.index(cid)
                training += weights[idx] * pool[cid][begin:i]
            vectors.append(training)
            rows[-1]["weights"] = {f: weights[core.index(cid)] for f, cid in chosen.items()}
    return dict(signal=sig, A=sig_a, C=sig_c, winner=winner_sig, picks=rows,
                vectors=vectors if record else None)


def _series(e, start=SCORE):
    return pd.Series(e, index=DAYS[start - 1:])


def curve_stats(e, start=SCORE):
    return metric_summary(_series(e, start))


def delayed(signal, start=SCORE):
    out = np.zeros_like(signal)
    out[start+1:] = signal[start:-1]
    return out


def primary_market(out=None):
    from v2.data import load
    m = load(out).subset(PRIMARY)
    bars = m.bars[TRAIN:]
    lag = bars[:, :, PAY][bars[:, :, DIV] > 0]
    if not np.all(np.isfinite(lag) & (lag > 0)):
        raise ValueError("missing primary dividend payment dates")
    return m


def main(out_dir):
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(out)
    m = primary_market(out)
    pool, other = VB.schedules(m)
    run = simulator(m)
    base = blend_select(m, run, pool, first=FIRST, record=True)
    e, turn, expo = run(base["signal"])
    eq = _series(e)
    stats = curve_stats(e)
    curves = {"v3_main": eq}
    for name in ("A", "C", "winner"):
        curves[name] = _series(run(base[name])[0])
    # B* using the V3 winner signal and V2 baselines
    from v2.selection import bstar
    bstar_sig, bstar_table = bstar(run, other, base["winner"])
    curves["bstar"] = _series(run(bstar_sig)[0])
    frame = pd.DataFrame({k: v for k, v in curves.items() if v is not None})
    frame.index.name = "date"
    frame.to_csv(out / "curves.csv.gz", float_format="%.15g")
    pd.DataFrame(bstar_table).to_csv(out / "bstar-monthly.csv", index=False)
    pd.DataFrame(base["picks"]).to_csv(out / "selections.csv", index=False)
    primary = {
        "stats": stats, "turnover": float(turn), "exposure": float(expo),
        "final": float(e[-1]),
        "bstar_stats": curve_stats(run(bstar_sig)[0]),
        "delta_sharpe_vs_bstar": float(stats["sharpe"] - curve_stats(run(bstar_sig)[0])["sharpe"]),
    }
    # paired bootstrap vs bstar and ablations
    returns = frame.pct_change().dropna()
    boot = []
    for other_name in ("bstar", "A", "C", "winner"):
        diff = returns["v3_main"] - returns[other_name]
        for block in (10, 20, 40) if other_name == "bstar" else (20,):
            boot.append(bootstrap_record(f"v3_vs_{other_name}", diff, block=block))
    ablation = []
    for k, other_name in enumerate(("A", "C", "winner")):
        diff = returns["v3_main"] - returns[other_name]
        observed, p, lower = centered_bootstrap_p(diff, block=20, seed_tag=100 + k)
        ablation.append(dict(ablation=f"without_blend_vs_{other_name}",
                             observed_diff_ann=observed, centered_lower5_ann=lower, lower5_ann=lower+observed, p_value=p))
    pd.DataFrame(boot).to_csv(out / "bootstrap.csv", index=False, float_format="%.15g")
    pd.DataFrame(ablation).to_csv(out / "ablations.csv", index=False, float_format="%.15g")
    # annual groups
    from task7_analysis import annual_groups
    annual_groups(frame["v3_main"]).to_csv(out / "annual.csv", index=False, float_format="%.15g")
    # DSR over candidate signals actually available
    trial_cols = {}
    from strategies import CONFIG_IDS
    for cid in CONFIG_IDS:
        trial_cols[cid] = _series(run(pool[cid])[0])
    for name in ("A", "C", "winner", "bstar"):
        trial_cols[name] = curves[name]
    trial_frame = pd.DataFrame(trial_cols)
    trial_ret = trial_frame.pct_change().dropna()
    dsr = dsr_stats(returns["v3_main"], trial_ret)
    (out / "dsr.json").write_text(json.dumps(dsr, indent=2), encoding="utf8")
    # stress scenarios (single-factor reruns of selection + test)
    from v2.robustness import parameters
    variants = [
        ("cost2", dict(cost=2.0), False),
        ("delay_1d", dict(), True),
        ("3K0", dict(capital=30000.0), False),
        ("10K0", dict(capital=100000.0), False),
    ] + [(f"{k}={v}", {k: v}, False) for k, v in parameters()]
    stress_rows = []
    for label, kw, delay in variants:
        r = simulator(m, **kw)
        sel = base if delay else blend_select(m, r, pool)
        ee, tt, xx = r(delayed(sel["signal"]) if delay else sel["signal"])
        ref, _ = bstar(r, other, sel["winner"])
        bs = curve_stats(r(delayed(ref) if delay else ref)[0])["sharpe"]
        st = curve_stats(ee)
        stress_rows.append(dict(label=label, bstar=bs, delta=st["sharpe"]-bs, sharpe=st["sharpe"], cagr=st["cagr"],
                                mdd=st["mdd"], final=float(ee[-1]),
                                turnover=float(tt), exposure=float(xx)))
    pd.DataFrame(stress_rows).to_csv(out / "stress.csv", index=False, float_format="%.15g")
    summary = dict(**primary)
    summary["bootstrap"] = boot
    summary["ablation"] = ablation
    summary["dsr"] = dsr
    summary["stress"] = stress_rows
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float),
                                       encoding="utf8")
    print("V3 main:", {k: round(float(v), 4) if isinstance(v, (int, float)) else v
                       for k, v in stats.items() if k in
                       ("sharpe", "cagr", "mdd", "calmar", "positive_ratio",
                        "positive_concentration", "sortino")})
    print("bstar:", round(primary["bstar_stats"]["sharpe"], 4),
          "delta", round(primary["delta_sharpe_vs_bstar"], 4))
    print(pd.DataFrame(boot).round(4).to_string(index=False))
    print(pd.DataFrame(stress_rows).round(4).to_string(index=False))


if __name__ == "__main__":
    from v3.run import run_steps
    run_steps(["study"])
