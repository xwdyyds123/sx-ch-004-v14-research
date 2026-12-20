"""Task 6/7 statistical analysis on the registered 36-month run.

Outputs:
- bootstrap-results.csv / ablation-results.csv (paired 20-natural-day circular
  block bootstrap, 10,000 draws, seed 20260917, within-year-group resampling,
  block-length sensitivity 10/20/40; Holm step-down for the 3 ablations)
- trial-curves.csv.gz, trial-ledger.csv, dsr.json (DSR inputs/results)
- annual-groups.csv, asset-contribution.csv, state-attribution.csv
- ledger-audit.json (daily equity vs independent re-valuation; cash ledgers)
"""
from __future__ import annotations

import json
import math
from statistics import NormalDist

import numpy as np
import pandas as pd

import baselines as B
import selection as SEL
import strategies as S
from market import CLOSE, DAYS, PX, Market
from metrics import annualized_sharpe, summary as metric_summary
from replay import K0

SEED = 20260917
DRAWS = 10_000
BLOCKS = (10, 20, 40)
SCORE_ROW = int(DAYS.get_loc("2023-12-01"))
STOP = len(DAYS)
GROUPS = [("2023-12-01", "2024-12-01"), ("2024-12-01", "2025-12-01"),
          ("2025-12-01", "2026-12-01")]
CONFIG_IDS = S.CONFIG_IDS
BASELINE_IDS = ("original_T", "original_R", "original_X", "original_C",
                "family_equal", "risk_parity", "buy_hold", "train_winner")


def load_curves():
    return pd.read_csv("equity-curves.csv.gz", index_col=0, parse_dates=True)


def returns_frame(curves):
    return curves.pct_change().dropna()


def resampled_annual_mean(diff, block, draws=DRAWS, seed=SEED):
    """Circular moving-block bootstrap within each 12-month year group."""
    rng = np.random.default_rng(seed)
    arr = np.asarray(diff, dtype=float)
    index = diff.index
    total = np.zeros(draws)
    for left, right in GROUPS:
        mask = (index >= pd.Timestamp(left, tz="UTC")) & (index < pd.Timestamp(right, tz="UTC"))
        chunk = arr[np.asarray(mask)]
        n = len(chunk)
        blocks = int(math.ceil(n / block))
        starts = rng.integers(0, n, size=(draws, blocks))
        offsets = np.arange(block)[None, None, :]
        idx = (starts[:, :, None] + offsets) % n
        sampled = chunk[idx].reshape(draws, -1)[:, :n]
        total += sampled.sum(axis=1)
    return total / len(arr) * 365.0


def bootstrap_record(name, diff, block=20, draws=DRAWS):
    observed = float(diff.mean() * 365.0)
    dist = resampled_annual_mean(diff, block, draws=draws, seed=SEED)
    return dict(comparison=name, block=block, observed=observed,
                lower5=float(np.percentile(dist, 5)),
                upper95=float(np.percentile(dist, 95)),
                median=float(np.median(dist)),
                prob_le_zero=float((dist <= 0).mean()))


def centered_bootstrap_p(diff, block=20, draws=DRAWS, seed_tag=0):
    observed = float(diff.mean() * 365.0)
    centered = pd.Series(diff.to_numpy() - diff.mean(), index=diff.index)
    dist = resampled_annual_mean(centered, block, draws=draws, seed=[SEED, int(seed_tag)])
    p = (1.0 + float((dist >= observed).sum())) / (draws + 1.0)
    return observed, float(p), float(np.percentile(dist, 5))


# ----- ablations and candidate trial curves -----------------------------------
def derived_selection(selections, mode):
    """mode no_gate: drop positive-median eligibility; equal_alloc: enabled families equal."""
    out = {}
    for key, sel in selections.items():
        if mode == "equal_alloc":
            families = {f: dict(info) for f, info in sel.get("families", {}).items()}
            enabled = list(families)
            alloc = 1.0 / len(enabled) if enabled else 0.0
            for f in families:
                families[f]["alloc"] = alloc
            out[key] = dict(families=families,
                            allocations={f: alloc for f in enabled}, winner=sel.get("winner"))
            continue
        evals = sel.get("evaluations", {})
        families = {}
        for family, ids in S.FAMILY_CONFIGS.items():
            picks = []
            for cid in ids:
                ev = evals.get(cid)
                if not ev:
                    continue
                valid = ev.get("valid", 0)
                median = ev.get("median")
                if valid >= 3 and median is not None and np.isfinite(median):
                    picks.append((float(median), cid, ev))
            if not picks:
                continue
            picks.sort(key=lambda item: (-item[0], item[1]))
            median, cid, ev = picks[0]
            families[family] = dict(config=cid, median=median, vol=ev.get("vol"),
                                    segments=ev.get("segments", []), alloc=0.0)
        inverse = {f: (1.0 / info["vol"] if info["vol"] is not None and np.isfinite(info["vol"])
                       and info["vol"] > 0 else 0.0) for f, info in families.items()}
        total = sum(inverse.values())
        if total > 0:
            for f, info in families.items():
                info["alloc"] = inverse[f] / total
        else:
            for info in families.values():
                info["alloc"] = 0.0
        out[key] = dict(families=families,
                        allocations={f: info["alloc"] for f, info in families.items()
                                     if info["alloc"] > 0},
                        winner=sel.get("winner"))
    return out


def selection_target_fn(book, selections):
    def target(day):
        sel = selections.get(SEL.month_start_key(day))
        if not sel or not sel.get("allocations"):
            return {}
        return SEL.composite_targets(book, sel, day)
    return target


def run_curve(market, target_fn):
    result, _ = SEL.run_with_targets(market, target_fn, SCORE_ROW, STOP, capital=K0)
    return result.equity_with_initial()


def build_trial_frame(market, book, selections, base_curves):
    curves = {}
    for cid in CONFIG_IDS:
        curves[cid] = run_curve(market, lambda day, _c=cid: book.targets(_c, day))

    def pool_equal(day):
        merged = {}
        for cid in CONFIG_IDS:
            for symbol, value in book.targets(cid, day).items():
                merged[symbol] = merged.get(symbol, 0.0) + value / len(CONFIG_IDS)
        return {s: v for s, v in merged.items() if v != 0}

    curves["ablation_pool_equal"] = run_curve(market, pool_equal)
    curves["ablation_no_gate"] = run_curve(
        market, selection_target_fn(book, derived_selection(selections, "no_gate")))
    curves["ablation_equal_alloc"] = run_curve(
        market, selection_target_fn(book, derived_selection(selections, "equal_alloc")))
    for name in BASELINE_IDS:
        curves[name] = base_curves[name]
    curves["main"] = base_curves["main"]
    return pd.DataFrame(curves)


def dsr_stats(main_returns, trial_returns):
    import pandas as pd
    r = main_returns.to_numpy(float)
    t = len(r)
    sr_daily = r.mean() / r.std(ddof=1)
    trial_sr = []
    for col in trial_returns.columns:
        x = trial_returns[col].dropna().to_numpy(float)
        trial_sr.append(x.mean() / x.std(ddof=1))
    trial_sr = np.array(trial_sr)
    var_sr = float(trial_sr.var(ddof=1))
    skew = float(pd.Series(r).skew())
    kurt = float(pd.Series(r).kurt() + 3.0)
    n_raw = len(trial_sr)
    corr = trial_returns.corr().to_numpy(float)
    eig = np.linalg.eigvalsh(corr)
    eig = eig[eig > 0]
    n_eff = float(eig.sum() ** 2 / (eig ** 2).sum())
    gamma = 0.5772156649015329
    nd = NormalDist()

    def dsr(n_trials):
        sr0 = math.sqrt(var_sr) * ((1 - gamma) * nd.inv_cdf(1 - 1.0 / n_trials)
                                   + gamma * nd.inv_cdf(1 - 1.0 / (n_trials * math.e)))
        denom = math.sqrt(max(1 - skew * sr_daily + (kurt - 1) / 4 * sr_daily ** 2, 1e-18))
        z = (sr_daily - sr0) * math.sqrt(t - 1) / denom
        return sr0, nd.cdf(z)

    sr0_raw, value_raw = dsr(n_raw)
    sr0_eff, value_eff = dsr(n_eff)
    return dict(T=int(t), sr_daily=float(sr_daily), sr_annualized=float(sr_daily * math.sqrt(365)),
                skew=skew, kurtosis_raw=kurt, trial_count_raw=int(n_raw),
                trial_sharpe_variance_daily=var_sr, sr0_raw=float(sr0_raw),
                dsr_raw=float(value_raw), effective_trials=n_eff, sr0_effective=float(sr0_eff),
                dsr_effective=float(value_eff))


def annual_groups(main_equity):
    rows = []
    eq = main_equity
    for left, right in GROUPS:
        left_ts = pd.Timestamp(left, tz="UTC")
        right_ts = pd.Timestamp(right, tz="UTC")
        start_ts = left_ts - pd.Timedelta(days=1)
        start_val = float(eq.loc[start_ts]) if start_ts in eq.index else float(eq.iloc[0])
        piece = eq[(eq.index >= left_ts) & (eq.index < right_ts)]
        prev = pd.concat([pd.Series([start_val], index=[start_ts]), piece])
        rets = prev.pct_change().dropna()
        rows.append(dict(group=f"{left[:7]}..{(right_ts - pd.Timedelta(days=1)).date()}"[:7],
                         start=left, end=str((right_ts - pd.Timedelta(days=1)).date()),
                         group_return=float(prev.iloc[-1] / prev.iloc[0] - 1.0),
                         mdd=float((1 - prev / prev.cummax()).max()),
                         sharpe=annualized_sharpe(rets)))
    return pd.DataFrame(rows)


def state_attribution(market, main_returns):
    spy = market.ids.index("SPY")
    px = pd.Series(market.bars[:, spy, PX], dtype=float).ffill()
    rets = px.pct_change()
    vol60 = rets.rolling(60).std(ddof=1) * math.sqrt(365)
    mom20 = px / px.shift(20) - 1.0
    train_mask = (DAYS >= pd.Timestamp("2021-12-01", tz="UTC")) & (
        DAYS < pd.Timestamp("2023-12-01", tz="UTC"))
    vol_threshold = float(vol60[train_mask].median())
    mom_threshold = 0.0
    rows = []
    for vol_high in (False, True):
        for mom_up in (False, True):
            mask = ((vol60 >= vol_threshold) if vol_high else (vol60 < vol_threshold)) & (
                (mom20 >= mom_threshold) if mom_up else (mom20 < mom_threshold))
            mask.index = DAYS
            states = mask.reindex(main_returns.index, method="ffill").astype(bool)
            sub = main_returns[states.fillna(False)]
            rows.append(dict(vol_state="high" if vol_high else "low",
                             trend_state="up" if mom_up else "down",
                             days=int(len(sub)),
                             mean_daily=float(sub.mean()) if len(sub) else np.nan,
                             annualized_mean=float(sub.mean() * 365) if len(sub) else np.nan,
                             win_rate=float((sub > 0).mean()) if len(sub) else np.nan))
    return pd.DataFrame(rows), vol_threshold


def attribution_and_audit(market, book, selections):
    state = {"records": [], "exposures": []}
    fx_all = market.fx
    etf = None

    def observer(day, pf):
        state["records"].append(dict(day=day, equity=None, pf_cash=pf.etf.cash,
                                     div_rec=sum(pf.etf.dividend_receivable.values()),
                                     sale_rec=sum(pf.etf.receivable.values()),
                                     shares=pf.etf.shares.copy(),
                                     last_price=pf.etf.last_price.copy(),
                                     perp_cash=pf.perp.cash, perp_qty=pf.perp.qty.copy(),
                                     perp_avg=pf.perp.avg.copy(), perp_mark=pf.perp.mark.copy()))

    from selection import run_with_targets
    def target(day):
        sel = selections.get(SEL.month_start_key(day))
        return SEL.composite_targets(book, sel, day) if sel else {}

    result, overlay = run_with_targets(market, target, SCORE_ROW, STOP, capital=K0,
                                       observer=observer)
    equity = result.equity_with_initial()
    pf = result.portfolio
    # ---- asset P&L attribution from fills/events ----
    rows = []
    fills = result.fills
    for j, symbol in enumerate(pf.etf.symbols):
        i = pf.etf.etf[j]
        bought = sum(r["value"] + r["commission"] + r["cat"] for r in fills
                     if r["book"] == "etf" and r["asset"] == symbol
                     and r["status"] in ("filled", "partial") and r["side"] == "buy")
        sold = sum(r["value"] - r["commission"] - r["sec"] - r["taf"] - r["cat"]
                   for r in fills if r["book"] == "etf" and r["asset"] == symbol
                   and r["status"] in ("filled", "partial") and r["side"] == "sell")
        dividends = sum(ev["amount"] for ev in pf.etf.events
                        if ev["kind"] == "dividend_accrual" and ev["asset"] == symbol)
        value = float(pf.etf.shares[j] * pf.etf.last_price[j]) if pf.etf.shares[j] else 0.0
        rows.append(dict(asset=symbol, book="etf", profit=sold + dividends + value - bought))
    fx_end = float(market.fx[STOP - 1])
    for p, symbol in enumerate(pf.perp.symbols):
        realized = sum(r["realized"] for r in fills if r["book"] == "perp"
                       and r["asset"] == symbol and r["status"] in ("filled", "partial"))
        fees = sum(r["fee"] for r in fills if r["book"] == "perp" and r["asset"] == symbol
                   and r["status"] in ("filled", "partial"))
        funding = sum(ev["amount"] for ev in pf.perp.events
                      if ev["kind"] == "funding" and ev["asset"] == symbol)
        unreal = float(pf.perp.qty[p] * (pf.perp.mark[p] - pf.perp.avg[p]))
        profit_usdt = realized - fees - funding + unreal
        rows.append(dict(asset=symbol, book="perp", profit=profit_usdt * fx_end))
    attribution = pd.DataFrame(rows)
    total_change = float(equity.iloc[-1] - K0)
    positive = attribution[attribution["profit"] > 0]["profit"]
    attribution["share_of_positive"] = attribution["profit"].apply(
        lambda v: float(v / positive.sum()) if v > 0 and positive.sum() > 0 else 0.0)
    residual = total_change - float(attribution["profit"].sum())
    # ---- ledger audit: independent daily re-valuation ----
    px = pd.DataFrame(market.bars[:, :, CLOSE].astype(float), index=DAYS,
                      columns=list(market.ids)).ffill()
    max_diff = 0.0
    cash_etf_diff = 0.0
    cash_perp_diff = 0.0
    prev_cash_etf = pf.etf.cash0
    prev_cash_perp = None
    for k, rec in enumerate(state["records"]):
        day = rec["day"]
        indep_etf = (rec["pf_cash"] + rec["div_rec"] + rec["sale_rec"]
                     + float(np.sum(rec["shares"] * px.iloc[day].to_numpy()[
                         [market.ids.index(s) for s in pf.etf.symbols]])))
        indep_perp_usdt = rec["perp_cash"] + float(np.sum(
            rec["perp_qty"] * (market.marks[day, 95, :] - rec["perp_avg"])))
        indep_total = indep_etf + indep_perp_usdt * float(fx_all[day])
        engine_eq = float(equity.iloc[k + 1])  # equity_with_initial has initial row
        max_diff = max(max_diff, abs(indep_total - engine_eq))
        if rec["day"] > SCORE_ROW:
            prev_cash_etf = prev_cash_etf
        prev_cash_etf = rec["pf_cash"]
        prev_cash_perp = rec["perp_cash"]
    # cash ledger identity
    etf_events_sum = sum((ev["amount"] for ev in pf.etf.events
                          if ev["kind"] in ("settle_sale", "dividend_payment", "buy")))
    cash_etf_diff = abs(pf.etf.cash - (pf.etf.cash0 + etf_events_sum))
    perp_fill_net = sum(r["realized"] - r["fee"] for r in fills if r["book"] == "perp"
                        and r["status"] in ("filled", "partial"))
    perp_funding = sum(ev["amount"] for ev in pf.perp.events if ev["kind"] == "funding")
    cash_perp_diff = abs(pf.perp.cash - (pf.perp.cash0 + perp_fill_net - perp_funding))
    audit = dict(days=len(state["records"]), max_equity_diff_usd=float(max_diff),
                 tolerance_usd=float(K0 * 1e-6),
                 passed=bool(max_diff <= K0 * 1e-6 and cash_etf_diff < 1e-6
                             and cash_perp_diff < 1e-6),
                 cash_etf_identity_diff=float(cash_etf_diff),
                 cash_perp_identity_diff=float(cash_perp_diff),
                 attribution_total=float(attribution["profit"].sum()),
                 total_equity_change=total_change, attribution_residual=float(residual))
    return attribution, audit, equity


def main():
    market = Market.load()
    book = S.StrategyBook(market)
    with open("strategy-selections.json", encoding="utf8") as handle:
        selections = json.load(handle)
    base = load_curves()
    base_ret = returns_frame(base)

    # 1) B* paired block bootstrap + strongest-baseline diagnostic
    rows = []
    for comp, other in (("main_vs_bstar", "bstar"), ("main_vs_risk_parity", "risk_parity")):
        diff = base_ret["main"] - base_ret[other]
        for block in BLOCKS:
            rows.append(dict(bootstrap_record(comp, diff, block=block)))
    pd.DataFrame(rows).to_csv("bootstrap-results.csv", index=False, float_format="%g")
    print(pd.read_csv("bootstrap-results.csv").to_string(index=False), flush=True)

    # 2) trial frame / ablations / DSR prep
    trial_frame = build_trial_frame(market, book, selections, base)
    trial_frame.to_csv("trial-curves.csv.gz", float_format="%g")
    trial_ret = returns_frame(trial_frame)
    ablation_names = ["ablation_pool_equal", "ablation_no_gate", "ablation_equal_alloc"]
    ablation_rows = []
    for k, name in enumerate(ablation_names):
        diff = trial_ret["main"] - trial_ret[name]
        observed, p, lower5 = centered_bootstrap_p(diff, block=20, seed_tag=k + 1)
        ablation_rows.append(dict(ablation=name, observed_diff_ann=observed,
                                  lower5_ann=lower5, p_value=p,
                                  ablation_sharpe=annualized_sharpe(trial_ret[name]),
                                  ablation_cagr=metric_summary(trial_frame[name])["cagr"],
                                  ablation_mdd=metric_summary(trial_frame[name])["mdd"]))
    ablation_table = pd.DataFrame(ablation_rows).sort_values("p_value").reset_index(drop=True)
    holm = []
    rejected = True
    for rank, row in ablation_table.iterrows():
        threshold = 0.05 / (len(ablation_table) - rank)
        step_reject = bool(rejected and row["p_value"] <= threshold)
        if not step_reject:
            rejected = False
        holm.append((threshold, step_reject))
    ablation_table["holm_threshold"] = [h[0] for h in holm]
    ablation_table["holm_reject"] = [h[1] for h in holm]
    ablation_table.to_csv("ablation-results.csv", index=False, float_format="%g")
    print(ablation_table.to_string(index=False), flush=True)

    # DSR
    trial_cols = [c for c in trial_frame.columns if c != "main"]
    dsr = dsr_stats(trial_ret["main"], trial_ret[trial_cols])
    dsr["trial_columns"] = len(trial_cols)
    with open("dsr.json", "w", encoding="utf8") as handle:
        json.dump(dsr, handle, indent=2)
    print("DSR:", dsr, flush=True)

    # trial ledger
    ledger = []
    for col in trial_frame.columns:
        stats = metric_summary(trial_frame[col])
        ledger.append(dict(trial_id=col, role=("main" if col == "main" else
                                               "ablation" if col.startswith("ablation")
                                               else "baseline" if col in BASELINE_IDS
                                               else "pool_config"),
                           cagr=stats["cagr"], sharpe=stats["sharpe"], mdd=stats["mdd"],
                           calmar=stats["calmar"]))
    pd.DataFrame(ledger).to_csv("trial-ledger.csv", index=False, float_format="%g")

    # 3) annual groups, state attribution, attribution & ledger audit
    annual = annual_groups(base["main"])
    annual.to_csv("annual-groups.csv", index=False, float_format="%g")
    states, vol_thr = state_attribution(market, base_ret["main"])
    states.to_csv("state-attribution.csv", index=False, float_format="%g")
    attribution, audit, main_eq = attribution_and_audit(market, book, selections)
    attribution.to_csv("asset-contribution.csv", index=False, float_format="%g")
    with open("ledger-audit.json", "w", encoding="utf8") as handle:
        json.dump(audit, handle, indent=2)
    print(annual.to_string(index=False), flush=True)
    print(attribution.to_string(index=False), flush=True)
    print("audit:", audit, flush=True)
    print("states vol threshold", vol_thr, "\n", states.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
