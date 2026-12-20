"""Point-in-time factor diagnostics. No data download, portfolio or order handling."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CATALOG = pd.read_csv(ROOT / "factors.csv", index_col="id")
HORIZONS = (1, 5, 10, 20)


def research_plan():
    rows = [(key, market, h, row["mode"], row.target)
            for key, row in CATALOG.iterrows()
            for market in ("etf", "perp") if row.scope in ("both", market)
            for h in HORIZONS]
    return pd.DataFrame(rows, columns=["factor", "market", "horizon", "mode", "target"])


def windows(month):
    """Half-open UTC ranges, four validation folds for a single scoring month."""
    end = pd.Timestamp(month, tz="UTC")
    if end != end.normalize().replace(day=1):
        raise ValueError("month must start at UTC month boundary")
    start = end - pd.DateOffset(months=24)
    for j in range(4):
        split = start + pd.DateOffset(months=12 + 3*j)
        yield start, split, split + pd.DateOffset(months=3)


def ratio(a, b):
    return a / b.where(b != 0)


def calculate(bars, market, available_at):
    """Frames share UTC decision rows and anonymous asset columns. Times are latest input availability."""
    c = bars["close"]
    index = c.index
    if (market not in ("etf", "perp") or not c.columns.is_unique or
            str(index.tz) != "UTC" or not index.is_monotonic_increasing or not index.is_unique):
        raise ValueError("invalid market, asset keys or decision clock")
    if (not available_at.index.equals(index) or available_at.isna().any()
            or (available_at > index).any()):
        raise ValueError("missing or future input")
    if any(not p.index.equals(index) or not p.columns.equals(c.columns) for p in bars.values()):
        raise ValueError("unaligned inputs")
    o, h, l, q = (bars[k] for k in ("open", "high", "low", "turnover"))
    q = q.where(q > 0)
    r = c / c.shift() - 1
    dc = c.diff()
    tr = np.maximum(h, c.shift()) - np.minimum(l, c.shift())
    high = h.rolling(20).max().shift()
    low = l.rolling(20).min().shift()
    clock = pd.Series(np.arange(len(c), dtype=float), index=index)
    out = {
        "M01": c / c.shift(20) - 1,
        "M02": c.shift(5) / c.shift(60) - 1,
        "M03": np.sign(r).rolling(20).mean(),
        "M04": np.log(c / o).rolling(20).sum(),
        "R01": -r,
        "R02": ratio(c.rolling(20).mean() - c, c.rolling(20).std()),
        "R03": ratio(-dc.rolling(5).sum(), dc.abs().rolling(5).sum()),
        "R04": ratio(h + l - 2*c, h - l).round(12),
        "V01": r.rolling(20).std(),
        "V02": (tr / c.shift()).rolling(14).mean(),
        "V03": (r.clip(upper=0).pow(2).rolling(20).mean())**0.5,
        "V04": (np.log(h / l).pow(2).rolling(20).mean() / (4*np.log(2)))**0.5,
        "L01": np.sign(r) * np.log(q / q.rolling(20).mean().shift()),
        "L02": (r.abs() / q).rolling(20).mean(),
        "L03": r.rolling(20).corr(np.log(q / q.shift())),
        "L04": (np.sign(r)*q).rolling(20).sum() / q.rolling(20).sum(),
        "T01": c.rolling(10).mean() / c.rolling(50).mean() - 1,
        "T02": ((c > high).astype(float) - (c < low)).where(c.notna() & high.notna() & low.notna()),
        "T03": ratio(r.rolling(20).sum(), r.abs().rolling(20).sum()),
        "T04": np.log(c).rolling(60).corr(clock),
    }
    if market == "perp":
        fund = bars["funding"]
        history = fund.shift().rolling(30)
        same = np.sign(fund) == np.sign(c / c.shift(5) - 1)
        out.update(F01=-fund, F02=ratio(history.mean() - fund, history.std()),
                   F03=-bars["gap"], F04=(-fund * same).where(c.notna() & c.shift(5).notna()))
    else:
        def ranks(x):
            return x.rank(axis=1, pct=True).where(x.count(axis=1) >= 4, axis=0)

        def peers(x, stat="mean"):
            result = {}
            for asset in x:
                others = x.drop(columns=asset)
                result[asset] = others.agg(stat, axis=1).where(others.count(axis=1) >= 2)
            return pd.DataFrame(result)

        down = r.clip(upper=0).pow(2).rolling(60).mean()**0.5
        peer_r = peers(r)
        out.update(X01=ranks(c / c.shift(120) - 1), X02=ranks(ratio(c / c.shift(60) - 1, down)),
                   X03=ranks(c / c.rolling(60).max()), X04=ranks(-r.rolling(60).std()),
                   A01=peers(np.sign(out["M01"])), A02=peers(r, "std"),
                   A03=r.rolling(60).corr(peer_r).abs(), A04=peer_r)
    return {key: frame.replace([np.inf, -np.inf], np.nan) for key, frame in out.items()}


def labels(price, execution, known, horizon, cutoff):
    """Each row has a later executable proxy; known is its actual publication time."""
    idx = price.index
    if (horizon not in HORIZONS or not execution.index.equals(idx) or not known.index.equals(idx)
            or not idx.is_unique or not idx.is_monotonic_increasing
            or not (execution > idx).all() or not (known >= execution).all()
            or not execution.is_monotonic_increasing or not execution.is_unique):
        raise ValueError("invalid horizon or execution times")
    price = price.where(price > 0)
    gross = price.shift(-horizon) / price - 1
    risk = ((price / price.shift() - 1).pow(2).rolling(horizon).mean().shift(-horizon))**0.5
    # A common 20-session purge across all horizons, including late intermediate prices.
    limit = max(HORIZONS)
    visible = (known < cutoff).astype(int).rolling(limit + 1).sum().shift(-limit).eq(limit + 1)
    return {"return": gross.loc[visible], "risk": risk.loc[visible]}


def correlations(signal, outcome, mode):
    """TS per asset, XS per date. Insufficient or constant samples stay undefined."""
    x = signal.loc[outcome.index, outcome.columns]
    y = outcome
    if mode == "XS":
        x, y = x.T, y.T
    elif mode != "TS":
        raise ValueError(mode)
    valid = x.notna() & y.notna()
    x, y = x.where(valid), y.where(valid)
    n = valid.sum()
    good = (n >= (4 if mode == "XS" else 30)) & (x.nunique() > 1) & (y.nunique() > 1)
    return pd.DataFrame({"n": n, "ic": x.corrwith(y).where(good),
                         "rank_ic": x.rank().corrwith(y.rank()).where(good)})


def diagnostic_folds(month, market, bars, available_at, price, execution, known):
    """Diagnostic only. Never select, reweight or trade a candidate here."""
    folds = list(windows(month))
    first, end = folds[0][0], folds[-1][-1]
    clock = bars["close"].index
    idx = clock[(clock >= first) & (clock < end)]
    if not price.columns.equals(bars["close"].columns) or not idx.isin(price.index).all():
        raise ValueError("retain the input clock and asset identities even for missing prices")
    signals = calculate({k: v.loc[idx] for k, v in bars.items()}, market, available_at.loc[idx])
    rows = []
    for _, split, cutoff in folds:
        valid = idx[(idx >= split) & (idx < cutoff)]
        for h in HORIZONS:
            outcomes = labels(price.loc[valid], execution.loc[valid], known.loc[valid], h, cutoff)
            for key, x in signals.items():
                spec = CATALOG.loc[key]
                y = outcomes[spec.target]
                stats = correlations(x, y, spec["mode"])
                rows.append((market, split, cutoff, key, h, len(y), stats.rank_ic.count(),
                             stats.ic.mean(), stats.rank_ic.mean()))
    return pd.DataFrame(rows, columns=["market", "start", "end_exclusive", "factor", "horizon",
                                       "mature_rows", "valid_units", "ic", "rank_ic"])


def summarize(folds):
    """Descriptive stability across quarters, not a significance test."""
    keys = ["market", "factor", "horizon"]
    if folds.duplicated(keys + ["start"]).any():
        raise ValueError("summarize only one rolling month at a time")
    summary = folds.groupby(keys).agg(valid_folds=("rank_ic", "count"),
                                      mean_ic=("ic", "mean"), mean_rank_ic=("rank_ic", "mean"),
                                      rank_sd=("rank_ic", "std"),
                                      positive_folds=("rank_ic", lambda r: (r > 0).sum()))
    summary["icir"] = ratio(summary.mean_rank_ic, summary.rank_sd).where(summary.valid_folds == 4)
    return summary.reset_index()


def redundancy(signals):
    """Median absolute pairwise Spearman across assets on a supplied training slice."""
    panel = pd.concat(signals, axis=1)
    pairs = [panel.xs(asset, level=1, axis=1).corr(method="spearman", min_periods=30).abs()
             for asset in panel.columns.get_level_values(1).unique()]
    return pd.concat(pairs).groupby(level=0).median()


if __name__ == "__main__":
    research_plan().to_csv(ROOT / "factor-plan.csv", index=False)
