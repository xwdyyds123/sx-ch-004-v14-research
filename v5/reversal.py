"""Reproduce V4 five-day reversals. Additional fields are attribution only."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from market import DAYS, SCORE, QUOTE, CLOSE
from task7_analysis import annual_groups
from v1_baselines import schedules
from v2.audit import reconcile
from v2.data import clock_inputs
from v2.factors import daily_schedule
from v2.kernel import simulator
from v2.library import library
from v2.run import sha
from v2.study import trace_frame, GZ
from v3.study import primary_market, blend_select
from v4.factors import combine

CACHE = Path("../dual-strategy/independent/hourly-follow")


def describe(side, entry, exit_price, *, close, yesterday, turnover, median_turnover,
             spot, buyer_fraction, oi, prior_oi, funding):
    return dict(direction_return=side*(exit_price/entry-1), shock=close/yesterday-1,
                basis=close/spot-1, relative_volume=turnover/median_turnover,
                aligned_flow=side*(2*buyer_fraction-1), funding=funding,
                oi_change=oi/prior_oi-1 if prior_oi > 0 else np.nan)


def context(m, out):
    archives = []

    def read(path, **kwargs):
        digest = sha(path)
        if digest != Path(str(path)+".CHECKSUM").read_text().split()[0]:
            raise ValueError(f"checksum {path}")
        archives.append(dict(path=path, sha256=digest))
        return pd.read_csv(path, **kwargs)

    @lru_cache(maxsize=8)
    def month(s, stamp, spot):
        folder = CACHE/"spot" if spot else Path("raw/evidence")
        data = read(folder/f"{s}-15m-{stamp}.zip", header=None, usecols=[0, 4, 7, 10])
        data = data[data[0].astype(str) != "open_time"].astype(float)
        unit = "us" if data[0].iat[0] > 1e14 else "ms"
        data.index = pd.to_datetime(data[0].astype("int64"), unit=unit, utc=True)
        if data.index.has_duplicates or not data.index.is_monotonic_increasing:
            raise ValueError((s, stamp))
        return data

    def interest(s, day):
        key = CACHE/"interest"/f"{s}-metrics-{day:%Y-%m-%d}.zip"
        if not key.exists():
            return np.nan
        data = read(key)
        rows = data[(data.create_time == f"{day:%Y-%m-%d} 23:00:00") & (data.symbol == s)]
        return float(rows.sum_open_interest.iat[0]) if len(rows) == 1 else np.nan

    records = {}
    for d in range(SCORE, len(DAYS)-5, 5):
        day = DAYS[d-1]
        stamp = day.strftime("%Y-%m")
        index = pd.date_range(day, periods=96, freq="15min")
        for j, s in enumerate(m.ids[:2]):
            perp = month(s, stamp, False).reindex(index)
            spot = month(s, stamp, True).reindex(index)
            price = m.bars[d-1, j, CLOSE]
            np.testing.assert_allclose(perp[4].iat[-1], price, rtol=1e-7)
            buy = perp[10].sum()/perp[7].sum() if perp[7].count() == perp[10].count() == 96 else np.nan
            records[d,j] = dict(close=price, yesterday=m.bars[d-2, j, CLOSE],
                                turnover=m.bars[d-1, j, QUOTE],
                                median_turnover=np.median(m.bars[d-21:d-1, j, QUOTE]),
                                spot=spot[4].iat[-1], buyer_fraction=buy,
                                oi=interest(s, day), prior_oi=interest(s, DAYS[d-2]),
                                funding=m.funding[d-1, [0, 32, 64], j].sum())
    pd.DataFrame(archives).drop_duplicates().to_csv(out/"archives.csv", index=False)
    return records


def main(out):
    m = primary_market()
    run = simulator(m)
    parent = blend_select(m, run, schedules(m)[0])["signal"]
    bars, avail, *_ = clock_inputs(m)["perp"]
    library_values, _ = library(bars, "perp", avail)
    records = context(m, out)
    paths = pd.DataFrame(index=DAYS[SCORE-1:])
    results, events, years = [], [], []

    def replay(label, signal):
        frame, stats = trace_frame(m, run, signal)
        check, pnl = reconcile(m, frame)
        paths[label] = np.r_[10000., frame.nav]
        if label in ("R04", "R12"):
            frame.to_csv(out/(label+".csv.gz"), compression=GZ)
        results.append(dict(label=label, **stats, **check, **pnl,
                            funding_debit_usdt=frame.funding.sum()))
        years.append(annual_groups(paths[label]).assign(label=label))

    replay("parent", parent)
    replay("cash", combine(parent, np.zeros_like(parent), "perp"))
    for code in ("R04", "R12"):
        overlay = daily_schedule(library_values[code], "perp", "TS", 5, m)
        replay(code, combine(parent, overlay, "perp"))
        for j, s in enumerate(m.ids[:2]):
            for side in (1, -1):
                part = np.zeros_like(parent)
                part[:,j] = np.where(side*overlay[:, j] > 0, overlay[:, j], 0.)
                replay(f"{code}_{s}_{side}", combine(parent, part, "perp"))
        for (d,j), values in records.items():
            if overlay[d,j] == 0:
                continue
            side = int(np.sign(overlay[d,j]))
            metrics = describe(side, m.trades[d,1,j], m.trades[d+5,1,j], **values)
            events.append(dict(factor=code, asset=m.ids[j], day=DAYS[d], side=side,
                               year=DAYS[d].year+int(DAYS[d].month == 12), **metrics))

    paths.to_csv(out/"nav.csv.gz", compression=GZ)
    yearly = pd.concat(years)
    lookup = yearly[yearly.label == "cash"].set_index("group").group_return
    yearly["vs_cash"] = yearly.group_return-yearly.group.map(lookup)
    yearly.to_csv(out/"years.csv", index=False)
    daily = paths.pct_change().iloc[1:]
    table = pd.DataFrame(results).set_index("label")
    for label in table.index:
        delta = daily[label]-daily.cash
        month = delta.index.strftime("%Y-%m")
        best = delta.groupby(month).sum().idxmax()
        table.loc[label, "annual_mean_vs_cash"] = delta.mean()*365
        table.loc[label, "best_delta_month"] = best
        table.loc[label, "excluding_best"] = delta[month != best].mean()*365
    table.to_csv(out/"summary.csv")
    data = pd.DataFrame(events)
    data["extreme"] = data.shock.abs() > data.groupby(["factor", "asset"]).shock.transform(
        lambda x: x.abs().quantile(.95))
    data.to_csv(out/"events.csv", index=False)
    data.groupby(["factor", "asset", "side", "year"]).direction_return.agg(
        n="size", mean="mean", hit=lambda x: (x > 0).mean()).to_csv(out/"sides.csv")
    splits = {"oi_down": data.oi_change, "flow_opposed": data.aligned_flow,
              "below_median_volume": data.relative_volume-1,
              "funding_opposed": data.side*data.funding, "basis_opposed": data.side*data.basis}
    buckets = []
    for key, value in splits.items():
        subset = data[value.notna()]
        g = subset.groupby(["factor", value[subset.index].lt(0).rename("condition")])
        buckets.append(g.direction_return.agg(n="size", mean="mean").reset_index().assign(split=key))
    pd.concat(buckets).to_csv(out/"context.csv", index=False)
    print(table[["sharpe", "cagr", "event_mdd", "annual_mean_vs_cash", "excluding_best"]])
