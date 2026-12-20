"""Development-only attribution on the five previously examined ETFs."""
import json

from bs4 import BeautifulSoup
import numpy as np
import pandas as pd
from openpyxl import load_workbook

from market import DAYS, DIV, PAY
from sources import fetch, read, PUBLIC
from strategies import StrategyBook
from v1_search import targets, SPANS
from v2.audit import reconcile
from v2.data import distributions, verified
from v2.kernel import simulator
from v2.study import trace_frame, GZ
from v3.audit import equal_pool
from v3.data import reserve_market, RESERVE_V3
from v3.migration import TEST_START
from v3.study import blend_select

URLS = {"agg.html": "https://www.ishares.com/us/products/239458/AGG",
        "ewj.html": "https://www.ishares.com/us/products/239665/EWJ",
        "dbc.html": "https://www.digrin.com/stocks/detail/DBC/"}


def payment_rows():
    for symbol in ("AGG", "EWJ"):
        for ex, pay, amount, url in distributions(symbol):
            yield symbol, ex, pay, amount, url
    body, url = verified("dbc.html")
    for row in BeautifulSoup(body, "html.parser").select("table tbody tr"):
        cells = [td.get_text(" ", strip=True) for td in row.select("td")]
        if len(cells) >= 3 and "USD" in cells[2]:
            yield "DBC", cells[0], cells[1], float(cells[2].split()[0]), url
    read("ssga.xlsx")
    url = json.loads((PUBLIC/"ssga.xlsx.meta").read_text())["url"]
    book = load_workbook(PUBLIC/"ssga.xlsx", read_only=True, data_only=True)
    try:
        for row in book.worksheets[0].iter_rows(values_only=True):
            if row[1] in ("XLV", "XLU"):
                yield row[1], row[3], row[5], sum(float(v or 0) for v in row[6:9]), url
    finally:
        book.close()


def match_reserve(m):
    lookup = {s: {} for s in RESERVE_V3}
    for s, ex, payable, amount, url in payment_rows():
        date = pd.Timestamp(ex, tz="UTC")
        if date not in DAYS:
            continue
        d = DAYS.get_loc(date)
        lag = (pd.Timestamp(payable, tz="UTC") - date).days
        if d in lookup[s] or not 0 < lag <= 180:
            raise ValueError((s, date))
        lookup[s][d] = amount, lag, url
    rows = []
    for s, entries in lookup.items():
        bars = m.bars[:, m.ids.index(s)]
        for d in sorted(set(entries) | set(np.flatnonzero(bars[:, DIV] > 0))):
            amount = bars[d, DIV]
            reference, lag, url = entries.get(d, (np.nan, np.nan, ""))
            matched = amount > 0 and abs(amount-reference) <= .00051
            if matched:
                bars[d, PAY] = lag
            rows.append(dict(asset=s, ex=DAYS[d].date(), amount=amount, reference=reference,
                             lag=lag, matched=matched, url=url))
    return pd.DataFrame(rows)


def main(out):
    m = reserve_market()
    pool = targets(m, StrategyBook(m, universe=RESERVE_V3))
    rows, assets, picks = [], [], []

    def replay(label, engine, signal, cost=1.):
        if signal[TEST_START:, :2].any():
            raise ValueError("crypto in ETF transfer")
        frame, stats = trace_frame(m, engine, signal, start=TEST_START)
        audit, pnl = reconcile(m, frame, cost=cost)
        frame.to_csv(out/(label+".csv.gz"), compression=GZ)
        rows.append(dict(label=label, **stats, **audit, pending=frame.pending.iloc[-1],
                         net_return=stats["final"]/10000-1,
                         fees=frame.filter(like="fee_").sum().sum()))
        assets.append(dict(label=label, **pnl))

    raw = simulator(m)
    replay("raw", raw, blend_select(m, raw, pool, first=TEST_START)["signal"])
    payments = match_reserve(m)
    payments.to_csv(out/"payments.csv", index=False)
    for label, cost in (("cost0", 0.), ("cost2", 2.), ("matched", 1.)):
        engine = simulator(m, cost=cost)
        sel = blend_select(m, engine, pool, first=TEST_START, record=True)
        replay(label, engine, sel["signal"], cost)
        picks.extend(dict(scenario=label, **r) for r in sel["picks"])
    replay("no_selection", engine, equal_pool(pool))
    spans = [(i, j) for i, j in SPANS if i >= TEST_START]
    frozen = np.zeros_like(sel["signal"])
    parts = {f: np.zeros_like(frozen) for f in "TRXC"}
    for (i, j), item in zip(spans, sel["picks"], strict=True):
        for f, cid in item["chosen"].items():
            parts[f][i:j] = item["weights"][f]*pool[cid][i:j]
    np.testing.assert_allclose(sum(parts.values()), sel["signal"], atol=1e-14)
    first = sel["picks"][0]
    for f, cid in first["chosen"].items():
        frozen[TEST_START:] += first["weights"][f]*pool[cid][TEST_START:]
    replay("fixed_first", engine, frozen)
    for f, piece in parts.items():
        remaining = sel["signal"] - piece
        remaining[np.abs(remaining) < 1e-14] = 0.
        replay("without_"+f, engine, remaining)
    pd.DataFrame(picks).to_csv(out/"picks.csv", index=False)
    pd.DataFrame(rows).to_csv(out/"comparison.csv", index=False)
    pd.DataFrame(assets).to_csv(out/"assets.csv", index=False)
    print(payments.groupby("asset").matched.agg(["size", "sum"]))
    print(pd.DataFrame(rows)[["label","net_return","event_mdd","pending","fees"]])


if __name__ == "__main__":
    for name, url in URLS.items():
        fetch(name, url)
