"""One complete four-ETF group, fixed before loading its results."""
from dataclasses import replace
import json

import numpy as np
import pandas as pd

from market import DAYS, MIGRATE, OK, SCORE, SESSION
from sources import fetch, PUBLIC
from v2.data import match
from v3.data import _etf_bars
from v3.study import primary_market
from v5.study import compare

TICKERS = {"IWM": 239710, "IYR": 239520, "EMB": 239572, "IXC": 239741}


def load_group(out):
    base = primary_market()
    arrays, manifest = [], []
    for s, product in TICKERS.items():
        url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{s}"
               "?period1=1609459200&period2=1796083200&interval=1d"
               "&events=div%2Csplits%2CcapitalGains")
        key = f"v5-{s}-daily.json"
        payload = json.loads(fetch(key, url))["chart"]["result"][0]
        if payload["meta"]["symbol"] != s or payload.get("events", {}).get("capitalGains"):
            raise ValueError(f"{s} requires source review")
        bars = _etf_bars(s, payload)
        if not np.array_equal(bars[SCORE:, OK], base.calendar[SCORE:, SESSION]):
            raise ValueError(f"{s} incomplete sessions")
        arrays.append(bars)
        page = s.lower()+".html"
        fetch(page, f"https://www.ishares.com/us/products/{product}/{s}")
        for name in (key, page):
            manifest.append(dict(symbol=s, file=name, **json.loads((PUBLIC/(name+".meta")).read_text())))
        pd.DataFrame(manifest).to_csv(out/"inputs.csv", index=False)
    ids = base.ids[:2]+tuple(TICKERS)
    market = replace(base, ids=ids, kind=base.kind[:len(ids)],
                     equity=np.array([s in TICKERS and s != "EMB" for s in ids]),
                     bars=np.concatenate([base.bars[:, :2], np.stack(arrays, axis=1)], axis=1))
    payments = match(market)
    payments.to_csv(out/"payments.csv", index=False)
    return market


def main(out):
    compare(out, load_group(out), MIGRATE, tuple(TICKERS))
