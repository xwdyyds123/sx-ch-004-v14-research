"""Audit a completed offline V14 rebuild without fetching or distributing quotes."""
import gzip
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from report.raw_rebuild import sha, source
from assemble import _load_csv
from market import Market,DAYS,TRAIN,SCORE,SESSION,END_SLOT,OPEN,CLOSE,VOLUME,PRIMARY
from v14.stage import inputs


def verify(root, out):
    manifest = json.loads((root/"input_hashes.json").read_text())
    for key,h in manifest.items():
        if sha(root/"private"/key)!=h:
            raise ValueError(key)
    for key,h in inputs().items():
        if key!="data/market.npz" and manifest[key]!=h:
            raise ValueError(key)
    clean = root/"transcoded/market.npz"
    if sha(clean)!=inputs()["data/market.npz"]:
        raise ValueError("candidate market package mismatch")
    table = pd.read_csv(root/"sources.csv",keep_default_na=False)
    if not table.file.is_unique:
        raise ValueError("duplicate source")
    for row in table.itertuples():
        path = root/"private"/row.file
        side,url,when,raw = source(path)
        if (url,when,raw,manifest[row.file],side.relative_to(root/"private").as_posix())!=(
                row.url,row.acquired_utc,row.original_sha256,row.file_sha256,row.sidecar):
            raise ValueError(row.file)
        if row.host!=urlsplit(url).hostname:
            raise ValueError(row.host)
    table["query"] = table.url.map(lambda v:urlsplit(v).query)
    table["market_package_sha256"] = np.where(table.scope=="assembly",sha(clean),"not an assembly input")
    table["authorization"] = "unverified"
    table.to_csv(out/"lineage.csv",index=False)
    return Market.load(clean)


def metadata(root,out,m):
    raw = root/"private/raw"
    rows = []
    for path in sorted([*raw.glob("*-daily.json.gz"),*(raw/"v3").glob("*-daily.json.gz"),
                        *(raw/"evidence").glob("v5-*-daily.json")]):
        data = path.read_bytes()
        quote = json.loads(gzip.decompress(data) if path.suffix==".gz" else data)["chart"]["result"][0]
        meta = quote["meta"]
        asset = meta["symbol"]
        dates = pd.to_datetime(quote["timestamp"],unit="s",utc=True).normalize()
        group = "main" if asset in PRIMARY else "migration" if asset not in m.ids else "legacy"
        start = pd.Timestamp("2023-12-01",tz="UTC") if group=="migration" else DAYS[TRAIN]
        expected = DAYS[(DAYS>=start)&(m.calendar[:,SESSION]==1)]
        rows.append(dict(asset=asset,group=group,source=path.relative_to(raw).as_posix(),
                         venue_snapshot=meta.get("fullExchangeName"),currency=meta.get("currency"),
                         reported_first_trade=pd.Timestamp(meta["firstTradeDate"],unit="s",tz="UTC"),
                         first_observed=dates[0],last_observed=dates[-1],required_from=start,
                         missing_dates=len(expected.difference(dates)),
                         first_trade_verified=False,termination="unverified",historical_permissions="unknown"))
    df = pd.DataFrame(rows)
    if len(df)!=22 or not df.asset.is_unique:
        raise ValueError("asset coverage")
    df.to_csv(out/"etf_directory.csv",index=False)
    clock = pd.DataFrame(m.calendar,index=DAYS,columns=["session","end_slot","settle","sec","taf","taf_cap",
                         "cat","btc_tick","btc_min","eth_min","eth_mm"])
    changes = clock.iloc[:,3:].copy()
    selected = changes.ne(changes.shift()).any(axis=1)
    regimes = changes.loc[selected].copy()
    regimes["end_exclusive"] = regimes.index.to_series().shift(-1,fill_value=DAYS[-1]+pd.Timedelta(days=1))
    regimes.insert(0,"modeled_start",regimes.index)
    regimes.to_csv(out/"rule_intervals.csv",index=False)
    days = DAYS[TRAIN:]
    data = []
    for asset in PRIMARY:
        perp = asset in PRIMARY[:2]
        ix = np.arange(TRAIN,len(DAYS)) if perp else np.flatnonzero((m.calendar[:,SESSION]==1)&(DAYS>=days[0]))
        boundary = DAYS[ix]+pd.Timedelta(days=1)
        end = boundary if perp else DAYS[ix]+pd.to_timedelta((m.calendar[ix,END_SLOT]+1)*15,unit="min")
        data.append(pd.DataFrame(dict(asset=asset,event_time=end,modeled_available_at=boundary,
                                      next_decision=boundary+pd.Timedelta(minutes=15),
                                      published_at="unknown",datatype="daily_close",unit="USDT" if perp else "USD")))
    clocks = pd.concat(data,ignore_index=True)
    if ((clocks.event_time>clocks.modeled_available_at)|(clocks.modeled_available_at>clocks.next_decision)).any():
        raise ValueError("modeled clock error")
    clocks.to_csv(out/"daily_clock.csv.gz",index=False)


def check_contracts(root,out,m):
    evidence = root/"private/raw/evidence"
    rows = []
    for i,asset in enumerate(PRIMARY[:2]):
        daily = np.vstack([_load_csv(f,(0,1,4,5)) for f in sorted(evidence.glob(asset+"-1d-*.zip"))])
        dates = pd.to_datetime(daily[:,0],unit="ms",utc=True)
        if not dates.equals(DAYS[TRAIN:]):
            raise ValueError(asset)
        bars = m.bars[TRAIN:,i]
        np.testing.assert_allclose(daily[:,1:3],bars[:,[OPEN,CLOSE]],rtol=1e-9,atol=0)
        for dt,x,y in zip(dates,bars[:,VOLUME],daily[:,3]):
            rows.append(dict(asset=asset,date=dt.date(),volume_15m=x,volume_1d=y,
                             relative_diff=abs(x-y)/y,scored=dt>=DAYS[SCORE]))
    frame = pd.DataFrame(rows)
    frame[frame.relative_diff>1e-9].to_csv(out/"perp_volume_exceptions.csv",index=False)
    return dict(perp_days=len(frame),above_one_percent=int((frame.relative_diff>.01).sum()),
                scored_above_one_percent=int(((frame.relative_diff>.01)&frame.scored).sum()))


def exchange_evidence(root,out,m):
    run = root/"private"/(root/"review.log").read_text(encoding="utf8").splitlines()[0]
    directory = pd.read_csv(out/"etf_directory.csv").set_index("asset")
    rows = []
    for name,capital in [("main",10000),("30000",30000),("100000",100000)]:
        df = pd.read_csv(run/(name+".csv.gz"),index_col=0,parse_dates=True)
        if not df.index.equals(DAYS[SCORE:]):
            raise ValueError(name)
        for i,c in enumerate(PRIMARY[2:],2):
            for date,qty in df["qty_"+c].items():
                if not qty:
                    continue
                d = DAYS.get_loc(date)
                past = np.flatnonzero(m.calendar[:d,SESSION])[-20:]
                median = np.median(m.bars[past,i,VOLUME])
                if abs(qty)>np.floor(median*.0001) or not m.calendar[d,SESSION]:
                    raise ValueError("proxy capacity or calendar mismatch")
                rows.append(dict(date=date.date(),asset=c,capital=capital,venue_snapshot=directory.loc[c,"venue_snapshot"],
                                 fill_shares=qty,auction_shares_required=100*abs(qty),
                                 modeled_volume=.01*median,proxy_utilization=100*abs(qty)/(.01*median),
                                 actual_auction_volume="unknown",observed_spread="unknown"))
    trades = pd.DataFrame(rows)
    trades.sort_values("proxy_utilization",ascending=False).to_csv(out/"auction_requests.csv",index=False)
    return dict(etf_fills=len(trades),unique_auction_days=len(trades.drop_duplicates(["date","asset"])))


def main(root,diagnostic,out):
    out.mkdir(parents=True)
    m = verify(root,out)
    metadata(root,out,m)
    summary = check_contracts(root,out,m)
    summary.update(exchange_evidence(root,out,m))
    df = pd.read_csv(diagnostic/"results.csv").set_index("name")
    e = pd.read_csv(diagnostic/"exit_capacity.csv")
    if not (len(df)==15 and len(e)==15*6*5 and df.index.is_unique):
        raise ValueError("incomplete stress grid")
    np.testing.assert_allclose(e.held_before+e["fill"],e.held_after,atol=0,rtol=0)
    if (e["fill"].abs()>e.limit).any() or (e.held_after<0).any():
        raise ValueError("exit limit exceeded")
    residual = e[e.date==e.date.max()].groupby("name").remaining_usd.sum()
    np.testing.assert_allclose(residual.reindex(df.index)/df.final,df.residual,atol=1e-10,rtol=0)
    summary.update(uncleared=int((residual>.01).sum()),max_ledger_difference=float(df.max_ledger_diff.max()))
    (out/"checks.json").write_text(json.dumps(summary,indent=2))
    print(summary)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
