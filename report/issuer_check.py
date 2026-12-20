"""Link archived directory snapshots to separately reviewed issuer and SEC records."""
import json
from pathlib import Path
import re
import sys
from hashlib import sha256

import pandas as pd
from bs4 import BeautifulSoup


def check(root, audits, target):
    ref = json.loads(Path(__file__).with_name("issuer_evidence.json").read_text(encoding="utf8"))
    directory = pd.read_csv(audits/"etf_directory.csv").query("group!='legacy'").set_index("asset")
    manifest = json.loads((root/"input_hashes.json").read_text())
    if set(directory.index)!=set(ref["sec_filing_series_class"]):
        raise ValueError("different issuer coverage")
    rows = []
    for symbol,r in directory.iterrows():
        filing,series,contract = ref["sec_filing_series_class"][symbol]
        if symbol in ref["issuer_page_inception_listing_exchange"]:
            url, inception, listing, venue = ref["issuer_page_inception_listing_exchange"][symbol]
        else:
            key = "raw/evidence/"+symbol.lower()+".html"
            f = root/"private"/key
            meta = json.loads(Path(str(f)+".meta").read_text())
            body = f.read_bytes()
            if sha256(body).hexdigest()!=manifest[key] or manifest[key]!=meta["sha256"]:
                raise ValueError(symbol)
            page = BeautifulSoup(body,"html.parser")
            if not re.search(r"\b"+symbol+r"\b",page.title.get_text()):
                raise ValueError("wrong issuer page")
            text = " ".join(page.stripped_strings)
            venue = re.search(r"\bExchange (NASDAQ|NYSE Arca)\b",text)[1]
            inception = pd.Timestamp(re.search(r"Fund Inception (\w{3} \d{2}, \d{4})",text)[1]).date().isoformat()
            url,listing = meta["url"],""
        observed = r.reported_first_trade[:10]
        rows.append(dict(asset=symbol,group=r.group,reviewed_local=ref["reviewed_local"],
                         issuer_inception=inception,issuer_listing=listing or "unknown",
                         provider_first_trade=observed,issuer_exchange=venue,provider_snapshot=r.venue_snapshot,
                         venue_match={"NYSE Arca":"NYSEArca","NASDAQ":"NasdaqGM"}[venue]==r.venue_snapshot,
                         listing_match=observed==listing if listing else "unknown",
                         sec_series=series or "not mapped",sec_class=contract or "not mapped",
                         issuer_source=url,sec_filing=filing,historical_eligibility="unverified"))
    result = pd.DataFrame(rows)
    with target.open("x",encoding="utf8",newline="") as stream:
        result.to_csv(stream,index=False)
    print(len(rows),"linked,",int(result.venue_match.sum()),"venue matches")


if __name__=="__main__":
    check(*map(Path,sys.argv[1:]))
