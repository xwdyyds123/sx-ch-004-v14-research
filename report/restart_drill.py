"""Crash, duplicate, late and incomplete batch drill using recorded simulation events only."""
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import numpy as np
import pandas as pd


def checkpoint(db, batch, expected, ids):
    t = pd.Timestamp(batch.decision_time.iloc[0])
    if (len(batch)!=len(ids) or set(batch.asset_id)!=ids or
        not (batch.decision_time==t).all() or (batch.data_available_until>t).any() or
        (batch.data_available_until!=t.normalize()).any() or not np.isfinite(
            batch[["order_qty","fill_qty","fill_price","explicit_fee","target_weight"]]).all().all()):
        raise ValueError("missing, late or invalid batch")
    rows = batch.sort_values("asset_id").to_csv(index=False,lineterminator="\n")
    digest = sha256(rows.encode()).hexdigest()
    key = t.isoformat()
    with db:
        known = db.execute("select digest from days where day=?",(key,)).fetchone()
        if known:
            if known[0]!=digest:
                raise ValueError("conflicting retry")
            return False
        if t!=expected:
            raise ValueError("out of sequence")
        db.execute("insert into days values(?,?)",(key,digest))
        db.executemany("insert into events values(?,?,?,?)",
                       [(key,r.asset_id,r.fill_qty,r.explicit_fee) for r in batch.itertuples()])
    return True


def drill(out):
    df = pd.read_csv(out/"decisions.csv.gz",parse_dates=["decision_time","data_available_until"])
    ids = set(df.asset_id)
    assert len(ids)==8
    step = pd.Timedelta(days=1)
    days = [g for _,g in df.groupby("decision_time")]
    assert len(days)==1096
    start = pd.Timestamp("2023-12-01T00:15:00Z")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"events.db"
        with closing(sqlite3.connect(path)) as db:
            db.executescript("create table days(day text primary key,digest text);"
                             "create table events(day text,asset text,qty real,fee real,primary key(day,asset));")
            for i, batch in enumerate(days[:548]):
                assert checkpoint(db,batch,start+i*step,ids)
        with closing(sqlite3.connect(path)) as db:
            last = pd.Timestamp(db.execute("select max(day) from days").fetchone()[0])
            expected = last+step
            assert not checkpoint(db,days[547].iloc[::-1],expected,ids)
            bad = days[547].copy()
            bad.loc[bad.index[0],"explicit_fee"]+=1
            current = days[548]
            for invalid in [bad,days[549],current.iloc[:-1],current.assign(data_available_until=expected+step),
                            current.assign(data_available_until=expected-step),current.assign(fill_price=np.nan)]:
                try:
                    checkpoint(db,invalid,expected,ids)
                except ValueError:
                    continue
                raise AssertionError("unsafe restart")
            assert db.execute("select count(*) from events").fetchone()[0]==548*8
            for batch in days[548:]:
                assert checkpoint(db,batch,expected,ids)
                expected+=step
            recovered = pd.read_sql_query("select * from events order by day,asset",db)
            original = df.sort_values(["decision_time","asset_id"])
            np.testing.assert_array_equal(recovered.asset,original.asset_id)
            np.testing.assert_array_equal(recovered.qty,original.fill_qty)
            np.testing.assert_array_equal(recovered.fee,original.explicit_fee)
            assert list(pd.to_datetime(recovered.day))==list(original.decision_time)
    print(json.dumps(dict(checkpoint=last.isoformat(),events=len(df),days=len(days),invalid_batches_blocked=6,
                          duplicate_actions=0,fill_and_fee_mismatches=0)))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("verification needs assertions enabled")
    drill(Path(sys.argv[1]))
