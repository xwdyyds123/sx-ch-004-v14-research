"""Recover archived evidence without assigning today's hashes or times to earlier trials."""
from hashlib import sha256
import json
from pathlib import Path
import pandas as pd
from v14.stage import inputs
from v14.review import GZ


def hashed(obj):
    return sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def export(out, started, ended, code):
    rows = []
    def add(uid, family, parent, result, reason, selection, **fields):
        rows.append(dict(trial_id=uid, parent_id=parent, family_id=family, result=result,
                         rejection_reason=reason, selection=selection, **fields))
    saved = {}
    for name in inputs():
        if name.endswith("/ledger.jsonl"):
            path = Path(name)
            records = [json.loads(x) for x in path.read_text(encoding="utf8").splitlines()]
            first, last = records[0], records[-1]
            saved[path.parent.name] = dict(start_utc=first.get("time"), end_utc=last.get("time")
                if last.get("status") in ("completed","ok","done","failed") else None,
                code_sha256=hashed(first["source"]) if "source" in first else None,
                data_sha256=first.get("market"), seed=str(first.get("seeds","unknown")),
                training=str(first.get("train_months","unknown")), validation=str(first.get("score","unknown")),
                label_maturity=str(first.get("label_purge","unknown")), evidence=name)
    for r in pd.read_csv("v14-results/trials.csv").itertuples():
        add("archive/"+r.trial_id, r.version, r.run, r.kind, r.note, "historical", **saved.get(r.run,{}))
    v4 = "v4-20261216T145231Z-acb063ed"
    for r in pd.read_csv(f"runs/{v4}/factors/increment.csv").itertuples():
        add(f"factor/{r.Index}/{r.code}", r.market, v4, f"{r.factor}/{r.horizon} delta={r.delta_sr}",
            "historical screen", str(r.continue_research), **saved[v4])
    for name, result in [("threshold", "0.05-0.35 explored; retained 0.25"),
                         ("exit", "one-session residual; chose five after observation"),
                         ("EWMA", "half R12 comparison only"), ("confirmation", "substituted for absent state module")]:
        add("manual/"+name, "design", "V14", result, "post-history decision", "see F0")
    common = dict(start_utc=started,end_utc=ended,code_sha256=code,data_sha256=hashed(inputs()),
                  config_sha256=sha256((out/"config.json").read_bytes()).hexdigest(),
                  training="rolling 24 months", validation="2023-12-01/2026-12-01 exclusive",
                  label_maturity="before each decision", seed="deterministic", time_scope="batch")
    for r in pd.read_csv(out/"scenarios.csv").itertuples():
        main = r.name=="main"
        add("five/"+r.name, "scenario", "V14", f"SR={r.sharpe}, CAGR={r.cagr}", "n/a" if main else
            "control or stress", "candidate" if main else "comparison", **common)
    held, prev = {}, {}
    folds = pd.read_csv(out/"folds.csv")
    for month, group in folds.groupby("month"):
        dt = pd.Timestamp(month)
        top = {}
        for r in group.sort_values(["median","id"],ascending=[False,True]).itertuples():
            if r.median>0:
                top.setdefault(r.id[0],r.id)
        held = {f: (cid if prev.get(f)==cid else held.get(f,cid)) for f,cid in top.items()}
        prev = top
        core = set(group.loc[group.id.isin(held.values()) & (group["median"]>=.25),"id"]) or set(held.values())
        for r in group.itertuples():
            why = "n/a" if r.id in core else "pruned" if r.id in held.values() else "not confirmed or not winner"
            add("fit/"+month+"/"+r.id,r.id[0],"five/main",str(r.median),why,"active" if r.id in core else "inactive",
                **dict(common, training=str((dt-pd.DateOffset(months=24)).date())+"/"+month,
                       validation=str((dt-pd.DateOffset(months=12)).date())+"/"+month, label_maturity="<"+month))
    for path in sorted((out/"randomized").glob("*-*.csv")):
        kind = path.stem.split("-")[0]
        for r in pd.read_csv(path).itertuples():
            add(f"{kind}/{r.seed}/{r.trial}",kind,"five/main",str(r.sharpe),
                "calibration" if getattr(r,"valid",True) else "unmatched", "control", **dict(common,seed=r.seed))
    table = pd.DataFrame(rows).fillna("unknown")
    if not table.trial_id.is_unique:
        raise ValueError("duplicate trial identifiers")
    table.to_csv(out/"trials.csv.gz",compression=GZ,index=False)
