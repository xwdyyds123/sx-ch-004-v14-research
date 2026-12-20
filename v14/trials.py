"""Generate V14 trial ledger: collect all version runs and produce trial-ledger-v14.csv + DSR.json.

Reads:
- runs/* run ledgers (v2..v14, ewma_r12, half) to list trial ids/dates
- trial-ledger.csv (V1 pool)
- runs/a-v14-20261216T203013499463Z/history/sensitivity.json (DSR from recovered curves)
Writes:
- v14-results/trials.csv: unified trial registry (trial_id, version, kind, run, notes)
- v14-results/dsr.json: DSR inputs (current / historical / plus V4)
"""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "v14-results"
OUT.mkdir(exist_ok=True)

rows = []
# 1) V1 pool configs from trial-ledger.csv
tl = ROOT / "trial-ledger.csv"
if tl.exists():
    for r in pd.read_csv(tl).itertuples(index=False):
        rows.append(dict(trial_id=str(r.trial_id), version="V1", kind=getattr(r, "role", "pool_config"),
                         run="v1", note="pool configuration"))
# 2) version runs
for run_dir in sorted((ROOT / "runs").glob("*")):
    if not run_dir.is_dir():
        continue
    ledger = run_dir / "ledger.jsonl"
    name = run_dir.name.split("-")[0]
    if ledger.exists():
        try:
            events = [json.loads(l) for l in ledger.read_text(encoding="utf8").splitlines() if l.strip()]
        except Exception:
            events = []
        steps = [e.get("step") for e in events if e.get("step")]
        rows.append(dict(trial_id=run_dir.name, version=name,
                         kind="run_steps:" + ",".join(steps), run=run_dir.name,
                         note="ledger steps"))
    else:
        rows.append(dict(trial_id=run_dir.name, version=name, kind="run_dir", run=run_dir.name,
                         note="no ledger.jsonl"))
df = pd.DataFrame(rows).drop_duplicates("trial_id")
df.to_csv(OUT / "trials.csv", index=False)

# 3) DSR from review history (already computed)
sens = ROOT / "runs/a-v14-20261216T203013499463Z/history/sensitivity.json"
dsr = json.loads(sens.read_text()) if sens.exists() else {}
# current-run DSR (V14 study: 13 trials)
study_dsr = ROOT / "runs/v14-20261216T183321Z-73d3ec76/study/dsr.json"
current = json.loads(study_dsr.read_text()) if study_dsr.exists() else {}
out = dict(current_batch=current, historical_recovered=dsr,
           note="historical_recovered is sensitivity from recovered same-window curves; "
                "not a complete trial log (missing versions, manual selections, failed/aborted trials)")
(OUT / "dsr.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf8")
print("trials", len(df), "versions", df.version.nunique())
print(df.version.value_counts().to_dict())
