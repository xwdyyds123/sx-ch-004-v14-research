"""Run V9 full replay (study+stress+randomized) in a fresh run dir (in-process, ledger written manually)."""
import hashlib, json, sys, time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
import importlib

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

src = [*Path("v9").glob("*.py"), Path("v9/登记.md"), *Path("v8").glob("*.py"), *Path("v7").glob("*.py"),
       *Path("v6").glob("*.py"), *Path("v5").glob("*.py"), *Path("v4").glob("*.py"), *Path("v3").glob("*.py")]
dest = Path("runs") / ("v9-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8])
dest.mkdir(parents=True)
print(dest, flush=True)
def event(**row):
    with (dest/"ledger.jsonl").open("a", encoding="utf8") as f:
        print(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(), **row)), file=f)
event(trial_id=dest.name, parent="5cbe71e", git="6126272", source={str(p): sha(p) for p in src},
      steps=["study","stress","randomized"])
for step in ["study","stress","randomized"]:
    out = dest/step; out.mkdir()
    event(step=step, status="started")
    try:
        importlib.import_module("v9."+step).main(out)
    except Exception as exc:
        event(step=step, status="failed", reason=repr(exc)); raise
    event(step=step, status="completed", outputs={p.relative_to(out).as_posix(): sha(p)
          for p in sorted(out.rglob("*")) if p.is_file()})
    print("done", step, flush=True)
