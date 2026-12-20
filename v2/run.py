"""One invocation, one append-only run log. Keep failed runs for review."""
from datetime import datetime, timezone
from pathlib import Path
from hashlib import sha256
from uuid import uuid4
import argparse
import importlib
import json
import subprocess
from v2.data import HASH


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('steps',nargs='+',choices=['study','factors','robustness','randomized'])
    args = parser.parse_args()
    execute(args.steps)


def execute(steps,version='v2',parent='bef7cfb',package='v2',extra=()):
    dest = Path('runs')/(version+'-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid4().hex[:8])
    dest.mkdir(parents=True)
    print(dest,flush=True)
    def event(**row):
        with (dest/'ledger.jsonl').open('a',encoding='utf8') as f:
            print(json.dumps(dict(time=now(),**row)),file=f)
    files = [*Path('v2').glob('*.py'),*Path('v2').glob('*.md'),*Path('.').glob('*.py'),Path('factors.csv')]
    files.extend(extra)
    event(trial_id=dest.name,parent=parent,git=subprocess.check_output(['git','rev-parse','HEAD']).decode().strip(),
          source={str(p):sha(p) for p in files},market=HASH,seeds=list(range(20260917,20260923)),
          train_months=24,label_purge=20,score=['2023-12-01','2026-12-01'],steps=steps)
    for step in steps:
        out = dest/step
        out.mkdir()
        event(step=step,status='started')
        try:
            importlib.import_module(package+'.'+step).main(out)
        except Exception as exc:
            event(step=step,status='failed',reason=repr(exc))
            raise
        event(step=step,status='completed',outputs={p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob("*")) if p.is_file()})


if __name__=='__main__':
    main()
