"""One full review, always in a new directory. Failed stages propagate to the caller."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from v14.stage import inputs, sources


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(expected):
    bad = [name for name, value in expected.items()
           if not Path(name).is_file() or digest(name) != value]
    if bad:
        raise ValueError(f"{len(bad)} missing or changed files: {bad[:5]}")


def code():
    return {p.as_posix(): digest(p) for p in sources()}


def verify(out):
    manifest = json.loads((out/"hashes.json").read_text())
    for required in ("trials.csv.gz","decisions.csv.gz","tests.txt","history/returns.csv.gz",
                     "migration/migration.csv","randomized/summary.csv","scenarios.csv"):
        if (out/required).as_posix() not in manifest:
            raise ValueError("incomplete review: "+required)
    check(manifest)
    print(out, len(manifest), "hashes verified")


def finish(out, started, original):
    from v14.ledger import export, hashed
    check(original)
    check(inputs())
    export(out, started, datetime.now(timezone.utc).isoformat(), hashed(original))
    with (out/"tests.txt").open("x") as log:
        subprocess.run([sys.executable,"-B","-m","unittest","-v","test_v14","v14.test_recovery",
                        "v14.test_delivery"], env=dict(os.environ,V14_RUN=str(out)),
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    dest = out/"hashes.json"
    files = {p.as_posix():digest(p) for p in sorted(out.rglob("*")) if p.is_file() and p!=dest}
    dest.write_text(json.dumps({**original,**inputs(),**files},indent=2))
    verify(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        return verify(args.verify.resolve().relative_to(Path.cwd()))
    started = datetime.now(timezone.utc).isoformat()
    original = code()
    check(inputs())
    from v14 import review_five, history, migration, randomized
    out = review_five.main()
    history.main(out)
    migration.main(out/"migration")
    randomized.main(out/"randomized")
    finish(out, started, original)


if __name__ == "__main__":
    main()
