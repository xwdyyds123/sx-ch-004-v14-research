"""One-command reproduction entry for the submitted candidate strategy report.

Usage:
  python -B report/reproduce.py review          # rerun main review into runs/
  python -B report/reproduce.py history <dir>   # DSR sensitivity from recovered history
  python -B report/reproduce.py verify <dir>    # verify hashes.json in an archived run
  python -B report/reproduce.py tests           # targeted tests

The actual strategy and review modules live in the repository; this wrapper
only provides a stable, version-neutral entry point for reviewers.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(args, timeout=None):
    p = subprocess.run([sys.executable, "-B", *args], cwd=ROOT, timeout=timeout)
    raise SystemExit(p.returncode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["review", "history", "verify", "tests"])
    ap.add_argument("run_dir", nargs="?")
    ns = ap.parse_args()
    if ns.step == "review":
        run(["-m", "v14.reproduce"])
    elif ns.step == "history":
        if not ns.run_dir:
            raise SystemExit("history requires a run directory")
        run(["-m", "v14.history", ns.run_dir])
    elif ns.step == "verify":
        if not ns.run_dir:
            raise SystemExit("verify requires a run directory")
        run(["-m", "v14.reproduce", "--verify", ns.run_dir])
    elif ns.step == "tests":
        run(["-m", "unittest", "-q", "test_v14", "v14.test_recovery"])


if __name__ == "__main__":
    main()
