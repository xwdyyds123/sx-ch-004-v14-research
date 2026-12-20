"""Append-only local V9 confirmation experiments."""
import argparse
from pathlib import Path

from v2.run import execute

if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("steps", nargs="+", choices=["study", "stress", "randomized"])
    args = cli.parse_args()
    files = [*Path("v9").glob("*.py"), Path("v9/登记.md"),
             *Path("v8").glob("*.py"), Path("v8/登记.md"),
             *Path("v7").glob("*.py"), Path("v7/登记.md"),
             *Path("v6").glob("*.py"), Path("v6/登记.md"),
             *Path("v5").glob("*.py"), *Path("v4").glob("*.py"), *Path("v3").glob("*.py"),
             *Path("raw/evidence").glob("*.html.meta"), *Path("raw/v3").glob("*.source"),
             *Path("raw/evidence").glob("v5-*.json.meta"),
             Path("raw/evidence/PDBC-div.json.meta"), Path("raw/evidence/ssga.xlsx.meta")]
    execute(args.steps, "v9", "5cbe71e", "v9", files)
