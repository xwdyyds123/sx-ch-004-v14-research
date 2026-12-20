"""Append-only V5 experiments. Fetch the new reserve only after policy freeze."""
import argparse
from pathlib import Path

from v2.run import execute


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("steps", nargs="+", choices=["study", "reversal", "reserve"])
    args = cli.parse_args()
    files = [*Path("v5").glob("*.py"), Path("v5/登记.md"),
             *Path("v4").glob("*.py"), *Path("v3").glob("*.py"),
             *Path("raw/evidence").glob("*.html.meta"), *Path("raw/v3").glob("*.source"),
             Path("raw/evidence/PDBC-div.json.meta"), Path("raw/evidence/ssga.xlsx.meta")]
    execute(args.steps, "v5", "4ab9616", "v5", files)
