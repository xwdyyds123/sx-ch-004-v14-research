import argparse
from pathlib import Path

from v2.run import execute
from v4.factors import SOURCE


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("steps", nargs="+", choices=["factors", "transfer"])
    args = parser.parse_args()
    files = [*Path("v4").glob("*.py"), Path("v4/登记.md"), *Path("v3").glob("*.py"),
             SOURCE/"ledger.jsonl", *Path("raw/evidence").glob("*.html.meta"),
             Path("raw/evidence/PDBC-div.json.meta"), *Path("raw/v3").glob("*.source"),
             Path("raw/evidence/ssga.xlsx.meta")]
    execute(args.steps, "v4", "4fc6929", "v4", files)
