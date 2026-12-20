"""V3.1 uses isolated runs, retaining the V3 results at 6695568."""
import argparse
from pathlib import Path

from v2.run import execute


def run_steps(steps):
    files = [*Path("v3").glob("*.py"), Path("V3登记.md"), Path("V31.md"),
             *Path("raw/evidence").glob("*.html.meta"),
             Path("raw/evidence/PDBC-div.json.meta"), *Path("raw/v3").glob("*.source")]
    execute(steps, "v31", "6695568", "v3", files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("steps", nargs="+", choices=["study", "randomized", "migration", "audit"])
    run_steps(parser.parse_args().steps)
