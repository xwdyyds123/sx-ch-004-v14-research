"""DSR sensitivity from recovered full-period research curves, not a complete trial log."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from task7_analysis import dsr_stats
from v14.review import digest, GZ


# One archive per version. Exclude repeats, null samples and short transfer windows.
SOURCES = {
    "initial": "trial-curves.csv.gz",
    "v2": "runs/v2-20261216T105846Z-4727fb21/study/curves.csv.gz",
    "v31": "runs/v31-20261216T144730Z-ff7020af/study/curves.csv.gz",
    "v4": "runs/v4-20261216T145231Z-acb063ed/factors/nav.csv.gz",
    "v5": "runs/v5-20261216T151221Z-6441425c/study/main/curves.csv.gz",
    "v6": "runs/v6-20261216T153617Z-1304b209/study/curves.csv.gz",
    "v7": "runs/v7-20261216T155402Z-3335bbf0/study/curves.csv.gz",
    "v8": "runs/v8-20261216T161859Z-1b53fe98/study/curves.csv.gz",
    "v9": "runs/v9-20261216T164607Z-14a0f89b/study/curves.csv.gz",
    "v11": "runs/v11-202612dT180344Z-63a74149/study/curves.csv.gz",
    "v14": "runs/v14-20261216T183321Z-73d3ec76/study/curves.csv.gz",
    "ewma": "runs/ewma-r12-20261216T200622996115Z/base/curves.csv",
    "half": "runs/half-review-20261216T201750959429Z/curves.csv.gz",
}


def main(run):
    out = run/"history"
    out.mkdir()
    archive = {**SOURCES, "review": run/"curves.csv.gz"}
    hashes = {Path(path).as_posix(): digest(path) for path in archive.values()}
    hashes["v14/history.py"] = digest(__file__)
    matrices, catalog = [], []
    for label, path in archive.items():
        eq = pd.read_csv(path, index_col=0, parse_dates=True)
        if not np.isfinite(eq).all().all() or (eq <= 0).any().any():
            raise ValueError(path)
        r = eq.pct_change(fill_method=None).iloc[1:].add_prefix(label+"/")
        if matrices and not r.index.equals(matrices[0].index):
            raise ValueError("inconsistent dates: "+str(path))
        matrices.append(r)
    matrix = pd.concat(matrices, axis=1)
    seen = {}
    for key, series in matrix.items():
        # Group numerically identical paths despite CSV rounding, not merely correlated paths.
        signature = np.rint(series.to_numpy()*1e10).astype("int64").tobytes()
        usable = series.std() > 1e-12
        canonical = seen.setdefault(signature, key) if usable else None
        catalog.append(dict(trial=key, usable=usable, canonical=canonical,
                            daily_sr=series.mean()/series.std() if usable else None))
    meta = pd.DataFrame(catalog).set_index("trial")
    meta.to_csv(out/"catalog.csv")
    raw = matrix.loc[:, meta.usable]
    raw.to_csv(out/"returns.csv.gz", compression=GZ)
    raw.corr().to_csv(out/"correlation.csv.gz", compression=GZ)
    results = {name: dsr_stats(raw["review/joint"], frame)
               for name, frame in [("all_nonconstant", raw), ("distinct_paths", raw[list(seen.values())])]}
    results["review_batch"] = dsr_stats(raw["review/joint"], raw.filter(like="review/"))
    (out/"sensitivity.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    hashes.update({p.as_posix(): digest(p) for p in sorted(out.iterdir())})
    (out/"hashes.json").write_text(json.dumps(hashes, indent=2))
    print(results)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
