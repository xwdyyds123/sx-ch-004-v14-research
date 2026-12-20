"""Compare frozen Windows/Linux outputs without conflating platform CSV line endings."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd


def compare(a,b):
    groups = {"weights":0., "equity_usd":0., "quantity":0., "stats":0.}
    def diff(key, x, y, tol):
        np.testing.assert_allclose(x,y,rtol=0,atol=tol,equal_nan=True)
        gap = np.abs(np.asarray(x,dtype=float)-np.asarray(y,dtype=float))
        groups[key] = max(groups[key],float(np.max(gap,initial=0,where=np.isfinite(gap))))
    scenarios = pd.read_csv(a/"scenarios.csv").name.tolist()
    files = [x+".csv.gz" for x in scenarios]+["migration/old_etf.csv.gz","migration/new_etf.csv.gz"]
    for name in files:
        left,right = [pd.read_csv(p/name,index_col=0) for p in (a,b)]
        pd.testing.assert_index_equal(left.index,right.index)
        pd.testing.assert_index_equal(left.columns,right.columns)
        diff("weights",left.filter(like="target_"),right.filter(like="target_"),1e-8)
        diff("equity_usd",left.nav,right.nav,.01)
        diff("quantity",left.filter(like="qty_"),right.filter(like="qty_"),0)
    for name in ["paired.csv","scenarios.csv","randomized/summary.csv","migration/migration.csv",
                 "decisions.csv.gz","folds.csv","bstar_monthly.csv.gz",
                 *sorted(p.relative_to(a) for p in (a/"randomized").glob("*-*.csv"))]:
        left,right = [pd.read_csv(p/name) for p in (a,b)]
        pd.testing.assert_frame_equal(left,right,check_exact=False,rtol=0,atol=1e-8)
        diff("stats",left.select_dtypes("number"),right.select_dtypes("number"),1e-8)
    return dict(windows=a.name,linux=b.name,paths=len(files),max_abs_difference=groups)


if __name__ == "__main__":
    print(json.dumps(compare(*map(Path,sys.argv[1:])),indent=2))
