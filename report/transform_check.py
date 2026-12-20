"""Check the candidate selection and execution path with explicit identities and altered future prices."""
from dataclasses import replace
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from market import DAYS, SCORE, PX, OPEN, CLOSE, HIGH, LOW
from strategies import StrategyBook
from v1_search import targets
from v2.kernel import simulator
from v3.study import primary_market
from v6.policy import reversal
from v8.policy import liquidate
from v14.policy import select


def path(m, contract_keys=None):
    book = StrategyBook(m, universe=m.ids)
    pool = targets(m, book)
    # Display names may change. Resolve them to product rule keys before applying tick/lot tables.
    execution = m
    if contract_keys is not None:
        contracts = tuple(contract_keys[x] for x in m.ids[:2])
        execution = replace(m,ids=contracts+m.ids[2:])
    run = simulator(execution)
    sig = select(run,pool,reversal(m))["joint"]
    trace = np.zeros((len(DAYS)-SCORE,4*len(m.ids)+6))
    equity = run(liquidate(sig,m.calendar),trace=trace)[0]
    return trace, equity


def check(out):
    m = primary_market()
    trace, equity = path(m)
    original = pd.read_csv(out/"main.csv.gz")
    np.testing.assert_allclose(original.nav,equity[1:],atol=1e-8,rtol=0)
    np.testing.assert_allclose(original.filter(like="target_"),trace[:,24:32],atol=1e-10,rtol=0)
    renamed = replace(m,ids=tuple("alias"+str(i) for i in range(len(m.ids))))
    keys = dict(zip(renamed.ids[:2],m.ids[:2]))
    for other,mapping in [(m.subset(m.ids[::-1]),None),(renamed,keys)]:
        trial,nav = path(other,mapping)
        np.testing.assert_array_equal(trial,trace)
        np.testing.assert_array_equal(nav,equity)
    cut = DAYS.get_loc("2025-06-01")
    future = replace(m,bars=m.bars.copy())
    for col in [OPEN,HIGH,LOW,CLOSE,PX]:
        future.bars[cut:,2,col]*=1.37
    trial,nav = path(future)
    np.testing.assert_array_equal(trial[:cut-SCORE],trace[:cut-SCORE])
    np.testing.assert_array_equal(nav[:cut-SCORE+1],equity[:cut-SCORE+1])
    if np.array_equal(trial,trace):
        raise AssertionError("perturbation ineffective")
    print(json.dumps(dict(signal_aliases=8,explicit_contract_keys=2,reversed_request=True,unchanged_days=cut-SCORE,
                          cutoff=str(DAYS[cut]),changed_later=True)))


if __name__=="__main__":
    check(Path(sys.argv[1]))
