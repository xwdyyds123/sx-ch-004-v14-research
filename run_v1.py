"""Isolated V1 research rebuild. Every invocation keeps its own outputs, including failures."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
SEEDS = list(range(20260917,20260923))
INPUTS = ['strategy-selections.json','null-results.csv','stress-results.csv','bstar-monthly.csv']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def verify(run):
    import numpy as np
    import pandas as pd
    report = {}
    for ref in sorted((ROOT/'v1').rglob('*')):
        if not ref.is_file():
            continue
        rel = ref.relative_to(ROOT).as_posix()
        actual = run/rel
        if not actual.exists():
            raise ValueError(f'missing {rel}')
        if ref.name=='decisions.jsonl':
            error = 0.
            for x,y in zip(ref.read_text().splitlines(),actual.read_text().splitlines(),strict=True):
                a,b = [json.loads(z)['weights_final'] for z in (x,y)]
                error = max([error]+[abs(a.get(s,0.)-b.get(s,0.)) for s in a.keys()|b.keys()])
            if error>1e-8:
                raise ValueError('weight mismatch')
            report[rel] = error
        if ref.name=='audit-daily.csv':
            a,b = [pd.read_csv(p).equity for p in (ref,actual)]
            error = np.max(np.abs(a.to_numpy()-b.to_numpy()))
            if not error<=.01:
                raise ValueError('equity mismatch')
            report[rel] = float(error)
        if digest(ref)!=digest(actual):
            if ref.suffix=='.json' and ref.read_text(encoding='utf8')==actual.read_text(encoding='utf8'):
                continue  # Preserve strict JSON content checks across Windows and Linux newlines.
            if '.csv' in ref.suffixes:
                pd.testing.assert_frame_equal(pd.read_csv(ref),pd.read_csv(actual),atol=1e-9,rtol=1e-11)
            else:
                raise ValueError(f'changed file {rel}')
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--full',action='store_true',help='also regenerate all random paths, controls and stress searches')
    args = p.parse_args()
    key = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid4().hex[:8]
    run = ROOT/'runs'/key
    run.mkdir(parents=True)
    print(run,flush=True)
    env = dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONUTF8='1')
    files = [*ROOT.glob('*.py'),ROOT/'V1-protocol.md',ROOT/'data/market.npz',*[ROOT/i for i in INPUTS]]
    meta = {'run':key,'start':now(),'seeds':SEEDS,'full':args.full,'parent':'3260c67',
            'inputs':{x.relative_to(ROOT).as_posix():digest(x) for x in files},'status':'started'}
    log = run/'ledger.jsonl'
    def record(**row):
        with log.open('a',encoding='utf8') as f:
            f.write(json.dumps(dict(at=now(),**row))+'\n')
    record(**meta)
    def execute(name,*params):
        record(step=name,parameters=params,status='started')
        with (run/(name+'.log')).open('ab') as f:
            subprocess.run([sys.executable,'-B','-u',str(ROOT/(name+'.py')),*params],
                           check=True,cwd=run,stdout=f,stderr=subprocess.STDOUT,env=env)
        record(step=name,status='complete')
    try:
        for name in INPUTS:
            shutil.copyfile(ROOT/name,run/name)
        if args.full:
            execute('v1_search','null')
            execute('v1_controls')
            execute('v1_export')
        else:
            shutil.copytree(ROOT/'v1',run/'v1')
            execute('v1_search','check')
            execute('v1_export','K0','3K0','10K0')
        execute('v1_baselines')
        execute('v1_analysis')
        execute('v1_audit')
        errors = verify(run)
        record(status='matched',max_differences=errors,
               results={p.relative_to(run).as_posix():digest(p) for p in (run/'v1').rglob('*') if p.is_file()})
        print('matched',errors)
    except Exception as exc:
        record(status='failed',error=repr(exc))
        raise


if __name__=='__main__':
    main()
