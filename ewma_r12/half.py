"""Selected half-strength benchmark. Never redistribute the freed R12 budget."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .context import digest
from .policy import resize
from .run import frozen

HERE = Path(__file__).resolve().parent


def half_target(plan, signal):
    return resize(plan, signal, np.full(signal[:, :2].shape, .5))


def reference():
    frozen()  # hashes of the shared implementation from the original freeze
    info = json.loads((HERE/'priority.json').read_text(encoding='utf8'))
    for path, checksum in info['hashes'].items():
        if digest(Path(path)) != checksum:
            raise ValueError('half-strength dependency changed: '+path)
    return pd.read_csv(HERE/'half_reference.csv',index_col=0,parse_dates=True)
