"""Install V10 minimal policy into v6 selection pipelines for all modules."""
import v6.policy
import v6.study
import v6.stress
import v6.randomized
import v7.study  # noqa: F401  (V7 paired control set)
from v8.policy import liquidate
from v10 import policy as _v10

for _m in (v6.policy, v6.study, v6.stress, v6.randomized):
    _m.liquidate = liquidate


def select(run, pool, signal, *, start=None, **kw):
    """V10 selection; supports v6.study's select(run,pool,signal,controls=..) call shape."""
    from market import SCORE
    start = SCORE if start is None else start
    return _v10.select(run, pool, signal, start=start, share=kw.get("share", _v10.SHARE))


for _m in (v6.policy, v6.study, v6.stress, v6.randomized):
    _m.select = select
