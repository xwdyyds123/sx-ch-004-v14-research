"""Apply V8 terminal-liquidation rule and V7 paired ablation set to reused V6 code."""
import v6.policy
import v6.randomized
import v6.stress
import v6.study
import v7.study  # noqa: F401  (installs V7 pre-registered paired control set on v6.study)
from v8.policy import liquidate

for _module in (v6.policy, v6.study, v6.stress, v6.randomized):
    _module.liquidate = liquidate
