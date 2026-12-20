"""Install V9 allocation and V8 terminal liquidation before reusing V6 code."""
import v8._patch  # noqa: F401,E402  (V8 terminal liquidation + V7 paired set)
from v9.policy import install

install()
