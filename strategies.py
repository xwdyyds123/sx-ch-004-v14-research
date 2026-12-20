"""Strategy pool and original baseline target-weight rules (F0 §4, 策略池.md).

Every ``targets(name, day)`` returns {asset: weight} decided at 00:15 UTC on row
``day`` using only data strictly before that decision day (prices at rows < day).
Outputs are raw target weights of total equity; the shared RiskOverlay then
applies single-asset 30%, gross 100%, perp-account and 8% volatility limits.

Pool (4 families x 5 fixed config ids):
  T01..T05  time-series momentum, lookback 1/3/6/9/12 complete months; sign of
            the asset's own return; ETFs long/cash, perps long/short; active
            assets risk-normalised by trailing 60 natural-day vol to equal risk
            with total gross = active_count / 8.
  R01..R05  Connors RSI(2): long when close > 200-session SMA and RSI(2) < q;
            exit when close > 5-session SMA; perps only may short when close <
            SMA200 and RSI(2) > 100 - q, exit when close < SMA5; q=3,5,7,10,15.
            Own-session calendar per asset; fixed 1/8 slot per active asset.
  X01..X05  3..: monthly cross-section of main-pool ETFs (6): rank by trailing
            N=1,2,3,6,12 complete-month total return, top 2 equal 50% each
            (fewer than 2 valid -> no position).
  C01..C05  turn-of-month for stock ETFs: active from the open of the last
            session of a month through the open after the k-th session of the
            next month (k=1..5); main-pool equity ETFs (SPY only) at weight 1
            before risk limits.

Original / composite baseline targets:
  original_T  MOP 12-month sign, EWMA vol d=60/61 annualised x261, w=sign*0.40/vol/8
  original_R  RSI(2)<5 long above SMA200, exit RSI(2)>70, long only, 1/8 slot
  original_X  all 13 ETFs ranked by 3-month return, top 2 at 50% each
  original_C  all stock-flagged ETFs equal weight (1/5) around month turn k=3
  family_equal arithmetic mean of the four original target vectors
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from market import DAYS, PX, SESSION
from risk import return_matrix

MAIN = ("SPY", "IEF", "TIP", "LQD", "GLD", "PDBC", "BTCUSDT", "ETHUSDT")
MAIN_ETF = ("SPY", "IEF", "TIP", "LQD", "GLD", "PDBC")
POOL_PARAMS = {"T": (1, 3, 6, 9, 12), "R": (3, 5, 7, 10, 15),
               "X": (1, 2, 3, 6, 12), "C": (1, 2, 3, 4, 5)}
FAMILY_CONFIGS = {family: [f"{family}{i + 1:02d}" for i in range(5)] for family in "TRXC"}
CONFIG_IDS = tuple(cid for family in "TRXC" for cid in FAMILY_CONFIGS[family])
ORIGINAL_IDS = ("original_T", "original_R", "original_X", "original_C")
ALL_NAMES = CONFIG_IDS + ORIGINAL_IDS + ("family_equal",)


def config_spec(config_id):
    if config_id not in CONFIG_IDS:
        raise KeyError(config_id)
    family = config_id[0]
    return family, POOL_PARAMS[family][int(config_id[1:]) - 1]


def wilder_rsi(close, period=2):
    values = np.asarray(close, dtype=float)
    out = np.full(len(values), np.nan)
    if len(values) <= period:
        return pd.Series(out, index=close.index)
    gains = np.zeros(len(values))
    losses = np.zeros(len(values))
    for t in range(1, len(values)):
        diff = values[t] - values[t - 1]
        if np.isfinite(diff):
            gains[t] = max(diff, 0.0)
            losses[t] = max(-diff, 0.0)
    avg_gain = gains[1:period + 1].mean()
    avg_loss = losses[1:period + 1].mean()

    def value(gain, loss):
        if loss == 0 and gain > 0:
            return 100.0
        if gain == 0 and loss == 0:
            return 50.0
        if gain == 0:
            return 0.0
        return 100.0 - 100.0 / (1.0 + gain / loss)

    out[period] = value(avg_gain, avg_loss)
    for t in range(period + 1, len(values)):
        if not (np.isfinite(values[t]) and np.isfinite(values[t - 1])):
            continue
        avg_gain = (avg_gain * (period - 1) + gains[t]) / period
        avg_loss = (avg_loss * (period - 1) + losses[t]) / period
        out[t] = value(avg_gain, avg_loss)
    return pd.Series(out, index=close.index)


class StrategyBook:
    def __init__(self, market, universe=None):
        self.market = market
        self.universe = tuple(MAIN if universe is None else universe)
        if not set(self.universe).issubset(set(market.ids)):
            raise ValueError("universe contains unknown assets")
        self.ids = list(market.ids)
        self.bars = market.bars
        self.calendar = market.calendar
        self.period = pd.PeriodIndex(DAYS.tz_localize(None), freq="M")
        self._monthly = None
        self._vol60 = None
        self._ewma = None
        self._states = {}
        self._obs = {}
        self._active = {}
        self._cache = {}
        self._month_cache = {}

    # ----- shared precomputed series ------------------------------------------
    def px(self):
        if self._monthly is None:
            frame = pd.DataFrame(self.bars[:, :, PX].astype(float), index=DAYS, columns=self.ids)
            self._px = frame.ffill()
            monthly = self._px.resample("ME").last()
            monthly.index = pd.PeriodIndex(monthly.index.tz_localize(None), freq="M")
            self._monthly = monthly
        return self._px

    def monthly_end(self):
        self.px()
        return self._monthly

    def vol60(self):
        if self._vol60 is None:
            returns = self.px().pct_change()
            self._vol60 = (returns.rolling(60, min_periods=60).std(ddof=1).shift(1)
                           * math.sqrt(365.0))
        return self._vol60

    def ewma_vol(self):
        if self._ewma is None:
            out = pd.DataFrame(np.nan, index=DAYS, columns=self.ids)
            alpha = 1.0 / 61.0  # decay d = 60/61
            for i, symbol in enumerate(self.ids):
                rows = np.flatnonzero(np.isfinite(self.bars[:, i, PX]))
                close = pd.Series(self.bars[rows, i, PX].astype(float), index=DAYS[rows])
                returns = close.pct_change().dropna()
                if len(returns) < 2:
                    continue
                mean = returns.ewm(alpha=alpha, adjust=False).mean()
                var = (returns - mean) ** 2
                vol = np.sqrt(var.ewm(alpha=alpha, adjust=False).mean() * 261.0)
                aligned = vol.reindex(DAYS, method="ffill").shift(1)
                out[symbol] = aligned.to_numpy()
            self._ewma = out
        return self._ewma

    # ----- monthly helpers ----------------------------------------------------
    def _month(self, day):
        return self.period[day]

    def monthly_return(self, bucket, symbol, months):
        table = self.monthly_end()
        last = bucket - 1
        base = last - months
        if last not in table.index or base not in table.index:
            return np.nan
        end, start = table.loc[last, symbol], table.loc[base, symbol]
        if not (np.isfinite(end) and np.isfinite(start)) or start <= 0:
            return np.nan
        return float(end / start - 1.0)

    def symbol_return(self, day, symbol, months):
        key = ("ret", symbol, months, self._month(day))
        if key not in self._cache:
            self._cache[key] = self.monthly_return(self._month(day), symbol, months)
        return self._cache[key]

    # ----- R family state machines --------------------------------------------
    def _observations(self, symbol):
        if symbol not in self._obs:
            i = self.ids.index(symbol)
            rows = np.flatnonzero(np.isfinite(self.bars[:, i, PX]))
            close = pd.Series(self.bars[rows, i, PX].astype(float), index=DAYS[rows])
            ma200 = close.rolling(200, min_periods=200).mean()
            ma5 = close.rolling(5, min_periods=5).mean()
            rsi = wilder_rsi(close, 2)
            self._obs[symbol] = (close, ma200, ma5, rsi)
        return self._obs[symbol]

    def r_states(self, symbol, q, exit_mode="ma5", allow_short=True):
        key = (symbol, q, exit_mode, allow_short)
        if key in self._states:
            return self._states[key]
        close, ma200, ma5, rsi = self._observations(symbol)
        c = close.to_numpy()
        m200 = ma200.to_numpy()
        m5 = ma5.to_numpy()
        r = rsi.to_numpy()
        state = np.zeros(len(c), dtype=np.int8)
        current = 0
        for t in range(len(c)):
            if current == 0:
                if (np.isfinite(m200[t]) and np.isfinite(r[t]) and c[t] > m200[t]
                        and r[t] < q):
                    current = 1
                elif (allow_short and np.isfinite(m200[t]) and np.isfinite(r[t])
                      and c[t] < m200[t] and r[t] > 100 - q):
                    current = -1
            elif current == 1:
                if exit_mode == "rsi":
                    exit_ = np.isfinite(r[t]) and r[t] > 70
                else:
                    exit_ = np.isfinite(m5[t]) and c[t] > m5[t]
                if exit_:
                    current = 0
            else:
                if exit_mode == "rsi":
                    exit_ = np.isfinite(r[t]) and r[t] < 30
                else:
                    exit_ = np.isfinite(m5[t]) and c[t] < m5[t]
                if exit_:
                    current = 0
            state[t] = current
        aligned = (pd.Series(state, index=close.index).reindex(DAYS, method="ffill")
                   .fillna(0).shift(1).fillna(0).astype(int).to_numpy())
        self._states[key] = aligned
        return aligned

    # ----- C calendar schedule ------------------------------------------------
    def active_turn(self, k):
        if k in self._active:
            return self._active[k]
        session_rows = np.flatnonzero(self.calendar[:, SESSION] == 1)
        by_month = {}
        for row in session_rows:
            stamp = DAYS[row]
            by_month.setdefault((stamp.year, stamp.month), []).append(int(row))
        months = sorted(by_month)
        active = np.zeros(len(DAYS), dtype=bool)
        for idx, month in enumerate(months):
            last = by_month[month][-1]
            if idx + 1 < len(months):
                nxt = by_month[months[idx + 1]]
                if len(nxt) >= k:
                    end = nxt[k - 1]
                else:
                    end = nxt[-1] if nxt else len(DAYS) - 1
            else:
                end = len(DAYS) - 1
            active[last:end + 1] = True
        self._active[k] = active
        return active

    # ----- pool targets -------------------------------------------------------
    def _t_targets(self, day, months):
        vol = self.vol60().iloc[day]
        signs = {}
        for symbol in self.universe:
            ret = self.symbol_return(day, symbol, months)
            if not np.isfinite(ret) or ret == 0:
                continue
            sign = 1 if ret > 0 else -1
            if self.market.kind[self.ids.index(symbol)] == 0 and sign < 0:
                continue  # ETF negative signal stays in cash
            signs[symbol] = sign
        if not signs:
            return {}
        sigma = {s: float(vol[s]) for s in signs}
        valid = [s for s in signs if np.isfinite(sigma[s]) and sigma[s] > 0]
        if not valid:
            slot = len(signs) / len(self.universe)
            return {s: signs[s] * slot / len(signs) for s in signs}
        median = float(np.median([sigma[s] for s in valid]))
        risk = {s: (sigma[s] if s in valid else median) for s in signs}
        inverse = sum(1.0 / risk[s] for s in signs)
        gross = len(signs) / len(self.universe)
        return {s: signs[s] * (1.0 / risk[s]) / inverse * gross for s in signs}

    def _r_targets(self, day, q, exit_mode="ma5", allow_short=True):
        weights = {}
        slot = 1.0 / len(self.universe)
        for symbol in self.universe:
            if allow_short is False or self.market.kind[self.ids.index(symbol)] == 0:
                short_ok = False
            else:
                short_ok = allow_short
            state = int(self.r_states(symbol, q, exit_mode, short_ok)[day])
            if state:
                weights[symbol] = state * slot
        return weights

    def _x_targets(self, day, months, symbols):
        ranked = []
        for symbol in symbols:
            ret = self.symbol_return(day, symbol, months)
            if np.isfinite(ret):
                ranked.append((ret, self.ids.index(symbol), symbol))
        if len(ranked) < 2:
            return {}
        ranked.sort(key=lambda item: (-item[0], item[1]))
        return {ranked[0][2]: 0.5, ranked[1][2]: 0.5}

    def _c_targets(self, day, k, symbols):
        if not symbols or not self.active_turn(k)[day]:
            return {}
        return {symbol: 1.0 / len(symbols) for symbol in symbols}

    # ----- public target lookup -----------------------------------------------
    def targets(self, name, day):
        if day < 0 or day >= len(DAYS):
            raise IndexError(day)
        bucket = self._month(day)
        cache_key = (name, bucket, day if name.startswith(("R", "C", "original_R",
                                                           "original_C", "family_equal"))
                     else None)
        if name in CONFIG_IDS:
            family, param = config_spec(name)
            if family == "T":
                key = (name, bucket)
                if key not in self._month_cache:
                    self._month_cache[key] = self._t_targets(day, param)
                return dict(self._month_cache[key])
            if family == "R":
                return self._r_targets(day, param, "ma5", True)
            if family == "X":
                key = (name, bucket)
                if key not in self._month_cache:
                    etfs = [s for s in self.universe if self.market.kind[self.ids.index(s)] == 0]
                    self._month_cache[key] = self._x_targets(day, param, etfs)
                return dict(self._month_cache[key])
            equity_universe = [s for s in self.universe
                               if self.market.kind[self.ids.index(s)] == 0
                               and self.market.equity[self.ids.index(s)]]
            return self._c_targets(day, param, equity_universe)
        if name == "original_T":
            key = (name, bucket)
            if key not in self._month_cache:
                vol = self.ewma_vol().iloc[day]
                out = {}
                for symbol in MAIN:
                    ret = self.symbol_return(day, symbol, 12)
                    if not np.isfinite(ret) or ret == 0:
                        continue
                    sign = 1 if ret > 0 else -1
                    if self.market.kind[self.ids.index(symbol)] == 0 and sign < 0:
                        continue
                    sigma = float(vol[symbol])
                    if not np.isfinite(sigma) or sigma <= 0:
                        continue
                    out[symbol] = sign * (0.40 / sigma) / len(MAIN)
                self._month_cache[key] = out
            return dict(self._month_cache[key])
        if name == "original_R":
            return self._r_targets(day, 5, "rsi", False)
        if name == "original_X":
            key = (name, bucket)
            if key not in self._month_cache:
                etfs = [s for s in self.ids if self.market.kind[self.ids.index(s)] == 0]
                self._month_cache[key] = self._x_targets(day, 3, etfs)
            return dict(self._month_cache[key])
        if name == "original_C":
            equity = [s for s in self.ids if self.market.equity[self.ids.index(s)]]
            return self._c_targets(day, 3, equity)
        if name == "family_equal":
            merged = {}
            for original in ORIGINAL_IDS:
                weights = self.targets(original, day)
                for symbol, value in weights.items():
                    merged[symbol] = merged.get(symbol, 0.0) + value / len(ORIGINAL_IDS)
            return {s: v for s, v in merged.items() if v != 0}
        raise KeyError(name)
