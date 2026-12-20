"""Portfolio risk overlay: volatility target, exposure caps, drawdown halt, drift
bands and target-weight -> order conversion (F0.md §3).

Everything reads data strictly before the decision day: 60 natural-day returns
end on day-1, fx is fx[day-1], ETF sizing uses the previous session raw close
and perp sizing uses the previous day's mark. Parameters left open by the
registration draft are explicit constructor defaults and logged in decisions:
  trade_band=2% of equity, cooldown_sessions=20 NYSE sessions, buy_buffer=2%,
  reserve=portfolio.reserve (10% of K0).
Halt rule: drawdown from the phase peak >= 4% -> target weights forced to zero
(de-risk at next legal windows) and no new risk until 20 further NYSE sessions
have elapsed. After the cooldown, the phase peak resets to the equity at resume
(a further 4% drop from there re-triggers); the all-time ``peak`` is never reset
and is reported in decisions/halts. Missing volatility inputs also force a zero
target (no new risk).
"""
from __future__ import annotations

import math
import weakref

import numpy as np
import pandas as pd

from accounts import commission_fee
from market import CAT, DAYS, PX, SESSION

MAX_ASSET = 0.30
MAX_GROSS = 1.00
TARGET_VOL = 0.08
VOL_WINDOW = 60
SHRINK = 0.20
HALT_DD = 0.04
COOLDOWN_SESSIONS = 20
TRADE_BAND = 0.02
BUY_BUFFER = 0.02


_PRICE_CACHE = {}


def _price_returns(market):
    """Cached forward-filled research-price matrix and its daily simple returns."""
    key = id(market)
    entry = _PRICE_CACHE.get(key)
    if entry is not None and entry[0]() is market:
        return entry[1], entry[2], entry[3]
    frame = pd.DataFrame(market.bars[:, :, PX].astype(float), index=DAYS,
                         columns=list(market.ids)).ffill()
    ids = tuple(market.ids)
    prices = frame.to_numpy(copy=True)
    returns = frame.pct_change().to_numpy(copy=True)
    _PRICE_CACHE[key] = (weakref.ref(market), ids, prices, returns)
    return ids, prices, returns


def return_matrix(market, day, symbols, window=VOL_WINDOW):
    """Natural-day simple returns over days [day-window, day); None if incomplete."""
    if day - window - 1 < 0:
        return None
    ids, prices, returns = _price_returns(market)
    cols = [ids.index(s) for s in symbols]
    segment = prices[day - window - 1: day, cols]
    if not np.isfinite(segment).all() or (segment <= 0).any():
        return None
    out = returns[day - window: day, cols].T.copy()
    if not np.isfinite(out).all():
        return None
    return out


def forecast_volatility(market, day, weights, *, window=VOL_WINDOW, shrink=SHRINK):
    """Annualised portfolio volatility: window-day cov * 365, diagonal shrinkage.

    0.0 for an all-zero vector; None when any needed return is unavailable.
    """
    items = [(s, float(w)) for s, w in weights.items() if float(w) != 0.0]
    if not items:
        return 0.0
    symbols = [s for s, _ in items]
    vector = np.array([w for _, w in items])
    matrix = return_matrix(market, day, symbols, window)
    if matrix is None:
        return None
    cov = np.atleast_2d(np.cov(matrix, ddof=1)) * 365.0
    cov = (1.0 - shrink) * cov + shrink * np.diag(np.diag(cov))
    return float(np.sqrt(max(float(vector @ cov @ vector), 0.0)))


def cap_weights(weights, volatility, *, max_asset=MAX_ASSET, max_gross=MAX_GROSS,
                target_vol=TARGET_VOL):
    """Clip |w|<=30%, scale gross to <=100%, then scale to target vol if above."""
    w = pd.Series(weights, dtype=float).clip(-max_asset, max_asset)
    gross = float(w.abs().sum())
    if gross > max_gross:
        w = w * (max_gross / gross)
    if gross == 0.0:
        return w
    if volatility is None:
        return w * 0.0
    if volatility > target_vol:
        w = w * (target_vol / volatility)
    return w


class RiskOverlay:
    def __init__(self, market, capital, *, max_asset=MAX_ASSET, max_gross=MAX_GROSS,
                 target_vol=TARGET_VOL, halt_dd=HALT_DD, cooldown_sessions=COOLDOWN_SESSIONS,
                 trade_band=TRADE_BAND, buy_buffer=BUY_BUFFER, reserve=None,
                 shrink=SHRINK, vol_window=VOL_WINDOW):
        if capital <= 0:
            raise ValueError("capital must be positive")
        self.market = market
        self.peak = float(capital)
        self.phase_peak = float(capital)
        self.halted = False
        self.halt_until = None
        self.max_asset = float(max_asset)
        self.max_gross = float(max_gross)
        self.target_vol = float(target_vol)
        self.halt_dd = float(halt_dd)
        self.cooldown_sessions = int(cooldown_sessions)
        self.trade_band = float(trade_band)
        self.buy_buffer = float(buy_buffer)
        self.reserve = reserve
        self.shrink = float(shrink)
        self.vol_window = int(vol_window)
        self.last_dd = 0.0
        self.decisions = []
        self.halts = []
        self._session_prefix = np.cumsum(market.calendar[:, SESSION].astype(np.int64))

    # ----- equity clock and halt state ---------------------------------------
    def _sessions(self, day):
        return int(self._session_prefix[day])

    def _trigger(self, day, equity):
        if self.halted:
            return
        self.halted = True
        self.halt_until = self._sessions(day) + self.cooldown_sessions
        self.halts.append(dict(day=int(day), equity=float(equity), peak=self.peak,
                               phase_peak=self.phase_peak,
                               dd=float(1.0 - equity / self.peak),
                               phase_dd=float(1.0 - equity / self.phase_peak),
                               until_session=self.halt_until))

    def observe(self, day, equity):
        """Call after each UTC day's close with total USD equity."""
        equity = float(equity)
        if not np.isfinite(equity):
            raise ValueError("non-finite equity observation")
        if equity > self.peak:
            self.peak = equity
        if equity > self.phase_peak:
            self.phase_peak = equity
        self.last_dd = float(1.0 - equity / self.peak)
        phase_dd = float(1.0 - equity / self.phase_peak)
        if not self.halted and phase_dd >= self.halt_dd:
            self._trigger(day, equity)

    # ----- weight limits ------------------------------------------------------
    def _limit_weights(self, day, raw, total, perp_equity_usd):
        w = {}
        for symbol, value in raw.items():
            if value == 0.0:
                continue
            capped = min(self.max_asset, max(-self.max_asset, value))
            if capped != 0.0:
                w[symbol] = capped
        gross = sum(abs(v) for v in w.values())
        if gross > self.max_gross:
            scale = self.max_gross / gross
            w = {s: v * scale for s, v in w.items()}
        kinds = self.market.kind
        ids = self.market.ids
        perp_symbols = [s for s in w if kinds[ids.index(s)] != 0]
        if perp_symbols:
            perp_gross = sum(abs(w[s]) for s in perp_symbols) * total
            if perp_equity_usd <= 0:
                for s in perp_symbols:
                    w.pop(s)
            elif perp_gross > perp_equity_usd:
                scale = perp_equity_usd / perp_gross
                for s in perp_symbols:
                    w[s] *= scale
        if not w or sum(abs(v) for v in w.values()) == 0:
            return {}, None
        forecast = forecast_volatility(self.market, day, w, window=self.vol_window,
                                       shrink=self.shrink)
        if forecast is None:
            return {}, None
        if forecast > self.target_vol:
            scale = self.target_vol / forecast
            w = {s: v * scale for s, v in w.items()}
        return w, forecast

    # ----- decisions ----------------------------------------------------------
    def orders(self, day, portfolio, target_weights):
        """Return (etf_orders, perp_orders) from desired weights, after all limits."""
        market = self.market
        if day <= 0:
            raise ValueError("risk decisions need a previous UTC day")
        fx_prev = float(market.fx[day - 1])
        if not np.isfinite(fx_prev) or fx_prev <= 0:
            raise ValueError("fx missing before decision")
        etf_equity = float(portfolio.etf.equity())
        perp_equity_usd = float(portfolio.perp.equity_usdt()) * fx_prev
        total = etf_equity + perp_equity_usd

        if self.halted and self._sessions(day) >= self.halt_until:
            self.halted = False
            self.halt_until = None
            # Fresh drawdown reference on re-entry; the all-time peak is kept.
            self.phase_peak = float(total)

        raw = {}
        ids = market.ids
        kinds = market.kind
        for key in target_weights:
            value = float(target_weights[key])
            if key in ids and np.isfinite(value):
                if kinds[ids.index(key)] == 0 and value < 0:
                    value = 0.0  # ETFs long only
                raw[key] = value
        dd_before = 1.0 - total / self.peak if self.peak > 0 else 0.0
        if total > self.peak:
            self.peak = float(total)
        if total > self.phase_peak:
            self.phase_peak = float(total)
        phase_dd = 1.0 - total / self.phase_peak if self.phase_peak > 0 else 0.0
        if not self.halted and phase_dd >= self.halt_dd:
            self._trigger(day, total)
        halted = self.halted
        forecast = None
        if halted or total <= 0:
            final_dict = {}
        else:
            final_dict, forecast = self._limit_weights(day, raw, total, perp_equity_usd)

        # Drift / breach check on positions marked at the last known prices.
        etf_marks = np.where(np.isfinite(portfolio.etf.last_price),
                             portfolio.etf.last_price, 0.0)
        etf_values = portfolio.etf.shares * etf_marks
        perp_marks = np.asarray(portfolio.perp.mark, dtype=float)
        perp_values = (np.abs(portfolio.perp.qty)
                       * np.where(np.isfinite(perp_marks), perp_marks, 0.0) * fx_prev)
        cur_gross = float(np.sum(np.abs(etf_values)) + np.sum(perp_values))
        cur_single = max([abs(v) / total for v in etf_values]
                         + [abs(v) / total for v in perp_values] + [0.0])
        breach = (cur_gross > self.max_gross * total + 1e-9
                  or cur_single > self.max_asset + 1e-9
                  or float(np.sum(perp_values)) > perp_equity_usd + 1e-9)
        force = bool(breach or halted or phase_dd >= self.halt_dd)
        band = self.trade_band * total

        etf_sells, etf_buys = [], []
        for j, symbol in enumerate(portfolio.etf.symbols):
            target_w = float(final_dict.get(symbol, 0.0))
            shares = int(portfolio.etf.shares[j])
            price = float(portfolio.etf.last_price[j])
            if target_w <= 0.0:
                if shares > 0:
                    etf_sells.append((symbol, "sell", shares))
                continue
            if not np.isfinite(price) or price <= 0:
                continue
            desired = int(math.floor(target_w * total / price + 1e-9))
            delta = desired - shares
            if delta == 0:
                continue
            if not force and shares > 0 and abs(delta) * price <= band:
                continue
            if delta < 0:
                etf_sells.append((symbol, "sell", -delta))
            else:
                etf_buys.append([symbol, delta, price])

        reserve = (self.reserve if self.reserve is not None
                   else float(getattr(portfolio, "reserve", 0.0)))
        available = max(0.0, float(portfolio.etf.cash) - reserve)
        if etf_buys:
            budget = available / (1.0 + self.buy_buffer)
            calendar = market.calendar[day]

            def unit_cost(qty, price):
                value = qty * price
                return value + commission_fee(qty, value) + qty * float(calendar[CAT])

            def total_cost(rows):
                return sum(unit_cost(q, p) for _, q, p in rows)

            cost = total_cost(etf_buys)
            if cost > budget and cost > 0:
                scale = budget / cost
                for row in etf_buys:
                    row[1] = int(math.floor(row[1] * scale + 1e-9))
            etf_buys = [row for row in etf_buys if row[1] > 0]
            while etf_buys and total_cost(etf_buys) > budget + 1e-9:
                k = max(range(len(etf_buys)), key=lambda t: etf_buys[t][1] * etf_buys[t][2])
                etf_buys[k][1] -= 1
                etf_buys = [row for row in etf_buys if row[1] > 0]

        perp_reduce, perp_add = [], []
        lot = float(portfolio.perp.lot)
        marks = portfolio.perp.mark
        for p, symbol in enumerate(portfolio.perp.symbols):
            target_w = float(final_dict.get(symbol, 0.0))
            qty = float(portfolio.perp.qty[p])
            mark = float(marks[p])
            if not np.isfinite(mark) or mark <= 0:
                continue
            if target_w == 0.0:
                if qty != 0.0:
                    perp_reduce.append((symbol, "sell" if qty > 0 else "buy",
                                        round(abs(qty), 10)))
                continue
            usdt_notional = target_w * total / fx_prev
            lots = math.floor(abs(usdt_notional) / (mark * lot) + 1e-9)
            desired = math.copysign(lots * lot, target_w)
            delta = round(desired - qty, 10)
            if abs(delta) < lot * 0.5:
                continue
            move_usd = abs(delta) * mark * fx_prev
            if not force and qty != 0.0 and move_usd <= band:
                continue
            side = "buy" if delta > 0 else "sell"
            reducing = qty != 0 and ((qty > 0) != (delta > 0))
            (perp_reduce if reducing else perp_add).append((symbol, side, abs(delta)))

        etf_orders = list(etf_sells) + [(s, "buy", q) for s, q, _ in etf_buys]
        perp_orders = perp_reduce + perp_add
        self.decisions.append(dict(
            day=int(day), equity=float(total), etf_equity=etf_equity,
            perp_equity_usd=perp_equity_usd, dd=float(dd_before), halted=bool(halted),
            breach=bool(breach), forecast_vol=forecast, weights_in=dict(raw),
            weights_final=final_dict, etf_orders=list(etf_orders), perp_orders=list(perp_orders)))
        return etf_orders, perp_orders
