"""Two-subaccount replay orchestration: ETF cash account (USD) + perp account (USDT).

Capital split follows F0.md §3: initial K0 = 10,000 USD; 80% in the ETF cash
account, 20% in the perp account converted to USDT at the prior day's fx close
minus ``fx_cost_bp``; 10% of total equity is the ETF account's initial cash
reserve (informational here; the risk layer caps ETF spending). No transfers
between sub-accounts, no borrowing across them, no interest on cash.

Daily lifecycle over UTC-day rows (all natural days kept):
    portfolio.begin_day(day)    # ETF settlements/dividends/splits + perp 00:00 funding
    portfolio.submit(day, ...)  # ETF orders at session open, perp orders at 00:15-00:30
    portfolio.end_day(day)      # marks, perp 08:00/16:00 funding, USD total equity
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from accounts import EtfAccount, PerpAccount
from market import CLOSE, DAYS

K0 = 10_000.0
ETF_WEIGHT = 0.80
PERP_WEIGHT = 0.20
ETF_RESERVE = 0.10


@dataclass
class ReplayResult:
    equity: pd.Series
    capital: float
    start: int
    portfolio: object
    fills: list = field(default_factory=list)

    def equity_with_initial(self):
        """Daily equity with the prior day's end at initial capital (base for returns)."""
        prior = pd.Series([self.capital], index=[DAYS[self.start - 1]], dtype=float)
        return pd.concat([prior, self.equity])


class Portfolio:
    def __init__(self, market, capital=K0, *, etf_weight=ETF_WEIGHT, perp_weight=PERP_WEIGHT,
                 reserve=ETF_RESERVE, fx_cost_bp=0.0, start_row=0, etf_kwargs=None,
                 perp_kwargs=None):
        if capital <= 0 or not np.isclose(etf_weight + perp_weight, 1.0):
            raise ValueError("portfolio split must sum to one with positive capital")
        if start_row <= 0 or fx_cost_bp < 0:
            raise ValueError("portfolio needs a prior day for the initial fx conversion")
        self.market = market
        self.capital = float(capital)
        self.reserve = float(capital * reserve)
        self.etf = EtfAccount(market, capital * etf_weight, **(etf_kwargs or {}))
        fx0 = float(market.fx[start_row - 1])
        if not np.isfinite(fx0) or fx0 <= 0:
            raise ValueError("initial fx rate missing")
        self.initial_fx = fx0
        usdt = capital * perp_weight * (1.0 - fx_cost_bp / 1e4) / fx0
        self.perp = PerpAccount(market, usdt, **(perp_kwargs or {}))
        # Seed known closing marks from rows strictly before the start day so the
        # first decision can size ETF orders and value the books.
        for j, i in enumerate(self.etf.etf):
            closes = market.bars[:start_row, i, CLOSE]
            valid = np.flatnonzero(np.isfinite(closes) & (closes > 0))
            if valid.size:
                self.etf.last_price[j] = float(closes[valid[-1]])
        prior_mark = market.marks[start_row - 1, 95, :]
        if np.isfinite(prior_mark).all():
            self.perp.mark = prior_mark.astype(float).copy()

    def begin_day(self, day):
        self.etf.begin_day(day)
        self.perp.begin_day(day)

    def submit(self, day, etf_orders=(), perp_orders=()):
        """Submit (asset, side, quantity) orders through each account's own matching."""
        records = []
        for asset, side, quantity in etf_orders:
            records.append(dict(book="etf", **self.etf.fill(day, asset, side, quantity)))
        for asset, side, quantity in perp_orders:
            records.append(dict(book="perp", **self.perp.fill(day, asset, side, quantity)))
        return records

    def close_all(self, day, etf_orders=True):
        """Flatten both books through normal matching (used for end-of-period costs)."""
        orders = []
        if etf_orders:
            for symbol, shares in zip(self.etf.symbols, self.etf.shares):
                if shares > 0:
                    orders.append((symbol, "sell", int(shares)))
        perp_orders = []
        for p, symbol in enumerate(self.perp.symbols):
            qty = float(self.perp.qty[p])
            if qty > 0:
                perp_orders.append((symbol, "sell", qty))
            elif qty < 0:
                perp_orders.append((symbol, "buy", -qty))
        return self.submit(day, orders, perp_orders)

    def end_day(self, day):
        etf_equity = self.etf.end_day(day)
        perp_equity = self.perp.end_day(day)
        return etf_equity + perp_equity

    def statement(self, day):
        return dict(day=int(day), etf=self.etf.statement(),
                    perp=self.perp.statement(),
                    perp_fx=float(self.market.fx[day]),
                    equity=self.etf.equity() + self.perp.equity_usdt()
                    * float(self.market.fx[day]))


def run(market, start, stop, planner=None, *, capital=K0, etf_weight=ETF_WEIGHT,
        perp_weight=PERP_WEIGHT, reserve=ETF_RESERVE, fx_cost_bp=0.0, etf_kwargs=None,
        perp_kwargs=None, after_close=None, observer=None):
    """Run UTC-day rows ``[start, stop)``. ``planner(day, portfolio)`` returns
    ``(etf_orders, perp_orders)`` or None; orders are submitted every day.
    ``after_close(day, equity)`` runs after each day's close (e.g. risk observe);
    ``observer(day, portfolio)`` receives the marked portfolio for attribution."""
    if not (0 < start <= stop <= len(DAYS)):
        raise ValueError("invalid day range")
    portfolio = Portfolio(market, capital, etf_weight=etf_weight, perp_weight=perp_weight,
                          reserve=reserve, fx_cost_bp=fx_cost_bp, start_row=start,
                          etf_kwargs=etf_kwargs, perp_kwargs=perp_kwargs)
    equity = np.empty(stop - start)
    fills = []
    for k, day in enumerate(range(start, stop)):
        portfolio.begin_day(day)
        if planner is not None:
            proposal = planner(day, portfolio)
            if proposal is not None:
                etf_orders, perp_orders = proposal
                fills.extend(portfolio.submit(day, etf_orders, perp_orders))
        equity[k] = portfolio.end_day(day)
        if after_close is not None:
            after_close(day, float(equity[k]))
        if observer is not None:
            observer(day, portfolio)
    index = pd.DatetimeIndex(DAYS[start:stop])
    return ReplayResult(pd.Series(equity, index=index), float(capital), start, portfolio, fills)
