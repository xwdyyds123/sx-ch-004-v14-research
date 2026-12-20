"""ETF cash-account ledger and session-open execution against Market.

Rules follow F0.md §3 and 美国市场规则依据.md:
- Cash account, whole shares, long only, no margin, no lending, no interest.
- Orders decided before the session execute at that session's regular open.
  Price moves adversely (buy up, sell down) and rounds to the $0.01 tick;
  quantity is floored to whole shares and capped at the pre-committed
  participation share of the session volume.
- Buy: value + commission + CAT leave settled cash immediately.
- Sell: shares leave immediately; net proceeds (value - commission - SEC 31 -
  FINRA TAF - CAT) are a receivable released on the settlement day in
  ``calendar[:, SETTLE]``.
- Ex-date: splits rescale shares; distributions create a receivable on shares
  held before the ex-date, paid net of ``withhold`` on ex-date + PAY days.
  ``PAY`` is archived only for SPY/XLE; other assets need an explicit
  ``default_pay_lag`` (unresolved evidence gap, see 数据组装.md).
- Valuation: USD; settled cash + sale receivables + distribution receivables +
  shares x last valid raw close (carried across non-sessions).

Day lifecycle (caller, in UTC-day row order):
    account.begin_day(day)      # release settlements/payments, corporate actions
    account.fill(day, ...)       # zero or more session-open orders
    account.end_day(day)         # mark to close and return equity
"""
from __future__ import annotations

import math

import numpy as np

from market import (BTC_MIN, BTC_TICK, CAT, CLOSE, DIV, ETH_MIN, ETH_MM, OK, OPEN, PAY, SEC,
                    SESSION, SETTLE, SPLIT, TAF, TAF_CAP, VOLUME)

TICK = 0.01
PERP_LOT = 0.001
ETH_TICK = 0.01


def tick_price(price, side):
    """Adverse $0.01 tick for NMS prices >= $1: buy rounds up, sell rounds down."""
    if side not in ("buy", "sell"):
        raise ValueError(side)
    if not np.isfinite(price) or price < 1.0:
        raise ValueError("tick model requires a finite price >= 1 USD")
    cents = price / TICK
    if side == "buy":
        return math.ceil(cents - 1e-9) / 100
    return math.floor(cents + 1e-9) / 100


def commission_fee(qty, value, double_friction=False):
    """IBKR Pro Fixed style: min(cap * value, max(minimum, per_share * qty))."""
    per_share, minimum, cap = (0.01, 2.0, 0.02) if double_friction else (0.005, 1.0, 0.01)
    return min(cap * value, max(minimum, per_share * qty))


class EtfAccount:
    def __init__(self, market, cash, *, withhold=0.0, slippage_bp=0.0,
                 double_friction=False, participation=0.01, default_pay_lag=None):
        if not cash > 0:
            raise ValueError("initial cash must be positive")
        if not (0 <= withhold < 1) or slippage_bp < 0 or not (0 < participation <= 1):
            raise ValueError("invalid cost or participation parameter")
        self.market = market
        self.etf = [i for i, kind in enumerate(market.kind) if kind == 0]
        self.symbols = [market.ids[i] for i in self.etf]
        self.cash0 = float(cash)
        self.cash = float(cash)
        self.shares = np.zeros(len(self.etf), dtype=np.int64)
        self.cost = np.zeros(len(self.etf))
        self.receivable = {}
        self.dividend_receivable = {}
        self.last_price = np.full(len(self.etf), np.nan)
        self.withhold = float(withhold)
        self.slippage_bp = float(slippage_bp)
        self.double_friction = bool(double_friction)
        self.participation = float(participation)
        self.default_pay_lag = default_pay_lag
        self.orders = []
        self.events = []
        self.fees = dict(commission=0.0, sec=0.0, taf=0.0, cat=0.0)
        self.realized = 0.0
        self.dividends_net = 0.0

    # ----- ledger -------------------------------------------------------------
    def _event(self, day, kind, amount=0.0, asset="", shares=0, note=""):
        self.events.append(dict(day=int(day), kind=kind, asset=asset, shares=int(shares),
                                amount=float(amount), note=note))

    def _release(self, day, book, kind):
        for row in sorted(r for r in book if r <= day):
            amount = book.pop(row)
            if amount:
                self.cash += amount
                self._event(day, kind, amount=amount, note=f"due_row={row}")

    # ----- day lifecycle ------------------------------------------------------
    def begin_day(self, day):
        """Release settled cash and distributions, then apply ex-date actions."""
        self._release(day, self.receivable, "settle_sale")
        self._release(day, self.dividend_receivable, "dividend_payment")
        bars = self.market.bars[day]
        for j, i in enumerate(self.etf):
            if bars[i, OK] != 1:
                continue
            ratio = bars[i, SPLIT]
            if np.isfinite(ratio) and ratio != 1.0 and self.shares[j]:
                exact = self.shares[j] * ratio
                if abs(exact - round(exact)) > 1e-9:
                    raise ValueError(f"{self.symbols[j]} split gives fractional shares")
                new = int(round(exact))
                self._event(day, "split", shares=new - int(self.shares[j]),
                            asset=self.symbols[j], note=f"ratio={ratio:g}")
                self.shares[j] = new
            div = bars[i, DIV]
            if np.isfinite(div) and div > 0 and self.shares[j]:
                gross = int(self.shares[j]) * float(div)
                net = gross * (1.0 - self.withhold)
                lag = bars[i, PAY]
                if not np.isfinite(lag):
                    if self.default_pay_lag is None:
                        raise ValueError(f"{self.symbols[j]} payable date unarchived; "
                                         "set default_pay_lag explicitly")
                    lag = self.default_pay_lag
                pay_row = int(day) + int(round(float(lag)))
                self.dividend_receivable[pay_row] = self.dividend_receivable.get(pay_row, 0.0) + net
                self.dividends_net += net
                self._event(day, "dividend_accrual", amount=net, asset=self.symbols[j],
                            shares=int(self.shares[j]),
                            note=f"gross={gross:g};tax={gross - net:g};pay_row={pay_row}")

    def fill(self, day, asset, side, quantity):
        """Submit one whole-share order for the session open of ``day``."""
        if side not in ("buy", "sell"):
            raise ValueError(side)
        if asset not in self.symbols:
            raise ValueError(f"{asset} is not an ETF in this account")
        if int(quantity) != quantity or quantity <= 0:
            raise ValueError("quantity must be a positive whole number of shares")
        j = self.symbols.index(asset)
        i = self.etf[j]
        record = dict(day=int(day), asset=asset, side=side, requested=int(quantity),
                      status="rejected", reason="", filled=0, price=0.0, value=0.0,
                      commission=0.0, sec=0.0, taf=0.0, cat=0.0)
        calendar = self.market.calendar[day]
        bar = self.market.bars[day, i]
        if calendar[SESSION] != 1 or bar[OK] != 1:
            record["reason"] = "no_session_or_bar"
            return self._order(record)
        volume, open_price = float(bar[VOLUME]), float(bar[OPEN])
        if not (np.isfinite(volume) and volume > 0 and np.isfinite(open_price) and open_price > 0):
            record["reason"] = "no_liquidity"
            return self._order(record)
        capacity = int(math.floor(self.participation * volume))
        qty = min(int(quantity), capacity)
        if side == "sell":
            qty = min(qty, int(self.shares[j]))
        if qty <= 0:
            record["reason"] = "participation_cap" if capacity <= 0 else "no_position"
            return self._order(record)

        slip = self.slippage_bp / 1e4
        raw = open_price * (1 + slip if side == "buy" else 1 - slip)
        price = tick_price(raw, side)
        value = qty * price
        commission = commission_fee(qty, value, self.double_friction)
        sec = value * float(calendar[SEC]) if side == "sell" else 0.0
        taf = min(qty * float(calendar[TAF]), float(calendar[TAF_CAP])) if side == "sell" else 0.0
        cat = qty * float(calendar[CAT])
        if side == "buy":
            total = value + commission + cat
            if total > self.cash + 1e-9:
                record["reason"] = "insufficient_cash"
                return self._order(record)
            self.cash -= total
            self.shares[j] += qty
            self.cost[j] += total
            self._event(day, "buy", amount=-total, asset=asset, shares=qty,
                        note=f"price={price};value={value};commission={commission};cat={cat}")
        else:
            proceeds = value - commission - sec - taf - cat
            average_cost = self.cost[j] / self.shares[j]
            self.realized += proceeds - average_cost * qty
            self.cost[j] -= average_cost * qty
            self.shares[j] -= qty
            settle_row = int(round(float(calendar[SETTLE])))
            self.receivable[settle_row] = self.receivable.get(settle_row, 0.0) + proceeds
            self._event(day, "sell", amount=proceeds, asset=asset, shares=-qty,
                        note=f"price={price};value={value};commission={commission};"
                             f"sec={sec};taf={taf};cat={cat};settle_row={settle_row}")
        self.fees["commission"] += commission
        self.fees["sec"] += sec
        self.fees["taf"] += taf
        self.fees["cat"] += cat
        record.update(status="filled" if qty == int(quantity) else "partial",
                      reason="" if qty == int(quantity) else "capped",
                      filled=qty, price=price, value=value, commission=commission, sec=sec,
                      taf=taf, cat=cat)
        return self._order(record)

    def _order(self, record):
        self.orders.append(record)
        return record

    def end_day(self, day):
        """Mark holdings to the session close (carried when closed) and value."""
        bars = self.market.bars[day]
        for j, i in enumerate(self.etf):
            if bars[i, OK] == 1 and np.isfinite(bars[i, CLOSE]) and bars[i, CLOSE] > 0:
                self.last_price[j] = float(bars[i, CLOSE])
        if (self.shares > 0).any() and not np.isfinite(self.last_price[self.shares > 0]).all():
            raise ValueError("valuation price missing for a held asset")
        return self.equity()

    def equity(self):
        holdings = float(np.sum(self.shares * np.where(np.isfinite(self.last_price),
                                                       self.last_price, 0.0)))
        sale_due = float(sum(self.receivable.values()))
        div_due = float(sum(self.dividend_receivable.values()))
        return self.cash + sale_due + div_due + holdings

    def statement(self):
        holdings = float(np.sum(self.shares * np.where(np.isfinite(self.last_price),
                                                       self.last_price, 0.0)))
        return dict(cash=self.cash, sale_receivable=float(sum(self.receivable.values())),
                    dividend_receivable=float(sum(self.dividend_receivable.values())),
                    holdings=holdings, equity=self.equity(),
                    fees=dict(self.fees), realized=self.realized, dividends_net=self.dividends_net)


def perp_tick(price, tick, side):
    """Adverse tick rounding for a linear perpetual: buy up, sell down."""
    if side not in ("buy", "sell"):
        raise ValueError(side)
    if not np.isfinite(price) or price <= 0 or not tick > 0:
        raise ValueError("invalid price or tick")
    units = price / tick
    rounded = math.ceil(units - 1e-9) if side == "buy" else math.floor(units + 1e-9)
    if rounded <= 0:
        raise ValueError("price rounds to zero ticks")
    return round(rounded * tick, 10)


class PerpAccount:
    """USDT-margined linear perpetual sub-account (BTCUSDT, ETHUSDT).

    Day lifecycle (UTC-day row order, decisions at 00:15 UTC):
        begin_day(day)   # 00:00 UTC funding on the position carried in
        fill(day, ...)   # orders fill at the close of the first complete 15m
                         # window after the decision (00:15-00:30, slot 1)
        end_day(day)     # 08:00 and 16:00 UTC funding, mark to slot 95 close

    Cash is in USDT; USD valuation multiplies by that day's fx close. Fees are
    charged per side on filled notional, slippage is applied before tick
    rounding, and absolute position notional may not exceed sub-account equity.
    """

    def __init__(self, market, cash, *, fee_bp=5.0, slippage_bp=0.0, double_friction=False,
                 participation=0.01, lot=PERP_LOT, btc_maintenance=0.004,
                 stress_funding=False):
        if not cash > 0:
            raise ValueError("initial cash must be positive")
        if fee_bp < 0 or slippage_bp < 0 or not (0 < participation <= 1) or lot <= 0:
            raise ValueError("invalid perp cost or participation parameter")
        self.market = market
        self.perp_ids = [i for i, kind in enumerate(market.kind) if kind != 0]
        self.symbols = [market.ids[i] for i in self.perp_ids]
        if self.symbols != ["BTCUSDT", "ETHUSDT"]:
            raise ValueError("perp column order must be BTCUSDT, ETHUSDT")
        self.cash = float(cash)
        self.cash0 = float(cash)
        self.qty = np.zeros(len(self.symbols))
        self.avg = np.zeros(len(self.symbols))
        self.mark = np.full(len(self.symbols), np.nan)
        self.fee_bp = float(fee_bp)
        self.slippage_bp = float(slippage_bp)
        self.double_friction = bool(double_friction)
        self.participation = float(participation)
        self.lot = float(lot)
        self.btc_maintenance = float(btc_maintenance)
        self.stress_funding = bool(stress_funding)
        self.realized = 0.0
        self.fees = 0.0
        self.funding = 0.0
        self.orders = []
        self.events = []

    def _p(self, asset):
        if asset not in self.symbols:
            raise ValueError(f"{asset} is not a perpetual in this account")
        return self.symbols.index(asset)

    def _event(self, day, kind, asset="", amount=0.0, note=""):
        self.events.append(dict(day=int(day), kind=kind, asset=asset, amount=float(amount),
                                note=note))

    def _funding(self, day, slot, p):
        rate = self.market.funding[day, slot, p]
        if self.qty[p] == 0 or not np.isfinite(rate):
            return
        if slot == 0:
            mark_before = self.market.marks[day - 1, 95, p]
        else:
            mark_before = self.market.marks[day, slot - 1, p]
        payment = float(self.qty[p] * mark_before * rate)
        if self.stress_funding:
            payment = payment * 2.0 if payment > 0 else payment * 0.5
        self.cash -= payment
        self.funding += payment
        self._event(day, "funding", asset=self.symbols[p], amount=payment,
                    note=f"slot={slot};rate={rate:.10f};mark={mark_before}")

    def begin_day(self, day):
        if day <= 0:
            raise ValueError("perpetual rows need a previous UTC day")
        self.mark = self.market.marks[day - 1, 95, :].copy()
        if not np.isfinite(self.mark).all() or (self.mark <= 0).any():
            raise ValueError("previous day mark price missing")
        for p in range(len(self.symbols)):
            self._funding(day, 0, p)

    def fill(self, day, asset, side, quantity):
        if side not in ("buy", "sell"):
            raise ValueError(side)
        if not np.isfinite(quantity) or quantity <= 0:
            raise ValueError("quantity must be positive")
        p = self._p(asset)
        record = dict(day=int(day), asset=asset, side=side, requested=float(quantity),
                      status="rejected", reason="", filled=0.0, price=0.0, value=0.0,
                      fee=0.0, realized=0.0)
        slot_volume = float(self.market.volumes[day, 1, p])
        if not np.isfinite(slot_volume) or slot_volume <= 0:
            record["reason"] = "no_liquidity"
            return self._order(record)
        wanted = int(math.floor(quantity / self.lot + 1e-9))
        capacity = int(math.floor(self.participation * slot_volume / self.lot + 1e-9))
        lots = min(wanted, capacity)
        if lots <= 0:
            record["reason"] = "below_lot" if wanted <= 0 else "participation_cap"
            return self._order(record)
        filled = round(lots * self.lot, 10)
        multiplier = 2.0 if self.double_friction else 1.0
        slip = self.slippage_bp / 1e4 * multiplier
        raw = float(self.market.trades[day, 1, p]) * (1 + slip if side == "buy" else 1 - slip)
        tick = float(self.market.calendar[day, BTC_TICK]) if asset == "BTCUSDT" else ETH_TICK
        price = perp_tick(raw, tick, side)
        notional = filled * price
        minimum = float(self.market.calendar[day, BTC_MIN]) if asset == "BTCUSDT" else float(
            self.market.calendar[day, ETH_MIN])
        if notional < minimum - 1e-9:
            record["reason"] = "below_min_notional"
            return self._order(record)
        old = float(self.qty[p])
        delta = filled if side == "buy" else -filled
        new = old + delta
        if abs(new) * price > self.equity_usdt() + 1e-9:
            record["reason"] = "notional_cap"
            return self._order(record)
        fee = notional * self.fee_bp / 1e4 * multiplier
        realized = 0.0
        if old == 0.0:
            new_avg = price
        elif (old > 0) == (delta > 0):
            new_avg = (abs(old) * self.avg[p] + abs(delta) * price) / (abs(old) + abs(delta))
        else:
            closing = min(abs(delta), abs(old))
            realized = closing * (price - self.avg[p]) * (1.0 if old > 0 else -1.0)
            if abs(new) < self.lot * 0.5:
                new, new_avg = 0.0, 0.0
            elif (new > 0) == (old > 0):
                new_avg = self.avg[p]
            else:
                new_avg = price
        self.cash += realized - fee
        self.realized += realized
        self.fees += fee
        self.qty[p] = new
        self.avg[p] = new_avg
        capped = lots < wanted or filled < quantity - 1e-12
        reason = ""
        if lots < wanted:
            reason = "participation_cap"
        elif filled < quantity - 1e-12:
            reason = "lot_rounded"
        record.update(status="partial" if capped else "filled", reason=reason, filled=filled,
                      price=price, value=notional, fee=fee, realized=realized)
        self._event(day, "trade", asset=asset, amount=realized - fee,
                    note=f"side={side};qty={filled};price={price};notional={notional};"
                         f"fee={fee};realized={realized}")
        return self._order(record)

    def _order(self, record):
        self.orders.append(record)
        return record

    def end_day(self, day):
        for p in range(len(self.symbols)):
            self._funding(day, 32, p)
            self._funding(day, 64, p)
        last = self.market.marks[day, 95, :]
        if not np.isfinite(last).all() or (last <= 0).any():
            raise ValueError("mark price missing at day end")
        self.mark = last.astype(float).copy()
        fx = float(self.market.fx[day])
        if not np.isfinite(fx):
            raise ValueError("USD fx missing for valuation")
        return self.equity_usdt() * fx

    def equity_usdt(self):
        return float(self.cash + np.sum(self.qty * (self.mark - self.avg)))

    def gross_notional(self, day=None):
        mark = self.mark if day is None else self.market.marks[day, 95, :]
        return float(np.sum(np.abs(self.qty) * mark))

    def maintenance(self, day):
        last = self.market.marks[day, 95, :]
        rates = np.array([self.btc_maintenance if s == "BTCUSDT"
                          else float(self.market.calendar[day, ETH_MM]) for s in self.symbols])
        return float(np.sum(np.abs(self.qty) * last * rates))

    def margin_ok(self, day):
        return self.equity_usdt() > self.maintenance(day)

    def statement(self):
        return dict(cash=self.cash, unrealized=float(np.sum(self.qty * (self.mark - self.avg))),
                    realized=self.realized, fees=self.fees, funding=self.funding,
                    equity_usdt=self.equity_usdt(), qty=self.qty.copy(), avg=self.avg.copy())
