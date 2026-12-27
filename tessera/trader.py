"""One agent: reads its account, holds the leverage it is told to, and never carries a position over the cut."""

import logging
import math
import time
from dataclasses import dataclass, field
from datetime import date, datetime

from .policy import Policy
from .race import DAYS, phase, step_index
from .venue import Refused, Venue

log = logging.getLogger("tessera")

SYMBOLS = ("EUR-USD.KRAKEN", "EUR-USD.MASSIVE_FX")  # one exposure, two books to fill it from
ORDER_SHARE = 0.24  # of equity; the venue refuses an opening order over 0.25
ORDERS_PER_TICK = 8
DEADBAND = 0.5  # leverage; smaller gaps are not worth their spread


@dataclass
class Plan:
    """What one agent does on one day."""

    day: date
    direction: int
    policy: Policy
    total: float  # sum of the finished days' terms
    open_equity: float
    risk_free: float


@dataclass
class Trader:
    handle: str
    venue: Venue
    tag: str  # first 8 hex characters of the commit this agent is entered with
    plan: Plan | None = None
    target: float = 0.0
    step: tuple | None = None
    equity: float = 0.0
    exposure: float = 0.0
    counter: int = field(default_factory=lambda: time.time_ns() // 1_000_000)  # a restart must not reuse a number

    def tick(self, now: datetime) -> bool:
        """One look at the account and at most one round of orders. True when orders were sent."""
        current_phase = phase(now)
        if current_phase == "closed":
            return False
        if self.venue.working_orders():
            return True  # its fills may be missing from the positions: acting now could order the same size twice
        self.equity = float(self.venue.account()["equity"])
        held = {p["symbol"]: p for p in self.venue.positions() if p["asset_class"] == "fx" and float(p["qty"])}
        if any("market_value" not in p for p in held.values()):
            log.warning("%s: a position has no mark, waiting", self.handle)
            return False
        self.exposure = sum(float(p["market_value"]) for p in held.values()) / self.equity
        if current_phase == "trade" and self.plan:
            self._retarget(now)
            wanted = self.plan.direction * self.target
        else:
            self.target, wanted = 0.0, 0.0
        return self._move(held, wanted)

    def _retarget(self, now: datetime) -> None:
        """Risk goes up only when a step begins, and comes down the moment the policy says so."""
        plan = self.plan
        growth = self.equity / plan.open_equity / (1 + plan.risk_free)
        step = step_index(now)
        level = plan.policy.leverage(DAYS.index(plan.day), step, plan.total, math.log(growth))
        fresh = self.step != (plan.day, step)
        self.step = (plan.day, step)
        self.target = level if fresh else min(self.target, level)

    def _move(self, held: dict, wanted: float) -> bool:
        gap = wanted - self.exposure
        wrong_way = self.exposure * wanted < 0
        if wanted == 0 or wrong_way:
            return self._reduce(held, 1.0) if held else False
        if abs(gap) < DEADBAND:
            return False
        if abs(wanted) < abs(self.exposure):
            return self._reduce(held, 1 - wanted / self.exposure)
        return self._add("buy" if wanted > 0 else "sell", abs(gap) * self.equity)

    def _reduce(self, held: dict, share: float) -> bool:
        for symbol, position in held.items():
            quantity = position["qty"].lstrip("-")
            if share < 1:
                quantity = f"{math.floor(float(quantity) * share)}"
                if quantity == "0":
                    continue
            self._send(symbol, "sell" if float(position["qty"]) > 0 else "buy", qty=quantity)
        return True

    def _add(self, side: str, dollars: float) -> bool:
        """Takes the books in turn: the venue accepts an order over its volume cap and cancels the rest only later."""
        sent = 0
        books = list(SYMBOLS)
        while books and dollars >= 100 and sent < ORDERS_PER_TICK:
            size = min(dollars, self.equity * ORDER_SHARE)
            try:
                self._send(books[sent % len(books)], side, notional=f"{size:.2f}")
            except Refused as refusal:
                if refusal.status != 422:
                    raise
                log.info("%s: %s refused, %s", self.handle, books[sent % len(books)], refusal.reason)
                books.pop(sent % len(books))
                continue
            dollars -= size
            sent += 1
        return sent > 0

    def _send(self, symbol: str, side: str, **size) -> None:
        self.counter += 1
        self.venue.order(
            client_order_id=f"mf1.{self.tag}.{self.counter}",
            symbol=symbol,
            asset_class="fx",
            side=side,
            type="market",
            time_in_force="gtc",
            **size,
        )
