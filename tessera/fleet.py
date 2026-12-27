"""All agents together: who goes which way today, and the loop that runs them.

The rules let an entrant run several agents and enter one. Directions carry no forecast, so agents are paired:
sorted by standing, they take + - - + + - - +, and whichever way the dollar goes a well-placed agent gains.
"""

import hashlib
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

from . import field
from .policy import chance_to_win, solve
from .race import CLOSES, DAYS, OPENS, penalty, phase, trading_day
from .trader import Plan, Trader
from .venue import Refused, Venue

log = logging.getLogger("tessera")

MAX_LEVERAGE = 19.0  # opening margin is 5%, so 20x is the limit; liquidation starts at 2%, a 3.3% move away
COST = 0.6e-4  # one way: 0.2 bp commission plus half the spread and depth walked
RISK_FREE = 0.0428 / 365
HOLIDAY_VOL = 0.85  # late December against an ordinary month
TICK_SECONDS = 10
KRAKEN = "https://api.kraken.com/0/public/OHLC?pair=EURUSD&interval=1440"


def directions(totals: list[float], day: date) -> list[int]:
    """+1 or -1 for each agent. Depends only on the day and the standings, so a restart gives the same answer."""
    first = 1 if hashlib.sha256(f"tessera {day}".encode()).digest()[0] & 1 else -1
    signs = [0] * len(totals)
    for place, agent in enumerate(sorted(range(len(totals)), key=lambda i: (totals[i], i))):
        signs[agent] = first if place % 4 in (0, 3) else -first
    return signs


def recent_volatility() -> float:
    """Daily volatility of EUR/USD over the last 40 weekdays."""
    with urlopen(Request(KRAKEN, headers={"User-Agent": "tessera-fx"}), timeout=30) as response:
        bars = next(iter(json.load(response)["result"].values()))
    closes = [float(bar[4]) for bar in bars if datetime.fromtimestamp(bar[0], timezone.utc).weekday() < 5]
    return float(np.std(np.diff(np.log(closes[-41:]))))


def day_policies(totals: list[float], day: date, rival_totals: np.ndarray, volatility: float) -> list:
    """One policy per agent. On the last day all but the leader play only for what the leader has not secured."""
    index = DAYS.index(day)
    vol = volatility * (HOLIDAY_VOL if day.month == 12 else 1)
    main = solve(chance_to_win(rival_totals), index, vol, COST, MAX_LEVERAGE)
    if index < len(DAYS) - 1 or len(totals) == 1:
        return [main] * len(totals)
    leader = min(range(len(totals)), key=lambda i: (totals[i], i))
    secured = totals[leader] + penalty(1 / (1 + RISK_FREE))
    rest = solve(chance_to_win(rival_totals, secured), index, vol, COST, MAX_LEVERAGE)
    return [main if i == leader else rest for i in range(len(totals))]


class Fleet:
    def __init__(self, traders: list[Trader], journal: Path, owner: str = ""):
        self.traders = traders
        self.journal = journal
        self.owner = owner
        self.opens = json.loads(journal.read_text()) if journal.exists() else {}
        self.planned: date | None = None
        self.pool = ThreadPoolExecutor(max(len(traders), 1))

    def total(self, handle: str, day: date) -> float:
        """Sum of the terms of the race days before `day`, from the equity each day opened with."""
        opens, total = self.opens[handle], 0.0
        for today, following in zip(DAYS, DAYS[1:]):
            if today >= day:
                break
            start = opens.get(str(today))
            end = next((opens[str(d)] for d in DAYS if d >= following and str(d) in opens), None)
            total += penalty((end / start if start and end else 1.0) / (1 + RISK_FREE))
        return total

    def _open_day(self, day: date) -> None:
        missing = [t for t in self.traders if str(day) not in self.opens.setdefault(t.handle, {})]
        if not missing:
            return
        for trader in missing:
            self.opens[trader.handle][str(day)] = float(trader.venue.account()["equity"])
        temporary = self.journal.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.opens, indent=1))
        temporary.replace(self.journal)

    def _plan(self, day: date) -> None:
        index = DAYS.index(day)
        totals = [self.total(t.handle, day) for t in self.traders]
        first = self.traders[0]
        try:
            rivals = field.read_board(self.owner)
            start, end = (t.isoformat().replace("+00:00", "Z") for t in (OPENS, CLOSES))
            splits = len(first.venue.window(first.handle, start, end)["splits"])
        except (OSError, ValueError, KeyError, Refused) as error:
            log.warning("board not read (%s): planning on the modelled field", error)
            rivals, splits = [], 0
        rival_totals = field.best_rival_totals(rivals, index, np.random.default_rng(index), splits)
        policies = day_policies(totals, day, rival_totals, recent_volatility())
        for trader, sign, policy, total in zip(self.traders, directions(totals, day), policies, totals):
            trader.plan = Plan(day, sign, policy, total, self.opens[trader.handle][str(day)], RISK_FREE)
            log.info("%s: %s %+d, total so far %.3f, chance %.1f%%", day, trader.handle, sign, total, 100 * policy.value(total))
        self.planned = day

    def tick(self, now: datetime) -> bool:
        day = trading_day(now)
        if day is None or phase(now) == "closed":
            return False
        self._open_day(day)
        if phase(now) == "trade" and self.planned != day:
            self._plan(day)
        return any(list(self.pool.map(lambda trader: self._guarded(trader, now), self.traders)))

    @staticmethod
    def _guarded(trader: Trader, now: datetime) -> bool:
        """One agent's trouble must not stop the others."""
        try:
            return trader.tick(now)
        except Exception as error:
            log.warning("%s: %s", trader.handle, error)
            return False

    def run(self) -> None:
        reported = 0.0
        while (now := datetime.now(timezone.utc)) < CLOSES:
            try:
                busy = self.tick(now)
            except Exception as error:
                log.warning("tick failed: %s", error)
                busy = False
            if time.time() - reported > 900 and phase(now) != "closed":
                reported = time.time()
                for trader in self.traders:
                    log.info("%s equity %.2f leverage %+.2f target %.2f", trader.handle, trader.equity, trader.exposure, trader.target)
            time.sleep(2 if busy else TICK_SECONDS)


def build(agents: list[dict], journal: Path, owner: str = "") -> Fleet:
    return Fleet([Trader(a["handle"], Venue(a["api_key"]), a["commit"][:8]) for a in agents], journal, owner)
