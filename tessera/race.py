"""The race: its calendar, its phases within a trading day, and its score."""

import math
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

SLUG = "predicted-forex-week-01"
NY = ZoneInfo("America/New_York")
OPENS = datetime(2026, 12, 27, 18, 38, tzinfo=timezone.utc)
CLOSES = datetime(2027, 1, 4, 22, 0, tzinfo=timezone.utc)
DAYS = (date(2026, 12, 28), date(2026, 12, 29), date(2026, 12, 30), date(2026, 12, 31), date(2027, 1, 4))
GAMMA = 10
PERIODS = 260

TRADE_FROM = time(19, 0)  # New York, the evening before: Tokyo is open and the reopening spreads are gone
FLATTEN_FROM = time(16, 35)  # 20 minutes before the venue stops taking orders for the 17:00 cut
ORDERS_STOP = time(16, 55)
ORDERS_RESUME = time(17, 15)

# Relative hourly variance of the dollar majors by New York hour, 19:00 first, 16:00 last (hourly data 2024-2026).
VARIANCE_BY_HOUR = (1.9, 1.2, 1.0, 0.8, 0.8, 0.8, 1.3, 1.9, 1.3, 1.0, 0.9, 1.1, 2.7, 2.1, 2.3, 1.8, 1.1, 0.9, 1.1, 0.9, 0.5, 0.25)
STEP_MINUTES = 30
STEPS = 43  # 19:00 to 16:30
STEP_VARIANCE = [VARIANCE_BY_HOUR[i * STEP_MINUTES // 60] for i in range(STEPS)]
STEP_VARIANCE = [v / sum(STEP_VARIANCE) for v in STEP_VARIANCE]


def trading_day(now: datetime) -> date | None:
    """The race day `now` belongs to (a day runs from 17:00 New York to 17:00), or None outside the race days."""
    day = (now.astimezone(NY) + timedelta(hours=7)).date()
    return day if day in DAYS and now < CLOSES else None


def phase(now: datetime) -> str:
    """`trade`, `flatten` (orders taken, end flat), `prepare` (orders taken, day not begun) or `closed`."""
    if trading_day(now) is None:
        return "closed"
    clock = now.astimezone(NY).time()
    if ORDERS_STOP <= clock < ORDERS_RESUME:
        return "closed"
    if FLATTEN_FROM <= clock < ORDERS_STOP:
        return "flatten"
    if ORDERS_RESUME <= clock < TRADE_FROM:
        return "prepare"
    return "trade"


def step_index(now: datetime) -> int:
    """Which policy step of the trading day `now` is in."""
    local = now.astimezone(NY)
    minutes = (local.hour * 60 + local.minute - TRADE_FROM.hour * 60) % 1440
    return min(minutes // STEP_MINUTES, STEPS - 1)


def penalty(growth: float) -> float:
    """One day's term g of the MPPM sum, for an equity ratio over the day. Lower is better; a flat day is 1."""
    return growth ** (1 - GAMMA) if growth > 0 else math.inf


def mppm(total: float, days: int = len(DAYS)) -> float:
    """Annualized MPPM(10) of a sum of day terms; an infinite sum is the -100 floor."""
    if not math.isfinite(total):
        return -100.0
    return max(-100.0, PERIODS / (1 - GAMMA) * math.log(total / days))


def total_for(score: float, days: int = len(DAYS)) -> float:
    """The inverse of `mppm`."""
    return days * math.exp(score * (1 - GAMMA) / PERIODS)
