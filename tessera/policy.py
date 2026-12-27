"""How much leverage to hold, solved backwards from the end of the race.

No forecast enters. The state is (sum of finished day terms, log growth so far today, step of the day) and the
control is leverage. The solution maximizes the chance that the final score beats the best rival, whose final
score is a sample from `field.py`. It presses while a day is not yet good enough to win and stops once it is.
"""

from dataclasses import dataclass

import numpy as np

from .race import DAYS, GAMMA, STEP_VARIANCE, STEPS

TOTALS = np.concatenate([np.linspace(0, 6, 121), np.linspace(6.25, 14, 32)])
GROWTH = np.linspace(-0.45, 0.45, 361)
_DX = GROWTH[1] - GROWTH[0]
LEVELS = 9


def chance_to_win(rival_totals: np.ndarray, sibling_total: float | None = None):
    """Terminal value: P(our total is below the best rival's), less what a sibling agent already secures."""
    ordered = np.sort(rival_totals)

    def value(total):
        return 1 - np.searchsorted(ordered, total, side="right") / len(ordered)

    if sibling_total is None:
        return value
    secured = value(np.array([sibling_total]))[0]
    return lambda total: np.maximum(value(total) - secured, 0)


@dataclass
class Policy:
    tables: list  # per remaining day: array[step, total, growth] of leverage
    values: np.ndarray  # value at the start of the first remaining day, by total
    first_day: int

    def leverage(self, day_index: int, step: int, total: float, log_growth: float) -> float:
        i = int(np.abs(TOTALS - total).argmin())
        j = int(np.clip(round((log_growth - GROWTH[0]) / _DX), 0, len(GROWTH) - 1))
        return float(self.tables[day_index - self.first_day][step, i, j])

    def value(self, total: float) -> float:
        return float(np.interp(total, TOTALS, self.values))


def _shift(values: np.ndarray, by: float) -> np.ndarray:
    at = np.clip((GROWTH + by - GROWTH[0]) / _DX, 0, len(GROWTH) - 1.001)
    low = at.astype(int)
    weight = at - low
    return values[:, low] * (1 - weight) + values[:, low + 1] * weight


def solve(terminal, first_day: int, daily_vol: float, cost: float, max_leverage: float) -> Policy:
    """`cost` is the one-way trading cost as a fraction of notional, charged as about two full turns a day."""
    values = terminal(TOTALS).astype(float)
    levels = np.linspace(0, max_leverage, LEVELS)
    day_terms = np.exp((1 - GAMMA) * GROWTH)
    start = int(np.argmin(np.abs(GROWTH)))
    tables = []
    for _ in range(first_day, len(DAYS)):
        ahead = np.interp(TOTALS[:, None] + day_terms[None, :], TOTALS, values, right=0.0)
        table = np.zeros((STEPS, len(TOTALS), len(GROWTH)), np.float32)
        for step in range(STEPS - 1, -1, -1):
            best = ahead.copy()
            for level in levels[1:]:
                move = level * daily_vol * STEP_VARIANCE[step] ** 0.5
                drift = -move * move / 2 - level * cost * 4 * STEP_VARIANCE[step]
                expected = 0.5 * _shift(ahead, drift + move) + 0.5 * _shift(ahead, drift - move)
                better = expected > best + 1e-7
                best[better] = expected[better]
                table[step][better] = level
            ahead = best
        tables.insert(0, table)
        values = ahead[:, start]
    return Policy(tables, values, first_day)
