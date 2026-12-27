"""The rivals: a sample of what the best of them will have scored when the race ends."""

import json
from dataclasses import dataclass
from urllib.request import Request, urlopen

import numpy as np

from .race import DAYS, GAMMA, PERIODS, SLUG, total_for

BOARD_URL = f"https://make.fun/api/competitions/{SLUG}/leaderboard?phase=dev"
SAMPLES = 1500
EXPECTED_FIELD = 600
COMMON = 0.75  # share of a bot's daily move explained by the dollar

# (share of bots, lowest, highest gross leverage), read off the entry titles of the first day.
BANDS = ((0.50, 0.02, 1), (0.25, 1, 3), (0.17, 3, 7), (0.08, 7, 14))
DAILY_VOL = 0.0036


@dataclass
class Rival:
    score: float
    score_gamma3: float
    fills: int

    def daily_move(self) -> float:
        """Typical size of a day: the two MPPMs differ by 7/2 * variance * 260, and the level gives the mean."""
        variance = max(self.score_gamma3 - self.score, 0) * 2 / ((GAMMA - 3) * PERIODS)
        return (variance + (self.score_gamma3 / PERIODS) ** 2) ** 0.5


def read_board(own_handle: str = "") -> list[Rival]:
    request = Request(BOARD_URL, headers={"User-Agent": "tessera-fx", "Accept": "application/json"})
    with urlopen(request, timeout=30) as response:
        entries = json.load(response)["entries"]
    rivals = []
    for entry in entries:
        values = entry["values"] or {}
        if entry["handle"] == own_handle or values.get("valid") != 1 or values.get("mppm_gamma10") is None:
            continue
        rivals.append(Rival(values["mppm_gamma10"], values["mppm_gamma3"], values["window_fills"]))
    return rivals


def best_rival_totals(rivals: list[Rival], days_done: int, rng: np.random.Generator, splits: int = 0) -> np.ndarray:
    """SAMPLES draws of the best rival's final sum of day terms.

    Rivals that have traded go on from their score with their own daily move. The rest of the expected field is
    drawn from BANDS. `splits` is how many days the board's scores span, which can include the day under way.
    """
    seen = [r for r in rivals if r.fills and days_done]
    unseen = max(EXPECTED_FIELD, len(rivals)) - len(seen)
    shares, low, high = np.array(BANDS).T
    band = rng.choice(len(BANDS), (SAMPLES, unseen), p=shares)
    vol = rng.uniform(low[band], high[band]) * rng.uniform(0.4, 1, band.shape) * DAILY_VOL
    best = _finish(np.zeros((SAMPLES, unseen)), vol, len(DAYS), rng)
    if seen:
        splits = max(splits, days_done)
        now = np.array([total_for(r.score, splits) - (splits - days_done) for r in seen])
        moves = np.array([r.daily_move() for r in seen])
        shape = (SAMPLES, len(seen))
        best = np.minimum(best, _finish(np.broadcast_to(now, shape), np.broadcast_to(moves, shape), len(DAYS) - days_done, rng))
    return best


def _finish(totals: np.ndarray, vol: np.ndarray, days: int, rng: np.random.Generator) -> np.ndarray:
    for _ in range(days):
        dollar = rng.normal(size=(SAMPLES, 1)) * rng.choice([-1, 1], totals.shape)
        shock = COMMON * dollar + (1 - COMMON**2) ** 0.5 * rng.normal(size=totals.shape)
        totals = totals + np.maximum(1 + vol * shock, 0.5) ** (1 - GAMMA)
    return totals.min(axis=1)
