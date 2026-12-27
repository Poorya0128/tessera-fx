"""Runs the real bot against the fake venue through past AUD/USD weeks laid onto the race calendar.

python research/replay.py prices.json [agents] [weeks] [max leverage] [half spread] [calm] [depth]

calm scales the race week's moves, unknown to the bot: 0.7 is a quiet holiday week.

prices.json: Yahoo chart JSON for AUDUSD=X, 1h bars
"""

import json
import logging
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent.parent / "tests")]
from fake_venue import FakeVenue
from tessera import field, fleet
from tessera.race import DAYS, NY, mppm, penalty
from tessera.trader import Trader
from tessera.venue import Refused, Venue

STEP = timedelta(minutes=10)


class Direct(Venue):
    """The client without its sockets, which the tests cover and which would take most of the time here."""

    def __init__(self, key, fake):
        super().__init__(key)
        self.fake = fake

    def call(self, method, path, body=None, content_type="application/json"):
        with self.fake.lock:
            status, answer = self.fake.handle(method, path, self.api_key, json.dumps(body))
        if status >= 400:
            raise Refused(status, answer)
        return answer


def history(path):
    """Hourly log moves of each full weekday, 17:00 to 17:00 New York."""
    result = json.loads(Path(path).read_text())["chart"]["result"][0]
    days, last = {}, None
    for stamp, close in zip(result["timestamp"], result["indicators"]["quote"][0]["close"]):
        if close is None:
            continue
        if last:
            day = (datetime.fromtimestamp(stamp, NY) + timedelta(hours=7)).date()
            days.setdefault(day, []).append(np.log(close / last))
        last = close
    full = [m for d, m in sorted(days.items()) if d.weekday() < 5 and len(m) >= 22]
    return [np.array(m + [0.0] * (24 - len(m))) for m in full]


def week(job):
    moves, agents, seed, leverage, half_spread, calm, depth = job
    fleet.MAX_LEVERAGE = leverage
    logging.disable(logging.CRITICAL)
    rng = np.random.default_rng(seed)
    field.read_board = lambda owner="": []
    volatility = float(np.std([m.sum() for m in moves[:-5]]))
    fleet.recent_volatility = lambda: volatility / fleet.HOLIDAY_VOL
    fake = FakeVenue(depth=depth, half_spread=half_spread)
    for i in range(agents):
        fake.open_account(f"k{i}")
    with tempfile.TemporaryDirectory() as folder:
        team = fleet.Fleet([Trader(f"b{i}", Direct(f"k{i}", fake), "ab12cd34") for i in range(agents)], Path(folder) / "d.json")
        closes = [[fake.equity(k)] for k in fake.accounts]
        for day, hours in zip(DAYS, moves[-5:]):
            parts = calm * np.concatenate([h / 6 + (n - n.mean()) * 0.0004 for h, n in zip(hours, rng.normal(size=(len(hours), 6)))])
            now = datetime(day.year, day.month, day.day, tzinfo=timezone.utc) - timedelta(hours=1, minutes=40)
            for move in parts:
                fake.now = now
                fake.move(fake.price * np.exp(move))
                for i in range(6):
                    fake.now = now + timedelta(seconds=30 * i)
                    if not team.tick(fake.now):
                        break
                now += STEP
            for i, key in enumerate(fake.accounts):
                closes[i].append(fake.equity(key))
    fake.close()
    scores = [-100.0 if k in fake.liquidated else mppm(sum(penalty(b / a / (1 + fleet.RISK_FREE)) for a, b in zip(c, c[1:]))) for k, c in zip(fake.accounts, closes)]
    flat = all(abs(q) < 1e-3 for a in fake.accounts.values() for q in a["held"].values())
    return max(scores), scores[0], len(fake.liquidated), flat, min(len(o) for o in fake.orders.values())


if __name__ == "__main__":
    days = history(sys.argv[1])
    agents = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    count = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    leverage = float(sys.argv[4]) if len(sys.argv) > 4 else fleet.MAX_LEVERAGE
    half_spread = float(sys.argv[5]) if len(sys.argv) > 5 else 0.00007
    calm = float(sys.argv[6]) if len(sys.argv) > 6 else 1.0
    depth = float(sys.argv[7]) if len(sys.argv) > 7 else 150_000.0  # a minute, in each book
    starts = np.linspace(45, len(days) - 1, count).astype(int)
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(week, [(days[s - 45 : s + 1], agents, int(s), leverage, half_spread, calm, depth) for s in starts]))
    best, single, liquidated, flat, orders = map(np.array, zip(*rows))
    rivals = np.array([mppm(t) for t in field.best_rival_totals([], 0, np.random.default_rng(1))])
    totals = field.best_rival_totals([], 0, np.random.default_rng(1))
    strong = np.array([mppm(t) for t in totals.reshape(-1, 4).min(1)])  # as if every rival ran four agents too
    win = lambda s: np.mean([(rivals < x).mean() for x in s])
    print(f"{count} weeks, {agents} agents, leverage up to {leverage:g}x, half spread {half_spread * 1e4:g} bp, moves x{calm:g}, {depth:,.0f} a minute per book")
    print(f"best agent  score 10/50/90%: {np.quantile(best, [0.1, 0.5, 0.9]).round(2)}  above par {np.mean(best > 0):.0%}  first place {win(best):.0%}, against rivals with 4 agents each {np.mean([(strong < x).mean() for x in best]):.0%}")
    print(f"one agent   score 10/50/90%: {np.quantile(single, [0.1, 0.5, 0.9]).round(2)}  above par {np.mean(single > 0):.0%}  first place {win(single):.0%}")
    print(f"liquidated agents {liquidated.sum()}, always flat at the end {flat.all()}, fewest orders {orders.min()}")
