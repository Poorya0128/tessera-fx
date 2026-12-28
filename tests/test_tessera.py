import json
import os
import math
import re
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from tessera import field, fleet, setup, venue
from tessera.fleet import Fleet, directions
from tessera.policy import chance_to_win, solve
from tessera.race import CLOSES, DAYS, STEPS, mppm, penalty, phase, step_index, total_for, trading_day
from tessera.trader import Trader
from tessera.venue import Venue

sys.path.insert(0, str(Path(__file__).parent))
from fake_venue import FakeVenue

ROOT = Path(__file__).resolve().parent.parent


def utc(*parts):
    return datetime(*parts, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    "moment, day, expected",
    [
        (utc(2026, 12, 27, 21, 59), None, "closed"),
        (utc(2026, 12, 27, 22, 20), date(2026, 12, 28), "prepare"),
        (utc(2026, 12, 28, 0, 0), date(2026, 12, 28), "trade"),
        (utc(2026, 12, 28, 21, 34), date(2026, 12, 28), "trade"),
        (utc(2026, 12, 28, 21, 35), date(2026, 12, 28), "flatten"),
        (utc(2026, 12, 28, 21, 55), date(2026, 12, 28), "closed"),
        (utc(2026, 12, 28, 22, 5), date(2026, 12, 29), "closed"),
        (utc(2026, 12, 31, 22, 30), None, "closed"),
        (utc(2027, 1, 3, 21, 59), None, "closed"),
        (utc(2027, 1, 4, 0, 0), date(2027, 1, 4), "trade"),
        (utc(2027, 1, 4, 22, 0), None, "closed"),
    ],
)
def test_calendar(moment, day, expected):
    assert trading_day(moment) == day
    assert phase(moment) == expected


def test_steps_cover_the_day():
    assert step_index(utc(2026, 12, 28, 0, 0)) == 0
    assert step_index(utc(2026, 12, 28, 21, 34)) == STEPS - 1


def test_score_matches_the_published_formula():
    returns, rf = [0.03, -0.01, 0.0, 0.02, 0.005], 0.0428 / 365
    published = 260 / (1 - 10) * math.log(sum(((1 + r) / (1 + rf)) ** (1 - 10) for r in returns) / 5)
    total = sum(penalty((1 + r) / (1 + rf)) for r in returns)
    assert mppm(total) == pytest.approx(published)
    assert total_for(mppm(total)) == pytest.approx(total)
    assert mppm(penalty(0) + 4) == -100


def test_policy_stops_when_won_and_presses_when_not():
    rivals = np.full(100, total_for(5.0))
    policy = solve(chance_to_win(rivals), 4, 0.004, 0.6e-4, 15)
    won = total_for(5.0) - 0.5
    assert policy.leverage(4, 10, 3.6, 0.10) == 0 or 3.6 + math.exp(-0.9) > total_for(5.0)
    assert policy.leverage(4, STEPS - 1, won, math.log(1 / 0.5) / 9 + 0.03) == 0
    assert policy.leverage(4, 0, 4.0, 0.0) > 5
    assert 0 < policy.value(4.0) < 1


def test_siblings_only_play_for_what_the_leader_lacks():
    rivals = np.array([4.0] * 50 + [3.5] * 50)
    value = chance_to_win(rivals, sibling_total=3.8)
    assert value(np.array([3.9]))[0] == 0
    assert value(np.array([3.4]))[0] == pytest.approx(0.5)


def test_directions_are_paired_and_repeatable():
    totals = [2.1, 1.9, 2.0, 2.3, 2.2, 1.8, 2.4, 2.5]
    signs = directions(totals, DAYS[2])
    assert signs == directions(totals, DAYS[2])
    assert sum(signs) == 0
    best_two = sorted(range(8), key=totals.__getitem__)[:2]
    assert signs[best_two[0]] == -signs[best_two[1]]


def test_rival_that_locked_a_big_day_keeps_it():
    one_big_day = penalty(1.08)
    score, score3 = 260 / -9 * math.log(one_big_day), 260 / -2 * math.log(1.08**-2)
    totals = field.best_rival_totals([field.Rival(score, score3, 50)], 1, np.random.default_rng(0), splits=1)
    baseline = field.best_rival_totals([], 1, np.random.default_rng(0))
    assert np.median(totals) < np.median(baseline)


@pytest.fixture
def world(tmp_path, monkeypatch):
    fake = FakeVenue()
    monkeypatch.setattr(fleet, "recent_volatility", lambda: 0.004)
    monkeypatch.setattr(field, "read_board", lambda owner="": [])
    yield fake, tmp_path
    fake.close()


def make_fleet(fake, tmp_path, count):
    for i in range(count):
        if f"k{i}" not in fake.accounts:
            fake.open_account(f"k{i}")
    traders = [Trader(f"bot-{i}", Venue(f"k{i}", fake.url), "ab12cd34") for i in range(count)]
    return Fleet(traders, tmp_path / "days.json")


def run_day(fake, team, day, path, minutes=5):
    """Plays a price path (log moves per tick) through one trading day; returns the largest leverage seen."""
    now = datetime(day.year, day.month, day.day, tzinfo=timezone.utc) - timedelta(minutes=30)
    end = datetime(day.year, day.month, day.day, 21, 54, tzinfo=timezone.utc)
    largest, i = 0.0, 0
    while now < end:
        fake.now = now
        fake.move(fake.price * math.exp(path[i % len(path)]))
        for _ in range(4):
            if not team.tick(now):
                break
            now += timedelta(seconds=20)
            fake.now = now
        largest = max([largest] + [abs(fake.exposure(k)) for k in fake.accounts])
        now += timedelta(minutes=minutes)
        i += 1
    return largest


def test_trending_day_wins_for_one_side_and_ends_flat(world):
    fake, tmp_path = world
    team = make_fleet(fake, tmp_path, 4)
    largest = run_day(fake, team, DAYS[0], [0.00003])
    assert 5 < largest < 20.5
    assert not fake.liquidated
    equities = [fake.equity(k) for k in fake.accounts]
    assert max(equities) > 102_000 and min(equities) < 100_000
    for account in fake.accounts.values():
        assert all(abs(q) < 1e-3 for q in account["held"].values())
    for orders in fake.orders.values():
        assert len(orders) >= 10
        assert all(re.fullmatch(r"mf1\.[0-9a-f]{8}\.\d+", tag) for tag in orders)


def test_crash_against_the_position_delevers_without_liquidation(world):
    fake, tmp_path = world
    team = make_fleet(fake, tmp_path, 2)
    run_day(fake, team, DAYS[0], [0.0] * 60 + [-0.0015] * 20 + [0.0] * 300)
    assert not fake.liquidated


def test_restart_keeps_the_day_and_the_direction(world):
    fake, tmp_path = world
    team = make_fleet(fake, tmp_path, 2)
    fake.now = utc(2026, 12, 28, 1, 0)
    team.tick(fake.now)
    before = {t.handle: (t.plan.direction, t.plan.open_equity) for t in team.traders}
    fake.move(fake.price * 1.002)
    again = make_fleet(fake, tmp_path, 2)
    again.tick(fake.now + timedelta(minutes=5))
    assert before == {t.handle: (t.plan.direction, t.plan.open_equity) for t in again.traders}
    assert again.traders[0].counter >= team.traders[0].counter


def test_totals_come_from_day_opens_and_skip_missed_days(world):
    fake, tmp_path = world
    team = make_fleet(fake, tmp_path, 1)
    rf = 1 + fleet.RISK_FREE
    team.opens = {"bot-0": {str(DAYS[0]): 100_000, str(DAYS[1]): 103_000, str(DAYS[3]): 101_000}}
    expected = penalty(1.03 / rf) + penalty(101 / 103 / rf) + penalty(1 / rf)
    assert team.total("bot-0", DAYS[3]) == pytest.approx(expected, rel=1e-3)


def test_lost_answers_do_not_duplicate_orders(world):
    fake, tmp_path = world
    fake.open_account("k0")
    fake.now = utc(2026, 12, 28, 1, 0)
    client = Venue("k0", fake.url)
    fake.fail_next = 2
    client.order(client_order_id="mf1.ab12cd34.1", symbol="AUD-USD.KRAKEN", asset_class="fx", side="buy", type="market", time_in_force="gtc", notional="10000.00")
    assert len(fake.orders["k0"]) == 1
    assert fake.exposure("k0") == pytest.approx(0.1, abs=0.001)


def test_exit_is_sliced_exact_and_never_overshoots(world):
    fake, tmp_path = world
    trader = make_fleet(fake, tmp_path, 1).traders[0]
    for held in (1_234_567.12345678, -30_000.5, 4.25):
        fake.now = utc(2026, 12, 28, 21, 40)
        fake.orders["k0"].clear()
        fake.accounts["k0"]["held"]["AUD-USD.KRAKEN"] = held
        fake.accounts["k0"]["cash"] = 100_000 - held * fake.price
        trader.tick(fake.now)
        sizes = [float(body["qty"]) for body, _ in fake.orders["k0"].values()]
        assert sum(sizes) == pytest.approx(abs(held), abs=1e-3)
        assert len(sizes) <= 11 and max(sizes) <= max(abs(held) / 10 * 1.21, 30_000)
        assert abs(fake.accounts["k0"]["held"]["AUD-USD.KRAKEN"]) < 1e-3


def test_refused_exit_is_tried_again_at_once(world):
    fake, tmp_path = world
    trader = make_fleet(fake, tmp_path, 1).traders[0]
    fake.now = utc(2026, 12, 28, 21, 40)
    fake.accounts["k0"]["held"]["AUD-USD.KRAKEN"] = 1_000_000.0
    fake.accounts["k0"]["cash"] = 100_000 - 1_000_000 * fake.price
    fake.refuse_next = 1
    assert trader.tick(fake.now)
    assert trader.tick(fake.now)
    assert abs(fake.accounts["k0"]["held"]["AUD-USD.KRAKEN"]) < 1e-3


def test_a_book_without_quotes_is_left_alone(world):
    fake, tmp_path = world
    fake.unquoted = {"AUD-USD.MASSIVE_FX"}
    team = make_fleet(fake, tmp_path, 1)
    fake.now = utc(2026, 12, 28, 1, 0)
    for _ in range(3):
        team.tick(fake.now)
        fake.now += timedelta(seconds=2)
    held = fake.accounts["k0"]["held"]
    assert held["AUD-USD.MASSIVE_FX"] == 0 and abs(held["AUD-USD.KRAKEN"]) > 100_000


def test_building_leaves_room_in_the_order_limit_for_an_exit(world):
    fake, tmp_path = world
    fake.depth = 30_000.0
    team = make_fleet(fake, tmp_path, 1)
    first = team.traders[0].counter
    fake.now = utc(2026, 12, 28, 1, 0)
    for _ in range(29):
        team.tick(fake.now)
        fake.now += timedelta(seconds=2)
    assert team.traders[0].target > 5
    assert team.traders[0].counter - first <= 30


def test_no_new_order_while_one_is_still_working(world):
    fake, tmp_path = world
    team = make_fleet(fake, tmp_path, 1)
    fake.now = utc(2026, 12, 28, 1, 0)
    fake.working["k0"] = [{"asset_class": "fx"}]
    team.tick(fake.now)
    assert not fake.orders["k0"]
    fake.working.clear()
    team.tick(fake.now)
    assert fake.orders["k0"]


def test_outage_of_one_agent_does_not_stop_the_other(world):
    fake, tmp_path = world
    team = make_fleet(fake, tmp_path, 2)
    fake.now = utc(2026, 12, 28, 1, 0)
    team.tick(fake.now)
    team.traders[0].venue.api_key = "revoked"
    held = fake.exposure("k1")
    fake.now += timedelta(minutes=2)
    team.tick(fake.now)
    assert abs(fake.exposure("k1")) > abs(held)


def test_setup_binds_every_agent_on_its_own_branch(tmp_path, monkeypatch):
    fake = FakeVenue()
    fake.now = utc(2026, 12, 27, 21, 0)
    monkeypatch.setattr(venue.Venue.__init__, "__defaults__", ("", fake.url))
    repo, store = tmp_path / "repo", tmp_path / "keys" / "agents.json"
    subprocess.run(["git", "init", "-q", "-b", "main", repo], check=True)
    (repo / "README.md").write_text("x")
    for command in (["config", "user.email", "t@example.com"], ["config", "user.name", "t"], ["add", "."], ["commit", "-qm", "first"]):
        setup.git(repo, *command)
    agents = setup.create("acct_1", 3, repo, store)
    assert setup.create("acct_1", 3, repo, store) == agents
    assert len(fake.accounts) == 3
    assert os.name == "nt" or store.stat().st_mode & 0o777 == 0o600
    for i, agent in enumerate(agents):
        bind = json.loads(setup.git(repo, "show", f"agent-{i + 1}:PREDICTED.json"))
        assert bind["handle"] == agent["handle"]
        assert bind["order"]["client_order_id"] == setup.bind_nonce("acct_1", agent["agent_id"])
        assert setup.git(repo, "rev-parse", f"agent-{i + 1}") == agent["commit"]
        assert fake.accounts[agent["api_key"]]["avatar"].startswith(b"\x89PNG")
        assert agent["api_key"] not in setup.git(repo, "log", "-p", "--all")
    assert setup.git(repo, "branch", "--show-current") == "main"
    fake.close()


def test_nonce_matches_the_starter(tmp_path):
    nonce = setup.bind_nonce("acct_1", "agt_2")
    assert re.fullmatch(r"mf1:[a-z2-7]{40}", nonce)
    starter = Path("/tmp/kit/predicted-forex-week-01-kit/starter/python/bind.py")
    if not starter.exists():
        pytest.skip("starter kit not here")
    code = f"import sys; sys.path.insert(0, {str(starter.parent)!r}); import bind; print(bind.compute_bind_nonce('predicted-forex-week-01', 'acct_1', 'agt_2'))"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.strip() == nonce


def test_entrypoint_copies_the_receipt_and_rejects_an_empty_one(tmp_path):
    source, output = tmp_path / "bot", tmp_path / "out"
    source.mkdir()
    environment = {"MAKEFUN_BOT_DIR": str(source), "MAKEFUN_OUTPUT_DIR": str(output)}
    command = [sys.executable, str(ROOT / "main.py")]
    assert subprocess.run(command, env=environment, capture_output=True).returncode != 0
    bind = b'{"handle": "h", "order": {"id": 1}, "receipt": {"signature": "s"}}\n'
    (source / "PREDICTED.json").write_bytes(bind)
    assert subprocess.run(command, env=environment).returncode == 0
    assert (output / "PREDICTED.json").read_bytes() == bind


def test_race_ends_with_the_last_day():
    assert trading_day(CLOSES - timedelta(minutes=1)) == DAYS[-1]
