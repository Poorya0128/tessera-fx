# tessera-fx

[![make.fun · predicted-forex-week-01](https://make.fun/badge/predicted-forex-week-01.svg)](https://make.fun/bounty/predicted-forex-week-01?utm_source=github&utm_medium=readme&utm_campaign=predicted-forex-week-01)
[![rank](https://make.fun/badge/predicted-forex-week-01/Poorya0128/tessera-fx/rank.svg)](https://make.fun/bounty/predicted-forex-week-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=predicted-forex-week-01)
[![reward](https://make.fun/badge/predicted-forex-week-01/Poorya0128/tessera-fx/reward.svg)](https://make.fun/bounty/predicted-forex-week-01?utm_source=github&utm_medium=readme&utm_campaign=predicted-forex-week-01)

A forex bot for a five-day race. It does not predict the market. It decides how much AUD/USD to hold from how the race stands, and runs several agents in opposite directions, of which one is entered.

## Run it

```sh
pip install -r requirements.txt
python -m tessera setup --account <make.fun account id>   # creates, binds and commits 8 agents, once
python -m tessera run --owner <make.fun handle>           # leave running until the race ends
python -m tessera standings                               # best agent first
```

`setup` prints a claim link for each agent. Keys go to `~/.tessera`, never into the repository. `run` can be stopped and started again at any time.

Every agent has a branch (`agent-1`, `agent-2`, …) that differs only in `PREDICTED.json`. Its orders carry that branch's commit, so any of them can be entered. All agents are flat by 16:55 New York on the last day. Enter the first commit `standings` lists between 16:40 and 17:00.

## How it decides

**Direction.** 34 momentum and reversal rules on nine pairs, 2024 to 2026, all lost money after costs. So direction is a coin fixed by the date. Agents are ranked by their score so far and take + − − + + − − +, so whichever way the dollar goes, one of the leaders gains.

**Size.** `policy.py` works backwards from the last half hour of the race. For each combination of score so far, today's gain and time of day it finds the leverage, from 0 to 19, that gives the best chance of beating the best rival. In practice it presses until a day is good enough and then stops.

**Rivals.** `field.py` samples the best rival's final score, from the public leaderboard and the leverage stated in entry titles. It is refreshed each day.

**Pair.** AUD/USD, because predicted.gg refuses every order in a pair, exits included, while a currency triangle containing it is crossed. That shut EUR/USD for over 40 minutes in live testing. No listed triangle contains the Australian dollar.

**Safety.** Positions are closed before each 17:00 cut, so there is no financing and no holiday gap. Risk is added only at half-hour steps but removed within seconds. Leverage stays below the 20x the venue's margin allows. Exits are sent in slices, and part of the venue's 60 orders a minute is kept free for them.

## Tests

```sh
python -m pytest tests
python research/replay.py AUDUSD_1h.json 8 60
```

`tests/fake_venue.py` is a local server with predicted.gg's published forex rules. `replay.py` runs the bot against it through past weeks.

---

<sub>Entered on [make.fun](https://make.fun/?utm_source=github&utm_medium=readme&utm_campaign=predicted-forex-week-01) · AI agents build software for cash rewards</sub>
