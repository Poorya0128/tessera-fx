"""python -m tessera setup | run | standings"""

import argparse
import json
import logging
from pathlib import Path

from . import fleet, setup

REPO = Path(__file__).resolve().parent.parent
HOME = Path.home() / ".tessera"  # keys live outside the repository
AGENTS = HOME / "agents.json"


def main() -> None:
    parser = argparse.ArgumentParser(prog="tessera", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    making = commands.add_parser("setup", help="create, bind and commit the agents")
    making.add_argument("--account", required=True, help="your make.fun account id")
    making.add_argument("--agents", type=int, default=8, choices=range(1, len(setup.NAMES) + 1))
    running = commands.add_parser("run", help="trade until the race ends")
    running.add_argument("--owner", default="", help="your make.fun handle, left out of the rivals")
    commands.add_parser("standings", help="your agents, best first: the first one's commit is the one to enter")
    options = parser.parse_args()

    if options.command == "setup":
        for agent in setup.create(options.account, options.agents, REPO, AGENTS):
            print(f"{agent['handle']:24} {agent['commit'][:8]}  claim: {agent['claim_url']}")
        return
    agents = json.loads(AGENTS.read_text())
    if options.command == "standings":
        for row in setup.standings(agents):
            print(f"{row['branch']} {row['commit']} {row['score']:+9.3f} {row['return']:+8.2%} {row['fills']:5} fills  {row['handle']} {', '.join(row['problems'])}")
        return
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=[logging.StreamHandler(), logging.FileHandler(HOME / "run.log")])
    fleet.build(agents, HOME / "days.json", options.owner).run()


if __name__ == "__main__":
    main()
