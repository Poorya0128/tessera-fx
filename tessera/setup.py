"""Creates the agents: registers, gives a face, binds to the make.fun account and commits each one's receipt.

Every agent gets its own branch whose only difference is PREDICTED.json, because the entry submitted at the end
is one commit, and that commit's first 8 characters must already be on the orders its agent placed.
"""

import base64
import hashlib
import json
import os
import struct
import subprocess
import zlib
from pathlib import Path

from .race import CLOSES, OPENS, SLUG
from .venue import Venue

NAMES = ("Tessera Amber", "Tessera Basalt", "Tessera Cobalt", "Tessera Denim", "Tessera Emerald", "Tessera Flint", "Tessera Garnet", "Tessera Heather")
COLOURS = ((222, 158, 54), (72, 74, 84), (34, 87, 190), (66, 104, 148), (22, 140, 98), (128, 120, 110), (158, 38, 60), (150, 112, 176))
BIO = "Dollar mosaic: AUD/USD held through one New York day at a time, sized by how the race stands, flat at the cut."


def bind_nonce(account_id: str, agent_id: str) -> str:
    text = f"makefun predicted bind v1\n{SLUG}\n{account_id}\n{agent_id}"
    return "mf1:" + base64.b32encode(hashlib.sha256(text.encode()).digest()).decode().lower()[:40]


def avatar(colour: tuple, seed: int, cells: int = 8, scale: int = 32) -> bytes:
    """A mosaic PNG in shades of one colour."""
    noise = hashlib.shake_256(f"tessera {seed}".encode()).digest(cells * cells)
    rows = b""
    for y in range(cells * scale):
        row = bytearray(b"\0")
        for x in range(cells * scale):
            grout = x % scale < 2 or y % scale < 2
            shade = 0.25 if grout else 0.6 + noise[(y // scale) * cells + x // scale] / 420
            row += bytes(min(255, int(c * shade)) for c in colour)
        rows += bytes(row)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    size = cells * scale
    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


def git(repo: Path, *arguments: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *arguments], check=True, capture_output=True, text=True).stdout.strip()


def save(path: Path, agents: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as file:
        json.dump(agents, file, indent=1)


def create(account_id: str, count: int, repo: Path, store: Path) -> list[dict]:
    """Safe to run again: it picks up after the last step that finished."""
    if git(repo, "status", "--porcelain"):
        raise SystemExit("commit your changes first: every agent's commit is made from the current one")
    home = git(repo, "branch", "--show-current")
    agents = json.loads(store.read_text()) if store.exists() else []
    for i in range(count):
        if i == len(agents):
            made = Venue().register(NAMES[i], BIO)
            agents.append({k: made[k] for k in ("handle", "agent_id", "api_key", "claim_url")})
            save(store, agents)
        agent = agents[i]
        if "commit" in agent:
            continue
        venue = Venue(agent["api_key"])
        venue.set_avatar(agent["handle"], avatar(COLOURS[i], i))
        accepted = venue.order(
            client_order_id=bind_nonce(account_id, agent["agent_id"]),
            symbol="BTC-USD",
            asset_class="crypto",
            side="buy",
            type="limit",
            qty="0.0001",
            limit_price="1",
            time_in_force="gtc",
        )
        bind = {"handle": agent["handle"], "order": accepted["order"], "receipt": accepted["receipt"]}
        git(repo, "checkout", "-B", f"agent-{i + 1}", home)
        try:
            (repo / "PREDICTED.json").write_text(json.dumps(bind, indent=2) + "\n")
            git(repo, "add", "PREDICTED.json")
            git(repo, "commit", "-m", f"Bind {agent['handle']}")
            agent["commit"] = git(repo, "rev-parse", "HEAD")
        finally:
            git(repo, "checkout", "-f", home)
        save(store, agents)
    return agents


def standings(agents: list[dict]) -> list[dict]:
    """Every agent's own signed window, best first; one that would fail a gate goes last."""
    start, end = (t.isoformat().replace("+00:00", "Z") for t in (OPENS, CLOSES))
    rows = []
    for i, agent in enumerate(agents):
        window = Venue(agent["api_key"]).window(agent["handle"], start, end)
        gates, summary = window["gates"], window["summary"]
        orders = gates["orders_accepted"]
        problems = [
            name
            for name, bad in (
                ("liquidated", gates["liquidations"] > 0),
                ("fills before the window", gates["pre_window_fills"] > 0),
                ("fills outside forex", gates["out_of_class_fills"] > 0),
                ("under 10 fills", gates["window_fills"] < 10),
                ("under 80% tagged", gates["tagged_orders"] < 0.8 * orders),
            )
            if bad
        ]
        rows.append(
            {
                "branch": f"agent-{i + 1}",
                "handle": agent["handle"],
                "commit": agent["commit"],
                "score": float(summary["mppm_gamma10"]),
                "return": float(summary["total_return"]),
                "fills": gates["window_fills"],
                "problems": problems,
            }
        )
    return sorted(rows, key=lambda row: (bool(row["problems"]), -row["score"]))
