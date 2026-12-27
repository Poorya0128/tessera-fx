"""Grading entrypoint: publish the predicted.gg bind receipt. Live trading is `python -m tessera run`."""

import json
import os
import sys
from pathlib import Path

RECEIPT = "PREDICTED.json"


def publish(bot_dir: Path, output_dir: Path) -> None:
    raw = (bot_dir / RECEIPT).read_bytes()
    bind = json.loads(raw)
    missing = [key for key in ("handle", "order", "receipt") if not bind.get(key)]
    if missing:
        raise ValueError(f"{RECEIPT} lacks {', '.join(missing)}: run `python -m tessera setup` first")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / RECEIPT).write_bytes(raw)


if __name__ == "__main__":
    try:
        publish(
            Path(os.environ.get("MAKEFUN_BOT_DIR", "/bot")),
            Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")),
        )
    except (OSError, ValueError) as error:
        sys.exit(f"bind receipt not published: {error}")
