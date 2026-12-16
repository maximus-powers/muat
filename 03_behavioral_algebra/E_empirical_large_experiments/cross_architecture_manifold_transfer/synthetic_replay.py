"""Run both CLI paths with an in-memory synthetic replay, without writing results."""

import sys
from hashlib import sha256
from pathlib import Path
from typing import Any
from unittest.mock import patch

from inference import KL
from score_frozen import main, payload


def run() -> None:
    rows: list[dict[str, Any]] = []
    for d in range(6):
        for f in range(8, 16):
            r: dict[str, Any] = {
                "domain": d,
                "family": f,
                "correct": (d + f) % 13,
                "specialists": [(i * d + f) % 13 for i in range(90)],
            }
            r.update({k: ((d + 1) * f + j) % 19 / 19 for j, k in enumerate(KL)})
            rows.append(r)
    memory = payload(rows, "human:fixture", "synthetic", {})
    read = Path.read_bytes

    def lookup(p: Path) -> bytes:
        return memory[p.name] if p.name in memory else read(p)

    with (
        patch.object(Path, "read_bytes", lookup),
        patch.object(sys, "argv", ["score_frozen.py", "replay", "--verify"]),
    ):
        main()
    print("Synthetic replay SHA-256", sha256(b"".join(memory.values())).hexdigest())


if __name__ == "__main__":
    run()
