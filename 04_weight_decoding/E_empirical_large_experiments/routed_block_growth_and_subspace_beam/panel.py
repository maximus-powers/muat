"""Assign opaque keys before generating any prompt or running an oracle."""

from __future__ import annotations

import hashlib
import itertools
import sqlite3
from collections.abc import Iterator
from functools import cache
from pathlib import Path

import torch
from behavioral_algebra import build_hashed_split_spec

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT.parents[2] / ".local_agent_state"
STATE = LOCAL / "refinement_state" / ROOT.name
CLAIM = STATE.parent / "unseal_claims" / (ROOT.name + ".lock")
DOMAINS = ("python", "sqlite", "math", "logic")
COUNTS = {"screen": 16, "probe": 32, "val": 48, "heldout": 64}
Key = tuple[str, int]
ANCHORS = [
    a + " " + b
    for a in (
        "The library lends books and maps.",
        "The garden opens at sunrise.",
        "Rain fell across the valley.",
        "The museum displays local pottery.",
        "The ferry serves three islands.",
        "A new path follows the stream.",
        "The town keeps a public archive.",
        "A volunteer checks the weather station.",
    )
    for b in (
        "A sign describes the area.",
        "The newspaper ran a short report.",
        "Visitors often take photographs.",
        "A guide explains the history.",
        "The staff keep daily notes.",
        "Local families visit each spring.",
        "An old map shows the location.",
        "The council meets on Friday.",
    )
]


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def keys(name: str) -> list[Key]:
    if name == "fit":
        return [(d, i) for d in DOMAINS for i in range(200, 328)]
    start = sum(list(COUNTS.values())[: list(COUNTS).index(name)])
    return [
        (d, i)
        for d in DOMAINS
        for i in sorted(range(160), key=lambda j: digest(f"circuits/{d}/{j}"))[
            start : start + COUNTS[name]
        ]
    ]


def commitments() -> dict[str, list[str]]:
    groups = {s: [digest(f"{d}/{i}") for d, i in keys(s)] for s in (*COUNTS, "fit")}

    def rows(s: str) -> torch.Tensor:
        return torch.tensor(
            [list(bytes.fromhex(x)) for x in groups[s]], dtype=torch.uint8
        )

    build_hashed_split_spec(
        groups["probe"],
        groups["fit"],
        groups["val"],
        groups["heldout"],
        rows("probe"),
        rows("fit"),
        rows("val"),
        rows("heldout"),
    )
    all_ids: list[str] = list(itertools.chain.from_iterable(groups.values()))
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("split collision")
    return groups


def terms(i: int) -> tuple[int, int, int]:
    return i + 3, (i * 13 + 7) % 29 + 1, (i * 17 + 5) % 19 + 1


@cache
def public_keys() -> frozenset[Key]:
    return frozenset(
        key for split in ("screen", "probe", "val", "fit") for key in keys(split)
    )


def require_access(key: Key) -> None:
    if key not in public_keys() and not CLAIM.is_file():
        raise PermissionError("Stage 2 remains sealed")


def prompt(key: Key) -> str:
    require_access(key)
    d, i = key
    a, b, c = terms(i)
    lines = {
        "python": f"Python output: print(sum(range({a}, {a + b}, {c})) % 4)",
        "sqlite": f"SQLite result: SELECT ({a} * {b} + {c}) % 4;",
        "math": f"For f(x) = {a}x^2 + {b}x + {c}, find f'(3) modulo 4.",
        "logic": f"Count satisfying Boolean assignments modulo 4: ({a}x + {b}y + {c}z) mod 5 = 0.",
    }
    return lines[d] + "\nAnswer with one digit (0, 1, 2, 3): "


def oracle(key: Key) -> int:
    require_access(key)
    if key in keys("fit"):
        raise PermissionError("Unlabeled fit pool")
    d, i = key
    a, b, c = terms(i)
    if d == "python":
        return sum(range(a, a + b, c)) % 4
    if d == "sqlite":
        with sqlite3.connect(":memory:") as db:
            return int(db.execute("SELECT (? * ? + ?) % 4", (a, b, c)).fetchone()[0])
    if d == "math":
        return (6 * a + b) % 4
    if d == "logic":
        return (
            sum(
                (a * x + b * y + c * z) % 5 == 0
                for x, y, z in itertools.product(range(2), repeat=3)
            )
            % 4
        )
    raise ValueError(d)


def stream(name: str) -> Iterator[str]:
    if name not in ("fit", "screen", "probe", "val"):
        raise PermissionError(name)
    for key in keys(name):
        yield prompt(key)


def development() -> list[str]:
    if CLAIM.exists():
        raise PermissionError("Already claimed")
    rows = [p for name in ("fit", "screen", "probe", "val") for p in stream(name)]
    if len(set(rows + ANCHORS)) != len(rows) + 64:
        raise ValueError("duplicate prompt")
    return rows
