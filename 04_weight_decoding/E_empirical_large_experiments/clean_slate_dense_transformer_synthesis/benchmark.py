"""Executable binary queries. Each composition includes both possible continuations."""

import hashlib
import random
import re
import sqlite3
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

DOMAINS = ("Python", "SQL", "Math", "Clinical", "Logic", "Regex")
SPLITS = (
    "train",
    "probe",
    "supervision",
    "calibration",
    "polish_fit",
    "general_fluency",
    "validation",
    "heldout",
)
DB = sqlite3.connect(":memory:")


@dataclass(frozen=True)
class Query:
    prompt: str
    family: int
    answer: int
    first: str = ""
    follows: tuple[str, ...] = ()
    branch: int = -1
    left: int = -1
    right: int = -1


def atom(domain: int, op: int, x: int, y: int) -> tuple[str, int]:
    a, b = x % 2, y % 2
    if domain == 0:
        expr = (
            f"{x} % 2",
            f"({x}+{y}) % 2",
            f"{x} < {y}",
            f"{x} >= {y}",
            f"({x} ^ {y}) & 1",
            f"{x} & 1",
            f"{x} % 3 == 0",
            f"({x}*{y}) % 2",
        )[op]
        return f"Python int({expr})", int(eval(expr, {"__builtins__": {}}))
    if domain == 1:
        expr = (
            f"{x}%2",
            f"{x} BETWEEN 3 AND {y}",
            f"{x}<{y}",
            f"{x}>={y}",
            f"({x}+{y})%2",
            f"{x} IN (0,2,4,6,8)",
            f"{x}%3=1",
            f"({x}|{y})%2",
        )[op]
        return f"SQL SELECT {expr}", int(DB.execute("SELECT " + expr).fetchone()[0])
    if domain == 2:
        name, n = (
            ("sum", x + y),
            ("product", x * y),
            ("difference", x - y),
            ("maximum", max(x, y)),
            ("minimum", min(x, y)),
            ("square sum", x * x + y * y),
            ("integer quotient", x // y),
            ("remainder", x % y),
        )[op]
        return f"Parity of {name} of {x} and {y}", n % 2
    if domain == 3:
        label = ("ward", "room", "bed", "chart", "visit", "sample", "tray", "batch")[op]
        return f"Clinic audit: {label} {x} below code {y}?", int(x < y)
    if domain == 4:
        name, value = (
            ("AND", a & b),
            ("OR", a | b),
            ("XOR", a ^ b),
            ("NAND", 1 - a * b),
            ("NOR", 1 - (a | b)),
            ("IFF", int(a == b)),
            ("IMPLIES", int(a <= b)),
            ("AND NOT", a * (1 - b)),
        )[op]
        return f"Logic {a} {name} {b}", value
    pat = ("[02468]", "[13579]", "[0-4]", "[5-9]", "[^3]", "[0369]", "[147]", "[258]")[
        op
    ]
    return f"Regex {pat} matches {x}?", int(re.fullmatch(pat, str(x)) is not None)


def tasks(split: str, confirmed: bool = False) -> list[Query]:
    if split == "heldout":
        require_claim()
    if split == "heldout" and not confirmed:
        raise PermissionError("sealed")
    rng = random.Random(321 + SPLITS.index(split))
    reps = {"train": 24, "validation": 8, "heldout": 8}.get(split, 1)
    out = []
    for f in range(72):
        if split not in ("validation", "heldout") and (40 <= f < 48 or f >= 68):
            continue
        for i in range(reps):
            x, y = rng.randrange(10), rng.randrange(1, 10)
            prefix = f"Case {10000 * (1 + SPLITS.index(split)) + 100 * f + i}. "
            if f < 48:
                text, v = atom(f // 8, f % 8, x, y)
                out.append(Query(prefix + text + " ->", f, v))
            else:
                d, k = divmod(f - 48, 4)
                e = (d + k + 1) % (6 if split in ("validation", "heldout") else 5)
                if e == d:
                    raise ValueError("not cross-domain")
                text, v = atom(d, k, x, y)
                op = (1, 4, 0, 5, 2, 1)[e]
                steps = [atom(e, op, j, y) for j in range(2)]
                follow = tuple(prefix + "Next " + s + " ->" for s, _ in steps)
                rule = re.sub(r"(?<!\d)0(?!\d)", "b", steps[0][0], count=1)
                out.append(
                    Query(
                        prefix + text + " gives b. Then " + rule + " ->",
                        f,
                        steps[v][1],
                        prefix + text + " ->",
                        follow,
                        v,
                        d,
                        e,
                    )
                )
    return out


def prose(split: str) -> list[str]:
    if split == "heldout":
        require_claim()
    offset = {"general_fluency": 0, "validation": 1, "heldout": 2}[split]
    people = (
        "The gardener",
        "A teacher",
        "Our neighbor",
        "My sister",
        "A musician",
        "The visitor",
        "An artist",
        "The baker",
    )
    actions = (
        "walked beside the river",
        "opened the window",
        "wrote a short letter",
        "waited for the train",
        "read a newspaper",
        "bought some flowers",
        "watched the rain",
        "returned to the village",
    )
    times = (
        "before the sun came up",
        "on a quiet afternoon",
        "after the market closed",
    )
    return [
        f"{p} {a} {times[(i + j + offset) % 3]}."
        for i, p in enumerate(people)
        for j, a in enumerate(actions)
    ]


def tokens(tok: Any, texts: list[str]) -> Tensor:
    rows = tok(texts, add_special_tokens=False)["input_ids"]
    n = max(map(len, rows))
    return torch.tensor([[0] * (n - len(x)) + x for x in rows])


def audit(
    tok: Any, confirmed: bool = False, *, include_orbits: bool = False
) -> dict[str, str]:
    seen: set[str] = set()
    report = {}
    for split in SPLITS[: 8 if confirmed else 7]:
        lines = (
            []
            if split == "general_fluency"
            else [
                t
                for q in tasks(split, confirmed)
                for t in (q.prompt, q.first, *q.follows)
                if t
            ]
        )
        if include_orbits and split not in ("train", "general_fluency", "heldout"):
            lines.extend(" " + q.prompt for q in tasks(split))
        if split in ("general_fluency", "validation", "heldout"):
            lines += prose(split)
        hashes = [
            hashlib.sha256(str(x).encode()).hexdigest()
            for x in tok(lines, add_special_tokens=False)["input_ids"]
        ]
        if len(set(hashes)) != len(hashes) or seen.intersection(hashes):
            raise ValueError("prompt overlap")
        seen.update(hashes)
        report[split] = hashlib.sha256("".join(hashes).encode()).hexdigest()
    return report


def require_claim() -> dict[str, str]:
    import json
    import os
    from pathlib import Path

    path = Path(
        "/vol/refinement_state/unseal_claims/clean_slate_dense_transformer_synthesis.lock"
    )
    if not os.getenv("CONFIRM_ACTION") or not path.is_file():
        raise PermissionError("sealed")
    info: dict[str, str] = json.loads(path.read_text())
    if info["attempt"] != os.environ["CONFIRM_ACTION"] or info[
        "container"
    ] != os.environ.get("MODAL_TASK_ID"):
        raise PermissionError("wrong worker")
    return info
