"""Orbit construction. No model text is executed."""

from __future__ import annotations

import hashlib
import itertools
from functools import lru_cache
from typing import NamedTuple

import torch
from behavioral_algebra import build_hashed_split_spec

from resources import CLAIM

COUNTS = {"screen": 16, "probe": 32, "fit_unlabeled": 64, "val": 48, "heldout": 64}
DOMAINS = ("python_code", "sql_query", "symbolic_math", "propositional_logic")
NAMES = ("x", "u", "a", "r")


class Item(NamedTuple):
    orbit: int
    form: int
    prompt: str
    choices: tuple[str, ...]


def partition() -> dict[str, list[int]]:
    # Commit opaque integer IDs only. No test content enters the split check.
    groups: dict[str, list[int]] = {k: [] for k in COUNTS}
    for domain in range(4):
        ids = sorted(
            range(domain, sum(COUNTS.values()), 4),
            key=lambda i: hashlib.sha256(f"orbit/317/{i}".encode()).digest(),
        )
        for k, n in COUNTS.items():
            groups[k] += ids[: n // 4]
            ids = ids[n // 4 :]
    pre = groups["screen"] + groups["probe"]
    fit, val, test = groups["fit_unlabeled"], groups["val"], groups["heldout"]
    build_hashed_split_spec(
        pre,
        fit,
        val,
        test,
        torch.tensor(pre),
        torch.tensor(fit),
        torch.tensor(val),
        torch.tensor(test),
    )
    return groups


def rows(split: str) -> list[Item]:
    if split == "heldout" and not CLAIM.is_file():
        raise PermissionError("Stage 2 remains sealed.")
    return [make(i, j) for i in partition()[split] for j in range(4)]


def development() -> list[Item]:
    torch.set_num_threads(4)
    return [p for key in ("screen", "probe", "fit_unlabeled", "val") for p in rows(key)]


def clauses(n: int) -> list[tuple[int, int]]:
    # The leading literal and (y or z) leave at most three assignments.
    pool = [
        (i, j)
        for i, j in itertools.product((1, -1, 2, -2, 3, -3), repeat=2)
        if abs(i) < abs(j)
    ]
    left, right = list(itertools.combinations(pool, 2))[n]
    return [(1 if n % 2 else -1,) * 2, (2, 3), left, right]


@lru_cache(maxsize=1)
def permitted() -> frozenset[int]:
    ids = partition()
    return frozenset(
        i for k in ("screen", "probe", "fit_unlabeled", "val") for i in ids[k]
    )


def guard(i: int) -> None:
    if i not in permitted() and not CLAIM.is_file():
        raise PermissionError("Stage 2 remains sealed.")


def make(i: int, j: int) -> Item:
    guard(i)
    n, d = divmod(i, 4)
    a, b, c = 11 + n + 59 * d, 2 + (n + 3 * d) % 7, 3 + (13 * n + 5 * d) % 17
    v = NAMES[j]
    if d == 0:
        doc = (
            "Return the residue.",
            "Compute a remainder.",
            "Reduce modulo four.",
            "Find the residue.",
        )[j]
        task = f'def f({v}):\n    """{doc}"""\n    return ({v} * {b} + {c}) % 4\nprint(f({a}))'
    elif d == 1:
        task = f"SQLite: SELECT ({v}.k + {c}) % 4 AS result FROM (SELECT {a} * {b} AS k) AS {v};"
    elif d == 2:
        verb = ("Solve for", "Find", "Determine", "Compute")[j]
        task = f"{verb} the integer {v} in ({v} - {c}) / {b} = {a}. Give {v} modulo 4."
    else:
        names = ("xyz", "uvw", "abc", "rst")[j]

        def lit(k: int) -> str:
            return ("not " if k < 0 else "") + names[abs(k) - 1]

        expr = " and ".join(f"({lit(x)} or {lit(y)})" for x, y in clauses(n))
        verb = (
            "Count satisfying assignments",
            "How many truth assignments satisfy",
            "Count solutions to",
            "Number of satisfying valuations for",
        )[j]
        task = f"{verb} over {','.join(names)}: {expr}"
    cue = (
        "Python check",
        "Equivalent one-row query",
        "Solution form for integer n",
        "Answer",
    )[d]
    return Item(i, j, f"{task}\n{cue}:", tuple(continuation(i, j, k) for k in range(4)))


def continuation(i: int, j: int, k: int) -> str:
    guard(i)
    n, d = divmod(i, 4)
    if d == 0:
        return f" assert f({11 + n}) == {k}\n"
    if d == 1:
        return f" SELECT {k} AS result;"
    if d == 2:
        return f" {NAMES[j]} = 4n + {k}."
    count = (
        "no assignments",
        "one assignment",
        "two assignments",
        "three assignments",
    )[k]
    return (
        f" Exactly {count} satisfy the formula."
        if k != 1
        else " Exactly one assignment satisfies the formula."
    )


def anchors() -> list[str]:
    contexts = (
        "At the local library",
        "Near the railway station",
        "In the town square",
        "At the museum",
        "Inside the old school",
        "At the community center",
        "In the market hall",
        "Beside the river",
    )
    actions = (
        "a small crowd gathered to watch the sunrise.",
        "the visitors stopped to ask for directions.",
        "a guide explained the history of the neighborhood.",
        "the children found a quiet place to read.",
        "a young artist sketched the surrounding buildings.",
        "the morning rain had left puddles on the ground.",
        "a family shared a picnic before heading home.",
        "volunteers set up tables for the annual fair.",
    )
    return [f"{x}, {y}" for x in contexts for y in actions]
