"""Split identities are assigned before rendering any question."""

from __future__ import annotations

import hashlib
import random
import sqlite3
from dataclasses import dataclass
from fractions import Fraction

DOMAINS = ("python", "sql", "math", "logic")
COUNTS = {"screen": 64, "probe": 128, "fit": 2048, "val": 128, "heldout": 256}


def digest(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def split_ids() -> dict[str, list[int]]:
    order = sorted(
        range(sum(COUNTS.values()) // 4), key=lambda n: digest(f"pool/203/{n}")
    )
    out = {}
    for name, count in COUNTS.items():
        out[name] = [4 * i + d for i in order[: count // 4] for d in range(4)]
        order = order[count // 4 :]
    return out


@dataclass(frozen=True)
class Item:
    uid: int
    prompt: str
    choices: tuple[str, ...]

    @property
    def domain(self) -> str:
        return DOMAINS[self.uid % 4]


def parameters(uid: int) -> tuple[int, int, int]:
    rng = random.Random(uid + 817)
    return rng.randrange(2, 9), rng.randrange(1, 9), 101 + uid // 4


def render(uid: int) -> Item:
    a, b, n = parameters(uid)
    rng = random.Random(uid + 301)
    domain = DOMAINS[uid % 4]

    def expression(i: int) -> str:
        x = a + i % 2
        y = b + i // 2
        if domain == "math":
            return f" {n + x} / {y}"
        if domain == "logic":
            first, second = int(n % a == 0), int(n % b == 0)
            left = str(first ^ (i % 2))
            right = str(second ^ ((i // 2) % 2))
            if i >= 4:
                right = f"({right} and {i // 4})"
            return f" {left}, {right}"
        return f" {x} * x + {y}"

    prompts = {
        "python": f"# f({n}) = {a * n + b} and f(0) = {b}\ndef f(x):\n    return",
        "sql": f"-- For table t(x), map 0 to {b} and {n} to {a * n + b}.\nSELECT",
        "math": f"Write as one fraction without reducing.\n({n} + {a}) / {b} =",
        "logic": f"P means {a} divides {n}. Q means {b} divides {n}. Use 1 for true and 0 for false.\nP, Q:",
    }
    primary = [expression(i) for i in range(4)]
    rng.shuffle(primary)
    return Item(
        uid, prompts[domain], tuple(primary + [expression(i) for i in range(4, 32)])
    )


def development(split: str) -> list[Item]:
    if split not in ("probe", "fit", "screen", "val"):
        raise ValueError("Development split required")
    return [render(i) for i in split_ids()[split]]


def oracle(item: Item) -> int:
    """Grade only the four fixed, locally generated alternatives."""
    if item != render(item.uid):
        raise ValueError("Unexpected executable content")
    a, b, n = parameters(item.uid)
    xs = [0, 1, -1, 5, 11, n]
    expected = [a * x + b for x in xs]
    passed = []
    for s in item.choices[:4]:
        if item.domain == "python":
            code = compile(s.strip(), "<arithmetic>", "eval")
            ok = [eval(code, {"__builtins__": {}}, {"x": x}) for x in xs] == expected
        elif item.domain == "sql":
            db = sqlite3.connect(":memory:")
            try:
                db.execute("CREATE TABLE t(x INTEGER)")
                db.executemany("INSERT INTO t VALUES (?)", [(x,) for x in xs])
                ok = [
                    v for (v,) in db.execute("SELECT" + s + " FROM t ORDER BY rowid")
                ] == expected
            finally:
                db.close()
        elif item.domain == "math":
            num, den = map(int, s.split("/"))
            ok = Fraction(num, den) == Fraction(n + a, b)
        else:
            ok = tuple(map(int, s.split(","))) == (int(n % a == 0), int(n % b == 0))
        passed.append(ok)
    if sum(passed) != 1:
        raise ValueError("Ambiguous grader")
    return passed.index(True)


def anchors() -> list[str]:
    return [
        f"The {adj} {noun} {verb}."
        for adj in ("old", "small", "bright", "quiet")
        for noun in ("village", "garden", "house", "library")
        for verb in (
            "stood near the river",
            "was easy to find",
            "had a long history",
            "welcomed visitors in spring",
        )
    ]


def hashes(items: list[Item]) -> set[str]:
    rows = [
        digest(s)
        for item in items
        for s in (item.prompt, *(item.prompt + c for c in item.choices))
    ]
    if len(rows) != len(set(rows)):
        raise ValueError("Raw text collision")
    return set(rows)
