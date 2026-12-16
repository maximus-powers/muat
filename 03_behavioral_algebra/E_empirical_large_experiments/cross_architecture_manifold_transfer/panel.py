"""Disjoint generator families. Only the mounted scorer supplies the final range."""

import json
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from random import Random

from sources import BOOKS, STATE

DOMAINS = ("python", "sql", "math", "clinical", "logic", "prose")
SEEDS = (101, 211, 307)
OPEN = {
    "train": (range(2), 48),
    "probe": (range(2, 4), 8),
    "fit": (range(4, 6), 12),
    "validation": (range(6, 8), 12),
}
PYTHON = (
    "sum(x)",
    "max(x)",
    "min(x)",
    "x[-1]",
    "x[1]",
    "sum(x[:2])",
    "sorted(x)[1]",
    "max(x)-min(x)",
    "x.pop(0)",
    "sum(x[::2])",
    "x[2]//2",
    "abs(x[1]-x[0])",
    "x[1]%x[2]",
    "(x[0]^x[2])",
    "sum(set(x))//3",
    "int(''.join(map(str,x))[-2:])",
)
SQL = (
    "sum(v)",
    "max(v)",
    "min(v)",
    "cast(avg(v) as int)",
    "sum(v) - min(v)",
    "max(v) - min(v)",
    "sum(v) % 100",
    "max(v) + min(v)",
    "sum(case when v%2=0 then v else 0 end)",
    "min(100-v)",
    "max(v/3)",
    "sum(abs(v-50))",
    "min(v%13)",
    "sum(v)/max(v)",
    "sum(v & 15)",
    "max((v*v)%100)",
)
MATH = (
    "a+b",
    "a-b",
    "a*b",
    "a//b",
    "a%b",
    "a+2*b",
    "a-b*2",
    "(a+b)//2",
    "a+3*b",
    "(a-b)%7",
    "a//b+b",
    "abs(a-50)",
    "(a*b)%10",
    "(a+b)*2",
    "a-b+b*b",
    "a//2-b",
)
RECORDS = (
    ("ward", "bed", "room"),
    ("visit", "chart", "file"),
    ("scan", "sample", "case"),
    ("admit", "refer", "book"),
    ("page", "fax", "call"),
    ("dose log", "test log", "visit log"),
    ("floor", "bay", "unit"),
    ("intake", "exam", "exit"),
    ("lab", "tube", "rack"),
    ("patient", "doctor", "nurse"),
    ("site", "trial", "arm"),
    ("clinic", "team", "shift"),
    ("audit", "form", "batch"),
    ("image", "frame", "series"),
    ("specimen", "box", "slot"),
    ("queue", "ticket", "desk"),
)
BOOL = (
    "p",
    "q",
    "r",
    "not p",
    "not q",
    "not r",
    "p and q",
    "q or r",
    "p != r",
    "not (p and r)",
    "p == q",
    "q and r",
    "not p or q",
    "p or r",
    "p != q",
    "p == r",
)


@dataclass(frozen=True)
class Item:
    domain: int
    family: int
    prompt: str
    choices: tuple[str, ...]
    gold: int

    def prefix(self, orbit: bool = False) -> str:
        return self.prompt + ("\nGive the answer:" if orbit else "\nAnswer:")


def prose(f: int, n: int, rng: Random) -> list[tuple[str, list[str]]]:
    if f not in range(8):
        from gate import require_claim

        require_claim()
    book = BOOKS[f]
    raw = (STATE / "books" / str(book)).read_bytes()
    if sha256(raw).hexdigest() != json.loads(Path("books.json").read_text())[str(book)]:
        raise ValueError("source changed")
    text = " ".join(raw.decode("utf-8-sig").split())
    words = text[len(text) // 5 : len(text) * 4 // 5].split()
    picks = [i for i, w in enumerate(words) if i > 30 and re.fullmatch("[a-z]{5}", w)]
    vocab = sorted({words[i] for i in picks})
    rng.shuffle(picks)
    used: list[int] = []
    rows = []
    for i in picks:
        if all(abs(i - j) > 30 for j in used):
            used.append(i)
            choices = [words[i], *rng.sample([w for w in vocab if w != words[i]], 3)]
            rows.append(
                (
                    "Supply the next word in this passage:\n"
                    + " ".join(words[i - 26 : i]),
                    choices,
                )
            )
            if len(rows) == n:
                return rows
    raise ValueError("insufficient distinct passages")


def task(d: int, f: int, j: int, rng: Random) -> tuple[str, list[str]]:
    if f not in range(8):
        from gate import require_claim

        require_claim()
    x = rng.sample(range(11, 99), 3)
    a, b = rng.randrange(30, 95), rng.randrange(2, 10)
    if d == 0:
        expr = PYTHON[f]
        value = eval(
            expr,
            {
                "__builtins__": {
                    "sum": sum,
                    "min": min,
                    "max": max,
                    "sorted": sorted,
                    "abs": abs,
                    "set": set,
                    "map": map,
                    "int": int,
                    "str": str,
                }
            },
            {"x": x.copy()},
        )
        prompt = f"Python: x={x}\nprint({expr})"
    elif d == 1:
        query = (
            "WITH t(v) AS (VALUES "
            + ",".join(f"({v})" for v in x)
            + ") SELECT "
            + SQL[f]
            + " FROM t"
        )
        with closing(sqlite3.connect(":memory:")) as db:
            value = db.execute(query).fetchone()[0]
        prompt = "SQLite scalar result: " + query
    elif d == 2:
        value = eval(MATH[f], {"__builtins__": {"abs": abs}}, {"a": a, "b": b})
        prompt = f"With a={a} and b={b}, compute {MATH[f]} using integer arithmetic."
    elif d == 3:
        names = RECORDS[f]
        index = rng.randrange(3)
        fields = list(zip(names, x, strict=True))
        rng.shuffle(fields)
        prompt = (
            "Clinical register: "
            + ", ".join(f"{k} {v}" for k, v in fields)
            + f". Look up the {names[index]} number."
        )
        value = x[index]
        if f >= 8:
            # Distinct operations on administrative counts, with no medical advice.
            left, middle, right = names
            a_count, b_count, c_count = x
            operations = (
                ("largest count", max(x)),
                ("smallest count", min(x)),
                ("median count", sorted(x)[1]),
                ("total count", sum(x)),
                ("range of counts", max(x) - min(x)),
                (f"combined count for {left} and {right}", a_count + c_count),
                (
                    f"absolute difference between {middle} and {right}",
                    abs(b_count - c_count),
                ),
                (
                    f"count for {left} after transferring {middle} into it",
                    a_count + b_count,
                ),
            )
            request, value = operations[f - 8]
            prompt = (
                "Clinical register counts: "
                + ", ".join(f"{k} {v}" for k, v in fields)
                + f". Report the {request}."
            )
    else:
        p, q, r = (bool(rng.randrange(2)) for _ in range(3))
        env = {"__builtins__": {}, "p": p, "q": q, "r": r}
        pair = (BOOL[f], BOOL[(f + 5) % 16])
        truth = "/".join("yes" if eval(expr, env) else "nay" for expr in pair)
        prompt = f"Record {a * 100 + j}: p={p}, q={q}, r={r}. Evaluate {pair[0]} and then {pair[1]} (yes/nay each, separated by /)."
        return prompt, [
            truth,
            *sorted({"yes/yes", "yes/nay", "nay/yes", "nay/nay"} - {truth}),
        ]
    choices = [int(value)]
    while len(choices) < 4:
        v = int(value) + rng.randrange(-12, 13)
        if 0 <= v <= 999 and v not in choices:
            choices.append(v)
    return prompt + " Use three digits with leading zeros.", [
        f"{v:03d}" for v in choices
    ]


def generate(forms: range, n: int) -> list[Item]:
    rows = []
    for d in range(len(DOMAINS)):
        for f in forms:
            rng = Random(7000 + d * 100 + f)
            cases = prose(f, n, rng) if d == 5 else []
            while len(cases) < n:
                case = task(d, f, len(cases), rng)
                if all(t[0] != case[0] for t in cases):
                    cases.append(case)
            order = list(range(4)) * (n // 4)
            rng.shuffle(order)
            for (prompt, options), gold in zip(cases, order, strict=True):
                key = options.pop(0)
                rng.shuffle(options)
                options.insert(gold, key)
                rows.append(Item(d, f, prompt, tuple(" " + s for s in options), gold))
    return rows


def audit(parts: dict[str, list[Item]]) -> None:
    seen: set[str] = set()
    for rows in parts.values():
        for row in rows:
            if (
                len(set(row.choices)) != 4
                or len({len(s.encode()) for s in row.choices}) != 1
                or min(len(s.encode()) for s in row.choices) < 2
            ):
                raise ValueError("invalid alternatives")
            for alt in (False, True):
                prefix = row.prefix(alt)
                if prefix in seen:
                    raise ValueError("duplicate prompt")
                seen.add(prefix)
        if sum(i.gold == 0 for i in rows) * 4 != len(rows):
            raise ValueError("unbalanced positions")


def development() -> dict[str, list[Item]]:
    parts = {k: generate(*v) for k, v in OPEN.items()}
    audit(parts)
    return parts
