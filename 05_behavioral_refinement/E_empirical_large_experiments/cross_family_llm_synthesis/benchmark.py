"""Split assignment precedes materialization. Development has no held-out oracle."""

from __future__ import annotations

import ast
import math
import random
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256

DOMAINS = ("python_code", "sql_query", "symbolic_math", "prose_factual")
COUNTS = {"screen": 16, "probe": 24, "fit": 48, "val": 24, "heldout": 48}


def digest(text: str) -> str:
    return sha256(text.encode()).hexdigest()


def partition() -> dict[str, list[tuple[str, int]]]:
    parts: dict[str, list[tuple[str, int]]] = {s: [] for s in COUNTS}
    for domain in DOMAINS:
        ids = sorted(range(160), key=lambda i: digest(f"synthesis/{domain}/{i}"))
        if domain == "prose_factual":
            ids = [4 * j + k for j in ids if j < 40 for k in range(4)]
        offset = 0
        for name, n in COUNTS.items():
            parts[name].extend((domain, i) for i in ids[offset : offset + n])
            offset += n
    return parts


@dataclass(frozen=True)
class Query:
    domain: str
    prompt: str
    choices: tuple[str, ...]


@dataclass(frozen=True)
class Item:
    query: Query
    a_star: int
    verify: Callable[[str], bool]


def strip(items: list[Item]) -> list[Query]:
    return [i.query for i in items]


def build(domain: str, i: int) -> Item:
    prompt, choices, verify = GENERATORS[domain](i)
    random.Random(digest(f"order/{domain}/{i}")).shuffle(choices)
    passed = [j for j, c in enumerate(choices) if verify(c)]
    if len(set(choices)) != 4 or len(passed) != 1:
        raise ValueError((domain, i, passed))
    return Item(Query(domain, prompt, tuple(choices)), passed[0], verify)


def development() -> dict[str, list[Item]]:
    return {
        s: [build(*key) for key in ids]
        for s, ids in partition().items()
        if s != "heldout"
    }


Recipe = tuple[str, list[str], Callable[[str], bool]]


def python_code(i: int) -> Recipe:
    family, t = divmod(i, 20)
    n = t + 2
    cases = [
        list(x)
        for x in ((1, 2, 3, 4), (3, 1, 2), (0, 1, 1, 2), (5, 0, 2, 3, 5), (2, 2, 1, 4))
    ]
    specs: list[tuple[str, str, tuple[str, ...], Callable[[list[int]], int]]] = [
        (
            "Evaluate coefficients in descending order at n.",
            "v = 0\n    for x in xs:\n        v = @\n    return v",
            ("v*n+x", "v+n*x", "v*n-x", "v*(n+1)+x"),
            lambda a: sum(x * n**j for j, x in enumerate(reversed(a))),
        ),
        (
            "Count nonempty contiguous windows whose sum is at most n.",
            "return sum(sum(xs[j:k]) @ for j in range(len(xs)) for k in range(j+1,len(xs)+1))",
            ("<= n", "> n", "<= -n", "== n"),
            lambda a: sum(
                sum(a[j:k]) <= n for k in range(1, len(a) + 1) for j in range(k)
            ),
        ),
        (
            "Return n raised to the sum of xs modulo 101.",
            "v = 1\n    for x in xs:\n        v = (v * pow(n, @, 101)) % 101\n    return v",
            ("x", "x+1", "2*x", "x+2"),
            lambda a: pow(n, sum(a), 101),
        ),
        (
            "Treat alternating entries as run lengths and values. Sum decoded values plus n. Ignore incomplete pairs.",
            "return n + sum(@ for x,y in zip(xs[::2],xs[1::2]))",
            ("x*y", "x+y", "x-y", "x*x"),
            lambda a: n + sum(a[j] * a[j + 1] for j in range(0, len(a) - 1, 2)),
        ),
        (
            "Return the maximum prefix sum including the empty prefix, after subtracting n from each element.",
            "s = best = 0\n    for x in xs:\n        s += @\n        best = max(best, s)\n    return best",
            ("x-n", "x+n", "n-x", "x"),
            lambda a: max(sum(a[:j]) - j * n for j in range(len(a) + 1)),
        ),
        (
            "Sum the digits at even zero-based positions in base n, starting at the units digit, across all inputs.",
            "s = 0\n    for x in xs:\n        while x:\n            s += @\n            x //= n*n\n    return s",
            ("x%n", "x//n", "x%n+1", "(x//n)%n"),
            lambda a: sum(x // (n**j) % n for x in a for j in range(0, 16, 2)),
        ),
        (
            "Return the number of inversions plus n.",
            "return n + sum(x @ y for j,x in enumerate(xs) for y in xs[j+1:])",
            (">", ">=", "<", "=="),
            lambda a: n + sum(a[j] > a[k] for k in range(len(a)) for j in range(k)),
        ),
        (
            "Return the rolling checksum starting at n. Multiply by 31 and add each entry, reducing modulo 997.",
            "v = n\n    for x in xs:\n        v = (@) % 997\n    return v",
            ("31*v+x", "31*v-x", "31*x+v", "30*v+x"),
            lambda a: (
                (n * 31 ** len(a) + sum(x * 31**j for j, x in enumerate(reversed(a))))
                % 997
            ),
        ),
    ]
    desc, body, options, reference = specs[family]
    prompt = f'def solve(xs):\n    """{desc}"""\n    n = {n}\n'
    choices = ["    " + body.replace("@", op) + "\n" for op in options]
    checks = [(x, reference(x)) for x in cases + [[n, n + 1, n * n, 1]]]

    def verify(c: str) -> bool:
        # Only internally generated bounded templates are executable.
        if c not in choices:
            return False
        tree = ast.parse(prompt + c)
        safe = {
            "pow": pow,
            "range": range,
            "len": len,
            "sum": sum,
            "max": max,
            "zip": zip,
            "enumerate": enumerate,
        }
        scope: dict[str, object] = {"__builtins__": safe}
        exec(compile(tree, "<candidate>", "exec"), scope)  # noqa: S102 - allowlisted templates only
        fn = scope["solve"]
        assert callable(fn)
        results = [fn(list(x)) == expected for x, expected in checks]
        return all(results)

    return prompt, choices, verify


def sql_query(i: int) -> Recipe:
    family, t = divmod(i, 40)
    parent, child, field = [
        ("customers", "orders", "amount"),
        ("sensors", "readings", "value"),
        ("courses", "enrollments", "score"),
        ("warehouses", "shipments", "units"),
    ][family]
    threshold = 5 + t
    rows = [(k, threshold + d) for k in range(1, 8) for d in range(-2, k + 1)]
    limit = 2 + t % 4
    prompt = f"-- {parent}(id), {child}(owner, {field}). For each id with at least {limit} entries of {field} >= {threshold}, list id and sum of qualifying values in ascending id order.\nSELECT"
    choices = [
        f" p.id, {agg}(c.{field}) FROM {parent} p JOIN {child} c ON p.id=c.owner WHERE c.{field} {op} {threshold} GROUP BY p.id HAVING COUNT(*) {bound} {limit} ORDER BY p.id;"
        for agg, op, bound in (
            ("SUM", ">=", ">="),
            ("SUM", ">", ">="),
            ("MAX", ">=", ">="),
            ("SUM", ">=", ">"),
        )
    ]
    expected = []
    for k in range(1, 8):
        selected = [v for owner, v in rows if k == owner and v >= threshold]
        if len(selected) >= limit:
            expected.append((k, sum(selected)))

    def verify(c: str) -> bool:
        if c not in choices:
            return False
        db = sqlite3.connect(":memory:")
        try:
            db.executescript(
                f"CREATE TABLE {parent}(id INTEGER); CREATE TABLE {child}(owner INTEGER, {field} INTEGER);"
            )
            db.executemany(
                f"INSERT INTO {parent} VALUES (?)", [(k,) for k in range(1, 8)]
            )
            db.executemany(f"INSERT INTO {child} VALUES (?,?)", rows)
            return db.execute(prompt + c).fetchall() == expected
        finally:
            db.close()

    return prompt, choices, verify


def symbolic_math(i: int) -> Recipe:
    steps: list[tuple[str, int | Fraction]]
    family, t = divmod(i, 32)
    n = t + 6
    if family == 0:
        question = f"Evaluate 3 * ({n} + 4) - 5."
        exact = Fraction(3 * n + 7)
        steps = [
            (f"Expand to 3*{n} + {d}, then subtract 5.", 3 * n + d - 5)
            for d in (12, 4, -12, 10)
        ]
    elif family == 1:
        question = f"Solve x+y={n + 5}, x-y={n - 1} for x."
        exact = Fraction(n + 2)
        steps = [
            (f"Adding eliminates y. Thus 2x = {v}, so divide by two.", Fraction(v, 2))
            for v in (2 * n + 4, 6, 2 * n + 6, 2 * n + 2)
        ]
    elif family == 2:
        question = f"Find the least nonnegative residue of x if 3x + 2 = {n} (mod 17)."
        exact = Fraction((n - 2) * pow(3, -1, 17) % 17)
        steps = [
            (f"The inverse of 3 is 6. Reduce 6 times {v} modulo 17.", 6 * v % 17)
            for v in (n - 2, n + 2, n - 1, n)
        ]
    elif family == 3:
        question = f"How many unordered pairs can be drawn from {n} objects without replacement?"
        exact = Fraction(math.comb(n, 2))
        steps = [
            (
                f"Count {n} times {v} ordered draws and divide by {d}.",
                Fraction(n * v, d),
            )
            for v, d in ((n - 1, 2), (n + 1, 2), (n - 1, 1), (n, 2))
        ]
    else:
        question = f"Simplify {n}/6 + 1/4."
        exact = Fraction(n, 6) + Fraction(1, 4)
        steps = [
            (
                f"Use denominator 12. Combine numerators to get {v}, then reduce.",
                Fraction(v, 12),
            )
            for v in (2 * n + 3, 2 * n - 3, n + 1, 2 * n + 1)
        ]
    choices = [f" {step} Answer: {value}" for step, value in steps]
    return (
        question,
        choices,
        lambda c: c in choices and Fraction(c.split("Answer: ")[1]) == exact,
    )


FACTS = [
    ("the capital of France", "Paris Tokyo Cairo Seoul"),
    ("the capital of Japan", "Tokyo Seoul Paris Cairo"),
    ("the capital of Egypt", "Cairo Paris Tokyo Seoul"),
    ("the capital of South Korea", "Seoul Cairo Tokyo Paris"),
    ("the capital of Italy", "Rome Oslo Lima Bern"),
    ("the capital of Norway", "Oslo Lima Bern Rome"),
    ("the capital of Peru", "Lima Rome Bern Oslo"),
    ("the capital of Austria", "Vienna Madrid Lisbon Dublin"),
    ("the capital of Spain", "Madrid Dublin Lisbon Vienna"),
    ("the capital of Ireland", "Dublin Vienna Madrid Lisbon"),
    ("the year of the first crewed Moon landing", "1969 1961 1972 1957"),
    ("the year the Berlin Wall fell", "1989 1991 1987 1990"),
    ("the year the United Nations was founded", "1945 1919 1944 1948"),
    ("the year of the Battle of Hastings", "1066 1166 1065 1067"),
    ("the year of the French Revolution's outbreak", "1789 1776 1799 1804"),
    ("the year of the first modern Olympic Games", "1896 1900 1892 1904"),
    ("the year the Titanic sank", "1912 1914 1911 1913"),
    ("the year of the first human spaceflight", "1961 1957 1969 1962"),
    ("the year the Magna Carta was first sealed", "1215 1251 1315 1205"),
    ("the year Apollo 13 launched", "1970 1969 1971 1972"),
    ("the chemical symbol for iron", "Fe Cu Ag Au"),
    ("the chemical symbol for gold", "Au Ag Al Ar"),
    ("the chemical symbol for silver", "Ag Au Si Sn"),
    ("the chemical symbol for sodium", "Na Ni Ne Nb"),
    ("the chemical symbol for potassium", "K P S N"),
    ("the chemical symbol for lead", "Pb Pd Pt Po"),
    ("the atomic number of oxygen", "8 6 7 9"),
    ("the atomic number of carbon", "6 7 8 9"),
    ("the atomic number of neon", "10 11 12 13"),
    ("the atomic number of silicon", "14 12 16 18"),
    ("the SI unit symbol for force", "N J W V"),
    ("the SI unit symbol for power", "W J V N"),
    ("the SI unit symbol for energy", "J W N A"),
    ("the SI unit symbol for electric current", "A V W C"),
    ("the SI unit symbol for electric charge", "C A J V"),
    ("the SI unit symbol for frequency", "Hz Pa Wb Gy"),
    ("the SI unit symbol for pressure", "Pa Hz Gy Wb"),
    ("the SI unit symbol for magnetic flux", "Wb Pa Hz Gy"),
    ("the SI unit symbol for absolute temperature", "K J W N"),
    ("the SI unit symbol for electric potential difference", "V W J C"),
]


def factual(i: int) -> Recipe:
    index, variant = divmod(i, 4)
    subject, values = FACTS[index]
    prompt = [
        "A reference book lists",
        "A student correctly identifies",
        "The museum guide gives",
        "The answer key records",
    ][variant] + f" {subject} as"
    choices = [f" {v}." for v in values.split()]
    correct = choices[0]
    assert len({len(c.encode()) for c in choices}) == 1
    return prompt, choices, lambda c: c == correct


GENERATORS = {
    "python_code": python_code,
    "sql_query": sql_query,
    "symbolic_math": symbolic_math,
    "prose_factual": factual,
}

ANCHORS = [
    f"{opening} {closing}"
    for opening in (
        "The tide gauge records water levels every hour.",
        "The archive stores a copy of each original letter.",
        "A technician checks the calibration before each run.",
        "The weather station measures wind at two heights.",
        "The library maintains an index of regional maps.",
        "The field crew marks each plot with a numbered stake.",
        "The instrument reports the average over one minute.",
        "The survey team collects anonymous responses.",
    )
    for closing in (
        "A short note explains the procedure.",
        "The records are available for comparison.",
        "Each entry includes a date and a location.",
        "The team checks for missing observations.",
        "An annual report describes the changes.",
        "A second reader reviews the notes.",
        "The results are stored in a separate folder.",
        "The printed summary includes a small table.",
    )
]


def length_only_baseline(items: list[Item]) -> float:
    prose = [item for item in items if item.query.domain == "prose_factual"]
    expected = 0.0
    for item in prose:
        lengths = [len(c.encode()) for c in item.query.choices]
        shortest = min(lengths)
        if lengths[item.a_star] == shortest:
            expected += 1 / lengths.count(shortest)
    return expected / len(prose)
