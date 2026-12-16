"""Commit opaque generation keys before constructing any prompt."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import product
from math import comb
from random import Random

import torch
from behavioral_algebra import build_hashed_split_spec

from clinical import recall
from executable import Recipe, python_code, sql_query

DOMAINS = (
    "python_algorithms",
    "sqlite_analytics",
    "symbolic_competition_math",
    "clinical_biomed_pharmacology",
    "formal_first_order_logic",
)
COUNTS = {"screen": 20, "probe": 40, "fit_unlabeled": 40, "val": 50, "heldout": 50}
Key = tuple[int, int]


def digest(x: str) -> str:
    return sha256(x.encode()).hexdigest()


def partition() -> dict[str, list[Key]]:
    out: dict[str, list[Key]] = {s: [] for s in COUNTS}
    for d in range(5):
        size = 2 if d == 3 else 1
        order = sorted(range(200 // size), key=lambda j: digest(f"panel/731/{d}/{j}"))
        indices = [j * size + t for j in order for t in range(size)]
        for split, count in COUNTS.items():
            out[split].extend((d, j) for j in indices[:count])
            indices = indices[count:]
    return out


def identity(key: Key) -> str:
    return digest(f"item/731/{key}")


def commitments() -> dict[str, str]:
    split = partition()
    groups = [
        split["screen"] + split["probe"],
        split["fit_unlabeled"],
        split["val"],
        split["heldout"],
    ]
    ids = [[identity(k) for k in group] for group in groups]
    rows = [torch.tensor(g, dtype=torch.int64) for g in groups]
    spec = build_hashed_split_spec(ids[0], ids[1], ids[2], ids[3], *rows)
    assert spec.hashes is not None
    return {
        name: digest("".join(map(identity, keys))) for name, keys in split.items()
    } | {"generation_rows": digest(str(spec.hashes))}


def contest(i: int) -> Recipe:
    family, t = divmod(i, 40)
    n = t + 5
    exact: Fraction | int
    paths: list[tuple[str, Fraction | int]]
    if family == 0:
        p = 53
        a = t + 2
        inv = pow(a, -1, p)
        b = n + 1
        question = f"Find the least nonnegative x satisfying {a}x + 3 = {b} (mod {p})."
        exact = (b - 3) * inv % p
        paths = [
            (
                f"Multiply both sides by the modular inverse {inv} after subtracting {k}. This gives x = {inv} * {b - k} mod {p}",
                inv * (b - k) % p,
            )
            for k in (3, 0, -3, 1)
        ]
    elif family == 1:
        question = f"How many committees of 3 can be chosen from {n} students if two particular students cannot serve together?"
        exact = comb(n, 3) - (n - 2)
        paths = [
            (
                f"There are C({n},3) choices before exclusion. Subtract {k} forbidden committees",
                comb(n, 3) - k,
            )
            for k in (n - 2, n - 1, n, 1)
        ]
    elif family == 2:
        question = f"The roots r and s of x^2 - {n}x + 3 = 0 are given. Find r^2 + s^2."
        exact = n * n - 6
        paths = [
            (
                f"By Vieta's formulas, r+s={n} and rs=3. Apply the identity (r+s)^2 {sign} {k}rs",
                n * n + (1 if sign == "+" else -1) * k * 3,
            )
            for sign, k in (("-", 2), ("+", 2), ("-", 1), ("+", 1))
        ]
    elif family == 3:
        question = (
            f"If a+b={2 * n + 3} and a-b=3, compute 1/a + 1/b as a reduced fraction."
        )
        exact = Fraction(1, n + 3) + Fraction(1, n)
        paths = [
            (
                f"Adding and subtracting gives a={a} and b={b}. Use (a+b)/(ab)",
                Fraction(a + b, a * b),
            )
            for a, b in [(n + 3, n), (n + 2, n + 1), (n + 4, n - 1), (n + 5, n - 2)]
        ]
    else:
        question = rf"For positive u,v with u+v={2 * n + 2} and uv={n * (n + 2)}, evaluate u/v + v/u."
        exact = Fraction(n * n + (n + 2) ** 2, n * (n + 2))
        paths = [
            (
                rf"Solving gives u={a}, v={b} up to order. Then (u^2+v^2)/(uv) = {a * a + b * b}/{a * b}",
                Fraction(a * a + b * b, a * b),
            )
            for a, b in [(n, n + 2), (n - 1, n + 3), (n - 2, n + 4), (n - 3, n + 5)]
        ]
    choices = [f" {method}. Thus the answer is {v}." for method, v in paths]
    results = dict(zip(choices, (v for _, v in paths), strict=True))
    return f"Problem: {question}\nSolution:", choices, lambda s: results[s] == exact


def logic(i: int) -> Recipe:
    family, t = divmod(i, 40)
    a, b, c = Random(500 + t).sample(
        [
            "foxes",
            "cats",
            "birds",
            "owls",
            "bears",
            "mice",
            "deer",
            "otters",
            "hares",
            "ibises",
            "bees",
            "cranes",
            "ducks",
            "wolves",
            "ants",
            "frogs",
            "dogs",
            "seals",
            "snails",
            "goats",
        ],
        3,
    )
    # Two witnesses suffice for countermodels to these monadic implications.
    premises = [
        f"All {a} are {b}. All {b} are {c}. Some {a} exist.",
        f"All {a} are {b}. No {b} are {c}. Some {a} exist.",
        f"Some {a} are {b}. All {b} are {c}.",
        f"Some {a} are {b}. No {b} are {c}.",
        f"No {a} are {b}. All {c} are {b}. Some {c} exist.",
    ]
    models = []
    for x, y, z in product(range(4), repeat=3):
        if (
            x & y == x and y & z == y and x != 0,
            x & y == x and not y & z and x != 0,
            bool(x & y) and y & z == y,
            bool(x & y) and not y & z,
            not x & y and z & y == z and z != 0,
        )[family]:
            models.append((x, z))
    assert models
    options = [
        f" All {a} are {c}.",
        f" No {a} are {c}.",
        f" Some {a} are {c}.",
        f" Some {a} are not {c}.",
        f" All {c} are {a}.",
        f" Some {c} are not {a}.",
    ]
    truth = [
        all(test for test in col)
        for col in zip(
            *[
                (
                    x & z == x,
                    not x & z,
                    bool(x & z),
                    bool(x & ~z),
                    x & z == z,
                    bool(z & ~x),
                )
                for x, z in models
            ],
            strict=True,
        )
    ]
    correct = options[truth.index(True)]
    wrong = [s for s, ok in zip(options, truth, strict=True) if not ok]
    return (
        f"In a universe of two objects, assume these premises. {premises[family]} It follows necessarily that",
        [correct] + Random(i).sample(wrong, 3),
        lambda s: s == correct,
    )


@dataclass(frozen=True)
class Query:
    prompt: str
    choices: tuple[str, ...]


@dataclass(frozen=True)
class Item:
    uid: str
    domain: int
    query: Query
    answer: int | None


@lru_cache(maxsize=1)
def _reserved() -> frozenset[Key]:
    return frozenset(partition()["heldout"])


def materialize(key: Key, *, labels: bool) -> Item:
    if key in _reserved():
        from collect import CLAIM

        if not CLAIM.is_file():
            raise PermissionError("Reserved generation keys require a single-use claim")
    d, i = key
    if d == 3:
        prompt, choices, correct = recall(i)

        def verify(candidate: str, /) -> bool:
            return candidate == correct
    else:
        prompt, choices, verify = {0: python_code, 1: sql_query, 2: contest, 4: logic}[
            d
        ](i)
    Random(identity(key)).shuffle(choices)
    if len(set(choices)) != 4:
        raise ValueError("Duplicate choice")
    answer = None
    if labels:
        (answer,) = [j for j, s in enumerate(choices) if verify(s)]
    return Item(identity(key), d, Query(prompt, tuple(choices)), answer)


def development() -> dict[str, list[Item]]:
    return {
        name: [materialize(k, labels=name != "fit_unlabeled") for k in keys]
        for name, keys in partition().items()
        if name != "heldout"
    }


def verify_content(
    parts: dict[str, list[Item]], reserved: list[Item] | None = None
) -> str:
    """Hash raw prompts. During development the fourth block contains commitments only."""
    groups = [parts["screen"] + parts["probe"], parts["fit_unlabeled"], parts["val"]]
    ids = [[x.uid for x in rows] for rows in groups]
    keys = [[digest(x.query.prompt) for x in rows] for rows in groups]
    if reserved is None:
        opaque = [identity(k) for k in partition()["heldout"]]
        ids.append(opaque)
        keys.append(opaque)
    else:
        ids.append([x.uid for x in reserved])
        keys.append([digest(x.query.prompt) for x in reserved])
    rows_hashes = [
        torch.tensor([list(bytes.fromhex(key)) for key in values], dtype=torch.uint8)
        for values in keys
    ]
    spec = build_hashed_split_spec(ids[0], ids[1], ids[2], ids[3], *rows_hashes)
    return digest(str(spec.hashes))
