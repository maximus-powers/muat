"""Public byte coordinates and role-separated procedural language."""

import random
from functools import lru_cache
from typing import NamedTuple

import torch
from torch import Tensor

from canonicalize import Shape, Weights, logits

POOL = (
    Shape(2, 64, 192, 2, 2, 256),
    Shape(3, 96, 256, 4, 2, 384),
    Shape(4, 128, 384, 4, 4, 512),
    Shape(6, 96, 288, 3, 1, 256),
    Shape(4, 160, 480, 4, 2, 640),
)
SCARCE = Shape(5, 128, 320, 4, 2, 448)
OPEN = Shape(3, 112, 304, 7, 1, 416)
DOMAINS = (
    "sum",
    "product",
    "larger",
    "smaller",
    "difference",
    "parity",
    "greater",
    "equal",
)


class Subject(NamedTuple):
    a: Shape
    seed: int
    domain: int


def development() -> dict[str, list[Subject]]:
    return {
        "pool": [
            Subject(a, 1000 + 100 * j + i, i % 8)
            for j, a in enumerate(POOL)
            for i in range(40)
        ],
        "native": [Subject(SCARCE, 2000 + i, i) for i in range(6)],
        "users": [Subject(SCARCE, 3000 + i, i % 8) for i in range(16)],
        "foreign": [Subject(POOL[i % 5], 4000 + i, (i + 3) % 8) for i in range(16)],
    }


@lru_cache(None)
def vocab(size: int) -> tuple[bytes, ...]:
    base = [bytes([i]) for i in range(256)]
    pairs = [bytes((x, y)) for x in range(97, 123) for y in range(97, 123)]
    random.Random(size).shuffle(pairs)
    if not 256 <= size <= 932:
        raise ValueError("Unsupported pair inventory")
    return tuple(base + pairs[: size - 256])


@lru_cache(None)
def ranks(size: int) -> dict[bytes, int]:
    return {t: i for i, t in enumerate(vocab(size)) if i >= 256}


def encode(text: str, size: int) -> list[int]:
    data = text.encode()
    pairs = ranks(size)
    # Non-overlapping pair merges, resolved by BPE rank.
    tokens = dict(enumerate(data))
    for rank, i in sorted(
        (pairs[data[i : i + 2]], i)
        for i in range(len(data) - 1)
        if data[i : i + 2] in pairs
    ):
        if i in tokens and i + 1 in tokens and tokens[i] < 256 and tokens[i + 1] < 256:
            tokens[i] = rank
            del tokens[i + 1]
    return list(tokens.values())


def prose(role: int, i: int) -> str:
    r = random.Random((role << 32) + i)
    name, friend = r.sample(
        [
            "Ada",
            "Rose",
            "John",
            "Nina",
            "Mary",
            "David",
            "Lucy",
            "Mark",
            "James",
            "Alice",
            "Nora",
            "Henry",
        ],
        2,
    )
    where = r.choice(
        ["garden", "harbor", "station", "river", "forest", "village", "lake", "market"]
    )
    what = r.choice(
        [
            "red kite",
            "little boat",
            "wooden box",
            "map",
            "new book",
            "brass key",
            "blue scarf",
        ]
    )
    time = r.choice(
        [
            "At dawn",
            "One morning",
            "After lunch",
            "On Tuesday",
            "Before dinner",
            "Last summer",
        ]
    )
    action = r.choice(["found", "lost", "carried", "saw", "remembered", "brought"])
    end = r.choice(
        [
            "The sun was low and the air was still.",
            "It was nearly time to go home.",
            "A cold wind swept the road.",
            "They walked back together in the rain.",
            "For a moment the world was quiet.",
        ]
    )
    return r.choice(
        [
            f"{time}, {name} went to the {where} with {friend}. They {action} a {what}. {end}",
            f"{name} {action} a {what} near the {where}. {time}, {friend} came to visit. {end}",
            f"{time}, {friend} asked about the {what}. {name} had left it at the {where}. {end}",
        ]
    )


def task(role: int, i: int, domain: int) -> tuple[str, int]:
    r = random.Random(1000003 * role + i)
    x, y = r.randrange(10), r.randrange(10)
    v = (
        x + y,
        x * y,
        max(x, y),
        min(x, y),
        abs(x - y),
        x % 2,
        int(x > y),
        int(x == y),
    )[domain]
    return f"{role:02d}{i:05d} {chr(65 + domain)} {x} {y} =", 48 + v % 10


def panel(
    role: int, n: int, device: str, domain: int | None = None
) -> tuple[Tensor, Tensor]:
    rows = [task(role, i, i % 8 if domain is None else domain) for i in range(n)]
    # '=' cannot be part of a merge. This makes every query a healed byte boundary.
    return (
        torch.tensor([list(s.encode()) for s, _ in rows], device=device),
        torch.tensor([y for _, y in rows], device=device),
    )


def gauge_probes(device: str) -> Tensor:
    rng = random.Random(6271)
    # No adjacent lower-case bytes, so all native tokenizers share these positions.
    return torch.tensor(
        [
            [
                rng.randrange(32, 97) if j % 2 == 0 else rng.randrange(32, 127)
                for j in range(14)
            ]
            for _ in range(384)
        ],
        device=device,
    )


@lru_cache(None)
def projection(size: int, device: str) -> Tensor:
    return torch.nn.functional.one_hot(
        torch.tensor([s[0] for s in vocab(size)], device=device), 256
    ).float()


def response(w: Weights, a: Shape, x: Tensor) -> Tensor:
    return logits(w, a, x)[:, -1].softmax(-1) @ projection(a.vocab, str(x.device))


@lru_cache(None)
def prose_rows(size: int, role: int, n: int, device: str) -> Tensor:
    return torch.tensor(
        [encode(prose(role, i), size)[:49] for i in range(n)], device=device
    )
