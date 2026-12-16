"""Deterministic synthetic ASCII next-token tasks with disjoint record IDs."""

import random

import torch
from torch import Tensor

DOMAINS = ("math", "python", "sql", "logic", "state", "prose")
MIXES = ((0, 1), (0, 3), (1, 2), (2, 4), (3, 4), (4, 5))
TRAIN = tuple((i,) for i in range(6)) + MIXES
LENGTH = 48


def line(domain: int, r: random.Random) -> str:
    a, b, c = r.sample(range(10, 99), 3)
    x, y = r.sample(["ash", "ivy", "oak", "elm", "fir", "bay", "rye"], 2)
    return (
        f"{a} + {b} = {a + b}. {b} * {c} = {b * c}. {a} - {c} = {a - c}. ",
        f"def {x}({y}):\n    return {y} * {b} + {a}\n",
        f"SELECT {x} FROM {y} WHERE id = {a} ORDER BY {x}; ",
        f"{x} -> {y}. {x} is true. Therefore {y} is true. ",
        f"{x} has {a}. Give {b} to {y}. Now {x} has {a - b}. ",
        f"The {x} grew by the {y}. A bird sang in the {x}. ",
    )[domain]


def batch(
    role: int,
    start: int,
    n: int,
    domains: tuple[int, ...] = tuple(range(6)),
    device: str = "cuda",
) -> Tensor:
    if not (0 <= role < 1000 and 0 <= start < start + n <= 100000):
        raise ValueError("ID allocation")
    rows = []
    for i in range(start, start + n):
        uid = role * 100000 + i
        r = random.Random(uid)
        text = f"{(uid * 15485863 + 5381) % 100000000:08d} "
        while len(text) <= LENGTH:
            text += line(domains[i % len(domains)], r)
        rows.append(list(text[: LENGTH + 1].encode("ascii")))
    return torch.tensor(rows, device=device)
