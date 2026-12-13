"""Deterministic Rosetta splits and constrained global transcript assignments."""

import random
from collections.abc import Iterator

SEED = 20260413


def blocks() -> list[list[int]]:
    rng = random.Random(SEED)
    even, odd = [list(range(c, 128, 2)) for c in (0, 1)]
    rng.shuffle(even)
    rng.shuffle(odd)
    return [rows[i:i + 16] for i in range(0, 64, 16) for rows in (even, odd)]


def partitions() -> Iterator[tuple[list[int], list[int]]]:
    groups = blocks()
    rng = random.Random(SEED)
    for i in range(0, 8, 2):
        test = groups[i] + groups[i + 1]
        remaining = sorted(set(range(128)) - set(test))
        pools = [[j for j in remaining if j % 2 == c] for c in (0, 1)]
        for pool in pools:
            rng.shuffle(pool)
        # Balance the nested 16, 32 and 64 row supports as well.
        train = [j for pair in zip(*pools, strict=True) for j in pair]
        yield train, test


def assignments(draws: int, size: int = 128) -> Iterator[list[int]]:
    """Row i receives target pi[i]. Draw zero retains the observed alignment."""
    groups = blocks() if size == 128 else [list(range(c, size, 2)) for c in (0, 1)]
    rng = random.Random(SEED + 1)
    yield list(range(size))
    for _ in range(draws):
        perm = list(range(size))
        for group in groups:
            targets = rng.sample(group, len(group))
            for i, target in zip(group, targets, strict=True):
                perm[i] = target
        yield perm
