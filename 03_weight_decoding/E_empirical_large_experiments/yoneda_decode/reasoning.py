"""Balanced 4-way symbolic transformations over a disjoint 8^3 = 512 input cube."""

import random
from collections.abc import Callable
from dataclasses import dataclass

from .protocol import SEED

CHOICES = (" 0", " 1", " 2", " 3")
PairFn = Callable[[int, int], int]
_BASES: tuple[tuple[str, PairFn], ...] = (
    ("linear_sum", lambda a, b: a + b),
    ("linear_diff", lambda a, b: a - b),
    ("weighted_2_1", lambda a, b: 2 * a + b),
    ("weighted_1_2", lambda a, b: a + 2 * b),
    ("product", lambda a, b: a * b),
    ("quadratic_a", lambda a, b: a * a + b),
    ("quadratic_b", lambda a, b: a + b * b),
    ("bitwise_xor", lambda a, b: a ^ b),
    ("bitwise_or_shift", lambda a, b: (a | b) + (a & 1)),
    ("maximum_plus_parity", lambda a, b: max(a, b) + (b & 1)),
    ("minimum_plus_parity", lambda a, b: min(a, b) + (a & 1)),
    ("abs_diff", lambda a, b: abs(a - b)),
    ("quotient_step", lambda a, b: (4 * a + b) // 3),
    ("modulo_five", lambda a, b: (3 * a + 2 * b) % 5),
    ("bitcount_mix", lambda a, b: (8 * a + b).bit_count() + a),
    ("quadratic_cross", lambda a, b: a * b + a + b),
)
_C_MAPS: tuple[tuple[str, Callable[[int], int]], ...] = (
    ("plus_c", lambda c: c),
    ("reflect_c", lambda c: (3 - (c % 4)) + (c // 4)),
)

Rule = Callable[[int, int, int], int]
RULES: dict[str, Rule] = {
    f"{b_name}_{c_name}": (
        lambda a, b, c, fn=fn, cm=cm: (fn(a, b) + cm(c)) % 4
    )
    for b_name, fn in _BASES
    for c_name, cm in _C_MAPS
}


def _partition_cube() -> tuple[
    tuple[tuple[int, int, int], ...],
    tuple[tuple[int, int, int], ...],
    tuple[tuple[int, int, int], ...],
]:
    cube = [(a, b, c) for a in range(8) for b in range(8) for c in range(8)]
    rng = random.Random(SEED)
    rng.shuffle(cube)
    return tuple(cube[:64]), tuple(cube[64:384]), tuple(cube[384:])


PROBE_TRIPLES, TRAIN_TRIPLES, TEST_TRIPLES = _partition_cube()


@dataclass(frozen=True)
class Example:
    prompt: str
    choices: tuple[str, ...]
    label: int


def examples(family: str | None) -> list[Example]:
    """Neutral prompt with canonical 4-digit choices and disjoint probe/train/test."""
    if family is None:
        return [
            Example(f"Transform: {a} {b} {c} ->", CHOICES, -1)
            for a, b, c in PROBE_TRIPLES
        ]
    rule = RULES[family]
    triples = TRAIN_TRIPLES + TEST_TRIPLES
    return [
        Example(f"Transform: {a} {b} {c} ->", CHOICES, rule(a, b, c))
        for a, b, c in triples
    ]
