"""Admission uses probe scores and generated probe strings alone."""

import math
from collections import Counter
from collections.abc import Sequence

Row = tuple[float, ...]
Panel = list[list[Row]]


def pick(p: Row) -> int:
    return max(range(4), key=p.__getitem__)


def repetition(text: str) -> float:
    grams = [text[i : i + 4] for i in range(len(text) - 3)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def reject(values: Sequence[Row], strings: Sequence[str]) -> str:
    if (
        not values
        or len(values) != len(strings)
        or any(
            len(p) != 4
            or any(not math.isfinite(x) or x < 0 or x > 1 for x in p)
            or abs(sum(p) - 1) > 1e-8
            for p in values
        )
    ):
        return "invalid"
    if sum(map(repetition, strings)) > 0.5 * len(strings):
        return "repeat"
    if (
        sum(-x * math.log(x) for p in values for x in p if x) / len(values)
        > math.log(4) - 1e-5
    ):
        return "uniform"
    if max(Counter(map(pick, values)).values()) >= 0.98 * len(values):
        return "constant"
    return ""
