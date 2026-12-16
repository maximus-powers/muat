"""Marginal attribution by exact omission and refitting."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import isfinite
from statistics import mean

Evaluation = tuple[Sequence[bool], Sequence[float]]


@dataclass(frozen=True)
class Attribution:
    flips: tuple[bool, ...]
    causal: tuple[bool, ...]
    interference: tuple[float, ...]

    @property
    def batch_flip_rate(self) -> float:
        return mean(self.flips)

    @property
    def loeo_causal_flip_rate(self) -> float:
        return mean(self.causal)

    @property
    def cross_edit_interference(self) -> float:
        return mean(self.interference)


def attribute(
    size: int, evaluate: Callable[[tuple[int, ...]], Evaluation]
) -> Attribution:
    """Refit on supplied indices and score all original rows in original order.

    Return flips relative to the same base and target logits or probabilities.
    A causal flag indicates necessity conditional on the other edits.
    """
    if size < 1:
        raise ValueError("At least one edit is required")
    indices = tuple(range(size))

    def run(subset: tuple[int, ...]) -> tuple[tuple[bool, ...], tuple[float, ...]]:
        flips, scores = evaluate(subset)
        if len(flips) != size or len(scores) != size or not all(map(isfinite, scores)):
            raise ValueError("Expected a flip and a finite score for every edit")
        return tuple(map(bool, flips)), tuple(map(float, scores))

    full, scores = run(indices)
    causal, shifts = [], []
    for i in indices:
        omitted, values = run(indices[:i] + indices[i + 1 :])
        causal.append(full[i] and not omitted[i])
        other = [abs(scores[j] - values[j]) for j in indices if i != j]
        shifts.append(mean(other) if other else 0.0)
    return Attribution(full, tuple(causal), tuple(shifts))
