"""Equal-lineage summaries and scalar calibration for training folds."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from math import fsum, sqrt


def lineage_weights(groups: Sequence[str]) -> list[float]:
    """Each lineage has the same mass, with total mass one."""
    counts = Counter(groups)
    if not counts:
        raise ValueError("at least one lineage is required")
    return [1.0 / (len(counts) * counts[g]) for g in groups]


def summarize(values: Sequence[float], groups: Sequence[str]) -> dict:
    rows = defaultdict(list)
    for group, value in zip(groups, values, strict=True):
        rows[group].append(value)
    means = {g: fsum(v) / len(v) for g, v in rows.items()}
    return {
        "lineage_mean": fsum(means.values()) / len(means),
        "row_mean": fsum(values) / len(values),
        "per_group": means,
    }


def row_losses(ratios: Sequence[float], cosines: Sequence[float], gain: float):
    """Normalized squared action errors at one common gain."""
    return [
        1 - 2 * (gain * r) * c + (gain * r) ** 2
        for r, c in zip(ratios, cosines, strict=True)
    ]


def oracle_bounds(ratios: Sequence[float], cosines: Sequence[float]):
    """Best possible error if each training row could choose its own gain."""
    return [
        1 - max(c, 0.0) ** 2 if r > 0 else 1.0
        for r, c in zip(ratios, cosines, strict=True)
    ]


def shared_gain(
    ratios: Sequence[float], cosines: Sequence[float], groups: Sequence[str]
) -> float:
    """Nonnegative minimizer of the lineage-averaged training OOF loss."""
    weights = lineage_weights(groups)
    denom = fsum(w * r**2 for w, r in zip(weights, ratios, strict=True))
    numer = fsum(
        w * r * c for w, r, c in zip(weights, ratios, cosines, strict=True)
    )
    return max(0.0, numer / denom) if denom > 1e-30 else 0.0


def rms_gain(
    predicted: Sequence[float], targets: Sequence[float], groups: Sequence[str]
) -> float:
    """Restore training RMS action norm without using directional agreement."""
    weights = lineage_weights(groups)

    def rms(norms):
        return sqrt(fsum(w * n**2 for w, n in zip(weights, norms, strict=True)))

    return rms(targets) / max(rms(predicted), 1e-30)
