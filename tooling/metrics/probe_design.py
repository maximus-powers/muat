"""Exact finite-panel recovery in the maximum norm. Read a JSON design on stdin."""

import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from decimal import Decimal
from fractions import Fraction
from itertools import combinations

Number = int | float | Decimal | Fraction
Rows = Sequence[Sequence[Number]]
Witness = tuple[int, int, int]


@dataclass(frozen=True)
class Assessment:
    """A behavioral feasibility test on the supplied targets and boxes only."""

    observation_error: Fraction
    lipschitz_error: Fraction
    minimum_lipschitz: Fraction | None
    limiting_pair: Witness | None
    minimum_lipschitz_pair: Witness | None
    required_probe_separation: Fraction | None
    meets_tolerance: bool


def _exact(x: Number) -> Fraction:
    if isinstance(x, bool) or not isinstance(x, (int, float, Decimal, Fraction)):
        raise TypeError("expected a real number")
    try:
        return Fraction(str(x))
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError("expected a finite number") from exc


def _matrix(rows: Rows) -> list[list[Fraction]]:
    if not isinstance(rows, Sequence) or not rows:
        raise ValueError("expected a nonempty matrix")
    result = []
    for row in rows:
        if not isinstance(row, Sequence) or not row or len(row) != len(rows[0]):
            raise ValueError("rows must have the same positive length")
        result.append([_exact(x) for x in row])
    return result


def assess(
    probes: Rows, targets: Rows, noise: Number, tolerance: Number, lipschitz: Number
) -> Assessment:
    """Use closed, equal-radius probe boxes and a non-strict tolerance.

    The limiting pair contains two zero-based rows and a target coordinate
    witnessing the error at the supplied slope. None for the minimum slope
    means that overlapping observations make the tolerance impossible.
    """
    z, t = _matrix(probes), _matrix(targets)
    eta, eps, slope = map(_exact, (noise, tolerance, lipschitz))
    if len(z) != len(t) or min(eta, eps, slope) < 0:
        raise ValueError("match row counts and use nonnegative budgets")
    obs = error = Fraction(0)
    required: Fraction | None = Fraction(0)
    witness: Witness | None = None
    slope_witness: Witness | None = None
    needed: Fraction | None = None
    for i, j in combinations(range(len(z)), 2):
        separation = max(abs(x - y) for x, y in zip(z[i], z[j], strict=True))
        gap = max(Fraction(0), separation - 2 * eta)
        delta = [abs(x - y) for x, y in zip(t[i], t[j], strict=True)]
        difference = max(delta)
        pair = (i, j, delta.index(difference))
        excess = difference - 2 * eps
        if not gap:
            obs = max(obs, difference / 2)
            if excess > 0 and required is not None:
                required = None
                slope_witness = pair
        elif required is not None and excess > required * gap:
            required = excess / gap
            slope_witness = pair
        bound = (difference - slope * gap) / 2
        if bound > error:
            error = bound
            witness = pair
            if error > eps and slope > 0:
                needed = 2 * eta + excess / slope
    return Assessment(
        observation_error=obs,
        lipschitz_error=error,
        minimum_lipschitz=required,
        limiting_pair=witness,
        minimum_lipschitz_pair=slope_witness,
        required_probe_separation=needed,
        meets_tolerance=error <= eps,
    )


def minimum_panel(
    catalog: Rows,
    targets: Rows,
    noise: Number,
    tolerance: Number,
    lipschitz: Number,
) -> tuple[int, ...] | None:
    """A smallest set of scalar columns meeting every pair constraint.

    Uses exact set cover for small finite designs. An empty tuple means
    a constant answer suffices. None means even the full panel fails.
    """
    z, t = _matrix(catalog), _matrix(targets)
    eta, eps, slope = map(_exact, (noise, tolerance, lipschitz))
    if len(z) != len(t) or min(eta, eps, slope) < 0:
        raise ValueError("match row counts and use nonnegative budgets")
    covers = [0] * len(z[0])
    required = 0
    for i, j in combinations(range(len(z)), 2):
        excess = max(abs(x - y) for x, y in zip(t[i], t[j], strict=True)) - 2 * eps
        if excess <= 0:
            continue
        if not slope:
            return None
        threshold = 2 * eta + excess / slope
        bit = required + 1
        required |= bit
        covered = False
        for k, (x, y) in enumerate(zip(z[i], z[j], strict=True)):
            if abs(x - y) >= threshold:
                covers[k] |= bit
                covered = True
        if not covered:
            return None
    if not required:
        return ()
    # Keep the first representative of each nonempty coverage pattern.
    unique: dict[int, int] = {}
    for column, mask in enumerate(covers):
        if mask:
            unique.setdefault(mask, column)
    for count in range(1, len(unique) + 1):
        for masks in combinations(unique, count):
            union = 0
            for mask in masks:
                union |= mask
            if union == required:
                return tuple(unique[mask] for mask in masks)
    raise AssertionError("each required pair was covered")


def main() -> None:
    """Keep decimal tokens exact and emit rational strings."""
    try:
        data = json.load(sys.stdin, parse_float=Decimal)
        result = assess(**data)
    except (ValueError, TypeError) as exc:
        raise SystemExit(f"Invalid design: {exc}") from exc
    print(json.dumps(asdict(result), default=str, indent=2))


if __name__ == "__main__":
    main()
