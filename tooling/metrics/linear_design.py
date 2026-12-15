"""Exact decisions for scalar linear probes of a Euclidean unit ball (Paper 1)."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations

from tooling.metrics.probe_design import Number, Rows, _exact, _matrix

Vector = list[Fraction]
Matrix = list[Vector]


def _dot(x: Vector, y: Vector) -> Fraction:
    return sum((a * b for a, b in zip(x, y, strict=True)), Fraction())


def _subtract(x: Vector, basis: Matrix) -> Vector:
    """Orthogonal residual. No square roots or rank thresholds."""
    for v in basis:
        c = _dot(x, v) / _dot(v, v)
        x = [a - c * b for a, b in zip(x, v, strict=True)]
    return x


def _basis(rows: Matrix) -> Matrix:
    result: Matrix = []
    for row in rows:
        v = _subtract(row, result)
        if any(v):
            result.append(v)
    return result


def _positive_index(q: Matrix) -> int:
    """Positive eigenvalue count by exact congruence, including singular forms."""
    count = 0
    while q:
        pivot = next((i for i, row in enumerate(q) if row[i]), None)
        if pivot is None:
            # A nonzero off-diagonal entry yields a positive direction e_i ± e_j.
            pair = next(
                ((i, j) for i, row in enumerate(q) for j, x in enumerate(row) if x),
                None,
            )
            if pair is None:
                break
            i, j = pair
            q[i] = [x + y for x, y in zip(q[i], q[j], strict=True)]
            for row in q:
                row[i] += row[j]
            pivot = i
        d = q[pivot][pivot]
        count += int(d > 0)
        rest = [i for i in range(len(q)) if i != pivot]
        q = [[q[i][j] - q[i][pivot] * q[pivot][j] / d for j in rest] for i in rest]
    return count


def _above(b: Matrix, epsilon: Fraction) -> int:
    """Number of singular values strictly above epsilon, using the smaller Gram matrix."""
    rows = b if len(b) <= len(b[0]) else [list(col) for col in zip(*b, strict=True)]
    return _positive_index(
        [
            [_dot(x, y) - (epsilon**2 if i == j else 0) for j, y in enumerate(rows)]
            for i, x in enumerate(rows)
        ]
    )


def _rows(data: Rows, width: int) -> Matrix:
    rows = _matrix(data) if len(data) else []
    if rows and len(rows[0]) != width:
        raise ValueError("row length does not match the indicated space")
    return rows


@dataclass(frozen=True)
class Budget:
    """All three tests must hold for a uniform guarantee."""

    minimum_code_dimension: int
    probes_suffice: bool
    output_span_suffices: bool
    code_suffices: bool

    @property
    def feasible(self) -> bool:
        return self.probes_suffice and self.output_span_suffices and self.code_suffices


def assess_linear(
    probes: Rows,
    target: Rows,
    code_dimension: int,
    tolerance: Number,
    *,
    output_directions: Rows | None = None,
) -> Budget:
    """For readings Au and target Bu, test the closed Euclidean error threshold.

    Rows of output_directions span the allowed output subspace. None permits
    all directions. The continuous code and realization may both be designed.
    """
    eps = _exact(tolerance)
    if type(code_dimension) is not int or code_dimension < 0 or eps < 0:
        raise ValueError(
            "expected a nonnegative integer dimension and nonnegative tolerance"
        )
    b = _matrix(target)
    a = _basis(_rows(probes, len(b[0])))
    k = _above(b, eps)
    invisible = [_subtract(row, a) for row in b]
    span_ok = True
    if output_directions is not None:
        v = _basis(_rows(output_directions, len(b)))
        outside = [_subtract(list(col), v) for col in zip(*b, strict=True)]
        span_ok = _above(outside, eps) == 0
    return Budget(k, _above(invisible, eps) == 0, span_ok, code_dimension >= k)


def minimum_linear_panel(
    catalog: Rows, target: Rows, tolerance: Number
) -> tuple[int, ...] | None:
    """A smallest row subset for the observation term. Exponential, for small catalogs."""
    b = _matrix(target)
    eps = _exact(tolerance)
    full = assess_linear(catalog, b, len(b), eps)
    if not full.probes_suffice:
        return None
    for size in range(full.minimum_code_dimension, len(catalog)):
        for ids in combinations(range(len(catalog)), size):
            a = _basis([[_exact(x) for x in catalog[i]] for i in ids])
            if not _above([_subtract(row, a) for row in b], eps):
                return ids
    return tuple(range(len(catalog)))
