"""Finite examples for The Behavioral Fingerprint.

The score, substitution and indexing checks use exact arithmetic. The
neighborhood checks use trigonometric functions and a 1e-12 tolerance.
The general arguments are in the paper. Python 3.10+ suffices.
"""

from fractions import Fraction as Q
from itertools import combinations, product
from math import cos, isclose, pi, sin


def distance(a, b):
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def scores(row, references):
    return tuple(distance(row, ref) for ref in references)


def row_distances(rows):
    return [[distance(s, t) for t in rows] for s in rows]


def circle() -> None:
    """Use rational points on the circle to avoid trigonometric roundoff."""
    e1, d = (Q(1), Q(1, 2)), (Q(1, 2), Q(1))
    for i in range(-80, 81):
        t = Q(i, 13)
        a, b = (1 - t * t) / (1 + t * t), 2 * t / (1 + t * t)
        x, y = a * a, (a + b) ** 2 / 2
        assert (x - e1[0]) ** 2 + (y - e1[1]) ** 2 == 1 - x
        assert (x - d[0]) ** 2 + (y - d[1]) ** 2 == 1 - y
        assert x * (1 - x) == (y - Q(1, 2)) ** 2
        assert y - Q(1, 2) == a * b
    assert distance((Q(1, 2), 0), d) == 1
    assert all(
        sum((s - t) ** 2 for s, t in zip(v, e1, strict=True)) == Q(1, 2)
        for v in (d, (Q(1, 2), Q(0)))
    )
    print(
        "161 rational directions satisfy both label-score identities and reconstruct the hidden kernel."
    )


def bias() -> None:
    """A joint ReLU network and its issued network agree exactly."""
    hits = 0
    for a, b, c, x, y in product(range(-3, 4), repeat=5):
        emitted = c + a * y
        assert max(0, a * y + b * x + c) == max(0, b * x + emitted)
        hits += 1
    print(hits, "exact bias substitutions passed.")


def index_bounds() -> None:
    """Enumerate tables, panels, and reference sets using the maximum norm."""
    levels = (-1, 0, 2)
    rows = list(product(levels, repeat=2))
    checked = decisive = 0
    for table in combinations(rows, 3):
        D = row_distances(table)
        for panel in [(0,), (1,), (0, 1)]:
            delta = 0 if len(panel) == 2 else max(abs(a - b) for a, b in table)
            F = [tuple(r[j] for j in panel) for r in table]
            P = row_distances(F)
            for n in (1, 2, 3):
                for Z in combinations(F, n):
                    indices = [scores(s, Z) for s in F]
                    rho = max(min(dist) for dist in indices)
                    R = row_distances(indices)
                    error = delta + rho
                    for i, j in combinations(range(3), 2):
                        assert R[i][j] <= P[i][j] <= D[i][j] <= P[i][j] + 2 * delta
                        assert D[i][j] <= R[i][j] + 2 * error
                    for u in range(3):
                        v, w = sorted(
                            (i for i in range(3) if i != u), key=lambda i: R[u][i]
                        )
                        if R[u][w] - R[u][v] > 2 * error:
                            assert D[u][v] < D[u][w]
                            decisive += 1
                    # Upper envelope for each scalar coordinate question.
                    for col in [0, 1]:
                        g = [row[col] for row in table]
                        p = [
                            min(g[j] + error + R[i][j] for j in range(3))
                            for i in range(3)
                        ]
                        assert distance(g, p) <= error
                        assert all(
                            abs(p[i] - p[j]) <= R[i][j]
                            for i, j in combinations(range(3), 2)
                        )
                    checked += 1
    assert decisive
    print(
        checked,
        "finite indexing cases and",
        decisive,
        "decisive nearest-neighbor comparisons passed.",
    )


def sharpness() -> None:
    for a, b in product(range(1, 13), range(13)):
        delta = Q(a, 7)
        rho = Q(b, 11)
        table = [(Q(0), Q(0)), (rho, rho + delta), (-rho, -rho - delta)]
        assert max(abs(s - t) for s, t in table) == delta
        indices = [scores((s,), [(0,)]) for s, t in table]
        assert indices[1] == indices[2] == (rho,)
        assert (table[1][1] - table[2][1]) / 2 == rho + delta
    print(
        "156 equality cases force the sum of the two radii, including zero reference radius."
    )


def neighborhood_cost(angles: list[float], edges: list[tuple[int, int]]) -> float:
    """Minimize the largest squared chord divided by four over all signs."""
    return min(
        max(
            (1 - signs[i] * signs[j] * cos(angles[i] - angles[j])) / 2
            for i, j in edges
        )
        for signs in product((-1, 1), repeat=len(angles))
    )


def neighborhoods() -> None:
    """Use actual reading distances to form each neighborhood graph."""
    for n in range(4, 13):
        for closed in (True, False):
            step = pi / n if closed else pi / (2 * (n - 1))
            angles = [i * step for i in range(n)]
            rows = [(cos(a) ** 2, cos(a - pi / 4) ** 2) for a in angles]
            radius = 2 * sin(step) / 3
            assert sin(step / 2) < radius
            edges = [
                (i, j)
                for i, j in combinations(range(n), 2)
                if sum((a - b) ** 2 for a, b in zip(rows[i], rows[j], strict=True))
                <= (2 * radius) ** 2
            ]
            path = [(i, i + 1) for i in range(n - 1)]
            assert set(edges) == set(path + ([(0, n - 1)] if closed else []))
            short_cost = sin(step / 2) ** 2
            expected = cos(step / 2) ** 2 if closed else short_cost
            assert isclose(neighborhood_cost(angles, edges), expected, abs_tol=1e-12)
            assert isclose(neighborhood_cost(angles, path), short_cost, abs_tol=1e-12)
    print("18 neighborhood graphs passed the exhaustive sign and closing-edge checks.")


if __name__ == "__main__":
    circle()
    bias()
    index_bounds()
    sharpness()
    neighborhoods()
