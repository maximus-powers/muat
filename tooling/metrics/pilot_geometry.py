"""Reproduce the support-only geometry checks in pilot-geometry.md."""

import json
import sys
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path

import numpy as np
import sympy as sp  # type: ignore[import-untyped]
from numpy.typing import NDArray
from safetensors import safe_open

Matrix = NDArray[np.float64]
PRIME = 2147483647
SUPPORT = {
    "vision": "820dc52ba34eb5f38040824266bf227e0b076ee097ced59468382d75b8feaf43",
    "text": "d5d2adccba50c2337fcf83db22c5c2dc1adc5a9427bfacd347cc3213ef08020b",
}
OVERLAYS = {
    "tiny": "bc5b8e96e558af32a6c7b9796f0f3417f01d497a28dd74f1d888773426621291",
    "olmoe": "0809d293796c776a471431e901156797d523e89014597f0c85d00f548322e552",
    "qwen": "3658c8c9ac45015665b81c90a0b68bd83dc405f8c6764a84bbcb1971bc1638a6",
}


def _mod(x: float) -> int:
    n, d = float(x).as_integer_ratio()
    return n * pow(d, -1, PRIME) % PRIME


def independent_columns(matrix: Matrix, *, differences: bool = False) -> list[int]:
    """Certify full row rank over the dyadics by a nonzero minor modulo an odd prime."""
    if not matrix.ndim == 2 or len(matrix) <= int(differences):
        raise ValueError("expected at least one row to certify")
    pivots: dict[int, list[int]] = {}
    chosen: list[int] = []
    rows = len(matrix) - int(differences)
    active = np.flatnonzero(np.any(matrix, axis=0))
    for index in active:
        v = [_mod(x) for x in matrix[:, index]]
        if differences:
            v = [(x - v[0]) % PRIME for x in v[1:]]
        for i, w in pivots.items():
            multiplier = v[i]
            v = [(x - multiplier * y) % PRIME for x, y in zip(v, w, strict=True)]
        pivot = next((i for i, x in enumerate(v) if x), None)
        if pivot is None:
            continue
        scale = pow(v[pivot], -1, PRIME)
        pivots[pivot] = [x * scale % PRIME for x in v]
        chosen.append(int(index))
        if len(chosen) == rows:
            return chosen
    raise ValueError("full rank inconclusive at this prime")


def _verify(data: bytes, digest: str) -> None:
    if sha256(data).hexdigest() != digest:
        raise ValueError("artifact does not match the recorded design")


def _gram(x: Matrix, *, center: bool = False) -> sp.Matrix:
    """Exact Gram matrix for stored binary values using one common denominator."""
    scale = max(float(v).as_integer_ratio()[1] for v in x.flat)
    integers = np.asarray([int(v * scale) for v in x.flat], dtype=object).reshape(
        x.shape
    )
    if center:
        integers = len(x) * integers - integers.sum(axis=0)
        scale *= len(x)
    return sp.Matrix((integers @ integers.T).tolist()) / (scale * scale)


def _enclose(estimate: float, exceeds: Callable[[sp.Rational], bool]) -> str:
    """Use a numerical guess only to propose endpoints, then prove both comparisons."""
    n = int(estimate * 10**6)
    if not exceeds(sp.Rational(n, 10**6)):
        n -= 1
    if not exceeds(sp.Rational(n, 10**6)) or exceeds(sp.Rational(n + 1, 10**6)):
        raise ArithmeticError("failed to verify the numerical bracket")
    return f"({n / 1e6:.6f}, {(n + 1) / 1e6:.6f}]"


def _max_sign_form(q: sp.Matrix) -> sp.Rational:
    """Maximize s.T @ q @ s over signs using exact integer branch and bound."""
    n = q.rows
    if n == 1:
        return sp.Rational(q[0, 0])
    scale = sp.ilcm(*(v.q for v in q))
    order = sorted(range(n), key=lambda i: q[i, i], reverse=True)
    w = [[int(scale * q[i, j]) for j in order] for i in order]
    # suffix[i] stores the optimum of the off-diagonal terms i <= j < k.
    # For any partial assignment, an upper bound on the remaining contribution
    # is the best suffix score plus the sum of absolute cross terms per vertex.
    suffix = [0] * (n + 1)

    def search(i: int, score: int, fields: list[int], best: int) -> int:
        if i == n:
            return max(score, best)
        if score + sum(map(abs, fields)) + suffix[i] <= best:
            return best
        preferred = 1 if fields[0] >= 0 else -1
        for sign in (preferred, -preferred):
            new_fields = [f + sign * w[i][j] for j, f in enumerate(fields[1:], i + 1)]
            best = search(i + 1, score + sign * fields[0], new_fields, best)
        return best

    for i in range(n - 2, -1, -1):
        # Fix the first sign to +1 by symmetry. Zero is a lower bound by averaging.
        suffix[i] = search(i + 1, 0, w[i][i + 1 :], 0)
    return sp.Rational(sum(w[i][i] for i in range(n)) + 2 * suffix[0], scale)


def _drop_one(gram: sp.Matrix) -> str:
    """For centered full affine rank targets with identifiable proportions."""
    mean = sp.ones(gram.rows, gram.rows) / gram.rows
    inverse = (gram + mean).inv() - mean
    reciprocal = _max_sign_form(inverse)
    return _enclose(float(reciprocal) ** (-0.5), lambda t: 1 > t**2 * reciprocal)


def _bridge(x: Matrix, y: Matrix, lower: float) -> None:
    """Exact real-arithmetic formulas on the frozen design, with 1/100 regularization."""
    m = len(x)
    gx = _gram(x, center=True)
    gy = _gram(y, center=True)
    print("30-coordinate exact minimum in", _drop_one(gy))
    lam = gx.trace() / (100 * m)
    residual = lam * (gx + lam * sp.eye(m)).inv()
    errors = (residual * gy * residual.T).diagonal()
    worst = max(errors)
    vertex = list(errors).index(worst)
    print(
        "regularized worst vertex",
        vertex,
        "error",
        _enclose(float(worst) ** 0.5, lambda t: worst > t**2),
    )
    # Delete the constant direction by restricting the centered form to x_m=0.
    c = sp.eye(m) - sp.ones(m, m) / m

    def exceeds(t: sp.Rational) -> bool:
        q = gy - m * t**2 * c
        return _positive(q[:-1, :-1])

    print("30-coordinate disjoint-mixture lower bound", _enclose(lower, exceeds))


def _positive(q: sp.Matrix) -> bool:
    """Positive definite exactly when symmetric elimination has positive pivots."""
    while q.rows:
        if q[0, 0] <= 0:
            return False
        q = q[1:, 1:] - q[1:, :1] * q[:1, 1:] / q[0, 0]
    return True


def audit(root: Path) -> None:
    plan = json.loads((root / "release/preregistration.json").read_text())
    if plan["panels"]["vision"]["support"] != list(range(32)):
        raise ValueError("expected the registered 32 support rows")
    panels: dict[str, Matrix] = {}
    for key, digest in SUPPORT.items():
        path = root / "input" / f"{key}-responses.safetensors"
        with safe_open(path, framework="numpy") as f:
            support = f.get_slice("responses")[:32]
        _verify(support.tobytes(), digest)
        panels[key] = support.astype(np.float64)
        columns = independent_columns(panels[key], differences=True)
        print(
            key,
            "independent differences",
            len(columns),
            "first/last",
            columns[0],
            columns[-1],
        )

    # Use the intrinsic Euclidean metric on zero-sum perturbations of the barycenter.
    centered = np.eye(32) - np.ones((32, 32)) / 32
    q = np.linalg.qr(centered[:, :31], mode="reduced")[0]
    a = panels["vision"][:, :31].T @ q
    b = panels["text"].T @ q
    weights = np.linalg.solve(a.T, b.T).T
    print(
        "31-coordinate witness",
        "condition",
        np.linalg.cond(a),
        "residual",
        np.linalg.norm(weights @ a - b, 2),
    )
    spectrum = np.linalg.svd(b, compute_uv=False)
    for r in (0, 10, 16, 30, 31):
        floor = float(spectrum[r]) if r < 31 else 0.0
        print(
            "dimension",
            r,
            "unit ball",
            floor,
            "simplex lower bound",
            floor / np.sqrt(32),
        )

    _bridge(panels["vision"], panels["text"], float(spectrum[-1] / np.sqrt(32)))

    for name, digest in OVERLAYS.items():
        path = root / "release" / f"{name}-overlay.safetensors"
        _verify(path.read_bytes(), digest)
        with safe_open(path, framework="numpy") as f:
            z = f.get_tensor("projected_keys").astype(np.float64)
            w = f.get_tensor("values").astype(np.float64)
        if z.shape[0] != 8 or w.shape[0] != 8:
            raise ValueError("expected eight edits")
        print(name, "minor columns", independent_columns(z), independent_columns(w))
        _overlay(z, w)


def _overlay(z: Matrix, w: Matrix) -> None:
    # The two thin QR factors preserve the nonzero singular values.
    small = np.linalg.qr(z.T, mode="r") @ np.linalg.qr(w.T, mode="r").T
    inverse = _gram(z).inv()
    values = _gram(w)
    sigma = float(np.linalg.svd(small, compute_uv=False)[-1])
    print(
        "best rank-seven operator error",
        _enclose(sigma, lambda t: _positive(values - t**2 * inverse)),
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
