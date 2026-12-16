"""Paper 1 (6676e5fe), Proposition 1. Recovery from pairs."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from ._arrays import Array, finite

PANEL_SIZES = (16, 32, 64, 128, 256)


@dataclass(frozen=True)
class Separation:
    violations: tuple[tuple[int, int], ...]
    l_min: float
    exact_collisions: int
    numeric_overflow: bool = False


def _distances(value: ArrayLike) -> Array:
    d = finite(value, 2)
    if (
        d.shape[0] != d.shape[1]
        or np.any(d < 0)
        or np.any(d.diagonal())
        or not np.allclose(d, d.T, atol=1e-12, rtol=1e-12)
    ):
        raise ValueError("expected symmetric nonnegative distances and zero diagonal")
    return d


def separation(
    delta: ArrayLike,
    eps: float,
    *,
    panel: ArrayLike | None = None,
    features: ArrayLike | None = None,
    tol: float = 0,
) -> Separation:
    """Paper 1 (6676e5fe), Proposition 1. Treat gaps up to tol as zero."""
    if (panel is None) == (features is None):
        raise ValueError("provide either panel distances or features")
    if not np.isfinite([eps, tol]).all() or min(eps, tol) < 0:
        raise ValueError("eps and tol must be finite and nonnegative")
    d = _distances(delta)
    i, j = np.where(np.triu(d > 2 * eps, 1))
    if panel is not None:
        g = _distances(panel)
        if g.shape != d.shape:
            raise ValueError("panel and target distances must match")
        distances = g[i, j]
    else:
        assert features is not None  # Exactly one input was supplied.
        x = finite(features, 3)
        if len(x) != len(d):
            raise ValueError("feature and target counts must match")
        flat = x.reshape(len(x), -1)
        distances = np.empty(len(i))
        for start in range(0, len(i), 256):
            part = slice(start, start + 256)
            diff = flat[i[part]] - flat[j[part]]
            scale = np.max(np.abs(diff), axis=1, keepdims=True)
            np.divide(diff, scale, out=diff, where=scale > 0)
            distances[part] = scale[:, 0] * np.linalg.norm(diff, axis=1)
    bad = distances <= tol
    pairs = tuple(zip(i[bad].tolist(), j[bad].tolist(), strict=True))
    if pairs:
        return Separation(pairs, float("inf"), int(np.count_nonzero(distances == 0)))
    with np.errstate(over="ignore", divide="ignore"):
        ratios = (d[i, j] - 2 * eps) / distances
    return Separation((), float(ratios.max(initial=0)), 0, bool(np.isinf(ratios).any()))


def probe_subsets(
    features: ArrayLike,
    *,
    delta: ArrayLike | None = None,
    eps: float = 0,
    ridge: float = 1.0,
    sizes: tuple[int, ...] = PANEL_SIZES,
) -> dict[str, dict[int, tuple[int, ...]]]:
    """Rank whole probes by max-min separation or centered ridge leverage."""
    x = finite(features, 3)
    n, k, _ = x.shape
    if n < 2 or not np.isfinite([eps, ridge]).all() or eps < 0 or ridge <= 0:
        raise ValueError("need two subjects, nonnegative eps and positive ridge")
    if not sizes or min(sizes) < 1 or min(sizes) > k:
        raise ValueError("no requested panel size is feasible")
    feasible = sorted({s for s in sizes if s <= k})
    i, j = np.triu_indices(n, 1)
    if delta is not None:
        d = _distances(delta)
        if len(d) != n:
            raise ValueError("target and feature counts must match")
        keep = d[i, j] > 2 * eps
        i, j = i[keep], j[keep]
    # Accumulate squared distances per probe without a pairs x probes x d cube.
    gain = np.empty((k, len(i)))
    for p in range(k):
        diff = x[i, p] - x[j, p]
        gain[p] = np.einsum("ij,ij->i", diff, diff)
    total = np.zeros(len(i))
    order: list[int] = []
    remaining = np.ones(k, dtype=bool)
    energy = gain.sum(axis=1)
    for _ in range(max(feasible)):
        candidates = np.flatnonzero(remaining)
        worst = np.array([(total + gain[p]).min(initial=np.inf) for p in candidates])
        best = np.lexsort((candidates, -energy[candidates], -worst))[0]
        chosen = int(candidates[best])
        order.append(chosen)
        remaining[chosen] = False
        total += gain[chosen]

    design = (x - x.mean(axis=0)).reshape(n, -1)
    _, s, vt = np.linalg.svd(design, full_matrices=False)
    leverage = (s**2 / (s**2 + ridge)) @ (vt**2)
    scores = leverage.reshape(k, -1).sum(axis=1)
    designs = {"greedy": order, "leverage": np.argsort(-scores, kind="stable").tolist()}
    return {
        name: {m: tuple(indices[:m]) for m in feasible}
        for name, indices in designs.items()
    }
