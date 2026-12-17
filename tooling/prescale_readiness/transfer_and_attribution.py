"""Family holdouts, lineage randomization and paired intervention diagnostics."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._arrays import Array, finite

Indices = NDArray[np.int64]


def _labels(values: ArrayLike, n: int) -> np.ndarray:
    labels = np.asarray(values)
    if labels.shape != (n,) or labels.dtype.kind not in "iubUS":
        raise ValueError("expected one integer or string label per row")
    return labels


def _blocks(parents: np.ndarray, strata: ArrayLike | None) -> list[Indices]:
    groups = (
        np.zeros(len(parents), int) if strata is None else _labels(strata, len(parents))
    )
    buckets: dict[tuple[int, object], list[Indices]] = {}
    for parent in np.unique(parents):
        rows = np.flatnonzero(parents == parent)
        if len(np.unique(groups[rows])) != 1:
            raise ValueError("each lineage must belong to one exchangeability stratum")
        buckets.setdefault((len(rows), groups[rows[0]]), []).append(rows)
    exchangeable = [np.stack(rows) for rows in buckets.values() if len(rows) > 1]
    if not exchangeable:
        raise ValueError("no exchangeable lineage blocks of equal size")
    return exchangeable


def _shuffle(n: int, blocks: list[Indices], rng: np.random.Generator) -> Indices:
    ids = np.arange(n)
    for block in blocks:
        ids[block] = rng.permutation(block, axis=0)
    return ids


def lineage_permutation(
    parents: ArrayLike, rng: np.random.Generator, strata: ArrayLike | None = None
) -> Indices:
    """Move whole target blocks within strata, retaining row order in each block."""
    labels = _labels(parents, np.asarray(parents).size)
    return _shuffle(len(labels), _blocks(labels, strata), rng)


def _folds(labels: np.ndarray, rows: Indices) -> Iterator[tuple[Indices, Indices]]:
    for family in np.unique(labels[rows]):
        held = labels[rows] == family
        yield rows[~held], rows[held]


def _ridge_maps(x: Array, train: Indices, test: Indices, penalties: Array) -> Array:
    """Maps from training targets to predictions, one per penalty, with intercept."""
    mean, scale = x[train].mean(axis=0), x[train].std(axis=0)
    scale[scale == 0] = 1
    u, s, vt = np.linalg.svd((x[train] - mean) / scale, full_matrices=False)
    coordinates = ((x[test] - mean) / scale) @ vt.T
    shrinkage = s / (s**2 + penalties[:, None])
    maps = (coordinates * shrinkage[:, None, :]) @ u.T
    centered: Array = maps - maps.mean(axis=2, keepdims=True) + 1 / len(train)
    return centered


@dataclass(frozen=True)
class Transfer:
    r2: float
    baseline_sse: float
    sse: float
    penalties: tuple[float, ...]
    hits: int
    permutations: int
    p: float
    passed: bool


def grouped_transfer(
    features: ArrayLike,
    targets: ArrayLike,
    families: ArrayLike,
    parents: ArrayLike,
    *,
    strata: ArrayLike | None = None,
    penalties: Sequence[float] = (0.001, 0.1, 1, 10),
    permutations: int = 999,
    seed: int = 0,
) -> Transfer:
    """Pool held-family errors and retune the ridge on every permuted outcome."""
    x = finite(features, 2)
    values = np.asarray(targets)
    y = finite(values[:, None] if values.ndim == 1 else values, 2)
    n = len(x)
    family, parent = _labels(families, n), _labels(parents, n)
    grid = finite(penalties, 1)
    if len(y) != n or permutations < 1 or np.any(grid <= 0):
        raise ValueError("need aligned rows, positive penalties and permutations")
    if len(np.unique(family)) < 3:
        raise ValueError("nested validation needs at least three families")
    for label in np.unique(parent):
        if len(np.unique(family[parent == label])) != 1:
            raise ValueError("a parent lineage crosses held-out families")
    if not np.any(np.ptp(y, axis=0)):
        raise ValueError("targets have zero variance")
    blocks = _blocks(parent, strata)
    rng = np.random.default_rng(seed)
    # Reuse only feature-dependent operators. Each draw has its own inner SSE.
    indices = np.stack(
        [np.arange(n)] + [_shuffle(n, blocks, rng) for _ in range(permutations)]
    )
    sse = np.zeros(permutations + 1)
    baseline = np.zeros_like(sse)
    selected = []
    for train, test in _folds(family, np.arange(n)):
        outer = _ridge_maps(x, train, test, grid)
        inner = [
            (fit, val, _ridge_maps(x, fit, val, grid))
            for fit, val in _folds(family, train)
        ]
        for start in range(0, len(indices), 32):
            part = slice(start, start + 32)
            outcomes = y[indices[part]]
            error = np.zeros((len(outcomes), len(grid)))
            for fit, val, maps in inner:
                residual = maps @ outcomes[:, None, fit] - outcomes[:, None, val]
                error += np.sum(residual**2, axis=(2, 3))
            choice = error.argmin(axis=1)
            if start == 0:
                selected.append(float(grid[choice[0]]))
            truth = outcomes[:, test]
            predictions = outer[choice] @ outcomes[:, train]
            null = outcomes[:, train].mean(axis=1, keepdims=True)
            sse[part] += np.sum((truth - predictions) ** 2, axis=(1, 2))
            baseline[part] += np.sum((truth - null) ** 2, axis=(1, 2))
    scores = 1 - sse / baseline
    hits = int(np.count_nonzero(scores[1:] >= scores[0]))
    p = (1 + hits) / (1 + permutations)
    r2 = float(scores[0])
    return Transfer(
        r2,
        float(baseline[0]),
        float(sse[0]),
        tuple(selected),
        hits,
        permutations,
        p,
        r2 > 0 and p < 0.01,
    )


@dataclass(frozen=True)
class Gap:
    mean: float
    ci95: tuple[float, float]


def weight_bottleneck_gap(
    decoder: ArrayLike, emulator: ArrayLike, *, draws: int = 10000, seed: int = 0
) -> Gap:
    """Empirical diagnostic. Positive paired differences favor the emulator."""
    left, right = finite(decoder, 1), finite(emulator, 1)
    if left.shape != right.shape or len(left) < 2 or draws < 1:
        raise ValueError("need at least two aligned tasks and positive draws")
    delta = left - right
    rng = np.random.default_rng(seed)
    samples = np.empty(draws)
    for start in range(0, draws, 256):
        part = samples[start : start + 256]
        part[:] = rng.choice(delta, (len(part), len(delta))).mean(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return Gap(float(delta.mean()), (float(low), float(high)))


@dataclass(frozen=True)
class Attribution:
    attributed: tuple[bool, ...]
    flip_count: int
    attributed_count: int


def loeo(
    before: ArrayLike, after: ArrayLike, without: ArrayLike, desired: ArrayLike
) -> Attribution:
    """Attribute only base miss, full batch hit, and own omitted batch miss."""
    n = np.asarray(before).size
    start, full, goal = (_labels(v, n) for v in (before, after, desired))
    counterfactual = np.asarray(without)
    if not n or counterfactual.shape != (n, n):
        raise ValueError("expected a square edit-by-request counterfactual matrix")
    omitted = _labels(counterfactual.diagonal(), n)
    flips = (start != goal) & (full == goal)
    attributed = flips & (omitted != goal)
    return Attribution(
        tuple(attributed.tolist()), int(flips.sum()), int(attributed.sum())
    )
