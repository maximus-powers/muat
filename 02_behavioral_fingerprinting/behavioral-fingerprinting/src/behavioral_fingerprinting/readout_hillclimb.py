"""Fold-local readouts for model panels with repeated parent lineages."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.special import softmax, xlogy  # type: ignore[import-untyped]

from .probe_saturation import contrasts

RANKS = (4, 8, 16, 32, 64)
PENALTIES = 10.0 ** np.arange(-4, 4)


def targets(
    loss: NDArray[Any], answers: NDArray[Any]
) -> tuple[dict[str, Any], NDArray[Any]]:
    """Study layout: eight domains, twelve templates each, eight instances each."""
    if loss.shape[1:] != (768, 4) or answers.shape != (768,):
        raise ValueError("Expected the 768-item study bank")
    idx = np.arange(768).reshape(8, 96)[:, 64:].ravel()
    test = loss[:, idx]
    accuracy = (test.argmin(-1) == answers[idx]).reshape(len(loss), 8, 2, 16)
    correct = test[:, np.arange(256), answers[idx]].reshape(len(loss), 8, 32)
    domain = correct.mean(-1)
    return {
        "T1_accuracy_8d": accuracy.mean((2, 3)),
        "T2_relative_domain_nll_8d": domain - correct.mean((1, 2))[:, None],
        "T3_item_contrasts_768d": contrasts(test).reshape(len(loss), -1),
        "uncentered_domain_nll_8d": domain,
    }, accuracy.mean(-1)


def features(loss: NDArray[Any], answers: NDArray[Any] | None = None) -> NDArray[Any]:
    """Rows are models. Supply observation keys only for the calibrated diagnostic."""
    n, k, _ = loss.shape
    contrasts(loss)
    residual = loss - loss.mean(2, keepdims=True)
    residual -= residual.mean(1, keepdims=True)
    prob = softmax(-loss, axis=2)
    ordered = np.sort(loss, axis=2)
    parts = [
        residual.reshape(n, -1),
        -xlogy(prob, prob).sum(2),
        ordered[..., 1] - ordered[..., 0],
        loss.mean((1, 2))[:, None],
        loss.std((1, 2))[:, None],
        np.quantile(loss, [0.05, 0.25, 0.5, 0.75, 0.95], axis=(1, 2)).T,
    ]
    if answers is not None:
        if k % 8 or answers.shape != (k,):
            raise ValueError("Expected eight contiguous, balanced observation domains")
        correct = loss[:, np.arange(k), answers]
        wrong = np.where(np.arange(4) == answers[:, None], np.inf, loss).min(2)
        for statistic in (loss.argmin(2) == answers, wrong - correct):
            parts.append(statistic.reshape(n, 8, -1).mean(2))
    return np.column_stack(parts)


def panel_order(x: NDArray[Any], method: str) -> NDArray[Any]:
    """Order whole probes from a training-only [model, probe, contrast] cube."""
    n, k, c = x.shape
    x = x - x.mean(0)
    if method == "leverage":
        a = x.reshape(n, -1)
        gram = a @ a.T
        ridge = max(float(np.trace(gram)) / n * 0.01, 1e-12)
        leverage = a * np.linalg.solve(gram + ridge * np.eye(n), a)
        return np.argsort(-leverage.reshape(n, k, c).sum((0, 2)), kind="stable")
    if method != "separation":
        raise ValueError(method)
    profiles = x.transpose(1, 0, 2).reshape(k, -1)
    dot = profiles @ profiles.T
    norm = np.diag(dot)
    distance = norm.copy()
    order = []
    for _ in range(k):
        i = int(distance.argmax())
        order.append(i)
        distance = np.minimum(distance, norm + norm[i] - 2 * dot[i])
        distance[i] = -np.inf
    return np.array(order)


def blocked_draws(
    parents: NDArray[Any],
    counts: NDArray[Any],
    split: NDArray[Any],
    seed: int,
    draws: int = 1000,
) -> NDArray[Any]:
    """Permute equal-length lineages within representative size terciles and split."""
    blocks: dict[Any, list[int]] = {}
    for i, parent in enumerate(parents):
        blocks.setdefault(parent, []).append(i)
    cells = defaultdict(list)
    reps = sorted(blocks.values(), key=lambda ids: counts[ids[0]])
    for tercile, indices in enumerate(np.array_split(np.arange(len(reps)), 3)):
        for j in indices:
            ids = reps[j]
            if np.unique(split[ids]).size != 1:
                raise ValueError("Lineage crosses split")
            cells[tercile, len(ids), split[ids[0]]].append(ids)
    rng = np.random.default_rng(seed)
    out = np.tile(np.arange(len(parents)), (draws + 1, 1))
    for row in out[1:]:
        for cell in cells.values():
            row[cell] = rng.permutation(cell)
    return out


@dataclass
class Evaluation:
    scores: NDArray[Any]
    predicted: NDArray[Any]
    parameters: list[float]
    inner_loss: NDArray[Any]
    outer_loss: NDArray[Any]
    baseline_loss: NDArray[Any]


def nested_search(
    fits: dict[str, Evaluation], families: NDArray[Any]
) -> tuple[Evaluation, NDArray[Any]]:
    """Select the entire pipeline using only inner validation errors, per fold and draw."""
    arms = list(fits.values())
    risks = np.stack([a.inner_loss for a in arms])
    choice = risks.argmin(0)
    fold, draw = np.indices(choice.shape)
    errors = np.stack([a.outer_loss for a in arms])[choice, fold, draw]
    base = arms[0].baseline_loss
    prediction = np.empty_like(arms[0].predicted)
    params = []
    for i, family in enumerate(np.unique(families)):
        selected = arms[choice[i, 0]]
        prediction[families == family] = selected.predicted[families == family]
        params.append(selected.parameters[i])
    scores = 1 - errors.sum(0) / base.sum(0)
    return Evaluation(scores, prediction, params, risks.min(0), errors, base), np.array(
        list(fits)
    )[choice]


def _global_pls(eigen: NDArray[Any], weights: NDArray[Any]) -> NDArray[Any]:
    """Global multiresponse PLS by conjugate gradients in the left singular basis.

    One polynomial minimizes Frobenius loss across outputs. Each row of weights
    holds a draw's projected target energies, so the polynomial is refit per draw.
    """
    residual = np.ones_like(weights)
    direction = residual.copy()
    solution = np.zeros_like(weights)
    metric = weights * eigen
    norm = metric.sum(1, keepdims=True)
    threshold = np.maximum(norm * 1e-24, 1e-30)
    path = []
    for i in range(1, max(RANKS) + 1):
        denom = (metric * eigen * direction**2).sum(1, keepdims=True)
        step = np.divide(
            norm, denom, out=np.zeros_like(norm), where=(norm > threshold) & (denom > 0)
        )
        solution += step * direction
        residual -= step * eigen * direction
        new = (metric * residual**2).sum(1, keepdims=True)
        direction = (
            residual
            + np.divide(new, norm, out=np.zeros_like(new), where=norm > threshold)
            * direction
        )
        norm = new
        if i in RANKS:
            path.append(solution.copy())
    return np.stack(path)


def _operators(
    x: NDArray[Any],
    train: NDArray[Any],
    test: NDArray[Any],
    kind: str,
    y: NDArray[Any],
    grams: NDArray[Any] | None = None,
) -> NDArray[Any]:
    mean, scale = x[train].mean(0), x[train].std(0)
    z = (x - mean) / np.where(scale < 1e-12, 1, scale)
    if kind == "cosine":
        z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    a, b = z[train], z[test]
    gram, cross = a @ a.T, b @ a.T
    if kind == "rbf":
        norm = np.diag(gram)
        d = np.maximum(norm[:, None] + norm - 2 * gram, 0)
        width = max(float(np.median(d[np.triu_indices(len(d), 1)])), 1e-12)
        gram = np.exp(-d / width)
        cross = np.exp(
            -np.maximum((b * b).sum(1)[:, None] + norm - 2 * cross, 0) / width
        )
    if kind in ("cosine", "rbf"):
        cross -= gram.mean(0)
        cross -= cross.mean(1, keepdims=True)
        gram -= gram.mean(0)
        gram -= gram.mean(1, keepdims=True)
    eigen, u = np.linalg.eigh(gram)
    eigen = np.maximum(eigen, 0)
    left = cross @ u
    if kind in ("ridge", "rbf", "cosine"):
        factors = 1 / (eigen + PENALTIES[:, None])
    elif kind in ("svd", "pls"):
        eigen[eigen <= eigen[-1] * 1e-12] = 0
        if kind == "svd":
            keep = np.arange(len(eigen), 0, -1) <= np.array(RANKS)[:, None]
            factors = keep / np.where(eigen > 0, eigen, np.inf)
        else:
            if grams is not None:
                # Only the training block enters the projection energies.
                basis = u - u.mean(0)
                block = grams[:, train[:, None], train]
                weights = np.maximum(((block @ basis) * basis).sum(1), 0)
            else:
                centered = y - y.mean(1, keepdims=True)
                weights = np.square(u.T @ centered).sum(-1)
            factors = _global_pls(eigen, weights)
    else:
        raise ValueError(kind)
    h = (left * factors[..., None, :]) @ u.T
    return np.asarray(h - h.mean(axis=-1, keepdims=True) + 1 / len(a))


def _quadratic(
    h: NDArray[Any], train: NDArray[Any], test: NDArray[Any], n: int
) -> NDArray[Any]:
    """Squared residual operator, shared by all permutations of fixed designs."""
    residual = np.zeros((len(h), len(test), n))
    residual[:, :, train] = h
    residual[:, np.arange(len(test)), test] = -1
    return residual.transpose(0, 2, 1) @ residual


def _loss(
    h: NDArray[Any],
    train: NDArray[Any],
    test: NDArray[Any],
    y: NDArray[Any],
    grams: NDArray[Any] | None,
) -> NDArray[Any]:
    if grams is None:
        if h.ndim == 3:
            h = h[:, None]
        return np.asarray(np.square(h @ y[:, train] - y[:, test]).sum((-1, -2)))
    if h.ndim == 4:
        # PLS learns distinct operators per draw. Contract residuals directly.
        residual = np.zeros((*h.shape[:-1], grams.shape[1]))
        residual[..., train] = h
        residual[..., np.arange(len(test)), test] = -1
        return np.asarray(((residual @ grams) * residual).sum((-1, -2)))
    q = _quadratic(h, train, test, grams.shape[1])
    return np.asarray(q.reshape(len(h), -1) @ grams.reshape(len(grams), -1).T)


def evaluate(
    design: Callable[[NDArray[Any]], NDArray[Any]],
    kind: str,
    target: NDArray[Any],
    families: NDArray[Any],
    draws: NDArray[Any] | None = None,
    held: NDArray[Any] | None = None,
) -> Evaluation:
    """Pooled nested LOFO or one designated test split. First draw is observed."""
    n = len(target)
    if (
        len(families) != n
        or len(np.unique(families)) < 3
        or not np.isfinite(target).all()
    ):
        raise ValueError("Invalid family design")
    if draws is None:
        draws = np.arange(n)[None, :]
    if not np.array_equal(draws[0], np.arange(n)):
        raise ValueError("First draw must be identity")
    grams = None
    if len(draws) > 1 and (target.shape[1] > 64 or kind != "pls"):
        g = target @ target.T
        grams = g[draws[:, :, None], draws[:, None, :]]
    y = target[None] if grams is not None else target[draws]
    grid = RANKS if kind in ("svd", "pls") else PENALTIES
    splits = (
        [held] if held is not None else [families == f for f in np.unique(families)]
    )
    pred = np.full_like(target, np.nan, dtype=float)
    params = []
    risks, errors, baselines = np.zeros((3, len(splits), len(draws)))
    for i, split in enumerate(splits):
        error, base = errors[i], baselines[i]
        train, test = np.flatnonzero(~split), np.flatnonzero(split)
        if not len(test) or np.intersect1d(families[train], families[test]).size:
            raise ValueError("Expected complete held-out families")
        inner = np.zeros((len(grid), len(draws)))
        fixed = grams is not None and kind != "pls"
        if fixed:
            quadratic = np.zeros((len(grid), n, n))
        for family in np.unique(families[train]):
            fit = train[families[train] != family]
            valid = train[families[train] == family]
            h = _operators(design(fit), fit, valid, kind, y[:, fit], grams)
            if fixed:
                quadratic += _quadratic(h, fit, valid, n)
            else:
                inner += _loss(h, fit, valid, y, grams)
        if fixed:
            assert grams is not None
            inner = quadratic.reshape(len(grid), -1) @ grams.reshape(len(draws), -1).T
        risks[i] = inner.min(0)
        best = inner.argmin(0)
        params.append(float(grid[best[0]]))
        h = _operators(design(train), train, test, kind, y[:, train], grams)
        if grams is not None:
            observed = h[best[0]] if h.ndim == 3 else h[best[0], 0]
            pred[test] = observed @ target[train]
            error += _loss(h, train, test, y, grams)[best, np.arange(len(draws))]
            average = np.full((1, len(test), len(train)), 1 / len(train))
            base += _loss(average, train, test, y, grams)[0]
            continue
        selected = h[best] if h.ndim == 3 else h[best, np.arange(len(draws))]
        pred[test] = selected[0] @ target[train]
        error += np.square(selected @ y[:, train] - y[:, test]).sum((1, 2))
        base += np.square(y[:, test] - y[:, train].mean(1, keepdims=True)).sum((1, 2))
    if np.any(baselines.sum(0) <= 0):
        raise ValueError("Constant target")
    return Evaluation(
        1 - errors.sum(0) / baselines.sum(0), pred, params, risks, errors, baselines
    )
