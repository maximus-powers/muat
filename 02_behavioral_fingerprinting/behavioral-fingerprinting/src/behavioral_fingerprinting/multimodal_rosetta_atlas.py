"""Relational views of matched observations and one-step denoising responses."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment  # type: ignore[import-untyped]
from torch import Tensor

Matrix = NDArray[np.float64]


def unit(x: Matrix) -> Matrix:
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("expected finite rows")
    return np.asarray(
        x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-14),
        dtype=np.float64,
    )


def cka(x: Matrix, y: Matrix, *, rbf: bool = False) -> float:
    """Biased CKA with median nonzero distance bandwidth for the RBF kernel."""

    def gram(z: Matrix) -> Matrix:
        k = z @ z.T
        if rbf:
            d = np.maximum(k.diagonal()[:, None] + k.diagonal() - 2 * k, 0)
            positive = d[np.triu(d > 0, 1)]
            if not len(positive):
                return np.zeros_like(k)
            k = np.exp(-d / (2 * np.median(positive)))
        return np.asarray(
            k - k.mean(0) - k.mean(1, keepdims=True) + k.mean(), dtype=np.float64
        )

    if len(x) != len(y):
        raise ValueError("unpaired observations")
    a, b = gram(x), gram(y)
    return float(
        np.sum(a * b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-20)
    )


def neighbors(similarity: Matrix, k: int) -> Matrix:
    if not 0 < k <= similarity.shape[1]:
        raise ValueError("invalid neighborhood")
    indices = np.argsort(-similarity, axis=1, kind="stable")[:, :k]
    mask = np.zeros_like(similarity)
    np.put_along_axis(mask, indices, 1, axis=1)
    return mask


def mutual_knn(x: Matrix, y: Matrix, k: int) -> float:
    """Mean shared fraction of top-k neighbors of corresponding observations."""

    def mask(z: Matrix) -> Matrix:
        a = unit(z)
        scores = a @ a.T
        np.fill_diagonal(scores, -np.inf)
        return neighbors(scores, k)

    if len(x) != len(y) or k >= len(x):
        raise ValueError("invalid matched set")
    return float((mask(x) * mask(y)).sum() / (len(x) * k))


@dataclass(frozen=True)
class MultiChartRosettaFingerprinter:
    budget: int = 64

    def select(self, fit: Sequence[Matrix]) -> list[int]:
        """Greedy log det(I + ZZ') using rank-one conditional covariance updates."""
        if len(fit) < 2 or not 0 < self.budget <= len(fit[0]):
            raise ValueError("need multiple fit charts and a feasible budget")
        grams = np.stack([unit(x) @ unit(x).T for x in fit])
        # Boundaries have inconsistent relations to the same reference probes.
        deviations = grams - grams.mean(0)
        z = np.concatenate(list(deviations), axis=1) / np.sqrt(len(fit))
        covariance = z @ z.T
        chosen: list[int] = []
        for _ in range(self.budget):
            gains = np.diag(covariance).copy()
            gains[chosen] = -np.inf
            index = int(gains.argmax())
            chosen.append(index)
            col = covariance[:, index]
            covariance -= np.outer(col, col) / (1 + gains[index])
        return chosen

    def chart(self, queries: Matrix, anchors: Matrix) -> Matrix:
        if len(anchors) != self.budget:
            raise ValueError("anchor budget mismatch")
        return unit(queries) @ unit(anchors).T


def jacobian_spectrum(query: Matrix, anchors: Matrix) -> Matrix:
    """Singular values of the cosine chart derivative, normalized to unit energy."""
    q = unit(query)
    if len(q) != 1 or not q.any():
        raise ValueError("one nonzero query required")
    a = unit(anchors)
    # The scalar 1/||query|| cancels in normalization.
    jac = a - (a @ q.T) @ q
    singular = np.linalg.svd(jac, compute_uv=False)
    return np.asarray(
        singular / max(float(np.linalg.norm(singular)), 1e-14), dtype=np.float64
    )


def effective_rank(spectrum: Matrix) -> float:
    """Participation ratio of the normalized squared singular values."""
    fourth = float(np.sum(spectrum**4))
    return 1 / fourth if fourth > 0 else 0.0


@dataclass(frozen=True)
class SingleStepDiffusionELBOChart:
    timestep: int = 200
    seed: int = 1201

    def corrupt(self, clean: Tensor, alpha_bar: float) -> tuple[Tensor, Tensor]:
        if not 0 < alpha_bar < 1:
            raise ValueError("invalid cumulative alpha")
        g = torch.Generator(device="cpu").manual_seed(self.seed)
        noise = (
            torch.randn((1, *clean.shape[1:]), generator=g).to(clean).expand_as(clean)
        )
        return alpha_bar**0.5 * clean + (1 - alpha_bar) ** 0.5 * noise, noise

    @staticmethod
    def losses(prediction: Tensor, noise: Tensor) -> Tensor:
        if prediction.shape != noise.shape:
            raise ValueError("incompatible noise")
        return (prediction - noise).square().flatten(1).mean(1)


def exact_integer_paired_family_lower_bound(
    count_deltas: Sequence[int], draws: int = 10000, rank: int = 99, seed: int = 34881
) -> int:
    """Same paired count statistic as weight_decoding.decoder_bakeoff_contract."""
    if not count_deltas or any(type(x) is not int for x in count_deltas):
        raise ValueError("expected integer family differences")
    if type(draws) is not int or type(rank) is not int or not 0 <= rank < draws:
        raise ValueError("invalid bootstrap rank")
    rng = random.Random(seed)
    return sorted(
        sum(rng.choices(count_deltas, k=len(count_deltas))) for _ in range(draws)
    )[rank]


def assignment_gap(scores: Matrix) -> int:
    """Best minus runner-up total on a fixed micro-unit score grid."""
    n = len(scores)
    if (
        scores.shape != (n, n)
        or n < 2
        or not np.isfinite(scores).all()
        or np.max(abs(scores)) > 1.00001
    ):
        raise ValueError("expected square bounded scores")
    weights = np.rint(scores * 1_000_000).astype(np.int64)

    def solve() -> tuple[int, NDArray[np.int64]]:
        rows, cols = linear_sum_assignment(weights, maximize=True)
        return int(weights[rows, cols].sum()), cols

    total, chosen = solve()
    gaps = []
    for i, j in enumerate(chosen):
        original = weights[i, j]
        weights[i, j] = -4_000_000 * n
        gaps.append(total - solve()[0])
        weights[i, j] = original
    return min(gaps)
