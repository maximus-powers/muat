"""Fit a common coordinate system on overlapping behavioral bridge panels."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from numpy.typing import ArrayLike, NDArray

Matrix = NDArray[np.float64]
EligibilityMask = Mapping[str, Mapping[str, bool]]


def _vector(value: ArrayLike, width: int | None = None) -> Matrix:
    x = np.array(value, dtype=np.float64, copy=True)
    if (
        x.ndim != 1
        or not x.size
        or not np.isfinite(x).all()
        or (width is not None and len(x) != width)
    ):
        raise ValueError("Expected a finite coordinate vector of the fitted width")
    return x


@dataclass(frozen=True)
class BridgeAnchorObservation:
    """One checkpoint measured on at least two charts using the same probes."""

    checkpoint: str
    views: Mapping[str, ArrayLike]

    def __post_init__(self) -> None:
        if not self.checkpoint or len(self.views) < 2 or not all(self.views):
            raise ValueError("Expected an identifier and at least two named views")


@dataclass(frozen=True)
class _Chart:
    mean: Matrix
    axes: Matrix
    transform: Matrix
    offset: Matrix

    def project(self, x: Matrix) -> Matrix:
        z: Matrix = (x - self.mean) @ self.axes @ self.transform + self.offset
        return z


class UniversalOmniLatentAtlas:
    """Minimize weighted paired disagreement plus Tikhonov penalties.

    The reference fixes translation, rotation and scale. If it is wider
    than d_z, its centered principal coordinates define the gauge. Every
    other chart whitens its full supported bridge subspace with an eigenvalue
    floor before fitting the supervised affine readout into d_z, so high-variance
    chart-specific nuisance directions never discard lower-variance shared axes.
    Rank-deficient or narrow (width < d_z) chart alignments are recorded in
    chart_ranks and rank_deficient_charts, or rejected when require_full_rank=True.
    """

    def __init__(
        self,
        anchors: Sequence[BridgeAnchorObservation],
        *,
        d_z: int,
        reference_chart: str = "causal_text_llm",
        ridge: float = 1e-5,
        eigenvalue_floor: float = 1e-6,
        require_full_rank: bool = False,
    ) -> None:
        if (
            type(d_z) is not int
            or d_z < 1
            or not 0 < ridge < math.inf
            or not 0 < eigenvalue_floor < math.inf
            or type(require_full_rank) is not bool
            or not anchors
            or len({a.checkpoint for a in anchors}) != len(anchors)
        ):
            raise ValueError("Invalid alignment parameters or duplicate checkpoint")
        (
            self.d_z,
            self.reference_chart,
            self.ridge,
            self.eigenvalue_floor,
            self.require_full_rank,
        ) = (
            d_z,
            reference_chart,
            ridge,
            eigenvalue_floor,
            require_full_rank,
        )
        self._views = {
            a.checkpoint: {chart: _vector(x) for chart, x in a.views.items()}
            for a in sorted(anchors, key=lambda row: row.checkpoint)
        }
        self._donors: dict[str, tuple[Matrix, dict[str, float]]] = {}
        self.chart_ranks: dict[str, int] = {}
        self.rank_deficient_charts: tuple[str, ...] = ()
        self._charts = self._fit()

    def _fit(self) -> dict[str, _Chart]:
        samples: dict[str, list[Matrix]] = defaultdict(list)
        neighbors: dict[str, set[str]] = defaultdict(set)
        for views in self._views.values():
            for c, x in views.items():
                samples[c].append(x)
                neighbors[c].update(views)
        ref, d = self.reference_chart, self.d_z
        if ref not in samples:
            raise ValueError("All charts must connect to the reference")
        reached: set[str] = set()
        pending = {ref}
        while pending:
            name = pending.pop()
            reached.add(name)
            pending.update(neighbors[name] - reached)
        if reached != set(samples):
            raise ValueError("All charts must connect to the reference")
        means: dict[str, Matrix] = {}
        axes: dict[str, Matrix] = {}
        stacked: dict[str, Matrix] = {}
        for c, rows in samples.items():
            x = np.stack(rows)
            stacked[c] = x
            if len(x) < 2 or (c == ref and x.shape[1] < d):
                raise ValueError(
                    "Need two bridge rows per chart and at least d_z reference features"
                )
            means[c] = x.mean(axis=0)
            centered = x - means[c]
            _, s, vt = np.linalg.svd(centered, full_matrices=False)
            if not s[0] or (c == ref and np.linalg.matrix_rank(centered) < d):
                raise ValueError("No supported reference frame or constant chart")
            if c == ref:
                axes[c] = np.eye(d) if x.shape[1] == d else vt[:d].T
            else:
                k = min(len(x) - 1, len(s))
                eigenvalues = s[:k] ** 2 / (len(x) - 1)
                axes[c] = vt[:k].T / np.sqrt(
                    np.maximum(eigenvalues, self.eigenvalue_floor)
                )
        charts = {
            ref: _Chart(
                means[ref],
                axes[ref],
                np.eye(d),
                means[ref] if len(means[ref]) == d else np.zeros(d),
            )
        }
        slices: dict[str, slice] = {}
        size = 0
        for c in sorted(reached - {ref}):
            slices[c] = slice(size, size + axes[c].shape[1] + 1)
            size = slices[c].stop
        gram = np.eye(size) * self.ridge
        for sl in slices.values():
            gram[sl.stop - 1, sl.stop - 1] = 0
        rhs = np.zeros((size, d))
        # Accumulate small normal equations. A checkpoint has unit total
        # weight regardless of how many chart pairs it contributes.
        for views in self._views.values():
            weight = 1 / math.comb(len(views), 2)
            for a, b in combinations(sorted(views), 2):
                row = np.zeros(size)
                target = np.zeros(d)
                for c, sign in ((a, 1), (b, -1)):
                    if c == ref:
                        target = -sign * charts[c].project(views[c])
                    else:
                        row[slices[c]] = sign * np.append(
                            (views[c] - means[c]) @ axes[c], 1
                        )
                gram += weight * np.outer(row, row)
                rhs += weight * np.outer(row, target)
        solution = np.linalg.solve(gram, rhs)
        for c, sl in slices.items():
            block = solution[sl]
            charts[c] = _Chart(means[c], axes[c], block[:-1], block[-1])
        tol = max(math.sqrt(self.eigenvalue_floor), 1e-4)
        ranks: dict[str, int] = {}
        for c, model in sorted(charts.items()):
            x = stacked[c]
            projected = np.stack([model.project(row) for row in x])
            centered_proj = projected - projected.mean(axis=0)
            sv = np.linalg.svd(centered_proj, compute_uv=False)
            scale = math.sqrt(max(len(x) - 1, 1))
            ranks[c] = int(np.sum((sv / scale) > tol))
        self.chart_ranks = ranks
        self.rank_deficient_charts = tuple(c for c, r in sorted(ranks.items()) if r < d)
        if self.require_full_rank and self.rank_deficient_charts:
            raise ValueError(
                f"Rank-deficient chart alignments: {self.rank_deficient_charts}"
            )
        return charts

    def project_checkpoint(self, chart: str, chart_coords: ArrayLike) -> Matrix:
        if chart not in self._charts:
            raise ValueError("Unknown chart")
        model = self._charts[chart]
        return model.project(_vector(chart_coords, len(model.mean)))

    def cycle_consistency_error(self, chart_a: str, chart_b: str) -> float:
        """Relative RMS loss for A -> Z -> B -> Z -> A on A's bridge rows.

        Decode with separately fitted ridge maps in the retained subspaces.
        This is a fit diagnostic. Evaluate transfer on independent checkpoints.
        """
        if {chart_a, chart_b} - self._charts.keys():
            raise ValueError("Unknown chart")

        def frame(c: str) -> tuple[Matrix, Matrix, Matrix]:
            model = self._charts[c]
            x = np.stack([v[c] for v in self._views.values() if c in v])
            coords = (x - model.mean) @ model.axes
            z = coords @ model.transform
            decoder = np.linalg.solve(
                z.T @ z + self.ridge * np.eye(self.d_z), z.T @ coords
            )
            return coords, decoder, model.offset

        start, back, offset_a = frame(chart_a)
        _, across, offset_b = frame(chart_b)
        z = start @ self._charts[chart_a].transform + offset_a
        other = (z - offset_b) @ across
        end = (other @ self._charts[chart_b].transform + offset_b - offset_a) @ back
        return float(np.linalg.norm(end - start) / np.linalg.norm(start))

    def build_shuffled_bridge_control(self, seed: int) -> UniversalOmniLatentAtlas:
        """Independently reassign nonreference rows within each observed chart."""
        rng = np.random.default_rng(seed)
        views = {key: row.copy() for key, row in self._views.items()}
        for c in sorted(self._charts.keys() - {self.reference_chart}):
            keys = [k for k, v in views.items() if c in v]
            for key, idx in zip(keys, rng.permutation(len(keys)), strict=True):
                views[key][c] = self._views[keys[idx]][c]
        return UniversalOmniLatentAtlas(
            [BridgeAnchorObservation(k, v) for k, v in views.items()],
            d_z=self.d_z,
            reference_chart=self.reference_chart,
            ridge=self.ridge,
            eigenvalue_floor=self.eigenvalue_floor,
            require_full_rank=False,
        )

    def register_donor(
        self,
        checkpoint: str,
        chart: str,
        chart_coords: ArrayLike,
        validation_scores: Mapping[str, float],
    ) -> None:
        """Index a donor without changing the fit. Larger validation scores win."""
        if (
            not checkpoint
            or checkpoint in self._donors
            or not validation_scores
            or not all(s and math.isfinite(v) for s, v in validation_scores.items())
        ):
            raise ValueError("Invalid or duplicate donor")
        self._donors[checkpoint] = (
            self.project_checkpoint(chart, chart_coords),
            dict(validation_scores),
        )

    def retrieve_clean_pareto_donors(
        self,
        target_z: ArrayLike,
        suite: str,
        eligibility_mask: EligibilityMask,
        top_k: int,
    ) -> tuple[str, ...]:
        """Filter first, then minimize distance and maximize suite validation score."""
        if type(top_k) is not int or top_k < 1 or not suite:
            raise ValueError("Expected a suite and positive retrieval budget")
        query = _vector(target_z, self.d_z)
        ranked = sorted(
            (float(np.linalg.norm(z - query)), -scores[suite], name)
            for name, (z, scores) in self._donors.items()
            if eligibility_mask.get(name, {}).get(suite) is True and suite in scores
        )
        frontier = []
        best = -math.inf
        previous = None
        for distance, negative, name in ranked:
            if -negative > best or previous == (distance, negative):
                frontier.append(name)
                best = -negative
                previous = (distance, negative)
                if len(frontier) == top_k:
                    break
        return tuple(frontier)
