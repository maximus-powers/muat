"""One-pass FP64 second moments and randomized Nystrom approximation."""

from __future__ import annotations

import torch
from torch import Tensor


class StreamingProbeAccumulator:
    """Accumulate uncentered normal equations without retaining input batches.

    Memory is O(d * (d + targets + sketch)) for exact moments. Disable
    exact for O(d * (targets + sketch)) storage, without anchor or ridge.
    The Nystrom spectrum is approximate unless the sketch spans the range.
    """

    def __init__(
        self,
        d: int,
        targets: int = 0,
        *,
        sketch: int = 0,
        seed: int = 0,
        exact: bool = True,
        device: str | torch.device = "cpu",
    ) -> None:
        if d < 1 or targets < 0 or not 0 <= sketch <= d or not (exact or sketch):
            raise ValueError("Invalid moment dimensions")
        self.count = 0
        self.anchor_count = 0
        self.mean = torch.zeros(d, device=device, dtype=torch.float64)
        self.gram = self.mean.new_zeros((d, d)) if exact else None
        self.anchor: Tensor | None = None
        self.cross = self.mean.new_zeros((d, targets))
        self.energy = self.mean.new_zeros(())
        self.omega = torch.randn(
            d,
            sketch,
            dtype=torch.float64,
            generator=torch.Generator().manual_seed(seed),
        ).to(device)
        self.z = torch.zeros_like(self.omega)

    def _batch(self, x: Tensor, width: int) -> Tensor:
        if x.ndim != 2 or x.shape[1] != width or not x.shape[0]:
            raise ValueError("Expected a nonempty matrix of the declared width")
        return x.detach().to(self.mean)

    def update(self, x: Tensor, y: Tensor | None = None) -> None:
        x = self._batch(x, self.mean.numel())
        if (y is None) != (self.cross.shape[1] == 0):
            raise ValueError("Target presence must match declared width")
        if y is not None:
            y = self._batch(y, self.cross.shape[1])
            if len(x) != len(y):
                raise ValueError("Unpaired rows")
            self.cross.addmm_(x.T, y)
            self.energy.add_(y.square().sum())
        self.count += len(x)
        self.mean.lerp_(x.mean(0), len(x) / self.count)
        if self.gram is not None:
            self.gram.addmm_(x.T, x)
        if self.omega.numel():
            self.z.addmm_(x.T, x @ self.omega)

    def update_anchor(self, x: Tensor) -> None:
        """Store the uncentered anchor covariance, normalized by row count."""
        if self.gram is None:
            raise ValueError("Anchor covariance requires exact moments")
        x = self._batch(x, self.mean.numel())
        if self.anchor is None:
            self.anchor = torch.zeros_like(self.gram)
        total = self.anchor_count + len(x)
        self.anchor.addmm_(x.T, x, beta=self.anchor_count / total, alpha=1 / total)
        self.anchor_count = total

    def ridge(self, penalty: float, anchor_weight: float = 0) -> Tensor:
        if (
            self.gram is None
            or not self.count
            or not self.cross.shape[1]
            or min(penalty, anchor_weight) < 0
        ):
            raise ValueError("Need paired exact moments and nonnegative penalties")
        system = self.gram.clone()
        system.diagonal().add_(penalty)
        if anchor_weight:
            if self.anchor is None:
                raise ValueError("Missing anchors")
            system.add_(self.anchor, alpha=anchor_weight)
        solution: Tensor = torch.linalg.solve(system, self.cross)
        return solution

    def spectrum(self, rank: int) -> tuple[Tensor, Tensor]:
        """Return singular values of X and its right singular directions."""
        if not self.count or not 1 <= rank <= self.omega.shape[1]:
            raise ValueError("Need data and a sketch at least as wide as rank")
        core = self.omega.T @ self.z
        w, u = torch.linalg.eigh((core + core.T) * 0.5)
        keep = w > w.abs().max() * len(w) * torch.finfo(w.dtype).eps
        factor = self.z @ (u[:, keep] / w[keep].sqrt())
        directions, values, _ = torch.linalg.svd(factor, full_matrices=False)
        return values[:rank], directions[:, :rank]
