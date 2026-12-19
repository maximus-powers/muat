"""Counterfactual secants and low-rank interchange for paired hidden states."""

from __future__ import annotations

import math
from importlib import import_module
from typing import Any

import torch
from torch import Tensor, nn


def _frame(columns: Tensor, rank: int) -> Tensor:
    """Select independent columns in response order, then fix the QR signs."""
    selected: list[Tensor] = []
    tolerance = (
        torch.linalg.norm(columns) * max(columns.shape) * torch.finfo(columns.dtype).eps
    )
    for column in columns.T:
        residual = column
        for q in selected:
            residual = residual - q * (q @ residual)
        norm = residual.norm()
        if norm > tolerance:
            selected.append(residual / norm)
        if len(selected) == rank:
            qmat, upper = torch.linalg.qr(torch.stack(selected, dim=1))
            frame: Tensor = qmat * upper.diagonal().sign()
            return frame
    raise ValueError("Behavioral Jacobian has insufficient rank")


def intervene(base: Tensor, source: Tensor, basis: Tensor) -> Tensor:
    """Replace coordinates in an orthonormal frame on the final hidden axis."""
    if (
        not base.is_floating_point()
        or base.ndim == 0
        or base.shape != source.shape
        or source.device != base.device
        or source.dtype != base.dtype
        or basis.ndim != 2
        or basis.shape[0] != base.shape[-1]
        or not 0 < basis.shape[1] <= basis.shape[0]
        or not basis.is_floating_point()
    ):
        raise ValueError("Expected matching hidden states and a compatible frame")
    u = basis.to(base)
    return base + ((source - base) @ u) @ u.T


class CounterfactualJacobianFeaturizer(nn.Module):
    """Fit a ridge secant map from training pairs only.

    Rows are minimal pairs. Columns of behavioral_delta are ordered response
    contrasts. The positive-diagonal QR convention fixes the Iwasawa frame.
    Under hidden rotations the frame rotates and the intervention commutes.
    """

    basis: Tensor

    def __init__(
        self,
        d_var: int,
        *,
        method: str = "iwasawa_qr",
        damping: float = 1e-4,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if (
            type(d_var) is not int
            or d_var < 1
            or method not in {"iwasawa_qr", "obs_whitened", "haar", "permuted"}
            or not math.isfinite(damping)
            or damping <= 0
        ):
            raise ValueError("Invalid rank, method or damping")
        self.n_features = d_var
        self.method, self.damping, self.seed = method, damping, seed
        self.register_buffer("basis", torch.empty(0, d_var))

    @torch.no_grad()
    def fit(
        self, base: Tensor, source: Tensor, behavioral_delta: Tensor, *, split: str
    ) -> CounterfactualJacobianFeaturizer:
        if split != "train":
            raise ValueError("Fit requires train pairs")
        y = behavioral_delta
        if (
            base.ndim != 2
            or base.shape != source.shape
            or not len(base)
            or base.size(1) < self.n_features
            or y.ndim not in (1, 2)
            or len(y) != len(base)
            or not y.numel()
            or any(
                not t.is_floating_point()
                or t.device != base.device
                or not torch.isfinite(t).all()
                for t in (base, source, y)
            )
        ):
            raise ValueError("Expected finite aligned pairs and behavior differences")
        rng = torch.Generator(device=base.device).manual_seed(self.seed)
        d = base.size(1)
        if self.method == "haar":
            columns = torch.randn(
                d,
                self.n_features,
                device=base.device,
                dtype=torch.float64,
                generator=rng,
            )
        else:
            x = source.double() - base.double()
            y = y.double().reshape(len(x), -1)
            if self.method == "permuted":
                y = y[torch.randperm(len(x), device=x.device, generator=rng)]
            gram = x.T @ x / len(x)
            gram.diagonal().add_(self.damping)
            columns = torch.linalg.solve(gram, x.T @ y / len(x))
            if self.method == "obs_whitened":
                values, vectors = torch.linalg.eigh(gram)
                columns = vectors @ ((vectors.T @ columns) * values.rsqrt()[:, None])
        self.basis = _frame(columns, self.n_features).to(
            dtype=base.dtype if base.dtype == torch.float64 else torch.float32
        )
        return self

    def _basis(self) -> Tensor:
        if not self.basis.numel():
            raise RuntimeError("Fit the featurizer before use")
        return self.basis

    def featurize(self, x: Tensor) -> tuple[Tensor, Tensor]:
        u = self._basis().to(x)
        features = x @ u
        return features, x - features @ u.T

    def inverse_featurize(self, features: Tensor, error: Tensor) -> Tensor:
        return error + features @ self._basis().to(features).T

    def intervene(self, base: Tensor, source: Tensor) -> Tensor:
        return intervene(base, source, self._basis())

    def forward(
        self, base: Tensor, source: Tensor, subspaces: object | None = None
    ) -> Tensor:
        """A pyvene hook for the entire fitted subspace."""
        if subspaces is not None:
            raise ValueError("Use as_mib() for per-example coordinate selections")
        return self.intervene(base, source)

    def as_mib(self) -> Any:
        """Construct the optional upstream Track 2 object with fixed rotation."""
        module = import_module("neural.featurizers")
        return module.SubspaceFeaturizer(
            rotation_subspace=self._basis().detach().float().cpu(), trainable=False
        )
