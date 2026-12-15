"""Train-only two-sided subspaces and zero-initialized conditional operators."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import isfinite

import torch
from torch import Tensor, nn

from .lora_synthesis import AdapterBank


def _basis(gram: Tensor, rank: int | None) -> tuple[Tensor, dict]:
    eigen, basis = torch.linalg.eigh(gram)
    singular = eigen.flip(0).clamp_min(0).sqrt()
    k = len(singular) if rank is None else rank
    if not 1 <= k <= len(singular):
        raise ValueError("Invalid subspace rank")
    return basis.flip(1)[:, :k].contiguous(), {
        "rank": k,
        "last_kept": float(singular[k - 1]),
        "first_dropped": float(singular[k]) if k < len(singular) else None,
        "largest": float(singular[0]),
    }


class SharedChart(nn.Module):
    """Fit left and right principal directions of stacked scaled operators."""

    @torch.no_grad()
    def __init__(self, bank: AdapterBank, rank: int | None):
        super().__init__()
        self.names = bank.names
        self.diagnostics = {}
        for name in self.names:
            ops = getattr(bank, f"op_{name}").detach()
            x = ops.double()
            u, left = _basis((x @ x.mT).sum(0), rank)
            v, right = _basis((x.mT @ x).sum(0), rank)
            m = u.T @ x @ v
            norms = x.flatten(1).norm(dim=1)
            error = (x - u @ m @ v.T).flatten(1).norm(dim=1)
            self.diagnostics[name] = {
                "left": left,
                "right": right,
                "frobenius": norms.tolist(),
                "spectral": torch.linalg.matrix_norm(x, ord=2).tolist(),
                "relative_error": (error / norms.clamp_min(1e-20)).tolist(),
            }
            for key, value in (("u", u), ("v", v), ("m", m)):
                self.register_buffer(f"{key}_{name}", value.to(ops))

    def decode(self, cores: Mapping[str, Tensor]) -> dict[str, Tensor]:
        return {
            n: getattr(self, f"u_{n}") @ cores[n] @ getattr(self, f"v_{n}").T
            for n in self.names
        }

    def coordinates(self, weights: Tensor) -> dict[str, Tensor]:
        result = {}
        for n in self.names:
            m = getattr(self, f"m_{n}")
            result[n] = (weights @ m.flatten(1)).reshape(m.shape[1:])
        return result

    def mix(self, weights: Tensor) -> dict[str, Tensor]:
        return self.decode(self.coordinates(weights))


class FreeCore(nn.Module):
    """Predict unrestricted cores with signed gates and train-only RMS scaling."""

    def __init__(self, training: Tensor, chart: SharedChart):
        super().__init__()
        self.names = chart.names
        self.register_buffer("center", training.mean(0))
        self.register_buffer("scale", training.std(0, unbiased=False).clamp_min(1e-4))
        self.hidden = nn.Sequential(nn.Linear(training.size(1), 128), nn.GELU())
        self.gate = nn.Linear(128, len(chart.names))
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.readouts = nn.ModuleDict()
        for n in self.names:
            m = getattr(chart, f"m_{n}")
            self.register_buffer(f"rms_{n}", m.square().mean(0).sqrt())
            self.readouts[n] = nn.Linear(128, m[0].numel())

    def forward(self, observation: Tensor) -> tuple[dict[str, Tensor], Tensor]:
        h = self.hidden(((observation - self.center) / self.scale).clamp(-5, 5))
        gates = self.gate(h).tanh()
        cores = {}
        for i, n in enumerate(self.names):
            rms = getattr(self, f"rms_{n}")
            cores[n] = gates[i] * rms * self.readouts[n](h).reshape_as(rms)
        return cores, gates


def ridge(jacobian: Tensor, target: Tensor, penalty: float) -> Tensor:
    """Solve a linearized logit regression with positive Tikhonov penalty."""
    if not isfinite(penalty) or penalty <= 0:
        raise ValueError("A positive finite penalty is required")
    j = jacobian.double()
    gram = j.T @ j
    gram.diagonal().add_(penalty)
    return torch.linalg.solve(gram, j.T @ target.double()).to(target)


def safe_step(steps: Sequence[float], losses: Sequence[float]) -> float:
    """Compare actual probe losses, preferring abstention on ties."""
    if len(steps) != len(losses) or steps[0] != 0 or not isfinite(losses[0]):
        raise ValueError("Include the finite zero candidate first")
    return min((loss, step) for loss, step in zip(losses, steps) if isfinite(loss))[1]
