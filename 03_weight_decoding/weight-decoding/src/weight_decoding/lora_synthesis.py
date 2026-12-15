"""Behavior-conditioned low-rank operators and a raw-coordinate control."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from torch import Tensor, nn

Factors = tuple[Tensor, Tensor]
RAW = "WeightMSE-UnalignedLoRA"
SVD = "SVDCanonical-OperatorBasis-LoRA"
PREFIX = "ConditionalPrefix-Emulator"


def effective(pair: Factors, alpha: float) -> Tensor:
    """LoRA uses A [rank,in] and B [out,rank]."""
    a, b = pair
    if a.ndim != 2 or b.ndim != 2 or a.size(0) != b.size(1) or a.size(0) == 0:
        raise ValueError("Invalid low-rank factors")
    return (alpha / a.size(0)) * (b @ a)


def gauge_witness() -> dict[str, float]:
    """R = -I gives identical operators with a zero factor midpoint."""
    a = torch.tensor([[1.0, 2.0, 0.0], [0.0, 1.0, 1.0]], dtype=torch.float64)
    b = torch.tensor([[2.0, 1.0], [-1.0, 3.0]], dtype=a.dtype)
    x = torch.tensor([1.0, 2.0, 3.0], dtype=a.dtype)
    r = -torch.eye(2, dtype=a.dtype)
    other_a, other_b = torch.linalg.solve(r, a), b @ r
    original = effective((a, b), 4) @ x
    transformed = effective((other_a, other_b), 4) @ x
    midpoint = effective(((a + other_a) / 2, (b + other_b) / 2), 4) @ x
    return {
        "output_error": float((original - transformed).abs().max()),
        "midpoint_error": float((original - midpoint).abs().max()),
    }


def qv_delta(q: Tensor, v: Tensor, heads: int) -> Tensor:
    """GPT-NeoX interleaves Q, K and V within each attention head."""
    q, v = (x.unflatten(-1, (heads, -1)) for x in (q, v))
    return torch.stack((q, torch.zeros_like(q), v), dim=-2).flatten(-3)


def canonical(pair: Factors, alpha: float) -> Tensor:
    """Thin SVD of scaled BA via two QR decompositions of the tall factors."""
    a, b = (t.detach().cpu().double() for t in pair)
    qb, rb = torch.linalg.qr(b, mode="reduced")
    qa, ra = torch.linalg.qr(a.mT, mode="reduced")
    u, s, vh = torch.linalg.svd((alpha / a.size(0)) * (rb @ ra.mT), full_matrices=False)
    # Materialize products, so signs or rotations in repeated subspaces cancel.
    return ((qb @ u * s) @ (vh @ qa.mT)).to(pair[0])


class AdapterBank(nn.Module):
    """Keep train-only operator bases and their unaligned raw coordinates."""

    def __init__(self, training: Sequence[Mapping[str, Factors]], alpha: float):
        super().__init__()
        if (
            not training
            or not training[0]
            or any(set(p) != set(training[0]) for p in training)
        ):
            raise ValueError("A common nonempty training bank is required")
        self.names = tuple(sorted(training[0]))
        self.alpha = alpha
        for name in self.names:
            pairs = [p[name] for p in training]
            self.register_buffer(
                f"op_{name}", torch.stack([canonical(pair, alpha) for pair in pairs])
            )
            for i, letter in enumerate(("a", "b")):
                self.register_buffer(
                    f"{letter}_{name}",
                    torch.stack([pair[i].detach() for pair in pairs]),
                )

    def coordinates(self) -> Tensor:
        return torch.cat(
            [
                getattr(self, f"{letter}_{name}").flatten(1)
                for name in self.names
                for letter in ("a", "b")
            ],
            dim=1,
        )

    def operators(
        self, coefficients: Tensor, *, raw: bool = False
    ) -> dict[str, Tensor]:
        def mix(bank: Tensor):
            return (coefficients @ bank.flatten(1)).reshape(bank.shape[1:])

        result = {}
        for name in self.names:
            if raw:
                a, b = (mix(getattr(self, f"{letter}_{name}")) for letter in ("a", "b"))
                result[name] = effective((a, b), self.alpha)
            else:
                result[name] = mix(getattr(self, f"op_{name}"))
        return result


class Synthesizer(nn.Module):
    """Map probe signatures to train-bank coefficients or a soft prefix."""

    def __init__(self, arm: str, training: Tensor, count: int, width: int):
        super().__init__()
        if (
            arm not in (RAW, SVD, PREFIX)
            or training.ndim != 2
            or len(training) != count
        ):
            raise ValueError("Unknown synthesis arm or training panel")
        self.arm = arm
        self.register_buffer("center", training.mean(0))
        self.register_buffer("scale", training.std(0, unbiased=False).clamp_min(1e-4))
        self.net = nn.Sequential(
            nn.Linear(training.size(1), 128),
            nn.GELU(),
            nn.Linear(128, 4 * width if arm == PREFIX else count),
        )

    def forward(self, observation: Tensor) -> Tensor:
        z = self.net(((observation - self.center) / self.scale).clamp(-5, 5))
        if self.arm == PREFIX:
            return 0.05 * z.reshape(4, -1)
        return z.softmax(-1)
