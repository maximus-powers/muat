"""Parameter-free input swaps for the original ProbeX classifier."""

from dataclasses import dataclass
from typing import Protocol

import torch
from scipy.linalg import qr  # type: ignore[import-untyped]
from torch.nn import functional as F

# Report names of the generic noise-panel arms, mapped to their original inputs.
GENERIC = {
    "Generic-Noise-64": "MUAT",
    "Generic-Hybrid": "Hybrid",
    "Generic-Shuffled": "Shuffled",
}


class Fold(Protocol):
    weights: torch.Tensor
    responses: torch.Tensor


def probe_order(responses: torch.Tensor, method: str) -> torch.Tensor:
    """Rank panel images using only training subjects."""
    if responses.ndim != 3 or not responses.isfinite().all():
        raise ValueError("Expected finite model × probe × output responses")
    if method == "random":
        rng = torch.Generator().manual_seed(0)
        return torch.randperm(responses.size(1), generator=rng)
    if method != "qr":
        raise ValueError(method)
    centered = responses - responses.mean(0)
    x = centered.transpose(0, 1).flatten(1).numpy()
    _, _, pivots = qr(x.T, mode="economic", pivoting=True)
    return torch.as_tensor(pivots.copy(), dtype=torch.long)


def resize(x: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    resized: torch.Tensor = F.interpolate(
        x[:, None], size=shape, mode="bilinear", align_corners=False
    ).squeeze(1)
    return resized


@dataclass
class Descriptor:
    arm: str
    shape: tuple[int, int]
    reference: torch.Tensor
    indices: torch.Tensor

    @classmethod
    def fit(cls, train: Fold, arm: str) -> "Descriptor":
        shape = (train.weights.shape[1], train.weights.shape[2])
        reference = train.weights.mean(0)
        method, _, budget = arm.partition("-")
        if method in ("qr", "random"):
            count = int(budget)
            if count not in (16, 32, 64):
                raise ValueError("Unknown probe count")
        else:
            method, count = "random", 64
        order = probe_order(train.responses, method)
        if count > len(order):
            raise ValueError("Panel too small")
        return cls(GENERIC.get(arm, arm), shape, reference, order[:count])

    def transform(self, fold: Fold) -> torch.Tensor:
        weights = fold.weights
        if weights.shape[1:] != self.shape:
            weights = resize(weights, self.shape)
        if self.arm == "ProbeX":
            return weights
        if self.arm == "DSProbe":
            # ProbeXClassification applies its learned U to this displacement.
            return weights - self.reference
        responses = fold.responses[:, self.indices]
        if self.arm == "Shuffled":
            responses = responses.roll(1, 0)
        code = resize(responses, self.shape)
        if self.arm == "Hybrid":
            scale = self.reference.square().mean().sqrt()
            combined: torch.Tensor = weights + scale * F.normalize(
                code.flatten(1)
            ).view_as(code) * (self.reference.numel() ** 0.5)
            return combined
        if self.arm in ("MUAT", "Shuffled") or self.arm.startswith(("qr-", "random-")):
            return code
        raise ValueError(self.arm)
