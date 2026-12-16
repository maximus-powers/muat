"""Function-preserving expansion and contrastive sequence routing."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def widen(read: Tensor, write: Tensor, width: int) -> tuple[Tensor, Tensor]:
    """Net2Wider for bias-free linear layers around a pointwise activation.

    Clone input rows cyclically and divide outgoing columns by multiplicity.
    Both matrices use PyTorch linear weight order.
    """
    if (
        read.ndim != 2
        or write.ndim != 2
        or not read.numel()
        or not write.numel()
        or write.size(1) != len(read)
        or width < len(read)
    ):
        raise ValueError(
            "Expected compatible read and write matrices and a wider target"
        )
    ids = torch.arange(width, device=read.device) % len(read)
    return read[ids], write[:, ids] / ids.bincount()[ids].to(write)


class ResidualExpansion(nn.Module):
    """Append a zero-write SwiGLU block, optionally gated per expert."""

    def __init__(self, features: int, width: int, *, experts: int = 1) -> None:
        super().__init__()
        if min(features, width, experts) <= 0:
            raise ValueError("Expected positive dimensions")
        self.experts = experts
        self.read = nn.Linear(features, 2 * width * experts, bias=False)
        self.write = nn.Linear(width * experts, features, bias=False)
        nn.init.zeros_(self.write.weight)

    def forward(self, x: Tensor, gates: Tensor | None = None) -> Tensor:
        if x.ndim != 3 or (gates is None and self.experts != 1):
            raise ValueError(
                "Expected [batch, token, feature] and gates for routed blocks"
            )
        projected: Tensor = self.read(F.layer_norm(x, (x.size(-1),)))
        gate, up = projected.chunk(2, -1)
        h = F.silu(gate) * up
        if gates is not None:
            if gates.shape != (len(x), self.experts):
                raise ValueError("Expected one weight per sequence and expert")
            h = h * gates.repeat_interleave(h.size(-1) // self.experts, 1)[:, None]
        delta: Tensor = self.write(h)
        return x + delta


class ContrastiveRouter(nn.Module):
    """Fit keys on [expert, probe, token, feature] and background sequences.

    Subtract the nearest background mean. Route to at most one expert when
    its score reaches the lower calibration quantile for that expert.
    """

    threshold: Tensor

    def __init__(
        self,
        positive: Tensor,
        background: Tensor,
        *,
        hard_negatives: int,
        quantile: float = 0.05,
    ) -> None:
        super().__init__()
        if (
            positive.ndim != 4
            or background.ndim != 3
            or not positive.numel()
            or not background.numel()
            or positive.size(-1) != background.size(-1)
            or not 1 <= hard_negatives <= len(background)
            or not 0 <= quantile <= 1
            or not positive.isfinite().all()
            or not background.isfinite().all()
        ):
            raise ValueError(
                "Expected aligned probes, valid negative count and quantile"
            )
        pos = F.normalize(positive.detach(), dim=-1).mean(2)
        bg = F.normalize(background.detach(), dim=-1).mean(1)
        center = pos.mean(1)
        indices = (F.normalize(center, dim=-1) @ bg.T).topk(hard_negatives).indices
        difference = center - bg[indices].mean(1)
        if (difference.norm(dim=-1) == 0).any():
            raise ValueError("Background and positive centers coincide")
        self.keys = nn.Parameter(F.normalize(difference, dim=-1))
        cuts = torch.quantile(
            (pos * self.keys.detach()[:, None]).sum(-1), quantile, dim=1
        )
        self.register_buffer("threshold", cuts)
        self.slope = nn.Parameter(cuts.new_full(cuts.shape, 10.0))

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3 or x.size(-1) != self.keys.size(1) or not x.size(1):
            raise ValueError("Expected matching sequence features")
        scores = F.normalize(x, dim=-1).mean(1) @ F.normalize(self.keys, dim=-1).T
        best, idx = scores.max(1)
        active = (best >= self.threshold[idx])[:, None]
        keep = F.one_hot(idx, len(self.keys)) * active
        return keep * ((scores - self.threshold) * self.slope).sigmoid()
