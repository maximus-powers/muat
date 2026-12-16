"""Closed-form centroid gates and matched static low-rank sums."""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.functional import normalize


@dataclass(frozen=True)
class Centroids:
    probes: Tensor
    anchors: Tensor
    precision: Tensor | None = None
    margin: float = 0.0

    def weights(self, h: Tensor) -> Tensor:
        """Select the nearest domain only when closer than every anchor key."""
        keys = torch.cat([self.probes, self.anchors])
        if self.precision is None:
            scores = normalize(h, dim=-1) @ normalize(keys, dim=-1).T
        else:
            scores = (h @ self.precision) @ keys.T - 0.5 * (
                (keys @ self.precision) * keys
            ).sum(-1)
        size = len(self.probes)
        best, index = scores[..., :size].max(-1)
        active = best > scores[..., size:].amax(-1) + self.margin
        result = h.new_zeros((*index.shape, size))
        return result.scatter_(-1, index[..., None], active[..., None].to(h.dtype))


def routed_delta(
    h: Tensor, u: Tensor, v: Tensor, gate: Centroids | None = None
) -> Tensor:
    """Use factors [domain, output/input, rank]. Omit gate for the static control."""
    latent = torch.einsum("...i,dir->...dr", h, v)
    if gate is not None:
        latent = latent * gate.weights(h)[..., None]
    return torch.einsum("...dr,dor->...o", latent, u)
