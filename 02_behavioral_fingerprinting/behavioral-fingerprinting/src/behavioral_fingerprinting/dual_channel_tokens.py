"""Encode only the active rows. Leading batch dimensions are optional."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .rosetta_probes import RosettaProbeBank

if TYPE_CHECKING:
    from torch import Tensor


def _center(gram: Tensor) -> Tensor:
    left = gram - gram.mean(-2, keepdim=True)
    return left - left.mean(-1, keepdim=True)


def _normalize(centered: Tensor) -> Tensor:
    result: Tensor = centered / (centered.norm(dim=(-2, -1), keepdim=True) + 1e-8)
    return result


def compute_double_centered_cka_kernel(hidden: Tensor) -> Tensor:
    h = hidden - hidden.mean(-2, keepdim=True)
    return _normalize(_center(h @ h.transpose(-1, -2)))


def masked_non_silence_pool(
    hidden_states: Tensor, attention_mask_or_waveform_energy: Tensor
) -> Tensor:
    """One nonnegative energy or binary validity value per frame."""
    import torch

    energy = attention_mask_or_waveform_energy.to(hidden_states.device)
    if energy.shape != hidden_states.shape[:-1] or not torch.isfinite(energy).all():
        raise ValueError("Expected finite frame-aligned energies")
    active = energy > 0
    count = active.sum(-1, keepdim=True)
    padded = (~active).any(-1, keepdim=True)
    if (count == 0).any() or (padded & (count >= energy.size(-1))).any():
        raise ValueError("No usable speech frames or invalid padding")
    return hidden_states.masked_fill(~active[..., None], 0).sum(-2) / count


def _health(gram: Tensor, ids: Tensor, scores: Tensor | None) -> Tensor:
    import torch

    # Singular values of H are square roots of the eigenvalues of H H^T.
    values = torch.linalg.eigvalsh(gram).clamp_min(0).sqrt()
    p = values / values.sum(-1, keepdim=True).clamp_min(1e-12)
    rank = (-(p * p.clamp_min(1e-12).log()).sum(-1, keepdim=True)).exp()
    norm = gram.diagonal(dim1=-2, dim2=-1).clamp_min(0).sqrt()
    denom = norm.mean(-1, keepdim=True).clamp_min(1e-12)
    cv = norm.std(-1, correction=0, keepdim=True) / denom
    unit = norm.clamp_min(1e-12).reciprocal()
    cos = gram * unit.unsqueeze(-1) * unit.unsqueeze(-2)
    output = norm.new_zeros((*norm.shape, 16))
    output[..., 0] = rank * (values.sum(-1, keepdim=True) > 0)
    output[..., 1] = cv
    output[..., 2] = cos.std((-2, -1), correction=0).unsqueeze(-1)
    output[..., 3] = norm.log1p()
    output[..., 4] = norm / denom
    output[..., 5] = cos.mean(-1)
    output[..., 6] = cos.std(-1, correction=0)
    if scores is None:
        return output
    if scores.shape != (*norm.shape, 4) or not torch.isfinite(scores).all():
        raise ValueError("Expected four finite losses per anchor")
    targets = [0] * 128 + [item.target for item in RosettaProbeBank.diagnostics]
    index = ids.long()
    target = index.new_tensor(targets)[index].unsqueeze(-1)
    target = target.expand(*norm.shape, 1)
    mask = torch.arange(4, device=ids.device) == target
    best_foil = scores.masked_fill(mask, torch.inf).amin(-1)
    logp = (-scores).log_softmax(-1)
    output[..., 7] = best_foil - scores.gather(-1, target).squeeze(-1)
    output[..., 8] = -(logp.exp() * logp).sum(-1)
    output[..., 9] = (logp[..., 0] - logp[..., 1]) * (ids >= 224)
    output[..., 10] = (logp[..., 2] - logp[..., 1]) * (ids >= 224)
    output[..., 11:15] = scores
    output[..., 15] = 1
    output[..., 7:] *= (ids >= 128).unsqueeze(-1)
    return output


def compute_absolute_health_features(
    hidden: Tensor, byte_nll: Tensor | None = None, anchor_ids: Tensor | None = None
) -> Tensor:
    import torch

    if anchor_ids is None:
        anchor_ids = torch.arange(hidden.size(-2), device=hidden.device)
    return _health(hidden @ hidden.transpose(-1, -2), anchor_ids, byte_nll)


class DualChannelAnchorExtractor:
    """Project onto 48 fixed cosine functions of canonical landmark identity."""

    def from_gram(
        self, gram: Tensor, anchor_ids: Tensor, byte_nll: Tensor | None = None
    ) -> Tensor:
        import torch

        if not torch.isfinite(gram).all() or gram.shape[-2:] != (
            anchor_ids.size(-1),
            anchor_ids.size(-1),
        ):
            raise ValueError("Invalid active Gram matrix")
        freq = torch.arange(1, 49, device=gram.device, dtype=gram.dtype)
        basis = ((anchor_ids[..., None] + 0.5) * freq * (torch.pi / 256)).cos()
        kernel = _normalize(_center(gram))
        return torch.cat((kernel @ basis, _health(gram, anchor_ids, byte_nll)), -1)

    def __call__(
        self, hidden: Tensor, anchor_ids: Tensor, byte_nll: Tensor | None = None
    ) -> Tensor:
        gram = hidden @ hidden.transpose(-1, -2)
        return self.from_gram(gram, anchor_ids, byte_nll)
