"""Stream probe statistics and decode tagged sets of canonical operators."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import NamedTuple

import torch
from torch import Tensor, nn

from .observability import positive_qr

STRATA = (
    "full_vocab_lexical",
    "rope_phase_induction",
    "counterfactual_prefix_and_null_sink",
)
CHARTS = (
    "causal_text_llm",
    "bidirectional_encoder",
    "vision_encoder_diffusion",
    "audio_speech",
    "vision_language_vlm",
    "ssm_recurrent",
)
MODES = (
    "nonlinear_cross_attention",
    "rank2_linear_stitch_bottleneck",
    "shuffled_modality_bridge",
    "direct_obs_svd_retrieval",
)


class StreamingProbeSketchAccumulator:
    """Sufficient statistics for one layer and one contiguous atom block.

    Use blocks of at most max_experts(width, rank) and replay the probe
    iterator per block. The FP64 solve includes space for a factor and RHS.
    """

    @staticmethod
    def max_experts(width: int, rank: int, budget: int = 2_000_000_000) -> int:
        return max(0, (budget // 8 - 5 * width**2) // (4 * width * rank))

    def __init__(
        self, width: int, experts: int, rank: int, *, budget: int = 2_000_000_000
    ) -> None:
        if min(width, experts, rank) < 1 or experts > self.max_experts(
            width, rank, budget
        ):
            raise ValueError("Use a smaller expert block or a larger workspace")
        self.gram = torch.zeros(width, width, dtype=torch.float64)
        self.cross = torch.zeros(width, experts, rank, dtype=torch.float64)
        self.counts = dict.fromkeys(STRATA, 0)

    @torch.no_grad()
    def update(self, stratum: str, x: Tensor, targets: Tensor) -> None:
        if (
            stratum not in self.counts
            or x.ndim != 2
            or not len(x)
            or x.shape[1] != len(self.gram)
            or targets.shape != (len(x), *self.cross.shape[1:])
        ):
            raise ValueError("Invalid probe stratum or targets")
        a, y = x.to(self.gram), targets.to(self.gram).flatten(1)
        if not torch.isfinite(a).all() or not torch.isfinite(y).all():
            raise ValueError("Nonfinite probe or target")
        self.gram.addmm_(a.T, a)
        self.cross.flatten(1).addmm_(a.T, y)
        self.counts[stratum] += len(x)

    def solve_layer_atoms(
        self, damping: float = 1e-3, *, prune: Sequence[int] = ()
    ) -> Tensor:
        """Damped least squares with optional simultaneous OBS zero constraints."""
        if not all(self.counts.values()) or not math.isfinite(damping) or damping <= 0:
            raise ValueError("Require three populated strata and positive damping")
        h = self.gram.clone()
        h.diagonal().add_(damping)
        factor = torch.linalg.cholesky(h)
        w = torch.cholesky_solve(self.cross.flatten(1), factor)
        if prune:
            idx = list(prune)
            if len(set(idx)) != len(idx) or min(idx) < 0 or max(idx) >= len(h):
                raise ValueError("Invalid OBS coordinates")
            columns = torch.cholesky_solve(
                torch.eye(len(h), dtype=h.dtype)[:, idx], factor
            )
            w -= columns @ torch.linalg.solve(columns[idx], w[idx])
            w[idx] = 0.0
        return w.reshape_as(self.cross).permute(1, 2, 0).contiguous()

    def summary(self, d_latent: int = 128) -> Tensor:
        """Fixed-width Tier 2 summary of the input and response moments."""
        n = sum(self.counts.values())
        if not n:
            raise ValueError("Empty sketch")
        v = torch.cat((self.gram.diagonal(), self.cross.flatten(1).norm(dim=1))) / n
        return torch.nn.functional.adaptive_avg_pool1d(
            v.view(1, 1, -1), d_latent
        ).flatten()


@dataclass(frozen=True)
class AtomProvenance:
    """An inclusive-exclusive interval of flat product-key addresses."""

    start: int
    stop: int
    source_donors: tuple[str, ...]
    eligible_suites: tuple[str, ...]
    source_lineages: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (
            not 0 <= self.start < self.stop
            or not self.source_donors
            or any(
                len(d) != 64 or len(bytes.fromhex(d)) != 32 for d in self.source_donors
            )
            or not self.eligible_suites
            or any(
                not isinstance(s, str) or not s.strip()
                for s in self.eligible_suites + self.source_lineages
            )
        ):
            raise ValueError("Require donor SHA-256 identities and eligible suites")

    @property
    def clean_suites(self) -> tuple[str, ...]:
        return self.eligible_suites

    def serialize(self) -> str:
        data = asdict(self)
        raw = json.dumps(data, sort_keys=True, separators=(",", ":"))
        return json.dumps(
            dict(block=data, sha256=hashlib.sha256(raw.encode()).hexdigest()),
            sort_keys=True,
        )

    @classmethod
    def deserialize(cls, data: str) -> AtomProvenance:
        d = json.loads(data)
        b = d["block"]
        result = cls(
            b["start"],
            b["stop"],
            tuple(b["source_donors"]),
            tuple(b["eligible_suites"]),
            tuple(b["source_lineages"]),
        )
        if json.loads(result.serialize()) != d:
            raise ValueError("Provenance digest mismatch")
        return result


def mask_ineligible(
    blocks: Sequence[AtomProvenance], suite: str, ids: Tensor, weights: Tensor
) -> Tensor:
    """Drop excluded slots without redistributing their mass."""
    if not suite or ids.shape != weights.shape:
        raise ValueError("Missing suite or misaligned slots")
    allowed = torch.zeros_like(ids, dtype=torch.bool)
    for block in blocks:
        if suite in block.eligible_suites:
            allowed |= (ids >= block.start) & (ids < block.stop)
    return torch.where(allowed, weights, 0.0)


class DomainScopedCleanDonorRouter:
    """Each donor maps suite names to decisions from its Min-K% screen."""

    def __init__(
        self,
        side: int,
        blocks: Sequence[AtomProvenance],
        clean: Mapping[str, Mapping[str, bool]],
    ) -> None:
        end = 0
        self.blocks = tuple(blocks)
        self.side = side
        for block in self.blocks:
            if block.start != end or any(
                clean.get(d, {}).get(s) is not True
                for d in block.source_donors
                for s in block.clean_suites
            ):
                raise ValueError("Missing coverage or excluded donor")
            end = block.stop
        if side <= 0 or end != side**2:
            raise ValueError("Every product key needs provenance")

    def donors(self, suite: str) -> tuple[str, ...]:
        return tuple(
            sorted(
                {
                    d
                    for b in self.blocks
                    if suite in b.clean_suites
                    for d in b.source_donors
                }
            )
        )

    def mask(self, suite: str, ids: Tensor, weights: Tensor) -> Tensor:
        return mask_ineligible(self.blocks, suite, ids, weights)

    def verify(self, suite: str, ids: Tensor, weights: Tensor) -> None:
        active = (ids >= 0) & (ids < self.side**2) & (weights != 0)
        if (active & (self.mask(suite, ids, weights) == 0)).any():
            raise ValueError("Excluded donor activated")


class AtomBank(NamedTuple):
    gate: Tensor
    up: Tensor
    down: Tensor
    left: Tensor
    right: Tensor


def count_gradient_active_parameters(module: nn.Module) -> int:
    """Count elements in trainable tensors with nonzero gradients after backward."""
    return sum(
        p.numel()
        for p in module.parameters()
        if p.requires_grad and p.grad is not None and p.grad.abs().sum().item() > 0
    )


class OmniModalUniversalHypernetwork(nn.Module):
    """Cross-attend a fingerprint to a set of tagged operator summaries.

    The four readouts share all allocated parameters. The retrieval control
    bypasses the learned set transform. Atom rows can be emitted in blocks.
    """

    def __init__(
        self,
        d_model: int,
        r_atom: int,
        side: int,
        *,
        d_latent: int = 128,
        operator_dim: int = 4,
    ) -> None:
        super().__init__()
        if (
            d_latent < 128
            or d_latent % 4
            or min(side, r_atom, d_model, operator_dim) < 1
        ):
            raise ValueError("Invalid latent or atom shape")
        self.d_latent, self.d_model, self.r_atom, self.side = (
            d_latent,
            d_model,
            r_atom,
            side,
        )
        self.tags = nn.Embedding(len(CHARTS), d_latent)
        self.operator = nn.Linear(operator_dim**2, d_latent)
        self.attention = nn.MultiheadAttention(d_latent, 4, batch_first=True)
        self.set_mlp = nn.Sequential(
            nn.Linear(d_latent, d_latent), nn.SiLU(), nn.Linear(d_latent, d_latent)
        )
        self.rank2 = nn.Sequential(
            nn.Linear(d_latent, 2, bias=False), nn.Linear(2, d_latent, bias=False)
        )
        self.subkeys = nn.Parameter(
            torch.randn(2, side, d_latent) / math.sqrt(d_latent)
        )
        self.keys = nn.Linear(d_latent, d_model)
        self.channels = nn.Parameter(
            torch.randn(3, r_atom, d_latent) / math.sqrt(d_latent)
        )
        self.atom = nn.Linear(d_latent, d_model, bias=False)

    def condition(
        self,
        z: Tensor,
        operators: Tensor,
        tags: Tensor,
        sketches: Tensor,
        *,
        mode: str = MODES[0],
        permutation: Tensor | None = None,
    ) -> Tensor:
        """Operators have shape (items, h, h). Left-orthogonal gauge cancels in R."""
        if (
            z.shape != (self.d_latent,)
            or mode not in MODES
            or not len(operators)
            or sketches.shape != (len(operators), self.d_latent)
            or tags.shape != (len(operators),)
            or operators.ndim != 3
        ):
            raise ValueError(
                "Expected a tagged operator set and one target fingerprint"
            )
        _, upper = positive_qr(operators.double())
        memory = self.operator(upper.flatten(1).to(z)) + sketches.to(z)
        if mode == MODES[2]:
            if permutation is None:
                permutation = torch.randperm(len(tags), device=tags.device)
            if not torch.equal(
                permutation.sort().values, torch.arange(len(tags), device=tags.device)
            ):
                raise ValueError("Expected a permutation")
            tags = tags[permutation]
        if mode == MODES[3]:
            # Solve the direct retrieval coefficients by truncated SVD.
            u, s, vh = torch.linalg.svd(sketches.to(z), full_matrices=False)
            inv = torch.where(s > s.amax() * 1e-6, 1 / s.clamp_min(1e-12), 0.0)
            retrieved: Tensor = ((z @ vh.T * inv) @ u.T) @ memory
            return retrieved
        # The control transmits only two linear coordinates from the source set.
        # The other learned bridges retain the individual operator residuals.
        pooled = self.rank2(memory.mean(0))
        memory = (
            pooled.expand_as(memory)
            if mode == MODES[1]
            else (memory + pooled) / math.sqrt(2)
        )
        tagged = memory + self.tags(tags)
        values = (
            self.set_mlp(tagged) + self.tags(tags) * torch.tanh(memory) * memory.abs()
        )
        attended, _ = self.attention(z[None, :], tagged, values, need_weights=False)
        latent: Tensor = z + self.set_mlp(attended[0] + values.mean(0))
        return latent

    def forward(
        self, latent: Tensor, *, start: int = 0, stop: int | None = None
    ) -> AtomBank:
        stop = self.side**2 if stop is None else stop
        if not 0 <= start < stop <= self.side**2 or latent.shape != (self.d_latent,):
            raise ValueError("Invalid atom range or latent")
        code = torch.tanh(self.subkeys + latent)
        i = torch.arange(start, stop, device=latent.device)
        pair = code[0, i // self.side] + code[1, i % self.side]
        rows = self.atom(pair[:, None, None, :] * self.channels)
        left, right = self.keys(code).unbind(0)
        return AtomBank(
            rows[:, 0].contiguous(),
            rows[:, 1].contiguous(),
            rows[:, 2].transpose(1, 2).contiguous(),
            left,
            right,
        )
