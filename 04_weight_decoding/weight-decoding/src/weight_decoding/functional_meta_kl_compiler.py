"""Functional compilation of small dense causal models from probe distributions."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .decoder_bakeoff_contract import (
    TreeSearch,
    verify_vram_budget,
    verify_zero_edit_identity,
)

D = 16
VOCAB = 64
DEPTH = 4
SHAPE = (DEPTH, 7, D, D)


def gram(h: Tensor) -> Tensor:
    """Mean pool before the continuation. One row per prompt. Invariant to orthogonal changes of feature basis."""
    x = F.normalize(h[..., :-2, :].mean(dim=-2), dim=-1)
    return x @ x.transpose(-1, -2)


def kl(target: Tensor, logits: Tensor) -> Tensor:
    """Forward KL at the last two continuation positions, per candidate."""
    return (
        F.kl_div(logits.log_softmax(-1), target, reduction="none")
        .sum(-1)
        .mean((-2, -1))
    )


def edit(user: Tensor, delta: Tensor, emission: Tensor) -> Tensor:
    if not delta.count_nonzero().item():
        verify_zero_edit_identity(user, user)
        return user
    return user + emission


def block(x: Tensor, weights: Tensor, kv: int) -> Tensor:
    """Batch of candidate GQA blocks. Four query heads share one or two KV heads."""
    b, m, t, d = x.shape
    q, k, v, o, gate, up, down = weights.unbind(1)

    def linear(z: Tensor, w: Tensor) -> Tensor:
        return torch.bmm(z.flatten(1, 2), w).reshape(b, m, t, -1)

    def heads(w: Tensor, n: int) -> Tensor:
        y = linear(norm, w[:, :, : 4 * n]).view(b, m, t, n, 4).transpose(2, 3)
        return y.repeat_interleave(4 // n, dim=2)

    norm = F.layer_norm(x, (d,))
    attn = heads(q, 4) @ heads(k, kv).transpose(-1, -2) / 2
    mask = torch.ones(t, t, dtype=torch.bool, device=x.device).triu(1)
    a = attn.masked_fill(mask, -torch.inf).softmax(-1) @ heads(v, kv)
    x = x + linear(a.transpose(2, 3).reshape(b, m, t, d), o)
    norm = F.layer_norm(x, (d,))
    return x + linear(F.silu(linear(norm, gate)) * linear(norm, up), down)


@dataclass(frozen=True)
class Dense:
    embedding: Tensor
    readout: Tensor
    base: Tensor
    kv: int

    def run(
        self,
        tokens: Tensor,
        weights: Tensor,
        *,
        replay: bool = False,
        frozen_prefix: int = 0,
    ) -> tuple[Tensor, Tensor]:
        """Binary rematerialization keeps just the recursion frontier and four hints."""
        x = self.embedding[tokens].unsqueeze(0).expand(len(weights), -1, -1, -1)

        def visit(h: Tensor, start: int, end: int) -> tuple[Tensor, Tensor]:
            if end - start == 1:
                w = (
                    self.base[:, start].expand(len(h), -1, -1, -1)
                    if start < frozen_prefix
                    else weights[:, start]
                )
                h = block(h, w, self.kv)
                return h, gram(h).unsqueeze(1)
            mid = (start + end) // 2

            def chunk(z: Tensor, i: int, j: int) -> tuple[Tensor, Tensor]:
                if replay:
                    return cast(
                        tuple[Tensor, Tensor],
                        checkpoint(visit, z, i, j, use_reentrant=False),
                    )
                return visit(z, i, j)

            h, left = chunk(h, start, mid)
            h, right = chunk(h, mid, end)
            return h, torch.cat((left, right), 1)

        x, hints = visit(x, 0, DEPTH)
        return F.layer_norm(x[:, :, -3:-1], (D,)) @ self.readout, hints

    def fingerprint(self, tokens: Tensor, target: Tensor, in_place: bool) -> Tensor:
        return (
            target - self.run(tokens, self.base)[0].softmax(-1) if in_place else target
        )


class Hypernetwork(nn.Module):
    """A single forward pass emits all dense block residuals."""

    def __init__(self, probes: int) -> None:
        super().__init__()
        self.encode = nn.Linear(probes * 2 * VOCAB, 32)
        self.emit = nn.Linear(32, math.prod(SHAPE), bias=False)

    def forward(self, z: Tensor) -> Tensor:
        hidden = self.encode(z.flatten(1) * VOCAB).tanh()
        return cast(Tensor, self.emit(hidden).reshape(-1, *SHAPE) * 0.008)


@dataclass(frozen=True)
class Objective:
    model: Dense
    fit: Tensor
    cov: Tensor
    targets: Tensor
    hints: Tensor
    prior: Tensor
    strength: float
    damping: float

    def loss(
        self, weights: Tensor, frozen_prefix: int = 0, replay: bool = True
    ) -> Tensor:
        logits, grams = self.model.run(
            self.fit, weights, replay=replay, frozen_prefix=frozen_prefix
        )
        general, _ = self.model.run(self.cov, weights, replay=replay)
        hint_loss = (grams - self.hints).square().mean((1, 2, 3))
        return (
            kl(self.targets, logits)
            + self.strength * hint_loss
            + self.damping * kl(self.prior, general)
        )


def nll(logits: Tensor, tokens: Tensor) -> Tensor:
    labels = tokens[:, -2:].expand(len(logits), -1, -1).unsqueeze(-1)
    return -logits.log_softmax(-1).gather(-1, labels).mean((1, 2, 3))


@dataclass(frozen=True)
class Verifier:
    model: Dense
    select: Tensor
    cal: Tensor
    target: Tensor
    reference: Tensor

    @torch.no_grad()
    def score(self, weights: Tensor) -> tuple[Tensor, Tensor]:
        logits, _ = self.model.run(self.select, weights)
        general, _ = self.model.run(self.cal, weights)
        ratio = (nll(general, self.cal) - self.reference).exp()
        score = -kl(self.target, logits)
        valid = torch.isfinite(score) & (ratio > 0) & (ratio <= 1.007)
        return score.masked_fill(~valid, -torch.inf), ratio


@dataclass(frozen=True)
class Result:
    weights: Tensor
    ratio: float
    score: float
    abstained: bool
    trials: int


def choose(weights: Tensor, verifier: Verifier, trials: int) -> Result:
    scores, ratios = verifier.score(weights)
    idx = int(scores.argmax())
    abstained = not math.isfinite(float(scores[idx]))
    if abstained:
        weights = verifier.model.base
        scores, ratios = verifier.score(weights)
        idx = 0
    ratio = float(ratios[idx])
    TreeSearch().verify_inputs("P_fit", ("P_select", "G_cal"), ratio)
    return Result(weights[idx : idx + 1], ratio, float(scores[idx]), abstained, trials)


def step(
    objective: Objective, parents: Tensor, layer: int, noise: Tensor, open_loop: bool
) -> Tensor:
    """Differentiate through the actual prefix and fixed suffix, updating one block."""
    active = (parents[:, layer] + noise).requires_grad_()

    def splice(w: Tensor) -> Tensor:
        return torch.cat((parents[:, :layer], w[:, None], parents[:, layer + 1 :]), 1)

    loss = objective.loss(splice(active), layer if open_loop else 0)
    (grad,) = torch.autograd.grad(loss.sum(), active)
    with torch.no_grad():
        scale = grad.square().mean((1, 2, 3), keepdim=True).sqrt().clamp_min(1e-7)
        return splice(active - 0.0009 * grad / scale)


def stream(
    objective: Objective, verifier: Verifier, start: Tensor, variant: str, seed: int
) -> Result:
    """Eight total children per depth, or equal work in two sequential controls."""
    tree = TreeSearch()
    if variant not in ("s1", "open_loop", "tree", "long", "best"):
        raise ValueError(variant)
    generator = torch.Generator(device=start.device).manual_seed(seed)
    breadth = {"tree": tree.candidates_per_layer, "best": tree.beam_width}.get(
        variant, 1
    )
    steps = {"tree": 1, "long": 8}.get(variant, 2)
    current = start.detach().expand(breadth, -1, -1, -1, -1)
    initial = choose(start.detach(), verifier, 0)
    current = initial.weights.expand_as(current)
    last = start.new_full((breadth,), initial.score)
    retention = start.new_full((breadth,), initial.ratio)
    accepted = torch.zeros(breadth, dtype=torch.bool, device=start.device)
    for layer in range(DEPTH):
        for _ in range(steps):
            noise = (
                torch.randn(
                    current[:, layer].shape, generator=generator, device=start.device
                )
                * 0.00035
            )
            candidates = step(objective, current, layer, noise, variant == "open_loop")
            scores, ratios = verifier.score(candidates)
            if variant == "tree":
                # Infeasible children never advance. Repeat survivors to fill a short beam.
                valid = scores.isfinite().sum().item()
                if valid:
                    ranks = torch.arange(breadth, device=start.device) % min(
                        tree.beam_width, int(valid)
                    )
                    indices = scores.argsort(descending=True)[ranks]
                    tree.verify_inputs(
                        "P_fit", ("P_select", "G_cal"), float(ratios[indices].max())
                    )
                    current = candidates[indices]
                    last, retention = scores[indices], ratios[indices]
                    accepted.fill_(True)
            else:
                last = torch.where(scores.isfinite(), scores, last)
                retention = torch.where(scores.isfinite(), ratios, retention)
                accepted |= scores.isfinite()
                current = torch.where(
                    scores.isfinite()[:, None, None, None, None], candidates, current
                )
            if start.is_cuda:
                verify_vram_budget(torch.cuda.max_memory_allocated())
    winner = int(last.argmax())
    tree.verify_inputs("P_fit", ("P_select", "G_cal"), float(retention[winner]))
    return Result(
        current[winner : winner + 1],
        float(retention[winner]),
        float(last[winner]),
        initial.abstained and not bool(accepted[winner]),
        DEPTH * steps * breadth,
    )
