"""Nested mode generator, shape conditioning and canonical-coordinate editing."""

from collections.abc import Callable
from functools import lru_cache
from typing import cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from weight_editing.context_damped_multiblock import DampedMetric

from .observability import Shape, Weights, canonicalize, norm, restore, states

K = 192


@lru_cache(None)
def particles(n: int, device: str) -> Tensor:
    u = (torch.arange(n, device=device) + 0.5) / n
    s = torch.quasirandom.SobolEngine(12, scramble=True, seed=53).draw(n).to(device)  # type: ignore[no-untyped-call]
    return torch.cat([u[:, None], F.normalize(s - 0.5, dim=1)], 1)


@lru_cache(None)
def byte_rows(tokens: tuple[bytes, ...], device: str) -> Tensor:
    if not tokens or not all(tokens):
        raise ValueError("Need nonempty byte strings")
    width = max(map(len, tokens))
    return torch.tensor(
        [list(t) + [256] * (width - len(t)) for t in tokens], device=device
    )


class UniversalAnyToAnyDecoder(nn.Module):
    prior: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("prior", torch.zeros(8, 256))
        self.byte = nn.Embedding(257, 64, padding_idx=256)
        self.gru = nn.GRUCell(64, 64)
        self.condition = nn.Sequential(
            nn.Linear(8 * 256, 128), nn.SiLU(), nn.Linear(128, 64)
        )
        self.arch = nn.Linear(6, 64)
        self.depth = nn.Linear(5, 64)

        def module(n: int, out: int) -> nn.Sequential:
            return nn.Sequential(nn.Linear(n, 128), nn.SiLU(), nn.Linear(128, out))

        self.tokens = module(128, 2 * K)
        self.feed = module(77, 3 * K)
        self.attention = module(103, 4 * K)
        self.gain = module(64, 3 * K)

    def forward(
        self, y: Tensor | None, a: Shape, token_bytes: tuple[bytes, ...]
    ) -> Weights:
        if min(a) <= 0:
            raise ValueError("Expected positive dimensions")
        if a.d > K:
            raise ValueError("Width exceeds mode frame")
        device = str(self.prior.device)
        delta = torch.zeros(64, device=device)
        if y is not None:
            if y.shape != self.prior.shape or not torch.isfinite(y).all():
                raise ValueError("Expected a finite 8 by 256 fingerprint")
            delta = self.condition((y - self.prior).flatten() * 5) - self.condition(
                torch.zeros_like(self.prior).flatten()
            )
        c = (
            self.arch(
                torch.tensor(list(a), device=device)
                / torch.tensor([6, 160, 480, 8, 4, 640], device=device)
            )
            + delta
        )
        table = byte_rows(token_bytes, device)
        if len(table) != a.vocab:
            raise ValueError("Vocabulary mismatch")
        h = torch.zeros(a.vocab, 64, device=device)
        for col in table.T:
            h = torch.where((col != 256)[:, None], self.gru(self.byte(col), h), h)
        e, r = self.tokens(torch.cat([h, c.expand_as(h)], 1)).chunk(2, -1)
        w = {
            "embed": e[:, : a.d],
            "head": r[:, : a.d],
            "final": 1 + self.gain(c)[: a.d],
        }
        tau = (torch.arange(a.layers, device=device) + 0.5) / a.layers
        t = tau * 2 * torch.pi
        z = c + self.depth(
            torch.stack([tau, t.cos(), t.sin(), (2 * t).cos(), (2 * t).sin()], 1)
        )

        def rows(query: Tensor) -> Tensor:
            return torch.cat(
                [
                    query.expand(a.layers, -1, -1),
                    z[:, None, :].expand(-1, len(query), -1),
                ],
                2,
            )

        ff = self.feed(rows(particles(a.ff, device))).unflatten(-1, (3, K))[..., : a.d]
        g = a.heads // a.kv
        query = torch.cat(
            [
                particles(a.kv, device).repeat_interleave(g * a.h, 0),
                particles(g, device).repeat_interleave(a.h, 0).repeat(a.kv, 1),
                particles(a.h, device).repeat(a.heads, 1),
            ],
            1,
        )
        att = self.attention(rows(query)).view(a.layers, a.kv, g, a.h, 4, K)[..., : a.d]
        gamma = self.gain(z).view(a.layers, 3, K)
        for i in range(a.layers):
            p = f"{i}."
            gate, up, down = ff[i].unbind(1)
            q, k, v, o = att[i].unbind(-2)
            w.update(
                {
                    p + "gate": gate,
                    p + "up": up,
                    p + "down": down.T / a.layers,
                    p + "q": q.reshape(a.d, a.d),
                    p + "k": k.mean(1).reshape(-1, a.d),
                    p + "v": v.mean(1).reshape(-1, a.d),
                    p + "o": o.reshape(a.d, a.d).T / a.layers,
                    p + "attn": 1 + gamma[i, 0, : a.d],
                    p + "mlp": 1 + gamma[i, 1, : a.d],
                }
            )
        return w

    def generate(
        self, y: Tensor | None, a: Shape, token_bytes: tuple[bytes, ...]
    ) -> Weights:
        return cast(Weights, self(y, a, token_bytes))


def polish_readout(
    chart: Weights,
    shape: Shape,
    prompts: Tensor,
    anchors: Tensor,
    target: Tensor,
    projection: Tensor,
    *,
    ridge: float = 80.0,
    cap: float = 0.025,
) -> Weights:
    """Lift probability residuals through a token-to-byte map before inverse transport.

    Rows of projection assign tokens to first-byte classes. Prompts and general
    anchors must be disjoint from the evaluation inputs.
    """
    if (
        target.ndim != 2
        or len(target) != len(prompts)
        or projection.shape != (shape.vocab, target.shape[1])
        or not 0 < cap <= 1
    ):
        raise ValueError("Inconsistent readout dimensions or cap")
    if (
        not torch.isfinite(target).all()
        or (target < 0).any()
        or not torch.allclose(target.sum(1), torch.ones_like(target[:, 0]))
    ):
        raise ValueError("Expected target probabilities")
    if (
        not ((projection == 0) | (projection == 1)).all()
        or not (projection.sum(1) == 1).all()
    ):
        raise ValueError("Expected one byte class per token")

    def keys(ids: Tensor) -> Tensor:
        return (norm(states(chart, shape, ids)[-1]) * chart["final"]).double()

    h = keys(prompts)[:, -1]
    general = keys(anchors).flatten(0, 1)
    metric = DampedMetric.fit(general.T, 0.1)
    proj = projection.to(h)
    head = chart["head"]
    current = (h @ head.double().T).softmax(-1) @ proj
    residual = (
        target.to(h).clamp_min(1e-8).log() - current.clamp_min(1e-8).log()
    ) @ proj.T
    update = metric.solve(h.T, (residual - residual.mean(1, keepdim=True)).T, ridge)
    step = update * torch.clamp(
        cap * head.norm() / update.norm().clamp_min(1e-12), max=1.0
    )
    return {**chart, "head": head + step.to(head)}


def edit(
    user: Weights,
    shape: Shape,
    probes: Tensor,
    delta: Weights,
    *,
    polish: Callable[[Weights], Weights] | None = None,
    radius: float = 0.015,
) -> Weights:
    """Transport a chart differential through the inverse witness after optional polish.

    Shared embedding/readout updates require a separate tie-preserving constraint.
    """
    if user["head"].data_ptr() == user["embed"].data_ptr():
        raise ValueError("Editing requires untied weights")
    if not 0 < radius <= 1:
        raise ValueError("Invalid relative edit radius")
    for k, v in delta.items():
        if (
            k not in user
            or v.ndim != 2
            or v.shape != user[k].shape
            or not torch.isfinite(v).all()
        ):
            raise ValueError("Invalid chart differential")
    if not any(bool(v.any()) for v in delta.values()):
        return user
    chart, witness = canonicalize(
        {k: v.double() for k, v in user.items()}, shape, probes
    )
    for k, v in delta.items():
        diff = v.to(chart[k])
        chart[k] = chart[k] + diff * torch.clamp(
            radius * chart[k].norm() / diff.norm().clamp_min(1e-12), max=1.0
        )
    result = restore(polish(chart) if polish else chart, shape, witness)
    return {k: v.to(user[k]) for k, v in result.items()}
