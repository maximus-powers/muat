"""Probe sensitivities and a covariance-damped matched update."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from weight_decoding.generation import widen

from algebra import coordinates, perturb
from measure import chat, likelihood, training_rows
from panel import pairs, prose

WIDTH = 256


def rank(model: Any, tok: Any) -> tuple[list[float], list[Tensor]]:
    # Absolute sensitivity to infinitesimal multiplicative channel masks.
    rows = pairs("probe")
    masks = [
        torch.ones(layer.mlp.up_proj.out_features, device="cuda", requires_grad=True)
        for layer in model.model.layers
    ]

    def mask(i: int) -> Any:
        def hook(module: Any, inputs: tuple[Tensor, ...]) -> tuple[Tensor]:
            return (inputs[0] * masks[i].to(inputs[0]),)

        return hook

    handles = [
        layer.mlp.down_proj.register_forward_pre_hook(mask(i))
        for i, layer in enumerate(model.model.layers)
    ]
    totals = [torch.zeros_like(m) for m in masks]
    for q in rows:
        text = chat(tok, q.problem())
        ids = tok.encode(text, add_special_tokens=False, return_tensors="pt").cuda()
        logits = model(ids, logits_to_keep=1).logits[0, -1].float()
        objective = logits.topk(2).values.diff().sum()
        for total, grad in zip(
            totals, torch.autograd.grad(objective, masks), strict=True
        ):
            total.add_(grad.abs() / len(rows))
    for h in handles:
        h.remove()
    return [float(t.norm()) for t in totals], [t.topk(WIDTH).indices for t in totals]


@torch.no_grad()
def covariance(model: Any, tok: Any) -> list[Tensor]:
    matrices = []

    def capture(module: Any, inputs: tuple[Tensor, ...]) -> None:
        x = inputs[0].flatten(0, 1).float()
        c = x.T @ x / len(x)
        c /= c.diag().mean().clamp_min(1e-12)
        matrices.append(torch.linalg.inv(torch.eye(len(c), device=x.device) + 0.5 * c))

    hooks = [
        layer.mlp.register_forward_pre_hook(capture) for layer in model.model.layers
    ]
    model.model(
        **tok(
            prose("cov"), padding=True, return_tensors="pt", add_special_tokens=False
        ).to("cuda")
    )
    for h in hooks:
        h.remove()
    return matrices


class Edited(nn.Module):
    def __init__(self, base: Any, idx: Tensor, width: int, cold: bool):
        super().__init__()
        self.base = base
        self.idx = idx
        self.width = width
        self.cold = cold
        gate, up, down = self.original()
        read = torch.cat([gate[idx], up[idx]], 1)
        copies, _ = widen(read, down[:, idx], 2 * WIDTH)
        extra = down[:, idx].T.float()
        self.origin = torch.stack(
            [
                gate[idx],
                up[idx],
                extra,
                *copies[WIDTH:].chunk(2, 1),
                torch.zeros_like(extra) if cold else perturb(extra),
            ]
        ).float()
        self.values = nn.Parameter(self.origin.clone())
        self.cached: tuple[Tensor, ...] | None = None

    def original(self) -> tuple[Tensor, Tensor, Tensor]:
        return (
            self.base.gate_proj.weight,
            self.base.up_proj.weight,
            self.base.down_proj.weight,
        )

    def build(self, v: Tensor, w: int) -> tuple[Tensor, ...]:
        g, u, d = self.original()
        a, b, c, e, f, k = v.to(g).unbind()
        return (
            g.index_copy(0, self.idx, a),
            u.index_copy(0, self.idx, b),
            d.index_copy(1, self.idx, c.T),
            e[:w],
            f[:w],
            k[:w].T,
        )

    def forward(self, x: Tensor) -> Tensor:
        g, u, d, e, f, k = (
            self.cached if self.cached is not None else self.build(self.values, WIDTH)
        )
        gate, up = F.linear(x, g), F.linear(x, u)
        h = F.silu(gate) * up
        w = len(e)
        if not w:
            return F.linear(h, d)
        idx = self.idx[:w]
        first = h.index_select(-1, idx)
        # A separate skinny GEMM can round differently from the full one.
        # Reuse the actual parent preactivation plus a zero-at-init residual.
        extra_gate = gate.index_select(-1, idx) + F.linear(
            x, e - g.index_select(0, idx)
        )
        extra_up = up.index_select(-1, idx) + F.linear(x, f - u.index_select(0, idx))
        second = F.silu(extra_gate) * extra_up
        active = (torch.arange(w, device=x.device) < self.width).to(x)
        avg, diff = coordinates(
            first, second, active * int(not self.cold), active * int(self.cold)
        )
        return F.linear(h.index_copy(-1, idx, avg), d) + F.linear(diff, k)

    @torch.no_grad()
    def apply_scale(self, alpha: float) -> None:
        self.cached = self.build(self.origin.lerp(self.values, alpha), self.width)

    def state(self) -> dict[str, Tensor]:
        if self.cached is None:
            raise ValueError("Unprojected")
        g, u, d, e, f, k = self.cached
        return {
            "index": self.idx.cpu(),
            "replace": torch.stack([g[self.idx], u[self.idx], d[:, self.idx].T]).cpu(),
            "append": torch.stack([e, f, k.T]).cpu(),
        }

    def restore(self, record: dict[str, Tensor]) -> None:
        v = self.origin.clone()
        v[:3] = record["replace"]
        v[3:, : self.width] = record["append"]
        self.cached = self.build(v, self.width)


def train(
    model: Any,
    tok: Any,
    blocks: list[Edited],
    metrics: list[Tensor],
    target: Tensor,
    trusted: bool,
) -> int:
    rows = pairs("fit")
    tokens = 0
    for start in range(0, len(rows), 4):
        batch = rows[start : start + 4]
        scores, nll, count = likelihood(model, tok, training_rows(tok, batch))
        tokens += count
        answer = [
            (chat(tok, q.question), str(q.intermediate) + " units.") for q in batch
        ] + [
            (chat(tok, q.branch(q.intermediate)), str(q.final) + " units.")
            for q in batch
        ]
        _, short, cost = likelihood(model, tok, answer)
        tokens += cost
        gold = [4 * i + q.finals.index(q.final) for i, q in enumerate(batch)]
        kl = F.kl_div(
            (80 * scores.view(-1, 4)).log_softmax(1),
            target[start : start + 4],
            reduction="batchmean",
        )
        loss = kl + 0.5 * nll[gold].mean() + short.mean()
        torch.autograd.backward(loss)
        if (start + 4) % 48 == 0:
            with torch.no_grad():
                for block, metric in zip(blocks, metrics, strict=True):
                    grad = block.values.grad
                    if grad is None:
                        raise ValueError("Missing gradient")
                    step = grad / grad.square().mean(
                        (1, 2), keepdim=True
                    ).sqrt().clamp_min(1e-12)
                    damped = step @ metric
                    step = step.lerp(damped, float(trusted))
                    block.values.add_(step, alpha=-0.00012)
                    block.values.grad = None
    return tokens
