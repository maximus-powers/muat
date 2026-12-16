"""Known-support two-block residual teachers and exact reparameterizations."""

import math
from dataclasses import dataclass

import torch
from behavioral_fingerprinting.active import profile_silu_scale
from torch import Tensor
from torch.nn import functional as F

from meters import OUTPUTS, D, queries, slack

LOADS = (0.5, 1.0, 2.0, 4.0, 8.0)


@dataclass
class Teacher:
    gates: Tensor
    up: Tensor
    down: Tensor
    scales: Tensor
    skip: Tensor
    stale: Tensor
    read: Tensor
    head: Tensor

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        z = x @ self.skip
        for g, u, v, a in zip(self.gates, self.up, self.down, self.scales, strict=True):
            t = z @ g - 1.25
            z = z + (F.silu(a * t) * (t > 0) * (z @ u)) @ v
        h = z + x @ self.stale
        return (h @ self.read) @ self.head, h

    def twin(self) -> "Teacher":
        r = orthogonal()
        p = torch.randperm(64)
        c = torch.logspace(-1, 1, 64)
        basis = orthogonal(OUTPUTS) @ torch.diag(
            torch.linspace(0.4, 2.0, OUTPUTS, dtype=torch.double)
        )
        # The final residual coordinates additionally undergo nonorthogonal scaling.
        s = torch.diag(torch.logspace(-1, 1, D, dtype=torch.double))
        return ScaledTeacher(
            r.T @ self.gates[:, :, p],
            (r.T @ self.up[:, :, p]) * c,
            (self.down[:, p] @ r) / c[:, None],
            self.scales[:, p],
            self.skip @ r,
            self.stale @ r,
            r.T @ self.read @ basis,
            torch.linalg.solve(basis, self.head),
            s,
        )


@dataclass
class ScaledTeacher(Teacher):
    scaling: Tensor

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        _, h = super().forward(x)
        hidden = h @ self.scaling
        return hidden @ torch.linalg.solve(self.scaling, self.read) @ self.head, hidden


def orthogonal(d: int = D) -> Tensor:
    q: Tensor = torch.linalg.qr(torch.randn(d, d, dtype=torch.double)).Q
    return q


def train(seed: int, load: float, scar: bool) -> Teacher:
    if load not in LOADS or (scar and load > 1):
        raise ValueError("invalid regime")
    torch.manual_seed(seed)

    def rand(*shape: int) -> Tensor:
        return torch.randn(*shape, dtype=torch.double)

    count = int(D * load / 2)
    g = F.normalize(rand(2, D, 64), dim=1)
    u = F.normalize(rand(2, D, 64), dim=1)
    a = 0.6 + 1.2 * torch.rand(2, 64, dtype=torch.double)
    basis = orthogonal()
    read = basis[:, :OUTPUTS]
    head = orthogonal(OUTPUTS)
    x = rand(256, D)
    # SGD on an earlier dense mapping, followed by cancellation in the new head.
    old = rand(D, D) / math.sqrt(D)
    stale = torch.zeros_like(old, requires_grad=True)
    for _ in range(32):
        loss = (x @ stale - x @ old).square().mean() * D
        stale = (
            (stale - 0.15 * torch.autograd.grad(loss, stale)[0])
            .detach()
            .requires_grad_()
        )
    clutter = stale.detach() @ (torch.eye(D) - read @ read.T) * (6 if scar else 0)
    z = x
    layers = []
    for i in range(2):
        t = z @ g[i, :, :count] - 1.25
        design = F.silu(t * a[i, :count]) * (t > 0) * (z @ u[i, :, :count])
        target = design @ F.normalize(rand(count, D), dim=1) * math.sqrt(6 / count)
        w = torch.zeros(count, D, dtype=torch.double, requires_grad=True)
        lr = 0.4 / float(torch.linalg.matrix_norm(design, ord=2).square() / len(x))
        for _ in range(32):
            loss = (design @ w - target).square().sum() / len(x)
            w = (w - lr * torch.autograd.grad(loss, w)[0]).detach().requires_grad_()
        layers.append(F.pad(w.detach(), (0, 0, 0, 64 - count)))
        z = z + design @ w.detach()
    return Teacher(
        g,
        u,
        torch.stack(layers),
        a,
        torch.eye(D, dtype=torch.double),
        clutter,
        read,
        head,
    )


def scale_error(model: Teacher) -> float:
    # Independent channel calibration with the sparsity mask disabled.
    context = queries()[:192] @ model.skip
    t = context @ model.gates[0] - 1.25
    y = F.silu(t * model.scales[0]) * (context @ model.up[0])
    est = profile_silu_scale(t, context, y)
    return float((est - model.scales[0]).abs().max())


def capacity(model: Teacher) -> dict[str, float]:
    pool = queries()[1024:1408]
    pos = pool[pool[:, 0] > 0]
    neg = pool[pool[:, 0] < 0]
    x = torch.cat([pos[:64], neg[:64], pos[64:128], queries()[1408:]])
    if len(x) != 320:
        raise ValueError("insufficient disjoint skill examples")
    y, h = model.forward(x)
    return slack(h, y, y[192:].argmax(1), 0)


def cohort(start: int, n: int) -> list[tuple[int, float, bool, Teacher]]:
    return [
        (
            i,
            load,
            load <= 1 and i % 2 == 0,
            train(start + i, load, load <= 1 and i % 2 == 0),
        )
        for load in LOADS
        for i in range(n)
    ]


def support(model: Teacher, x: Tensor) -> int:
    """Count excited channels with nonzero paths to the final output."""
    z = x
    total = 0
    for g, u, v, a in zip(model.gates, model.up, model.down, model.scales, strict=True):
        t = z @ g - 1.25
        hidden = F.silu(a * t) * (t > 0) * (z @ u)
        total += int(
            ((hidden.abs().amax(0) > 0) & ((v @ model.read).norm(dim=1) > 1e-10)).sum()
        )
        z = z + hidden @ v
    return total
