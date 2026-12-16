"""Two-token dense teachers and the synthetic task distribution."""

from dataclasses import dataclass
from itertools import product
from math import sqrt

import torch
from torch import Tensor, nn
from torch.nn import functional as F

D = 16
H = 4 * D
GRID = list(product((8, 16, 32, 64), (0.02, 0.05)))
PROBES = 128
SHAPES = [(D, D)] * 4 + [(D, H), (D, H), (H, D), (1, D)]
SIZE = sum(a * b for a, b in SHAPES)
BASES = ["orthogonal"] + [
    kind + "_" + seed for kind in ("tangled", "gate", "up") for seed in "ABC"
]
STEPS = 120
ALPHA = 16.0


def rng(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def unit(x: Tensor) -> Tensor:
    return F.normalize(x, dim=-1)


def initial(seed: int, orthogonal: bool = False) -> Tensor:
    g = rng(seed)
    matrices = []
    for i, (a, b) in enumerate(SHAPES):
        x = torch.randn(a, b, generator=g)
        if i == 7:
            x = torch.ones_like(x)
        elif orthogonal:
            x = torch.linalg.qr(x if a >= b else x.T, mode="reduced").Q
            if a < b:
                x = x.T
        else:
            x = x / sqrt(a)
        matrices.append((x * (0.25 if i in (3, 6) else 1)).flatten())
    return torch.cat(matrices)


def unpack(w: Tensor) -> list[Tensor]:
    return [
        part.reshape(*w.shape[:-1], a, b)
        for part, (a, b) in zip(
            w.split([a * b for a, b in SHAPES], dim=-1),  # type: ignore[no-untyped-call]
            SHAPES,
            strict=True,
        )
    ]


def norm(x: Tensor, gain: Tensor) -> Tensor:
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * gain


def features(w: Tensor, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return residual stream, down-projection design, down weights and preactivation."""
    q, k, v, o, gate, up, down, gain = unpack(w)
    z = norm(x, gain)
    queries = (z @ q).unflatten(-2, (-1, 2))  # type: ignore[no-untyped-call]
    keys = (z @ k).unflatten(-2, (-1, 2))  # type: ignore[no-untyped-call]
    values = (z @ v).unflatten(-2, (-1, 2))  # type: ignore[no-untyped-call]
    attn = (queries @ keys.transpose(-1, -2) / sqrt(D)).softmax(-1)
    h = x + (attn @ values).flatten(-3, -2) @ o
    u = norm(h, gain)
    pre = u @ gate
    return h, F.silu(pre) * (u @ up), down, pre


def block(w: Tensor, x: Tensor) -> Tensor:
    h, z, down, _ = features(w, x)
    return h + z @ down


def rescale(w: Tensor, index: int) -> Tensor:
    parts = unpack(w.clone())
    parts[index].mul_(ALPHA)
    parts[6].div_(ALPHA)
    return torch.cat([p.flatten() for p in parts])


@dataclass
class World:
    cell: int
    keys: Tensor
    values: Tensor
    modes: Tensor

    @classmethod
    def make(cls, cell: int) -> "World":
        m, _ = GRID[cell]
        g = rng(100 + cell)
        return cls(
            cell,
            unit(torch.randn(m, D, generator=g)),
            unit(torch.randn(m, D, generator=g)),
            torch.randn(m, 4, generator=g) / 2,
        )

    def scores(self, x: Tensor) -> Tensor:
        return ((unit(x) @ self.keys.T - 0.35).relu() / 0.65).square()

    def panel(self, seed: int, n: int) -> Tensor:
        # Rank whole sequences by disagreement with the identity background law.
        m, s = GRID[self.cell]
        g = rng(seed)
        background = torch.randn(n // 2, D, generator=g)
        rows: list[Tensor] = []
        while sum(len(r) for r in rows) < 2 * n:
            mask = torch.rand(8 * n, m, generator=g) < s
            active = mask[mask.any(-1)]
            rows.append(active.float() @ self.keys)
        sparse = unit(torch.cat(rows)[: 2 * n]) * sqrt(D) + 0.18 * torch.randn(
            2 * n, D, generator=g
        )
        energy = (
            (self.scores(sparse) @ self.values).square().sum(-1).reshape(-1, 2).sum(-1)
        )
        task = sparse.reshape(-1, 2, D)[energy.topk(n // 4).indices].flatten(0, 1)
        return torch.cat((background, task))

    def train(self, seeds: list[int], neutral: bool = False) -> Tensor:
        # Independent SGD replicas. Summing the per-model objectives preserves step size.
        w = nn.Parameter(torch.stack([initial(seed) for seed in seeds]))
        opt = torch.optim.SGD([w], lr=0.035, momentum=0.8)
        panels = torch.stack([self.panel(seed + 1, 1024) for seed in seeds])
        codes = torch.stack([torch.randn(4, generator=rng(seed + 2)) for seed in seeds])
        if neutral:
            codes.zero_()
        amplitudes = 1.5 + 1.25 * (codes @ self.modes.T).tanh()
        y = panels + (self.scores(panels) * amplitudes[:, None, :]) @ self.values
        generators = [rng(seed + 3) for seed in seeds]
        batch = torch.arange(len(seeds))[:, None]
        for _ in range(STEPS):
            idx = torch.stack(
                [torch.randint(512, (32,), generator=g) for g in generators]
            )
            ids = (2 * idx[:, :, None] + torch.arange(2)).flatten(1)
            loss = (block(w, panels[batch, ids]) - y[batch, ids]).square().sum() / 64
            opt.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]
            opt.step()
        return w.detach()


def bases(world: World) -> Tensor:
    tangled = list(
        world.train([10000 + 100 * world.cell + i * 10 for i in range(3)], neutral=True)
    )
    return torch.stack(
        [
            initial(800, True),
            *tangled,
            *[rescale(w, i) for i in (4, 5) for w in tangled],
        ]
    )


@dataclass
class Cohort:
    probes: Tensor
    target: Tensor
    fresh: Tensor
    truth: Tensor
    retained: Tensor
    observed: Tensor
    ids: list[int]


def cohort(start: int, count: int, retained: Tensor) -> Cohort:
    probes, targets, fresh, truth, ids = [], [], [], [], []
    for cell in range(len(GRID)):
        world = World.make(cell)
        seeds = [start + 1000 * cell + 10 * j for j in range(count)]
        teachers = world.train(seeds)
        p = world.panel(500 + cell, PROBES).expand(count, -1, -1)
        x = torch.stack([world.panel(seed + 4, 256) for seed in seeds])
        probes.append(p)
        targets.append(block(teachers, p))
        fresh.append(x)
        truth.append(block(teachers, x))
        ids.extend(seeds)
    panel = torch.cat(probes)
    weights = retained.repeat_interleave(count, 0)
    return Cohort(
        panel,
        torch.cat(targets),
        torch.cat(fresh),
        torch.cat(truth),
        weights,
        block(weights, panel[:, None]),
        ids,
    )
