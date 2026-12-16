"""FP64 streaming, reduced rank regression and block variable projection."""

from collections.abc import Iterator
from typing import NamedTuple

import torch
from torch import Tensor

from circuits import Circuit, D, H, draw, features, normal, response, rng

BUDGETS = (32, 64, 128, 256, 512, 1024, 2048, 4096, 16384)
RANKS = (2, 4, 8, 16, 32, 64, 128)
METHODS = (
    "fisher_anchor_gsvd_coupled_varpro",
    "one_shot_behavioral_ridge_svd",
    "raw_weight_space_ridge_hypernet",
    "active_prefix_tree_gsvd_varpro",
)
EYE = torch.eye(D, dtype=torch.float64, device="cpu")
ANCHORS = features(draw(9123, 1024))
ANCHOR = ANCHORS.T @ ANCHORS / len(ANCHORS) + 0.2 * EYE
RIDGE = 0.055


class Stats(NamedTuple):
    gram: Tensor
    cross: Tensor


def statistics(z: Tensor, y: Tensor) -> Stats:
    return Stats(z.T @ z / len(z), z.T @ y / len(z))


def accumulate(
    model: Circuit,
    seed: int,
    budgets: tuple[int, ...] = BUDGETS,
    active: bool = False,
    batch: int = 256,
) -> Iterator[Stats]:
    g = rng(seed)
    gram = torch.zeros_like(EYE)
    cross = torch.zeros_like(EYE)
    count = 0
    # Two continuations of each half-input share a prefix. Update leverage
    # only at fixed tree boundaries, independent of the accumulation batch.
    precision = torch.linalg.inv(ANCHOR)
    for limit in budgets:
        while count < limit:
            n = min(limit - count, batch, 32 - count % 32 if active else batch)
            if active:
                pair = normal(g, n, 3, D // 2)
                x = torch.cat((pair[:, 0:1].expand(-1, 2, -1), pair[:, 1:]), 2).reshape(
                    2 * n, D
                )
                z = features(x)
                leverage = ((z @ precision) * z).sum(1).view(n, 2)
                idx = 2 * torch.arange(n, device="cpu") + leverage.argmax(1)
                x, z = x[idx], z[idx]
            else:
                x = normal(g, n, D)
                z = features(x)
            gram.addmm_(z.T, z)
            cross.addmm_(z.T, response(model, x))
            count += n
            if active and count % 32 == 0:
                precision = torch.linalg.inv(gram + 32 * ANCHOR)
        yield Stats(gram / count, cross / count)


def truncations(w: Tensor, ranks: tuple[int, ...]) -> dict[int, Tensor]:
    u, s, v = torch.linalg.svd(w, full_matrices=False)
    return {r: (u[:, :r] * s[:r]) @ v[:r] for r in ranks}


def ridge_svd(stats: Stats, rank: int) -> Tensor:
    return truncations(
        torch.linalg.solve(stats.gram + RIDGE * EYE, stats.cross), (rank,)
    )[rank]


def objective(stats: Stats, w: Tensor) -> float:
    return float((w * ((stats.gram + RIDGE * ANCHOR) @ w - 2 * stats.cross)).sum())


def gsvd(fisher: Tensor, anchor: Tensor) -> Tensor:
    # Generalized right singular vectors via the definite Gram pair.
    lower = torch.linalg.cholesky(anchor)
    inv = torch.linalg.inv(lower)
    values, q = torch.linalg.eigh(inv @ fisher @ inv.T)
    basis: Tensor = (inv.T @ q) / (values.clamp_min(0) + RIDGE).sqrt()
    return basis


def coupled_grid(
    stats: Stats, ranks: tuple[int, ...] = RANKS, trace: list[float] | None = None
) -> dict[int, Tensor]:
    gram = stats.gram + RIDGE * ANCHOR
    blocks = (slice(0, H), slice(H, D))
    bases = [gsvd(stats.gram[b, b], ANCHOR[b, b]) for b in blocks]
    output = {}
    for r in ranks:
        w = torch.zeros_like(gram)
        loss = 0.0
        if trace is not None:
            trace.append(loss)
        for _ in range(3):
            for j, b in enumerate(blocks):
                other = blocks[1 - j]
                residual = stats.cross[b] - gram[b, other] @ w[other]
                basis = bases[j]
                # Project out writes, optimize the read subspace, recover writes.
                u, _, _ = torch.linalg.svd(basis.T @ residual, full_matrices=False)
                read = basis @ u[:, : r // 2]
                candidate = read @ (read.T @ residual)
                before = w[b].clone()
                w[b] = candidate
                new = objective(stats, w)
                if new < loss:
                    loss = new
                else:
                    w[b] = before
                if trace is not None:
                    trace.append(loss)
        output[r] = w
    return output


def coupled(stats: Stats, rank: int, trace: list[float] | None = None) -> Tensor:
    return coupled_grid(stats, (rank,), trace)[rank]
