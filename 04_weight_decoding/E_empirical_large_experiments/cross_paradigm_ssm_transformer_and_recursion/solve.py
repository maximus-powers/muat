"""CPU-only reduced-rank compilation in the final residual block."""

from __future__ import annotations

import math
from typing import TypeAlias

from torch import Tensor
from weight_decoding.regression import ridge_dual  # type: ignore[import-untyped]

from runtime import torch

Bank: TypeAlias = dict[str, Tensor]
VAL = 8320
ANCHOR = VAL + 384
LIMIT = 1.01


def clr(x: Tensor) -> Tensor:
    return x - x.mean(-1, keepdim=True)


def kl(target: Tensor, pred: Tensor) -> Tensor:
    log = target.log_softmax(-1)
    return (log.exp() * (log - pred.log_softmax(-1))).sum(-1)


def branch_rows(branches: Tensor) -> Tensor:
    return (128 + branches[:, None] * 2 + torch.arange(2)).flatten()


def gsvd(x: Tensor, a: Tensor, fisher: Tensor, rank: int) -> Tensor:
    """Right generalized singular directions of Fisher-scaled X against damped A."""
    gram = a.T @ a / len(a)
    chol = torch.linalg.cholesky(
        gram
        + torch.eye(len(gram), dtype=x.dtype)
        * gram.diag().mean().clamp_min(1e-12)
        * 0.05
    )
    white = torch.linalg.solve_triangular(chol, x.T, upper=False).T
    _, _, vt = torch.linalg.svd(white * fisher.sqrt()[:, None], full_matrices=False)
    result: Tensor = torch.linalg.solve_triangular(chol.T, vt[:rank].T, upper=True)
    return result


def directions(
    x: Tensor, a: Tensor, fisher: Tensor, rank: int, seed: int, random: bool
) -> Tensor:
    rng = torch.Generator().manual_seed(seed)
    basis = torch.randn(x.size(1), 48, generator=rng, dtype=x.dtype) / math.sqrt(
        x.size(1)
    )
    v = basis[:, :rank] if random else basis @ gsvd(x @ basis, a @ basis, fisher, rank)
    return v / (x @ v).square().mean(0).sqrt().clamp_min(1e-12)


def initial(data: Bank) -> Bank:
    width = data["norm"].numel()
    return {
        "left": torch.empty((data["x"].size(1), 0), dtype=torch.float64),
        "right": torch.empty((0, width), dtype=torch.float64),
        "read": torch.empty((width, 0), dtype=torch.float64),
        "write": torch.empty((0, len(data["lex"])), dtype=torch.float64),
    }


def merge(old: Bank, delta: Bank, scale: float) -> Bank:
    return {
        k: torch.cat(
            (old[k], v * scale if k in ("right", "write") else v),
            dim=0 if k in ("right", "write") else 1,
        )
        for k, v in delta.items()
    }


def residual(data: Bank, edit: Bank, idx: Tensor) -> Tensor:
    return (
        data["r"][idx].double()
        + (data["x"][idx].double() @ edit["left"]) @ edit["right"]
    )


def normalize(data: Bank, r: Tensor) -> Tensor:
    return (
        r * torch.rsqrt(r.square().mean(-1, keepdim=True) + data["eps"]) * data["norm"]
    )


def compact_head(data: Bank, edit: Bank) -> Tensor:
    return data["head"][data["lex"]].double().T + edit["read"] @ edit["write"]


def logits(data: Bank, edit: Bank, idx: Tensor) -> Tensor:
    return normalize(data, residual(data, edit, idx)) @ compact_head(data, edit)


def nll(data: Bank, edit: Bank) -> float:
    """Full native vocabulary and every within-passage transition."""
    h = normalize(data, residual(data, edit, torch.arange(ANCHOR, len(data["r"]))))
    total = 0.0
    for i in range(0, len(h), 128):
        chunk = h[i : i + 128]
        scores = chunk.float() @ data["head"].T
        scores[:, data["lex"]] += ((chunk @ edit["read"]) @ edit["write"]).float()
        total += float(
            torch.nn.functional.cross_entropy(
                scores, data["labels"][i : i + 128], reduction="sum"
            )
        )
    return total / len(h)


def fit(
    data: Bank,
    old: Bank,
    idx: Tensor,
    target: Tensor,
    rank: int,
    seed: int,
    random: bool = False,
) -> Bank:
    """Profile out the linear head at each nonlinear projection step."""
    anchor = torch.arange(ANCHOR, len(data["r"]))
    x = data["x"][idx].double()
    r = residual(data, old, idx)
    h = normalize(data, r)
    w = compact_head(data, old)
    p = (h @ w).softmax(-1)
    fisher = (1 - p.square().sum(-1)).clamp_min(1e-6)
    left = directions(x, data["x"][anchor].double(), fisher, rank, seed, random)
    read = directions(
        h, normalize(data, residual(data, old, anchor)), fisher, rank, seed + 1, random
    )
    # Pull back forward KL through the current head and RMS normalization.
    grad = ((target.softmax(-1) - p) @ w.T) * data["norm"]
    inv = torch.rsqrt(r.square().mean(-1, keepdim=True) + data["eps"])
    grad = inv * (grad - r * (grad * r).mean(-1, keepdim=True) * inv.square())
    right = (x @ left).T @ grad / len(x)
    right = (
        right
        / right.square().mean().sqrt().clamp_min(1e-12)
        * r.square().mean().sqrt()
        / math.sqrt(rank)
    )
    best = math.inf
    answer: Bank = {}
    for step in (0.002, 0.008, 0.032, 0.128):
        new = normalize(data, r + step * ((x @ left) @ right))
        base = new @ w
        z = new @ read
        dual = ridge_dual(z.T, 0.05 * len(z), torch.ones(rank, dtype=z.dtype))
        write = dual @ clr(target - base)
        loss = float(kl(target, base + z @ write).mean())
        if loss < best:
            answer = {"left": left, "right": step * right, "read": read, "write": write}
            best = loss
    if not answer:
        raise ValueError("No finite profile")
    return answer


def gated(
    data: Bank, old: Bank, delta: Bank, baseline: float
) -> tuple[Bank, float, float]:
    for power in range(24):
        scale = 0.5**power
        edit = merge(old, delta, scale)
        ratio = math.exp(nll(data, edit) - baseline)
        if ratio <= LIMIT:
            return edit, ratio, scale
    raise ValueError("Anchor constraint infeasible")


def mine(data: Bank, edit: Bank, target: Tensor, pool: Tensor) -> Tensor:
    losses = []
    for start in range(0, len(pool), 256):
        ids = pool[start : start + 256]
        idx = branch_rows(ids)
        losses.append(
            kl(target[idx].double(), logits(data, edit, idx)).reshape(-1, 2).mean(1)
        )
    return pool[torch.argsort(torch.cat(losses), descending=True, stable=True)[:1024]]
