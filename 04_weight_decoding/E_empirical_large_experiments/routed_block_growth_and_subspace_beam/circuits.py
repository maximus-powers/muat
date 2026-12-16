"""FP64 Fisher/anchor generalized singular vectors and variable projection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
from behavioral_refinement import normalize_stream_state as rms
from torch import Tensor
from torch.nn.functional import normalize

torch.set_num_threads(4)
FIT = slice(0, 512)
SCREEN = slice(512, 576)
PROBE = slice(576, 704)
RANK = 8
BUDGET = 512
ROUTED = "appended_routed_circuit_blocks"
PLAIN = "appended_ungated_residual_blocks"
ISO = "iso_param_fixed_backbone_gsvd"
MERGED = "fixed_backbone_merged_low_rank"
SHUFFLE = "shuffled_fit_targets"
RANDOM = "random_router_centroids"
BASE = "unmodified_base_receiver"


class Router(NamedTuple):
    mean: Tensor
    scale: Tensor
    centers: Tensor
    threshold: Tensor


def similarity(x: Tensor, r: Router) -> Tensor:
    return normalize((x - r.mean) / r.scale) @ r.centers.T


def router(probes: Tensor, anchors: Tensor, k: int, random: bool) -> Router:
    mean = anchors.mean(0)
    scale = anchors.std(0).clamp_min(0.01)
    x = normalize((probes - mean) / scale)
    # Round-robin within domain when there are more than four centroids.
    order = torch.arange(len(x)).reshape(4, -1).T.flatten()
    centers = normalize(x[order].reshape(-1, k, x.shape[1]).mean(0))
    if random:
        centers = normalize(
            torch.randn(
                centers.shape,
                dtype=x.dtype,
                generator=torch.Generator().manual_seed(749),
            )
        )
    threshold = (normalize((anchors - mean) / scale) @ centers.T).amax(0) + 1e-10
    return Router(mean, scale, centers, threshold)


def gates(x: Tensor, r: Router, offset: float = 0.0) -> Tensor:
    margin = (similarity(x, r) - r.threshold - offset).relu()
    values, idx = margin.topk(min(2, margin.shape[1]), dim=1)
    return torch.zeros_like(margin).scatter(1, idx, values)


def eigenspace(x: Tensor, a: Tensor, weight: Tensor) -> Tensor:
    gram = a.T @ a / len(a)
    gram.diagonal().add_(0.01 * gram.diagonal().mean())
    inv = torch.linalg.inv(torch.linalg.cholesky(gram))
    signal = (x.T * weight) @ x / len(x)
    _, vectors = torch.linalg.eigh(inv @ signal @ inv.T)
    read: Tensor = inv.T @ vectors.flip(1)
    return read / (x @ read).square().mean(0).sqrt().clamp_min(1e-8)


def center(x: Tensor) -> Tensor:
    return x - x.mean(1, keepdim=True)


def update(z: Tensor, y: Tensor, pred: Tensor) -> tuple[Tensor, Tensor, float]:
    residual = y - pred
    gram = z[FIT].T @ z[FIT]
    gram.diagonal().add_(0.01 * gram.diagonal().mean() + 1e-8)
    write = torch.linalg.solve(gram, z[FIT].T @ residual[FIT])
    step = z @ write
    d = step[PROBE]
    alpha = float(
        ((d * residual[PROBE]).sum() / d.square().sum().clamp_min(1e-15)).clamp(0, 1)
    )
    return pred + alpha * step, write, alpha


class Block(NamedTuple):
    tap: int
    read: Tensor
    write: Tensor
    alpha: float


@dataclass
class Path:
    blocks: list[Block]
    prediction: Tensor
    score: float
    proposals: tuple[int, ...] = ()


@dataclass
class Design:
    x: Tensor
    anchor: Tensor
    target: Tensor
    inverse: Tensor
    reads: list[Tensor]
    shuffled: Tensor


def design(task: Tensor, anchor: Tensor, head: Tensor, teacher: Tensor) -> Design:
    # Isometry from the receiver's centered logit image to hidden width.
    x = task[:, :704].double()
    a = anchor.double()
    w = center(head.double().T)
    inverse = torch.linalg.inv(torch.linalg.cholesky(w @ w.T))
    delta = teacher[:704] - x[-1] @ w
    y = (delta @ w.T) @ inverse.T
    shuffled = y.clone()
    shuffled[FIT] = (
        (
            teacher[FIT][
                torch.randperm(512, generator=torch.Generator().manual_seed(929))
            ]
            - x[-1, FIT] @ w
        )
        @ w.T
    ) @ inverse.T
    p = teacher[FIT].softmax(1)
    fisher = (p * (delta[FIT] - (p * delta[FIT]).sum(1, keepdim=True)).square()).sum(1)
    reads = [eigenspace(rms(h[FIT]), rms(b), fisher) for h, b in zip(x, a, strict=True)]
    return Design(x, a, y, inverse, reads, shuffled)


def candidate_counts(width: int, depth: int) -> list[int]:
    if BUDGET % depth or width > BUDGET // depth:
        raise ValueError("search budget")
    return [BUDGET // depth] * depth


def routing(data: Design, method: str, k: int) -> Router | None:
    if method in (PLAIN, MERGED):
        return None
    return router(data.x[-1, PROBE], data.anchor[-1], k, method == RANDOM)


def expand(data: Design, parent: Path, method: str, proposal: int, g: Tensor) -> Path:
    linear = method == MERGED
    tap = proposal % 4
    start = RANK * (proposal // 4)
    read = data.reads[tap][:, start : start + RANK]
    h = data.x[tap]
    if linear:
        z = h @ read
    else:
        z = (rms(h) @ read).tanh() * g[:, None]
    y = data.shuffled if method == SHUFFLE else data.target
    pred, write, alpha = update(z, y, parent.prediction)
    loss = float((pred[SCREEN] - y[SCREEN]).square().mean())
    return Path(
        parent.blocks + [Block(tap, read, write, alpha)],
        pred,
        loss,
        (*parent.proposals, proposal),
    )


def search(
    data: Design, method: str, k: int, width: int = 1, keep: int = 1
) -> tuple[Path, Router | None]:
    r = routing(data, method, k)
    g = torch.ones((704, k), dtype=torch.double) if r is None else gates(data.x[-1], r)
    paths = [Path([], torch.zeros_like(data.target), float("inf"))]
    beam = method == "beam"
    for index, count in enumerate(candidate_counts(width, k) if beam else [1] * k):
        pool = []
        for j, path in enumerate(paths):
            proposals = range(j, count, len(paths)) if beam else [4 * index + 3]
            children = [
                expand(
                    data,
                    path,
                    method,
                    (p + index * 7) % 128 if beam else p,
                    g[:, index],
                )
                for p in proposals
            ]
            children.sort(key=lambda child: child.score)
            pool.extend(children[: width if index == 0 else keep])
        paths = sorted(pool, key=lambda child: child.score)[:width]
    return paths[0], r


Factors = dict[str, Tensor]


def factors(path: Path, r: Router | None, inverse: Tensor, linear: bool) -> Factors:
    out = {
        "taps": torch.tensor([b.tap for b in path.blocks]),
        "linear": torch.tensor(linear),
        "reads": torch.stack([b.read for b in path.blocks]),
        "writes": torch.stack([b.write @ inverse for b in path.blocks]),
        "alpha": torch.tensor([b.alpha for b in path.blocks], dtype=torch.double),
    }
    if r is not None:
        out.update(r._asdict())
    return out


def float_count(f: Factors) -> int:
    return sum(t.numel() for t in f.values() if t.is_floating_point())


def iso_factors(data: Design, k: int) -> Factors:
    # Reinvest the router's K keys and two whitening vectors in the final
    # projection. The K thresholds and K original steps fund 2K fitted steps.
    d = data.x.shape[-1]
    rank, half = divmod(2 * RANK * k + k + 2, 2)
    reads = data.reads[-1][:, :rank].contiguous()
    f = {"linear": torch.tensor(True), "reads": reads}
    if half:
        # K=1 leaves d floats. Fit a full write from the dominant coordinate
        # of the next generalized direction, storing only its integer index.
        f["coordinate"] = data.reads[-1][:, rank].abs().argmax()
        reads = with_coordinate(f)
    groups = reads.tensor_split(2 * k, dim=1)
    pred = torch.zeros_like(data.target)
    writes, steps = [], []
    for group in groups:
        pred, write, step = update(data.x[-1] @ group, data.target, pred)
        writes.append(write @ data.inverse)
        steps.append(step)
    f["writes"] = torch.cat(writes)
    f["alpha"] = torch.tensor(steps, dtype=torch.double)
    f["sizes"] = torch.tensor([g.shape[1] for g in groups])
    if float_count(f) != (2 * RANK * k + k + 2) * d + 2 * k:
        raise ValueError("GSVD budget mismatch")
    return f


def with_coordinate(f: Factors) -> Tensor:
    read = f["reads"]
    if "coordinate" in f:
        extra = read.new_zeros((len(read), 1))
        extra[int(f["coordinate"])] = 1
        read = torch.cat((read, extra), dim=1)
    return read


def linear_map(f: Factors) -> tuple[Tensor, Tensor]:
    if "sizes" in f:
        scale = f["alpha"].repeat_interleave(f["sizes"])
        return with_coordinate(f), f["writes"] * scale[:, None]
    read = torch.cat(list(f["reads"]), dim=1)
    write = (f["writes"] * f["alpha"][:, None, None]).flatten(0, 1)
    return read, write


def replay(h: Tensor, f: Factors) -> Tensor:
    h = h.double()
    final = h[-1].clone()
    if bool(f["linear"]):
        # h (I + V U) W is the factorized original head with a single merged update.
        read, write = linear_map(f)
        return final + (h[-1] @ read) @ write
    g = (
        gates(h[-1], Router(*(f[key] for key in Router._fields)))
        if "centers" in f
        else torch.ones((len(final), len(f["taps"])), dtype=h.dtype)
    )
    for i, t in enumerate(f["taps"]):
        active = g[:, i] > 0
        if active.any():
            z = (rms(h[int(t), active]) @ f["reads"][i]).tanh()
            final[active] += g[active, i, None] * f["alpha"][i] * (z @ f["writes"][i])
    return final
