"""Fit-only clustering and branch-conditioned inference."""

from __future__ import annotations

import hashlib
import random
import re

import torch
from behavioral_algebra.fusion import cluster_lcb, orbit_consensus, two_hop_handoff
from behavioral_fingerprinting.active import logdet_panel
from torch import Tensor
from torch.nn import functional as F

from capture import NAMES, ROOT
from panel import Question, generate


def embeddings(rows: list[Question]) -> Tensor:
    counts = torch.zeros(len(rows), 512)
    for i, row in enumerate(rows):
        words = re.findall("[a-z]+|[/*%+-]", row.prompt.lower())
        for word in words:
            counts[i, int(hashlib.sha256(word.encode()).hexdigest()[:4], 16) % 512] += 1
    return F.normalize(counts, dim=1)


def calibrate(rows: list[Question], raw: Tensor) -> dict[str, Tensor]:
    features = embeddings(rows)
    centers = features[:1]
    for _ in range(15):
        index = (features @ centers.T).amax(1).argmin()
        centers = torch.cat([centers, features[index][None]])
    for _ in range(12):
        groups = (features @ centers.T).argmax(1)
        centers = F.normalize(
            torch.stack([features[groups == i].mean(0) for i in range(len(centers))]),
            dim=1,
        )
    groups = (features @ centers.T).argmax(1)
    correct = raw.argmax(2) == torch.tensor([q.gold for q in rows])[:, None]
    return {"centers": centers, "lcb": cluster_lcb(correct, groups)}


def fused(
    rows: list[Question], data: Tensor, fit: dict[str, Tensor]
) -> tuple[Tensor, Tensor]:
    route = fit["lcb"][(embeddings(rows) @ fit["centers"].T).argmax(1)]
    raw, orbit = data.unbind()
    values, _ = orbit_consensus(route, raw, orbit, seeds=1)
    return values, route


def indices(rows: list[Question]) -> tuple[Tensor, Tensor]:
    first = torch.tensor([i for i, q in enumerate(rows) if q.branch == -1])
    follow = first[len(first) // 2 :, None] + torch.arange(1, 5)
    return first, follow


def labels(rows: list[Question]) -> tuple[Tensor, Tensor]:
    first, follow = indices(rows)
    gold = torch.tensor([q.gold for q in rows])
    mid = gold[first].chunk(2)[1]
    final = gold[follow[torch.arange(len(mid)), mid]]
    return torch.cat([gold[first].chunk(2)[0], final]), mid


def predict(rows: list[Question], values: Tensor) -> tuple[Tensor, Tensor]:
    first, follow = indices(rows)
    single, mid = values[first].argmax(-1).chunk(2)
    final = values[follow[torch.arange(len(mid)), mid]].argmax(-1)
    return torch.cat([single, final]), mid


def chain(
    rows: list[Question], data: Tensor, route: Tensor, shuffle: bool = False
) -> tuple[Tensor, Tensor, Tensor]:
    first, follow = indices(rows)
    starts = first.chunk(2)[1]
    after = route[follow]
    if shuffle:
        # Break the association of downstream routing with the current task.
        perm = list(range(len(after)))
        random.Random(6177).shuffle(perm)
        after = after[perm]
    mid, final, pair = two_hop_handoff(data[starts], data[follow], route[starts], after)
    return final, mid, pair


def captures(split: str) -> Tensor:
    return torch.stack(
        [
            torch.load(ROOT / f"{j}.{split}.pt", weights_only=True)
            for j in range(len(NAMES))
        ],
        2,
    )


def targets() -> tuple[list[Question], Tensor]:
    rows = generate("fit")
    data = captures("fit")
    fit = calibrate(rows, data[0])
    probes = generate("probe")
    probe_data = captures("probe")
    order = logdet_panel(probe_data[0], 64)
    fit["order"] = torch.tensor(order)
    torch.save(fit, ROOT / "router.pt")
    samples = []
    for panel, source in ((probes, probe_data), (rows, data)):
        y, route = fused(panel, source, fit)
        first, follow = indices(panel)
        mid, _, pair = chain(panel, source[0], route)
        start = first.chunk(2)[1]
        chosen = follow[torch.arange(len(mid)), mid]
        y[start] = source[0, start, pair[:, 0]]
        y[chosen] = source[0, chosen, pair[:, 1]]
        samples.append(y)
    return [probes[i] for i in order] + rows, torch.cat([samples[0][order], samples[1]])
