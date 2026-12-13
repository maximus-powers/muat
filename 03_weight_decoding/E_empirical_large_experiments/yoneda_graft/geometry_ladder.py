"""Nested support sets, train-only meta episodes and held-out diagnostics."""

from collections.abc import Iterator
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

from .grafter import (
    EPS,
    SEED,
    CoordinateAblation,
    SpectralAnchorGrafter,
    effective_rank,
    spectra,
)

TARGET = "Qwen/Qwen2.5-3B-Instruct"
BASE = "Qwen/Qwen2.5-3B"
LLAMA = "unsloth/Llama-3.2-3B-Instruct"
VIT = "google/vit-base-patch16-224"
SIGLIP = "google/siglip-base-patch16-224"
DINO = "facebook/dinov2-base"
WHISPER = "openai/whisper-small"
WAV = "facebook/wav2vec2-base-960h"
AST = "MIT/ast-finetuned-audioset-10-10-0.4593"
AUDIO = (WHISPER, WAV, AST)
VISION = (VIT, SIGLIP, DINO, "microsoft/resnet-50")
TEXT = (BASE, LLAMA, "BAAI/bge-large-en-v1.5", "thenlper/gte-large",
        "intfloat/e5-large-v2")
META_SOURCES = (*TEXT, VIT, SIGLIP, VISION[-1])
PAIRS = (
    (1, BASE, TARGET), (2, LLAMA, TARGET), (2, VIT, DINO),
    (3, SIGLIP, TARGET), (3, WHISPER, TARGET),
    (4, DINO, TARGET), (4, WAV, TARGET),
)
COUNTS = (16, 32, 64, 96)
SPEECH_TARGET = "spoken cues"
Bank = dict[str, Tensor]


def folds() -> Iterator[tuple[Tensor, Tensor]]:
    rng = torch.Generator().manual_seed(SEED)
    order = torch.randperm(128, generator=rng)
    for test in order.chunk(4):
        train = order[~torch.isin(order, test)]
        yield train[torch.randperm(96, generator=rng)], test


def train(
    sources: Bank, target: Tensor, pool: Tensor, steps: int = 240
) -> tuple[SpectralAnchorGrafter, CoordinateAblation]:
    if set(sources) != set(META_SOURCES):
        raise ValueError("Only the preregistered vision and text sources are allowed")
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    model = SpectralAnchorGrafter().to(target.device)
    ablation = CoordinateAblation().to(target.device)
    params = [*model.parameters(), *ablation.parameters()]
    optimizer = torch.optim.AdamW(params, lr=0.005)
    for step in range(steps):
        order = pool[torch.randperm(len(pool), generator=rng)]
        k = min(COUNTS[(step // len(sources)) % 4], len(pool) - 4)
        support, query = order[:k], order[k:]
        x = sources[META_SOURCES[step % len(sources)]]
        a, b = spectra(x[support], target[support])
        z = (x[query].double() - a.mean) @ a.v
        y = target[query].double()
        optimizer.zero_grad(set_to_none=True)
        for arm in (model, ablation):
            pred = z @ arm.core(a, b).T @ b.v.T + b.mean
            scale = (y - b.mean).square().sum().clamp_min(EPS)
            loss = (pred - y).square().sum() / scale
            loss.backward()
        optimizer.step()
    return model.eval(), ablation.eval()


def retrieval(pred: Tensor, reference: Tensor) -> Tensor:
    scores = F.normalize(pred) @ F.normalize(reference).T
    # Multiple recordings can have exactly the same spoken command.
    hits = scores.diagonal() == scores.amax(1)
    return hits.double() / (scores == scores.amax(1, keepdim=True)).sum(1)


@torch.no_grad()
def measure(
    model: SpectralAnchorGrafter, tier: int, x: Tensor, y: Tensor,
    support: Tensor, test: Tensor,
) -> dict[str, Any]:
    a, b = spectra(x[support], y[support])
    core = model.core(a, b)
    sv = torch.linalg.svdvals(core)
    width = min(32, x.size(1), y.size(1))
    normalized = sv / sv.norm().clamp_min(EPS)
    # The remaining singular values of the ambient operator are zero.
    spectrum = F.pad(normalized[:width], (0, max(0, width - len(sv))))
    pred = model.assemble(a, b)(x[test])
    truth = y[test].double()
    departure = None
    if tier == 1:
        d = x.size(1)
        trace = (core * (b.v.T @ a.v)).sum()
        departure = float(((sv.square().sum() + d - 2 * trace) / d).sqrt())
    return {
        "relative_residual": float((pred - truth).norm() / truth.norm()),
        "cosine": float(F.cosine_similarity(pred, truth).mean()),
        "r1": float(retrieval(pred, truth).mean()),
        "spectrum": spectrum.tolist(),
        "effective_rank": float(effective_rank(sv)),
        "norm_ratio": float(pred.norm() / truth.norm()),
        "identity_departure_frob": departure,
    }


def ladder(bank: Bank) -> list[dict[str, Any]]:
    results = []
    sources = {key: bank[key] for key in META_SOURCES}
    for fold, (train_ids, test) in enumerate(folds()):
        for k in COUNTS:
            support = train_ids[:k]
            model, _ = train(sources, bank[TARGET], support)
            for tier, src, dst in PAIRS:
                y = bank[SPEECH_TARGET if src in AUDIO else dst]
                results.append({
                    "tier": tier, "source": src, "target": dst, "k": k, "fold": fold,
                    **measure(model, tier, bank[src], y, support, test),
                })
    return results


@torch.no_grad()
def permutation_gate(x: Tensor, y: Tensor, draws: int = 999) -> dict[str, float]:
    """Refit the fixed initial kernel on independently permuted support rows."""
    model = SpectralAnchorGrafter().to(x.device)
    rng = torch.Generator().manual_seed(SEED)
    values = x.new_zeros((draws + 1, 2), dtype=torch.float64)
    for train_ids, test in folds():
        a, b = spectra(x[train_ids], y[train_ids])
        z = (x[test].double() - a.mean) @ a.v
        truth = F.normalize(y[test].double())
        factor = model.kernel(a, b) * (b.norm / (a.norm + EPS))
        perms = torch.stack([torch.arange(96)] + [
            torch.randperm(96, generator=rng) for _ in range(draws)
        ])
        for start in range(0, draws + 1, 32):
            rows = b.u[perms[start:start + 32]]
            core = factor * (rows.transpose(1, 2) @ a.u)
            pred = (z @ core.transpose(1, 2)) @ b.v.T + b.mean
            sim = F.normalize(pred, dim=-1) @ truth.T
            diag = sim.diagonal(dim1=1, dim2=2)
            ties = (sim >= diag.unsqueeze(-1)).sum(2).double()
            r1 = (diag == sim.amax(2)).double() / ties
            values[start:start + len(rows), 0] += diag.mean(1) / 4
            values[start:start + len(rows), 1] += r1.mean(1) / 4
    result = {}
    for name, scores in zip(("cosine", "r1"), values.T, strict=True):
        score, control = float(scores[0]), float(scores[1])
        p = float((scores >= scores[0]).double().mean())
        if not (score > control and p < 0.01):
            raise ValueError(f"Gate failed for {name}: {score=} {control=} {p=}")
        result.update({name: score, name + "_control": control, name + "_p": p})
    return result
