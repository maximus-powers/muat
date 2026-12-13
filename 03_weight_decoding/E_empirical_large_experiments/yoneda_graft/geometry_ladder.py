"""Nested support sets, train-only meta episodes and held-out diagnostics."""

from collections.abc import Iterator
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

from .grafter import (
    ARMS,
    EPS,
    SEED,
    CoordinateAblation,
    SpectralAnchorGrafter,
    effective_rank,
    ridge,
    spectra,
)
from .splits import assignments, partitions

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
    for support, test in partitions():
        yield torch.tensor(support), torch.tensor(test)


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
    support: Tensor, test: Tensor, arm: str = ARMS[0],
) -> dict[str, Any]:
    if arm == ARMS[0]:
        a, b = spectra(x[support], y[support])
        mapping = model.assemble(a, b)
        sv = torch.linalg.svdvals(model.core(a, b))
    elif arm == ARMS[1]:
        mapping = ridge(x[support], y[support])
        # The ridge row space lies in the span of the centered source.
        z = x[support].double()
        basis = torch.linalg.qr((z - z.mean(0)).T, mode="reduced").Q
        sv = torch.linalg.svdvals(mapping.weight @ basis)
    else:
        raise ValueError("Unknown ladder arm")
    width = min(32, x.size(1), y.size(1))
    normalized = sv / sv.norm().clamp_min(EPS)
    # The remaining singular values of the ambient operator are zero.
    spectrum = F.pad(normalized[:width], (0, max(0, width - len(sv))))
    pred = mapping(x[test])
    truth = y[test].double()
    departure = None
    if tier == 1:
        d = x.size(1)
        trace = mapping.weight.trace()
        departure = float(((sv.square().sum() + d - 2 * trace) / d).sqrt())
    return {
        "arm": arm,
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
                for arm in ARMS[:2]:
                    results.append({
                        "tier": tier, "source": src, "target": dst,
                        "k": k, "fold": fold,
                        **measure(model, tier, bank[src], y, support, test, arm),
                    })
    return results


def local_indices(ids: Tensor, permutations: Tensor) -> Tensor:
    """Translate global assignments to indices within one fixed split."""
    inverse = torch.full((128,), -1, dtype=torch.long)
    inverse[ids] = torch.arange(len(ids))
    local = inverse[permutations[:, ids]]
    if (local < 0).any():
        raise ValueError("Assignment crossed a fold boundary")
    return local


def diagnostics(values: Tensor) -> dict[str, float | int]:
    result = {}
    for name, scores in zip(("cosine", "r1"), values.mean(1).T, strict=True):
        hits = int((scores >= scores[0]).sum())
        result.update({
            name: float(scores[0]), name + "_control": float(scores[1]),
            name + "_hits": hits, name + "_p": hits / len(scores),
        })
    return result


@torch.no_grad()
def permutation_gate(x: Tensor, y: Tensor, draws: int = 999) -> dict[str, Any]:
    """Use one global assignment per draw for all fits and query targets."""
    if len(x) != 128 or len(y) != 128 or draws < 1:
        raise ValueError("Expected 128 anchor pairs and at least one null draw")
    model = SpectralAnchorGrafter().to(x.device)
    permutations = torch.tensor(list(assignments(draws)))
    values = x.new_empty((draws + 1, 128, 2), dtype=torch.float64)
    for train_ids, test in folds():
        local_tr = local_indices(train_ids, permutations).to(x.device)
        local_te = local_indices(test, permutations).to(x.device)
        a, b = spectra(x[train_ids], y[train_ids])
        z = (x[test].double() - a.mean) @ a.v
        truth = F.normalize(y[test].double())
        factor = model.kernel(a, b) * (b.norm / (a.norm + EPS))
        for start in range(0, draws + 1, 32):
            batch = slice(start, start + 32)
            rows = b.u[local_tr[batch]]
            core = factor * (rows.transpose(1, 2) @ a.u)
            pred = (z @ core.transpose(1, 2)) @ b.v.T + b.mean
            permuted = truth[local_te[batch]]
            sim = F.normalize(pred, dim=-1) @ permuted.transpose(1, 2)
            diag = sim.diagonal(dim1=1, dim2=2)
            best = sim.amax(2, keepdim=True)
            ties = (sim == best).sum(2).double()
            values[batch, test, 0] = diag
            values[batch, test, 1] = (diag == best.squeeze(2)).double() / ties
    if not values.isfinite().all():
        raise ValueError("Nonfinite permutation scores")
    overall = diagnostics(values)
    failed = []
    for metric in ("cosine", "r1"):
        if overall[metric] <= overall[metric + "_control"]:
            failed.append(f"{metric} did not beat draw 1")
        if overall[metric + "_p"] >= 0.01:
            failed.append(f"{metric} p >= 0.01")
    return {
        **overall, "draws": draws, "passed": not failed, "failed_conditions": failed,
        "per_corpus": {
            "minds14": diagnostics(values[:, ::2]),
            "speech_commands": diagnostics(values[:, 1::2]),
        },
    }
