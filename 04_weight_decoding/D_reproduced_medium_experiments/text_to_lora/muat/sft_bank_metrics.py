"""FP64 conditioning diagnostics on training tasks, grouped by family."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from statistics import fmean
from typing import Any

from .eval import assignment_permutation_pvalue


def row_norms(rows: Any) -> dict:
    norms = rows.flatten(0, 1).norm(dim=-1)
    return {
        "min": norms.min().item(),
        "p50": norms.quantile(0.5).item(),
        "mean": norms.mean().item(),
        "p95": norms.quantile(0.95).item(),
        "max": norms.max().item(),
    }


def _spectrum(rows: Any) -> dict:
    energy = rows.square().sum((0, 1))
    shares = energy / energy.sum()
    return {
        **{f"top_{n}": shares[:n].sum().item() for n in (16, 64, 128, 256)},
        "tail_512": shares[-512:].sum().item(),
    }


def unwhiten(rows: Any, projector: Mapping, rank: int) -> tuple[Any, dict]:
    """Recover standardized scores up to rounding in the stored projection."""
    import torch

    rows = rows.double()
    weights = projector["singular_weights"].double()
    if (
        not 0 < rank <= rows.size(-1)
        or projector["effective_rank"].item() != rank
        or weights.shape != (rows.size(-1),)
        or not weights.isfinite().all()
        or not (weights[:rank] > 0).all()
        or weights[rank:].count_nonzero()
        or rows[..., rank:].count_nonzero()
    ):
        raise ValueError("Inconsistent projector rank, weights or inactive axes.")
    scores = torch.zeros_like(rows, dtype=torch.float64)
    active = weights[:rank]
    scores[..., :rank] = rows[..., :rank] / active
    rms = scores[..., :rank].square().mean((0, 1)).sqrt()
    if not (rms > 0).all():
        raise ValueError("Zero RMS on an active principal axis.")
    return scores, {
        "effective_rank": rank,
        "theoretical_weight_ratio_ceiling": (active.max() / active.min()).item(),
        "realized_unwhitened_rms_ratio": (rms[0] / rms[-1]).item(),
        "energy_shares": {
            "current": _spectrum(rows),
            "unwhitened": _spectrum(scores),
        },
        "row_l2": {"current": row_norms(rows), "unwhitened": row_norms(scores)},
    }


def family_indices(groups: Sequence[str]) -> list[list[int]]:
    indices: dict[str, list[int]] = {}
    for i, group in enumerate(groups):
        indices.setdefault(group, []).append(i)
    return list(indices.values())


def energy_decomposition(rows: Any, families: list[list[int]]) -> dict:
    """Partition centered sum of squares for [task, description, feature]."""
    import torch

    tasks = rows.mean(1)
    centers = torch.stack([tasks[group].mean(0) for group in families])
    sizes = rows.new_tensor([len(group) for group in families])
    grand = tasks.mean(0)
    total = (rows - grand).square().sum().item()
    if total <= 0:
        raise ValueError("Cannot decompose constant rows.")
    between = (sizes @ (centers - grand).square().sum(1)).item() * rows.size(1)
    across = sum(
        (tasks[group] - center).square().sum().item() * rows.size(1)
        for group, center in zip(families, centers, strict=True)
    )
    paraphrase = (rows - tasks[:, None]).square().sum().item()
    return {
        "total_centered_energy": total,
        "between_family_frac": between / total,
        "within_family_across_task_frac": across / total,
        "within_task_across_desc_frac": paraphrase / total,
        "signal_to_paraphrase_ratio": (
            (between + across) / paraphrase if paraphrase else None
        ),
        "equal_family_variance": centers.var(0, unbiased=False).sum().item(),
    }


def centroid_basis(scores: Any, fit: Any) -> tuple[Any, Any, Any]:
    """Fit the entire nonzero span of the other families' task centroids."""
    import torch

    centroids = scores[fit].mean(1)
    mean = centroids.mean(0)
    centered = centroids - mean
    _, singular, vh = torch.linalg.svd(centered, full_matrices=False)
    rank = int((singular > 1e-12 * singular[0]).sum())
    if rank == 0:
        raise ValueError("No nonzero centroid directions in training fold.")
    return mean, vh[:rank], centered


def _sphere(rows: Any, width: int) -> Any:
    from torch.nn.functional import normalize

    return normalize(rows, dim=-1) * math.sqrt(width)


def _ridge_cosine(x: Any, gte: Any, fit: Any, held: list[int]) -> float:
    """Apply a zero-intercept ridge map by solving only for query directions."""
    import torch
    from torch.nn.functional import cosine_similarity

    train = x[fit].flatten(0, 1)
    query = x[held].flatten(0, 1)
    gram = train.T @ train
    gram.diagonal().add_(100.0)
    dual = torch.cholesky_solve(query.T, torch.linalg.cholesky(gram))
    predicted = (train @ dual).T @ gte[fit].flatten(0, 1)
    target = gte[held].flatten(0, 1)
    return cosine_similarity(predicted, target, dim=-1).mean().item()


def _fold_metrics(
    x: Any, held: list[int], family: int, pool: Any
) -> tuple[Any, float | None, float, Any]:
    """All candidates and queries use a single coordinate system per fold."""
    import torch
    from torch.nn.functional import normalize

    # Match description positions and prototype sample sizes across all tasks.
    refs = normalize((x.sum(1, keepdim=True) - x) / 3, dim=-1)
    queries = normalize(x[held], dim=-1)
    cos = torch.einsum("hdf,tdf->hdt", queries, refs)
    ids = torch.tensor(held)
    correct = (cos.argmax(-1) == ids[:, None]).double().mean(1)
    within = None
    if len(held) > 1:
        local = cos[..., held].argmax(-1)
        within = (local == torch.arange(len(held))[:, None]).double().mean().item()
    matched = cos[torch.arange(len(held)), :, ids]
    by_family = cos @ pool.T
    off = (by_family.sum(-1) - by_family[..., family]) / (len(pool) - 1)
    margin = (matched - off).mean().item()
    first = normalize(x[held, :2].mean((0, 1)), dim=0)
    second = normalize(pool @ x[:, 2:].mean(1), dim=-1)
    return correct, within, margin, second @ first


def evaluate_transform(
    rows: Any, gte: Any, families: list[list[int]], *, centroid_rank: int | None = None
) -> dict:
    """Evaluate each training family once, refitting learned maps without it."""
    import torch
    from torch.nn.functional import normalize, pad

    width = rows.size(-1)
    pool = rows.new_zeros((len(families), len(rows)))
    for i, held in enumerate(families):
        pool[i, held] = 1 / len(held)
    by_task, by_group, within, margins, ridge, halves = [], [], [], [], [], []
    ranks, off_centroids = [], []
    aligned = torch.empty_like(rows) if centroid_rank is not None else rows
    for i, held in enumerate(families):
        fit = pool[i] == 0
        x = rows
        active = width
        if centroid_rank is not None:
            scores = rows[..., :centroid_rank]
            mean, basis, centered = centroid_basis(scores, fit)
            active = len(basis)
            ranks.append(active)
            padding = (0, width - active)
            x = _sphere(pad((scores - mean) @ basis.T, padding), width)
            refs = _sphere(pad(centered @ basis.T, padding), width)
            off = normalize(x[held], dim=-1) @ normalize(refs, dim=-1).T
            weights = pool[:, fit].sum(0) / (len(families) - 1)
            off_centroids.append((off @ weights).mean().item())
            # Lift each padded fold into shared principal axes before computing
            # global means. SVD signs and rotations can vary between folds.
            aligned[held] = pad(
                x[held, :, :active] @ basis, (0, width - centroid_rank)
            )

        correct, local, margin, half = _fold_metrics(x, held, i, pool)
        by_task.extend(correct.tolist())
        by_group.append(correct.mean().item())
        if local is not None:
            within.append(local)
        margins.append(margin)
        # Zero-padded coordinates have identically zero ridge coefficients.
        ridge.append(_ridge_cosine(x[..., :active], gte, fit, held))
        halves.append(half)

    matrix = torch.stack(halves)
    matched = matrix.diag().mean().item()
    other = (matrix.sum().item() / len(matrix) - matched) / (len(matrix) - 1)
    test = assignment_permutation_pvalue(
        matrix.tolist(), n_permutations=10_000, seed=42
    )
    result = {
        "energy": energy_decomposition(aligned, families),
        "task_top1_acc_equal_family": fmean(by_group),
        "task_top1_acc_equal_task": fmean(by_task),
        "within_family_top1_acc": fmean(within) if within else None,
        "lodo_family_cosine_margin": fmean(margins),
        "half_split_matched_cos": matched,
        "half_split_off_family_cos": other,
        "half_split_margin": matched - other,
        "assignment_permutation_pvalue": test["p_one_sided"],
        "lofo_gte_ridge_cosine": fmean(ridge),
    }
    if ranks:
        result.update(
            fold_rank_min=min(ranks),
            fold_rank_max=max(ranks),
            off_family_centroid_cos=fmean(off_centroids),
            energy_coordinates="held rows lifted to shared principal axes",
        )
    return result


def compare_transforms(
    saved: Any, scores: Any, rank: int, gte: Any, families: list[list[int]]
) -> dict:
    width = saved.size(-1)
    return {
        "current": evaluate_transform(saved, gte, families),
        "sphere_only": evaluate_transform(_sphere(saved, width), gte, families),
        "unwhitened_sphere": evaluate_transform(_sphere(scores, width), gte, families),
        "centroid_unwhitened_sphere": evaluate_transform(
            scores, gte, families, centroid_rank=rank
        ),
    }
