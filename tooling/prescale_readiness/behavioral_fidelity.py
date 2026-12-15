"""Single-pass diagnostics. Inputs are aligned predictions, never generated tokens."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import fmean
from typing import TypeAlias

import numpy as np
import torch
from numpy.typing import ArrayLike
from torch import Tensor

Array: TypeAlias = ArrayLike | Tensor
Interval: TypeAlias = tuple[float, float]
EPS = 1e-12


def _cpu(x: Array) -> Tensor:
    if isinstance(x, Tensor):
        return x.detach().cpu()
    a = np.asarray(x)
    return torch.from_numpy(a if a.flags.c_contiguous else np.ascontiguousarray(a))


def _finite(x: Tensor) -> Tensor:
    if not x.numel() or not torch.isfinite(x).all():
        raise ValueError("Expected nonempty finite data")
    return x


def _mask(mask: Array, shape: Sequence[int]) -> Tensor:
    m = _cpu(mask)
    if m.dtype != torch.bool or m.shape != tuple(shape) or not m.any():
        raise ValueError(
            "A matching boolean mask with at least one valid token is required"
        )
    return m


@dataclass(frozen=True)
class Competence:
    absolute_gains: list[float]
    relative_gains: list[float]
    fraction_passing: float
    mean_abs_gain: float
    min_abs_gain: float
    mean_relative_gain: float
    min_relative_gain: float
    passed: bool
    reason: str


def teacher_competence_gate(
    teacher_losses: Array,
    base_losses: Array,
    *,
    min_relative_gain: float = 0.10,
    min_abs_gain: float = 0.15,
) -> Competence:
    """One paired validation loss per subject. Both minima are inclusive."""
    t, b = (_finite(_cpu(x).double()) for x in (teacher_losses, base_losses))
    if t.ndim != 1 or t.shape != b.shape or (t < 0).any() or (b < 0).any():
        raise ValueError("Expected matching nonnegative loss vectors")
    if not all(math.isfinite(v) and v >= 0 for v in (min_relative_gain, min_abs_gain)):
        raise ValueError("Invalid gain threshold")
    diff = b - t
    rel = diff / b.clamp_min(EPS)
    # Compare losses directly so subtraction near a decimal boundary does not reject equality.
    count = int(
        (
            (t <= b - min_abs_gain) & (t <= b - min_relative_gain * b.clamp_min(EPS))
        ).sum()
    )
    return Competence(
        diff.tolist(),
        rel.tolist(),
        count / len(t),
        float(diff.mean()),
        float(diff.min()),
        float(rel.mean()),
        float(rel.min()),
        count == len(t),
        f"{count}/{len(t)} meet both minima (absolute {min_abs_gain:g}, relative {min_relative_gain:g}). All required.",
    )


@dataclass(frozen=True)
class Fidelity:
    total_tokens: int
    forward_kl: float
    reverse_kl: float
    js_divergence: float
    top1_agreement: float
    top5_agreement: float
    top1_in_target_top5: float
    target_token_nll: float
    candidate_token_nll: float
    layer_cosine: tuple[float, ...]
    layer_relative_l2: tuple[float, ...]
    layer_token_relative_l2: tuple[float, ...]
    mean_cosine: float | None
    mean_relative_l2: float | None
    mean_token_relative_l2: float | None
    depth_cka: tuple[float | None, ...]
    mean_cka: float | None


def _cka(x: Tensor, y: Tensor) -> float | None:
    x = x - x.mean(0)
    y = y - y.mean(0)
    a, b = (float((z.T @ z).norm()) for z in (x, y))
    if min(a, b) <= EPS:
        return None
    return min(1.0, float((x.T @ y).square().sum()) / (a * b))


def _states(xs: Sequence[Array], mask: Tensor) -> list[Tensor]:
    result = []
    for value in xs:
        x = _cpu(value)
        if x.ndim == 3 and x.shape[:2] == mask.shape:
            x = x[mask]
        elif x.ndim != 2 or len(x) != int(mask.sum()):
            raise ValueError("Expected hidden states on the full grid or valid tokens")
        result.append(_finite(x.double()))
    return result


def _mean(x: Sequence[float]) -> float | None:
    return fmean(x) if x else None


def _distribution(a: Tensor, b: Tensor, labels: Tensor) -> Tensor:
    p, q = (_finite(x.double()).log_softmax(-1) for x in (a, b))
    u, v = p.exp(), q.exp()
    delta = p - q
    # logaddexp remains finite even when both probabilities underflow.
    mix = p if torch.equal(p, q) else torch.logaddexp(p, q) - math.log(2)
    k = min(5, p.size(1))

    def top_set(x: Tensor) -> Tensor:
        # torch.topk breaks ties differently from argmax. Include the chosen top 1.
        indices = x.topk(k).indices
        first = x.argmax(1)
        missing = ~(indices == first[:, None]).any(1)
        indices[missing, -1] = first[missing]
        return indices

    i, j = top_set(p), top_set(q)
    top = q.argmax(1)
    return torch.stack(
        (
            (u * delta).sum(),
            -(v * delta).sum(),
            ((u * (p - mix)).sum() + (v * (q - mix)).sum()) * 0.5,
            (p.argmax(1) == top).sum(),
            (i[:, :, None] == j[:, None, :]).sum().double() / k,
            (i == top[:, None]).any(1).sum(),
            -p.gather(1, labels[:, None]).sum(),
            -q.gather(1, labels[:, None]).sum(),
        )
    )


def single_pass_behavioral_fidelity(
    target_logits: Array,
    candidate_logits: Array,
    next_tokens: Array,
    valid_mask: Array,
    target_hidden: Sequence[Array] = (),
    candidate_hidden: Sequence[Array] = (),
) -> Fidelity:
    """Score (B,T,V) logits against already shifted labels. Padding may contain sentinels.

    Hidden layers can be (B,T,width) or prefiltered (valid_tokens,width).
    Shared coordinates require matching shapes throughout. CKA uses ceil(q * depth)
    independently in each stack. Constant representations have undefined CKA.
    """
    a, b, labels = map(_cpu, (target_logits, candidate_logits, next_tokens))
    if (
        a.ndim != 3
        or a.shape != b.shape
        or labels.shape != a.shape[:2]
        or labels.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("Expected matching logits and integer next-token labels")
    mask = _mask(valid_mask, labels.shape)
    ids = labels[mask].long()
    if ids.min() < 0 or ids.max() >= a.size(-1):
        raise ValueError("Next token outside vocabulary")
    sums = torch.zeros(8, dtype=torch.double)
    for index in mask.nonzero().split(128):
        row, col = index.unbind(1)
        sums += _distribution(a[row, col], b[row, col], labels[row, col].long())
    values = (sums / len(ids)).tolist()
    values[2] = min(math.log(2), max(0.0, values[2]))
    x, y = _states(target_hidden, mask), _states(candidate_hidden, mask)
    if bool(x) != bool(y):
        raise ValueError("Supply both hidden stacks or neither")
    cos, rel, tok = [], [], []
    if len(x) == len(y) and all(i.shape == j.shape for i, j in zip(x, y)):
        for i, j in zip(x, y):
            d = j - i
            cos.append(
                float(torch.cosine_similarity(i, j, dim=1, eps=EPS).mean().clamp(-1, 1))
            )
            rel.append(float(d.norm() / i.norm().clamp_min(EPS)))
            tok.append(float((d.norm(dim=1) / i.norm(dim=1).clamp_min(EPS)).mean()))
    cka = tuple(
        _cka(x[math.ceil(q * len(x)) - 1], y[math.ceil(q * len(y)) - 1])
        for q in (0.25, 0.5, 0.75, 1.0)
        if x
    )
    return Fidelity(
        len(ids),
        *values,
        tuple(cos),
        tuple(rel),
        tuple(tok),
        _mean(cos),
        _mean(rel),
        _mean(tok),
        cka,
        _mean([c for c in cka if c is not None]),
    )


@dataclass(frozen=True)
class Swap:
    total_tokens: int
    disagreement_count: int
    disagreement_rate: float
    defined: bool
    matched_agreement_on_d: float | None
    swapped_agreement_on_d: float | None
    discrete_swap_advantage: float | None
    continuous_kl_swap_all: float
    continuous_kl_swap_on_d: float | None
    continuous_kl_swap_all_ci95: Interval
    continuous_kl_swap_on_d_ci95: Interval | None


def disagreement_swap_fidelity(
    target_a: Array,
    target_b: Array,
    candidate_a: Array,
    candidate_b: Array,
    valid_mask: Array | None = None,
    *,
    n_boot: int = 1000,
    seed: int = 0,
) -> Swap:
    """Normalized log probabilities. A flat input represents one sequence.

    Resample paired sequences, retaining token weights. Omit empty-D replicates
    only from the conditional interval.
    """
    if n_boot < 1:
        raise ValueError("Expected positive bootstrap count")
    totals = swap_sequence_totals(
        target_a, target_b, candidate_a, candidate_b, valid_mask
    )
    return swap_from_totals(totals, n_boot=n_boot, seed=seed)


def swap_sequence_totals(
    target_a: Array,
    target_b: Array,
    candidate_a: Array,
    candidate_b: Array,
    valid_mask: Array | None = None,
) -> Tensor:
    """Return paired sufficient statistics so disjoint batches can be pooled."""
    arrays = [_cpu(a) for a in (target_a, target_b, candidate_a, candidate_b)]
    shape = arrays[0].shape
    if len(shape) not in (2, 3) or any(a.shape != shape for a in arrays):
        raise ValueError("Invalid log probability shapes or bootstrap count")
    if valid_mask is None and len(shape) == 3:
        raise ValueError("Batched inputs require a mask")
    mask = _mask(
        torch.ones(shape[:-1], dtype=torch.bool) if valid_mask is None else valid_mask,
        shape[:-1],
    )
    if len(shape) == 2:
        arrays = [a[None] for a in arrays]
        mask = mask[None]
    counts = torch.zeros(len(mask), 6, dtype=torch.double)
    for index in mask.nonzero().split(128):
        row, col = index.unbind(1)
        p, q, u, v = (_finite(a[row, col].double()) for a in arrays)
        a, b, i, j = (s.argmax(1) for s in (p, q, u, v))
        d = a != b
        matched = ((a == i).double() + (b == j)) * d * 0.5
        swapped = ((a == j).double() + (b == i)) * d * 0.5
        # Teacher entropies cancel before reduction, so identical decodes give exact zero.
        delta = 0.5 * ((p.exp() - q.exp()) * (u - v)).sum(1)
        counts.index_add_(
            0,
            row,
            torch.stack(
                (torch.ones_like(delta), d, matched, swapped, delta, d * delta), 1
            ),
        )
    return counts


def swap_from_totals(counts: Tensor, *, n_boot: int = 1000, seed: int = 0) -> Swap:
    """Recompute ratios after resampling whole sequences."""
    if (
        n_boot < 1
        or counts.ndim != 2
        or counts.shape[1] != 6
        or not (counts[:, 0] > 0).any()
    ):
        raise ValueError("Expected paired sequence totals and positive resample count")
    data = counts.numpy()
    data = data[data[:, 0] > 0]
    n, k, m, s, all_kl, d_kl = map(float, data.sum(0))
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(data), size=(n_boot, len(data)))
    sample = data[draws].sum(1)

    def interval(num: int, den: int) -> Interval:
        good = sample[:, den] > 0
        lo, hi = np.quantile(sample[good, num] / sample[good, den], [0.025, 0.975])
        return float(lo), float(hi)

    return Swap(
        int(n),
        int(k),
        k / n,
        bool(k),
        m / k if k else None,
        s / k if k else None,
        (m - s) / k if k else None,
        all_kl / n,
        d_kl / k if k else None,
        interval(4, 0),
        interval(5, 1) if (sample[:, 1] > 0).any() else None,
    )


@dataclass(frozen=True)
class Profile:
    pooled_r2: float | None
    within_row_centered_r2: float | None
    pooled_row_centered_r2: float | None
    row_standardized_r2: float | None
    row_cosine: float | None
    valid_rows: int


def profile_transfer_metrics(
    y_true: Array, y_pred: Array, y_train_mean: Array, *, std_tol: float = 1e-12
) -> Profile:
    """Compare levels and shapes. A zero reference sum of squares gives None."""
    y, p, base = (_finite(_cpu(a).double()) for a in (y_true, y_pred, y_train_mean))
    if (
        y.ndim != 2
        or p.shape != y.shape
        or base.shape not in ((1,), (y.size(1),), (1, y.size(1)), ())
        or not math.isfinite(std_tol)
        or std_tol < 0
    ):
        raise ValueError(
            "Expected paired matrices, scalar or per-column train mean and nonnegative tolerance"
        )
    den = float((y - base).square().sum())
    pooled = 1 - float((y - p).square().sum()) / den if den else None
    x, z = (a - a.mean(1, keepdim=True) for a in (y, p))
    sx, sz = (a.square().mean(1, keepdim=True).sqrt() for a in (x, z))
    good = sx[:, 0] > std_tol
    if not good.any():
        return Profile(pooled, None, None, None, None, 0)
    x, z, sx, sz = (a[good] for a in (x, z, sx, sz))
    err = (x - z).square().sum(1)
    ref = x.square().sum(1)
    u = x / sx
    v = torch.where(sz > std_tol, z / sz, 0.0)
    return Profile(
        pooled,
        float((1 - err / ref).mean()),
        float(1 - err.sum() / ref.sum()),
        float((1 - (u - v).square().sum(1) / u.square().sum(1)).mean()),
        float((u * v).mean()),
        len(x),
    )
