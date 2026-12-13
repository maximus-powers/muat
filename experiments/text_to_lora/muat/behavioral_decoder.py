"""Probe-conditioned behavioral weight decoder for the generalist.

Each bank member `i` (one adapter of the training family bank) has a measured
MUAT behavioral probe response vector `b_i` and a protected weight update
`dW_i`. The decoder is ridge regression from standardized behavior to weight
space, fitted on the whole bank `{(b_i, dW_i)}` and written in its dual form:

    dW(b) = scale * sum_i c_i(b) dW_i,
    c(b)  = 1/N + alpha(b) - sum(alpha(b))/N,
    alpha(b) = (K + ridge I)^{-1} k(b),

with `K_ij = <z_i, z_j>/d`, `k_i(b) = <z_i, z(b)>/d`, and `z` the bank-centered,
bank-scaled behavior. A target specification `b*` decodes to one update
`dW* = dW(b*)`. Controls refit the same decoder with behaviors shuffled
across members (`shuffled`) or replaced by their bank mean (`constant`, which
collapses to the uniform bank average).

The linear algebra here is stdlib-only; `probe_response_vectors` measures
`b_i` on a model (torch, imported lazily).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .probes import deterministic_derangement

PROBE_CONTROL_SHUFFLED = "shuffled_probes"
PROBE_CONTROL_CONSTANT = "constant_probes"
BEHAVIOR_SCALE_FLOOR = 1e-8


@dataclass(frozen=True)
class DecoderSetting:
    """One behavioral-decoder hyperparameter setting (dev-selected)."""

    ridge: float
    scale: float = 1.0
    refine_steps: int = 0

    @property
    def key(self) -> str:
        return f"ridge={self.ridge},scale={self.scale},refine={self.refine_steps}"


def standardize(
    bank: Sequence[Sequence[float]],
) -> tuple[list[list[float]], list[float], list[float]]:
    """Center and scale each behavior coordinate over the bank."""
    if not bank:
        raise ValueError("Behavior bank must be non-empty.")
    dim = len(bank[0])
    if dim == 0 or any(len(row) != dim for row in bank):
        raise ValueError("Behavior vectors must share one positive length.")
    n = len(bank)
    mean = [math.fsum(row[j] for row in bank) / n for j in range(dim)]
    scale = []
    for j in range(dim):
        var = math.fsum((row[j] - mean[j]) ** 2 for row in bank) / n
        scale.append(max(math.sqrt(var), BEHAVIOR_SCALE_FLOOR))
    z = [[(row[j] - mean[j]) / scale[j] for j in range(dim)] for row in bank]
    return z, mean, scale


def _solve(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting (small dense systems)."""
    n = len(rhs)
    aug = [
        [float(x) for x in row] + [float(b)]
        for row, b in zip(matrix, rhs, strict=True)
    ]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-15:
            raise ValueError("Singular ridge system; increase the ridge.")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        for r in range(col + 1, n):
            f = aug[r][col] / aug[col][col]
            if f:
                for c in range(col, n + 1):
                    aug[r][c] -= f * aug[col][c]
    out = [0.0] * n
    for r in range(n - 1, -1, -1):
        acc = aug[r][n] - math.fsum(aug[r][c] * out[c] for c in range(r + 1, n))
        out[r] = acc / aug[r][r]
    return out


def ridge_combination(
    bank: Sequence[Sequence[float]], target: Sequence[float], *, ridge: float
) -> list[float]:
    """Effective bank combination weights `c(b*)` of the fitted decoder."""
    if ridge <= 0.0:
        raise ValueError("ridge must be positive.")
    z, mean, scale = standardize(bank)
    dim, n = len(mean), len(z)
    if len(target) != dim:
        raise ValueError("Target behavior has the wrong length.")
    zt = [(float(target[j]) - mean[j]) / scale[j] for j in range(dim)]
    def _dot(u: Sequence[float], v: Sequence[float]) -> float:
        return math.fsum(a * b for a, b in zip(u, v, strict=True)) / dim

    gram = [[_dot(z[i], z[k]) for k in range(n)] for i in range(n)]
    for i in range(n):
        gram[i][i] += ridge
    kvec = [_dot(z[i], zt) for i in range(n)]
    alpha = _solve(gram, kvec)
    offset = (1.0 - math.fsum(alpha)) / n
    return [a + offset for a in alpha]


def route_target_behavior(
    bank: Sequence[Sequence[float]],
    blocks: Mapping[str, Sequence[int]],
    routing: Mapping[str, int],
) -> list[float]:
    """`b*`: each pillar's probe coordinates copied from its routed member."""
    covered = sorted(i for idx in blocks.values() for i in idx)
    if covered != list(range(len(bank[0]))):
        raise ValueError("Probe blocks must partition the behavior coordinates.")
    target = [0.0] * len(bank[0])
    for pillar, idx in blocks.items():
        source = bank[int(routing[pillar])]
        for i in idx:
            target[i] = float(source[i])
    return target


def control_behaviors(
    bank: Sequence[Sequence[float]], control: str, *, seed: int
) -> list[list[float]]:
    """Behavior bank for a probe control (shuffled across members, or constant)."""
    rows = [list(map(float, r)) for r in bank]
    if control == PROBE_CONTROL_SHUFFLED:
        perm = deterministic_derangement(len(rows), seed)
        return [rows[perm[i]] for i in range(len(rows))]
    if control == PROBE_CONTROL_CONSTANT:
        n = len(rows)
        mean = [math.fsum(r[j] for r in rows) / n for j in range(len(rows[0]))]
        return [list(mean) for _ in rows]
    raise ValueError(f"Unknown probe control {control!r}.")


def hull_weights(coefs: Sequence[float]) -> list[float]:
    """Project combination weights into the hull (non-negative, sum <= 1)."""
    clipped = [max(0.0, float(c)) for c in coefs]
    total = math.fsum(clipped)
    if total > 1.0:
        clipped = [c / total for c in clipped]
    return clipped


def combine(coefs: Sequence[float], bases: Sequence[Any], scale: float = 1.0) -> Any:
    """`scale * sum_i c_i base_i` for floats or tensors alike."""
    if len(coefs) != len(bases) or not bases:
        raise ValueError("coefs and bases must match and be non-empty.")
    acc = None
    for c, base in zip(coefs, bases, strict=True):
        piece = float(c) * base
        acc = piece if acc is None else acc + piece
    return float(scale) * acc


def probe_response_vectors(
    model: Any,
    tokenizer: Any,
    probe_prompts: Mapping[str, Sequence[str]],
    member_deltas: Sequence[Mapping[str, Any]],
    *,
    max_seq_len: int,
) -> tuple[list[list[float]], dict[str, list[int]]]:
    """Measure `b_i` for every member on the probe prompts.

    Per probe prompt the response is two numbers over every prompt position:
    the mean `KL(p_member || p_base)` and the mean entropy shift
    `H(p_member) - H(p_base)`. Coordinates are grouped by probe pillar.
    """
    import torch
    import torch.nn.functional as F

    from .generalist_model import DeltaHooks, render_chat

    device = next(model.parameters()).device
    pillars = sorted(probe_prompts)
    encoded: list[Any] = []
    blocks: dict[str, list[int]] = {p: [] for p in pillars}
    for pillar in pillars:
        for prompt in probe_prompts[pillar]:
            ids = tokenizer(render_chat(tokenizer, prompt))["input_ids"][-max_seq_len:]
            blocks[pillar].extend([2 * len(encoded), 2 * len(encoded) + 1])
            encoded.append(torch.tensor([ids], device=device))

    def _logp(deltas: Any) -> list[Any]:
        out = []
        with torch.no_grad(), DeltaHooks(model, deltas):
            for ids in encoded:
                logits = model(input_ids=ids, use_cache=False).logits[0].float()
                out.append(F.log_softmax(logits, dim=-1))
        return out

    base = _logp(None)
    base_h = [-(lp.exp() * lp).sum(-1) for lp in base]
    vectors: list[list[float]] = []
    for deltas in member_deltas:
        row: list[float] = []
        for lp_m, lp_b, h_b in zip(_logp(deltas), base, base_h, strict=True):
            p_m = lp_m.exp()
            kl = (p_m * (lp_m - lp_b)).sum(-1).mean()
            dh = (-(p_m * lp_m).sum(-1) - h_b).mean()
            row.extend([float(kl.item()), float(dh.item())])
        vectors.append(row)
    return vectors, blocks
