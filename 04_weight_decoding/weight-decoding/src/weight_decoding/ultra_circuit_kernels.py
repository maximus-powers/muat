"""Inference kernels for additive product keys and sparse SwiGLU residuals.

Rows are tokens. Gate and up have shape (experts, rank, width), down has
shape (experts, width, rank). Expert indices are row-major. No capacity
limit or top-k renormalization is applied.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor
from torch.nn.functional import silu

if TYPE_CHECKING:
    triton: Any
    _route_kernel: Any
    _bus_kernel: Any
    _group_kernel: Any
else:
    try:
        import triton
        import triton.language as tl
    except ImportError:
        triton = None


def _accelerated(x: Tensor) -> bool:
    return triton is not None and x.is_cuda and torch.version.hip is None


def _select(
    left: Tensor, right: Tensor, sinks: Tensor, k: int, beta: float, m: int
) -> tuple[Tensor, Tensor]:
    """Reference selection with ties broken by the smallest flat index."""
    n, side = left.shape

    def best(x: Tensor) -> Tensor:
        return x.argsort(descending=True, stable=True)[:, :m].sort().values

    i, j = best(left), best(right)
    ids = (i[:, :, None] * side + j[:, None, :]).flatten(1)
    # Keep the sub-key gaps even when the other key carries a large offset.
    a, b = left.amax(1, True), right.amax(1, True)
    dl, dr = left - a, right - b
    pair_max = a.double() + b.double()
    peak = torch.maximum(pair_max, sinks.amax(1, True))
    shift = (pair_max - peak).float()
    dz = (sinks - peak).float()
    pairs = dl.gather(1, i)[:, :, None] + dr.gather(1, j)[:, None, :]
    null = torch.arange(sinks.size(1), device=left.device) + side**2
    ids = torch.cat((ids, null.expand(n, -1)), 1)
    scores = torch.cat((pairs.flatten(1) + shift, dz), 1)
    order = scores.argsort(descending=True, stable=True)[:, :k]
    partition = (beta * dl).exp().sum(1, True) * (beta * dr).exp().sum(1, True) * (
        beta * shift
    ).exp() + (beta * dz).exp().sum(1, True)
    return ids.gather(1, order), (beta * scores.gather(1, order)).exp() / partition


def _route(
    left: Tensor, right: Tensor, sinks: Tensor, k: int, beta: float
) -> tuple[Tensor, Tensor]:
    if not _accelerated(left):
        return _select(left, right, sinks, k, beta, k)
    ids, weights = _route_fake(left, right, sinks, k, beta)
    n, side = left.shape
    with torch.cuda.device(left.device):
        _route_kernel[(n,)](
            left.contiguous(),
            right.contiguous(),
            sinks.contiguous(),
            ids,
            weights,
            beta,
            side,
            sinks.size(1),
            k,
            triton.next_power_of_2(side),
            triton.next_power_of_2(k * k + sinks.size(1)),
        )
    return ids, weights


def _route_fake(
    left: Tensor, right: Tensor, sinks: Tensor, k: int, beta: float
) -> tuple[Tensor, Tensor]:
    return left.new_empty((len(left), k), dtype=torch.long), left.new_empty(
        (len(left), k)
    )


def product_key_null_sink_route(
    x: Tensor,
    left: Tensor,
    right: Tensor,
    sinks: Tensor,
    k: int,
    *,
    margin: float = 2.0,
    beta: float | None = None,
    m: int | None = None,
    reference: bool = False,
    state: tuple[Tensor, Tensor] | None = None,
) -> tuple[Tensor, Tensor]:
    """Return ids and probabilities under the full expert-plus-sink softmax.

    A pair below rank k in either coordinate has k predecessors obtained
    by replacing that coordinate alone. This also holds for ties ordered
    by flat index. Adding sink competitors cannot promote a discarded pair.
    A supplied state replaces both projections with accumulated logits.
    """
    side, width = left.shape
    count = sinks.size(0)
    m = k if m is None else m
    if (
        right.shape != left.shape
        or x.ndim != 2
        or x.size(1) != width
        or sinks.shape != (count, width)
        or not 0 <= k <= min(count, 16)
        or not k <= m <= side
        or not side
        or not math.isfinite(margin)
        or margin < 0
    ):
        raise ValueError("Invalid product keys, sink rows, margin or candidate count")
    minimum = math.log(side**2 + count) + margin
    beta = minimum if beta is None else beta
    if not math.isfinite(beta) or beta < minimum:
        raise ValueError("Temperature scale is too small or nonfinite")
    if k == 0 or not len(x):
        return _route_fake(x.float(), left, sinks, k, beta)
    a, b = (
        (x.float() @ left.float().T, x.float() @ right.float().T)
        if state is None
        else state
    )
    if (
        a.shape != (len(x), side)
        or b.shape != a.shape
        or a.device != x.device
        or b.device != x.device
    ):
        raise ValueError("Expected aligned state")
    null = x.float() @ sinks.float().T
    if (
        reference
        or m != k
        or not _accelerated(x)
        or (
            torch.is_grad_enabled()
            and (a.requires_grad or b.requires_grad or null.requires_grad)
        )
    ):
        return _select(a.float(), b.float(), null, k, beta, m)
    return _route_op(a.float(), b.float(), null, k, beta)


def _bus(x: Tensor, prev: Tensor, gamma: float) -> Tensor:
    if not _accelerated(x):
        return gamma * prev + (1 - gamma) * x
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    with torch.cuda.device(x.device):
        _bus_kernel[(triton.cdiv(x.numel(), 256),)](
            x.contiguous(), prev.contiguous(), out, x.numel(), gamma, 256
        )
    return out


def _bus_fake(x: Tensor, prev: Tensor, gamma: float) -> Tensor:
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def subkey_momentum_bus_step(
    left: Tensor,
    right: Tensor,
    previous: tuple[Tensor, Tensor] | None,
    gamma: float,
    *,
    reference: bool = False,
) -> tuple[Tensor, Tensor]:
    """Accumulate two FP32 sub-key streams. An absent history is zero."""
    if not 0 <= gamma < 1 or left.shape != right.shape or left.device != right.device:
        raise ValueError("Incompatible keys or momentum")
    a, b = left.float(), right.float()
    if gamma == 0 or not a.numel():
        return a, b
    if previous is None:
        return a * (1 - gamma), b * (1 - gamma)
    if any(t.shape != a.shape or t.device != a.device for t in previous):
        raise ValueError("Incompatible history")
    c, d = previous
    if (
        reference
        or not _accelerated(a)
        or (torch.is_grad_enabled() and any(t.requires_grad for t in (a, b, c, d)))
    ):
        return gamma * c.float() + (1 - gamma) * a, gamma * d.float() + (1 - gamma) * b
    return _bus_op(a, c.float(), gamma), _bus_op(b, d.float(), gamma)


def _gather(x: Tensor, idx: Tensor, gate: Tensor, up: Tensor, down: Tensor) -> Tensor:
    row = x.float().unsqueeze(-1)
    h = silu(torch.bmm(gate[idx].float(), row)) * torch.bmm(up[idx].float(), row)
    return torch.bmm(down[idx].float(), h).squeeze(-1)


def naive_gather_scatter_peer_swiglu(
    x: Tensor, ids: Tensor, weights: Tensor, gate: Tensor, up: Tensor, down: Tensor
) -> Tensor:
    """Gather every slot, including dummy work for null assignments."""
    valid = (ids >= 0) & (ids < len(gate)) & (weights != 0)
    idx = ids.clamp(0, len(gate) - 1).long().flatten()
    values = _gather(x.repeat_interleave(ids.size(1), dim=0), idx, gate, up, down).view(
        *ids.shape, x.size(1)
    )
    return (
        torch.where(valid[:, :, None], values * weights.float()[:, :, None], 0.0)
        .sum(1)
        .to(x)
    )


def _reference(
    x: Tensor, ids: Tensor, weights: Tensor, gate: Tensor, up: Tensor, down: Tensor
) -> Tensor:
    tokens, slots = torch.where((ids >= 0) & (ids < len(gate)) & (weights != 0))
    out = torch.zeros_like(x, dtype=torch.float32)
    if tokens.numel():
        idx = ids[tokens, slots].long()
        values = _gather(x[tokens], idx, gate, up, down)
        out.index_add_(0, tokens, weights[tokens, slots, None].float() * values)
    return out.to(x)


def _compacted(
    x: Tensor, ids: Tensor, weights: Tensor, gate: Tensor, up: Tensor, down: Tensor
) -> Tensor:
    if not _accelerated(x):
        return _reference(x, ids, weights, gate, up, down)
    e, r, d = gate.shape
    n, k = ids.shape
    # Null assignments form a suffix outside CSR. Keep a fixed launch grid
    # so a captured graph can replay with a different number of active rows.
    keys = torch.where((ids >= 0) & (ids < e) & (weights != 0), ids, e).flatten().int()
    experts, slots = keys.sort()
    offsets = torch.searchsorted(
        experts, torch.arange(e + 1, device=x.device, dtype=torch.int32), out_int32=True
    )
    hidden = x.new_empty((n * k, r), dtype=torch.float32)
    result = x.new_zeros((n * k, d), dtype=torch.float32)
    with torch.cuda.device(x.device):
        for project in (True, False):
            grid = (n * k, triton.cdiv(r if project else d, 32))
            _group_kernel[grid](
                x,
                gate,
                up,
                down,
                experts,
                offsets,
                slots,
                weights,
                hidden,
                result,
                e,
                r,
                d,
                k,
                project,
                16,
                32,
                32,
                num_warps=2,
            )
    return result.view(n, k, d).sum(1).to(x)


def _compacted_fake(
    x: Tensor, ids: Tensor, weights: Tensor, gate: Tensor, up: Tensor, down: Tensor
) -> Tensor:
    return torch.empty_like(x)


def compacted_ultra_circuit_swiglu(
    x: Tensor,
    ids: Tensor,
    weights: Tensor,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
    *,
    reference: bool = False,
) -> Tensor:
    """Apply the additive circuit only. Null rows never address expert data."""
    e, r, d = gate.shape
    if (
        not min(e, r, d)
        or x.ndim != 2
        or x.size(1) != d
        or ids.ndim != 2
        or len(ids) != len(x)
        or ids.shape != weights.shape
        or ids.dtype not in (torch.int32, torch.int64)
        or up.shape != gate.shape
        or down.shape != (e, d, r)
        or any(v.device != x.device for v in (ids, weights, gate, up, down))
    ):
        raise ValueError("Incompatible SwiGLU bank or assignments")
    if not ids.numel():
        return torch.zeros_like(x)
    if (
        reference
        or not _accelerated(x)
        or (
            torch.is_grad_enabled()
            and any(t.requires_grad for t in (x, weights, gate, up, down))
        )
    ):
        return _reference(x, ids, weights, gate, up, down)
    if not all(w.is_contiguous() for w in (gate, up, down)):
        raise ValueError("CUDA inference requires contiguous expert banks")
    return _compacted_op(x.contiguous(), ids, weights.contiguous(), gate, up, down)


if not TYPE_CHECKING and hasattr(torch.library, "custom_op"):
    _route_op = torch.library.custom_op(
        "weight_decoding::product_key_null_sink_route", _route, mutates_args=()
    )
    _route_op.register_fake(_route_fake)
    _bus_op = torch.library.custom_op(
        "weight_decoding::subkey_momentum_bus_step", _bus, mutates_args=()
    )
    _bus_op.register_fake(_bus_fake)
    _compacted_op = torch.library.custom_op(
        "weight_decoding::compacted_ultra_circuit_swiglu", _compacted, mutates_args=()
    )
    _compacted_op.register_fake(_compacted_fake)
else:
    _route_op, _bus_op, _compacted_op = _route, _bus, _compacted


if not TYPE_CHECKING and triton is not None:

    @triton.jit
    def _bus_kernel(X, P, Y, n, gamma, B: tl.constexpr):
        i = tl.program_id(0) * B + tl.arange(0, B)
        x = tl.load(X + i, i < n, 0.0)
        p = tl.load(P + i, i < n, 0.0)
        tl.store(Y + i, gamma * p + (1.0 - gamma) * x, i < n)

    @triton.jit
    def _route_kernel(
        L,
        R,
        Z,
        Ids,
        Weights,
        beta,
        S: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        B: tl.constexpr,
        C: tl.constexpr,
    ):
        t = tl.program_id(0)
        i = tl.arange(0, B)
        p = tl.arange(0, C)
        lhs = tl.load(L + t * S + i, i < S, -float("inf"))
        r = tl.load(R + t * S + i, i < S, -float("inf"))
        z = tl.load(Z + t * N + p, p < N, -float("inf"))
        a = tl.max(lhs, 0)
        b = tl.max(r, 0)
        dl, dr = lhs - a, r - b
        pair_max = a.to(tl.float64) + b.to(tl.float64)
        peak = tl.maximum(pair_max, tl.max(z, 0).to(tl.float64))
        shift = (pair_max - peak).to(tl.float32)
        dz = (z.to(tl.float64) - peak).to(tl.float32)
        mass = tl.sum(tl.exp(dl * beta), 0) * tl.sum(tl.exp(dr * beta), 0) * tl.exp(
            shift * beta
        ) + tl.sum(tl.exp(dz * beta), 0)
        li = tl.full((C,), 0, tl.int32)
        ri = tl.full((C,), 0, tl.int32)
        for j in range(K):
            u = tl.argmax(lhs, 0, tie_break_left=True)
            v = tl.argmax(r, 0, tie_break_left=True)
            li = tl.where(p // K == j, u, li)
            ri = tl.where(p % K == j, v, ri)
            lhs = tl.where(i == u, -float("inf"), lhs)
            r = tl.where(i == v, -float("inf"), r)
        ids = tl.where(p < K * K, li * S + ri, S * S + p - K * K)
        pairs = (tl.load(L + t * S + li) - a) + (tl.load(R + t * S + ri) - b)
        sinks = tl.load(
            Z + t * N + p - K * K, (p >= K * K) & (p < K * K + N), -float("inf")
        )
        scores = tl.where(
            p < K * K, pairs + shift, (sinks.to(tl.float64) - peak).to(tl.float32)
        )
        for j in range(K):
            score = tl.max(scores, 0)
            best = tl.min(tl.where(scores == score, ids, 2147483647), 0)
            tl.store(Ids + t * K + j, best)
            tl.store(Weights + t * K + j, tl.exp(score * beta) / mass)
            scores = tl.where(ids == best, -float("inf"), scores)

    @triton.jit
    def _group_kernel(
        X,
        G,
        U,
        D,
        Experts,
        Offsets,
        Slots,
        P,
        H,
        Y,
        E: tl.constexpr,
        R: tl.constexpr,
        W: tl.constexpr,
        K: tl.constexpr,
        PROJECT: tl.constexpr,
        M: tl.constexpr,
        N: tl.constexpr,
        B: tl.constexpr,
    ):
        start = tl.program_id(0)
        expert = tl.load(Experts + start)
        if expert >= E:
            return
        first = tl.load(Offsets + expert)
        if (start - first) % M != 0:
            return
        end = tl.load(Offsets + expert + 1)
        rows = start + tl.arange(0, M)
        cols = tl.program_id(1) * N + tl.arange(0, N)
        slot = tl.load(Slots + rows, rows < end, 0)
        acc = tl.zeros((M, N), tl.float32)
        aux = tl.zeros((M, N), tl.float32)
        base = expert.to(tl.int64) * R * W
        if PROJECT:
            for j in range(tl.cdiv(W, B)):
                inner = j * B + tl.arange(0, B)
                x = tl.load(
                    X + (slot[:, None] // K) * W + inner[None, :],
                    (rows[:, None] < end) & (inner[None, :] < W),
                    0.0,
                ).to(tl.float32)
                pos = base + cols[:, None] * W + inner[None, :]
                mask = (cols[:, None] < R) & (inner[None, :] < W)
                gate = tl.load(G + pos, mask, 0.0).to(tl.float32)
                up = tl.load(U + pos, mask, 0.0).to(tl.float32)
                acc = tl.dot(x, tl.trans(gate), acc, input_precision="ieee")
                aux = tl.dot(x, tl.trans(up), aux, input_precision="ieee")
            tl.store(
                H + rows[:, None] * R + cols[None, :],
                acc * tl.sigmoid(acc) * aux,
                (rows[:, None] < end) & (cols[None, :] < R),
            )
        else:
            for j in range(tl.cdiv(R, B)):
                inner = j * B + tl.arange(0, B)
                x = tl.load(
                    H + rows[:, None] * R + inner[None, :],
                    (rows[:, None] < end) & (inner[None, :] < R),
                    0.0,
                )
                down = tl.load(
                    D + base + cols[:, None] * R + inner[None, :],
                    (cols[:, None] < W) & (inner[None, :] < R),
                    0.0,
                ).to(tl.float32)
                acc = tl.dot(x, tl.trans(down), acc, input_precision="ieee")
            prob = tl.load(P + slot, rows < end, 0.0).to(tl.float32)
            tl.store(
                Y + slot[:, None] * W + cols[None, :],
                acc * prob[:, None],
                (rows[:, None] < end) & (cols[None, :] < W),
            )
