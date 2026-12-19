"""Fixed-shape graph replay with changed sink assignments on each replay set."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any
import torch
from weight_decoding import ultra_circuit_kernels as ops
from grid import SAMPLES, SEED, SKIPS, WIDTH, Row, keys

Tensor = Any
Call = Callable[[], Tensor]


def timing(call: Call) -> tuple[Tensor, list[float], int]:
    cuda = torch.cuda
    events = [cuda.Event(enable_timing=True) for _ in range(SAMPLES + 1)]
    out = call()
    cuda.synchronize()
    cuda.reset_peak_memory_stats()
    for ev in events[:-1]:
        ev.record()
        out = call()
    events[-1].record()
    cuda.synchronize()
    return (
        out,
        [a.elapsed_time(b) for a, b in zip(events, events[1:])],
        cuda.max_memory_allocated(),
    )


def fused(
    x: Tensor, a: Tensor, b: Tensor, z: Tensor, k: int, g: Tensor, u: Tensor, d: Tensor
) -> Tensor:
    ids, p = ops.product_key_null_sink_route(x, a, b, z, k)
    return ops.compacted_ultra_circuit_swiglu(x, ids, p, g, u, d)


def graph_body(
    x: Tensor,
    a: Tensor,
    b: Tensor,
    z: Tensor,
    k: int,
    g: Tensor,
    u: Tensor,
    d: Tensor,
    beta: float,
) -> Tensor:
    # Shape and scalar guards are evaluated outside Dynamo. Use the same registered operators.
    if not k:
        return torch.zeros_like(x)
    custom = torch.ops.weight_decoding
    ids, p = custom.product_key_null_sink_route(
        x.float() @ a.T, x.float() @ b.T, x.float() @ z.T, k, beta
    )
    return custom.compacted_ultra_circuit_swiglu(x, ids, p, g, u, d)


def one_shape(
    x: Tensor,
    a: Tensor,
    b: Tensor,
    z: Tensor,
    k: int,
    bank: tuple[Tensor, ...],
    compiled: Any,
) -> list[Row]:
    side = len(a)
    n = len(x)
    dense = torch.cat(((a[:, None] + b[None, :]).flatten(0, 1), z))
    beta = math.log(len(dense)) + 2

    def linear() -> tuple[Tensor, Tensor]:
        if not k:
            return x.new_empty((n, 0), dtype=torch.long), x.new_empty(
                (n, 0), dtype=torch.float32
            )
        p, ids = torch.topk(torch.softmax((x.float() @ dense.T) * beta, dim=-1), k)
        return ids, p

    def route() -> tuple[Tensor, Tensor]:
        return ops.product_key_null_sink_route(x, a, b, z, k)  # type: ignore[no-any-return]

    def eager() -> Tensor:
        return fused(x, a, b, z, k, *bank)

    def capture() -> Call:
        eager()
        graph = torch.cuda.CUDAGraph()
        # Use the worker's non-default stream without a Python GC per shape.
        graph.capture_begin()
        y = eager()
        graph.capture_end()

        def replay() -> Tensor:
            graph.replay()
            return y

        return replay

    replay = capture()
    calls: dict[str, Call] = dict(
        eager=eager,
        compile=lambda: compiled(x, a, b, z, k, *bank, beta),
        graph=replay,
        peer=lambda: ops.naive_gather_scatter_peer_swiglu(x, *route(), *bank),
        unfolded=lambda: ops.naive_gather_scatter_peer_swiglu(x, *linear(), *bank),
        product_router=route,
        linear_router=linear,
    )
    rows = []
    for skip in SKIPS:
        target = round(n * skip / 1000)
        x[:, 0] = -1
        x[:target, 0] = 1
        ids, p = route()
        ref_ids, ref_p = ops.product_key_null_sink_route(x, a, b, z, k, reference=True)
        gold = ops.naive_gather_scatter_peer_swiglu(x, ref_ids, ref_p, *bank)
        row: Row = dict(
            skip=skip, skipped=int((ids >= side**2).sum().item()), methods={}
        )
        for method, call in calls.items():
            val, ms, hbm = timing(call)
            mismatches = 0
            if method.endswith("_router"):
                ix, val = val
                mismatches = int((ix != ref_ids).sum().item())
                expected = ref_p
            else:
                expected = gold
            error = (
                float((val.float() - expected.float()).abs().max().item())
                if val.numel()
                else 0.0
            )
            row["methods"][method] = dict(
                ms=ms, peak=hbm, error=error, mismatches=mismatches
            )
        rows.append(row)
    return rows


def run(panel: str, shard: int) -> list[Row]:
    torch.manual_seed(SEED[panel] + shard)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch._dynamo.config.recompile_limit = 256
    torch._dynamo.config.accumulated_recompile_limit = 512
    compiled = torch.compile(
        graph_body, fullgraph=True, dynamic=True, backend="inductor"
    )
    data: list[Row] = []
    prior = None
    for dtype, side, r, k, n in keys(panel, shard):
        if (dtype, side, r) != prior:
            if prior:
                del bank  # noqa: F821 - assigned on the first grid entry
            torch.cuda.empty_cache()
            t = getattr(torch, dtype)

            def matrix(*dims: int, scale: float = 0.025) -> Tensor:
                return torch.empty(*dims, device="cuda", dtype=t).normal_(std=scale)

            e = side**2
            bank = (matrix(e, r, WIDTH), matrix(e, r, WIDTH), matrix(e, WIDTH, r))
            a, b = (
                matrix(side, WIDTH, scale=0.012).float(),
                matrix(side, WIDTH, scale=0.012).float(),
            )
            a[:, 0] = b[:, 0] = 0
            z = torch.zeros((16, WIDTH), device="cuda")
            z[:, 0] = torch.linspace(3, 2, 16, device="cuda")
            prior = (dtype, side, r)
            print(dtype, side, r, shard, flush=True)
        x = matrix(n, WIDTH, scale=1)
        cases = one_shape(x, a, b, z, k, bank, compiled)
        data.append(dict(key=[dtype, side, r, k, n], cases=cases))
    return data
