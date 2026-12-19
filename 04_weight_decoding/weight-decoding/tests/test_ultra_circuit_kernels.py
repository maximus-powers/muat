from collections.abc import Callable
import json
import math
from pathlib import Path

import pytest
import torch
from torch import Tensor
from weight_decoding.ultra_circuit_kernels import (
    compacted_ultra_circuit_swiglu as compact,
    naive_gather_scatter_peer_swiglu as naive,
    product_key_null_sink_route as route,
    subkey_momentum_bus_step as step,
)


@pytest.mark.parametrize("side", [64, 128, 256])
def test_dense_ranking(side: int) -> None:
    config = json.loads(
        (Path(__file__).parents[1] / "configs/ultra_circuit_kernels.json").read_text()
    )
    assert side**2 in config["experts"]
    torch.manual_seed(side)
    x = torch.randn(7, 19)
    x[0].zero_()
    a, b, z = (torch.randn(n, 19) / 19 for n in (side, side, 16))
    left, right = x @ a.T, x @ b.T
    logits = torch.cat(((left[:, :, None] + right[:, None, :]).flatten(1), x @ z.T), 1)
    order = logits.argsort(descending=True, stable=True)[:, :16]
    weights = (logits * (math.log(side**2 + 16) + 2)).softmax(1).gather(1, order)
    for k in range(17):
        ids, p = route(x, a, b, z, k)
        assert torch.equal(ids, order[:, :k])
        torch.testing.assert_close(p, weights[:, :k], atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(route(x, a, b, z, 16, m=side), (ids, p))
    with pytest.raises(ValueError):
        route(x, a, b, z, 5, m=4)
    with pytest.raises(ValueError):
        route(x, a, b, z, 5, beta=1)


def test_compaction() -> None:
    torch.manual_seed(42)
    x = torch.randn(3, 7)
    g, u, d = torch.randn(5, 4, 7), torch.randn(5, 4, 7), torch.randn(5, 7, 4)
    ids = torch.tensor([[5, 1], [4, 3], [3, 4]])
    w = torch.tensor([[1.0, 0.0], [0.3, 0.1], [0.1, 0.5]])
    expected = naive(x, ids, w, g, u, d)
    g[:3].fill_(float("nan"))
    result = compact(x, ids, w, g, u, d)
    assert torch.equal(result[0], torch.zeros(7))
    torch.testing.assert_close(result, expected)
    assert torch.equal(compact(x, ids + 5, w, g, u, d), torch.zeros_like(x))
    assert torch.equal(compact(x, ids[:, :0], w[:, :0], g, u, d), torch.zeros_like(x))


def test_bus_boundaries() -> None:
    a, b = torch.randn(3, 4), torch.randn(3, 4)
    assert step(a, b, (b, a), 0.0)[0] is a
    with pytest.raises(ValueError):
        step(a, b, None, 1.0)


def _timing(fn: "Callable[[], Tensor]") -> float:
    for _ in range(5):
        fn()
    start, end = (
        torch.cuda.Event(enable_timing=True),  # type: ignore[no-untyped-call]
        torch.cuda.Event(enable_timing=True),  # type: ignore[no-untyped-call]
    )
    start.record()  # type: ignore[no-untyped-call]
    for _ in range(50):
        fn()
    end.record()  # type: ignore[no-untyped-call]
    end.synchronize()
    return float(start.elapsed_time(end)) / 50  # type: ignore[no-untyped-call]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_inference(dtype: torch.dtype) -> None:
    pytest.importorskip("triton")
    torch.manual_seed(43)
    torch.set_float32_matmul_precision("highest")

    def rand(*shape: int) -> Tensor:
        return torch.randn(*shape, device="cuda", dtype=dtype)

    def error(x: Tensor, y: Tensor) -> float:
        return float((x.float() - y.float()).abs().max())

    x = rand(64, 64)
    a, b, z = (rand(s, 64) / 64 for s in (256, 256, 16))
    x[0].zero_()
    g, u, d = rand(65536, 32, 64) / 8, rand(65536, 32, 64) / 8, rand(65536, 64, 32) / 6

    def call(x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        lhs, r = step(
            x.float() @ a.float().T,
            x.float() @ b.float().T,
            (x.float() @ b.float().T, x.float() @ a.float().T),
            0.25,
        )
        idx, p = route(x, a, b, z, 16, state=(lhs, r))
        return idx, p, compact(x, idx, p, g, u, d), lhs, r

    def check() -> tuple[float, float, float]:
        lhs, r = step(
            x.float() @ a.float().T,
            x.float() @ b.float().T,
            (x.float() @ b.float().T, x.float() @ a.float().T),
            0.25,
            reference=True,
        )
        idx, p = route(x, a, b, z, 16, state=(lhs, r), reference=True)
        y = compact(x, idx, p, g, u, d, reference=True)
        errors = [0.0, 0.0, 0.0]
        for ids, prob, delta, left, right in (call(x), compiled(x), captured):
            assert torch.equal(ids, idx)
            errors = [
                max(errors[0], error(p, prob)),
                max(errors[1], error(delta, y)),
                max(errors[2], error(lhs, left), error(r, right)),
            ]
        return errors[0], errors[1], errors[2]

    compiled = torch.compile(call, fullgraph=True)
    stream = torch.cuda.Stream()  # type: ignore[no-untyped-call]
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            call(x)
            compiled(x)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()  # type: ignore[no-untyped-call]
    with torch.cuda.graph(graph):
        captured = call(x)
    graph.replay()  # type: ignore[no-untyped-call]
    first = check()
    x.copy_(rand(64, 64))
    graph.replay()  # type: ignore[no-untyped-call]
    second = check()
    # Replay with every token assigned to sinks, including poisoned expert rows.
    z.fill_(1)
    x.fill_(1)
    g.fill_(float("nan"))
    graph.replay()  # type: ignore[no-untyped-call]
    assert (captured[0] >= 65536).all() and torch.equal(
        captured[2], torch.zeros_like(x)
    )
    history: tuple[Tensor, Tensor] | None = None
    expected: tuple[Tensor, Tensor] | None = None
    e = 0.0
    for layer in range(80):
        if layer % 2 == 0:
            continue
        tokens = rand(8, 3584)
        keys = rand(2, 64, 3584) / 3584**0.5
        lhs, r = tokens.float() @ keys[0].float().T, tokens.float() @ keys[1].float().T
        history = step(lhs, r, history, 0.7)
        expected = step(lhs, r, expected, 0.7, reference=True)
        null = rand(8, 3584) / 3584**0.5
        got, prob = route(tokens, keys[0], keys[1], null, 8, state=history)
        truth, ref_prob = route(
            tokens, keys[0], keys[1], null, 8, state=expected, reference=True
        )
        assert torch.equal(got, truth)
        torch.testing.assert_close(prob, ref_prob, atol=1e-5, rtol=0.0)
        e = max(e, error(history[0], expected[0]), error(history[1], expected[1]))
    errors = (
        max(first[0], second[0]),
        max(first[1], second[1]),
        max(first[2], second[2], e),
    )
    print(torch.cuda.get_device_name(), dtype, "max_abs(route,swiglu,bus)", errors)
    assert max(errors) < (1e-5 if dtype == torch.float32 else 5e-3)
    x = rand(512, 256)
    g, u, d = (
        rand(4096, 32, 256) / 16,
        rand(4096, 32, 256) / 16,
        rand(4096, 256, 32) / 6,
    )
    w = rand(512, 8).float().softmax(1)
    for active in (8, 2, 0):
        idx = torch.randint(4096, (512, 8), device="cuda")
        idx[:, active:] = 4096
        t1 = _timing(lambda: naive(x, idx, w, g, u, d))
        t2 = _timing(lambda: compact(x, idx, w, g, u, d))
        print(
            f"active={active}/8 naive={t1:.6f}ms compact={t2:.6f}ms ratio={t1 / t2:.3f}x"
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_grouped_shapes(dtype: torch.dtype) -> None:
    pytest.importorskip("triton")
    torch.manual_seed(51)

    def rand(*shape: int) -> Tensor:
        return torch.randn(*shape, device="cuda", dtype=dtype)

    errors = []
    for rank in (32, 64, 128, 256):
        x = rand(51, 128)
        # A full tile, two partial tiles, a duplicate, a zero-weight and a null slot.
        ids = torch.full((51, 3), 2, dtype=torch.long, device="cuda")
        ids[17:, 1] = 3
        ids[19:, 2] = 6
        p = rand(51, 3).float().softmax(1)
        p[:5, 0] = 0
        g, u, d = (
            rand(6, rank, 128) / 12,
            rand(6, rank, 128) / 12,
            rand(6, 128, rank) / math.sqrt(rank),
        )
        actual = compact(x, ids, p, g, u, d)
        expected = naive(x, ids, p, g, u, d)
        errors.append(float((actual.float() - expected.float()).abs().max()))
    print(dtype, "grouped max_abs", max(errors))
    assert max(errors) < (1e-5 if dtype == torch.float32 else 5e-3)
    for side in (64, 80, 128, 256):
        a, b, z = rand(side, 32) / 32, rand(side, 32) / 32, rand(16, 32) / 32
        x = rand(8, 32)
        for k in (0, 1, 7, 16):
            actual_ids, actual_p = route(x, a, b, z, k)
            expected_ids, expected_p = route(x, a, b, z, k, reference=True)
            assert torch.equal(actual_ids, expected_ids)
            torch.testing.assert_close(actual_p, expected_p, atol=1e-5, rtol=0.0)


@pytest.mark.parametrize(
    "device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_large_product_key_offset(device: str, dtype: torch.dtype) -> None:
    side, k = 64, 2
    x = torch.ones(1, 1, device=device, dtype=dtype)
    left = x.new_full((side, 1), -100.0)
    left[0], left[1] = 0.25, 0.1875
    right = x.new_zeros(side, 1)
    right[0] = 1048576.0
    sinks = x.new_zeros(16, 1)
    beta = math.log(side**2 + len(sinks)) + 2
    for offset in (0.0, 1048576.0):
        sinks[0] = offset
        pairs = left.double() + right.double().T
        logits = torch.cat((pairs.flatten(), sinks.double().flatten()))
        order = logits.argsort(descending=True, stable=True)[:k]
        expected = (beta * logits).softmax(0)[order]
        for reference in (True, False):
            ids, probs = route(x, left, right, sinks, k, reference=reference)
            assert torch.equal(ids[0], order)
            assert (probs[0].double() - expected).abs().max() < 1e-6
            assert (probs.sum(dim=-1) <= 1.0 + 1e-6).all()
