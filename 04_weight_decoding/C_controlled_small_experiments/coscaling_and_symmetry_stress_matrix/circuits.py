"""Two residual layers and exact parameter changes in row-vector convention."""

import os
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import NamedTuple

for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
):
    os.environ[key] = "3"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
from torch import Tensor

torch.set_num_threads(3)
D, H, K = 128, 64, 8
GAUGES = (
    "canonical",
    "hidden_permuted",
    "noncompact_gl_r_lora",
    "rmsnorm_scale_shifted",
)


STAGE_ONE = {271828, 9123, 16091, *range(2000, 2032)} | {
    start + offset + i
    for start, n in ((1000, 32), (3000, 16))
    for offset in (0, 100, 200, 300)
    for i in range(n)
}
_AUDIT: ContextVar[Counter[int] | None] = ContextVar("seed_counts", default=None)


@contextmanager
def stage_one_seeds() -> Iterator[Counter[int]]:
    counts: Counter[int] = Counter()
    token = _AUDIT.set(counts)
    try:
        yield counts
    finally:
        _AUDIT.reset(token)


def rng(seed: int) -> torch.Generator:
    counts = _AUDIT.get()
    if counts is not None:
        if seed not in STAGE_ONE:
            raise ValueError("Seed outside the development and validation design")
        counts[seed] += 1
    return torch.Generator(device="cpu").manual_seed(seed)


def normal(g: torch.Generator, *dims: int) -> Tensor:
    return torch.randn(*dims, generator=g, device="cpu", dtype=torch.float64)


def draw(seed: int, n: int) -> Tensor:
    return normal(rng(seed), n, D)


class Layer(NamedTuple):
    gain: Tensor
    up: Tensor
    gate: Tensor
    down: Tensor
    a: Tensor
    b: Tensor


Circuit = tuple[Layer, ...]


def template() -> Circuit:
    g = rng(16091)
    return tuple(
        Layer(
            torch.ones(D, dtype=torch.float64, device="cpu"),
            normal(g, D, H) / D**0.5,
            normal(g, D, H) / D**0.5,
            normal(g, H, D) / H**0.5,
            normal(g, D, K) / D**0.5,
            normal(g, H, K) / K**0.5,
        )
        for _ in range(2)
    )


BASE = template()


def teacher(seed: int) -> Circuit:
    g = rng(seed)
    code = normal(g, 8) / 8**0.5
    fixed = rng(271828)

    def vary(w: Tensor) -> Tensor:
        return (code @ normal(fixed, 8, w.numel())).view_as(w)

    decay = (1 + torch.arange(H, dtype=torch.float64, device="cpu") / 5) ** -0.65
    return tuple(
        layer._replace(
            up=layer.up + 0.12 * vary(layer.up) / D**0.5,
            down=(layer.down + 1.25 * vary(layer.down) / H**0.5) * decay[:, None],
            a=0.15 * (layer.a + vary(layer.a) / D**0.5),
        )
        for layer in BASE
    )


def transform(model: Circuit, gauge: str, seed: int) -> Circuit:
    if gauge not in (*GAUGES, "combined"):
        raise ValueError(gauge)
    g = rng(seed)
    layers = []
    for gain, up, gate, down, a, b in model:
        if gauge in (GAUGES[1], "combined"):
            order = torch.randperm(H, generator=g, device="cpu").reshape(8, -1)
            p = order[torch.randperm(8, generator=g, device="cpu")].flatten()
            up, gate, down, b = up[:, p], gate[:, p], down[p], b[p]
        if gauge in (GAUGES[2], "combined"):
            q = torch.linalg.qr(normal(g, K, K)).Q
            condition = 10 + 90 * float(torch.rand((), generator=g, device="cpu"))
            change = q * torch.logspace(
                0, 1, K, base=condition, dtype=a.dtype, device="cpu"
            )
            a, b = a @ change, torch.linalg.solve(change, b.T).T
        if gauge in (GAUGES[3], "combined"):
            s = 20 ** (
                2 * torch.rand(D, device="cpu", generator=g, dtype=gain.dtype) - 1
            )
            gain, up, gate, a = (
                gain / s,
                up * s[:, None],
                gate * s[:, None],
                a * s[:, None],
            )
        layers.append(Layer(gain, up, gate, down, a, b))
    return tuple(layers)


def raw(model: Circuit) -> Tensor:
    return torch.cat([w.flatten() for layer in model for w in layer])


def norm(x: Tensor) -> Tensor:
    return x * torch.rsqrt(x.square().mean(1, keepdim=True) + 1e-6)


def response(model: Circuit, x: Tensor) -> Tensor:
    h = x
    for gain, up, gate, down, a, b in model:
        z = norm(h) * gain
        h = h + (torch.nn.functional.silu(z @ gate) * (z @ up + (z @ a) @ b.T)) @ down
    return h - x


def features(x: Tensor) -> Tensor:
    z = norm(x)
    return torch.cat(
        [torch.nn.functional.silu(z @ layer.gate) * (z @ layer.up) for layer in BASE], 1
    )
