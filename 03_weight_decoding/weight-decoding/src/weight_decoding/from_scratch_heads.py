"""Probe-conditioned convolutional decoders with exchangeable output slots.

The seven arms adapt individual ideas from prior work. They are not
reproductions of the upstream training pipelines. All filters, normalization
affines and readout rows are emitted without a pretrained student.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .rematerialized_sharding import Node, State, run_graph

ARMS = (
    "SANE-ChunkParallel",
    "RPG-LayerAutoregressive",
    "RPG-RecurrentStateOnly",
    "GHN3-GraphConditioned",
    "OperatorBasis-Parallel",
    "PDiff-FunctionalFlow",
    "PDiff-WeightMSEFlow",
)
WIDTH = 64
TILE = 512


@dataclass(frozen=True)
class Layer:
    source: int
    target: int
    kernel: int
    stride: int = 1
    skip: bool = False

    @property
    def size(self) -> int:
        return self.target * (self.source * self.kernel**2 + (0 if self.skip else 2))


def stack(widths: tuple[int, ...], kernels: tuple[int, ...]) -> tuple[Layer, ...]:
    return tuple(
        Layer(a, b, k, 2 if i in (1, 3) else 1)
        for i, (a, b, k) in enumerate(
            zip((3, *widths[:-1]), widths, kernels, strict=True)
        )
    )


GRAPHS = {
    "Conv4-Plain": stack((32, 48, 64, 64), (3, 3, 3, 3)),
    "Conv4-Bottleneck1x1": stack((48, 32, 48, 64), (3, 1, 3, 1)),
    "Conv5-Wide": stack((32, 48, 64, 64, 64), (3, 3, 3, 3, 3)),
    "Conv5-ResidualSkip": stack((48, 48, 64, 64, 64), (3, 3, 3, 3, 3)),
}
SKIP = Layer(48, 64, 1, 2, True)


def apply_layer(x: Tensor, w: Tensor, layer: Layer) -> Tensor:
    """Independent classifier per task, grouped into a single convolution."""
    batch, count, channels, height, width = x.shape
    if channels != layer.source or w.shape != (batch, layer.size):
        raise ValueError("Incompatible filter bank")
    c, k = layer.target, layer.kernel
    kernel = w[:, : c * channels * k * k].reshape(batch * c, channels, k, k)
    y = F.conv2d(
        x.transpose(0, 1).reshape(count, batch * channels, height, width),
        kernel,
        stride=layer.stride,
        padding=k // 2,
        groups=batch,
    )
    y = y.reshape(count, batch, c, *y.shape[-2:]).transpose(0, 1)
    if layer.skip:
        return y
    scale, bias = w[:, -2 * c :].reshape(batch, 2, 1, c, 1, 1).unbind(1)
    y = F.group_norm(y.flatten(0, 1), 8).reshape_as(y)
    return F.gelu(y * scale + bias)


def readout(x: Tensor, rows: Tensor) -> Tensor:
    return x.mean((-1, -2)) @ rows[:, :, :-1].transpose(1, 2) + rows[:, None, :, -1]


def student(images: Tensor, graph: str, weights: dict[str, Tensor]) -> Tensor:
    x = images
    for i, layer in enumerate(GRAPHS[graph]):
        x = apply_layer(x, weights[str(i)], layer)
        if i == 0:
            first = x
        if i == 2 and graph == "Conv5-ResidualSkip":
            x = x + apply_layer(first, weights["skip"], SKIP)
    return readout(x, weights["head"])


class BasisBank(nn.Module):
    """Sum low-rank input/output basis products. Stage host shards on demand."""

    def __init__(self, rows: int, *, host: bool = False):
        super().__init__()
        self.host = host
        # Each pair of 64-wide FP32 factors has a maximum size of 128 MiB.
        self.parts = nn.ParameterList()
        for lo in range(0, rows, 262144):
            n = min(262144, rows - lo)
            part = torch.empty(2, n, WIDTH)
            nn.init.normal_(part[0], std=WIDTH**-0.5)
            nn.init.normal_(part[1], std=rows**-0.5)
            self.parts.append(nn.Parameter(part))

    def forward(self, x: Tensor) -> Tensor:
        total = torch.zeros_like(x)
        for pair in self.parts:
            left, right = pair.to(device=x.device, dtype=x.dtype).unbind()
            total = total + F.gelu(F.linear(x, left)) @ right
            del left, right
        return total


def descriptors(graph: str, ref: Tensor) -> tuple[Tensor, Tensor]:
    ops = GRAPHS[graph]
    skip = graph == "Conv5-ResidualSkip"
    layers = (*ops, SKIP) if skip else ops
    values = [
        [
            op.source / 64,
            op.target / 64,
            op.kernel / 3,
            op.stride / 2,
            (i + 1) / len(layers),
            float(op.skip),
        ]
        for i, op in enumerate(layers)
    ]
    d = ref.new_tensor(
        [[abs(i - j) for j in range(len(layers))] for i in range(len(layers))]
    )
    if skip:
        # The projection receives block one and joins the output of block three.
        d[-1, :] = d[:, -1] = 9
        d[-1, -1] = 0
        for j in (0, 2):
            d[-1, j] = d[j, -1] = 1
        for i in range(len(layers)):
            d = torch.minimum(d, d[:, i, None] + d[i, None, :])
    return ref.new_tensor(values), d


class FromScratchDecoder(nn.Module):
    def __init__(self, arm: str, capacity: int = 4_000_000, *, host: bool = False):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Unknown decoder")
        self.arm = arm
        self.slot = nn.Sequential(
            nn.Linear(256, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH)
        )
        self.desc = nn.Linear(6, WIDTH)
        self.norm = nn.LayerNorm(WIDTH)
        self.head = nn.Linear(2 * WIDTH, 65)
        self.gn = nn.Linear(WIDTH, 128)
        if arm in ARMS[1:3]:
            self.cell = nn.GRUCell(2 * WIDTH, WIDTH)
        if arm == ARMS[3]:
            self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        if arm == ARMS[4]:
            self.left = nn.Linear(WIDTH, 64 * 4)
            self.right = nn.Linear(WIDTH, 64 * 9 * 4)
        else:
            self.tile = nn.Linear(WIDTH, TILE)
            self.coord = nn.Linear(3, WIDTH)
        if arm in ARMS[5:]:
            self.velocity = nn.Linear(TILE, WIDTH)
            self.row_velocity = nn.Linear(65, 2 * WIDTH)
            rng = torch.Generator().manual_seed(20261215)
            self.register_buffer("noise", torch.randn(72, TILE, generator=rng))
            self.register_buffer("slot_noise", torch.randn(1, 1, 65, generator=rng))
        remaining = capacity - sum(p.numel() for p in self.parameters())
        if remaining < 2 * WIDTH:
            raise ValueError("Capacity too small for this arm")
        self.bank = BasisBank(round(remaining / (2 * WIDTH)), host=host)

    def place(self, device: str, dtype: torch.dtype) -> FromScratchDecoder:
        for name, module in self.named_children():
            module.to(
                device="cpu" if name == "bank" and self.bank.host else device,
                dtype=dtype,
            )
        for name, b in self.named_buffers(recurse=False):
            setattr(self, name, b.to(device=device, dtype=dtype))
        return self

    def encode(self, logp: Tensor, graph: str) -> State:
        if logp.ndim != 3 or logp.shape[1:] != (256, 10):
            raise ValueError("Expected [tasks, 256, 10] log probabilities")
        slots = self.slot(logp.transpose(1, 2).contiguous())
        # Sum in a canonical order to suppress floating point slot-order drift.
        z = slots.sort(dim=1).values.mean(1)
        desc, d = descriptors(graph, z)
        features = z[:, None, :] + self.desc(desc)[None]
        if self.arm == ARMS[3]:
            q, k, v = self.qkv(features).chunk(3, -1)
            scores = q @ k.transpose(1, 2) / math.sqrt(WIDTH) - d
            features = features + scores.softmax(-1) @ v
        return slots, z, features

    def filters(self, code: Tensor, layer: Layer) -> Tensor:
        b = len(code)
        code = self.norm(code + self.bank(code))
        n = layer.source * layer.kernel**2
        count = n * layer.target
        if self.arm == ARMS[4]:
            u = self.left(code).reshape(b, 64, 4)[:, : layer.target]
            v = self.right(code).reshape(b, 4, 576)[:, :, :n]
            raw = (u @ v).flatten(1)
        else:
            blocks = math.ceil(count / TILE)
            t = torch.arange(blocks, device=code.device, dtype=code.dtype) / blocks
            token = code[:, None] + self.coord(
                torch.stack([t, (t * math.pi).sin(), (t * math.pi).cos()], 1)
            )
            if self.arm in ARMS[5:]:
                value = self.noise[:blocks].expand(b, -1, -1)
                for step in range(4):
                    value = value + 0.25 * self.tile(
                        F.gelu(token + self.velocity(value) + step / 4)
                    )
            else:
                value = self.tile(F.gelu(token))
            raw = value.flatten(1)[:, :count]
        w = raw / math.sqrt(n)
        if layer.skip:
            return w
        return torch.cat([w, self.gn(code)[:, : 2 * layer.target]], 1)

    def rows(self, slots: Tensor, z: Tensor) -> Tensor:
        codes = torch.cat([slots, z[:, None, :].expand_as(slots)], -1)
        if self.arm in ARMS[5:]:
            value = self.slot_noise.expand(*codes.shape[:2], -1)
            for t in range(4):
                value = value + 0.25 * self.head(
                    F.gelu(codes + self.row_velocity(value) + t / 4)
                )
        else:
            value = self.head(codes)
        return value / 8

    def graph(
        self,
        graph: str,
        *,
        capture: dict[str, Tensor] | None = None,
        targets: dict[str, Tensor] | None = None,
    ) -> list[Node]:
        """Inputs are images [B,P,3,16,16] and log-probabilities [B,256,10]."""
        ops = GRAPHS[graph]
        nodes = [Node((1,), lambda p: self.encode(p, graph))]
        # State slots 2..4 hold slot codes, global code and graph features.
        x_id, state_id, next_id = 0, 3, 5
        penalties = []

        def record(name, value):
            if capture is not None:
                capture[name] = value.detach()
            if targets is not None:
                return (value - targets[name]).square().sum()
            return value.new_zeros(())

        def block(i, op):
            def apply(x, prev, features, *skip):
                code = features[:, i]
                if self.arm in ARMS[1:3]:
                    if self.arm == ARMS[1]:
                        summary = x[:, :64].mean((1, 3, 4))
                        summary = F.pad(summary, (0, WIDTH - op.source))
                    else:
                        summary = torch.zeros_like(code)
                    code = self.cell(torch.cat([code, summary], -1), prev)
                w = self.filters(code, op)
                out = apply_layer(x, w, op)
                error = record(str(i), w)
                if skip:
                    p = self.filters(features[:, -1], SKIP)
                    out = out + apply_layer(skip[0], p, SKIP)
                    error = error + record("skip", p)
                return out, code, error

            return apply

        for i, op in enumerate(ops):
            parents = (x_id, state_id, 4)
            if i == 2 and graph == "Conv5-ResidualSkip":
                parents += (5,)
            nodes.append(Node(parents, block(i, op)))
            x_id, state_id = next_id, next_id + 1
            penalties.append(next_id + 2)
            next_id += 3

        def final(x, slots, z, *terms):
            w = self.rows(slots, z)
            return readout(x, w), sum(terms) + record("head", w)

        nodes.append(Node((x_id, 2, 3, *penalties), final))
        return nodes

    def forward(self, images: Tensor, logp: Tensor, graph: str) -> Tensor:
        return run_graph((images, logp), self.graph(graph), replay=False)[0]

    @torch.no_grad()
    def emit(self, images: Tensor, logp: Tensor, graph: str) -> dict[str, Tensor]:
        weights = {}
        run_graph((images, logp), self.graph(graph, capture=weights), replay=False)
        return weights
