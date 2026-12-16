"""Five storage layouts and their standalone forward paths."""

from dataclasses import dataclass, replace

import torch
from torch import Tensor
from torch.nn.functional import normalize

from .splits import CFG, Net, rng

FLAT, DEPTH, WIDTH, RANK, EXPERT = KINDS = (
    "flat_raster_slices",
    "sequential_depth_blocks",
    "parallel_width_atoms",
    "spectral_rank_atoms",
    "anchor_subspace_experts",
)


def centroids(probes: Tensor) -> Tensor:
    x = normalize(probes)
    c = x[:8]
    for _ in range(8):
        labels = (x @ c.T).argmax(1)
        c = normalize(
            torch.stack(
                [
                    x[labels == j].mean(0) if (labels == j).any() else c[j]
                    for j in range(8)
                ]
            )
        )
    return c


@dataclass(frozen=True)
class Receiver:
    kind: str
    blocks: Tensor
    base: Net | None
    scaffold: Tensor
    head: Tensor
    keys: Tensor
    gates: Tensor

    def parts(self) -> tuple[Tensor, Tensor]:
        z = self.blocks
        if self.kind == FLAT:
            return z[:, 24:].reshape(24, 32).T, z[:, :24].T
        if self.kind == DEPTH:
            return z[:, :60].reshape(8, 2, 30), z[:, 60:].reshape(8, 2, 30)
        return z[:, :96].reshape(24, 32).T, z[:, 96:].reshape(24, 8)

    def with_parts(self, a: Tensor, b: Tensor) -> "Receiver":
        if self.kind == FLAT:
            z = torch.cat((b.T, a.T.reshape(8, 96)), 1)
        elif self.kind == DEPTH:
            z = torch.cat((a.reshape(8, 60), b.reshape(8, 60)), 1)
        else:
            z = torch.cat((a.T.reshape(8, 96), b.reshape(8, 24)), 1)
        return replace(self, blocks=z)

    def routing(self, x: Tensor) -> Tensor:
        return (
            (normalize(x) @ self.keys.T * self.gates)
            .softmax(1)
            .repeat_interleave(3, dim=1)
        )

    def features(self, x: Tensor, a: Tensor) -> Tensor:
        h = x @ a
        if self.kind == RANK:
            return h
        if self.kind == EXPERT:
            return h.tanh() * self.routing(x)
        return h.tanh()

    def delta(self, x: Tensor) -> Tensor:
        a, b = self.parts()
        if self.kind == DEPTH:
            h = start = x @ self.scaffold
            for j in range(8):
                h = h + self.gates[j] * ((h @ a[j].T).tanh() @ b[j])
            return (h - start) @ self.head
        return self.features(x, a) @ b

    def __call__(self, x: Tensor) -> Tensor:
        y = self.delta(x)
        return y + self.base(x) if self.base else y

    def relabel(self, perm: Tensor, paired: bool) -> "Receiver":
        """Relabel input channels and hidden units, or scramble reads only."""
        a, b = self.parts()
        base = self.base
        if base:
            base = Net(
                base.read[perm].flip(1), base.write.flip(0) if paired else base.write
            )
        out = replace(self, base=base)
        if self.kind == DEPTH:
            out = replace(
                out,
                scaffold=self.scaffold[perm].flip(1),
                head=self.head.flip(0) if paired else self.head,
            )
            return out.with_parts(a.flip((1, 2)), b.flip((1, 2)) if paired else b)
        if self.kind == EXPERT:
            out = replace(
                out, keys=self.keys[:, perm].flip(0), gates=self.gates.flip(0)
            )
        return out.with_parts(a[perm].flip(1), b.flip(0) if paired else b)

    def inventory(self) -> dict[str, int]:
        a, b = self.parts()
        base = self.base.read.numel() + self.base.write.numel() if self.base else 0
        fixed = self.scaffold.numel() + self.head.numel()
        count = (
            self.blocks.numel() + fixed + self.keys.numel() + self.gates.numel() + base
        )
        merged = base + 256 if self.kind == RANK else count
        product = a.transpose(-1, -2) @ b if self.kind == DEPTH else a @ b
        return {
            "usable_delta_scalars": self.blocks.numel(),
            "stored_reads": a.numel(),
            "trainable_delta_scalars": b.numel()
            if self.kind == WIDTH
            else self.blocks.numel(),
            "scaffold_scalars": fixed,
            "routing_key_scalars": self.keys.numel(),
            "gate_scalars": self.gates.numel(),
            "base_scalars": base,
            "realized_rank": int(torch.linalg.matrix_rank(product).sum()),
            "full_callable_scalars": count,
            "serialized_bytes": count * self.blocks.element_size(),
            "merged_callable_scalars": merged,
            "merged_bytes": merged * self.blocks.element_size(),
        }


def initialize(kind: str, basis: Tensor, probes: Tensor, base: Net | None) -> Receiver:
    if kind not in KINDS:
        raise ValueError("Unknown chunking")
    gen = rng(CFG["seed"] + 200)
    empty = torch.empty(0)
    net = Receiver(kind, torch.zeros(8, 120), base, empty, empty, empty, empty)
    if kind == DEPTH:
        scaffold = basis[:, :30].contiguous()
        head = normalize(torch.randn(30, 8, generator=gen), dim=0)
        a = normalize(torch.randn(8, 2, 30, generator=gen), dim=2)
        return replace(
            net, scaffold=scaffold, head=head, gates=torch.ones(8)
        ).with_parts(a, torch.zeros_like(a))
    if kind == EXPERT:
        net = replace(
            net, keys=centroids(probes), gates=torch.full((8,), float(CFG["beta"]))
        )
    a = basis @ normalize(
        torch.randn(32, 24, generator=gen) * torch.linspace(1, 0.15, 32)[:, None], dim=0
    )
    return net.with_parts(a, torch.zeros(24, 8))
