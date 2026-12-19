"""Slot-equivariant decoding from a common panel of temperature-two responses."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from .from_scratch_heads import GRAPHS, Layer, apply_layer, student

ARMS = (
    "ConditionalEmulator-Direct",
    "UnpooledProbe-CrossAttn",
    "CanonicalRoot-FactorizedBasis",
    "HybridTrunk-ClosedFormProbeRidge",
    "ReZero-TopologyAugmented-Hybrid",
)
RESIDUAL = "Conv5-ResidualSkip"


def centered(logp: Tensor) -> Tensor:
    """Sum in fixed order so permutation of slots also commutes in FP32."""
    return logp - logp.sort(-1).values.mean(-1, keepdim=True)


def ridge_head(h: Tensor, logp: Tensor, penalty: float) -> Tensor:
    """Fit centered logits with an unpenalized intercept. Return rows [B,10,D+1]."""
    if penalty <= 0 or not math.isfinite(penalty):
        raise ValueError("Ridge penalty must be finite and positive")
    y = 2 * centered(logp)
    x0, y0 = h.mean(1, True), y.mean(1, True)
    x = h - x0
    gram = x.mT @ x + penalty * torch.eye(x.size(-1), device=x.device, dtype=x.dtype)
    w = torch.cholesky_solve(x.mT @ (y - y0), torch.linalg.cholesky(gram))
    return torch.cat((w, y0 - x0 @ w), 1).mT.contiguous()


class Direct(nn.Module):
    """Score exchangeable slots directly using nonlinear query/response interactions."""

    def __init__(self):
        super().__init__()
        layers = []
        src = 3
        for width, stride in [(64, 1), (96, 2), (128, 1), (160, 2), (192, 1)]:
            layers.extend(
                [nn.Conv2d(src, width, 3, stride, 1), nn.GroupNorm(8, width), nn.GELU()]
            )
            src = width
        self.image = nn.Sequential(
            *layers,
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(192, 512),
            nn.LayerNorm(512),
        )
        self.slot = nn.Sequential(
            nn.Linear(256, 768),
            nn.GELU(),
            nn.Linear(768, 1536),
            nn.GELU(),
            nn.Linear(1536, 768),
            nn.GELU(),
            nn.Linear(768, 512),
            nn.LayerNorm(512),
        )
        self.context = nn.Sequential(
            nn.Linear(512, 384), nn.GELU(), nn.Linear(384, 512)
        )

    def forward(self, x: Tensor, logp: Tensor, shared: bool) -> Tensor:
        slots = self.slot(centered(logp).mT.contiguous())
        context = self.context(slots.sort(1).values.mean(1))
        if shared:
            image = self.image(x[0]).unsqueeze(0)
        else:
            image = self.image(x.flatten(0, 1)).reshape(*x.shape[:2], -1)
        return ((image * (1 + context[:, None].tanh())) @ slots.mT) / math.sqrt(512)


class Operator(nn.Module):
    """A nested family of filters with rank-one basis operators and optional root."""

    def __init__(self, inputs: int, outputs: int, root: bool):
        super().__init__()
        self.left = nn.Parameter(torch.randn(outputs, 128) / math.sqrt(128))
        self.right = nn.Parameter(torch.randn(128, inputs))
        self.root = nn.Parameter(torch.randn(outputs, inputs)) if root else None
        self.affine = nn.Linear(128, 2 * outputs)

    def forward(self, z: Tensor, layer: Layer) -> Tensor:
        n, c = layer.source * layer.kernel**2, layer.target
        delta = (self.left[:c] * z[:, None, :]) @ self.right[:, :n]
        if self.root is not None:
            delta = self.root[:c, :n] + 0.25 * delta
        weights = (delta / math.sqrt(n)).flatten(1)
        if layer.skip:
            return weights
        scale, bias = self.affine(z).chunk(2, -1)
        return torch.cat([weights, 1 + 0.2 * scale[:, :c], 0.2 * bias[:, :c]], 1)


def projection(graph: str) -> Layer:
    layers = GRAPHS[graph]
    return Layer(layers[0].target, layers[2].target, 1, 2, True)


def trunk(x: Tensor, weights: dict[str, Tensor], graph: str) -> Tensor:
    for i, layer in enumerate(GRAPHS[graph]):
        x = apply_layer(x, weights[str(i)], layer)
        if i == 0:
            first = x
        if i == 2 and "skip" in weights:
            x = x + apply_layer(first, weights["skip"], projection(graph))
    return x.mean((-1, -2))


class Decoder(nn.Module):
    """Generate convolutional students or use the direct conditional reference."""

    def __init__(self, arm: str, penalty: float = 1.0, *, mechanism: str | None = None):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Unknown arm")
        self.arm, self.penalty = arm, penalty
        self.augmented = arm == ARMS[4]
        self.mechanism = mechanism or (ARMS[3] if self.augmented else arm)
        if self.augmented and self.mechanism not in ARMS[1:4]:
            raise ValueError("Augmentation requires a student generator")
        if not self.augmented and self.mechanism != arm:
            raise ValueError("Only the augmented arm can override its mechanism")
        if arm == ARMS[0]:
            self.direct = Direct()
            return
        if self.augmented:
            self.alpha = nn.Parameter(torch.zeros(()))
        self.cross = self.mechanism == ARMS[1]
        self.ridge = self.mechanism == ARMS[3]
        self.slot = nn.Sequential(
            nn.Linear(256, 768),
            nn.GELU(),
            nn.Linear(768, 1024),
            nn.GELU(),
            nn.Linear(1024, 512),
            nn.LayerNorm(512),
        )
        if not self.cross:
            self.code = nn.Sequential(
                nn.Linear(512, 1536), nn.GELU(), nn.Linear(1536, 6 * 128)
            )
        if self.cross:
            self.refine = nn.Sequential(
                nn.Linear(128, 7168), nn.GELU(), nn.Linear(7168, 128)
            )
            self.position = nn.Parameter(torch.randn(256, 128))
            self.response = nn.Linear(10, 128)
            self.attn = nn.MultiheadAttention(128, 4, batch_first=True)
            self.queries = nn.Parameter(torch.randn(6, 128))
        self.norm = nn.LayerNorm(128)
        self.layers = nn.ModuleDict(
            {
                str(i): Operator(n, c, not self.cross)
                for i, (n, c) in enumerate(
                    [(27, 48), (432, 48), (432, 64), (576, 64), (576, 64)]
                )
            }
        )
        # The bottleneck's final pointwise emitter also produces skip projections.
        self.layers["point"] = Operator(48, 64, not self.cross)
        if not self.ridge:
            self.head = nn.Sequential(
                nn.Linear(640, 256), nn.GELU(), nn.Linear(256, 65)
            )

    def filters(self, logp: Tensor, graph: str, augment: bool) -> dict[str, Tensor]:
        p = centered(logp)
        slots = self.slot(p.mT.contiguous())
        if self.cross:
            tokens = self.position + self.response(p.sort(-1).values)
            queries = self.queries.expand(len(p), -1, -1)
            z = self.attn(queries, tokens, tokens, need_weights=False)[0]
            z = z + self.refine(z)
            # Preserve the association of each individual response with its slot.
            slot_tokens = p.mT.softmax(-1) @ tokens
            slots = slots + slot_tokens.repeat(1, 1, 4)
        else:
            z = self.code(slots.sort(1).values.mean(1)).reshape(len(p), 6, 128)
        z = self.norm(z)
        weights = {}
        for i, layer in enumerate(GRAPHS[graph]):
            key = "point" if layer.kernel == 1 else str(i)
            weights[str(i)] = self.layers[key](z[:, i], layer)
        if graph == RESIDUAL or (self.augmented and augment):
            skip = self.layers["point"](z[:, 3], projection(graph))
            weights["skip"] = skip * self.alpha.tanh() if self.augmented else skip
        if not self.ridge:
            weights["head"] = (
                self.head(torch.cat([slots, z[:, 5:6].expand(-1, 10, -1)], -1)) / 8
            )
        return weights

    def emit(self, probes: Tensor, logp: Tensor, graph: str) -> dict[str, Tensor]:
        if self.arm == ARMS[0]:
            raise ValueError("The direct emulator has no student weights")
        weights = self.filters(logp, graph, False)
        if self.ridge:
            weights["head"] = ridge_head(
                trunk(probes, weights, graph), logp, self.penalty
            )
        return weights

    def forward(
        self,
        probes: Tensor,
        logp: Tensor,
        graph: str,
        query: Tensor | None = None,
        *,
        augment: bool = False,
    ) -> Tensor:
        if logp.ndim != 3 or logp.shape[1:] != (256, 10):
            raise ValueError("Expected [tasks,256,10] probe responses")
        if self.arm == ARMS[0]:
            return self.direct(probes if query is None else query, logp, query is None)
        if query is not None:
            return student(query, graph, self.emit(probes, logp, graph))
        weights = self.filters(logp, graph, augment)
        h = trunk(probes, weights, graph)
        head = ridge_head(h, logp, self.penalty) if self.ridge else weights["head"]
        return h @ head[:, :, :-1].mT + head[:, None, :, -1]
