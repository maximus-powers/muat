"""Behavior-conditioned operators on the native axes of a student."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

Codes = tuple[Tensor, Tensor]


def _kernel(features: Tensor) -> Tensor:
    # The Frobenius inner product of two normalized centered kernels is CKA.
    centered = features - features.mean(0)
    gram = centered @ centered.T
    return gram / gram.norm().clamp_min(1e-8)


class YonedaBehavioralProbeEncoder(nn.Module):
    """Encode a fixed, ordered bank of probe responses, with unordered slots."""

    def __init__(self, num_probes: int, d_z: int = 64):
        super().__init__()
        self.num_probes = num_probes
        self.probe = nn.Linear(2 * num_probes + 3, d_z)
        self.pool = nn.Sequential(nn.Linear(d_z, d_z), nn.GELU(), nn.LayerNorm(d_z))
        self.slot = nn.Sequential(
            nn.Linear(2 * num_probes + d_z, d_z), nn.GELU(), nn.LayerNorm(d_z)
        )

    def forward(self, logits: Tensor) -> Codes:
        if logits.ndim != 2 or len(logits) != self.num_probes or logits.size(1) < 2:
            raise ValueError("Expected [num_probes, classes] with at least two slots")
        log_p = F.log_softmax(logits, dim=-1)
        p = log_p.exp()
        contrast = log_p - log_p.mean(1, keepdim=True)
        left, right = _kernel(contrast), _kernel(p)
        entropy = -(p * log_p).sum(1)
        top = p.topk(2, dim=1).values
        health = torch.stack(
            [entropy, top[:, 0] - top[:, 1], (left * right).sum(1)], dim=1
        )
        features = self.probe(torch.cat([left, right, health], dim=1))
        global_code = self.pool(F.gelu(features).mean(0))
        rows = torch.cat([contrast.T, p.T, global_code.expand(p.size(1), -1)], 1)
        return global_code, self.slot(rows)


def _zero_linear(inputs: int, outputs: int) -> nn.Linear:
    layer = nn.Linear(inputs, outputs)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class _Operator(nn.Module):
    """Task-gated learned factors avoid a dense latent-to-matrix projection."""

    def __init__(self, shape: torch.Size, dim: int, max_rank: int):
        super().__init__()
        rows, cols = shape[0], math.prod(shape[1:])
        self.rank = min(max_rank, rows, cols)
        self.left = nn.Parameter(torch.randn(rows, self.rank) / math.sqrt(self.rank))
        self.right = nn.Parameter(torch.randn(cols, self.rank) / math.sqrt(cols))
        self.gates = _zero_linear(dim, rows + self.rank)
        self.input_gate = nn.Linear(dim, self.rank)

    def forward(self, base: Tensor, code: Tensor) -> Tensor:
        scale, gate = self.gates(code).split([len(base), self.rank])
        u = self.left * gate
        v = self.right * (1 + self.input_gate(code).tanh())
        matrix = base.flatten(1) * (1 + scale[:, None]) + u @ v.T
        return matrix.view_as(base)


class CoupledOperatorDecoder(nn.Module):
    """Emit a complete state from a frozen template and behavioral codes.

    Pass the name of the final Linear module for an exchangeable choice head.
    Its initial rows must coincide for both zero residual and equivariance.
    Omit head_name for language models with fixed vocabulary semantics.
    """

    def __init__(
        self,
        student_template: nn.Module,
        d_z: int = 64,
        max_rank: int = 16,
        *,
        head_name: str | None = None,
    ):
        super().__init__()
        if max_rank < 1:
            raise ValueError("Expected a positive rank")
        self.layers = nn.ModuleList()
        self.indices: dict[str, int] = {}
        self.heads: set[str] = set()
        self.scales: set[str] = set()
        if head_name is not None and not isinstance(
            student_template.get_submodule(head_name), nn.Linear
        ):
            raise ValueError("Expected a Linear choice head")
        for name, value in student_template.named_parameters():
            parent, _, field = name.rpartition(".")
            self.indices[name] = len(self.layers)
            self.register_buffer(f"base_{len(self.layers)}", value.detach().clone())
            layer: nn.Module
            if parent == head_name:
                if not torch.equal(value, value[:1].expand_as(value)):
                    raise ValueError("Initialize the choice head with identical rows")
                self.heads.add(name)
                layer = _zero_linear(2 * d_z, value[0].numel())
            elif value.ndim in (2, 4):
                layer = _Operator(value.shape, d_z, max_rank)
            elif value.ndim == 1:
                if field == "weight":
                    self.scales.add(name)
                layer = _zero_linear(d_z, len(value))
            else:
                raise ValueError(f"Unsupported operator shape for {name}")
            self.layers.append(layer)

    def emit_param(self, name: str, global_code: Tensor, slots: Tensor) -> Tensor:
        index = self.indices[name]
        base = getattr(self, f"base_{index}")
        layer = self.layers[index]
        if name in self.heads:
            if len(slots) != len(base):
                raise ValueError("Choice count must match the template head")
            rows = torch.cat([slots, global_code.expand_as(slots)], 1)
            return base + layer(rows).view_as(base)
        if isinstance(layer, _Operator):
            return layer(base, global_code)
        delta = layer(global_code)
        return base * (1 + delta) if name in self.scales else base + delta

    def forward(self, global_code: Tensor, slots: Tensor) -> dict[str, Tensor]:
        return {k: self.emit_param(k, global_code, slots) for k in self.indices}
