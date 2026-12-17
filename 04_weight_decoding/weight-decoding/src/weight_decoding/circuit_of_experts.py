"""Live circuit calibration and native Qwen2 MoE checkpoint construction."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NamedTuple

import torch
from torch import Tensor, nn

from .atomic_micro_expert_factorizer import SwiGLU
from .zero_sgd_routers import RidgeMixtureTargetRouter


class DepthPlan(NamedTuple):
    sparse_layers: tuple[int, ...]
    mlp_only_layers: tuple[int, ...]


@dataclass(frozen=True)
class SuperpositionMoEDepthAllocator:
    """All eligible layers must share the same width, count and precision."""

    sparse_count: int

    def select(
        self,
        load: Tensor,
        leverage: Tensor,
        *,
        mode: Literal[
            "highest_load", "uniform", "inverse_lowest_load", "random_mask"
        ] = "highest_load",
        seed: int = 0,
    ) -> DepthPlan:
        if (
            type(self.sparse_count) is not int
            or load.ndim != 1
            or load.shape != leverage.shape
            or not 0 < self.sparse_count <= len(load)
            or any(
                not torch.isfinite(x).all() or (x < 0).any() for x in (load, leverage)
            )
        ):
            raise ValueError("Invalid layer statistics or sparse depth")
        n, k = len(load), self.sparse_count
        if mode == "uniform":
            order = [(2 * i + 1) * n // (2 * k) for i in range(k)]
        elif mode == "random_mask":
            order = torch.randperm(
                n, generator=torch.Generator().manual_seed(seed)
            ).tolist()
        elif mode in ("highest_load", "inverse_lowest_load"):
            order = (
                (load * leverage)
                .argsort(descending=mode == "highest_load", stable=True)
                .tolist()
            )
        else:
            raise ValueError("Unknown depth control")
        sparse = tuple(sorted(order[:k]))
        return DepthPlan(sparse, tuple(i for i in range(n) if i not in sparse))


@dataclass
class PersistentCircuitMomentumBus:
    """One bus per sequence batch with stable token and expert identities."""

    gamma: float
    previous: Tensor | None = None

    def update(self, logits: Tensor) -> Tensor:
        if (
            not 0 <= self.gamma < 1
            or logits.ndim != 2
            or not torch.isfinite(logits).all()
        ):
            raise ValueError("Invalid smoothing factor or logits")
        if self.previous is None:
            self.previous = torch.zeros_like(logits)
        if logits.shape != self.previous.shape:
            raise ValueError("Circuit identities must agree across layers")
        self.previous = self.gamma * self.previous + (1 - self.gamma) * logits
        return self.previous


@dataclass(frozen=True)
class NullSinkDynamicKCalibrator:
    k_max: int
    margin: float = 1.0

    def fit(self, real_gate: Tensor, boilerplate: Tensor) -> Tensor:
        """Fit a bias-free separating row and verify all anchor slots after casting."""
        if (
            real_gate.ndim != 2
            or not real_gate.numel()
            or boilerplate.ndim != 2
            or not len(boilerplate)
            or boilerplate.size(1) != real_gate.size(1)
            or type(self.k_max) is not int
            or not 1 <= self.k_max
            or not 0 < self.margin < math.inf
        ):
            raise ValueError("Invalid anchor or gate geometry")
        scores = boilerplate @ real_gate.T
        target = scores.amax(1, keepdim=True) + self.margin
        sink = RidgeMixtureTargetRouter.fit(boilerplate, target, ridge=1e-6).weight
        combined = torch.cat((real_gate, sink.repeat(self.k_max, 1)))
        ids = (boilerplate @ combined.T).float().softmax(-1).topk(self.k_max).indices
        if (ids < len(real_gate)).any() or not (
            boilerplate @ sink.T > scores.amax(1, keepdim=True)
        ).all():
            raise ValueError("Anchors cannot be separated by the fitted linear gate")
        return combined


@dataclass(frozen=True)
class CircuitLayer:
    """The last k_max rows of gate select zero-output experts."""

    atoms: tuple[SwiGLU, ...]
    gate: Tensor

    @property
    def k_max(self) -> int:
        return len(self.gate) - len(self.atoms)

    def __post_init__(self) -> None:
        if (
            not self.atoms
            or self.gate.ndim != 2
            or self.k_max < 1
            or not self.gate.is_floating_point()
            or not torch.isfinite(self.gate).all()
        ):
            raise ValueError("Expected real atoms followed by sink rows")
        for atom in self.atoms:
            atom.validate()
            shape = (len(self.atoms[0].gate), self.gate.size(1))
            if atom.gate.shape != shape:
                raise ValueError("Inconsistent expert geometry")


class CircuitTrace(NamedTuple):
    hidden: Tensor
    routes: tuple[Tensor, ...]


@dataclass(frozen=True)
class LiveRoutedCircuitCompiler:
    """Stream fit rows through successive dense blocks and sparse corrections.

    dense_step returns the dense post-block stream and the normalized MLP
    inputs. Fit both atoms and gate on those live inputs, persisting each
    layer in the callback. Momentum is an experimental calibration control.
    A native Qwen2 gate is memoryless, so export with gamma zero.
    """

    gamma: float = 0.0

    @torch.no_grad()
    def compile(
        self,
        hidden: Tensor,
        depth: int,
        *,
        dense_step: Callable[[int, Tensor], tuple[Tensor, Tensor]],
        fit_layer: Callable[[int, Tensor], CircuitLayer | None],
    ) -> CircuitTrace:
        if hidden.ndim != 2 or not hidden.numel() or depth < 1:
            raise ValueError("Expected a nonempty token stream and positive depth")
        bus = PersistentCircuitMomentumBus(self.gamma)
        routes: list[Tensor] = []
        for index in range(depth):
            hidden, x = dense_step(index, hidden)
            layer = fit_layer(index, x)
            if layer is None:
                continue
            logits = x @ layer.gate.T
            if self.gamma:
                logits = bus.update(logits)
            probs, ids = logits.float().softmax(-1).topk(layer.k_max)
            routes.append(ids)
            correction = torch.zeros_like(hidden)
            for i, atom in enumerate(layer.atoms):
                rows, slots = torch.where(ids == i)
                if len(rows):
                    weight = probs[rows, slots, None].to(x)
                    correction.index_add_(0, rows, weight * atom(x[rows]))
            hidden = hidden + correction
            del layer
        return CircuitTrace(hidden, tuple(routes))


def mutual_information(left: Tensor, right: Tensor) -> float:
    """Empirical top-choice mutual information in nats on paired token rows."""
    if left.ndim != 1 or not len(left) or left.shape != right.shape:
        raise ValueError("Expected paired choices")
    _, counts = torch.unique(torch.stack((left, right), 1), dim=0, return_counts=True)

    def entropy(hist: Tensor) -> float:
        p = hist.double() / len(left)
        return float(-torch.special.xlogy(p, p).sum())

    return entropy(left.bincount()) + entropy(right.bincount()) - entropy(counts)


def switch_churn(choices: Tensor) -> float:
    """Fraction of adjacent top-choice changes within reasoning sequences."""
    if choices.ndim != 2 or not len(choices) or choices.size(1) < 2:
        raise ValueError("Expected sequences of two or more tokens")
    return float((choices[:, 1:] != choices[:, :-1]).double().mean())


def export_qwen2_moe_circuit_checkpoint(
    source: nn.Module, layers: Mapping[int, CircuitLayer], destination: Path
) -> None:
    """Save the native Transformers Qwen2MoeForCausalLM layout for vLLM.

    A meta skeleton avoids allocating a second full set of parameters.
    Only bias-free linear gate weights can be serialized by the native block.
    """
    from transformers import Qwen2ForCausalLM, Qwen2MoeConfig, Qwen2MoeForCausalLM

    if not isinstance(source, Qwen2ForCausalLM) or not layers:
        raise ValueError("Expected a dense Qwen2 model and at least one sparse layer")
    cfg = source.config
    depth = cfg.num_hidden_layers
    if cfg.hidden_act != "silu" or any(
        type(i) is not int or not 0 <= i < depth for i in layers
    ):
        raise ValueError("Expected SwiGLU and valid layer indices")
    first = next(iter(layers.values()))
    k = first.k_max
    width = len(first.atoms[0].gate)
    for layer in layers.values():
        if (
            layer.k_max != k
            or layer.gate.shape != (len(first.gate), cfg.hidden_size)
            or len(layer.atoms[0].gate) != width
        ):
            raise ValueError("All sparse layers must have matching dimensions")
    options = cfg.to_dict()
    for key in ("model_type", "auto_map", "architectures"):
        options.pop(key, None)
    options.update(
        mlp_only_layers=[i for i in range(depth) if i not in layers],
        decoder_sparse_step=1,
        num_experts=len(first.gate),
        num_experts_per_tok=k,
        norm_topk_prob=False,
        moe_intermediate_size=width,
        shared_expert_intermediate_size=cfg.intermediate_size,
        qkv_bias=True,
    )
    make_config: Callable[..., Qwen2MoeConfig] = Qwen2MoeConfig
    make_model: Callable[[Qwen2MoeConfig], Qwen2MoeForCausalLM] = Qwen2MoeForCausalLM
    with torch.device("meta"):
        target = make_model(make_config(**options))
    expected = set(target.state_dict())
    state = source.state_dict()
    names = ("gate_proj.weight", "up_proj.weight", "down_proj.weight")
    for index, layer in layers.items():
        prefix = f"model.layers.{index}.mlp."
        like = state[prefix + names[0]]
        if like.device.type != "cpu" or not like.is_floating_point():
            raise ValueError("Export from a floating-point CPU checkpoint")
        gate = layer.gate.to(like).contiguous()
        if not torch.isfinite(gate).all():
            raise ValueError("Router projection overflow")
        state[prefix + "gate.weight"] = gate.clone()
        state[prefix + "shared_expert_gate.weight"] = like.new_zeros(
            (1, cfg.hidden_size)
        )
        for name in names:
            base = state.pop(prefix + name)
            shared = 2 * base if name == names[-1] else base
            if not torch.isfinite(shared).all():
                raise ValueError("Shared projection overflow")
            state[prefix + "shared_expert." + name] = shared
        # Transformers 5 packs each layer in memory. save_pretrained restores
        # the individual projection names expected by native checkpoint readers.
        packed = prefix + "experts.gate_up_proj" in expected
        if packed:
            inputs = like.new_zeros((len(gate), 2 * width, cfg.hidden_size))
            outputs = like.new_zeros((len(gate), cfg.hidden_size, width))
            for i, atom in enumerate(layer.atoms):
                inputs[i, :width].copy_(atom.gate)
                inputs[i, width:].copy_(atom.up)
                outputs[i].copy_(atom.down)
            if not torch.isfinite(inputs).all() or not torch.isfinite(outputs).all():
                raise ValueError("Expert projection overflow")
            state[prefix + "experts.gate_up_proj"] = inputs
            state[prefix + "experts.down_proj"] = outputs
            continue
        for i in range(len(layer.gate)):
            for j, name in enumerate(names):
                shape = (cfg.hidden_size, width) if j == 2 else (width, cfg.hidden_size)
                value = (
                    layer.atoms[i][j].to(like).contiguous().clone()
                    if i < len(layer.atoms)
                    else like.new_zeros(shape)
                )
                if not torch.isfinite(value).all():
                    raise ValueError("Expert projection overflow")
                state[f"{prefix}experts.{i}.{name}"] = value
    target.load_state_dict(state, strict=True, assign=True)
    target.generation_config = deepcopy(source.generation_config)
    target.save_pretrained(destination, safe_serialization=True)
