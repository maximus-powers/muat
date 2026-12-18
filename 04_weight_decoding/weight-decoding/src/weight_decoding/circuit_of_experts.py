"""Live circuit calibration and native Qwen2 MoE checkpoint construction."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import torch
from torch import Tensor, nn

from .atomic_micro_expert_factorizer import SwiGLU
from .zero_sgd_routers import ridge_readout

if TYPE_CHECKING:
    from transformers import PretrainedConfig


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
    min_boilerplate_skip_rate: float | None = None
    max_specialist_sink_rate: float = 0.25

    def fit(
        self, real_gate: Tensor, boilerplate: Tensor, specialist: Tensor | None = None
    ) -> Tensor:
        """Fit a bias-free sink and check actual top-k slots after casting.

        Give each class equal weight. Target the highest real score on
        boilerplate and the weakest selected real score on specialist rows.
        A single sink in the specialist top-k counts as capture.
        """
        minimum = self.min_boilerplate_skip_rate
        if minimum is None:
            minimum = 1.0 if specialist is None else 0.65
        panels = (boilerplate,) if specialist is None else (boilerplate, specialist)
        if (
            real_gate.ndim != 2
            or not real_gate.numel()
            or not real_gate.is_floating_point()
            or not torch.isfinite(real_gate).all()
            or any(
                x.ndim != 2
                or not len(x)
                or x.size(1) != real_gate.size(1)
                or x.device != real_gate.device
                or not x.is_floating_point()
                or not torch.isfinite(x).all()
                for x in panels
            )
            or type(self.k_max) is not int
            or self.k_max < 1
            or not 0 < self.margin < math.inf
            or not 0 <= minimum <= 1
            or not 0 <= self.max_specialist_sink_rate <= 1
        ):
            raise ValueError("Invalid calibration panels, gate or sink limits")
        x = torch.cat(panels).to(real_gate)
        n = len(boilerplate)
        scores = x.double() @ real_gate.double().T
        boundary = scores.amax(1, keepdim=True)
        if specialist is None:
            sink = ridge_readout(x, boundary + self.margin, ridge=1e-6)
        else:
            k = min(self.k_max, len(real_gate))
            boundary[n:] = scores[n:].topk(k).values[:, -1:]
            sink = self._discriminative_sink(x.double(), boundary, n, minimum)
        sink = sink.to(real_gate)
        combined = torch.cat((real_gate, sink.repeat(self.k_max, 1)))
        logits = x @ combined.T
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite sink logits")
        ids = logits.float().softmax(-1).topk(self.k_max).indices
        sinks = ids >= len(real_gate)
        wins = logits[:n, -1] > logits[:n, : len(real_gate)].amax(1)
        skip = (sinks[:n].all(1) & wins).double().mean()
        if skip < minimum:
            raise ValueError("Insufficient boilerplate skip rate")
        if specialist is not None:
            capture = sinks[n:].any(1).double().mean()
            if capture > self.max_specialist_sink_rate:
                raise ValueError("Excessive specialist sink capture")
        return combined

    def _discriminative_sink(
        self, x: Tensor, boundary: Tensor, n: int, minimum: float
    ) -> Tensor:
        """Rows before n are boilerplate, the rest are specialists."""
        weights = torch.ones_like(boundary)
        weights[n:] = math.sqrt(n / (len(x) - n))
        signs = torch.ones_like(boundary)
        signs[n:] = -1
        # Fit a score baseline and a discriminant in one balanced solve.
        targets = torch.cat((boundary, signs), dim=1)
        fit = ridge_readout(x * weights, targets * weights, ridge=1e-6)
        baseline, direction = fit[0], fit[1]
        # Find the scale needed for each correctly classified row to
        # clear its own top-k boundary by the requested margin.
        gap = signs[:, 0] * (x @ baseline - boundary[:, 0])
        slope = signs[:, 0] * (x @ direction)
        needed = torch.where(slope > 0, (self.margin - gap) / slope, math.inf)
        scale = self.margin
        for values, rate in (
            (needed[:n], minimum),
            (needed[n:], 1 - self.max_specialist_sink_rate),
        ):
            if rate > 0:
                required = float(values.kthvalue(math.ceil(rate * len(values))).values)
                if math.isfinite(required):
                    scale = max(scale, required)
        return (baseline + scale * direction)[None]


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
    inputs. With target_delta, fit the routed readouts on these same rows
    and persist the calibrated layer with save_layer. A native Qwen2 gate
    is memoryless, so export with gamma zero.
    """

    gamma: float = 0.0
    ridge: float = 1e-6

    def _calibrate(
        self, layer: CircuitLayer, x: Tensor, target: Tensor, probs: Tensor, ids: Tensor
    ) -> CircuitLayer:
        """Joint ridge fit of post-routing readouts, including the full partition.

        Each design block consists of one atom's SwiGLU features multiplied
        by its selected probabilities. Fit a correction to the existing
        readouts, so unused experts retain their donor weights. Accumulate
        row Gram matrices without a dense tokens-by-all-wires design.
        """
        if (
            target.shape != x.shape
            or target.device != x.device
            or not target.is_floating_point()
            or not torch.isfinite(target).all()
            or not 0 < self.ridge < math.inf
        ):
            raise ValueError("Expected finite fit residuals and positive damping")
        if not target.count_nonzero():
            atoms = tuple(
                a._replace(down=torch.zeros_like(a.down)) for a in layer.atoms
            )
            return CircuitLayer(atoms, layer.gate)
        gram = x.new_zeros((len(x), len(x)), dtype=torch.double)
        residual = target.to(dtype=torch.double, copy=True)
        blocks: dict[int, tuple[Tensor, Tensor]] = {}
        for i, atom in enumerate(layer.atoms):
            rows, slots = torch.where(ids == i)
            if not len(rows):
                continue
            weights = probs[rows, slots, None].to(x)
            features = atom.features(x[rows]).double() * weights.double()
            blocks[i] = rows, features
            residual.index_add_(0, rows, features @ atom.down.double().T, alpha=-1)
            gram[rows[:, None], rows] += features @ features.T
        scale = gram.diagonal().mean()
        if not 0 < scale < math.inf:
            raise ValueError("No usable routed features for a nonzero target")
        gram.diagonal().add_(self.ridge * scale)
        dual = torch.cholesky_solve(residual, torch.linalg.cholesky(gram))
        calibrated = list(layer.atoms)
        for i, (rows, features) in blocks.items():
            atom = layer.atoms[i]
            down = atom.down.double() + dual[rows].T @ features
            calibrated[i] = atom._replace(down=down.to(atom.down))
        return CircuitLayer(tuple(calibrated), layer.gate)

    @torch.no_grad()
    def compile(
        self,
        hidden: Tensor,
        depth: int,
        *,
        dense_step: Callable[[int, Tensor], tuple[Tensor, Tensor]],
        fit_layer: Callable[[int, Tensor], CircuitLayer | None],
        target_delta: Callable[[int, Tensor], Tensor] | None = None,
        save_layer: Callable[[int, CircuitLayer], None] | None = None,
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
            if target_delta is not None:
                layer = self._calibrate(layer, x, target_delta(index, x), probs, ids)
            if save_layer is not None:
                save_layer(index, layer)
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


def _receiver_options(config: PretrainedConfig) -> dict[str, Any]:
    """Recover the dense model's RoPE settings before building the MoE config."""
    options = config.to_dict()
    raw = {}
    if config.name_or_path:
        path = Path(config.name_or_path) / "config.json"
        if path.is_file():
            raw = json.loads(path.read_text())
            # Qwen2Config clears the window size when sliding attention is off.
            if options["sliding_window"] is None and "sliding_window" in raw:
                options["sliding_window"] = raw["sliding_window"]

    # A Transformers 4 loader can supply its default for a nested-only config.
    theta = getattr(config, "rope_theta", None)
    parameters = options.get("rope_parameters")
    if theta in (None, 10_000.0) and isinstance(parameters, dict):
        theta = parameters.get("rope_theta", theta)
    if theta in (None, 10_000.0):
        theta = raw.get("rope_theta", theta)
    if theta is None or not math.isfinite(theta) or theta <= 0:
        raise ValueError("Expected a positive finite Qwen2 rope_theta")
    options["rope_theta"] = theta
    if isinstance(parameters, dict):
        parameters["rope_theta"] = theta
    return options


def _save_receiver_settings(destination: Path, options: dict[str, Any]) -> None:
    """Keep the native checkpoint readable by both generations of RoPE readers."""
    path = destination / "config.json"
    saved = json.loads(path.read_text())
    saved["sliding_window"] = options["sliding_window"]
    saved["rope_theta"] = options["rope_theta"]
    parameters = saved.get("rope_parameters")
    if isinstance(parameters, dict):
        parameters["rope_theta"] = options["rope_theta"]
        # Transformers 5 folds scaling into rope_parameters. Older readers
        # expect the scaling rule separately from the rotation base.
        if parameters.get("rope_type", "default") != "default":
            saved["rope_scaling"] = {
                key: value for key, value in parameters.items() if key != "rope_theta"
            }
    path.write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n")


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
    options = _receiver_options(cfg)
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
    _save_receiver_settings(destination, options)
