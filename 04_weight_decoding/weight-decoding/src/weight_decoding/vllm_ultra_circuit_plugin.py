"""Optional vLLM registry entry and inference-time circuit layer."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from importlib import import_module
from threading import Lock
from typing import Any

import torch
from torch import Tensor, nn

from .atomic_micro_expert_factorizer import SwiGLU
from .omnimodal_hypernetwork import AtomBank, AtomProvenance, mask_ineligible
from .ultra_circuit_kernels import (
    compacted_ultra_circuit_swiglu,
    product_key_null_sink_route,
    subkey_momentum_bus_step,
)

_ARCH = "UltraCircuitForCausalLM"
_registry: object | None = None
_mutex = Lock()


def register() -> bool:
    """Register by import string so discovery does not initialize CUDA."""
    global _registry
    try:
        registry = import_module("vllm").ModelRegistry
    except ModuleNotFoundError as exc:
        if exc.name != "vllm":
            raise
        return False
    with _mutex:
        if registry is not _registry:
            registry.register_model(_ARCH, __name__ + ":" + _ARCH)
            _registry = registry
    return True


def registration_status() -> tuple[str, bool]:
    return _ARCH, _registry is not None


def _coverage(blocks: Sequence[AtomProvenance], experts: int) -> None:
    end = 0
    for block in blocks:
        if block.start != end or not block.source_lineages:
            raise ValueError("Incomplete block provenance")
        end = block.stop
    if end != experts:
        raise ValueError("Missing provenance")


@dataclass(frozen=True)
class UltraCircuitArchitectureSpec:
    layers: int = 80
    d_model: int = 3584
    side: int = 64
    r_atom: int = 32
    k: int = 8
    gamma: float = 0.0
    mlp_only_layers: tuple[int, ...] = tuple(range(0, 80, 2))
    provenance: tuple[tuple[AtomProvenance, ...], ...] = ()
    active_suite: str | None = None

    def __post_init__(self) -> None:
        if (
            min(self.layers, self.d_model, self.side, self.r_atom) < 1
            or not 0 <= self.k <= min(16, self.side)
            or not 0 <= self.gamma < 1
            or tuple(sorted(set(self.mlp_only_layers))) != self.mlp_only_layers
            or any(i < 0 or i >= self.layers for i in self.mlp_only_layers)
        ):
            raise ValueError("Invalid circuit layout")

        if self.provenance:
            if len(self.provenance) != self.layers:
                raise ValueError("Expected one provenance entry per layer")
            for i, blocks in enumerate(self.provenance):
                _coverage(blocks, 0 if i in self.mlp_only_layers else self.side**2)
        if self.active_suite is not None and (
            not self.active_suite or (self.total_experts and not self.provenance)
        ):
            raise ValueError("Active suite requires provenance")

    def checkpoint_config(self) -> dict[str, Any]:
        """JSON-compatible Hugging Face fields with individually hashed blocks."""
        return dict(
            num_hidden_layers=self.layers,
            hidden_size=self.d_model,
            side=self.side,
            r_atom=self.r_atom,
            k=self.k,
            gamma=self.gamma,
            mlp_only_layers=list(self.mlp_only_layers),
            active_suite=self.active_suite,
            provenance=[
                [json.loads(b.serialize()) for b in blocks]
                for blocks in self.provenance
            ],
        )

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> UltraCircuitArchitectureSpec:
        try:
            provenance = tuple(
                tuple(AtomProvenance.deserialize(json.dumps(b)) for b in blocks)
                for blocks in config.get("provenance", ())
            )
        except (KeyError, TypeError) as exc:
            raise ValueError("Invalid checkpoint provenance") from exc
        return cls(
            config["num_hidden_layers"],
            config["hidden_size"],
            config["side"],
            config["r_atom"],
            config["k"],
            config["gamma"],
            tuple(config["mlp_only_layers"]),
            provenance,
            config.get("active_suite"),
        )

    @property
    def total_experts(self) -> int:
        return (self.layers - len(self.mlp_only_layers)) * self.side**2

    @property
    def expert_parameters(self) -> int:
        return 3 * self.d_model * self.r_atom * self.total_experts


class UltraCircuitLayer(nn.Module):
    """Frozen dense highway with optional additive, provenance-bound circuits."""

    shared_gate: Tensor
    shared_up: Tensor
    shared_down: Tensor
    shared_logit: Tensor
    gate: Tensor
    up: Tensor
    down: Tensor
    left: Tensor
    right: Tensor
    sinks: Tensor

    def __init__(
        self,
        spec: UltraCircuitArchitectureSpec,
        index: int,
        shared: SwiGLU,
        bank: AtomBank | None = None,
        sinks: Tensor | None = None,
        provenance: Sequence[AtomProvenance] = (),
    ) -> None:
        super().__init__()
        self.spec = spec
        self.index = index
        d, r, e = spec.d_model, spec.r_atom, spec.side**2
        if (
            not 0 <= index < spec.layers
            or (index in spec.mlp_only_layers) != (bank is None)
            or shared.up.shape != shared.gate.shape
            or shared.down.T.shape != shared.gate.shape
            or shared.gate.size(1) != d
        ):
            raise ValueError("Invalid highway or layer placement")
        recorded = spec.provenance[index] if spec.provenance else ()
        if recorded and provenance and recorded != tuple(provenance):
            raise ValueError("Conflicting layer provenance")
        self.provenance = recorded or tuple(provenance)
        self.register_buffer("shared_gate", shared.gate)
        self.register_buffer("shared_up", shared.up)
        self.register_buffer("shared_down", 2 * shared.down)
        self.register_buffer("shared_logit", shared.down.new_zeros(()))
        if bank is not None:
            if (
                sinks is None
                or sinks.shape != (spec.k, d)
                or bank.gate.shape != (e, r, d)
                or bank.up.shape != (e, r, d)
                or bank.down.shape != (e, d, r)
                or bank.left.shape != (spec.side, d)
                or bank.right.shape != (spec.side, d)
            ):
                raise ValueError("Invalid expert or router shape")
            for name, value in zip(AtomBank._fields, bank, strict=True):
                self.register_buffer(name, value)
            self.register_buffer("sinks", sinks)
            if self.provenance:
                _coverage(self.provenance, e)
        elif self.provenance or sinks is not None:
            raise ValueError("Dense layer has no circuits")

    def shared_expert(self, x: Tensor) -> Tensor:
        return torch.sigmoid(self.shared_logit) * SwiGLU(
            self.shared_gate, self.shared_up, self.shared_down
        )(x)

    def forward(
        self,
        x: Tensor,
        previous: tuple[Tensor, Tensor] | None = None,
        *,
        suite: str | None = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor] | None]:
        base = self.shared_expert(x)
        if self.index in self.spec.mlp_only_layers:
            return base, previous
        if self.spec.active_suite is not None:
            if suite is not None and suite != self.spec.active_suite:
                raise ValueError("Cannot override active suite")
            suite = self.spec.active_suite
        if suite is not None and not self.provenance:
            raise ValueError("Suite evaluation requires provenance")
        state = subkey_momentum_bus_step(
            x.float() @ self.left.float().T,
            x.float() @ self.right.float().T,
            previous,
            self.spec.gamma,
        )
        ids, p = product_key_null_sink_route(
            x, self.left, self.right, self.sinks, self.spec.k, state=state
        )
        if suite is not None:
            p = mask_ineligible(self.provenance, suite, ids, p)
        return base + compacted_ultra_circuit_swiglu(
            x, ids, p, self.gate, self.up, self.down
        ), state

    def provenance_manifest(self) -> tuple[str, ...]:
        return tuple(b.serialize() for b in self.provenance)


def validate_vllm_retention_witness(
    witness: Mapping[str, object],
    *,
    max_tokens: int,
    eos_token_ids: Sequence[int],
    vocab_size: int | None = None,
) -> tuple[int, int]:
    """Return total and distinct four-gram counts after stripping terminal EOS."""
    ids = witness.get("token_ids")
    stopped = witness.get("stopped_on_eos")
    reason = witness.get("finish_reason")
    if (
        type(max_tokens) is not int
        or not isinstance(ids, (list, tuple))
        or not 0 < len(ids) <= max_tokens
        or any(
            type(i) is not int or i < 0 or (vocab_size is not None and i >= vocab_size)
            for i in ids
        )
        or not eos_token_ids
        or any(type(i) is not int or i < 0 for i in eos_token_ids)
    ):
        raise ValueError("Invalid token sequence")
    eos = ids[-1] in eos_token_ids
    if any(i in eos_token_ids for i in ids[:-1]) or not (
        (stopped is True and reason == "stop" and eos)
        or (stopped is False and reason == "length" and len(ids) == max_tokens)
    ):
        raise ValueError("Inconsistent EOS boundary")
    core = ids[:-1] if eos else ids
    total = max(len(core) - 3, 0)
    distinct = len({tuple(core[i : i + 4]) for i in range(total)})
    for name, value in (("total_4grams", total), ("unique_4grams", distinct)):
        if name in witness and (
            type(witness[name]) is not int or witness[name] != value
        ):
            raise ValueError("Inconsistent four-gram counts")
    return total, distinct


class UltraCircuitForCausalLM(nn.Module):
    """Single-device vLLM adapter for PrintedModel.tensors() checkpoints."""

    def __init__(self, *, vllm_config: object, prefix: str = "") -> None:
        super().__init__()
        config = getattr(vllm_config, "model_config").hf_config
        self.spec = UltraCircuitArchitectureSpec.from_config(vars(config))
        self.ancestral_lineages = tuple(getattr(config, "ancestral_lineages", ()))
        self.ancestral_donors = tuple(getattr(config, "ancestral_donors", ()))
        self.heads = config.num_attention_heads
        self.groups = config.num_key_value_heads
        d = config.hidden_size
        h = d // self.heads
        if d % (2 * self.heads) or self.heads % self.groups:
            raise ValueError("Invalid rotary head dimensions")
        try:
            attention = import_module("vllm.model_executor.layers.attention").Attention
        except ModuleNotFoundError:
            attention = import_module("vllm.attention").Attention
        self.attention = nn.ModuleList(
            attention(
                self.heads,
                h,
                h**-0.5,
                num_kv_heads=self.groups,
                cache_config=getattr(vllm_config, "cache_config"),
                prefix=f"{prefix}layers.{i}.attention",
            )
            for i in range(self.spec.layers)
        )
        self.register_buffer("_placement", torch.empty(0), persistent=False)
        self.weights = nn.ParameterDict()

    def load_weights(self, weights: Iterable[tuple[str, Tensor]]) -> set[str]:
        names = set()
        device = self.get_buffer("_placement").device
        for name, t in weights:
            self.weights[name.replace(".", "_")] = nn.Parameter(
                t.to(device), requires_grad=False
            )
            names.add(name)
        return names

    def embed_input_ids(self, input_ids: Tensor) -> Tensor:
        emb: Tensor = self.weights["embedding"][input_ids]
        return emb

    def forward(
        self,
        input_ids: Tensor,
        positions: Tensor,
        intermediate_tensors: object | None = None,
        inputs_embeds: Tensor | None = None,
        *,
        suite: str | None = None,
    ) -> Tensor:
        from .from_scratch_model_printer import Attention, _norm, project_heads

        x = self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        state = None
        for i, attention in enumerate(self.attention):

            def weight(name: str, index: int = i) -> Tensor:
                value: Tensor = self.weights[f"{index}_{name}"]
                return value

            a = Attention(*(weight(name) for name in Attention._fields))
            q, k, v = project_heads(_norm(x, weight("input_norm")), a, positions)
            y = attention(q.flatten(1), k.flatten(1), v.flatten(1))
            x = x + y @ a.o.flatten(0, 1)
            sparse = i not in self.spec.mlp_only_layers
            shared = SwiGLU(*(weight(name) for name in SwiGLU._fields))
            bank = (
                AtomBank(*(weight("atoms_" + name) for name in AtomBank._fields))
                if sparse
                else None
            )
            layer = UltraCircuitLayer(
                self.spec, i, shared, bank, weight("sinks") if sparse else None
            )
            delta, state = layer(_norm(x, weight("post_norm")), state, suite=suite)
            x = x + delta
        return _norm(x, self.weights["final_norm"])

    def compute_logits(
        self, hidden_states: Tensor, sampling_metadata: object | None = None
    ) -> Tensor:
        logits: Tensor = hidden_states @ self.weights["unembedding"].T
        return logits
