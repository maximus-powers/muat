"""Add sparse residuals to language MLP outputs in a frozen multimodal model."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

from .atomic_micro_expert_factorizer import SwiGLU
from .omnimodal_hypernetwork import (
    AtomBank,
    AtomProvenance,
    DomainScopedCleanDonorRouter,
    OmniModalUniversalHypernetwork,
    StreamingProbeSketchAccumulator,
)
from .ultra_circuit_kernels import (
    compacted_ultra_circuit_swiglu,
    product_key_null_sink_route,
    subkey_momentum_bus_step,
)
from .vllm_ultra_circuit_plugin import UltraCircuitArchitectureSpec, UltraCircuitLayer

State = tuple[Tensor, Tensor]
Clean = Mapping[str, Mapping[str, bool]]
_ARCH = "MultimodalUltraCircuitForConditionalGeneration"


@dataclass(frozen=True)
class MultimodalCircuitCompileConfig:
    active_suite: str
    side: int
    r_atom: int
    k: int
    gamma: float = 0.0
    mlp_only_layers: tuple[int, ...] | None = None

    def layout(self, depth: int) -> tuple[int, ...]:
        dense = self.mlp_only_layers
        if dense is None:
            dense = tuple(range(0, depth, 2))
        if (
            not self.active_suite.strip()
            or depth < 2
            or len(dense) != (depth + 1) // 2
            or any(type(x) is not int for x in (self.side, self.r_atom, self.k, *dense))
        ):
            raise ValueError("Require a named suite and half the language layers dense")
        return dense


@dataclass(frozen=True)
class DonorAtoms:
    """One contiguous clean block with a shared product-key coordinate system."""

    bank: AtomBank
    provenance: AtomProvenance

    @classmethod
    @torch.no_grad()
    def from_probes(
        cls,
        provenance: AtomProvenance,
        probes: Iterable[tuple[str, str, Tensor, Tensor]],
        *,
        split: str,
        prior: AtomBank | None = None,
        hypernetwork: OmniModalUniversalHypernetwork | None = None,
        operators: Tensor | None = None,
        tags: Tensor | None = None,
        sketches: Tensor | None = None,
        damping: float = 1e-3,
    ) -> DonorAtoms:
        """Stream (modality, stratum, hidden, response) batches for this block.

        Use the learned prior or supply local gate, down and routing weights.
        For analytical retrieval, fit the up response and truncate its
        singular spectrum at relative tolerance 1e-6. The nonlinear gate
        and output projection stay in donor coordinates.
        """
        if split != "train" or (prior is None) == (hypernetwork is None):
            raise ValueError("Require training probes and exactly one prior")
        count = provenance.stop - provenance.start
        sketch = None
        seen = set()
        for modality, stratum, x, y in probes:
            if modality not in {"visual", "text"} or x.ndim != 2 or y.ndim != 3:
                raise ValueError("Invalid modality or probe dimensions")
            seen.add(modality)
            if sketch is None:
                sketch = StreamingProbeSketchAccumulator(x.size(1), count, y.size(2))
            sketch.update(stratum, x, y)
        if sketch is None or len(seen) != 2 or not all(sketch.counts.values()):
            raise ValueError("Require visual and text probes")
        if hypernetwork is not None:
            if operators is None or tags is None or sketches is None:
                raise ValueError("Missing tagged donor operators")
            ref = next(hypernetwork.parameters())
            latent = hypernetwork.condition(
                sketch.summary(hypernetwork.d_latent).to(ref),
                operators.to(ref.device),
                tags.to(ref.device),
                sketches.to(ref),
            )
            return cls(
                hypernetwork.forward(
                    latent, start=provenance.start, stop=provenance.stop
                ),
                provenance,
            )
        assert prior is not None
        fitted = sketch.solve_layer_atoms(damping)
        if fitted.shape != prior.up.shape:
            raise ValueError("Probe and donor dimensions differ")
        u, s, vh = torch.linalg.svd(fitted, full_matrices=False)
        s = s.masked_fill(s <= s.amax(dim=1, keepdim=True) * 1e-6, 0.0)
        up = ((u * s.unsqueeze(1)) @ vh).to(prior.up)
        return cls(prior._replace(up=up), provenance)


def _language_layers(model: nn.Module) -> list[nn.Module]:
    for path in (
        "model.language_model.layers",
        "language_model.model.layers",
        "language_model.layers",
    ):
        try:
            layers = model.get_submodule(path)
        except AttributeError:
            continue
        if isinstance(layers, nn.ModuleList) and all(
            isinstance(getattr(m, "mlp", None), nn.Module) for m in layers
        ):
            return list(layers)
    raise ValueError("Missing language backbone MLPs")


def route(
    layer: UltraCircuitLayer,
    x: Tensor,
    previous: State | None,
    suite: str | None = None,
) -> tuple[Tensor, Tensor, State]:
    """Compute the same product keys for an observed or an intervened pass."""
    active = layer.spec.active_suite
    if active is not None and suite not in (None, active):
        raise ValueError("Cannot override the compiled suite")
    state = subkey_momentum_bus_step(
        x.float() @ layer.left.float().T,
        x.float() @ layer.right.float().T,
        previous,
        layer.spec.gamma,
    )
    ids, p = product_key_null_sink_route(
        x, layer.left, layer.right, layer.sinks, layer.spec.k, state=state
    )
    return ids, p, state


class MultimodalUltraCircuitAdapter(nn.Module):
    """A removable sidecar. The upstream model owns every dense operation."""

    def __init__(
        self,
        spec: UltraCircuitArchitectureSpec,
        layers: Sequence[UltraCircuitLayer],
        clean: Clean,
    ) -> None:
        super().__init__()
        if not spec.active_suite or not layers:
            raise ValueError("Missing suite or sparse layers")
        self.spec = spec
        expected = tuple(i for i in range(spec.layers) if i not in spec.mlp_only_layers)
        if tuple(m.index for m in layers) != expected or any(
            m.spec != spec for m in layers
        ):
            raise ValueError("Incomplete or inconsistent circuit stack")
        self.layers = nn.ModuleList(layers)
        self.clean = {d: dict(screens) for d, screens in clean.items()}
        self.handles: list[RemovableHandle] = []
        self._state: ContextVar[State | None] = ContextVar("subkeys", default=None)
        for layer in layers:
            router = DomainScopedCleanDonorRouter(spec.side, layer.provenance, clean)
            ids = torch.arange(spec.side**2 + spec.k, device=layer.left.device)
            eligible = router.mask(
                spec.active_suite, ids, torch.ones_like(ids, dtype=torch.bool)
            )
            layer.register_buffer("eligible", eligible.bool(), persistent=False)

    @property
    def circuits(self) -> tuple[UltraCircuitLayer, ...]:
        return tuple(cast(UltraCircuitLayer, m) for m in self.layers)

    def attach(self, model: nn.Module) -> None:
        layers = _language_layers(model)
        if self.handles or len(layers) != self.spec.layers:
            raise ValueError("Already attached or incompatible depth")
        try:
            for layer in self.circuits:
                mlp = layers[layer.index].get_submodule("mlp")
                ref = next(mlp.parameters(), None)
                if ref is not None:
                    layer.to(device=ref.device)
                self.handles.append(mlp.register_forward_hook(self._hook(layer)))
        except Exception:
            self.remove()
            raise

    def _hook(
        self, layer: UltraCircuitLayer
    ) -> Callable[[nn.Module, tuple[Tensor, ...], Tensor], Tensor]:
        def residual(
            module: nn.Module, args: tuple[Tensor, ...], output: Tensor
        ) -> Tensor:
            if not self.spec.k:
                return output
            if args[0].size(-1) != self.spec.d_model or output.shape != args[0].shape:
                raise ValueError("Language MLP does not match the circuit width")
            x = args[0].reshape(-1, self.spec.d_model)
            prior = None if layer is self.layers[0] else self._state.get()
            ids, p, state = route(layer, x, prior)
            self._state.set(None if layer is self.layers[-1] else state)
            weights = torch.where(layer.get_buffer("eligible")[ids], p, 0.0)
            change = compacted_ultra_circuit_swiglu(
                x, ids, weights, layer.gate, layer.up, layer.down
            )
            return output + change.reshape_as(output).to(output)

        return residual

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self._state.set(None)

    def save(self, path: str | Path) -> None:
        """Persist only expert tensors, provenance, eligibility and placement."""
        torch.save(
            dict(
                spec=self.spec.checkpoint_config(),
                clean=self.clean,
                layers=[
                    {key: layer.get_buffer(key) for key in (*AtomBank._fields, "sinks")}
                    for layer in self.layers
                ],
            ),
            path,
        )

    @classmethod
    def load(cls, model: nn.Module, path: str | Path) -> MultimodalUltraCircuitAdapter:
        data = torch.load(path, weights_only=True, map_location="cpu")
        spec = UltraCircuitArchitectureSpec.from_config(data["spec"])
        if not spec.active_suite:
            raise ValueError("Missing active suite")
        config = MultimodalCircuitCompileConfig(
            spec.active_suite,
            spec.side,
            spec.r_atom,
            spec.k,
            spec.gamma,
            spec.mlp_only_layers,
        )
        config.layout(spec.layers)
        layers = [
            _layer(
                spec, i, AtomBank(*(row[key] for key in AtomBank._fields)), row["sinks"]
            )
            for i, row in zip(
                (i for i in range(spec.layers) if i not in spec.mlp_only_layers),
                data["layers"],
                strict=True,
            )
        ]
        adapter = cls(spec, layers, data["clean"])
        adapter.attach(model)
        return adapter


def _layer(
    spec: UltraCircuitArchitectureSpec, i: int, bank: AtomBank, sinks: Tensor
) -> UltraCircuitLayer:
    if any(
        not t.is_floating_point()
        or not torch.isfinite(t).all()
        or t.device != bank.gate.device
        for t in (*bank, sinks)
    ):
        raise ValueError("Expected finite colocated atom weights")
    # The original MLP already supplies the dense path, so allocate no copy.
    empty = bank.gate.new_empty((0, spec.d_model))
    return UltraCircuitLayer(
        spec,
        i,
        SwiGLU(empty, empty, empty.T),
        AtomBank(*(t.detach().contiguous() for t in bank)),
        sinks.detach(),
    )


def compile_multimodal_ultra_circuit(
    model: nn.Module,
    config: MultimodalCircuitCompileConfig,
    banks: Mapping[int, Sequence[DonorAtoms]],
    clean: Clean,
    *,
    sinks: Mapping[int, Tensor] | None = None,
) -> MultimodalUltraCircuitAdapter:
    """Bind per-suite blocks in address order. Keys are shared across blocks."""
    depth = len(_language_layers(model))
    dense = config.layout(depth)
    indices = [i for i in range(depth) if i not in dense]
    if (
        set(banks) != set(indices)
        or not all(banks.values())
        or (sinks is not None and set(sinks) != set(indices))
    ):
        raise ValueError("Supply exactly the sparse language layers")
    width = banks[indices[0]][0].bank.left.size(1)
    provenance = tuple(
        tuple(item.provenance for item in banks.get(i, ())) for i in range(depth)
    )
    spec = UltraCircuitArchitectureSpec(
        depth,
        width,
        config.side,
        config.r_atom,
        config.k,
        config.gamma,
        dense,
        provenance,
        config.active_suite,
    )
    layers = []
    for i in indices:
        first = banks[i][0].bank
        for item in banks[i]:
            count = item.provenance.stop - item.provenance.start
            if (
                any(len(t) != count for t in item.bank[:3])
                or not torch.equal(item.bank.left, first.left)
                or not torch.equal(item.bank.right, first.right)
            ):
                raise ValueError("Mismatched provenance spans or product keys")
        gate, up, down = (
            torch.cat([part.bank[j] for part in banks[i]]) for j in range(3)
        )
        bank = AtomBank(gate, up, down, first.left, first.right)
        null = first.left.new_zeros(config.k, width) if sinks is None else sinks[i]
        layers.append(_layer(spec, i, bank, null))
    adapter = MultimodalUltraCircuitAdapter(spec, layers, clean)
    adapter.attach(model)
    return adapter


def register() -> bool:
    """Load a saved sidecar in single-device eager vLLM.

    Set hf_overrides to {"architectures": ["MultimodalUltraCircuitForConditionalGeneration"],
    "muat_circuit": "/path/to/circuit.pt"} on the original multimodal checkpoint.
    Hugging Face callers can instead use MultimodalUltraCircuitAdapter.load.
    """
    try:
        registry = import_module("vllm").ModelRegistry
    except ModuleNotFoundError as exc:
        if exc.name != "vllm":
            raise
        return False
    if _ARCH not in registry.get_supported_archs():
        registry.register_model(_ARCH, __name__ + ":" + _ARCH)
    return True


def __getattr__(name: str) -> Any:
    if name != _ARCH:
        raise AttributeError(name)
    base = import_module(
        "vllm.model_executor.models.qwen2_5_vl"
    ).Qwen2_5_VLForConditionalGeneration

    def initialize(self: nn.Module, *, vllm_config: Any, prefix: str = "") -> None:
        base.__init__(self, vllm_config=vllm_config, prefix=prefix)
        path = vllm_config.model_config.hf_config.muat_circuit
        self.circuit_adapter = MultimodalUltraCircuitAdapter.load(self, path)

    model = type(_ARCH, (base,), {"__init__": initialize, "__module__": __name__})
    globals()[name] = model
    return model
