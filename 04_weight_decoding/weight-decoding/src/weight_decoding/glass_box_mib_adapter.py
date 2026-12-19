"""Read and intervene on the addresses actually selected by product keys."""

from __future__ import annotations

import random
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import Tensor

from .multimodal_ultra_circuit import MultimodalUltraCircuitAdapter, State, route
from .omnimodal_hypernetwork import mask_ineligible
from .ultra_circuit_kernels import compacted_ultra_circuit_swiglu
from .vllm_ultra_circuit_plugin import UltraCircuitLayer


@dataclass(frozen=True)
class ActiveAtom:
    layer: int
    index: int
    mass: float
    source_donors: tuple[str, ...]
    ancestral_lineages: tuple[str, ...]
    allowed_suites: tuple[str, ...]


@dataclass(frozen=True)
class NativeReadout:
    atoms: tuple[ActiveAtom, ...]
    circuits: dict[int, tuple[ActiveAtom, ...]]
    sink_mass: float
    excluded_mass: float
    steps: int = 0


@dataclass(frozen=True)
class Faithfulness:
    cpr: float
    cmd: float
    recovery: tuple[float, ...]
    off_target_retention: float


class NativeCircuitGlassBoxMIBAdapter:
    """Measure selected mass per observed token, then use one order for all k."""

    def __init__(
        self, circuit: UltraCircuitLayer | MultimodalUltraCircuitAdapter
    ) -> None:
        layers = (
            [circuit]
            if isinstance(circuit, UltraCircuitLayer)
            else list(circuit.circuits)
        )
        self.layers: dict[int, UltraCircuitLayer] = {
            layer.index: layer for layer in layers
        }
        self.spec = circuit.spec
        if any(i in self.spec.mlp_only_layers for i in self.layers):
            raise ValueError("Dense layers have no active addresses")

    @torch.no_grad()
    def readout(
        self,
        hidden: Tensor | Mapping[int, Tensor],
        budgets: Sequence[int],
        *,
        suite: str | None = None,
    ) -> NativeReadout:
        """Supply the observed MLP inputs by sparse index, in one forward pass."""
        inputs = (
            {next(iter(self.layers)): hidden} if isinstance(hidden, Tensor) else hidden
        )
        if inputs.keys() != self.layers.keys():
            raise ValueError("Missing or extra sparse layer inputs")
        atoms = []
        state: State | None = None
        null = excluded = 0.0
        total = 0
        active = self.spec.active_suite or suite
        for i, layer in self.layers.items():
            h = inputs[i]
            if (
                h.ndim < 1
                or h.size(-1) != self.spec.d_model
                or not h.numel()
                or not torch.isfinite(h).all()
            ):
                raise ValueError("Expected finite hidden vectors")
            x = h.reshape(-1, self.spec.d_model)
            ids, weights, state = route(layer, x, state, suite)
            sink = ids >= self.spec.side**2
            null += float(weights[sink].sum())
            total += len(x)
            if active is not None:
                if not layer.provenance:
                    raise ValueError("Suite requires recorded provenance")
                weights = mask_ineligible(layer.provenance, active, ids, weights)
            # Aggregate only observed slots. No dense expert logits or masks.
            valid = (~sink) & (weights > 0)
            observed, inverse = torch.unique(ids[valid], return_inverse=True)
            masses = weights.new_zeros(len(observed)).scatter_add_(
                0, inverse, weights[valid]
            )
            for index, mass in zip(observed.tolist(), masses.tolist(), strict=True):
                block = next(
                    (b for b in layer.provenance if b.start <= index < b.stop), None
                )
                if active is not None and (
                    block is None or active not in block.clean_suites
                ):
                    excluded += mass
                atoms.append(
                    ActiveAtom(
                        i,
                        index,
                        mass / len(x),
                        block.source_donors if block else (),
                        block.source_lineages if block else (),
                        block.eligible_suites if block else (),
                    )
                )
        atoms.sort(key=lambda a: (-a.mass, a.layer, a.index))
        ks = tuple(budgets)
        if (
            not ks
            or any(type(k) is not int or not 0 <= k <= len(atoms) for k in ks)
            or tuple(sorted(set(ks))) != ks
        ):
            raise ValueError("Budgets must increase within the observed active count")
        return NativeReadout(
            tuple(atoms),
            {k: tuple(atoms[:k]) for k in ks},
            null / total,
            excluded / total,
        )

    @torch.no_grad()
    def causal_variable(
        self,
        layer_index: int,
        hidden: Tensor,
        atoms: Sequence[ActiveAtom],
        *,
        previous: State | None = None,
        suite: str | None = None,
    ) -> Tensor:
        """Return the selected additive response at a language MLP.

        Interchange by adding the source response minus the base response to
        the original output. Use the incoming subkeys for later sparse layers.
        """
        layer = self.layers[layer_index]
        if hidden.size(-1) != self.spec.d_model or (
            self.spec.gamma
            and layer_index != next(iter(self.layers))
            and previous is None
        ):
            raise ValueError("Expected compatible hidden states and incoming momentum")
        x = hidden.reshape(-1, self.spec.d_model)
        ids, weights, _ = route(layer, x, previous, suite)
        active = self.spec.active_suite or suite
        if active is not None:
            if not layer.provenance:
                raise ValueError("Suite requires recorded provenance")
            weights = mask_ineligible(layer.provenance, active, ids, weights)
        keep = ids.new_tensor([a.index for a in atoms if a.layer == layer_index])
        weights = torch.where(torch.isin(ids, keep), weights, 0.0)
        return compacted_ultra_circuit_swiglu(
            x, ids, weights, layer.gate, layer.up, layer.down
        ).reshape_as(hidden)

    def select(
        self,
        readout: NativeReadout,
        *,
        domain: str | None = None,
        donor: str | None = None,
        top_k: int | None = None,
        random_seed: int | None = None,
    ) -> tuple[ActiveAtom, ...]:
        """Random controls draw the same number of equal-width active atoms."""
        if domain is None and donor is None and top_k is None:
            raise ValueError("Specify a domain, donor or rank")
        candidates = tuple(
            a
            for a in readout.atoms
            if (
                domain is None
                or domain in a.allowed_suites
                or domain in a.ancestral_lineages
            )
            and (donor is None or donor in a.source_donors)
        )
        if top_k is not None and (
            type(top_k) is not int or not 0 <= top_k <= len(candidates)
        ):
            raise ValueError("Invalid knockout rank")
        selected = candidates[:top_k]
        if random_seed is None:
            return selected
        return tuple(random.Random(random_seed).sample(readout.atoms, len(selected)))

    @contextmanager
    def knockout_atoms(
        self,
        readout: NativeReadout,
        *,
        domain: str | None = None,
        donor: str | None = None,
        top_k: int | None = None,
        random_seed: int | None = None,
    ) -> Iterator[tuple[ActiveAtom, ...]]:
        """Temporarily zero only the selected down projections on an idle model."""
        chosen = self.select(
            readout, domain=domain, donor=donor, top_k=top_k, random_seed=random_seed
        )
        saved = []
        try:
            with torch.no_grad():
                for atom in chosen:
                    row = self.layers[atom.layer].down[atom.index]
                    saved.append((row, row.clone()))
                    row.zero_()
            yield chosen
        finally:
            with torch.no_grad():
                for row, value in reversed(saved):
                    row.copy_(value)

    @staticmethod
    def faithfulness(
        fractions: Tensor,
        baseline: Tensor,
        patched: Tensor,
        scores: Tensor,
        off_target: Tensor,
        after: Tensor,
        *,
        log_scale: bool = False,
    ) -> Faithfulness:
        """MIB trapezoids on mean margins. Retention is one minus relative L1 drift."""
        if (
            fractions.ndim != 1
            or len(fractions) < 2
            or not (fractions.diff() > 0).all()
            or fractions[0] < 0
            or fractions[-1] > 1
            or (log_scale and fractions[0] == 0)
            or baseline.ndim != 1
            or baseline.shape != patched.shape
            or not baseline.numel()
            or scores.shape != (len(fractions), len(baseline))
            or off_target.shape != after.shape
            or any(
                not torch.isfinite(t).all()
                for t in (fractions, baseline, patched, scores, off_target, after)
            )
        ):
            raise ValueError(
                "Expected aligned margins and increasing circuit fractions"
            )
        gap = baseline.double().mean() - patched.double().mean()
        norm = off_target.double().abs().sum()
        if gap == 0 or norm == 0:
            raise ValueError("Undefined normalization")
        y = (scores.double().mean(1) - patched.double().mean()) / gap
        x = fractions.to(y)
        if log_scale:
            x = x.log()
        return Faithfulness(
            float(torch.trapezoid(y, x)),
            float(torch.trapezoid((1 - y).abs(), x)),
            tuple(y.tolist()),
            1 - float((off_target.double() - after).abs().sum() / norm),
        )
