"""Screen functional donor panels and fit receiver-side dense or sparse edits."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from behavioral_algebra.pareto import NaturalStopMetrics, natural_stop_dual_veto
from behavioral_algebra.universal_omni_latent_atlas import (
    EligibilityMask,
    UniversalOmniLatentAtlas,
)
from behavioral_algebra.vertex_champion_and_mink_gate import (
    project_onto_receiver_superposition_cone,
)
from numpy.typing import ArrayLike
from torch import Tensor, nn

from .adaptive_sweep_controller import AdaptiveSweepController
from .atomic_micro_expert_factorizer import (
    AtomicMicroExpertFactorizer,
    LayerInputs,
    SpecialistDelta,
    SwiGLU,
)
from .circuit_of_experts import (
    CircuitLayer,
    DepthPlan,
    LiveRoutedCircuitCompiler,
    NullSinkDynamicKCalibrator,
    SuperpositionMoEDepthAllocator,
    export_qwen2_moe_circuit_checkpoint,
)
from .zero_sgd_routers import (
    PEERProductKeyRouter,
    ShrinkageMahalanobisLDARouter,
    ridge_readout,
)


def _panel(x: Tensor) -> Tensor:
    if (
        x.device.type != "cpu"
        or x.ndim != 2
        or not x.numel()
        or not x.is_floating_point()
        or not torch.isfinite(x).all()
    ):
        raise ValueError("Expected a finite floating-point CPU panel")
    return x.double()


@dataclass(frozen=True)
class DonorResponse:
    """Fit responses in receiver units or with separate paired calibration rows.

    The optional pair maps donor outputs to receiver wires. Neither model
    size nor species implies a correspondence between hidden channels.
    """

    family: str
    billions: float
    responses: Tensor
    bridge: tuple[Tensor, Tensor] | None = None
    source: Literal["wild", "frontier"] = "frontier"

    def __post_init__(self) -> None:
        if (
            not self.family.strip()
            or not 0.5 <= self.billions <= 671
            or self.source not in ("wild", "frontier")
        ):
            raise ValueError("Expected a donor family, supported size and source")

    def in_receiver(self, receiver: Tensor, ridge: float) -> Tensor:
        y = _panel(self.responses)
        if self.bridge is not None:
            donor, base = map(_panel, self.bridge)
            if donor.size(1) != y.size(1) or base.size(1) != receiver.size(1):
                raise ValueError("Calibration widths disagree with the response panels")
            y = y @ ridge_readout(donor, base, ridge).T
        if y.shape != receiver.shape:
            raise ValueError("Expected paired fit rows in receiver coordinates")
        return y


@dataclass(frozen=True)
class HarvestedMixture:
    checkpoints: tuple[str, ...]
    specialists: tuple[SpecialistDelta, ...]
    weights: Tensor
    response_delta: Tensor


@dataclass(frozen=True)
class CircuitFit:
    """One layer of the unedited receiver trajectory, with fit-only labels."""

    base: SwiGLU
    hidden: Tensor
    mixture: HarvestedMixture
    labels: Tensor
    boilerplate: Tensor


@dataclass(frozen=True)
class RetentionPanel:
    baseline: NaturalStopMetrics
    edited: NaturalStopMetrics
    perplexity_ratio: float


@dataclass(frozen=True)
class OmniModalAtlasDonorHarvester:
    ridge: float = 1e-3
    top_k: int = 8
    sparse_fraction: float = 0.5
    router: Literal["peer", "shrinkage"] = "peer"
    k_max: int = 8
    low_baseline_max_repetition_delta: float = 0.0015

    def __post_init__(self) -> None:
        if (
            not 0 < self.ridge < math.inf
            or type(self.top_k) is not int
            or self.top_k < 1
            or not 0 < self.sparse_fraction < 1
            or self.router not in ("peer", "shrinkage")
            or type(self.k_max) is not int
            or not 1 <= self.k_max <= 64
            or not 0 <= self.low_baseline_max_repetition_delta <= 1
        ):
            raise ValueError("Invalid harvest or circuit settings")

    def sweep_controller(self) -> AdaptiveSweepController:
        """Selection uses development data only. Final retention stays separate."""
        return AdaptiveSweepController(
            low_baseline_max_repetition_delta=self.low_baseline_max_repetition_delta
        )

    @torch.no_grad()
    def harvest(
        self,
        atlas: UniversalOmniLatentAtlas,
        target_z: ArrayLike,
        suite: str,
        eligibility_mask: EligibilityMask,
        donors: Mapping[str, DonorResponse],
        *,
        receiver: Tensor,
        target_delta: Tensor,
        rays: Tensor,
    ) -> HarvestedMixture:
        """All panels use identical fit-row order. Fit signed ridge coefficients.

        A signed linear combination can leave the cone, so project the final
        mixture again. No donor is loaded from a benchmark score or label.
        """
        base, goal, cone = map(_panel, (receiver, target_delta, rays))
        if base.shape != goal.shape or cone.size(0) != base.size(1):
            raise ValueError("Incompatible target or cone")
        candidates = atlas.retrieve_clean_pareto_donors(
            target_z, suite, eligibility_mask, self.top_k
        )
        if not goal.count_nonzero():
            return HarvestedMixture(
                (), (), base.new_empty(0), torch.zeros_like(receiver)
            )
        if not candidates:
            raise ValueError("No eligible donors for the requested suite")
        specialists = []
        columns = []
        for name in candidates:
            if (
                name not in donors
                or eligibility_mask.get(name, {}).get(suite) is not True
            ):
                raise ValueError("Missing or ineligible donor response")
            donor = donors[name]
            residual = donor.in_receiver(base, self.ridge) - base
            projected = project_onto_receiver_superposition_cone(residual, cone)
            specialists.append(
                SpecialistDelta(
                    source=donor.source,
                    mink_clean=True,
                    cone_projected=True,
                    response_delta=projected,
                )
            )
            columns.append(projected.flatten())
        design = torch.stack(columns, 1)
        weights = ridge_readout(design, goal.reshape(-1, 1), self.ridge).flatten()
        delta = project_onto_receiver_superposition_cone(
            (design @ weights).reshape_as(base), cone
        )
        return HarvestedMixture(candidates, tuple(specialists), weights, delta)

    @torch.no_grad()
    def dense(
        self,
        base: SwiGLU,
        fit: Tensor,
        mixture: HarvestedMixture,
        *,
        extra_width: int = 0,
    ) -> SwiGLU:
        """Track A keeps shape. Track B1 clones high-load wires before fitting.

        Splitting each outgoing column equally preserves the starting function.
        Different layers may request different budgets. No edit returns the
        original layer, even if a widening budget was supplied.
        """
        base.validate()
        x, delta = map(_panel, (fit, mixture.response_delta))
        if (
            type(extra_width) is not int
            or not 0 <= extra_width <= len(base.gate)
            or x.size(1) != base.gate.size(1)
            or x.shape != delta.shape
        ):
            raise ValueError("Invalid fit rows or expansion width")
        if not delta.count_nonzero():
            return base
        gate, up, down = base
        features = base.features(x.to(gate)).double()
        if extra_width:
            load = features.norm(dim=0) * down.double().norm(dim=0)
            ids = load.argsort(descending=True, stable=True)[:extra_width]
            gate = torch.cat((gate, gate[ids]))
            up = torch.cat((up, up[ids]))
            down = down.clone()
            down[:, ids] /= 2
            down = torch.cat((down, down[:, ids]), 1)
            features = torch.cat((features, features[:, ids]), 1)
        result = SwiGLU(
            gate,
            up,
            (down.double() + ridge_readout(features, delta, self.ridge)).to(down),
        )
        result.validate()
        return result

    def placement(self, load: Tensor, leverage: Tensor) -> DepthPlan:
        if load.ndim != 1 or len(load) < 2:
            raise ValueError("Require both sparse and pure dense layers")
        count = max(1, min(len(load) - 1, round(self.sparse_fraction * len(load))))
        return SuperpositionMoEDepthAllocator(count).select(load, leverage)

    def native_gate(self, hidden: Tensor, labels: Tensor) -> Tensor:
        """Materialize exact product keys or distill affine LDA to a native gate."""
        _panel(hidden)
        if self.router == "peer":
            peer = PEERProductKeyRouter.fit(hidden, labels)
            m = len(peer.left)
            return torch.cat(
                (peer.left.repeat_interleave(m, 0), peer.right.repeat(m, 1)), dim=1
            )
        lda = ShrinkageMahalanobisLDARouter.fit(hidden, labels, ridge=self.ridge)
        return ridge_readout(hidden, lda.logits(hidden), self.ridge).to(hidden)

    @torch.no_grad()
    def compile_myopic(
        self,
        load: Tensor,
        leverage: Tensor,
        base_stream: Callable[[int], CircuitFit],
        *,
        factorizer: AtomicMicroExpertFactorizer = AtomicMicroExpertFactorizer(),
    ) -> dict[int, CircuitLayer]:
        """Track C fits sparse layers independently on the original base stream.

        No routed edit feeds the next layer. Pure dense and zero-edit layers
        stay out of the dictionary passed to the native checkpoint exporter.
        """
        if factorizer.mode != "obs_svd":
            raise ValueError("Expected OBS-SVD atoms")
        layers: dict[int, CircuitLayer] = {}
        for index in self.placement(load, leverage).sparse_layers:
            panel = base_stream(index)
            x, mix = panel.hidden, panel.mixture
            if _panel(mix.response_delta).shape != _panel(x).shape:
                raise ValueError("Expected a residual per fit row")
            if not mix.response_delta.count_nonzero():
                continue
            layer = LayerInputs(panel.base, torch.eye(x.size(1)), mix.specialists, x)
            atoms = factorizer.factorize(layer).atoms
            real = self.native_gate(x, panel.labels)
            if len(real) != len(atoms):
                raise ValueError("Router classes must index every atom")
            gate = NullSinkDynamicKCalibrator(self.k_max).fit(
                real, panel.boilerplate, x
            )
            sparse = CircuitLayer(atoms, gate)
            LiveRoutedCircuitCompiler(ridge=self.ridge).compile(
                x,
                1,
                dense_step=lambda i, h: (h, h),
                fit_layer=lambda i, h: sparse,
                target_delta=lambda i, h: mix.response_delta,
                save_layer=lambda i, layer: layers.__setitem__(index, layer),
            )
        return layers

    @staticmethod
    def require_retention(calibration: RetentionPanel, heldout: RetentionPanel) -> None:
        if natural_stop_dual_veto(
            base_cal=calibration.baseline,
            candidate_cal=calibration.edited,
            base_heldout=heldout.baseline,
            candidate_heldout=heldout.edited,
            cal_ppl_ratio=calibration.perplexity_ratio,
            heldout_ppl_ratio=heldout.perplexity_ratio,
        ):
            raise ValueError("Fluency, repetition or completion veto")

    def export_circuit(
        self,
        receiver: nn.Module,
        layers: Mapping[int, CircuitLayer],
        destination: Path,
        *,
        calibration: RetentionPanel,
        heldout: RetentionPanel,
    ) -> None:
        """Write a native Qwen2MoeForCausalLM for loading with trust_remote_code=False."""
        self.require_retention(calibration, heldout)
        export_qwen2_moe_circuit_checkpoint(receiver, layers, destination)
