"""Screen functional donor panels and fit receiver-side dense or sparse edits."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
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


def _validate_receiver_routing(
    gate: Tensor,
    boilerplate: Tensor,
    specialist: Tensor,
    *,
    n_atoms: int,
    k_max: int,
    min_skip_rate: float = 0.65,
    max_specialist_sink_rate: float = 0.25,
) -> None:
    """Verify native Qwen2MoeTopKRouter finiteness, skip rate and capture in gate.dtype."""
    if not torch.isfinite(gate).all():
        raise ValueError("Nonfinite gate weights in receiver precision")
    xb = boilerplate.to(dtype=gate.dtype)
    xs = specialist.to(dtype=gate.dtype)
    for panel in (xb, xs):
        if not torch.isfinite(panel).all():
            raise ValueError("Panel overflows receiver precision")
    # Native Qwen2MoeTopKRouter executes F.linear(hidden_states, weight) in gate.dtype,
    # followed by F.softmax(router_logits, dtype=torch.float, dim=-1) and torch.topk.
    logits_b = xb @ gate.T
    logits_s = xs @ gate.T
    if not torch.isfinite(logits_b).all() or not torch.isfinite(logits_s).all():
        raise ValueError("Nonfinite router logits in receiver precision")
    probs_b = logits_b.float().softmax(dim=-1)
    probs_s = logits_s.float().softmax(dim=-1)
    top_b = probs_b.topk(k_max, dim=-1)
    top_s = probs_s.topk(k_max, dim=-1)
    if not torch.isfinite(top_b.values).all() or not torch.isfinite(top_s.values).all():
        raise ValueError("Nonfinite top-k routing scores in receiver precision")
    sinks_b = top_b.indices >= n_atoms
    wins_b = logits_b[:, -1] > logits_b[:, :n_atoms].amax(dim=1)
    skip = float((sinks_b.all(dim=1) & wins_b).double().mean())
    if skip < min_skip_rate:
        raise ValueError(
            f"Receiver-precision boilerplate skip rate {skip:.4f} < {min_skip_rate}"
        )
    capture = float((top_s.indices >= n_atoms).any(dim=1).double().mean())
    if capture > max_specialist_sink_rate:
        raise ValueError(
            f"Receiver-precision specialist sink capture {capture:.4f} > {max_specialist_sink_rate}"
        )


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
        features = SwiGLU(gate.double(), up.double(), down.double()).features(x)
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
        """Materialize exact product keys or distill scale-bounded LDA to a native gate."""
        x64 = _panel(hidden)
        x32 = x64.float()
        out_dtype = (
            hidden.dtype
            if hidden.dtype in (torch.float32, torch.float64)
            else torch.float32
        )
        if self.router == "peer":
            peer = PEERProductKeyRouter.fit(x32, labels)
            m = len(peer.left)
            out = torch.cat(
                (peer.left.repeat_interleave(m, 0), peer.right.repeat(m, 1)), dim=1
            )
            return out.to(dtype=out_dtype)
        lda = ShrinkageMahalanobisLDARouter.fit(x32, labels, ridge=self.ridge)
        # Center per-token logits (softmax-invariant) and bound maximum logit magnitude
        # to the natural log-partition scale so BF16/FP16 sink calibration and native
        # Qwen2MoeTopKRouter inference never overflow FP16 or suffer BF16 cancellation.
        logits = lda.logits(x32).double()
        logits = logits - logits.mean(dim=1, keepdim=True)
        scale_cap = math.log(max(logits.size(1), 2)) + 2.0
        peak = float(logits.abs().amax())
        if peak > scale_cap:
            logits = logits * (scale_cap / peak)
        readout = ridge_readout(x64, logits, self.ridge)
        return readout.to(dtype=out_dtype)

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
            panel.base.validate()
            x64 = _panel(panel.hidden)
            delta64 = _panel(panel.mixture.response_delta)
            boiler64 = _panel(panel.boilerplate)
            if delta64.shape != x64.shape or boiler64.size(1) != x64.size(1):
                raise ValueError(
                    "Expected matching fit, residual and boilerplate widths"
                )
            if not delta64.count_nonzero():
                continue
            target_dtype = panel.base.gate.dtype
            x32 = x64.float()
            delta32 = delta64.float()
            boiler32 = boiler64.float()
            base32 = SwiGLU(
                panel.base.gate.float(),
                panel.base.up.float(),
                panel.base.down.float(),
            )
            specialists32 = tuple(
                replace(
                    sp,
                    delta=(
                        None
                        if sp.delta is None
                        else SwiGLU(
                            sp.delta.gate.float(),
                            sp.delta.up.float(),
                            sp.delta.down.float(),
                        )
                    ),
                    anchor=(None if sp.anchor is None else _panel(sp.anchor).float()),
                    response_delta=(
                        None
                        if sp.response_delta is None
                        else _panel(sp.response_delta).float()
                    ),
                )
                for sp in panel.mixture.specialists
            )
            layer_in = LayerInputs(
                base32,
                torch.eye(x32.size(1), dtype=torch.float32),
                specialists32,
                x32,
            )
            atoms32 = factorizer.factorize(layer_in).atoms
            real32 = self.native_gate(x32, panel.labels).float()
            if len(real32) != len(atoms32):
                raise ValueError("Router classes must index every atom")

            # Calibrate null-sink rows directly in target_dtype (using an increased
            # margin for 16-bit floating-point formats so post-rounding BF16/FP16
            # logits clear the top-k real boundary cleanly), and validate native
            # Qwen2MoeTopKRouter routing in target_dtype before readout fitting.
            sink_margin = (
                1.5 if target_dtype in (torch.bfloat16, torch.float16) else 1.0
            )
            real_dt = real32.to(target_dtype)
            boiler_dt = boiler32.to(target_dtype)
            x_dt = x32.to(target_dtype)
            gate_dt = NullSinkDynamicKCalibrator(self.k_max, margin=sink_margin).fit(
                real_dt, boiler_dt, x_dt
            )
            _validate_receiver_routing(
                gate_dt,
                boiler_dt,
                x_dt,
                n_atoms=len(atoms32),
                k_max=self.k_max,
            )

            sparse32 = CircuitLayer(atoms32, gate_dt.float())

            def _save(_i: int, calibrated: CircuitLayer) -> None:
                cast_atoms = tuple(
                    SwiGLU(
                        a.gate.to(target_dtype),
                        a.up.to(target_dtype),
                        a.down.to(target_dtype),
                    )
                    for a in calibrated.atoms
                )
                _validate_receiver_routing(
                    gate_dt,
                    boiler_dt,
                    x_dt,
                    n_atoms=len(cast_atoms),
                    k_max=self.k_max,
                )
                layers[index] = CircuitLayer(cast_atoms, gate_dt)

            LiveRoutedCircuitCompiler(ridge=self.ridge).compile(
                x32,
                1,
                dense_step=lambda i, h: (h, h),
                fit_layer=lambda i, h: sparse32,
                target_delta=lambda i, h: delta32,
                save_layer=_save,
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
