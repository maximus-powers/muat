"""Compile one layer at a time on CPU, with no device-side factorization workspace."""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Literal, NamedTuple

import torch
from torch import Tensor
from torch.nn.functional import pad, silu

from .observability import positive_qr


class SwiGLU(NamedTuple):
    gate: Tensor
    up: Tensor
    down: Tensor

    def validate(self) -> None:
        if (
            self.gate.ndim != 2
            or not self.gate.numel()
            or self.up.shape != self.gate.shape
            or self.down.T.shape != self.gate.shape
            or any(
                x.device.type != "cpu"
                or not x.is_floating_point()
                or not torch.isfinite(x).all()
                for x in self
            )
        ):
            raise ValueError("Expected finite CPU SwiGLU matrices")

    def features(self, x: Tensor) -> Tensor:
        return silu(x @ self.gate.T) * (x @ self.up.T)

    def __call__(self, x: Tensor) -> Tensor:
        return self.features(x) @ self.down.T

    def rotate(self, frame: Tensor) -> SwiGLU:
        return SwiGLU(self.gate @ frame, self.up @ frame, frame.T @ self.down)


SwiGLUDelta = SwiGLU


@dataclass(frozen=True)
class SpecialistDelta:
    """A screened weight edit or a functional residual in receiver coordinates.

    Weight edits use a donor anchor on the same ordered probes as the base.
    Functional residuals are already projected onto the receiver's output
    wires, with one row for each fit input in its original order.
    """

    delta: SwiGLUDelta | None = None
    anchor: Tensor | None = None
    source: Literal["wild", "frontier"] | None = None
    mink_clean: bool = False
    cone_projected: bool = False
    response_delta: Tensor | None = None

    def __post_init__(self) -> None:
        if (self.delta is None) == (self.response_delta is None):
            raise ValueError("Supply exactly one of delta or response_delta")


class Dictionary(NamedTuple):
    shared_expert: SwiGLU
    atoms: tuple[SwiGLU, ...]
    coefficients: Tensor


class LayerInputs(NamedTuple):
    base: SwiGLU
    anchor: Tensor
    donors: tuple[SpecialistDelta, ...]
    fit: Tensor


def _frame(anchor: Tensor, width: int) -> Tensor:
    if (
        anchor.device.type != "cpu"
        or anchor.shape != (width, width)
        or not anchor.is_floating_point()
    ):
        raise ValueError("Expected a square CPU anchor")
    return positive_qr(anchor.double())[0]


@dataclass(frozen=True)
class AtomicMicroExpertFactorizer:
    """Approximate functional edits on the receiver's fixed nonlinear dictionary.

    Project each aligned donor-minus-trunk response onto base SwiGLU features
    with a damped dual solve. Weight each down column by its OBS cost scale
    1/sqrt(diag(H^-1)). On each disjoint group of r wires, decompose the
    stacked weighted deltas in donor space. Keep the E largest singular
    components across groups. The atoms are orthogonal in this diagonal
    metric, with donor reconstruction coefficients in dictionary order.

    The raw control drops both frame transport and curvature weighting.
    The static control directly adds aligned deltas on all three projections.
    """

    num_experts: int = 64
    r_atom: int = 128
    damping: float = 1e-3
    skip_iwasawa_alignment: bool = False
    static_merged_sum: bool = False

    def __post_init__(self) -> None:
        if (
            type(self.num_experts) is not int
            or type(self.r_atom) is not int
            or self.num_experts not in (64, 256, 1024)
            or self.r_atom not in (128, 256, 512)
            or not 0 < self.damping < math.inf
            or (self.skip_iwasawa_alignment and self.static_merged_sum)
        ):
            raise ValueError("Invalid dictionary or incompatible controls")

    @property
    def mode(self) -> str:
        if self.static_merged_sum:
            return "static_merged_sum"
        return "unaligned_raw_svd" if self.skip_iwasawa_alignment else "obs_svd"

    def stream(self, layers: Iterable[LayerInputs]) -> Iterator[Dictionary]:
        """Feed CPU layers lazily and persist each result before advancing."""
        for layer in layers:
            yield self.factorize(layer)
            del layer

    @torch.no_grad()
    def factorize(self, layer: LayerInputs) -> Dictionary:
        base, anchor, donors, fit = layer
        base.validate()
        width = base.gate.size(1)
        if (
            not donors
            or fit.device.type != "cpu"
            or fit.ndim != 2
            or not len(fit)
            or fit.size(1) != width
            or not fit.is_floating_point()
            or not torch.isfinite(fit).all()
        ):
            raise ValueError("Expected donors and a finite CPU fit panel")
        frame = (
            torch.eye(width, dtype=torch.double)
            if self.skip_iwasawa_alignment
            else _frame(anchor, width)
        )
        trunk = SwiGLU(*(x.double() for x in base)).rotate(frame)
        if self.static_merged_sum:
            merged = trunk
            for change in self._aligned_changes(layer, frame):
                if isinstance(change, Tensor):
                    raise TypeError("Static merging requires weight deltas")
                merged = SwiGLU(*(a + b for a, b in zip(merged, change, strict=True)))
            native = merged.rotate(frame.T)
            shared = SwiGLU(*(a.to(b) for a, b in zip(native, base, strict=True)))
            shared.validate()
            return Dictionary(shared, (), torch.empty(len(donors), 0))
        x = fit.double() @ frame
        features = trunk.features(x)
        response = features @ trunk.down.T
        gram = features @ features.T
        gram.diagonal().add_(self.damping)
        dual = torch.cholesky_solve(features, torch.linalg.cholesky(gram))
        # Woodbury diagonal, avoiding an intermediate_size squared inverse.
        inv_diag = (1 - (features * dual).sum(0)) / self.damping
        if not (inv_diag > 0).all():
            raise ValueError("Ill-conditioned calibration dictionary")
        edits: list[Tensor] = []
        for change in self._aligned_changes(layer, frame):
            if isinstance(change, Tensor):
                residual = change
            else:
                full = SwiGLU(*(a + b for a, b in zip(trunk, change, strict=True)))
                residual = full(x) - response
            edits.append((frame @ (residual.T @ dual)).float())
        scale = (
            torch.ones_like(inv_diag)
            if self.skip_iwasawa_alignment
            else inv_diag.rsqrt()
        )
        return self._decompose(base, edits, scale)

    def _aligned_changes(
        self, layer: LayerInputs, frame: Tensor
    ) -> Iterator[SwiGLU | Tensor]:
        width = frame.size(0)
        for donor in layer.donors:
            if (
                donor.source not in ("wild", "frontier")
                or donor.mink_clean is not True
                or (donor.source == "frontier" and donor.cone_projected is not True)
            ):
                raise ValueError("Unscreened specialist or unprojected frontier")
            if donor.response_delta is not None:
                y = donor.response_delta
                if (
                    y.device.type != "cpu"
                    or y.shape != layer.fit.shape
                    or not y.is_floating_point()
                    or not torch.isfinite(y).all()
                ):
                    raise ValueError(
                        "Expected one finite receiver residual per fit row"
                    )
                yield y.double() @ frame
                continue
            if donor.delta is None or donor.anchor is None:
                raise ValueError("Weight deltas require a donor anchor")
            donor.delta.validate()
            if donor.delta.gate.shape != layer.base.gate.shape:
                raise ValueError("Mismatched donor geometry")
            q = frame if self.skip_iwasawa_alignment else _frame(donor.anchor, width)
            yield SwiGLU(*(t.double() for t in donor.delta)).rotate(q)

    def _decompose(
        self, base: SwiGLU, edits: list[Tensor], scale: Tensor
    ) -> Dictionary:
        r = self.r_atom
        if len(scale) < r:
            raise ValueError("Atom width exceeds the receiver FFN")
        modes: list[tuple[float, int, Tensor]] = []
        for start in range(0, len(scale), r):
            block = slice(start, start + r)
            stack = torch.stack([edit[:, block] for edit in edits]).double()
            weighted = (stack * scale[block]).flatten(1)
            gram = weighted @ weighted.T
            values, vectors = torch.linalg.eigh(gram)
            # The left singular vectors suffice to reconstruct unscaled atoms.
            for value, vector in zip(values, vectors.T, strict=True):
                if value > values[-1] * torch.finfo(gram.dtype).eps * len(edits):
                    modes.append(
                        (
                            float(value),
                            start,
                            vector * vector[vector.abs().argmax()].sign(),
                        )
                    )
        atoms: list[SwiGLU] = []
        coefficients: list[Tensor] = []
        for _, start, vector in sorted(modes, key=lambda m: -m[0]):
            block = slice(start, start + r)
            down = torch.zeros_like(edits[0][:, block])
            for edit, coef in zip(edits, vector, strict=True):
                down.add_(edit[:, block], alpha=float(coef))
            readout = down.to(base.down)
            if not torch.isfinite(readout).all() or not readout.count_nonzero():
                continue
            gate, up = base.gate[block], base.up[block]
            # Only pad emitted atoms. Dummy wires must not affect OBS or rank.
            missing = r - len(gate)
            if missing:
                gate = pad(gate, (0, 0, 0, missing))
                up = pad(up, (0, 0, 0, missing))
                readout = pad(readout, (0, missing))
            atoms.append(SwiGLU(gate, up, readout))
            coefficients.append(vector)
            if len(atoms) == self.num_experts:
                return Dictionary(base, tuple(atoms), torch.stack(coefficients, dim=1))
        raise ValueError("Insufficient independent components")
