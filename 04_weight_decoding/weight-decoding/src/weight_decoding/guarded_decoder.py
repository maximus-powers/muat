"""Canonical wire decoding with a common identity region for every schedule."""

import math

import torch
from torch import Tensor

from .wire_equivariant_decoder import (
    S0,
    S1,
    S2,
    SWEEP,
    BlockGenerator,
    Panel,
    Student,
    WireDecoder,
)


class GuardedWireDecoder(WireDecoder):
    """Use SWEEP for four sequential S1 passes with the frozen proposal budget.

    WireDecoder.generate fits and calibrates the readout in the QR section,
    then transports the result back once. Restrict the generator to wire inputs
    so an unframed ablation cannot silently bypass that order.
    """

    def __init__(
        self,
        generator: BlockGenerator,
        panel: Panel,
        schedule: str = SWEEP,
        *,
        eps_zero: float = 0.0,
        damping: float = 2.0,
    ) -> None:
        if generator.features != "wire" or schedule not in (S0, S1, S2, SWEEP):
            raise ValueError("Expected a wire generator and a supported schedule")
        if not math.isfinite(eps_zero) or eps_zero < 0:
            raise ValueError("Expected a finite nonnegative identity radius")
        super().__init__(generator, panel, schedule, damping)
        self.eps_zero = eps_zero

    def edit(self, w_user: Student, delta_z: Tensor) -> Student:
        self.expansions = 0
        if (
            delta_z.shape != (self.panel.fit.size(0), w_user.head.size(1))
            or not delta_z.is_floating_point()
            or not torch.isfinite(delta_z).all()
        ):
            raise ValueError("Expected a finite edit on the fit panel")
        if (
            torch.linalg.vector_norm(delta_z, dtype=torch.float64).item()
            <= self.eps_zero
        ):
            return w_user
        return super().edit(w_user, delta_z)
