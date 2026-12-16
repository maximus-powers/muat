"""Compatibility imports for the original refinement API."""

from weight_decoding.ridge_refiner import (
    ClosedLoopRidgeResidualRefiner,
    RidgeRefinerConfig,
    fit_monotone_step_gate,
    zero_init_residual_correction,
)

__all__ = [
    "ClosedLoopRidgeResidualRefiner",
    "RidgeRefinerConfig",
    "fit_monotone_step_gate",
    "zero_init_residual_correction",
]
