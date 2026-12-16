"""Compatibility imports for the original refinement API."""

from weight_decoding.stream import (
    AnytimeResidualStream,
    StepLossFn,
    gradient_parity_error,
    normalize_stream_state,
    rematerialized_anytime_loss,
    rematerialized_refiner_anytime_loss,
    rollout_refiner_blocks,
)

__all__ = [
    "AnytimeResidualStream",
    "StepLossFn",
    "gradient_parity_error",
    "normalize_stream_state",
    "rematerialized_anytime_loss",
    "rematerialized_refiner_anytime_loss",
    "rollout_refiner_blocks",
]
