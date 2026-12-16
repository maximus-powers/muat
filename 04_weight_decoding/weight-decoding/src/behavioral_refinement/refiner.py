"""Compatibility imports for the original refinement API."""

from weight_decoding.refiner import (
    DualStateWeightRefiner,
    OneShotParallelStreamDecoder,
    active_parameter_count,
    allocated_parameter_count,
    match_parameter_count,
)

__all__ = [
    "DualStateWeightRefiner",
    "OneShotParallelStreamDecoder",
    "active_parameter_count",
    "allocated_parameter_count",
    "match_parameter_count",
]
