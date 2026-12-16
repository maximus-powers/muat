"""Compatibility imports for the original refinement API."""

from behavioral_algebra.stability import prefix_preservation_kl
from weight_decoding.stability import (
    soft_tikhonov_project_read_matrix,
    tikhonov_penalty,
)

__all__ = [
    "prefix_preservation_kl",
    "soft_tikhonov_project_read_matrix",
    "tikhonov_penalty",
]
