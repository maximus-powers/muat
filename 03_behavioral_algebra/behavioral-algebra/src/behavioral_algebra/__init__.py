"""Behavioral targets, split commitments and evaluation."""

from .diagnostics import (
    CompressionMetrics,
    DecompositionSummary,
    build_hashed_split_spec,
    hash_tensor_rows,
    prefix_depth_compression_metrics,
    summarize_target_vs_weight_realization,
    verify_disjoint_splits,
)
from .stability import prefix_preservation_kl
from .targets import (
    SecantTarget,
    behavioral_subtraction_target,
    compile_orbit_denoised_target,
    compile_secant_extrapolation_target,
    compile_subspace_pareto_target,
    cross_family_analogy_target,
    disagreement_probe_selection,
    fit_temperature_scaling_control,
    unobserved_kernel_operator_norm,
    verify_specialist_competence,
    verify_valid_alphabet_competence,
)
from .types import ClaimTier, DisjointSplitSpec

__version__ = "0.2.0"
__all__ = [
    "ClaimTier",
    "CompressionMetrics",
    "DecompositionSummary",
    "DisjointSplitSpec",
    "SecantTarget",
    "behavioral_subtraction_target",
    "build_hashed_split_spec",
    "compile_orbit_denoised_target",
    "compile_secant_extrapolation_target",
    "compile_subspace_pareto_target",
    "cross_family_analogy_target",
    "disagreement_probe_selection",
    "fit_temperature_scaling_control",
    "hash_tensor_rows",
    "prefix_depth_compression_metrics",
    "prefix_preservation_kl",
    "summarize_target_vs_weight_realization",
    "unobserved_kernel_operator_norm",
    "verify_disjoint_splits",
    "verify_specialist_competence",
    "verify_valid_alphabet_competence",
]
