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
from .lcb_routing import LCBRouter, PromptClusters, fit_lcb_router, fit_prompt_clusters
from .post_emergence_flow import ScaleFlow, calibrate_flow, competent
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
from .universal_omni_latent_atlas import (
    BridgeAnchorObservation,
    UniversalOmniLatentAtlas,
)
from .types import ClaimTier, DisjointSplitSpec

__version__ = "1.0.0"
__all__ = [
    "BridgeAnchorObservation",
    "UniversalOmniLatentAtlas",
    "ClaimTier",
    "CompressionMetrics",
    "DecompositionSummary",
    "DisjointSplitSpec",
    "LCBRouter",
    "PromptClusters",
    "ScaleFlow",
    "SecantTarget",
    "behavioral_subtraction_target",
    "build_hashed_split_spec",
    "calibrate_flow",
    "competent",
    "compile_orbit_denoised_target",
    "compile_secant_extrapolation_target",
    "compile_subspace_pareto_target",
    "cross_family_analogy_target",
    "disagreement_probe_selection",
    "fit_lcb_router",
    "fit_prompt_clusters",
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
