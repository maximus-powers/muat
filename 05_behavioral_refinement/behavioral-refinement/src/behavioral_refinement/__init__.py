"""Low-rank residual refinement from behavioral fingerprints."""

from .atoms import WeightAtomEncoder
from .beam_search import (
    BeamComparison,
    Evaluation,
    SearchResult,
    candidate_block_beam_search,
    compare_beam_vs_iso_flop_greedy,
)
from .diagnostics import (
    CompressionMetrics,
    build_hashed_split_spec,
    hash_tensor_rows,
    prefix_depth_compression_metrics,
    verify_disjoint_splits,
)
from .refiner import (
    DualStateWeightRefiner,
    OneShotParallelStreamDecoder,
    active_parameter_count,
    allocated_parameter_count,
    match_parameter_count,
)
from .stability import (
    prefix_preservation_kl,
    soft_tikhonov_project_read_matrix,
    tikhonov_penalty,
)
from .stream import (
    AnytimeResidualStream,
    StepLossFn,
    gradient_parity_error,
    normalize_stream_state,
    rematerialized_anytime_loss,
    rematerialized_refiner_anytime_loss,
    rollout_refiner_blocks,
)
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
)
from .types import (
    BeamSearchConfig,
    ClaimTier,
    ConditioningMode,
    DepthMode,
    DisjointSplitSpec,
    RefinementBlock,
    RefinerConfig,
)

__version__ = "0.1.1"
__all__ = [
    "AnytimeResidualStream",
    "BeamComparison",
    "BeamSearchConfig",
    "ClaimTier",
    "CompressionMetrics",
    "ConditioningMode",
    "DepthMode",
    "DisjointSplitSpec",
    "DualStateWeightRefiner",
    "Evaluation",
    "OneShotParallelStreamDecoder",
    "RefinementBlock",
    "RefinerConfig",
    "SearchResult",
    "SecantTarget",
    "StepLossFn",
    "WeightAtomEncoder",
    "active_parameter_count",
    "allocated_parameter_count",
    "behavioral_subtraction_target",
    "build_hashed_split_spec",
    "candidate_block_beam_search",
    "compare_beam_vs_iso_flop_greedy",
    "compile_orbit_denoised_target",
    "compile_secant_extrapolation_target",
    "compile_subspace_pareto_target",
    "cross_family_analogy_target",
    "disagreement_probe_selection",
    "fit_temperature_scaling_control",
    "gradient_parity_error",
    "hash_tensor_rows",
    "match_parameter_count",
    "normalize_stream_state",
    "prefix_depth_compression_metrics",
    "prefix_preservation_kl",
    "rematerialized_anytime_loss",
    "rematerialized_refiner_anytime_loss",
    "rollout_refiner_blocks",
    "soft_tikhonov_project_read_matrix",
    "tikhonov_penalty",
    "unobserved_kernel_operator_norm",
    "verify_disjoint_splits",
    "verify_specialist_competence",
]
