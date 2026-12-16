"""Conditional weight reconstruction and decoding."""

from .behavioral_probes import (
    MODES,
    NEUTRAL,
    SUFFIXES,
    SubspaceConsistentProjector,
    clip_condition,
    conditioning_text,
    extract_behavioral_probe_features,
    extract_matched_passive_features,
)

__version__ = "0.6.0"
__all__ = [
    "MODES",
    "NEUTRAL",
    "SUFFIXES",
    "AnytimeResidualStream",
    "AutoregressiveWeightRefiner",
    "BeamComparison",
    "BeamSearchConfig",
    "Block",
    "ClosedLoopRidgeResidualRefiner",
    "ConditioningMode",
    "CoupledOperatorDecoder",
    "DampedMetric",
    "DepthMode",
    "DualStateWeightRefiner",
    "Evaluation",
    "OneShotParallelStreamDecoder",
    "RefinementBlock",
    "RefinerConfig",
    "RidgeRefinerConfig",
    "SearchResult",
    "StepLossFn",
    "SubspaceConsistentProjector",
    "TrainOnlyBehavioralCodeProjector",
    "WeightAtomEncoder",
    "WoodburyGramAccumulator",
    "YonedaBehavioralProbeEncoder",
    "active_parameter_count",
    "allocate",
    "allocated_parameter_count",
    "build_stratified_cifar_probe_bank",
    "calibrate",
    "candidate_block_beam_search",
    "classifier_head_functional_kl_loss",
    "clip_condition",
    "compare_beam_vs_iso_flop_greedy",
    "conditioned_sample_models",
    "conditioning_text",
    "coupled_layerwise_vjp_backward",
    "differentiable_tokens_to_params",
    "extract_behavioral_probe_features",
    "extract_matched_passive_features",
    "fit_monotone_step_gate",
    "functional_kl_distillation_loss",
    "gradient_parity_error",
    "hybrid",
    "leakage",
    "match_parameter_count",
    "merge",
    "normalize_stream_state",
    "project",
    "protect",
    "random_project",
    "reconstruct_subject_weights",
    "rematerialized_anytime_loss",
    "rematerialized_refiner_anytime_loss",
    "rollout_refiner_blocks",
    "sequential",
    "soft_tikhonov_project_read_matrix",
    "solve",
    "ties",
    "tikhonov_penalty",
    "uncoupled_layerwise_surrogate_backward",
    "zero_init_residual_correction",
]

# The configuration and sampling checks also run without PyTorch.
try:
    from weight_editing.context_damped_multiblock import DampedMetric
    from weight_editing.hybrid_ties_nullspace import hybrid
    from weight_editing.multiblock_allocator import (
        Block,
        allocate,
        calibrate,
        sequential,
        solve,
    )
    from weight_editing.nullspace_merge import merge, protect, ties
    from weight_editing.projection import leakage, project, random_project
    from weight_editing.woodbury import WoodburyGramAccumulator

    from .atoms import WeightAtomEncoder
    from .beam_search import (
        BeamComparison,
        Evaluation,
        SearchResult,
        candidate_block_beam_search,
        compare_beam_vs_iso_flop_greedy,
    )
    from .coupled_decoder import CoupledOperatorDecoder, YonedaBehavioralProbeEncoder
    from .coupled_vjp import (
        coupled_layerwise_vjp_backward,
        uncoupled_layerwise_surrogate_backward,
    )
    from .functional_decoding import (
        TrainOnlyBehavioralCodeProjector,
        build_stratified_cifar_probe_bank,
        classifier_head_functional_kl_loss,
        conditioned_sample_models,
        differentiable_tokens_to_params,
        functional_kl_distillation_loss,
        reconstruct_subject_weights,
    )
    from .refiner import (
        AutoregressiveWeightRefiner,
        DualStateWeightRefiner,
        OneShotParallelStreamDecoder,
        active_parameter_count,
        allocated_parameter_count,
        match_parameter_count,
    )
    from .ridge_refiner import (
        ClosedLoopRidgeResidualRefiner,
        RidgeRefinerConfig,
        fit_monotone_step_gate,
        zero_init_residual_correction,
    )
    from .stability import soft_tikhonov_project_read_matrix, tikhonov_penalty
    from .stream import (
        AnytimeResidualStream,
        StepLossFn,
        gradient_parity_error,
        normalize_stream_state,
        rematerialized_anytime_loss,
        rematerialized_refiner_anytime_loss,
        rollout_refiner_blocks,
    )
    from .types import (
        BeamSearchConfig,
        ConditioningMode,
        DepthMode,
        RefinementBlock,
        RefinerConfig,
    )
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    __all__[:] = [name for name in __all__ if name in globals()]
