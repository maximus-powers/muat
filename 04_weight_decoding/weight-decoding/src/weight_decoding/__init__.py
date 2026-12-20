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

__version__ = "1.2.0"
__all__ = [
    "EquivariantRiemannianGaugeState",
    "RectangularProcrustesAudit",
    "TransportedOperatorAudit",
    "polar_orthogonal_factor",
    "generalized_shared_vocab_procrustes",
    "recover_tied_endpoint_polar_gauge",
    "backward_boundary_zipper_gauges",
    "riemannian_scalar_rms_step",
    "audit_rectangular_procrustes",
    "compare_transported_operator",
    "ResidualBoostResult",
    "solve_covariance_weighted_cholesky_ridge",
    "match_and_fuse_swiglu_neurons",
    "boost_residual_sublayer_closed_loop",
    "project_rope_frequencies_orthogonal",
    "DisjointCouncilSpec",
    "PackedDisjointLayer",
    "extract_orthogonal_innovation_bases",
    "pack_disjoint_gqa_and_swiglu_slots",
    "calibrate_dagger_linear_readout",
    "NonlinearSiluSeamResult",
    "fit_linear_procrustes_seam",
    "fit_nonlinear_silu_seam",
    "synthesize_bigram_rope_shift_heads",
    "synthesize_bigram_rope_copy_head",
    "VQMatrixReceipt",
    "VQBitrateSummary",
    "skew_orthogonal_decouple",
    "permute_half_split_rope_pairs",
    "invert_half_split_rope_pairs",
    "encode_fisher_rvq_bitstream",
    "decode_fisher_rvq_bitstream",
    "quantize_fisher_residual_pvq",
    "summarize_vq_receipts",
    "LayerDeltaDecomposition",
    "RotaryAttentionKernel",
    "BayesianProjectionFit",
    "RectangularSpectrumDiagnostic",
    "PhasePreservingKLCalibrationResult",
    "decompose_ssm_layer_deltas",
    "fit_long_horizon_rope_fourier_bias",
    "extract_selective_ssm_qk_svd",
    "synthesize_ssm_rotary_attention_kernels",
    "fit_covariance_bayesian_projection",
    "diagnose_rectangular_singular_spectrum",
    "calibrate_phase_preserving_soft_teacher_kl",
    "BasisBankConfig",
    "TomographicLexicalInitResult",
    "BasisBankEmissionParityReport",
    "FactorizedLexicalBasisBank",
    "SpectralRoleTemplateBank",
    "BasisBankHypernetwork",
    "fit_tomographic_lexical_svd",
    "apply_zero_dc_wire_tomographic_lexical_init",
    "evaluate_emitted_llama_state_dict_logits",
    "verify_basisbank_emission_parity",
    "product_key_null_sink_route",
    "compacted_ultra_circuit_swiglu",
    "naive_gather_scatter_peer_swiglu",
    "subkey_momentum_bus_step",
    "StreamingProbeSketchAccumulator",
    "DomainScopedCleanDonorRouter",
    "OmniModalUniversalHypernetwork",
    "AtomProvenance",
    "count_gradient_active_parameters",
    "UltraCircuitArchitectureSpec",
    "UltraCircuitLayer",
    "validate_vllm_retention_witness",
    "RoPEOptimalTransportSynthesizer",
    "ClosedLoopFromScratchModelPrinter",
    "AntiCopyLineageAuditor",
    "DonorResponse",
    "CircuitFit",
    "RetentionPanel",
    "HarvestedMixture",
    "OmniModalAtlasDonorHarvester",
    "MODES",
    "NEUTRAL",
    "SUFFIXES",
    "AnytimeResidualStream",
    "AutoregressiveWeightRefiner",
    "BeamComparison",
    "BeamSearchConfig",
    "Block",
    "Centroids",
    "ClosedLoopRidgeResidualRefiner",
    "ConditioningMode",
    "CoupledOperatorDecoder",
    "DampedMetric",
    "DepthMode",
    "DualStateWeightRefiner",
    "Evaluation",
    "OneShotParallelStreamDecoder",
    "OnlineInducingCrossAttention",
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
    "coupled_fit",
    "coupled_layerwise_vjp_backward",
    "differentiable_tokens_to_params",
    "extract_behavioral_probe_features",
    "extract_matched_passive_features",
    "fit_monotone_step_gate",
    "functional_kl_distillation_loss",
    "gradient_parity_error",
    "gsvd",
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
    "routed_delta",
    "select_layers",
    "sequential",
    "soft_tikhonov_project_read_matrix",
    "solve",
    "ties",
    "tikhonov_penalty",
    "uncoupled_layerwise_surrogate_backward",
    "varpro_basis",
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

    from .orthogonal_gauge_recovery import (
        EquivariantRiemannianGaugeState,
        RectangularProcrustesAudit,
        TransportedOperatorAudit,
        polar_orthogonal_factor,
        generalized_shared_vocab_procrustes,
        recover_tied_endpoint_polar_gauge,
        backward_boundary_zipper_gauges,
        riemannian_scalar_rms_step,
        audit_rectangular_procrustes,
        compare_transported_operator,
    )
    from .progressive_block_boosting import (
        ResidualBoostResult,
        solve_covariance_weighted_cholesky_ridge,
        match_and_fuse_swiglu_neurons,
        boost_residual_sublayer_closed_loop,
        project_rope_frequencies_orthogonal,
    )
    from .disjoint_circuit_council import (
        DisjointCouncilSpec,
        PackedDisjointLayer,
        extract_orthogonal_innovation_bases,
        pack_disjoint_gqa_and_swiglu_slots,
        calibrate_dagger_linear_readout,
    )
    from .nonlinear_silu_seams import (
        NonlinearSiluSeamResult,
        fit_linear_procrustes_seam,
        fit_nonlinear_silu_seam,
        synthesize_bigram_rope_shift_heads,
        synthesize_bigram_rope_copy_head,
    )
    from .fisher_rvq_circuit_coder import (
        VQMatrixReceipt,
        VQBitrateSummary,
        skew_orthogonal_decouple,
        permute_half_split_rope_pairs,
        invert_half_split_rope_pairs,
        encode_fisher_rvq_bitstream,
        decode_fisher_rvq_bitstream,
        quantize_fisher_residual_pvq,
        summarize_vq_receipts,
    )
    from .ssm_to_transformer_compiler import (
        LayerDeltaDecomposition,
        RotaryAttentionKernel,
        BayesianProjectionFit,
        RectangularSpectrumDiagnostic,
        PhasePreservingKLCalibrationResult,
        decompose_ssm_layer_deltas,
        fit_long_horizon_rope_fourier_bias,
        extract_selective_ssm_qk_svd,
        synthesize_ssm_rotary_attention_kernels,
        fit_covariance_bayesian_projection,
        diagnose_rectangular_singular_spectrum,
        calibrate_phase_preserving_soft_teacher_kl,
    )
    from .basisbank_hypernetwork import (
        BasisBankConfig,
        TomographicLexicalInitResult,
        BasisBankEmissionParityReport,
        FactorizedLexicalBasisBank,
        SpectralRoleTemplateBank,
        BasisBankHypernetwork,
        fit_tomographic_lexical_svd,
        apply_zero_dc_wire_tomographic_lexical_init,
        evaluate_emitted_llama_state_dict_logits,
        verify_basisbank_emission_parity,
    )
    from .ultra_circuit_kernels import (
        product_key_null_sink_route,
        compacted_ultra_circuit_swiglu,
        naive_gather_scatter_peer_swiglu,
        subkey_momentum_bus_step,
    )
    from .omnimodal_hypernetwork import (
        StreamingProbeSketchAccumulator,
        DomainScopedCleanDonorRouter,
        OmniModalUniversalHypernetwork,
        AtomProvenance,
        count_gradient_active_parameters,
    )
    from .vllm_ultra_circuit_plugin import (
        UltraCircuitArchitectureSpec,
        UltraCircuitLayer,
        validate_vllm_retention_witness,
    )
    from .from_scratch_model_printer import (
        RoPEOptimalTransportSynthesizer,
        ClosedLoopFromScratchModelPrinter,
        AntiCopyLineageAuditor,
    )
    from .omnimodal_donor_bridge import (
        DonorResponse,
        CircuitFit,
        RetentionPanel,
        HarvestedMixture,
        OmniModalAtlasDonorHarvester,
    )
    from .atoms import WeightAtomEncoder
    from .beam_search import (
        BeamComparison,
        Evaluation,
        SearchResult,
        candidate_block_beam_search,
        compare_beam_vs_iso_flop_greedy,
    )
    from .coupled_decoder import CoupledOperatorDecoder, YonedaBehavioralProbeEncoder
    from .coupled_varpro import coupled_fit, varpro_basis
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
    from .gated_routing import Centroids, routed_delta
    from .gsvd_subspaces import gsvd, select_layers
    from .inducing_attention import OnlineInducingCrossAttention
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
