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

__all__ = [
    "CoupledOperatorDecoder",
    "YonedaBehavioralProbeEncoder",
    "coupled_layerwise_vjp_backward",
    "uncoupled_layerwise_surrogate_backward",
    "MODES",
    "NEUTRAL",
    "SUFFIXES",
    "SubspaceConsistentProjector",
    "TrainOnlyBehavioralCodeProjector",
    "build_stratified_cifar_probe_bank",
    "classifier_head_functional_kl_loss",
    "clip_condition",
    "conditioned_sample_models",
    "conditioning_text",
    "differentiable_tokens_to_params",
    "extract_behavioral_probe_features",
    "extract_matched_passive_features",
    "functional_kl_distillation_loss",
    "reconstruct_subject_weights",
]

# The configuration and sampling checks also run without PyTorch.
try:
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
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    __all__[:] = [name for name in __all__ if name in globals()]
