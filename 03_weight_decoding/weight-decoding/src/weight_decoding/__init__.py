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
