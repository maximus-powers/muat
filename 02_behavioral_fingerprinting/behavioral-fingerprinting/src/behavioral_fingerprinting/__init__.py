"""Behavioral fingerprints from trained model responses."""

from typing import TYPE_CHECKING, Any

from .mib_featurizer import (
    CounterfactualJacobianFeaturizer,
    intervene,
)
from .matryoshka_circuit_attributor import (
    SecondOrderMatryoshkaCircuitAttributor,
    CircuitRanking,
    sigmoid_topk,
)
from .dual_channel_tokens import (
    DualChannelAnchorExtractor,
    compute_absolute_health_features,
    compute_double_centered_cka_kernel,
    masked_non_silence_pool,
)
from .omnimodal_bridge_panel import (
    OmniModalProbeTuple,
    OmniModalBridgePanel,
    CheckpointLineage,
    LineageDisjointSplitBuilder,
    SuiteEvidence,
    SuperpositionSpectrum,
    FifteenSuiteCleanEligibilityMatrix,
)
from .prefix_tree_probes import ProbePyramidSpec, TreeScores, score_tree
from .probing_strategies import (
    freeze_training_panels,
    max_concept_to_panel_distance,
    select_d_optimal_leverage_anchors,
    select_random_anchors,
    select_stratified_anchors,
)
from .rosetta_probes import BANK_VERSION, SEED, RosettaProbeBank, nats_per_byte
from .streaming_accumulator import StreamingProbeAccumulator

__version__ = "1.1.0"

if TYPE_CHECKING:
    from .yoneda_encoder import (
        YonedaEncoder,
        fit_yoneda_trunk_train_only,
        load_yoneda_trunk,
        save_yoneda_trunk,
    )

__all__ = [
    "CounterfactualJacobianFeaturizer",
    "intervene",
    "SecondOrderMatryoshkaCircuitAttributor",
    "CircuitRanking",
    "sigmoid_topk",
    "OmniModalProbeTuple",
    "OmniModalBridgePanel",
    "CheckpointLineage",
    "LineageDisjointSplitBuilder",
    "SuiteEvidence",
    "SuperpositionSpectrum",
    "FifteenSuiteCleanEligibilityMatrix",
    "BANK_VERSION",
    "SEED",
    "DualChannelAnchorExtractor",
    "ProbePyramidSpec",
    "RosettaProbeBank",
    "StreamingProbeAccumulator",
    "TreeScores",
    "YonedaEncoder",
    "compute_absolute_health_features",
    "compute_double_centered_cka_kernel",
    "fit_yoneda_trunk_train_only",
    "freeze_training_panels",
    "load_yoneda_trunk",
    "masked_non_silence_pool",
    "max_concept_to_panel_distance",
    "nats_per_byte",
    "save_yoneda_trunk",
    "score_tree",
    "select_d_optimal_leverage_anchors",
    "select_random_anchors",
    "select_stratified_anchors",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from . import yoneda_encoder

        return getattr(yoneda_encoder, name)
    raise AttributeError(name)
