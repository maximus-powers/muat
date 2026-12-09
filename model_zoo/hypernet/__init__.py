"""
MUAT Functional HyperNetwork

This package implements a Conditional VAE that generates neural network weights
conditioned on behavioral signatures. The key insight is using FUNCTIONAL loss
(does the generated network behave correctly?) rather than just weight reconstruction.

Key components:
- models/: FunctionalHyperNetwork, SubjectNetwork, BehaviorEditor
- train.py: Training script with TensorBoard logging
- evaluate.py: Evaluation and inference utilities
- experiments/: Research experiments validating the approach
- components/: Legacy building blocks
- utils/: Data loading helpers

Usage:
    # Train
    python -m hypernet.train --epochs 150 --use-functional-loss
    
    # Evaluate
    python -m hypernet.evaluate --model model.pt evaluate
    
    # Edit behavior
    python -m hypernet.evaluate --model model.pt edit sorted_descending sorted_ascending

Key findings:
- Full loop VERIFIED: Edit behavioral conditioning → decode weights → behavior changes
- 14 behavior patterns supported with test cases
- Reconstruction cosine ~0.83, editing success rate varies by pattern pair
"""

from hypernet.models import (
    BehaviorEditor,
    FunctionalHyperNetwork,
    SubjectNetwork,
)
from hypernet.models.functional_hypernetwork import HyperNetConfig
from hypernet.muat_latent_adam import (
    CANONICAL_5X8_GELU,
    EXTENDED_PREDICATES,
    EXTENDED_PROOF_PATTERNS,
    HETEROGENEOUS_ARCHITECTURES,
    CausalLatentSteerer,
    DualConstrainedLatentEditor,
    LatentSpaceAdamOptimizer,
    MultiArchMUATHypernetwork,
    ProbeActivationReBasin,
    SubjectArchitectureSpec,
    UniversalProbeSignatureExtractor,
    train_subject_model_pool,
)

__version__ = "2.1.0"

__all__ = [
    "FunctionalHyperNetwork",
    "SubjectNetwork",
    "BehaviorEditor",
    "HyperNetConfig",
    "SubjectArchitectureSpec",
    "CANONICAL_5X8_GELU",
    "HETEROGENEOUS_ARCHITECTURES",
    "EXTENDED_PREDICATES",
    "EXTENDED_PROOF_PATTERNS",
    "UniversalProbeSignatureExtractor",
    "ProbeActivationReBasin",
    "MultiArchMUATHypernetwork",
    "CausalLatentSteerer",
    "LatentSpaceAdamOptimizer",
    "DualConstrainedLatentEditor",
    "train_subject_model_pool",
]
