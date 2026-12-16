"""Compatibility imports for the original refinement API."""

from behavioral_algebra.diagnostics import (
    CompressionMetrics,
    DecompositionSummary,
    build_hashed_split_spec,
    hash_tensor_rows,
    prefix_depth_compression_metrics,
    summarize_target_vs_weight_realization,
    verify_disjoint_splits,
)

__all__ = [
    "CompressionMetrics",
    "DecompositionSummary",
    "build_hashed_split_spec",
    "hash_tensor_rows",
    "prefix_depth_compression_metrics",
    "summarize_target_vs_weight_realization",
    "verify_disjoint_splits",
]
