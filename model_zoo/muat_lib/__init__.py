"""MUAT Modular M1-M8 Weight-Space Learning & Functional Editing Library.

Uses PEP 562 lazy submodule resolution so lightweight pure-stdlib orchestration
imports (`harness.billing_guard`, `harness.report_gen`) can execute on
orchestration hosts without importing PyTorch or NumPy locally.
"""
from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "flagship1_v1_8_remediation",
    "full_ckpt_quant_transfer",
    "harness",
    "hyper_tangent_flagship1",
    "m1_sensing",
    "m2_tokenization_gauge",
    "m3_behavioral_atlas",
    "m4_pre_edit_mri",
    "m5_compilation_engine",
    "m6_multi_edit_composition",
    "m7_cross_tree_bridge",
    "m8_scaling_metrology",
    "multiscale_b10_sweep",
    "prior_art_comparability",
    "real_hf_pilot",
    "real_hf_prescore",
    "real_hf_report",
    "s1r_v1_2_margin_qc",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
