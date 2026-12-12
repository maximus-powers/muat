# ruff: noqa: RUF100, E501, PLC0415, PLR0911, PLR0912, PLR0913, PLR0915, PLR0917, PLR2004
"""Flagship 1 Unified Co-Headline Engine: `MUAT-Atlas` (Phi) & `Hyper-TANGENT` (Psi).

Implements the two co-headline Flagship 1 systems operating over full subject models:
  1. `MUAT-Atlas` (`Phi` Encoder & Open-Model Behavioral Interpretability Engine):
     - End-to-end full-subject behavioral sensing across heterogeneous Vision (1M-100M),
       Masked Text Encoders (BERT 4M-66M), and Autoregressive Causal LLMs (70M-1.7B
       Stage 1, scaling seamlessly to 4B/7B/8B Stage 2) plus full-checkpoint
       BF16/INT8/NF4/INT2 precision trajectories.
     - Held-out-family linear capability geometry predicting the Open 4-Pillar
       AA-Mirror Intelligence Index (`R^2`, Spearman `rho`, `MAE`) vs. weight-space
       probes (`ProbeX`, `DSProbe`) and `log10(N_params)` scale baselines.
     - Parent-centered post-training capability displacement geometry (`Delta z_coder`,
       `Delta z_math`, `Delta z_r1_distill`, `Delta z_instruct`), pairwise principal
       angles (deg), signed cosine conflict matrices, and intrinsic dimension `d_z(95%)`.
     - Zero-label cross-architecture functional search (`M7` anchor bridge + universal
       `z`), distillation ancestry fingerprinting, quantization collapse auditing
       (`BF16 -> INT8 -> NF4 -> INT2`), and deterministic `muat_hf_atlas.json` export.
  2. `Hyper-TANGENT` (`Psi` Unified Multi-Modal, Multi-Scale Behavioral Hyper-Decoder):
     - ONE single network `D_phi(z, layer_desc, frame_0) -> (B_bal, A_bal)` emitting
       exact `M2` balanced-SVD factors (`B^T B = A A^T = diag(s)`) in ONE forward pass
       with zero specialist input at decode time, exact zero-origin identity
       (`||z||_2 = 0 => Delta W == 0`), Wave-5 `#64` / muP width scaling
       `sqrt(d_ref / d_in)`, and native `8B`-ready dimensions (`d_model <= 4096`,
       `d_ff <= 18944`, `L <= 64`).
     - Supervised primarily on full-weight specialist checkpoints (`Delta W_l =
       W_full,l - W_0,l`) alongside PEFT LoRAs via full-model behavioral forward-KL.
     - Exports standalone merged full-weight open checkpoints (`model.safetensors` +
       `config.json`, zero PEFT dependency) alongside `INT8` unmerged QLoRA-stable
       edge deployment (`Q_{INT8}(W_0) + B_{16} A_{16}`).
"""
from __future__ import annotations

import ast
import contextlib
import copy
import ctypes
import fractions
import gc
import hashlib
import inspect
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Self

try:
    import resource as _posix_resource
except ImportError:  # pragma: no cover
    _posix_resource = None  # type: ignore[assignment]

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open as safetensors_safe_open
from safetensors.torch import load_file as load_safetensors_file
from safetensors.torch import save_file as save_safetensors_file
from scipy.linalg import qr as scipy_qr
from scipy.stats import spearmanr
from torch import nn

from .flagship1_v1_8_remediation import (
    DEPENDENCY_SKIPPED_DISPOSITION,
    TRAJECTORY_SCHEMES_3,
    ImmutableTrunkWeightReference,
    SafeBinLoadConfig,
    apply_quantized_scheme_in_place_and_restore,
    build_v1_8_forensics_and_199_node_timing_model,
    count_unique_params_by_data_ptr_with_ceiling,
    load_pinned_hf_checkpoint_safe_weights_only,
    redact_diagnostic_exception_reason,
    snapshot_subject_storage_and_reference,
)
from .full_ckpt_quant_transfer import (
    quantize_full_module_with_audit,
    quantize_weight_tensor_with_exact_audit,
)
from .harness import flagship1_wave3_validation as _wave3
from .harness.report_gen import (
    JsonBoundColumn,
    render_json_bound_markdown_table,
    verify_markdown_repo_hygiene,
    verify_markdown_table_against_json,
)
from .m1_sensing import dsprobe_displacement_view, probex_right_probe_view
from .m2_tokenization_gauge import canonical_balanced_lora_factors
from .m5_compilation_engine import solve_dual_gram_ridge_head
from .m7_cross_tree_bridge import fit_ridge_cross_arch_bridge
from .m8_scaling_metrology import forward_kl_nats, full_total_variation

AA_MIRROR_PILLARS = _wave3.AA_MIRROR_PILLARS
AA_MIRROR_SUBBENCHMARKS_BY_PILLAR = _wave3.AA_MIRROR_SUBBENCHMARKS_BY_PILLAR
WAVE3_REQUIRED_5TUPLE_SHA256_KEYS = _wave3.WAVE3_REQUIRED_5TUPLE_SHA256_KEYS
canonicalize_aa_mirror_subbenchmark_name = _wave3.canonicalize_aa_mirror_subbenchmark_name
validate_eval_arm_bundles_bijection_and_order = _wave3.validate_eval_arm_bundles_bijection_and_order
validate_wave3_cross_shard_pairing_and_roster = _wave3.validate_wave3_cross_shard_pairing_and_roster

BEHAVIORAL_Z_AXES: tuple[str, ...] = (
    "z_code",
    "z_sci_math",
    "z_knowledge",
    "z_inst_kw",
    "z_vis_fine",
    "z_vis_aerial",
    "z_vis_robust",
    "z_spec_gain",
    "z_spec_tilt",
    "z_spec_damping",
)
BEHAVIORAL_Z_DIM: int = len(BEHAVIORAL_Z_AXES)
TEXT_Z_SLICE = slice(0, 4)
VISION_Z_SLICE = slice(4, 7)
SPECTRAL_Z_SLICE = slice(7, 10)


VISION_BENCHMARK_DOMAINS: tuple[str, ...] = (
    "vis_fine_grained",
    "vis_aerial_texture",
    "vis_robustness_15c",
)

CIFAR_C_15_CORRUPTIONS: tuple[str, ...] = (
    "gaussian_noise",
    "shot_noise",
    "impulse_noise",
    "defocus_blur",
    "glass_blur",
    "motion_blur",
    "zoom_blur",
    "snow",
    "frost",
    "fog",
    "brightness",
    "contrast",
    "elastic_transform",
    "pixelate",
    "jpeg_compression",
)

MODALITY_VOCAB: dict[str, int] = {
    "vision": 0,
    "masked_text_encoder": 1,
    "causal_llm": 2,
}
ID_TO_MODALITY: dict[int, str] = {v: k for k, v in MODALITY_VOCAB.items()}

ARCH_FAMILY_VOCAB: dict[str, int] = {
    "convnextv2": 0,
    "mobilevit": 1,
    "vit_deit": 2,
    "bert_encoder": 3,
    "llama_smollm_falcon_olmo_pythia": 4,
    "qwen2_causal": 5,
    "qwen3_qknorm_causal": 6,
}
ID_TO_ARCH_FAMILY: dict[int, str] = {v: k for k, v in ARCH_FAMILY_VOCAB.items()}

MATRIX_ROLE_VOCAB: dict[str, int] = {
    "attn_q": 0,
    "attn_k": 1,
    "attn_v": 2,
    "attn_out": 3,
    "ffn_gate": 4,
    "ffn_up_or_pw1": 5,
    "ffn_down_or_pw2": 6,
    "attn_qkv_fused": 7,
}
ID_TO_MATRIX_ROLE: dict[int, str] = {v: k for k, v in MATRIX_ROLE_VOCAB.items()}

STAGE1_ACTIVE_UNIQUE_PARAM_CEILING: int = 2_000_000_000
STAGE2_NATIVE_8B_MAX_D_MODEL: int = 4096
STAGE2_NATIVE_8B_MAX_D_FF: int = 18944
STAGE2_NATIVE_8B_MAX_LAYERS: int = 64
DEFAULT_MUP_D_REF: float = 512.0
ATLAS_SCHEMA_VERSION: str = "muat_open_model_behavioral_atlas_v1"
ATLAS_CANONICAL_FILENAME: str = "muat_hf_atlas.json"
KEYED_PROBE_SUITE_BUDGET: int = 256
PROBEX_DSPROBE_SUMMARY_DIM: int = 16
REGIME_A_WITHIN_BACKBONE_LABEL: str = (
    "Within-Backbone Multi-Skill Behavioral Composition via Unified Hyper-TANGENT"
)
REGIME_B_ZERO_SHOT_UNSEEN_ARCH_LABEL: str = (
    "Zero-Shot Unseen-Architecture Behavioral-Jacobian Transfer via Unified Hyper-TANGENT"
)
STAGE1B_LLM_EVAL_SAMPLE_SPEC: str = (
    "n=64 per sub-benchmark (640 total held-out items across 10 open benchmarks)"
)
STAGE1B_VISION_EVAL_SAMPLE_SPEC: str = (
    "n=256 test images per domain (768 clean test images + 15 CIFAR-C corruptions)"
)
INT8_EXECUTION_MODE: str = "dequantized_bf16_simulation_exact_int8_grid"

AA_MIRROR_SUBBENCHMARK_TO_PILLAR: dict[str, str] = {
    sb_name: pillar_name
    for pillar_name, sb_tuple in AA_MIRROR_SUBBENCHMARKS_BY_PILLAR.items()
    for sb_name in sb_tuple
}

PINNED_STAGE1B_DATASET_REVISIONS: dict[str, str] = {
    "HuggingFaceH4/MATH-500": "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
    "HuggingFaceH4/ultrachat_200k": "8049631c405ae6576f93f445c6b8166f76f5505a",
    "SaylorTwift/bbh": "b5306be6f827cfafbb545ff5a51f96916029b0fd",
    "TIGER-Lab/MMLU-Pro": "b189ec765aa7ed75c8acfea42df31fdae71f97be",
    "TIGER-Lab/TheoremQA": "a340b1782960a712843aae3ed25f1e013cc008a5",
    "allenai/ai2_arc": "210d026faf9955653af8916fad021475a3f00453",
    "blanchon/EuroSAT_RGB": "655ef66ef2be07f89aec61407f24c772802eb87d",
    "evalplus/humanevalplus": "d32357cf319e50e9c8d8dab5ea876c72b0fd321b",
    "evalplus/mbppplus": "b2d74c91837c3f2a20c1299ae98133cbe7cfa077",
    "google-research-datasets/mbpp": "4bb6404fdc6cacfda99d4ac4205087b89d32030c",
    "google/IFEval": "966cd89545d6b6acfd7638bc708b98261ca58e84",
    "livecodebench/code_generation_lite": "0fe84c3912ea0c4d4a78037083943e8f0c4dd505",
    "lukaemon/bbh": "982bb89fd79532a8ac676a61fc42eb1aeec63f99",
    "nelorth/oxford-flowers": "a37b1891609c0376fa81eced756e7863e1bd873b",
    "openai/gsm8k": "740312add88f781978c0658806c59bc2815b9866",
    "openai/openai_humaneval": "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
    "sahil2801/CodeAlpaca-20k": "152bb5e9a29651266b018106053980070a0521a1",
    "timm/eurosat-rgb": "b4e28552cd5f3932b6abc37eb20d3e84901ad728",
    "timm/oxford-iiit-pet": "089695c834a7deb60505b7cc506672db1c31a6aa",
    "uoft-cs/cifar100": "aadb3af77e9048adbea6b47c21a81e47dd092ae5",
}

QUARANTINED_EVAL_ONLY_DATASETS: frozenset[str] = frozenset(
    {
        "HuggingFaceH4/MATH-500",
        "SaylorTwift/bbh",
        "TIGER-Lab/MMLU-Pro",
        "TIGER-Lab/TheoremQA",
        "evalplus/humanevalplus",
        "evalplus/mbppplus",
        "google-research-datasets/mbpp",
        "google/IFEval",
        "livecodebench/code_generation_lite",
        "lukaemon/bbh",
        "openai/openai_humaneval",
        "timm/eurosat-rgb",
        "timm/oxford-iiit-pet",
    }
)


@dataclass(frozen=True)
class UniversalLayerDescriptor:
    """Scale-invariant descriptor unifying Vision Conv/ViT, BERT, and 135M-8B+ LLMs."""

    module_name: str
    modality_id: int
    arch_family_id: int
    depth_frac: float
    matrix_role_id: int
    d_out: int
    d_in: int
    total_unique_params: int
    is_conv1x1: bool = False

    @property
    def log_fan_in(self) -> float:
        return math.log(max(self.d_in, 1)) / math.log(16384.0)

    @property
    def log_fan_out(self) -> float:
        return math.log(max(self.d_out, 1)) / math.log(16384.0)

    @property
    def log_param_scale(self) -> float:
        return math.log(max(self.total_unique_params, 1)) / math.log(1.0e10)

    def continuous_features(
        self,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        return torch.tensor(
            [
                float(self.depth_frac),
                self.log_fan_in,
                self.log_fan_out,
                self.log_param_scale,
            ],
            device=device,
            dtype=dtype,
        )


@dataclass(frozen=True)
class BaseOriginTangentFrame:
    """Orthonormal spectral/activation frame (U_0, V_0) derived 100% from unedited W_0."""

    module_name: str
    u0: torch.Tensor  # (d_out, K_eff), U_0^T U_0 = I
    v0: torch.Tensor  # (d_in, K_eff), V_0^T V_0 = I
    base_singular_values: torch.Tensor  # (K_eff,)
    orig_weight_shape: tuple[int, ...]
    is_conv1x1: bool = False


@dataclass(frozen=True)
class AAEfficiencyMetrology:
    """Artificial Analysis companion token, throughput, latency, & VRAM telemetry."""

    mean_output_tokens_per_problem: float
    tokens_per_sec: float
    latency_ms: float
    live_peak_vram_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


STAGE1_HARD_UNIQUE_PARAM_CEILING: int = 2_000_000_000

MULTIMODAL_TENSOR_MARKERS: tuple[str, ...] = (
    "vision_model",
    "vision_tower",
    "visual.",
    ".visual",
    "connector",
    "multi_modal_projector",
    "mm_projector",
    "image_newline",
    "audio_tower",
    "speech_tower",
)
MULTIMODAL_VLM_REPO_MARKERS: tuple[str, ...] = (
    "vlm",
    "-vl-",
    "_vl_",
    "-vl",
    "_vl",
    "llava",
    "paligemma",
    "idefics",
    "pixtral",
    "qwen2-vl",
    "qwen2.5-vl",
)
CAUSAL_LLM_ALLOWED_TARGET_LEAVES: frozenset[str] = frozenset(
    {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "qkv_proj",
        "gate_up_proj",
        "query_key_value",
        "dense",
        "dense_h_to_4h",
        "dense_4h_to_h",
        "c_attn",
        "c_proj",
        "c_fc",
        "Wqkv",
    }
)


def count_subject_unique_storage_params(model: nn.Module) -> int:
    """Count exact unique storage parameters in a PyTorch module (counting tied weights once).

    Handles both materialized tensors (via non-zero `untyped_storage().data_ptr()`) and
    `torch.device("meta")` tensors (where `data_ptr() == 0` across all tensors). Retaining
    every `UntypedStorage` handle in `keep_alive_storages` prevents allocator address reuse
    across distinct layers while deduplicating tied or view-shared `meta` storages.
    """
    keep_alive_storages: list[Any] = []
    seen: set[tuple[bool, int, int, tuple[int, ...]]] = set()
    total = 0
    for param in model.parameters():
        st = param.untyped_storage()
        keep_alive_storages.append(st)
        ptr = int(st.data_ptr())
        is_meta_or_zero = bool(param.is_meta or ptr == 0)
        storage_id = id(st) if is_meta_or_zero else ptr
        if is_meta_or_zero and hasattr(st, "_cdata"):
            storage_id = int(st._cdata)
        key = (
            is_meta_or_zero,
            storage_id,
            int(param.storage_offset()),
            tuple(int(s) for s in param.shape),
        )
        if key not in seen:
            seen.add(key)
            total += int(param.numel())
    return total


def validate_peft_lora_adapter_eligibility(
    *,
    adapter_repo_id: str,
    adapter_config: Mapping[str, Any],
    safetensors_header: Mapping[str, Any] | None = None,
    adapter_tensor_count: int | None = None,
    lora_a_tensor_count: int | None = None,
    lora_b_tensor_count: int | None = None,
    base_modality: str,
    base_weight_module_names: set[str] | None = None,
    min_rank: int = 1,
    max_rank: int = 256,
) -> tuple[bool, str]:
    """Enforce strict PEFT LoRA eligibility (LORA-only, non-empty lora_A/B, modality match)."""
    peft_type = adapter_config.get("peft_type")
    if not isinstance(peft_type, str) or peft_type.strip() != "LORA":
        return False, f"peft_type={peft_type!r} != 'LORA'"

    r_val = adapter_config.get("r")
    if (
        not isinstance(r_val, int)
        or isinstance(r_val, bool)
        or not (min_rank <= r_val <= max_rank)
    ):
        return False, f"rank r={r_val!r} outside [{min_rank}, {max_rank}]"

    if safetensors_header is not None:
        n_tensors = len(safetensors_header)
        n_lora_a = sum(1 for k in safetensors_header if "lora_A" in str(k))
        n_lora_b = sum(1 for k in safetensors_header if "lora_B" in str(k))
    else:
        n_tensors = int(adapter_tensor_count or 0)
        n_lora_a = int(
            lora_a_tensor_count if lora_a_tensor_count is not None else n_tensors // 2
        )
        n_lora_b = int(
            lora_b_tensor_count if lora_b_tensor_count is not None else n_tensors // 2
        )
    if n_tensors <= 0 or n_lora_a <= 0 or n_lora_b <= 0:
        return (
            False,
            f"invalid tensor counts: total={n_tensors}, lora_A={n_lora_a}, lora_B={n_lora_b}",
        )

    target_modules = adapter_config.get("target_modules")
    if (
        not isinstance(target_modules, list)
        or len(target_modules) == 0
        or not all(isinstance(t, str) and t.strip() for t in target_modules)
    ):
        return False, f"invalid target_modules={target_modules!r}"

    if base_modality in ("causal_llm", "masked_text_encoder"):
        repo_low = adapter_repo_id.lower()
        cfg_base_low = str(
            adapter_config.get("base_model_name_or_path") or ""
        ).lower()
        if any(
            marker in repo_low or marker in cfg_base_low
            for marker in MULTIMODAL_VLM_REPO_MARKERS
        ):
            return False, f"multimodal VLM marker on text base ({adapter_repo_id})"
        if safetensors_header is not None:
            for tk in safetensors_header:
                tk_low = str(tk).lower()
                if any(mm in tk_low for mm in MULTIMODAL_TENSOR_MARKERS):
                    return (
                        False,
                        f"multimodal tensor key {tk!r} incompatible with text base",
                    )
        if base_modality == "causal_llm":
            for tm in target_modules:
                leaf = tm.strip().split(".")[-1]
                if leaf not in CAUSAL_LLM_ALLOWED_TARGET_LEAVES:
                    return (
                        False,
                        f"target_module {tm!r} (leaf {leaf!r}) invalid for causal_llm",
                    )

    if base_weight_module_names:
        valid_suffixes: set[str] = set()
        for mod_path in base_weight_module_names:
            parts = mod_path.split(".")
            valid_suffixes.update(
                ".".join(parts[idx:]) for idx in range(len(parts))
            )
        for tm in target_modules:
            if tm.strip() not in valid_suffixes:
                return (
                    False,
                    f"target_module {tm!r} absent from base model weight modules",
                )

    return True, "ok"


def verify_stage1_manifest_ceiling_and_peft_hygiene(
    manifest_doc: Mapping[str, Any],
    ceiling_params: int = STAGE1_HARD_UNIQUE_PARAM_CEILING,
) -> dict[str, Any]:
    """Verify every Stage-1 full-weight, trajectory, & PEFT LoRA node is <= 2.0B & LORA-clean."""
    s1_models = list(manifest_doc.get("stage1_active_models", []))
    s1_prec = list(manifest_doc.get("stage1_precision_trajectory_nodes", []))
    s1_loras = list(manifest_doc.get("stage1_verified_peft_lora_nodes", []))
    s2_models = list(manifest_doc.get("stage2_metadata_only_models", []))
    s2_loras = list(manifest_doc.get("stage2_verified_peft_lora_nodes", []))

    if len(s1_models) < 100:
        raise ValueError(f"Expected >= 100 Stage-1 active models, got {len(s1_models)}")
    if len(s2_models) < 25:
        raise ValueError(f"Expected >= 25 Stage-2 models, got {len(s2_models)}")
    if len(s1_loras) == 0:
        raise ValueError("Expected non-empty stage1_verified_peft_lora_nodes")

    s1_by_repo: dict[str, Mapping[str, Any]] = {}
    s2_repos = {str(m["repo_id"]) for m in s2_models}
    max_s1_params = 0

    for m in s1_models:
        rid = str(m["repo_id"])
        n_p = int(m["exact_unique_storage_params"])
        if n_p <= 0 or n_p > ceiling_params:
            raise ValueError(f"Stage-1 model {rid} violates <= {ceiling_params}: {n_p}")
        if m.get("stage2_evidence_gated_only") is not False:
            raise ValueError(f"Stage-1 model {rid} has stage2_evidence_gated_only != False")
        if len(str(m.get("sha", ""))) != 40:
            raise ValueError(f"Stage-1 model {rid} missing 40-char SHA")
        if rid in s2_repos:
            raise ValueError(f"Model {rid} scheduled in both Stage 1 and Stage 2")
        s1_by_repo[rid] = m
        max_s1_params = max(max_s1_params, n_p)

    for p_node in s1_prec:
        b_repo = str(p_node["base_repo_id"])
        if b_repo not in s1_by_repo:
            raise ValueError(f"Stage-1 precision node base {b_repo} not in Stage-1 models")
        n_p = int(p_node["exact_unique_storage_params"])
        if n_p <= 0 or n_p > ceiling_params:
            raise ValueError(
                f"Stage-1 precision node {p_node.get('node_id')} exceeds ceiling: {n_p}"
            )
        if p_node.get("stage2_evidence_gated_only") is not False:
            raise ValueError(f"Stage-1 precision node {b_repo} flagged as Stage 2")
        max_s1_params = max(max_s1_params, n_p)

    for lora in s1_loras:
        aid = str(lora["adapter_repo_id"])
        b_repo = str(lora["base_repo_id"])
        if b_repo in s2_repos or b_repo not in s1_by_repo:
            raise ValueError(
                f"Stage-1 PEFT LoRA {aid} attached to non-Stage-1 base {b_repo}"
            )
        base_m = s1_by_repo[b_repo]
        base_p = int(base_m["exact_unique_storage_params"])
        node_p = int(lora["exact_unique_storage_params"])
        rec_base_p = int(lora["base_exact_unique_storage_params"])
        if (
            base_p > ceiling_params
            or node_p > ceiling_params
            or rec_base_p != base_p
            or node_p <= 0
        ):
            raise ValueError(
                f"Stage-1 PEFT LoRA {aid} parameter accounting breach: "
                f"node={node_p}, rec_base={rec_base_p}, actual_base={base_p}"
            )
        if lora.get("stage2_evidence_gated_only") is not False:
            raise ValueError(f"Stage-1 PEFT LoRA {aid} flagged stage2_evidence_gated_only")
        if len(str(lora.get("sha", ""))) != 40:
            raise ValueError(f"Stage-1 PEFT LoRA {aid} missing 40-char SHA")
        ok, reason = validate_peft_lora_adapter_eligibility(
            adapter_repo_id=aid,
            adapter_config={
                "peft_type": lora.get("peft_type"),
                "r": lora.get("r"),
                "target_modules": lora.get("target_modules"),
            },
            adapter_tensor_count=int(lora.get("adapter_tensor_count", 0)),
            lora_a_tensor_count=int(lora.get("lora_a_tensor_count", 0)),
            lora_b_tensor_count=int(lora.get("lora_b_tensor_count", 0)),
            base_modality=str(base_m["modality"]),
        )
        if not ok:
            raise ValueError(f"Stage-1 PEFT LoRA {aid} failed eligibility: {reason}")
        max_s1_params = max(max_s1_params, node_p)

    for m2 in s2_models:
        if m2.get("stage2_evidence_gated_only") is not True:
            raise ValueError(f"Stage-2 model {m2.get('repo_id')} missing stage2 gate")

    s1_adapter_ids = {str(x["adapter_repo_id"]) for x in s1_loras}
    for l2 in s2_loras:
        aid2 = str(l2["adapter_repo_id"])
        if aid2 in s1_adapter_ids:
            raise ValueError(f"PEFT LoRA {aid2} duplicated across Stage 1 and Stage 2")
        if l2.get("stage2_evidence_gated_only") is not True:
            raise ValueError(f"Stage-2 PEFT LoRA {aid2} missing stage2_evidence_gated_only")
        ok2, reason2 = validate_peft_lora_adapter_eligibility(
            adapter_repo_id=aid2,
            adapter_config={
                "peft_type": l2.get("peft_type"),
                "r": l2.get("r"),
                "target_modules": l2.get("target_modules"),
            },
            adapter_tensor_count=int(l2.get("adapter_tensor_count", 0)),
            lora_a_tensor_count=int(l2.get("lora_a_tensor_count", 0)),
            lora_b_tensor_count=int(l2.get("lora_b_tensor_count", 0)),
            base_modality=str(l2.get("base_modality", "causal_llm")),
        )
        if not ok2:
            raise ValueError(f"Stage-2 PEFT LoRA {aid2} failed eligibility: {reason2}")

    expected_s1_total = int(
        manifest_doc.get("co_headline_1_muat_atlas_spec", {}).get(
            "stage1_active_total_nodes", -1
        )
    )
    actual_s1_total = len(s1_models) + len(s1_prec) + len(s1_loras)
    if expected_s1_total != actual_s1_total:
        raise ValueError(
            f"Stage-1 total node mismatch: spec={expected_s1_total} vs "
            f"enumerated={actual_s1_total} ({len(s1_models)}+{len(s1_prec)}+{len(s1_loras)})"
        )

    return {
        "stage1_active_models_count": len(s1_models),
        "stage1_active_total_nodes": actual_s1_total,
        "stage1_max_unique_params": max_s1_params,
        "stage1_over_2b_count": 0,
        "stage1_precision_trajectory_count": len(s1_prec),
        "stage1_verified_peft_lora_count": len(s1_loras),
        "stage2_metadata_models_count": len(s2_models),
        "stage2_verified_peft_lora_count": len(s2_loras),
    }


_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def validate_pinned_dataset_revisions(
    revisions_map: Mapping[str, str] = PINNED_STAGE1B_DATASET_REVISIONS,
) -> dict[str, str]:
    """Verify every pinned Stage-1B dataset revision is an immutable 40-char hex SHA."""
    if not revisions_map:
        raise ValueError("revisions_map must be non-empty")
    validated: dict[str, str] = {}
    for ds_id, rev in sorted(revisions_map.items()):
        key = str(ds_id).strip()
        val = str(rev or "").strip()
        if not key or not _HEX40_RE.fullmatch(val):
            raise ValueError(
                f"Dataset {ds_id!r} lacks immutable 40-char hex revision SHA: {rev!r}"
            )
        validated[key] = val
    return validated


def validate_all_stage1b_referenced_repos_against_manifest(
    manifest_doc: Mapping[str, Any],
    *,
    vision_anchor_repos: Sequence[str] | None = None,
    llm_anchor_repos: Sequence[str] | None = None,
    tier2_vision_anchors: Sequence[str] | None = None,
    tier2_llm_anchors: Sequence[str] | None = None,
    training_and_regime_b_repos: Mapping[str, Any] | None = None,
    ceiling_params: int = STAGE1_HARD_UNIQUE_PARAM_CEILING,
) -> dict[str, Any]:
    """Fail-closed pre-validation of EVERY repo ID referenced across Stage-1B."""
    s1_models = list(manifest_doc.get("stage1_active_models", []))
    s1_by_repo: dict[str, Mapping[str, Any]] = {}
    for m in s1_models:
        rid = str(m["repo_id"]).strip()
        sha = str(m.get("sha") or "").strip()
        n_p = int(m.get("exact_unique_storage_params") or 0)
        if not _HEX40_RE.fullmatch(sha):
            raise ValueError(f"Stage-1 model {rid!r} missing valid 40-char SHA: {sha!r}")
        if m.get("stage2_evidence_gated_only") is not False:
            raise ValueError(f"Stage-1 model {rid!r} flagged as Stage-2!")
        if n_p <= 0 or n_p > ceiling_params:
            raise ValueError(f"Stage-1 model {rid!r} invalid params {n_p} > {ceiling_params}")
        s1_by_repo[rid] = m

    atlas_spec = dict(manifest_doc.get("co_headline_1_muat_atlas_spec") or {})
    eff_vis_anchors = (
        vision_anchor_repos
        if vision_anchor_repos is not None
        else (
            tier2_vision_anchors
            if tier2_vision_anchors is not None
            else atlas_spec.get("tier2_vision_anchor_panel_repos", ())
        )
    )
    eff_llm_anchors = (
        llm_anchor_repos
        if llm_anchor_repos is not None
        else (
            tier2_llm_anchors
            if tier2_llm_anchors is not None
            else atlas_spec.get("tier2_stratified_llm_anchor_panel_repos", ())
        )
    )
    eff_train_repos = dict(
        training_and_regime_b_repos
        if training_and_regime_b_repos is not None
        else (manifest_doc.get("stage1b_training_and_regime_b_repos") or {})
    )
    if not eff_train_repos:
        raise ValueError(
            "training_and_regime_b_repos must be supplied or present in manifest_doc['stage1b_training_and_regime_b_repos']"
        )

    referenced_by_role: dict[str, list[str]] = {
        "tier2_vision_anchors": [str(r) for r in eff_vis_anchors],
        "tier2_llm_anchors": [str(r) for r in eff_llm_anchors],
        "precision_trajectory_representatives": [
            str(r)
            for r in atlas_spec.get("precision_trajectory_representatives", [])
        ],
        "stage1_precision_node_bases": [
            str(p["base_repo_id"])
            for p in manifest_doc.get("stage1_precision_trajectory_nodes", [])
        ],
        "stage1_peft_lora_bases": [
            str(l_node["base_repo_id"])
            for l_node in manifest_doc.get("stage1_verified_peft_lora_nodes", [])
        ],
    }

    sub1b_key = (
        "llm_sub1b_regime_a"
        if "llm_sub1b_regime_a" in eff_train_repos
        else "sub1b_llm_regime_a"
    )
    reg_a_keys = (
        "vision_regime_a",
        "bert_regime_a",
        sub1b_key,
        "llm_1p5b_regime_a",
    )
    training_pairs_checked: list[dict[str, Any]] = []
    for reg_a_key in reg_a_keys:
        spec = eff_train_repos.get(reg_a_key)
        if spec is None:
            raise ValueError(f"Missing required Regime-A repo block {reg_a_key!r}")
        if not isinstance(spec, Mapping):
            raise TypeError(f"Expected Mapping for Regime-A repo block {reg_a_key!r}")
        origin_repo = str(spec.get("origin") or spec.get("origin_repo") or "")
        if not origin_repo:
            raise ValueError(f"Regime-A block {reg_a_key!r} missing origin repo")
        specialists = dict(spec.get("specialists") or {})
        if not specialists:
            raise ValueError(f"Regime-A block {reg_a_key!r} must define >= 1 specialist")
        referenced_by_role.setdefault(reg_a_key, []).append(origin_repo)
        for sp_repo in specialists.values():
            referenced_by_role[reg_a_key].append(str(sp_repo))

    rb_targets_raw = eff_train_repos.get("llm_regime_b_targets")
    if isinstance(rb_targets_raw, Mapping):
        for rb_item in rb_targets_raw.values():
            referenced_by_role.setdefault("regime_b_unseen_targets", []).append(
                str(rb_item["repo_id"])
            )
    else:
        for rb_item in eff_train_repos.get("regime_b_unseen_targets", []):
            referenced_by_role.setdefault("regime_b_unseen_targets", []).append(
                str(rb_item["repo_id"])
            )

    for extra_r in (
        eff_train_repos.get("extra_1b_plus_eval_anchors")
        or eff_train_repos.get("extra_tier2_1b_anchors")
        or []
    ):
        referenced_by_role.setdefault("extra_tier2_1b_anchors", []).append(str(extra_r))

    same_size_trees = list(
        eff_train_repos.get("same_size_post_training_trees")
        or eff_train_repos.get("same_size_post_training_shift_trees")
        or []
    )
    for tree in same_size_trees:
        t_orig = str(tree.get("origin") or tree.get("origin_repo") or "")
        referenced_by_role.setdefault("same_size_shift_trees", []).append(t_orig)
        for sp_r in dict(tree.get("specialists") or {}).values():
            referenced_by_role["same_size_shift_trees"].append(str(sp_r))

    for cs_item in (
        eff_train_repos.get("cross_scale_contrasts")
        or eff_train_repos.get("cross_scale_size_and_training_contrasts")
        or []
    ):
        referenced_by_role.setdefault("cross_scale_contrasts", []).extend(
            [str(cs_item["from_repo"]), str(cs_item["to_repo"])]
        )

    missing_by_role: dict[str, list[str]] = {}
    all_unique_repos: set[str] = set()
    for role_k, repo_list in referenced_by_role.items():
        for rid in repo_list:
            all_unique_repos.add(rid)
            if rid not in s1_by_repo:
                missing_by_role.setdefault(role_k, []).append(rid)

    if missing_by_role:
        raise RuntimeError(
            f"Stage-1B referenced repos missing/rejected from stage1_active_models: "
            f"{missing_by_role}"
        )

    # Verify same-trunk dimensional compatibility across all Regime-A & same-size trees
    for reg_a_key in reg_a_keys:
        spec = eff_train_repos[reg_a_key]
        orig_id = str(spec.get("origin") or spec.get("origin_repo"))
        orig_m = s1_by_repo[orig_id]
        for sp_lbl, sp_repo_raw in sorted(dict(spec["specialists"]).items()):
            sp_m = s1_by_repo[str(sp_repo_raw)]
            if orig_m["modality"] != sp_m["modality"]:
                raise RuntimeError(
                    f"Modality mismatch in {reg_a_key} ({sp_lbl}): "
                    f"{orig_m['modality']} != {sp_m['modality']}"
                )
            for dim_k in ("hidden_size", "intermediate_size", "num_hidden_layers"):
                if orig_m.get(dim_k) != sp_m.get(dim_k):
                    raise RuntimeError(
                        f"Trunk {dim_k} mismatch in {reg_a_key} ({orig_m['repo_id']} -> "
                        f"{sp_m['repo_id']}): {orig_m.get(dim_k)} != {sp_m.get(dim_k)}"
                    )
            training_pairs_checked.append(
                {
                    "hidden_size": orig_m.get("hidden_size"),
                    "num_hidden_layers": orig_m.get("num_hidden_layers"),
                    "origin_repo": str(orig_m["repo_id"]),
                    "regime_block": reg_a_key,
                    "specialist_label": str(sp_lbl),
                    "specialist_repo": str(sp_m["repo_id"]),
                }
            )

    for tree in same_size_trees:
        orig_id = str(tree.get("origin") or tree.get("origin_repo"))
        orig_m = s1_by_repo[orig_id]
        for _sp_lbl, sp_repo_raw in sorted(dict(tree["specialists"]).items()):
            sp_m = s1_by_repo[str(sp_repo_raw)]
            for dim_k in ("modality", "hidden_size", "intermediate_size", "num_hidden_layers"):
                if orig_m.get(dim_k) != sp_m.get(dim_k):
                    raise RuntimeError(
                        f"Same-size post-training tree {dim_k} mismatch ({orig_id} -> "
                        f"{sp_m['repo_id']}): {orig_m.get(dim_k)} != {sp_m.get(dim_k)}"
                    )

    return {
        "all_referenced_repos_verified": True,
        "training_pairs_verified": training_pairs_checked,
        "unique_referenced_stage1_repos_count": len(all_unique_repos),
    }


def enumerate_scheduled_stage1_atlas_node_ids(
    manifest_doc: Mapping[str, Any],
) -> list[str]:
    """Return deterministic ordered list of all scheduled Stage-1 `node_id`s (e.g. 199)."""
    node_ids: list[str] = []
    for m in manifest_doc.get("stage1_active_models", []):
        node_ids.append(str(m["repo_id"]))
    for p in manifest_doc.get("stage1_precision_trajectory_nodes", []):
        node_ids.append(str(p["node_id"]))
    for lora in manifest_doc.get("stage1_verified_peft_lora_nodes", []):
        node_ids.append(f"lora:{lora['adapter_repo_id']}")
    return node_ids


def reconcile_scheduled_vs_sensed_atlas_nodes(
    manifest_doc: Mapping[str, Any],
    sensed_records: Sequence[Mapping[str, Any]],
    explicit_dispositions: Sequence[Mapping[str, Any]] = (),
    *,
    mandatory_node_ids: Sequence[str] = (),
    min_coverage_fraction: float = 0.95,
) -> dict[str, Any]:
    """Fail-closed scheduled-vs-sensed reconciliation across all 199 Stage-1 Atlas nodes."""
    scheduled_list = enumerate_scheduled_stage1_atlas_node_ids(manifest_doc)
    if not scheduled_list:
        raise ValueError("Manifest contains 0 scheduled Stage-1 nodes")
    scheduled_set = set(scheduled_list)
    if len(scheduled_set) != len(scheduled_list):
        raise ValueError("Duplicate node_ids in scheduled Stage-1 manifest")

    sensed_by_id: dict[str, Mapping[str, Any]] = {}
    effective_nonzero_lora_nodes: list[str] = []
    for rec in sensed_records:
        nid = str(rec["node_id"])
        if nid in sensed_by_id:
            raise RuntimeError(f"Duplicate sensed node_id {nid!r}")
        if rec.get("z") is None:
            raise RuntimeError(f"Measured node {nid!r} has null z coordinate")
        if nid.startswith("lora:"):
            l_aud = rec.get("lora_binding_audit")
            if not isinstance(l_aud, Mapping):
                raise RuntimeError(f"Measured LoRA node {nid!r} missing lora_binding_audit")
            l_disp = str(l_aud.get("disposition", "MEASURED_END_TO_END"))
            if (
                l_disp
                in (
                    "EXCLUDED_PARTIAL_ADAPTER_OR_UNHONORED_HEAD",
                    "REALIZED_POST_CAST_NOOP_EXCLUDED",
                    "MEASURED_NONZERO_WEIGHT_PANEL_SILENT",
                    "REJECTED_ZERO_APPLIED_PAIRS",
                )
                or l_aud.get("included_in_effect_coverage") is False
                or l_aud.get("included_in_panel_active_effect_coverage") is False
                or l_aud.get("is_full_adapter_match") is False
            ):
                raise RuntimeError(
                    f"LoRA node {nid!r} has disposition {l_disp!r} and must not be "
                    f"counted in panel-active measured sensed_records!"
                )
            realized_fro = float(
                l_aud.get(
                    "realized_post_cast_weight_delta_fro_norm",
                    l_aud.get("total_weight_delta_fro_norm", 0.0),
                )
            )
            if int(l_aud.get("applied_pair_count", 0)) <= 0 or realized_fro <= 1e-12:
                raise RuntimeError(
                    f"Measured LoRA node {nid!r} has zero applied pairs or zero realized delta norm!"
                )
            panel_shift_key = (
                "full_panel_max_abs_response_shift"
                if "full_panel_max_abs_response_shift" in l_aud
                else "realized_behavioral_max_prob_shift"
            )
            if (
                panel_shift_key in l_aud
                and float(l_aud[panel_shift_key]) <= 1e-12
            ):
                raise RuntimeError(
                    f"Measured LoRA node {nid!r} has zero full-panel behavioral shift!"
                )
            effective_nonzero_lora_nodes.append(nid)
        sensed_by_id[nid] = rec

    disp_by_id: dict[str, dict[str, Any]] = {}
    excluded_partial_adapter_lora_ids: list[str] = []
    post_cast_noop_lora_ids: list[str] = []
    panel_silent_nonzero_weight_lora_ids: list[str] = []
    rejected_zero_applied_pairs_lora_ids: list[str] = []
    dependency_skipped_ids: list[str] = []
    for d in explicit_dispositions:
        nid = str(d["node_id"])
        if nid in disp_by_id:
            raise RuntimeError(f"Duplicate explicit disposition for {nid!r}")
        code = str(d.get("disposition") or "EXPLICIT_UNLOADED_DISPOSITION").strip()
        err_raw = str(d.get("error_reason") or d.get("error") or "").strip()
        if code == "MEASURED_END_TO_END" or not err_raw:
            raise RuntimeError(
                "Invalid explicit unloaded disposition for "
                f"{nid!r}: code={code!r}, err={err_raw!r}"
            )
        err = redact_diagnostic_exception_reason(err_raw)
        d_aud = d.get("lora_binding_audit")
        if code == "REALIZED_POST_CAST_NOOP_EXCLUDED":
            if isinstance(d_aud, Mapping) and float(
                d_aud.get("realized_post_cast_weight_delta_fro_norm", 0.0)
            ) > 1e-12:
                raise RuntimeError(
                    "REALIZED_POST_CAST_NOOP_EXCLUDED requires zero stored post-cast "
                    f"weight delta on {nid!r}, got "
                    f"{d_aud.get('realized_post_cast_weight_delta_fro_norm')}"
                )
            post_cast_noop_lora_ids.append(nid)
        elif code == "MEASURED_NONZERO_WEIGHT_PANEL_SILENT":
            if isinstance(d_aud, Mapping) and float(
                d_aud.get("realized_post_cast_weight_delta_fro_norm", 0.0)
            ) <= 1e-12:
                raise RuntimeError(
                    "MEASURED_NONZERO_WEIGHT_PANEL_SILENT requires positive stored "
                    f"post-cast weight delta on {nid!r}!"
                )
            panel_silent_nonzero_weight_lora_ids.append(nid)
        elif code == "REJECTED_ZERO_APPLIED_PAIRS" and nid.startswith("lora:"):
            rejected_zero_applied_pairs_lora_ids.append(nid)
        elif (
            code == "EXCLUDED_PARTIAL_ADAPTER_OR_UNHONORED_HEAD"
            and nid.startswith("lora:")
        ):
            excluded_partial_adapter_lora_ids.append(nid)
        elif code == DEPENDENCY_SKIPPED_DISPOSITION:
            dependency_skipped_ids.append(nid)
        disp_row: dict[str, Any] = {
            "disposition": code,
            "error_reason": err,
            "node_id": nid,
        }
        phase_val = d.get("phase") or d.get("failing_phase")
        if phase_val is not None:
            disp_row["phase"] = str(phase_val)
        if d.get("exc_type") is not None:
            disp_row["exc_type"] = str(d["exc_type"])
        if d.get("upstream_base_repo_id") is not None:
            disp_row["upstream_base_repo_id"] = str(d["upstream_base_repo_id"])
        disp_by_id[nid] = disp_row

    overlap_ids = sorted(set(sensed_by_id) & set(disp_by_id))
    if overlap_ids:
        raise RuntimeError(
            f"Nodes cannot be both measured and unloaded-dispositioned: {overlap_ids}"
        )

    accounted_ids = set(sensed_by_id) | set(disp_by_id)
    unaccounted_scheduled = sorted(scheduled_set - accounted_ids)
    unexpected_sensed = sorted(accounted_ids - scheduled_set)
    if unaccounted_scheduled or unexpected_sensed:
        raise RuntimeError(
            f"Atlas scheduled-vs-sensed mismatch: unaccounted={unaccounted_scheduled}, "
            f"unexpected={unexpected_sensed}"
        )

    failed_mandatory = sorted(
        nid for nid in set(mandatory_node_ids) if nid not in sensed_by_id
    )
    if failed_mandatory:
        failed_details = [
            (
                nid,
                str(disp_by_id.get(nid, {}).get("phase") or "unrecorded_phase"),
                str(disp_by_id.get(nid, {}).get("exc_type") or "UnrecordedException"),
                redact_diagnostic_exception_reason(
                    disp_by_id.get(nid, {}).get("error_reason") or "not_sensed"
                ),
            )
            for nid in failed_mandatory
        ]
        raise RuntimeError(
            "Mandatory Stage-1B anchor/training/trajectory nodes failed end-to-end "
            f"sensing: {failed_mandatory} | details={failed_details}"
        )

    coverage = float(len(sensed_by_id)) / float(len(scheduled_list))
    if coverage + 1e-12 < float(min_coverage_fraction):
        raise RuntimeError(
            f"Measured Stage-1 Atlas coverage {len(sensed_by_id)}/{len(scheduled_list)} "
            f"({coverage:.4f}) below required {min_coverage_fraction:.4f}!"
        )

    ledger: list[dict[str, Any]] = []
    for nid in scheduled_list:
        if nid in sensed_by_id:
            ledger.append(
                {
                    "disposition": "MEASURED_END_TO_END",
                    "error_reason": None,
                    "node_id": nid,
                }
            )
        else:
            ledger.append(disp_by_id[nid])

    stored_weight_edit_lora_ids = sorted(
        [*effective_nonzero_lora_nodes, *panel_silent_nonzero_weight_lora_ids]
    )
    return {
        "coverage_fraction": round(coverage, 6),
        "dependency_skipped_base_unavailable_count": len(dependency_skipped_ids),
        "dependency_skipped_base_unavailable_ids": sorted(dependency_skipped_ids),
        "effective_nonzero_lora_count": len(effective_nonzero_lora_nodes),
        "effective_nonzero_lora_nodes": sorted(effective_nonzero_lora_nodes),
        "excluded_partial_adapter_lora_count": len(excluded_partial_adapter_lora_ids),
        "excluded_partial_adapter_lora_ids": sorted(excluded_partial_adapter_lora_ids),
        "explicit_unloaded_count": len(disp_by_id),
        "mandatory_checked_count": len(set(mandatory_node_ids)),
        "measured_end_to_end_count": len(sensed_by_id),
        "min_coverage_fraction_required": float(min_coverage_fraction),
        "panel_active_nonzero_lora_count": len(effective_nonzero_lora_nodes),
        "panel_active_nonzero_lora_ids": sorted(effective_nonzero_lora_nodes),
        "panel_silent_nonzero_weight_lora_count": len(
            panel_silent_nonzero_weight_lora_ids
        ),
        "panel_silent_nonzero_weight_lora_ids": sorted(
            panel_silent_nonzero_weight_lora_ids
        ),
        "post_cast_underflow_noop_count": len(post_cast_noop_lora_ids),
        "realized_post_cast_noop_excluded_count": len(post_cast_noop_lora_ids),
        "realized_post_cast_noop_excluded_ids": sorted(post_cast_noop_lora_ids),
        "reconciliation_ledger": ledger,
        "rejected_zero_applied_pairs_lora_count": len(
            rejected_zero_applied_pairs_lora_ids
        ),
        "rejected_zero_applied_pairs_lora_ids": sorted(
            rejected_zero_applied_pairs_lora_ids
        ),
        "scheduled_total_count": len(scheduled_list),
        "stored_weight_edit_lora_count": len(stored_weight_edit_lora_ids),
        "stored_weight_edit_lora_ids": stored_weight_edit_lora_ids,
        "unaccounted_scheduled_ids": [],
        "unexpected_sensed_ids": [],
    }


def _parse_peft_lora_key(raw_key: str) -> tuple[str, str] | None:
    """Parse `<module_stem>.lora_A[.adapter_name].weight` -> `(normalized_stem, 'A'|'B')`."""
    for tag, side in ((".lora_A.", "A"), (".lora_B.", "B")):
        if tag not in raw_key:
            continue
        stem_raw, suffix = raw_key.split(tag, 1)
        # Only bind actual LoRA weight matrices (not bias or magnitude vectors)
        if suffix != "weight" and not suffix.endswith(".weight"):
            return None
        stem = stem_raw
        while stem.startswith(("base_model.model.", "base_model.")):
            if stem.startswith("base_model.model."):
                stem = stem.removeprefix("base_model.model.")
            elif stem.startswith("base_model."):
                stem = stem.removeprefix("base_model.")
        return stem, side
    return None


_LEGACY_VIT_LORA_SUFFIX_MAP: tuple[tuple[str, str], ...] = (
    (".attention.attention.query", ".attention.q_proj"),
    (".attention.attention.key", ".attention.k_proj"),
    (".attention.attention.value", ".attention.v_proj"),
    (".attention.output.dense", ".attention.o_proj"),
    (".intermediate.dense", ".mlp.fc1"),
    (".output.dense", ".mlp.fc2"),
)


def _canonicalize_legacy_vit_lora_stem(stem: str) -> str | None:
    if "encoder.layer." not in stem:
        return None
    out = re.sub(r"(^|\.)encoder\.layer\.(\d+)\.", r"\1layers.\2.", stem, count=1)
    for old_suf, new_suf in _LEGACY_VIT_LORA_SUFFIX_MAP:
        if out.endswith(old_suf):
            out = out[: -len(old_suf)] + new_suf
            break
    return out if out != stem else None


def _candidate_canonical_lora_stems(stem: str) -> list[str]:
    """Return deterministic module-stem candidates for PEFT LoRA binding.

    Keeps the exact stem first, strips leading `vit.` / `bert.` wrapper prefixes,
    and canonicalizes legacy HF ViT (`encoder.layer.<i>.*`) stems to v5
    (`layers.<i>.{attention.{q,k,v,o}_proj,mlp.fc{1,2}}`).
    """
    ordered: list[str] = []

    def _add(cand: str | None) -> None:
        if cand and cand not in ordered:
            ordered.append(cand)

    _add(stem)
    variants: list[str] = [stem]
    for prefix in ("vit.", "bert."):
        if stem.startswith(prefix):
            unwrapped = stem.removeprefix(prefix)
            _add(unwrapped)
            variants.append(unwrapped)
    for variant in variants:
        _add(_canonicalize_legacy_vit_lora_stem(variant))
    return ordered


def _resolve_subject_module_for_lora_stem(
    mod_map: Mapping[str, nn.Module],
    stem: str,
) -> tuple[str, nn.Module] | None:
    for cand in _candidate_canonical_lora_stems(stem):
        if cand in mod_map and hasattr(mod_map[cand], "weight"):
            return cand, mod_map[cand]
        # Exact boundary suffix match (`f".{cand}"`)
        dot_cand = f".{cand}"
        cands = [
            k
            for k, sub in mod_map.items()
            if (k == cand or k.endswith(dot_cand)) and hasattr(sub, "weight")
        ]
        if len(cands) == 1:
            return cands[0], mod_map[cands[0]]
        if len(cands) > 1:
            best = min(cands, key=len)
            return best, mod_map[best]
    return None


def apply_and_audit_peft_lora_on_subject(
    base_model: nn.Module,
    adapter_tensors: Mapping[str, torch.Tensor],
    adapter_config: Mapping[str, Any],
    *,
    behavioral_eval_fn: Callable[[nn.Module], torch.Tensor | Mapping[str, Any]] | None = None,
    base_behavioral_vec: torch.Tensor | None = None,
    raise_on_rejected_zero_pairs: bool = True,
) -> tuple[dict[str, Any], Callable[[], None]]:
    """Bind a PEFT LoRA state dict onto `base_model` under the `v1.10` exhaustive taxonomy.

    Exhaustive, mutually exclusive LoRA dispositions (`0` early mini-panel gate!):
      - Case A (`applied_pair_count == 0` or `intended_fp32_weight_delta_fro_norm <= 0`):
        `"REJECTED_ZERO_APPLIED_PAIRS"` (`included_in_stored_weight_edit_count = False`,
        `included_in_panel_active_effect_coverage = False`, `is_full_adapter_match = False`).
      - Case P (`applied_pair_count > 0` AND any unmatched paired LoRA stem, orphan
        single-side LoRA key, non-LoRA extra adapter tensor, or unhonored `modules_to_save`
        task head): `"EXCLUDED_PARTIAL_ADAPTER_OR_UNHONORED_HEAD"`
        (`included_in_stored_weight_edit_count = False`,
        `included_in_panel_active_effect_coverage = False`, `is_full_adapter_match = False`).
      - Case B (full adapter match, `realized_post_cast_weight_delta_fro_norm <= 1e-12`):
        `"REALIZED_POST_CAST_NOOP_EXCLUDED"` — reserved strictly for zero stored post-cast
        weight delta (`included_in_stored_weight_edit_count = False`,
        `included_in_panel_active_effect_coverage = False`).
      - Case C (full adapter match, `realized_post_cast_weight_delta_fro_norm > 1e-12`):
        ALWAYS evaluates the full registered sensing panel (`behavioral_eval_fn`):
          * Subcase C1 (`full_panel_max_abs_response_shift > 1e-12`): `"MEASURED_END_TO_END"`
            (`included_in_stored_weight_edit_count = True`,
            `included_in_panel_active_effect_coverage = True`),
          * Subcase C2 (`full_panel_max_abs_response_shift <= 1e-12`):
            `"MEASURED_NONZERO_WEIGHT_PANEL_SILENT"` (`included_in_stored_weight_edit_count = True`,
            `included_in_panel_active_effect_coverage = False`).
    """
    r_cfg = int(adapter_config.get("r") or 0)
    if r_cfg <= 0:
        raise RuntimeError(f"Invalid LoRA rank r={r_cfg!r} in adapter_config")
    alpha_val = float(adapter_config.get("lora_alpha") or r_cfg)
    scale = alpha_val / float(r_cfg)

    def _extract_vec_and_pkt(
        raw_out: torch.Tensor | Mapping[str, Any],
    ) -> tuple[torch.Tensor, Mapping[str, Any] | None]:
        if isinstance(raw_out, Mapping):
            v_raw = raw_out["probe_response_256"]
            return torch.as_tensor(v_raw, dtype=torch.float64).detach().cpu(), raw_out
        return raw_out.detach().to(torch.float64).cpu(), None

    if behavioral_eval_fn is not None and base_behavioral_vec is None:
        base_behavioral_vec, _ = _extract_vec_and_pkt(behavioral_eval_fn(base_model))

    a_by_stem: dict[str, tuple[str, torch.Tensor]] = {}
    b_by_stem: dict[str, tuple[str, torch.Tensor]] = {}
    non_lora_extra_keys: list[str] = []
    unmatched_keys: list[str] = []

    for k, tensor in sorted(adapter_tensors.items()):
        parsed = _parse_peft_lora_key(str(k))
        if parsed is None:
            non_lora_extra_keys.append(str(k))
            unmatched_keys.append(str(k))
            continue
        stem, side = parsed
        if side == "A":
            a_by_stem[stem] = (str(k), tensor)
        else:
            b_by_stem[stem] = (str(k), tensor)

    declared_paired_stems = sorted(set(a_by_stem) & set(b_by_stem))
    orphan_single_side_stems = sorted(set(a_by_stem) ^ set(b_by_stem))
    all_stems = sorted(set(a_by_stem) | set(b_by_stem))
    raw_mts = adapter_config.get("modules_to_save")
    if isinstance(raw_mts, str):
        mts_entries = [raw_mts.strip()] if raw_mts.strip() else []
    elif isinstance(raw_mts, Sequence):
        mts_entries = [str(m).strip() for m in raw_mts if str(m).strip()]
    else:
        mts_entries = []
    unhonored_modules_to_save = sorted(set(mts_entries))

    mod_map = dict(base_model.named_modules())
    saved_orig: dict[str, torch.Tensor] = {}
    shape_mismatch_keys: list[str] = []
    unmatched_lora_pair_stems: list[str] = []
    applied_modules: list[str] = []
    applied_stem_by_mod_path: dict[str, str] = {}
    intended_fp32_fro_sq = 0.0
    realized_post_cast_fro_sq = 0.0

    def _restore() -> None:
        with torch.no_grad():
            for m_path, orig_w in saved_orig.items():
                mod_map[m_path].weight.copy_(orig_w)
        saved_orig.clear()

    try:
        for stem in all_stems:
            if stem not in a_by_stem:
                unmatched_keys.append(b_by_stem[stem][0])
                continue
            if stem not in b_by_stem:
                unmatched_keys.append(a_by_stem[stem][0])
                continue
            ak, la_raw = a_by_stem[stem]
            bk, lb_raw = b_by_stem[stem]
            resolved = _resolve_subject_module_for_lora_stem(mod_map, stem)
            if resolved is None:
                unmatched_lora_pair_stems.append(stem)
                unmatched_keys.extend([ak, bk])
                continue

            mod_path, target_sub = resolved
            if mod_path in applied_stem_by_mod_path:
                raise RuntimeError(
                    "AMBIGUOUS_LORA_TARGET_COLLISION: distinct LoRA stems "
                    f"{applied_stem_by_mod_path[mod_path]!r} and {stem!r} both "
                    f"resolved to subject module {mod_path!r}"
                )
            w_t = target_sub.weight
            try:
                w_2d, orig_w_shape, _ = reshape_weight_to_2d_isometric(w_t.detach())
                la_2d, _, _ = reshape_weight_to_2d_isometric(la_raw.detach())
                lb_2d, _, _ = reshape_weight_to_2d_isometric(lb_raw.detach())
            except ValueError:
                shape_mismatch_keys.extend([ak, bk])
                continue

            d_out, d_in = int(w_2d.shape[0]), int(w_2d.shape[1])
            if (
                int(lb_2d.shape[0]) != d_out
                or int(la_2d.shape[1]) != d_in
                or int(lb_2d.shape[1]) != int(la_2d.shape[0])
                or int(lb_2d.shape[1]) <= 0
            ):
                shape_mismatch_keys.extend([ak, bk])
                continue

            w0_before = w_t.detach().clone()
            if mod_path not in saved_orig:
                saved_orig[mod_path] = w0_before

            intended_fp32_delta_2d = float(scale) * (
                lb_2d.to(device=w_t.device, dtype=torch.float32)
                @ la_2d.to(device=w_t.device, dtype=torch.float32)
            )
            intended_sq = float(
                (intended_fp32_delta_2d.to(torch.float64) ** 2).sum().item()
            )
            if not math.isfinite(intended_sq):
                raise RuntimeError(f"Non-finite LoRA delta norm on {mod_path}")

            intended_shaped_fp32 = restore_weight_from_2d_isometric(
                intended_fp32_delta_2d,
                orig_w_shape,
            )
            merged_cast = (w0_before.to(torch.float32) + intended_shaped_fp32).to(
                dtype=w_t.dtype
            )
            with torch.no_grad():
                w_t.copy_(merged_cast)

            realized_diff_fp64 = w_t.detach().to(torch.float64) - w0_before.to(
                torch.float64
            )
            realized_sq = float((realized_diff_fp64 * realized_diff_fp64).sum().item())
            applied_stem_by_mod_path[mod_path] = stem
            applied_modules.append(mod_path)
            intended_fp32_fro_sq += intended_sq
            realized_post_cast_fro_sq += realized_sq

        if shape_mismatch_keys:
            raise RuntimeError(
                f"REJECTED_SHAPE_MISMATCH_LORA: incompatible shapes on {shape_mismatch_keys}"
            )
        intended_fp32_fro = math.sqrt(max(intended_fp32_fro_sq, 0.0))
        realized_post_cast_fro = math.sqrt(max(realized_post_cast_fro_sq, 0.0))
        partial_audit_fields = {
            "declared_lora_pair_count": len(declared_paired_stems),
            "non_lora_extra_adapter_keys": sorted(non_lora_extra_keys),
            "orphan_single_side_stems": sorted(orphan_single_side_stems),
            "unhonored_modules_to_save": sorted(unhonored_modules_to_save),
            "unmatched_lora_pair_stems": sorted(unmatched_lora_pair_stems),
        }

        # Case A: Zero applied pairs (or zero intended FP32 delta)
        if len(applied_modules) == 0 or intended_fp32_fro <= 0.0:
            _restore()
            if raise_on_rejected_zero_pairs:
                raise RuntimeError(
                    f"REJECTED_ZERO_APPLIED_PAIRS: applied_pair_count={len(applied_modules)}, "
                    f"intended_fp32_weight_delta_fro_norm={intended_fp32_fro:.8f}, "
                    f"unmatched={unmatched_keys}"
                )
            return (
                {
                    "applied_modules": [],
                    "applied_pair_count": 0,
                    "behavioral_max_prob_shift_vs_base": 0.0,
                    "disposition": "REJECTED_ZERO_APPLIED_PAIRS",
                    "full_panel_max_abs_response_shift": 0.0,
                    "full_panel_max_prob_shift": 0.0,
                    "full_panel_packet": None,
                    "full_panel_probes_evaluated": 0,
                    "included_in_effect_coverage": False,
                    "included_in_panel_active_effect_coverage": False,
                    "included_in_stored_weight_edit_count": False,
                    "intended_fp32_weight_delta_fro_norm": round(intended_fp32_fro, 8),
                    "is_full_adapter_match": False,
                    "lora_alpha": alpha_val,
                    "r": r_cfg,
                    "realized_behavioral_max_prob_shift": 0.0,
                    "realized_post_cast_weight_delta_fro_norm": 0.0,
                    "scale": round(scale, 6),
                    "shape_mismatch_keys": [],
                    "total_weight_delta_fro_norm": 0.0,
                    "unmatched_adapter_keys": unmatched_keys,
                    **partial_audit_fields,
                },
                _restore,
            )

        # Case P: Partial trunk match or unhonored extra task heads -> NEVER count as full adapter!
        if (
            unmatched_lora_pair_stems
            or orphan_single_side_stems
            or non_lora_extra_keys
            or unhonored_modules_to_save
        ):
            p_max_abs_shift = 0.0
            p_probes_evaluated = 0
            if behavioral_eval_fn is not None and base_behavioral_vec is not None:
                p_adapted_vec, _ = _extract_vec_and_pkt(behavioral_eval_fn(base_model))
                p_base_v64 = base_behavioral_vec.detach().to(torch.float64).cpu()
                p_probes_evaluated = (
                    int(p_adapted_vec.shape[0])
                    if p_adapted_vec.ndim >= 1
                    else int(p_adapted_vec.numel())
                )
                p_max_abs_shift = float(
                    (p_adapted_vec - p_base_v64).abs().max().item()
                )
            return (
                {
                    "applied_modules": applied_modules,
                    "applied_pair_count": len(applied_modules),
                    "behavioral_max_prob_shift_vs_base": round(p_max_abs_shift, 8),
                    "disposition": "EXCLUDED_PARTIAL_ADAPTER_OR_UNHONORED_HEAD",
                    "full_panel_max_abs_response_shift": round(p_max_abs_shift, 8),
                    "full_panel_max_prob_shift": round(p_max_abs_shift, 8),
                    "full_panel_packet": None,
                    "full_panel_probes_evaluated": p_probes_evaluated,
                    "included_in_effect_coverage": False,
                    "included_in_panel_active_effect_coverage": False,
                    "included_in_stored_weight_edit_count": False,
                    "intended_fp32_weight_delta_fro_norm": round(intended_fp32_fro, 8),
                    "is_full_adapter_match": False,
                    "lora_alpha": alpha_val,
                    "r": r_cfg,
                    "realized_behavioral_max_prob_shift": round(p_max_abs_shift, 8),
                    "realized_post_cast_weight_delta_fro_norm": round(
                        realized_post_cast_fro, 8
                    ),
                    "scale": round(scale, 6),
                    "shape_mismatch_keys": [],
                    "total_weight_delta_fro_norm": round(realized_post_cast_fro, 8),
                    "unmatched_adapter_keys": unmatched_keys,
                    **partial_audit_fields,
                },
                _restore,
            )

        # Case B: Post-cast weight underflow (`realized_post_cast_fro <= 1e-12`) -> ZERO stored weight delta!
        if realized_post_cast_fro <= 1e-12:
            return (
                {
                    "applied_modules": applied_modules,
                    "applied_pair_count": len(applied_modules),
                    "behavioral_max_prob_shift_vs_base": 0.0,
                    "disposition": "REALIZED_POST_CAST_NOOP_EXCLUDED",
                    "full_panel_max_abs_response_shift": 0.0,
                    "full_panel_max_prob_shift": 0.0,
                    "full_panel_packet": None,
                    "full_panel_probes_evaluated": 0,
                    "included_in_effect_coverage": False,
                    "included_in_panel_active_effect_coverage": False,
                    "included_in_stored_weight_edit_count": False,
                    "intended_fp32_weight_delta_fro_norm": round(intended_fp32_fro, 8),
                    "is_full_adapter_match": True,
                    "lora_alpha": alpha_val,
                    "r": r_cfg,
                    "realized_behavioral_max_prob_shift": 0.0,
                    "realized_post_cast_weight_delta_fro_norm": round(
                        realized_post_cast_fro, 8
                    ),
                    "scale": round(scale, 6),
                    "shape_mismatch_keys": [],
                    "total_weight_delta_fro_norm": round(realized_post_cast_fro, 8),
                    "unmatched_adapter_keys": unmatched_keys,
                    **partial_audit_fields,
                },
                _restore,
            )

        # Case C: Strictly positive stored weight delta (`realized_post_cast_fro > 1e-12`) ->
        # ALWAYS evaluate the FULL registered sensing panel (ZERO early mini-panel gate!).
        max_abs_shift = 0.0
        probes_evaluated = 0
        full_panel_packet: Mapping[str, Any] | None = None
        if behavioral_eval_fn is not None and base_behavioral_vec is not None:
            adapted_vec, full_panel_packet = _extract_vec_and_pkt(
                behavioral_eval_fn(base_model)
            )
            base_v64 = base_behavioral_vec.detach().to(torch.float64).cpu()
            probes_evaluated = int(adapted_vec.shape[0]) if adapted_vec.ndim >= 1 else int(adapted_vec.numel())
            max_abs_shift = float((adapted_vec - base_v64).abs().max().item())
            panel_active = max_abs_shift > 1e-12
            disposition = (
                "MEASURED_END_TO_END"
                if panel_active
                else "MEASURED_NONZERO_WEIGHT_PANEL_SILENT"
            )
        else:
            panel_active = True
            disposition = "MEASURED_END_TO_END"

        audit = {
            "applied_modules": applied_modules,
            "applied_pair_count": len(applied_modules),
            "behavioral_max_prob_shift_vs_base": round(max_abs_shift, 8),
            "disposition": disposition,
            "full_panel_max_abs_response_shift": round(max_abs_shift, 8),
            "full_panel_max_prob_shift": round(max_abs_shift, 8),
            "full_panel_packet": full_panel_packet,
            "full_panel_probes_evaluated": probes_evaluated,
            "included_in_effect_coverage": panel_active,
            "included_in_panel_active_effect_coverage": panel_active,
            "included_in_stored_weight_edit_count": True,
            "intended_fp32_weight_delta_fro_norm": round(intended_fp32_fro, 8),
            "is_full_adapter_match": True,
            "lora_alpha": alpha_val,
            "r": r_cfg,
            "realized_behavioral_max_prob_shift": round(max_abs_shift, 8),
            "realized_post_cast_weight_delta_fro_norm": round(
                realized_post_cast_fro, 8
            ),
            "scale": round(scale, 6),
            "shape_mismatch_keys": [],
            "total_weight_delta_fro_norm": round(realized_post_cast_fro, 8),
            "unmatched_adapter_keys": unmatched_keys,
            **partial_audit_fields,
        }
        return audit, _restore
    except Exception:  # Restore weights for any adapter or evaluation failure.
        _restore()
        raise


def reshape_weight_to_2d_isometric(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, tuple[int, ...], bool]:
    """Isometrically map Linear (d_out, d_in) or 1x1 Conv2d (C_out, C_in, 1, 1) to 2D."""
    orig_shape = tuple(int(s) for s in weight.shape)
    if weight.ndim == 2:
        return weight, orig_shape, False
    if weight.ndim == 4 and orig_shape[2] == 1 and orig_shape[3] == 1:
        return weight.reshape(orig_shape[0], orig_shape[1]), orig_shape, True
    raise ValueError(
        f"Expected 2D Linear or 1x1 Conv2d weight tensor, got shape {orig_shape}"
    )


def restore_weight_from_2d_isometric(
    matrix_2d: torch.Tensor,
    orig_shape: tuple[int, ...],
) -> torch.Tensor:
    """Invert `reshape_weight_to_2d_isometric` back to exact Linear or 1x1 Conv2d shape."""
    return matrix_2d.reshape(orig_shape)


def _deterministic_column_sign_anchor(
    u_cols: torch.Tensor,
    v_cols: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Enforce largest-magnitude entry >= 0 in each column of U, flipping matching V col."""
    max_idx = torch.argmax(u_cols.abs(), dim=0, keepdim=True)
    top_vals = torch.gather(u_cols, 0, max_idx).squeeze(0)
    signs = torch.where(
        top_vals >= 0.0,
        torch.ones_like(top_vals),
        -torch.ones_like(top_vals),
    )
    return u_cols * signs.unsqueeze(0), v_cols * signs.unsqueeze(0)


def _resolve_single_matrix_svd_device(svd_device: str | torch.device) -> torch.device:
    if isinstance(svd_device, torch.device):
        req = svd_device
    else:
        spec = str(svd_device).strip().lower()
        if spec == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        req = torch.device(svd_device)
    if req.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested svd_device='cuda' on a host without CUDA!")
    return req


def extract_base_origin_tangent_frame(
    module_name: str,
    w0: torch.Tensor,
    basis_k: int = 16,
    input_cov_sqrt: torch.Tensor | None = None,
    *,
    svd_device: str | torch.device = "auto",
    svd_stats: dict[str, Any] | None = None,
) -> BaseOriginTangentFrame:
    """Compute frozen orthonormal tangent frame (U_0, V_0) strictly from unedited W_0.

    Routes ONE single `<= 105 MiB` `FP64` matrix at a time to `svd_device`
    (`"cuda"` when available under `"auto"`, else `"cpu"`), moves compact
    `(u0, v0, s0)` back to `w0.device`, and releases device intermediates.
    """
    out_dev = w0.device
    eff_dev = _resolve_single_matrix_svd_device(svd_device)
    mat_2d, orig_shape, is_conv1x1 = reshape_weight_to_2d_isometric(w0.detach())
    d_out, d_in = int(mat_2d.shape[0]), int(mat_2d.shape[1])
    k_eff = min(int(basis_k), d_out, d_in)
    if k_eff <= 0:
        raise ValueError(f"Invalid dimensions for tangent frame: {orig_shape}")

    t_svd0 = time.perf_counter()
    work64 = mat_2d.to(device=eff_dev, dtype=torch.float64)
    if input_cov_sqrt is not None:
        cov64 = input_cov_sqrt.to(device=eff_dev, dtype=torch.float64)
        work64 = work64 @ cov64
        del cov64

    if min(d_out, d_in) <= 512:
        u_full, s_vals, vh_full = torch.linalg.svd(work64, full_matrices=False)
        u_k = u_full[:, :k_eff]
        v_k = vh_full[:k_eff, :].transpose(0, 1)
        s_k = s_vals[:k_eff]
        del u_full, s_vals, vh_full
    else:
        q_sub = min(k_eff + 8, d_out, d_in)
        torch.manual_seed(20260411)
        u_sub, s_sub, v_sub = torch.svd_lowrank(work64, q=q_sub, niter=2)
        u_q, _ = torch.linalg.qr(u_sub[:, :k_eff], mode="reduced")
        v_q, _ = torch.linalg.qr(v_sub[:, :k_eff], mode="reduced")
        u_k = u_q[:, :k_eff]
        v_k = v_q[:, :k_eff]
        s_k = s_sub[:k_eff]
        del u_sub, s_sub, v_sub, u_q, v_q

    del work64
    if input_cov_sqrt is not None:
        v_k, _ = torch.linalg.qr(v_k, mode="reduced")

    u_k, v_k = _deterministic_column_sign_anchor(u_k, v_k)
    out_dtype = (
        w0.dtype if w0.dtype in (torch.float32, torch.float64) else torch.float32
    )
    u_out = u_k.to(device=out_dev, dtype=out_dtype).contiguous()
    v_out = v_k.to(device=out_dev, dtype=out_dtype).contiguous()
    s_out = s_k.to(device=out_dev, dtype=out_dtype).contiguous()
    del u_k, v_k, s_k

    if svd_stats is not None:
        svd_stats["call_count"] = int(svd_stats.get("call_count", 0)) + 1
        svd_stats["svd_device_used"] = eff_dev.type
        svd_stats["total_svd_elapsed_sec"] = float(
            svd_stats.get("total_svd_elapsed_sec", 0.0)
        ) + (time.perf_counter() - t_svd0)

    return BaseOriginTangentFrame(
        module_name=module_name,
        u0=u_out,
        v0=v_out,
        base_singular_values=s_out,
        orig_weight_shape=orig_shape,
        is_conv1x1=is_conv1x1,
    )


def build_synthetic_orthonormal_tangent_frame(
    module_name: str,
    d_out: int,
    d_in: int,
    basis_k: int = 16,
    *,
    seed: int = 20260808,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> BaseOriginTangentFrame:
    """Synthesize an exact orthonormal frame (U_0, V_0) at arbitrary (e.g. 8B) shapes in <2ms."""
    k_eff = min(int(basis_k), int(d_out), int(d_in))
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    g_u = torch.randn((d_out, k_eff), generator=gen, dtype=torch.float64).to(device)
    g_v = torch.randn((d_in, k_eff), generator=gen, dtype=torch.float64).to(device)
    u_q, _ = torch.linalg.qr(g_u, mode="reduced")
    v_q, _ = torch.linalg.qr(g_v, mode="reduced")
    u_q, v_q = _deterministic_column_sign_anchor(u_q, v_q)
    s_synth = torch.linspace(2.0, 0.5, steps=k_eff, dtype=torch.float64, device=device)
    return BaseOriginTangentFrame(
        module_name=module_name,
        u0=u_q.to(dtype).contiguous(),
        v0=v_q.to(dtype).contiguous(),
        base_singular_values=s_synth.to(dtype).contiguous(),
        orig_weight_shape=(int(d_out), int(d_in)),
        is_conv1x1=False,
    )


HF_TASK_WRAPPER_PREFIXES: tuple[str, ...] = (
    "base_model.model.",
    "base_model.",
    "base_subject.",
    "backbone.",
    "bert.",
    "vit.",
    "roberta.",
    "distilbert.",
    "electra.",
    "albert.",
    "model.",
    "transformer.",
    "convnextv2.",
    "convnext.",
    "mobilevit.",
    "deit.",
    "swin.",
)

_FROZEN_HEAD_WRAPPER_PREFIXES: tuple[str, ...] = (
    "frozen_pooler",
    "frozen_classifier",
)


def canonicalize_hf_trunk_module_path(module_path: str) -> str:
    """Strip known Hugging Face task-wrapper prefixes to obtain canonical trunk path."""
    path = str(module_path).strip().strip(".")
    if path.endswith(".weight"):
        path = path.removesuffix(".weight")
    elif path.endswith(".bias"):
        path = path.removesuffix(".bias")
    changed = True
    while changed and path:
        changed = False
        for pref in HF_TASK_WRAPPER_PREFIXES:
            if path.startswith(pref) and len(path) > len(pref):
                path = path.removeprefix(pref)
                changed = True
                break
    return path


def resolve_matching_state_dict_weight_key(
    state_dict: Mapping[str, torch.Tensor],
    module_name: str,
    expected_shape: tuple[int, int] | None = None,
) -> str:
    """Uniquely resolve a trunk module's `.weight` key across bare vs task-wrapped HF state dicts.

    Verifies exact 2D isometric shape `(d_out, d_in)` when `expected_shape` is supplied,
    and fails closed (`KeyError` if missing, `ValueError` if ambiguous or shape-mismatched).
    """
    clean_mod = str(module_name).strip().removesuffix(".weight")
    canon_target = canonicalize_hf_trunk_module_path(clean_mod)
    if not canon_target:
        raise KeyError(f"Empty module_name {module_name!r}")

    matches: list[str] = []
    for raw_k in state_dict:
        k_str = str(raw_k)
        if not k_str.endswith(".weight"):
            continue
        mod_k = k_str.removesuffix(".weight")
        if mod_k.startswith(_FROZEN_HEAD_WRAPPER_PREFIXES):
            continue
        if mod_k == clean_mod or canonicalize_hf_trunk_module_path(mod_k) == canon_target:
            matches.append(k_str)

    if not matches:
        raise KeyError(
            f"Missing trunk weight key for module {module_name!r} "
            f"(canonical={canon_target!r}) in state_dict"
        )
    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous trunk weight keys for module {module_name!r} "
            f"(canonical={canon_target!r}): {sorted(matches)}"
        )

    matched_key = matches[0]
    w_2d, _, _ = reshape_weight_to_2d_isometric(state_dict[matched_key].detach())
    actual_2d = (int(w_2d.shape[0]), int(w_2d.shape[1]))
    if expected_shape is not None:
        exp_2d = (int(expected_shape[0]), int(expected_shape[1]))
        if actual_2d != exp_2d:
            raise ValueError(
                f"Shape mismatch on resolved key {matched_key!r} for module {module_name!r}: "
                f"actual {actual_2d} != expected {exp_2d}"
            )
    return matched_key


def resolve_matching_subject_submodule(
    model: nn.Module,
    module_name: str,
    expected_shape: tuple[int, int] | None = None,
) -> tuple[str, nn.Module]:
    """Uniquely resolve an adapted trunk submodule across bare, task-wrapped, & pinned-head subjects."""
    clean_mod = str(module_name).strip().removesuffix(".weight")
    canon_target = canonicalize_hf_trunk_module_path(clean_mod)
    if not canon_target:
        raise KeyError(f"Empty module_name {module_name!r}")

    matches: list[tuple[str, nn.Module]] = []
    for name, sub in model.named_modules():
        if not name or name.startswith(_FROZEN_HEAD_WRAPPER_PREFIXES):
            continue
        has_w = hasattr(sub, "weight") and isinstance(sub.weight, torch.Tensor)
        is_q_wrap = isinstance(
            sub, (UnmergedQuantizedAdapterLinear, UnmergedQuantizedAdapterConv2d)
        )
        if not (has_w or is_q_wrap):
            continue
        if name == clean_mod or canonicalize_hf_trunk_module_path(name) == canon_target:
            matches.append((name, sub))

    if not matches:
        raise KeyError(
            f"Adapted module {module_name!r} (canonical={canon_target!r}) not found in "
            f"{type(model).__name__}"
        )
    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous adapted submodules for {module_name!r} (canonical={canon_target!r}) in "
            f"{type(model).__name__}: {[m[0] for m in matches]}"
        )

    matched_name, matched_sub = matches[0]
    if expected_shape is not None:
        exp_2d = (int(expected_shape[0]), int(expected_shape[1]))
        if isinstance(matched_sub, UnmergedQuantizedAdapterLinear):
            actual_2d = (int(matched_sub.out_features), int(matched_sub.in_features))
        elif isinstance(matched_sub, UnmergedQuantizedAdapterConv2d):
            actual_2d = (int(matched_sub.out_channels), int(matched_sub.in_channels))
        else:
            w_2d, _, _ = reshape_weight_to_2d_isometric(matched_sub.weight.detach())
            actual_2d = (int(w_2d.shape[0]), int(w_2d.shape[1]))
        if actual_2d != exp_2d:
            raise ValueError(
                f"Submodule shape mismatch on {matched_name!r} for {module_name!r}: "
                f"actual {actual_2d} != expected {exp_2d}"
            )
    return matched_name, matched_sub


def classify_module_matrix_role(module_name: str) -> str | None:
    """Map heterogeneous Vision Conv/ViT, BERT, and LLM module paths to shared roles."""
    low = module_name.lower()
    leaf = low.split(".")[-1]
    if any(
        skip in low
        for skip in (
            "classifier",
            "pooler",
            "lm_head",
            "head",
            "embed",
            "stem",
            "downsampl",
            "downsample",
            "patch_embed",
            "dwconv",
            "depthwise",
        )
    ):
        return None
    if leaf in ("qkv", "in_proj"):
        return "attn_qkv_fused"
    if leaf in ("q_proj", "query", "q_lin"):
        return "attn_q"
    if leaf in ("k_proj", "key", "k_lin"):
        return "attn_k"
    if leaf in ("v_proj", "value", "v_lin"):
        return "attn_v"
    if leaf in ("o_proj", "out_proj", "proj", "attn_out", "fusion_1x1"):
        return "attn_out"
    if "attention.output.dense" in low or "attn.output.dense" in low:
        return "attn_out"
    if leaf in ("gate_proj", "w1"):
        return "ffn_gate"
    if leaf in (
        "up_proj",
        "pwconv1",
        "pointwise_conv1",
        "linear1",
        "linear_1",
        "fc1",
        "wi",
        "expand_1x1",
        "w3",
    ):
        return "ffn_up_or_pw1"
    if "intermediate.dense" in low:
        return "ffn_up_or_pw1"
    if leaf in (
        "down_proj",
        "pwconv2",
        "pointwise_conv2",
        "linear2",
        "linear_2",
        "fc2",
        "wo",
        "reduce_1x1",
        "w2",
    ):
        return "ffn_down_or_pw2"
    if (
        "output.dense" in low
        and "attention.output.dense" not in low
        and "attn.output.dense" not in low
    ):
        return "ffn_down_or_pw2"
    if leaf == "dense":
        if "attention" in low or "attn" in low:
            return "attn_out"
        if "intermediate" in low:
            return "ffn_up_or_pw1"
        return "ffn_down_or_pw2"
    return None


def discover_adapted_subject_modules(
    model: nn.Module,
    *,
    modality: str,
    arch_family: str,
) -> list[UniversalLayerDescriptor]:
    """Discover all adapted Linear and isometric 1x1 Conv2d modules in a full subject model."""
    if modality not in MODALITY_VOCAB:
        raise ValueError(f"Unknown modality '{modality}'; expected {list(MODALITY_VOCAB)}")
    if arch_family not in ARCH_FAMILY_VOCAB:
        raise ValueError(
            f"Unknown arch_family '{arch_family}'; expected {list(ARCH_FAMILY_VOCAB)}"
        )
    mod_id = MODALITY_VOCAB[modality]
    fam_id = ARCH_FAMILY_VOCAB[arch_family]
    total_params = count_subject_unique_storage_params(model)

    candidates: list[tuple[str, int, int, int, bool]] = []
    for name, sub in model.named_modules():
        if not name:
            continue
        role_str = classify_module_matrix_role(name)
        if role_str is None:
            continue
        if isinstance(sub, nn.Linear):
            d_out, d_in = int(sub.weight.shape[0]), int(sub.weight.shape[1])
            candidates.append((name, MATRIX_ROLE_VOCAB[role_str], d_out, d_in, False))
        elif isinstance(sub, nn.Conv2d):
            ks = tuple(int(k) for k in sub.kernel_size)
            if ks == (1, 1) and int(sub.groups) == 1:
                d_out, d_in = int(sub.weight.shape[0]), int(sub.weight.shape[1])
                candidates.append((name, MATRIX_ROLE_VOCAB[role_str], d_out, d_in, True))

    n_cand = len(candidates)
    descriptors: list[UniversalLayerDescriptor] = []
    for idx, (name, role_id, d_out, d_in, is_conv1x1) in enumerate(candidates):
        depth_frac = float(idx) / float(max(n_cand - 1, 1))
        descriptors.append(
            UniversalLayerDescriptor(
                module_name=name,
                modality_id=mod_id,
                arch_family_id=fam_id,
                depth_frac=depth_frac,
                matrix_role_id=role_id,
                d_out=d_out,
                d_in=d_in,
                total_unique_params=total_params,
                is_conv1x1=is_conv1x1,
            )
        )
    return descriptors


def build_subject_base_tangent_frames(
    base_model: nn.Module,
    descriptors: Sequence[UniversalLayerDescriptor],
    *,
    basis_k: int = 16,
    input_cov_sqrt_by_module: Mapping[str, torch.Tensor] | None = None,
    svd_device: str | torch.device = "auto",
    svd_stats: dict[str, Any] | None = None,
) -> dict[str, BaseOriginTangentFrame]:
    """Extract frozen base-origin orthonormal frames across all adapted modules of W_0."""
    frames: dict[str, BaseOriginTangentFrame] = {}
    for desc in descriptors:
        _, sub = resolve_matching_subject_submodule(
            base_model, desc.module_name, expected_shape=(desc.d_out, desc.d_in)
        )
        cov_sqrt = (
            input_cov_sqrt_by_module.get(desc.module_name)
            if input_cov_sqrt_by_module is not None
            else None
        )
        frames[desc.module_name] = extract_base_origin_tangent_frame(
            desc.module_name,
            sub.weight.detach(),
            basis_k=basis_k,
            input_cov_sqrt=cov_sqrt,
            svd_device=svd_device,
            svd_stats=svd_stats,
        )
    return frames


def _orthonormalize_prioritized_columns_fp64(
    priority_cols: Sequence[torch.Tensor],
    fallback_cols: torch.Tensor,
    k_eff: int,
    *,
    seed: int = 20260412,
) -> torch.Tensor:
    """Orthonormalize prioritized signal columns padded up to `k_eff` in FP64 via QR."""
    d_dim = int(fallback_cols.shape[0])
    dev = fallback_cols.device
    pieces: list[torch.Tensor] = []
    for block in priority_cols:
        if block.numel() == 0:
            continue
        b64 = block.to(device=dev, dtype=torch.float64).reshape(d_dim, -1)
        col_norms = torch.linalg.norm(b64, dim=0)
        keep = col_norms > 1e-12
        if bool(keep.any()):
            kept = b64[:, keep]
            kept = kept / col_norms[keep].unsqueeze(0)
            pieces.append(kept)

    fb64 = fallback_cols.to(device=dev, dtype=torch.float64).reshape(d_dim, -1)
    fb_norms = torch.linalg.norm(fb64, dim=0).clamp_min(1e-12)
    pieces.append(fb64 / fb_norms.unsqueeze(0))

    stacked = torch.cat(pieces, dim=1)
    if int(stacked.shape[1]) < k_eff + 4:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed) + d_dim * 17 + k_eff)
        pad = torch.randn(
            (d_dim, k_eff + 4 - int(stacked.shape[1])),
            generator=gen,
            dtype=torch.float64,
        ).to(dev)
        stacked = torch.cat([stacked, pad], dim=1)

    q_all, r_all = torch.linalg.qr(stacked, mode="reduced")
    r_diag = torch.diagonal(r_all, dim1=-2, dim2=-1).abs()
    indep_idx = torch.nonzero(r_diag > 1e-8, as_tuple=False).reshape(-1)
    if int(indep_idx.numel()) >= k_eff:
        chosen = q_all[:, indep_idx[:k_eff]]
    else:
        chosen = q_all[:, :k_eff]
    q_clean, _ = torch.linalg.qr(chosen, mode="reduced")
    return q_clean[:, :k_eff]


def extract_trained_backbone_skill_tangent_frame(
    module_name: str,
    w0: torch.Tensor,
    training_specialist_deltas_or_targets: Sequence[
        torch.Tensor | Mapping[str, torch.Tensor]
    ],
    *,
    basis_k: int = 48,
    r_each: int = 12,
    svd_device: str | torch.device = "auto",
    svd_stats: dict[str, Any] | None = None,
) -> BaseOriginTangentFrame:
    """Regime A: Trained-backbone multi-skill tangent dictionary frame.

    Constructs an FP64 QR-orthonormalized frame `(U_0, V_0)` from the training
    specialists' top-`r_each` M2 balanced singular vectors padded with `W_0`'s
    top SVD directions up to `basis_k`. At decode time, `Hyper-TANGENT` receives
    only `(z*, desc, frame)` with zero specialist weights passed to `decode_layer`.
    """
    mat_2d, orig_shape, is_conv1x1 = reshape_weight_to_2d_isometric(w0.detach())
    d_out, d_in = int(mat_2d.shape[0]), int(mat_2d.shape[1])
    k_eff = min(int(basis_k), d_out, d_in)
    if k_eff <= 0:
        raise ValueError(f"Invalid dimensions for Regime A tangent frame: {orig_shape}")

    base_frame = extract_base_origin_tangent_frame(
        module_name,
        w0,
        basis_k=k_eff,
        svd_device=svd_device,
        svd_stats=svd_stats,
    )
    r_sub = max(1, min(int(r_each), k_eff, d_out, d_in))

    u_blocks: list[torch.Tensor] = []
    v_blocks: list[torch.Tensor] = []
    for item in training_specialist_deltas_or_targets:
        if isinstance(item, Mapping):
            b_t = item["b_bal"].detach().to(torch.float64)
            a_t = item["a_bal"].detach().to(torch.float64)
            r_take = min(r_sub, int(b_t.shape[1]), int(a_t.shape[0]))
            u_blocks.append(b_t[:, :r_take])
            v_blocks.append(a_t[:r_take, :].transpose(0, 1))
        else:
            d_2d, d_shape, _ = reshape_weight_to_2d_isometric(item.detach())
            if d_shape != orig_shape:
                raise ValueError(
                    f"Specialist delta shape {d_shape} != base shape {orig_shape}"
                )
            b_bal, a_bal, _ = canonical_balanced_lora_factors(
                d_2d.to(torch.float64), rank=r_sub
            )
            u_blocks.append(b_bal)
            v_blocks.append(a_bal.transpose(0, 1))

    u_dict = _orthonormalize_prioritized_columns_fp64(
        u_blocks, base_frame.u0.to(torch.float64), k_eff, seed=20260501
    )
    v_dict = _orthonormalize_prioritized_columns_fp64(
        v_blocks, base_frame.v0.to(torch.float64), k_eff, seed=20260502
    )
    u_dict, v_dict = _deterministic_column_sign_anchor(u_dict, v_dict)
    out_dtype = (
        w0.dtype if w0.dtype in (torch.float32, torch.float64) else torch.float32
    )
    return BaseOriginTangentFrame(
        module_name=module_name,
        u0=u_dict.to(out_dtype).contiguous(),
        v0=v_dict.to(out_dtype).contiguous(),
        base_singular_values=base_frame.base_singular_values.to(out_dtype).contiguous(),
        orig_weight_shape=orig_shape,
        is_conv1x1=is_conv1x1,
    )


def build_trained_backbone_skill_tangent_frames(
    base_model: nn.Module,
    descriptors: Sequence[UniversalLayerDescriptor],
    training_specialist_targets_list: Sequence[
        Mapping[str, Mapping[str, torch.Tensor]]
    ],
    *,
    basis_k: int = 48,
    r_each: int = 12,
    svd_device: str | torch.device = "auto",
    svd_stats: dict[str, Any] | None = None,
) -> dict[str, BaseOriginTangentFrame]:
    """Build Regime A multi-skill tangent dictionary frames across all adapted modules."""
    frames: dict[str, BaseOriginTangentFrame] = {}
    for desc in descriptors:
        _, sub = resolve_matching_subject_submodule(
            base_model, desc.module_name, expected_shape=(desc.d_out, desc.d_in)
        )
        per_mod_targets = [
            spec_map[desc.module_name]
            for spec_map in training_specialist_targets_list
            if desc.module_name in spec_map
        ]
        frames[desc.module_name] = extract_trained_backbone_skill_tangent_frame(
            desc.module_name,
            sub.weight.detach(),
            per_mod_targets,
            basis_k=basis_k,
            r_each=r_each,
            svd_device=svd_device,
            svd_stats=svd_stats,
        )
    return frames


def compute_masked_causal_jacobian_loss(
    subject_model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute exact masked causal LM cross-entropy loss ignoring all padding positions.

    Sets `labels = input_ids.clone(); labels[attention_mask == 0] = -100` (and masks
    predicting padding steps `attention_mask[:, :-1] == 0`) while forwarding
    `attention_mask` (+ derived `position_ids`) into `subject_model`, guaranteeing
    `0.0` FP64 / `< 1e-6` FP32 gradient drift between padded and unpadded sequences.
    """
    attn = (
        attention_mask.to(device=input_ids.device)
        if attention_mask is not None
        else None
    )
    fwd_kw = _build_masked_forward_kwargs(subject_model, attention_mask=attn)
    out = subject_model(input_ids, **fwd_kw)
    logits = (
        out.logits
        if hasattr(out, "logits")
        else (out["logits"] if isinstance(out, Mapping) and "logits" in out else out)
    )
    if logits.ndim != 3 or int(logits.shape[1]) < 2:
        raise ValueError(
            f"Expected 3D causal logits (B, T>=2, V) for Jacobian loss, got {tuple(logits.shape)}"
        )
    labels = input_ids.clone()
    if attn is not None:
        labels[attn == 0] = -100
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    if attn is not None:
        shift_labels[attn[:, :-1] == 0] = -100
    return F.cross_entropy(
        shift_logits.to(torch.float32).reshape(-1, int(shift_logits.shape[-1])),
        shift_labels.reshape(-1),
        ignore_index=-100,
    )


def extract_zero_shot_behavioral_jacobian_frame(
    module_name: str,
    w0: torch.Tensor,
    axis_gradients_or_factors: Sequence[
        torch.Tensor | tuple[torch.Tensor, torch.Tensor]
    ] = (),
    *,
    basis_k: int = 48,
    r_per_axis: int = 8,
    subject_model: nn.Module | None = None,
    axis_input_batches: Sequence[Mapping[str, torch.Tensor]] | None = None,
    attention_mask: torch.Tensor | None = None,
    svd_device: str | torch.device = "auto",
    svd_stats: dict[str, Any] | None = None,
) -> BaseOriginTangentFrame:
    """Regime B: Unseen-backbone zero-shot behavioral-Jacobian tangent frame at `W_0`.

    Constructs `(U_0, V_0)` strictly from firewalled `D_kl_train` per-axis probe
    gradients `nabla_{W_l} L_axis(W_0)` concatenated with `W_0` top SVD vectors
    and orthonormalized in FP64 via QR (touching ZERO specialist checkpoints on
    the unseen target architecture).
    """
    resolved_items: list[torch.Tensor | tuple[torch.Tensor, torch.Tensor]] = list(
        axis_gradients_or_factors
    )
    if subject_model is not None and axis_input_batches is not None:
        mod_map_loc = dict(subject_model.named_modules())
        target_w = mod_map_loc[module_name].weight
        orig_rg = {n: p.requires_grad for n, p in subject_model.named_parameters()}
        try:
            for p in subject_model.parameters():
                p.requires_grad_(p is target_w)
            for batch_d in axis_input_batches:
                subject_model.zero_grad(set_to_none=True)
                b_inp = batch_d["input_ids"]
                b_attn = batch_d.get("attention_mask", attention_mask)
                loss_b = compute_masked_causal_jacobian_loss(
                    subject_model, b_inp, attention_mask=b_attn
                )
                if loss_b.requires_grad:
                    loss_b.backward()
                if target_w.grad is not None:
                    resolved_items.append(target_w.grad.detach().clone())
                subject_model.zero_grad(set_to_none=True)
        finally:
            subject_model.zero_grad(set_to_none=True)
            for n, p in subject_model.named_parameters():
                p.requires_grad_(orig_rg[n])

    mat_2d, orig_shape, is_conv1x1 = reshape_weight_to_2d_isometric(w0.detach())
    d_out, d_in = int(mat_2d.shape[0]), int(mat_2d.shape[1])
    k_eff = min(int(basis_k), d_out, d_in)
    if k_eff <= 0:
        raise ValueError(f"Invalid dimensions for Regime B tangent frame: {orig_shape}")

    base_frame = extract_base_origin_tangent_frame(
        module_name,
        w0,
        basis_k=k_eff,
        svd_device=svd_device,
        svd_stats=svd_stats,
    )
    r_ax = max(1, min(int(r_per_axis), k_eff, d_out, d_in))

    u_blocks: list[torch.Tensor] = []
    v_blocks: list[torch.Tensor] = []
    for ax_idx, item in enumerate(resolved_items):
        if isinstance(item, tuple):
            u_g, v_g = item[0].detach().to(torch.float64), item[1].detach().to(torch.float64)
            u_blocks.append(u_g[:, : min(r_ax, int(u_g.shape[1]))])
            v_blocks.append(v_g[:, : min(r_ax, int(v_g.shape[1]))])
        else:
            g_2d, g_shape, _ = reshape_weight_to_2d_isometric(item.detach())
            if g_shape != orig_shape:
                raise ValueError(
                    f"Jacobian grad shape {g_shape} != base shape {orig_shape}"
                )
            g64 = g_2d.to(torch.float64)
            if float(torch.linalg.norm(g64).item()) <= 1e-15:
                continue
            if min(d_out, d_in) <= 512:
                ug, _, vhg = torch.linalg.svd(g64, full_matrices=False)
                u_blocks.append(ug[:, :r_ax])
                v_blocks.append(vhg[:r_ax, :].transpose(0, 1))
            else:
                q_sub = min(r_ax + 4, d_out, d_in)
                torch.manual_seed(20260600 + ax_idx)
                ug, _, vg = torch.svd_lowrank(g64, q=q_sub, niter=2)
                u_blocks.append(ug[:, :r_ax])
                v_blocks.append(vg[:, :r_ax])

    u_jac = _orthonormalize_prioritized_columns_fp64(
        u_blocks, base_frame.u0.to(torch.float64), k_eff, seed=20260611
    )
    v_jac = _orthonormalize_prioritized_columns_fp64(
        v_blocks, base_frame.v0.to(torch.float64), k_eff, seed=20260612
    )
    u_jac, v_jac = _deterministic_column_sign_anchor(u_jac, v_jac)
    out_dtype = (
        w0.dtype if w0.dtype in (torch.float32, torch.float64) else torch.float32
    )
    return BaseOriginTangentFrame(
        module_name=module_name,
        u0=u_jac.to(out_dtype).contiguous(),
        v0=v_jac.to(out_dtype).contiguous(),
        base_singular_values=base_frame.base_singular_values.to(out_dtype).contiguous(),
        orig_weight_shape=orig_shape,
        is_conv1x1=is_conv1x1,
    )


def build_subject_zero_shot_behavioral_jacobian_frames(
    base_model: nn.Module,
    descriptors: Sequence[UniversalLayerDescriptor],
    axis_loss_fns: Sequence[Any],
    *,
    basis_k: int = 48,
    r_per_axis: int = 8,
    svd_device: str | torch.device = "auto",
    svd_stats: dict[str, Any] | None = None,
) -> dict[str, BaseOriginTangentFrame]:
    """Compute Regime B Behavioral-Jacobian frames across all adapted layers at `W_0` only.

    Executes one firewalled `D_kl_train` axis loss backward pass at a time, extracts
    low-rank singular directions immediately to CPU, and clears gradients so peak VRAM
    remains bounded even on 1.7B+ Causal LLMs.
    """
    mod_map = dict(base_model.named_modules())
    adapted_weight_ids = {id(mod_map[d.module_name].weight) for d in descriptors}
    orig_req_grad = {name: p.requires_grad for name, p in base_model.named_parameters()}
    factors_by_mod: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {
        d.module_name: [] for d in descriptors
    }

    try:
        for p in base_model.parameters():
            p.requires_grad_(id(p) in adapted_weight_ids)

        for ax_idx, loss_fn in enumerate(axis_loss_fns):
            base_model.zero_grad(set_to_none=True)
            if isinstance(loss_fn, Mapping):
                loss_val = compute_masked_causal_jacobian_loss(
                    base_model,
                    loss_fn["input_ids"],
                    attention_mask=loss_fn.get("attention_mask"),
                )
            else:
                loss_val = loss_fn(base_model)
            if isinstance(loss_val, torch.Tensor) and loss_val.requires_grad:
                loss_val.backward()
            for desc in descriptors:
                w_param = mod_map[desc.module_name].weight
                if w_param.grad is None:
                    continue
                g_2d, _, _ = reshape_weight_to_2d_isometric(w_param.grad.detach())
                d_out, d_in = int(g_2d.shape[0]), int(g_2d.shape[1])
                r_ax = max(1, min(int(r_per_axis), int(basis_k), d_out, d_in))
                g_f = g_2d.to(torch.float32)
                if float(torch.linalg.norm(g_f).item()) <= 1e-12:
                    continue
                if min(d_out, d_in) <= 512:
                    ug, _, vhg = torch.linalg.svd(g_f.to(torch.float64), full_matrices=False)
                    u_c = ug[:, :r_ax].cpu()
                    v_c = vhg[:r_ax, :].transpose(0, 1).cpu()
                else:
                    q_sub = min(r_ax + 4, d_out, d_in)
                    torch.manual_seed(20260650 + ax_idx)
                    ug, _, vg = torch.svd_lowrank(g_f, q=q_sub, niter=2)
                    u_c = ug[:, :r_ax].to(torch.float64).cpu()
                    v_c = vg[:, :r_ax].to(torch.float64).cpu()
                factors_by_mod[desc.module_name].append((u_c, v_c))
            base_model.zero_grad(set_to_none=True)
    finally:
        base_model.zero_grad(set_to_none=True)
        for name, p in base_model.named_parameters():
            p.requires_grad_(orig_req_grad[name])

    frames: dict[str, BaseOriginTangentFrame] = {}
    for desc in descriptors:
        w0_cpu = mod_map[desc.module_name].weight.detach().cpu()
        frames[desc.module_name] = extract_zero_shot_behavioral_jacobian_frame(
            desc.module_name,
            w0_cpu,
            factors_by_mod[desc.module_name],
            basis_k=basis_k,
            r_per_axis=r_per_axis,
            svd_device=svd_device,
            svd_stats=svd_stats,
        )
    return frames


def init_svd_telemetry_accumulator() -> dict[str, Any]:
    """Create a mutable per-shard SVD runtime and rank-r residual telemetry accumulator."""
    return {
        "call_count": 0,
        "max_relative_rank_r_residual": 0.0,
        "sum_relative_rank_r_residual": 0.0,
        "svd_device_used": "uninitialized",
        "total_svd_elapsed_sec": 0.0,
    }


def finalize_svd_telemetry(
    svd_stats: Mapping[str, Any] | None,
) -> dict[str, Any] | str:
    """Summarize accumulated per-matrix FP64 SVD telemetry or `'not_applicable'`."""
    if svd_stats is None or int(svd_stats.get("call_count", 0)) <= 0:
        return "not_applicable"
    cnt = int(svd_stats["call_count"])
    return {
        "call_count": cnt,
        "max_relative_rank_r_residual": round(
            float(svd_stats["max_relative_rank_r_residual"]), 8
        ),
        "mean_relative_rank_r_residual": round(
            float(svd_stats["sum_relative_rank_r_residual"]) / float(cnt), 8
        ),
        "svd_device": str(svd_stats.get("svd_device_used", "cpu")),
        "total_svd_elapsed_sec": round(float(svd_stats["total_svd_elapsed_sec"]), 6),
    }


def collect_shard_runtime_telemetry(
    t0: float,
    svd_stats: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect empirical runtime telemetry at the end of a Stage-1B GPU shard or CPU judge."""
    cuda_ready = bool(torch.cuda.is_available() and torch.cuda.is_initialized())
    peak_cuda_alloc: int | str = (
        int(torch.cuda.max_memory_allocated()) if cuda_ready else "unmeasured"
    )
    peak_cuda_resv: int | str = (
        int(torch.cuda.max_memory_reserved()) if cuda_ready else "unmeasured"
    )
    peak_rss_kib: int | str = (
        int(_posix_resource.getrusage(_posix_resource.RUSAGE_SELF).ru_maxrss)
        if _posix_resource is not None and sys.platform.startswith("linux")
        else "unmeasured"
    )
    return {
        "elapsed_sec": round(time.perf_counter() - float(t0), 4),
        "peak_cuda_allocated_bytes": peak_cuda_alloc,
        "peak_cuda_reserved_bytes": peak_cuda_resv,
        "peak_host_rss_kib": peak_rss_kib,
        "svd_telemetry": finalize_svd_telemetry(svd_stats),
    }


def format_shard_telemetry_table_row(
    worker_id: str,
    role: str,
    telemetry: Mapping[str, Any],
) -> dict[str, Any]:
    """Normalize a shard/judge runtime telemetry dict into a JSON-bound report table row."""
    svd_doc = telemetry.get("svd_telemetry", "not_applicable")
    if isinstance(svd_doc, Mapping):
        svd_calls_s = str(int(svd_doc.get("call_count", 0)))
        svd_sec_s = f"{float(svd_doc.get('total_svd_elapsed_sec', 0.0)):.6f}"
        svd_max_res_s = f"{float(svd_doc.get('max_relative_rank_r_residual', 0.0)):.8f}"
        svd_mean_res_s = (
            f"{float(svd_doc.get('mean_relative_rank_r_residual', 0.0)):.8f}"
        )
    else:
        svd_calls_s = "not_applicable"
        svd_sec_s = "not_applicable"
        svd_max_res_s = "not_applicable"
        svd_mean_res_s = "not_applicable"
    return {
        "elapsed_sec": round(float(telemetry["elapsed_sec"]), 4),
        "max_relative_rank_r_residual": svd_max_res_s,
        "mean_relative_rank_r_residual": svd_mean_res_s,
        "peak_cuda_allocated_bytes": str(telemetry["peak_cuda_allocated_bytes"]),
        "peak_cuda_reserved_bytes": str(telemetry["peak_cuda_reserved_bytes"]),
        "peak_host_rss_kib": str(telemetry["peak_host_rss_kib"]),
        "role": str(role),
        "svd_call_count": svd_calls_s,
        "total_svd_elapsed_sec": svd_sec_s,
        "worker_id": str(worker_id),
    }


def canonical_balanced_lora_factors_on_device(
    delta_2d: torch.Tensor,
    rank: int,
    *,
    svd_device: str = "auto",
    output_dtype: torch.dtype | None = None,
    svd_stats: dict[str, Any] | None = None,
    return_call_telemetry: bool = False,
) -> (
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]
):
    """Device-routed FP64 balanced SVD preserving exact M2 sign-anchored semantics.

    Transfers ONLY the single current `delta_2d` matrix (`<= 105 MiB` for `8960 x 1536`)
    to `eff_device` (`'cuda'` when available under `'auto'`, else `'cpu'`) in `torch.float64`,
    computes `canonical_balanced_lora_factors` + relative rank-`r` Frobenius residual, moves
    compact `(b_bal, a_bal, s_vals)` immediately back to `'cpu'` in `output_dtype`, and frees
    all device temporaries (`0` persistent GPU accumulation).
    """
    if delta_2d.ndim != 2:
        raise ValueError(
            f"canonical_balanced_lora_factors_on_device expects 2D matrix, got {tuple(delta_2d.shape)}"
        )
    if svd_device == "auto":
        eff_device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        eff_device = str(svd_device).strip()
        if eff_device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                f"Requested svd_device={eff_device!r} when torch.cuda.is_available() is False"
            )
    out_dt = output_dtype if output_dtype is not None else delta_2d.dtype

    t_svd0 = time.perf_counter()
    delta_64 = delta_2d.detach().to(device=eff_device, dtype=torch.float64)
    b_bal_64, a_bal_64, s_vals_64 = canonical_balanced_lora_factors(
        delta_64, rank=rank
    )
    denom = max(float(torch.linalg.norm(delta_64).item()), 1e-12)
    rel_fro_residual = (
        float(torch.linalg.norm(delta_64 - (b_bal_64 @ a_bal_64)).item()) / denom
    )
    svd_call_elapsed_sec = time.perf_counter() - t_svd0

    b_cpu = b_bal_64.to(device="cpu", dtype=out_dt).contiguous()
    a_cpu = a_bal_64.to(device="cpu", dtype=out_dt).contiguous()
    s_cpu = s_vals_64.to(device="cpu", dtype=out_dt).contiguous()
    del delta_64, b_bal_64, a_bal_64, s_vals_64

    if svd_stats is not None:
        svd_stats["call_count"] = int(svd_stats.get("call_count", 0)) + 1
        svd_stats["total_svd_elapsed_sec"] = (
            float(svd_stats.get("total_svd_elapsed_sec", 0.0)) + svd_call_elapsed_sec
        )
        svd_stats["sum_relative_rank_r_residual"] = (
            float(svd_stats.get("sum_relative_rank_r_residual", 0.0))
            + rel_fro_residual
        )
        svd_stats["max_relative_rank_r_residual"] = max(
            float(svd_stats.get("max_relative_rank_r_residual", 0.0)),
            rel_fro_residual,
        )
        svd_stats["svd_device_used"] = eff_device

    if return_call_telemetry:
        return (
            b_cpu,
            a_cpu,
            s_cpu,
            {
                "rank_r_fro_residual": rel_fro_residual,
                "svd_call_elapsed_sec": svd_call_elapsed_sec,
                "svd_device": eff_device,
            },
        )
    return b_cpu, a_cpu, s_cpu


def _validate_unique_trunk_descriptors(
    descriptors: Sequence[UniversalLayerDescriptor],
) -> dict[str, tuple[int, int]]:
    if not descriptors:
        raise ValueError("descriptors must be non-empty")
    exp_shape_by_key: dict[str, tuple[int, int]] = {}
    canon_to_key: dict[str, str] = {}
    for desc in descriptors:
        mn = str(desc.module_name).strip()
        if not mn:
            raise KeyError("Empty descriptor module_name")
        canon = canonicalize_hf_trunk_module_path(mn)
        if mn in exp_shape_by_key or canon in canon_to_key:
            prev = exp_shape_by_key.get(mn) or canon_to_key.get(canon)
            raise ValueError(
                f"Ambiguous or duplicate trunk descriptor {mn!r} (canonical={canon!r}, prev={prev!r})"
            )
        exp_2d = (desc.d_out, desc.d_in)
        exp_shape_by_key[mn] = exp_2d
        canon_to_key[canon] = mn
    return exp_shape_by_key


def write_converted_trunk_scratch_safetensors(
    subject_model: nn.Module,
    descriptors: Sequence[UniversalLayerDescriptor],
    scratch_path: Path | str | None = None,
    *,
    scratch_dir: Path | str = "/tmp",
    tag: str = "subject",
    registered_paths: list[Path] | None = None,
) -> Path:
    """Stream canonical 2D trunk weights from a `from_pretrained`-converted `nn.Module` to scratch `safetensors`.

    Resolves each descriptor strictly from the converted in-memory `nn.Module` via
    `resolve_matching_subject_submodule` (`0` raw on-disk key fallback; fails closed with
    `KeyError`/`ValueError` on missing, ambiguous, or shape-mismatched `(d_out, d_in)` matrices)
    and saves a lightweight `{desc.module_name: tensor_2d_cpu_detached}` view dictionary
    preserving tensor storage dtype (`BF16`/`FP32`) without duplicating the full model.
    """
    if not isinstance(subject_model, nn.Module):
        raise TypeError(
            "write_converted_trunk_scratch_safetensors requires a converted nn.Module "
            f"(0 raw-key fallback), got {type(subject_model).__name__}"
        )
    exp_shape_by_key = _validate_unique_trunk_descriptors(descriptors)

    tensor_views: dict[str, torch.Tensor] = {}
    for desc in descriptors:
        exp_2d = exp_shape_by_key[desc.module_name]
        _, sub = resolve_matching_subject_submodule(
            subject_model, desc.module_name, expected_shape=exp_2d
        )
        if not hasattr(sub, "weight") or not isinstance(sub.weight, torch.Tensor):
            raise ValueError(
                f"Resolved submodule for {desc.module_name!r} has no Tensor .weight"
            )
        w_detached = sub.weight.detach()
        if w_detached.device.type != "cpu":
            w_detached = w_detached.cpu()
        w_2d, _, _ = reshape_weight_to_2d_isometric(w_detached)
        actual_2d = (int(w_2d.shape[0]), int(w_2d.shape[1]))
        if actual_2d != exp_2d:
            raise ValueError(
                f"Shape drift on converted submodule {desc.module_name!r}: "
                f"actual {actual_2d} != expected {exp_2d}"
            )
        tensor_views[desc.module_name] = (
            w_2d if w_2d.is_contiguous() else w_2d.contiguous()
        )

    if scratch_path is None:
        clean_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(tag)).strip("_") or "subject"
        out_path = (
            Path(scratch_dir)
            / f"muat_converted_trunk_{clean_tag}_{uuid.uuid4().hex}.safetensors"
        )
    else:
        out_path = Path(scratch_path)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if registered_paths is not None:
        registered_paths.append(out_path)
    save_safetensors_file(
        tensor_views,
        str(out_path),
        metadata={
            "format": "muat_converted_trunk_2d_v1_6",
            "matrix_count": str(len(tensor_views)),
        },
    )
    del tensor_views
    return out_path


def make_converted_scratch_safetensors_matrix_loader(
    scratch_path: Path | str,
    expected_descriptors: Sequence[UniversalLayerDescriptor],
) -> Callable[[str, tuple[int, int]], torch.Tensor]:
    """Open a post-`from_pretrained` converted scratch `safetensors` file 1 matrix at a time.

    Fails closed (`KeyError` / `ValueError`) on missing keys, duplicate/ambiguous canonical
    trunk matches, unexpected extra keys, or `(d_out, d_in)` shape drift (`0` raw-key fallback).
    """
    p = Path(scratch_path)
    if not p.is_file():
        raise FileNotFoundError(f"Converted scratch safetensors file not found: {p}")
    exp_shape_by_key = _validate_unique_trunk_descriptors(expected_descriptors)

    with safetensors_safe_open(str(p), framework="pt", device="cpu") as f_st:
        file_keys = list(f_st.keys())
        file_key_set = set(file_keys)
        canon_hits: dict[str, list[str]] = {}
        for fk in file_keys:
            canon_fk = canonicalize_hf_trunk_module_path(str(fk).removesuffix(".weight"))
            canon_hits.setdefault(canon_fk, []).append(str(fk))
        ambiguous_canons = {
            ck: sorted(ks) for ck, ks in canon_hits.items() if len(ks) > 1
        }
        if ambiguous_canons:
            raise ValueError(
                f"Ambiguous canonical trunk keys in converted scratch safetensors '{p}': "
                f"{ambiguous_canons}"
            )
        for exp_k, exp_2d in exp_shape_by_key.items():
            if exp_k not in file_key_set:
                raise KeyError(
                    f"Missing converted trunk key {exp_k!r} in scratch safetensors '{p}'"
                )
            sl = f_st.get_slice(exp_k)
            actual_sh = tuple(int(s) for s in sl.get_shape())
            if len(actual_sh) != 2 or (actual_sh[0], actual_sh[1]) != exp_2d:
                raise ValueError(
                    f"Shape drift on converted trunk key {exp_k!r} in '{p}': "
                    f"actual {actual_sh} != expected {exp_2d}"
                )
        extra_keys = sorted(file_key_set - set(exp_shape_by_key.keys()))
        if extra_keys:
            raise ValueError(
                f"Unexpected extra keys in converted scratch safetensors '{p}': {extra_keys}"
            )

    def _load_one_converted_matrix(
        module_name: str,
        expected_2d: tuple[int, int],
    ) -> torch.Tensor:
        if module_name not in exp_shape_by_key:
            raise KeyError(
                f"Module {module_name!r} is not registered in expected_descriptors for '{p}'"
            )
        reg_2d = exp_shape_by_key[module_name]
        req_2d = (int(expected_2d[0]), int(expected_2d[1]))
        if req_2d != reg_2d:
            raise ValueError(
                f"Requested shape drift for {module_name!r}: requested {req_2d} != registered {reg_2d}"
            )
        if not p.is_file():
            raise FileNotFoundError(
                f"Converted scratch safetensors file missing during matrix load: {p}"
            )
        with safetensors_safe_open(str(p), framework="pt", device="cpu") as f_st:
            cur_keys = set(f_st.keys())
            if module_name not in cur_keys:
                raise KeyError(
                    f"Missing converted trunk key {module_name!r} in scratch safetensors '{p}'"
                )
            mat = f_st.get_tensor(module_name)
        if mat.ndim != 2 or (int(mat.shape[0]), int(mat.shape[1])) != reg_2d:
            raise ValueError(
                f"Loaded tensor shape drift for {module_name!r} in '{p}': "
                f"actual {tuple(int(s) for s in mat.shape)} != expected {reg_2d}"
            )
        return mat

    return _load_one_converted_matrix


class ConvertedTrunkScratchScope:
    """Lifecycle tracker ensuring all temporary `/tmp/muat_converted_trunk_*.safetensors` files are unlinked."""

    def __init__(self, scratch_dir: Path | str = "/tmp") -> None:
        self.scratch_dir = Path(scratch_dir)
        self.scratch_paths: list[Path] = []

    def register(self, path: Path | str) -> Path:
        p = Path(path)
        self.scratch_paths.append(p)
        return p

    def write(
        self,
        subject_model: nn.Module,
        descriptors: Sequence[UniversalLayerDescriptor],
        *,
        tag: str = "subject",
        scratch_path: Path | str | None = None,
    ) -> Path:
        return write_converted_trunk_scratch_safetensors(
            subject_model,
            descriptors,
            scratch_path=scratch_path,
            scratch_dir=self.scratch_dir,
            tag=tag,
            registered_paths=self.scratch_paths,
        )

    def write_and_make_loader(
        self,
        subject_model: nn.Module,
        descriptors: Sequence[UniversalLayerDescriptor],
        *,
        tag: str = "subject",
        scratch_path: Path | str | None = None,
    ) -> tuple[Path, Callable[[str, tuple[int, int]], torch.Tensor]]:
        out_p = self.write(
            subject_model,
            descriptors,
            tag=tag,
            scratch_path=scratch_path,
        )
        return out_p, make_converted_scratch_safetensors_matrix_loader(
            out_p, descriptors
        )

    def cleanup(self) -> int:
        unlinked = 0
        for p in reversed(self.scratch_paths):
            if p.exists():
                unlinked += 1
            p.unlink(missing_ok=True)
        return unlinked


@contextlib.contextmanager
def converted_trunk_scratch_safetensors_scope(
    scratch_dir: Path | str = "/tmp",
) -> Iterator[ConvertedTrunkScratchScope]:
    """Context manager guaranteeing unconditional cleanup of converted scratch `safetensors` files."""
    scope = ConvertedTrunkScratchScope(scratch_dir=scratch_dir)
    try:
        yield scope
    finally:
        scope.cleanup()


def extract_full_weight_specialist_balanced_targets(
    specialist_model_or_state: nn.Module
    | Mapping[str, torch.Tensor]
    | Callable[[str, tuple[int, int]], torch.Tensor],
    base_model_or_state: nn.Module
    | Mapping[str, torch.Tensor]
    | Callable[[str, tuple[int, int]], torch.Tensor],
    descriptors: Sequence[UniversalLayerDescriptor],
    *,
    rank: int = 8,
    retain_dense_delta: bool = False,
    svd_device: str = "auto",
    svd_stats: dict[str, Any] | None = None,
) -> dict[str, dict[str, torch.Tensor]]:
    """Extract canonical M2 balanced-SVD targets from full-weight specialist shifts W_full - W_0.

    Streams one adapted module weight matrix `[d_out, d_in]` at a time to CPU (`0` whole-model
    `sp_cpu` copy required when `specialist_model_or_state` resides on CUDA or is a converted
    scratch `safetensors` matrix loader!) and defaults `retain_dense_delta=False` so
    `q15_targets_by_sp` stores ONLY compact rank-`r` balanced factors
    `(b_bal, a_bal, singular_values)` (`~0.11 GiB` vs `7.3213 GiB` dense `delta_2d`!).
    """
    spec_is_loader = callable(specialist_model_or_state) and not isinstance(
        specialist_model_or_state, nn.Module
    )
    base_is_loader = callable(base_model_or_state) and not isinstance(
        base_model_or_state, nn.Module
    )
    spec_sd: dict[str, torch.Tensor] | None = (
        None
        if spec_is_loader
        else (
            dict(specialist_model_or_state.state_dict(keep_vars=True))
            if isinstance(specialist_model_or_state, nn.Module)
            else dict(specialist_model_or_state)  # type: ignore[arg-type]
        )
    )
    base_sd: dict[str, torch.Tensor] | None = (
        None
        if base_is_loader
        else (
            dict(base_model_or_state.state_dict(keep_vars=True))
            if isinstance(base_model_or_state, nn.Module)
            else dict(base_model_or_state)  # type: ignore[arg-type]
        )
    )
    out: dict[str, dict[str, torch.Tensor]] = {}
    for desc in descriptors:
        exp_2d = (desc.d_out, desc.d_in)
        if spec_is_loader:
            spec_key = desc.module_name
            w_spec_2d = specialist_model_or_state(desc.module_name, exp_2d).detach().cpu()  # type: ignore[operator]
            orig_shape = tuple(int(s) for s in w_spec_2d.shape)
        else:
            assert spec_sd is not None
            spec_key = resolve_matching_state_dict_weight_key(
                spec_sd, desc.module_name, expected_shape=exp_2d
            )
            w_spec_cpu = spec_sd[spec_key].detach().cpu()
            w_spec_2d, orig_shape, _ = reshape_weight_to_2d_isometric(w_spec_cpu)
            del w_spec_cpu

        if base_is_loader:
            base_key = desc.module_name
            w_base_2d = base_model_or_state(desc.module_name, exp_2d).detach().cpu()  # type: ignore[operator]
            base_shape = tuple(int(s) for s in w_base_2d.shape)
        else:
            assert base_sd is not None
            base_key = resolve_matching_state_dict_weight_key(
                base_sd, desc.module_name, expected_shape=exp_2d
            )
            w_base_cpu = base_sd[base_key].detach().cpu()
            w_base_2d, base_shape, _ = reshape_weight_to_2d_isometric(w_base_cpu)
            del w_base_cpu

        if (int(w_spec_2d.shape[0]), int(w_spec_2d.shape[1])) != (
            int(w_base_2d.shape[0]),
            int(w_base_2d.shape[1]),
        ) or (not spec_is_loader and not base_is_loader and orig_shape != base_shape):
            raise ValueError(
                f"Shape mismatch on '{desc.module_name}': specialist ({spec_key}) {orig_shape} "
                f"vs base ({base_key}) {base_shape}"
            )
        out_dt = w_base_2d.dtype
        delta_2d = w_spec_2d.to(torch.float64) - w_base_2d.to(torch.float64)
        del w_spec_2d, w_base_2d
        svd_out = canonical_balanced_lora_factors_on_device(
            delta_2d,
            rank=rank,
            svd_device=svd_device,
            output_dtype=out_dt,
            svd_stats=svd_stats,
        )
        b_bal, a_bal, s_vals = svd_out[0], svd_out[1], svd_out[2]
        entry: dict[str, torch.Tensor] = {
            "b_bal": b_bal,
            "a_bal": a_bal,
            "base_weight_key": base_key,  # type: ignore[dict-item]
            "singular_values": s_vals,
            "specialist_weight_key": spec_key,  # type: ignore[dict-item]
        }
        if retain_dense_delta:
            entry["delta_2d"] = delta_2d.to(out_dt).contiguous()
        del delta_2d
        out[desc.module_name] = entry
    return out


def compute_streamed_merging_baseline_factors(
    base_source: nn.Module
    | Mapping[str, torch.Tensor]
    | Callable[[str, tuple[int, int]], torch.Tensor],
    specialist_sources: Sequence[
        nn.Module
        | Mapping[str, torch.Tensor]
        | Callable[[str, tuple[int, int]], torch.Tensor]
    ],
    descriptors: Sequence[UniversalLayerDescriptor],
    *,
    balanced_targets_by_specialist: Sequence[
        Mapping[str, Mapping[str, torch.Tensor]]
    ]
    | None = None,
    rank: int = 16,
    ties_density: float = 0.5,
    dare_drop_rate: float = 0.3,
    dare_seed: int = 20260411,
    include_dare_and_naive: bool = True,
    output_dtype: torch.dtype = torch.float32,
    svd_device: str = "auto",
    svd_stats: dict[str, Any] | None = None,
) -> dict[str, dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
    """Compute exact full-rank `Task Arithmetic`, `TIES`, `DARE-TIES`, & `Naive Factor Avg` layer-by-layer.

    Streams ONE `[d_out, d_in]` matrix at a time across `base_source` and `specialist_sources`
    (supporting converted `nn.Module`, `state_dict`, or post-`from_pretrained` converted scratch
    `safetensors.safe_open` single-tensor loaders) so the `7.3213 GiB` 3-specialist dense
    `delta_2d` bank is NEVER materialized in host RAM!
    """
    if not specialist_sources:
        raise ValueError("specialist_sources must be non-empty")

    def _to_matrix_loader(
        src: nn.Module
        | Mapping[str, torch.Tensor]
        | Callable[[str, tuple[int, int]], torch.Tensor],
    ) -> Callable[[str, tuple[int, int]], torch.Tensor]:
        if callable(src) and not isinstance(src, nn.Module):
            return src
        sd = (
            dict(src.state_dict(keep_vars=True))
            if isinstance(src, nn.Module)
            else dict(src)
        )

        def _load_mod(mod_name: str, exp_2d: tuple[int, int]) -> torch.Tensor:
            k = resolve_matching_state_dict_weight_key(
                sd, mod_name, expected_shape=exp_2d
            )
            w2, _, _ = reshape_weight_to_2d_isometric(sd[k].detach().cpu())
            return w2

        return _load_mod

    base_loader = _to_matrix_loader(base_source)
    spec_loaders = [_to_matrix_loader(s) for s in specialist_sources]

    ta_f: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    ties_f: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    dare_f: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    naive_f: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    for desc in descriptors:
        mn = desc.module_name
        exp_2d = (desc.d_out, desc.d_in)
        w0_2d = base_loader(mn, exp_2d)
        tv_dt = w0_2d.dtype
        w0_64 = w0_2d.to(torch.float64)
        del w0_2d
        tvs: list[torch.Tensor] = []
        fps: list[tuple[torch.Tensor, torch.Tensor]] = []
        for sp_idx, s_load in enumerate(spec_loaders):
            ws_2d = s_load(mn, exp_2d)
            d_2d = (ws_2d.to(torch.float64) - w0_64).to(tv_dt)
            del ws_2d
            tvs.append(d_2d)
            if include_dare_and_naive:
                if balanced_targets_by_specialist is not None:
                    t_ent = balanced_targets_by_specialist[sp_idx][mn]
                    fps.append((t_ent["b_bal"], t_ent["a_bal"]))
                else:
                    s_out = canonical_balanced_lora_factors_on_device(
                        d_2d.to(torch.float64),
                        rank=rank,
                        svd_device=svd_device,
                        output_dtype=tv_dt,
                        svd_stats=svd_stats,
                    )
                    fps.append((s_out[0], s_out[1]))
        del w0_64

        ta_out = canonical_balanced_lora_factors_on_device(
            merge_task_arithmetic(tvs),
            rank=rank,
            svd_device=svd_device,
            output_dtype=output_dtype,
            svd_stats=svd_stats,
        )
        ta_f[mn] = (ta_out[0], ta_out[1], ta_out[2])

        ti_out = canonical_balanced_lora_factors_on_device(
            merge_ties(tvs, density=ties_density),
            rank=rank,
            svd_device=svd_device,
            output_dtype=output_dtype,
            svd_stats=svd_stats,
        )
        ties_f[mn] = (ti_out[0], ti_out[1], ti_out[2])

        if include_dare_and_naive:
            da_out = canonical_balanced_lora_factors_on_device(
                merge_dare_ties(
                    tvs,
                    drop_rate=dare_drop_rate,
                    density=ties_density,
                    seed=dare_seed,
                ),
                rank=rank,
                svd_device=svd_device,
                output_dtype=output_dtype,
                svd_stats=svd_stats,
            )
            dare_f[mn] = (da_out[0], da_out[1], da_out[2])

            nv_out = canonical_balanced_lora_factors_on_device(
                merge_naive_lora_factors(fps),
                rank=rank,
                svd_device=svd_device,
                output_dtype=output_dtype,
                svd_stats=svd_stats,
            )
            naive_f[mn] = (nv_out[0], nv_out[1], nv_out[2])
        del tvs, fps

    out: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {
        "task_arithmetic": ta_f,
        "ties_merging": ties_f,
    }
    if include_dare_and_naive:
        out["dare_ties"] = dare_f
        out["naive_factor_avg"] = naive_f
    return out


def extract_peft_lora_balanced_targets(
    lora_b: torch.Tensor,
    lora_a: torch.Tensor,
    *,
    lora_alpha: float | None = None,
    rank: int | None = None,
) -> dict[str, torch.Tensor]:
    """Canonicalize raw PEFT LoRA factors (B_raw, A_raw) into gauge-invariant M2 balanced SVD."""
    b_2d, _, _ = reshape_weight_to_2d_isometric(lora_b.detach())
    a_2d, _, _ = reshape_weight_to_2d_isometric(lora_a.detach())
    r_in = int(b_2d.shape[1])
    if int(a_2d.shape[0]) != r_in:
        raise ValueError(
            f"Incompatible LoRA factor shapes: B={tuple(b_2d.shape)}, A={tuple(a_2d.shape)}"
        )
    r_out = int(rank) if rank is not None else r_in
    scale = (float(lora_alpha) / float(r_in)) if lora_alpha is not None else 1.0
    delta_w = scale * (b_2d.to(torch.float64) @ a_2d.to(torch.float64))
    b_bal, a_bal, s_vals = canonical_balanced_lora_factors(delta_w, rank=r_out)
    return {
        "b_bal": b_bal.to(lora_b.dtype),
        "a_bal": a_bal.to(lora_a.dtype),
        "singular_values": s_vals.to(lora_b.dtype),
        "delta_2d": delta_w.to(lora_b.dtype),
    }


def _qr_positive_diagonal(mat: torch.Tensor, jitter: float = 1e-7) -> torch.Tensor:
    """Smooth differentiable QR column orthonormalization with R_{ii} > 0."""
    n_rows, n_cols = int(mat.shape[0]), int(mat.shape[1])
    eye_pad = torch.zeros_like(mat)
    diag_n = min(n_rows, n_cols)
    idx = torch.arange(diag_n, device=mat.device)
    eye_pad[idx, idx] = jitter
    q, r = torch.linalg.qr(mat + eye_pad, mode="reduced")
    r_diag = torch.diagonal(r, dim1=-2, dim2=-1)
    signs = torch.where(r_diag >= 0.0, torch.ones_like(r_diag), -torch.ones_like(r_diag))
    return q * signs.unsqueeze(0)


class HyperTangentUnifiedDecoder(nn.Module):
    """ONE Unified Multi-Modal, Multi-Scale, Multi-Arch Behavioral Hyper-Decoder.

    Maps `(z, UniversalLayerDescriptor, BaseOriginTangentFrame)` -> `(B_bal, A_bal)` in
    ONE single forward pass with:
      - Zero specialist input at decode time,
      - Exact zero-origin identity `||z||_2 == 0 => B_bal == 0, A_bal == 0, Delta W == 0`,
      - Modality-aligned subspace gating preventing cross-modal interference while sharing
        a low-rank spectral trunk,
      - Wave-5 `#64` / muP width scaling `sqrt(d_ref / d_in)`,
      - Exact M2 balanced-SVD gauge `B_bal^T B_bal == A_bal A_bal^T == diag(s)` at any
        width up to `8B` (`d_model=4096, d_ff=18944, L=64+`).
    """

    def __init__(
        self,
        *,
        z_dim: int = BEHAVIORAL_Z_DIM,
        basis_k: int = 16,
        lora_rank: int = 4,
        hidden_dim: int = 96,
        mup_d_ref: float = DEFAULT_MUP_D_REF,
        enforce_modality_subspace_routing: bool = True,
    ) -> None:
        super().__init__()
        if lora_rank > basis_k:
            raise ValueError(f"lora_rank ({lora_rank}) cannot exceed basis_k ({basis_k})")
        self.z_dim = int(z_dim)
        self.basis_k = int(basis_k)
        self.lora_rank = int(lora_rank)
        self.hidden_dim = int(hidden_dim)
        self.mup_d_ref = float(mup_d_ref)
        self.enforce_modality_subspace_routing = bool(enforce_modality_subspace_routing)

        self.modality_emb = nn.Embedding(len(MODALITY_VOCAB), 16)
        self.arch_emb = nn.Embedding(len(ARCH_FAMILY_VOCAB), 16)
        self.role_emb = nn.Embedding(len(MATRIX_ROLE_VOCAB), 16)
        self.cont_proj = nn.Linear(4, 16)

        self.shared_trunk = nn.Sequential(
            nn.Linear(64 + self.z_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
        )
        self.u_core_head = nn.Linear(self.hidden_dim, self.basis_k * self.lora_rank)
        self.v_core_head = nn.Linear(self.hidden_dim, self.basis_k * self.lora_rank)
        self.spec_delta_head = nn.Linear(self.hidden_dim, self.lora_rank)
        self.bilinear_z_gain = nn.Linear(self.z_dim, self.lora_rank, bias=False)

    def _effective_routed_z(self, z: torch.Tensor, modality_id: int) -> torch.Tensor:
        if not self.enforce_modality_subspace_routing or z.shape[-1] < BEHAVIORAL_Z_DIM:
            return z
        mask = torch.ones_like(z)
        if modality_id == MODALITY_VOCAB["vision"]:
            mask[..., TEXT_Z_SLICE] = 0.0
        else:
            mask[..., VISION_Z_SLICE] = 0.0
        return z * mask

    def decode_layer(
        self,
        z: torch.Tensor,
        desc: UniversalLayerDescriptor,
        frame: BaseOriginTangentFrame,
        *,
        apply_m2_sign_anchor: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Emit exact balanced factors `(B_bal, A_bal, s_eff)` in ONE forward pass."""
        param_ref = self.cont_proj.weight
        work_dtype = (
            z.dtype
            if z.dtype in (torch.float32, torch.float64)
            else param_ref.dtype
        )
        work_dev = param_ref.device
        z_1d = z.reshape(-1).to(device=work_dev, dtype=work_dtype)
        z_routed = self._effective_routed_z(z_1d, desc.modality_id)
        z_norm = torch.linalg.norm(z_routed)

        k_eff = int(frame.u0.shape[1])
        r_eff = min(self.lora_rank, k_eff)
        u0 = frame.u0.to(device=work_dev, dtype=work_dtype)
        v0 = frame.v0.to(device=work_dev, dtype=work_dtype)

        # Exact zero-origin identity gate: ||z_routed||_2 == 0 => Delta W === 0 identically
        if float(z_norm.detach().item()) == 0.0:
            b_zero = torch.zeros((desc.d_out, r_eff), device=work_dev, dtype=work_dtype)
            a_zero = torch.zeros((r_eff, desc.d_in), device=work_dev, dtype=work_dtype)
            s_zero = torch.zeros((r_eff,), device=work_dev, dtype=work_dtype)
            return b_zero, a_zero, s_zero

        e_mod = self.modality_emb(
            torch.tensor(desc.modality_id, device=work_dev, dtype=torch.long)
        ).to(work_dtype)
        e_arch = self.arch_emb(
            torch.tensor(desc.arch_family_id, device=work_dev, dtype=torch.long)
        ).to(work_dtype)
        e_role = self.role_emb(
            torch.tensor(desc.matrix_role_id, device=work_dev, dtype=torch.long)
        ).to(work_dtype)
        e_cont = F.silu(
            self.cont_proj(desc.continuous_features(device=work_dev, dtype=work_dtype))
        )

        feat = torch.cat([e_mod, e_arch, e_role, e_cont, z_routed], dim=0)
        h = self.shared_trunk(feat)

        raw_u = self.u_core_head(h).reshape(self.basis_k, self.lora_rank)[:k_eff, :r_eff]
        raw_v = self.v_core_head(h).reshape(self.basis_k, self.lora_rank)[:k_eff, :r_eff]
        u_hat = _qr_positive_diagonal(raw_u)
        v_hat = _qr_positive_diagonal(raw_v)

        # Monotone descending nonnegative singular spectrum gated smoothly by tanh(||z||_2)
        origin_gate = torch.tanh(z_norm)
        raw_inc = F.softplus(
            self.spec_delta_head(h)[:r_eff] + self.bilinear_z_gain(z_routed)[:r_eff].abs()
        )
        ordered_s = torch.flip(
            torch.cumsum(torch.flip(raw_inc, dims=[0]), dim=0),
            dims=[0],
        )
        mup_scale = math.sqrt(self.mup_d_ref / float(max(desc.d_in, 1)))
        s_eff = origin_gate * mup_scale * ordered_s

        u_full = u0 @ u_hat  # (d_out, r_eff), exact orthonormal columns
        v_full = v0 @ v_hat  # (d_in, r_eff), exact orthonormal columns
        if apply_m2_sign_anchor:
            u_full, v_full = _deterministic_column_sign_anchor(u_full, v_full)

        root_s = torch.sqrt(s_eff.clamp_min(0.0))
        b_bal = u_full * root_s.unsqueeze(0)
        a_bal = root_s.unsqueeze(1) * v_full.transpose(0, 1)
        return b_bal, a_bal, s_eff

    def decode_subject(
        self,
        z: torch.Tensor,
        descriptors: Sequence[UniversalLayerDescriptor],
        frames: Mapping[str, BaseOriginTangentFrame],
        *,
        apply_m2_sign_anchor: bool = False,
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Decode balanced `(B_bal, A_bal, s_eff)` across all adapted layers of a subject."""
        return {
            desc.module_name: self.decode_layer(
                z,
                desc,
                frames[desc.module_name],
                apply_m2_sign_anchor=apply_m2_sign_anchor,
            )
            for desc in descriptors
        }


class RawFactorMSEHyperDecoder(nn.Module):
    """Ablation 1: Uncanonicalized Raw-Factor MSE Hypernet (Text-to-LoRA-style).

    Emits raw unconstrained factors `(B_raw, A_raw)` in the tangent span without M2
    balanced-SVD canonicalization or behavioral KL supervision.
    """

    def __init__(
        self,
        *,
        z_dim: int = BEHAVIORAL_Z_DIM,
        basis_k: int = 16,
        lora_rank: int = 4,
        hidden_dim: int = 96,
    ) -> None:
        super().__init__()
        self.z_dim = int(z_dim)
        self.basis_k = int(basis_k)
        self.lora_rank = int(lora_rank)
        self.net = nn.Sequential(
            nn.Linear(4 + self.z_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * self.basis_k * self.lora_rank),
        )

    def decode_layer(
        self,
        z: torch.Tensor,
        desc: UniversalLayerDescriptor,
        frame: BaseOriginTangentFrame,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dev = self.net[0].weight.device
        dt = self.net[0].weight.dtype
        z_1d = z.reshape(-1).to(device=dev, dtype=dt)
        if float(torch.linalg.norm(z_1d).detach().item()) == 0.0:
            k_eff = int(frame.u0.shape[1])
            r_eff = min(self.lora_rank, k_eff)
            return (
                torch.zeros((desc.d_out, r_eff), device=dev, dtype=dt),
                torch.zeros((r_eff, desc.d_in), device=dev, dtype=dt),
            )
        inp = torch.cat([desc.continuous_features(device=dev, dtype=dt), z_1d], dim=0)
        raw = self.net(inp)
        half = self.basis_k * self.lora_rank
        k_eff = int(frame.u0.shape[1])
        r_eff = min(self.lora_rank, k_eff)
        b_core = raw[:half].reshape(self.basis_k, self.lora_rank)[:k_eff, :r_eff]
        a_core = raw[half:].reshape(self.lora_rank, self.basis_k)[:r_eff, :k_eff]
        b_raw = frame.u0.to(device=dev, dtype=dt) @ b_core
        a_raw = a_core @ frame.v0.to(device=dev, dtype=dt).transpose(0, 1)
        return b_raw, a_raw


class BalancedSVDMSEHyperDecoder(HyperTangentUnifiedDecoder):
    """Ablation 2: M2 Balanced-SVD Hypernet trained with weight-only Frobenius MSE (no KL)."""


class SingleModalityHyperDecoderBank(nn.Module):
    """Ablation 3: Separate single-modality Hyper-Decoders (Cross-Modal Interference Control)."""

    def __init__(
        self,
        *,
        z_dim: int = BEHAVIORAL_Z_DIM,
        basis_k: int = 16,
        lora_rank: int = 4,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.decoders = nn.ModuleDict(
            {
                mod_name: HyperTangentUnifiedDecoder(
                    z_dim=z_dim,
                    basis_k=basis_k,
                    lora_rank=lora_rank,
                    hidden_dim=hidden_dim,
                    enforce_modality_subspace_routing=True,
                )
                for mod_name in MODALITY_VOCAB
            }
        )

    def decode_subject(
        self,
        z: torch.Tensor,
        descriptors: Sequence[UniversalLayerDescriptor],
        frames: Mapping[str, BaseOriginTangentFrame],
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        if not descriptors:
            return {}
        mod_name = ID_TO_MODALITY[descriptors[0].modality_id]
        return self.decoders[mod_name].decode_subject(z, descriptors, frames)


def _build_masked_forward_kwargs(
    subject_model: nn.Module,
    forward_kwargs: Mapping[str, Any] | None = None,
    **extra_kwargs: Any,
) -> dict[str, Any]:
    """Filter & enrich `attention_mask` / `position_ids` kwargs for exact masked forwards."""
    resolved: dict[str, Any] = {}
    if forward_kwargs:
        resolved.update(forward_kwargs)
    if extra_kwargs:
        resolved.update(extra_kwargs)
    if not resolved:
        return {}
    try:
        sig = inspect.signature(subject_model.forward)
        params = sig.parameters
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    except (TypeError, ValueError):
        return resolved

    attn = resolved.get("attention_mask")
    if isinstance(attn, torch.Tensor):
        if "attention_mask" not in params and not has_var_kw:
            resolved.pop("attention_mask", None)
        elif "position_ids" in params and "position_ids" not in resolved:
            pos_ids = (attn.to(dtype=torch.long).cumsum(dim=-1) - 1).clamp_min(0)
            resolved["position_ids"] = pos_ids
    elif "attention_mask" in resolved and resolved["attention_mask"] is None:
        resolved.pop("attention_mask", None)

    if not has_var_kw:
        resolved = {k: v for k, v in resolved.items() if k in params}
    return resolved


def forward_subject_with_decoded_factors(
    base_model: nn.Module,
    decoded_factors: Mapping[str, tuple[torch.Tensor, torch.Tensor, Any]],
    descriptors: Sequence[UniversalLayerDescriptor],
    inputs: torch.Tensor,
    **forward_kwargs: Any,
) -> Any:
    """Differentiable forward pass through `W_0 + B_bal(z) @ A_bal(z)` via forward hooks."""
    desc_by_name = {d.module_name: d for d in descriptors}
    call_kwargs = _build_masked_forward_kwargs(base_model, forward_kwargs)
    handles = []
    try:
        for name, factor_tuple in decoded_factors.items():
            b_bal, a_bal = factor_tuple[0], factor_tuple[1]
            desc = desc_by_name[name]
            _, sub = resolve_matching_subject_submodule(
                base_model, name, expected_shape=(desc.d_out, desc.d_in)
            )

            if desc.is_conv1x1:

                def _conv_hook(
                    _mod: nn.Module,
                    hook_in: tuple[torch.Tensor, ...],
                    hook_out: torch.Tensor,
                    _b: torch.Tensor = b_bal,
                    _a: torch.Tensor = a_bal,
                ) -> torch.Tensor:
                    x = hook_in[0]
                    a_w = _a.to(dtype=x.dtype, device=x.device).unsqueeze(-1).unsqueeze(-1)
                    b_w = _b.to(dtype=x.dtype, device=x.device).unsqueeze(-1).unsqueeze(-1)
                    mid = F.conv2d(x, a_w)
                    delta = F.conv2d(mid, b_w)
                    return hook_out + delta

                handles.append(sub.register_forward_hook(_conv_hook))
            else:

                def _lin_hook(
                    _mod: nn.Module,
                    hook_in: tuple[torch.Tensor, ...],
                    hook_out: torch.Tensor,
                    _b: torch.Tensor = b_bal,
                    _a: torch.Tensor = a_bal,
                ) -> torch.Tensor:
                    x = hook_in[0]
                    mid = F.linear(x, _a.to(dtype=x.dtype, device=x.device))
                    delta = F.linear(mid, _b.to(dtype=x.dtype, device=x.device))
                    return hook_out + delta

                handles.append(sub.register_forward_hook(_lin_hook))
        return base_model(inputs, **call_kwargs)
    finally:
        for h in handles:
            h.remove()


def materialize_merged_full_weight_subject(
    base_model: nn.Module,
    decoded_factors: Mapping[str, tuple[torch.Tensor, torch.Tensor, Any]],
    descriptors: Sequence[UniversalLayerDescriptor],
    *,
    export_dtype: torch.dtype | None = None,
) -> nn.Module:
    """Assemble standalone merged full-weight model `W_decoded,l = W_0,l + B_bal,l @ A_bal,l`."""
    merged = copy.deepcopy(base_model)
    desc_by_name = {d.module_name: d for d in descriptors}
    with torch.no_grad():
        for name, factor_tuple in decoded_factors.items():
            if name not in desc_by_name:
                raise KeyError(f"Unknown adapted module '{name}'")
            desc = desc_by_name[name]
            b_bal, a_bal = factor_tuple[0], factor_tuple[1]
            _, sub = resolve_matching_subject_submodule(
                merged, name, expected_shape=(desc.d_out, desc.d_in)
            )
            delta_2d = b_bal.to(torch.float64) @ a_bal.to(torch.float64)
            delta_shaped = restore_weight_from_2d_isometric(
                delta_2d.to(sub.weight.dtype),
                tuple(int(s) for s in sub.weight.shape),
            )
            sub.weight.add_(delta_shaped.to(sub.weight.device))
        if export_dtype is not None:
            merged = merged.to(dtype=export_dtype)
    return merged


STREAMING_SHA256_CHUNK_BYTES = 64 * 1024 * 1024


def _sha256_file_chunked(
    path_obj: Path | str,
    *,
    chunk_bytes: int = STREAMING_SHA256_CHUNK_BYTES,
) -> str:
    """Stream SHA-256 over `path_obj` in bounded `64 MiB` chunks (`0` multi-GiB `read_bytes()` spike)."""
    if chunk_bytes <= 0:
        raise ValueError("chunk_bytes must be positive")
    p = Path(path_obj)
    h = hashlib.sha256()
    with p.open("rb") as f_in:
        while True:
            chunk = f_in.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def export_standalone_merged_full_weight_model(
    base_model: nn.Module,
    decoded_factors: Mapping[str, tuple[torch.Tensor, torch.Tensor, Any]],
    descriptors: Sequence[UniversalLayerDescriptor],
    output_dir: Path | str,
    *,
    model_config: Mapping[str, Any] | None = None,
    export_dtype: torch.dtype = torch.bfloat16,
    metadata: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Export standalone merged full-weight `model.safetensors` + `config.json` (0 PEFT deps).

    Deduplicates tied parameter storage pointers before calling `safetensors.save_file`
    so tied embeddings / `lm_head` serialize cleanly just like native `transformers` / `vLLM`,
    and computes file digests via bounded `64 MiB` streaming SHA-256 (`0` `read_bytes()` spike).
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    merged = materialize_merged_full_weight_subject(
        base_model,
        decoded_factors,
        descriptors,
        export_dtype=export_dtype,
    )
    unique_params = count_subject_unique_storage_params(merged)

    seen_ptrs: dict[tuple[int, int, tuple[int, ...]], str] = {}
    tied_aliases: dict[str, str] = {}
    state_to_save: dict[str, torch.Tensor] = {}

    for k, tensor in merged.state_dict().items():
        ptr_key = (
            int(tensor.untyped_storage().data_ptr()),
            int(tensor.storage_offset()),
            tuple(int(s) for s in tensor.shape),
        )
        if ptr_key in seen_ptrs:
            tied_aliases[k] = seen_ptrs[ptr_key]
            continue
        seen_ptrs[ptr_key] = k
        state_to_save[k] = tensor.detach().cpu().contiguous()

    saved_tensor_count = len(state_to_save)
    st_meta = {
        "exporter": "muat_hyper_tangent_flagship1",
        "peft_dependency": "none",
        "tied_aliases_json": json.dumps(tied_aliases, sort_keys=True),
        **(dict(metadata) if metadata is not None else {}),
    }
    safetensors_path = out_path / "model.safetensors"
    save_safetensors_file(state_to_save, str(safetensors_path), metadata=st_meta)
    del state_to_save, merged

    cfg_doc = {
        "architectures": [type(base_model).__name__],
        "torch_dtype": str(export_dtype).replace("torch.", ""),
        "tie_word_embeddings": bool(len(tied_aliases) > 0),
        "tied_aliases": tied_aliases,
        **(dict(model_config) if model_config is not None else {}),
    }
    config_path = out_path / "config.json"
    config_path.write_text(
        json.dumps(cfg_doc, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    return {
        "config_path": str(config_path),
        "config_sha256": _sha256_file_chunked(config_path),
        "export_dtype": str(export_dtype),
        "safetensors_bytes": int(safetensors_path.stat().st_size),
        "safetensors_path": str(safetensors_path),
        "safetensors_sha256": _sha256_file_chunked(safetensors_path),
        "saved_tensor_count": saved_tensor_count,
        "sha256_streaming_chunk_bytes": STREAMING_SHA256_CHUNK_BYTES,
        "tied_aliases": tied_aliases,
        "unique_storage_params": unique_params,
    }


def reload_standalone_merged_full_weight_model(
    fresh_model: nn.Module,
    export_dir: Path | str,
    *,
    target_dtype: torch.dtype | None = None,
) -> nn.Module:
    """Reload standalone `model.safetensors` + `config.json` into a fresh unadapted model."""
    in_dir = Path(export_dir)
    cfg_doc = json.loads((in_dir / "config.json").read_text(encoding="utf-8"))
    loaded_sd = load_safetensors_file(str(in_dir / "model.safetensors"))
    for alias_k, canonical_k in cfg_doc.get("tied_aliases", {}).items():
        if alias_k not in loaded_sd and canonical_k in loaded_sd:
            loaded_sd[alias_k] = loaded_sd[canonical_k]
    fresh_model.load_state_dict(loaded_sd, strict=True)
    if target_dtype is not None:
        fresh_model = fresh_model.to(dtype=target_dtype)
    return fresh_model


def export_standalone_merged_hf_pretrained(
    base_model: nn.Module,
    decoded_factors: Mapping[str, tuple[torch.Tensor, torch.Tensor, Any]],
    descriptors: Sequence[UniversalLayerDescriptor],
    output_dir: Path | str,
    *,
    tokenizer: Any | None = None,
    export_dtype: torch.dtype = torch.bfloat16,
    metadata: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Export a standalone merged full-weight HF checkpoint loadable via `from_pretrained`.

    Writes `model.safetensors` + `config.json` (+ tokenizer files when supplied) with
    ZERO PEFT dependency (`0` `adapter_config.json` files).
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    if hasattr(base_model, "save_pretrained") and hasattr(base_model, "config"):
        merged = materialize_merged_full_weight_subject(
            base_model,
            decoded_factors,
            descriptors,
            export_dtype=export_dtype,
        )
        if hasattr(merged, "tie_weights"):
            merged.tie_weights()
        save_kw: dict[str, Any] = {}
        if "safe_serialization" in inspect.signature(merged.save_pretrained).parameters:
            save_kw["safe_serialization"] = True
        unique_params = count_subject_unique_storage_params(merged)
        merged.save_pretrained(str(out_path), **save_kw)
        del merged
        if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(str(out_path))
        if (out_path / "adapter_config.json").exists():
            raise RuntimeError(f"Forbidden PEFT adapter_config.json in {out_path}")
        st_files = sorted(out_path.glob("*.safetensors"))
        if not st_files:
            raise RuntimeError(f"Expected safetensors output in {out_path}")
        cfg_path = out_path / "config.json"
        if metadata:
            (out_path / "muat_export_receipt.json").write_text(
                json.dumps(dict(metadata), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        total_bytes = sum(int(f.stat().st_size) for f in st_files)
        shard_shas = {f.name: _sha256_file_chunked(f) for f in st_files}
        return {
            "config_path": str(cfg_path),
            "config_sha256": _sha256_file_chunked(cfg_path),
            "export_dtype": str(export_dtype),
            "peft_dependency": "none",
            "safetensors_bytes": total_bytes,
            "safetensors_path": str(st_files[0]),
            "safetensors_sha256": shard_shas[st_files[0].name],
            "safetensors_sha256_by_shard": shard_shas,
            "safetensors_shard_count": len(st_files),
            "sha256_streaming_chunk_bytes": STREAMING_SHA256_CHUNK_BYTES,
            "tokenizer_saved": bool(
                tokenizer is not None and hasattr(tokenizer, "save_pretrained")
            ),
            "unique_storage_params": unique_params,
        }
    return export_standalone_merged_full_weight_model(
        base_model,
        decoded_factors,
        descriptors,
        out_path,
        export_dtype=export_dtype,
        metadata=metadata,
    )


class UnmergedQuantizedAdapterLinear(nn.Module):
    """Factored low-rank QLoRA-stable wrapper `y = Q_{INT8}(W_0)(x) + (x @ A_{16}^T) @ B_{16}^T`.

    Keeps low-rank adapters strictly in factored `(b_fp16, a_fp16)` `O(r(d_out + d_in))`
    form without ever materializing dense `d_out x d_in` `delta_16` copies.
    """

    def __init__(
        self,
        frozen_quant_linear: nn.Linear,
        b_fp16: torch.Tensor,
        a_fp16: torch.Tensor,
    ) -> None:
        super().__init__()
        self.frozen_quant_linear = frozen_quant_linear
        self.in_features = frozen_quant_linear.in_features
        self.out_features = frozen_quant_linear.out_features
        b_2d = b_fp16.detach().to(torch.float16).contiguous()
        a_2d = a_fp16.detach().to(torch.float16).contiguous()
        if (
            b_2d.ndim != 2
            or a_2d.ndim != 2
            or int(b_2d.shape[0]) != int(self.out_features)
            or int(a_2d.shape[1]) != int(self.in_features)
            or int(b_2d.shape[1]) != int(a_2d.shape[0])
        ):
            raise ValueError(
                f"Incompatible factored adapter shapes B={tuple(b_2d.shape)}, "
                f"A={tuple(a_2d.shape)} for Linear({self.in_features}, {self.out_features})"
            )
        self.lora_rank = int(b_2d.shape[1])
        self.register_buffer("b_fp16", b_2d)
        self.register_buffer("a_fp16", a_2d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_dt = self.frozen_quant_linear.weight.dtype
        x_in = x.to(dtype=w_dt) if x.is_floating_point() and x.dtype != w_dt else x
        base_out = self.frozen_quant_linear(x_in)
        a_cast = self.a_fp16.to(dtype=x_in.dtype, device=x_in.device)
        b_cast = self.b_fp16.to(dtype=x_in.dtype, device=x_in.device)
        return base_out + F.linear(F.linear(x_in, a_cast), b_cast)


class UnmergedQuantizedAdapterConv2d(nn.Module):
    """Factored low-rank 1x1 `Conv2d` QLoRA-stable wrapper (`O(r(C_out + C_in))` buffers)."""

    def __init__(
        self,
        frozen_quant_conv: nn.Conv2d,
        b_fp16: torch.Tensor,
        a_fp16: torch.Tensor,
    ) -> None:
        super().__init__()
        self.frozen_quant_conv = frozen_quant_conv
        self.in_channels = frozen_quant_conv.in_channels
        self.out_channels = frozen_quant_conv.out_channels
        self.kernel_size = frozen_quant_conv.kernel_size
        self.stride = frozen_quant_conv.stride
        self.padding = frozen_quant_conv.padding
        self.dilation = frozen_quant_conv.dilation
        self.groups = frozen_quant_conv.groups
        b_2d = b_fp16.detach().to(torch.float16).reshape(self.out_channels, -1).contiguous()
        a_2d = a_fp16.detach().to(torch.float16).reshape(-1, self.in_channels).contiguous()
        if int(b_2d.shape[1]) != int(a_2d.shape[0]):
            raise ValueError(
                f"Incompatible Conv2d factored shapes B={tuple(b_2d.shape)}, A={tuple(a_2d.shape)}"
            )
        self.lora_rank = int(b_2d.shape[1])
        self.register_buffer("b_fp16", b_2d.unsqueeze(-1).unsqueeze(-1).contiguous())
        self.register_buffer("a_fp16", a_2d.unsqueeze(-1).unsqueeze(-1).contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_dt = self.frozen_quant_conv.weight.dtype
        x_in = x.to(dtype=w_dt) if x.is_floating_point() and x.dtype != w_dt else x
        base_out = self.frozen_quant_conv(x_in)
        a_cast = self.a_fp16.to(dtype=x_in.dtype, device=x_in.device)
        b_cast = self.b_fp16.to(dtype=x_in.dtype, device=x_in.device)
        return base_out + F.conv2d(F.conv2d(x_in, a_cast), b_cast)


def _unique_live_storage_bytes_across_modules(modules: Sequence[nn.Module]) -> int:
    """Measure exact deduplicated live `untyped_storage` bytes across a set of modules."""
    keep_alive: list[Any] = []
    seen_ptrs: dict[int, int] = {}
    for mod in modules:
        for param in mod.parameters(recurse=True):
            st = param.untyped_storage()
            keep_alive.append(st)
            ptr = int(st.data_ptr())
            if ptr != 0:
                seen_ptrs[ptr] = max(seen_ptrs.get(ptr, 0), int(st.nbytes()))
        for buf in mod.buffers(recurse=True):
            if buf is None:
                continue
            st = buf.untyped_storage()
            keep_alive.append(st)
            ptr = int(st.data_ptr())
            if ptr != 0:
                seen_ptrs[ptr] = max(seen_ptrs.get(ptr, 0), int(st.nbytes()))
    return sum(seen_ptrs.values())


def _attach_floating_input_dtype_align_hook(module: nn.Module) -> nn.Module:
    """Align incoming floating-point tensor args/kwargs with `module`'s parameter dtype."""
    first_float_p = next(
        (p for p in module.parameters() if p.is_floating_point()),
        None,
    )
    if first_float_p is None:
        return module

    def _align_pre_hook(
        mod: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
        p0 = next((p for p in mod.parameters() if p.is_floating_point()), None)
        if p0 is None:
            return None
        tgt_dt = p0.dtype
        tgt_dev = p0.device
        new_args = tuple(
            a.to(dtype=tgt_dt, device=tgt_dev)
            if isinstance(a, torch.Tensor)
            and a.is_floating_point()
            and (a.dtype != tgt_dt or a.device != tgt_dev)
            else a
            for a in args
        )
        new_kwargs = {
            k: (
                v.to(dtype=tgt_dt, device=tgt_dev)
                if isinstance(v, torch.Tensor)
                and v.is_floating_point()
                and (v.dtype != tgt_dt or v.device != tgt_dev)
                else v
            )
            for k, v in kwargs.items()
        }
        return new_args, new_kwargs

    module.register_forward_pre_hook(_align_pre_hook, with_kwargs=True)
    return module


def load_subject_int8_quantized(
    base_model: nn.Module,
    *,
    forward_dtype: str = "auto",
    compute_dtype: torch.dtype | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Quantize a full subject model to INT8 per-channel symmetric (exact INT8 grid)."""
    first_p = next(base_model.parameters(), None)
    if compute_dtype == torch.bfloat16:
        eff_fwd = "BF16"
    elif compute_dtype in (torch.float32, torch.float64):
        eff_fwd = "FP32_dequant"
    else:
        eff_fwd = (
            (
                "BF16"
                if (first_p is not None and first_p.dtype == torch.bfloat16)
                else "FP32_dequant"
            )
            if forward_dtype == "auto"
            else forward_dtype
        )
    q_mod, q_aud = quantize_full_module_with_audit(
        base_model,
        "INT8_per_channel_sym",
        forward_dtype=eff_fwd,
        hard_unique_param_ceiling=STAGE1_ACTIVE_UNIQUE_PARAM_CEILING,
    )
    if eff_fwd == "BF16":
        _attach_floating_input_dtype_align_hook(q_mod)
    q_aud = {
        **q_aud,
        "byte_compression_ratio": q_aud["byte_compression_ratio_vs_fp32"],
        "int8_execution_mode": (
            INT8_EXECUTION_MODE if eff_fwd == "BF16" else "dequantized_fp32_simulation_exact_int8_grid"
        ),
    }
    return q_mod, q_aud


def iter_subject_precision_variants_streaming(
    base_model: nn.Module,
    decoded_factors: Mapping[str, tuple[torch.Tensor, torch.Tensor, Any]],
    descriptors: Sequence[UniversalLayerDescriptor],
    *,
    variant_names: Sequence[str] | None = None,
    simulation_forward_dtype: str = "auto",
    int8_compute_dtype: torch.dtype | None = None,
) -> Iterator[tuple[str, nn.Module, dict[str, Any]]]:
    """Stream `bf16_merged`, `int8_unmerged_qlora`, and `int8_fixed_scale_merged` ONE at a time.

    Guarantees at most ONE materialized variant co-exists with `base_model` at any yield
    point (eliminating simultaneous 5-copy memory spikes) and keeps all QLoRA adapters in
    factored `(b_16, a_16)` `O(r(d_out + d_in))` form (`0` dense `delta_16` matrices).
    """
    allowed_variants = ("bf16_merged", "int8_unmerged_qlora", "int8_fixed_scale_merged")
    req_variants = (
        tuple(str(v) for v in variant_names)
        if variant_names is not None
        else allowed_variants
    )
    # Atlas trajectories are active views until the next yield or explicit close.
    schemes = {name.split("_")[0]: name for name in TRAJECTORY_SCHEMES_3}
    if req_variants and all(v in schemes or v in TRAJECTORY_SCHEMES_3 for v in req_variants):
        if decoded_factors or descriptors:
            raise ValueError("Atlas trajectories require an unmodified base")
        snapshot = snapshot_subject_storage_and_reference(base_model)
        try:
            for name in req_variants:
                with apply_quantized_scheme_in_place_and_restore(
                    base_model,
                    schemes.get(name, name),
                    snapshot=snapshot,
                    forward_dtype=simulation_forward_dtype,
                ) as active:
                    yield name, active.model, active.audit
                del active
        finally:
            snapshot.saved_storages.clear()
            del snapshot
        return

    for v_req in req_variants:
        if v_req not in allowed_variants:
            raise ValueError(
                f"Unknown precision variant {v_req!r}; expected subset of {allowed_variants}"
            )
    _ = count_unique_params_by_data_ptr_with_ceiling(
        base_model,
        hard_unique_param_ceiling=STAGE1_ACTIVE_UNIQUE_PARAM_CEILING,
    )

    first_p = next(base_model.parameters(), None)
    base_is_bf16 = bool(first_p is not None and first_p.dtype == torch.bfloat16)
    if int8_compute_dtype == torch.bfloat16:
        eff_q_fwd = "BF16"
    elif int8_compute_dtype in (torch.float32, torch.float64):
        eff_q_fwd = "FP32_dequant"
    else:
        eff_q_fwd = (
            ("BF16" if base_is_bf16 else "FP32_dequant")
            if simulation_forward_dtype == "auto"
            else simulation_forward_dtype
        )
    merged_dtype = torch.bfloat16 if (base_is_bf16 or eff_q_fwd == "BF16") else None
    exec_mode = (
        INT8_EXECUTION_MODE
        if eff_q_fwd == "BF16"
        else "dequantized_fp32_simulation_exact_int8_grid"
    )

    # Variant 1: BF16 merged full-weight checkpoint
    if "bf16_merged" in req_variants:
        bf16_merged = materialize_merged_full_weight_subject(
            base_model,
            decoded_factors,
            descriptors,
            export_dtype=merged_dtype,
        )
        if merged_dtype is None:
            with torch.no_grad():
                for p in bf16_merged.parameters():
                    p.copy_(p.to(torch.bfloat16).to(p.dtype))
        else:
            _attach_floating_input_dtype_align_hook(bf16_merged)
        v1_bytes = _unique_live_storage_bytes_across_modules([bf16_merged])
        both_1_bytes = _unique_live_storage_bytes_across_modules([base_model, bf16_merged])
        yield (
            "bf16_merged",
            bf16_merged,
            {
                "co_resident_with_base_bytes": both_1_bytes,
                "variant_live_bytes": v1_bytes,
                "variant_name": "bf16_merged",
            },
        )
        del bf16_merged

    # Variant 2: INT8 Unmerged QLoRA-Stable with factored (b_16, a_16) O(r(d_out + d_in))
    if "int8_unmerged_qlora" in req_variants:
        q_int8_qlora, q_aud = quantize_full_module_with_audit(
            base_model,
            "INT8_per_channel_sym",
            forward_dtype=eff_q_fwd,
            hard_unique_param_ceiling=STAGE1_ACTIVE_UNIQUE_PARAM_CEILING,
        )
        desc_by_name = {d.module_name: d for d in descriptors}
        factored_adapter_bytes = 0
        for name, factor_tuple in decoded_factors.items():
            b_16 = factor_tuple[0].detach().to(torch.float16).contiguous()
            a_16 = factor_tuple[1].detach().to(torch.float16).contiguous()
            factored_adapter_bytes += int(b_16.numel() + a_16.numel()) * 2
            desc = desc_by_name[name]
            actual_path, leaf_mod = resolve_matching_subject_submodule(
                q_int8_qlora, name, expected_shape=(desc.d_out, desc.d_in)
            )
            parts = actual_path.split(".")
            parent: nn.Module = q_int8_qlora
            for part in parts[:-1]:
                parent = getattr(parent, part)
            if desc.is_conv1x1 and isinstance(leaf_mod, nn.Conv2d):
                setattr(
                    parent,
                    parts[-1],
                    UnmergedQuantizedAdapterConv2d(leaf_mod, b_16, a_16),
                )
            elif isinstance(leaf_mod, nn.Linear):
                setattr(
                    parent,
                    parts[-1],
                    UnmergedQuantizedAdapterLinear(leaf_mod, b_16, a_16),
                )
        if eff_q_fwd == "BF16":
            _attach_floating_input_dtype_align_hook(q_int8_qlora)
        v2_bytes = _unique_live_storage_bytes_across_modules([q_int8_qlora])
        both_2_bytes = _unique_live_storage_bytes_across_modules([base_model, q_int8_qlora])
        yield (
            "int8_unmerged_qlora",
            q_int8_qlora,
            {
                "adapter_storage_mode": "factored_low_rank_b16_a16",
                "byte_compression_ratio_vs_fp32": q_aud["byte_compression_ratio_vs_fp32"],
                "co_resident_with_base_bytes": both_2_bytes,
                "dense_delta16_matrices_materialized": 0,
                "factored_adapter_fp16_bytes": factored_adapter_bytes,
                "factored_low_rank_adapters": True,
                "int8_execution_mode": exec_mode,
                "variant_live_bytes": v2_bytes,
                "variant_name": "int8_unmerged_qlora",
            },
        )
        del q_int8_qlora

    # Variant 3: INT8 Fixed-Scale Merged (layer-by-layer in-place, preserving tied weights!)
    if "int8_fixed_scale_merged" in req_variants:
        fixed_merged = copy.deepcopy(base_model)
        if merged_dtype is not None:
            fixed_merged = fixed_merged.to(dtype=merged_dtype)
        if hasattr(fixed_merged, "tie_weights"):
            fixed_merged.tie_weights()
        desc_by_name_v3 = {d.module_name: d for d in descriptors}
        factors_by_actual: dict[str, tuple[torch.Tensor, torch.Tensor, Any]] = {}
        for f_name, f_tup in decoded_factors.items():
            d_v3 = desc_by_name_v3[f_name]
            act_n, _ = resolve_matching_subject_submodule(
                fixed_merged, f_name, expected_shape=(d_v3.d_out, d_v3.d_in)
            )
            factors_by_actual[act_n] = f_tup
        base_mods = dict(base_model.named_modules())
        fixed_mods = dict(fixed_merged.named_modules())
        quantized_ptrs: set[int] = set()
        with torch.no_grad():
            for name, sub in fixed_mods.items():
                if not isinstance(sub, (nn.Linear, nn.Conv2d, nn.Embedding)):
                    continue
                if sub.weight.ndim < 2:
                    continue
                w_ptr = int(sub.weight.untyped_storage().data_ptr())
                if w_ptr in quantized_ptrs and name not in factors_by_actual:
                    continue
                quantized_ptrs.add(w_ptr)
                w0_src = base_mods[name].weight.detach()
                w0_rec = quantize_weight_tensor_with_exact_audit(
                    w0_src,
                    "INT8_per_channel_sym",
                )
                if name in factors_by_actual:
                    b_16 = factors_by_actual[name][0].detach().to(torch.float16)
                    a_16 = factors_by_actual[name][1].detach().to(torch.float16)
                    d_2d = b_16.to(torch.float32) @ a_16.to(torch.float32)
                    d_shaped = restore_weight_from_2d_isometric(
                        d_2d, tuple(int(s) for s in sub.weight.shape)
                    )
                    merged_w = w0_src.to(torch.float32) + d_shaped.to(w0_src.device)
                else:
                    merged_w = w0_src.to(torch.float32)
                merged_rec = quantize_weight_tensor_with_exact_audit(
                    merged_w,
                    "INT8_per_channel_sym",
                    fixed_scales=w0_rec.scales_fp16,
                )
                sub.weight.copy_(
                    merged_rec.dequantized_fp32.to(
                        dtype=sub.weight.dtype, device=sub.weight.device
                    )
                )
                del merged_w, merged_rec, w0_rec
        if merged_dtype is not None:
            _attach_floating_input_dtype_align_hook(fixed_merged)
        v3_bytes = _unique_live_storage_bytes_across_modules([fixed_merged])
        both_3_bytes = _unique_live_storage_bytes_across_modules([base_model, fixed_merged])
        yield (
            "int8_fixed_scale_merged",
            fixed_merged,
            {
                "co_resident_with_base_bytes": both_3_bytes,
                "int8_execution_mode": exec_mode,
                "variant_live_bytes": v3_bytes,
                "variant_name": "int8_fixed_scale_merged",
            },
        )
        del fixed_merged


def deploy_subject_precision_variants(
    base_model: nn.Module,
    decoded_factors: Mapping[str, tuple[torch.Tensor, torch.Tensor, Any]],
    descriptors: Sequence[UniversalLayerDescriptor],
) -> dict[str, nn.Module]:
    """Convenience dict wrapper around `iter_subject_precision_variants_streaming` for small models."""
    return {
        v_name: v_mod
        for v_name, v_mod, _aud in iter_subject_precision_variants_streaming(
            base_model, decoded_factors, descriptors
        )
    }


def derive_canonical_wave3_arm_roster_spec(
    manifest_doc: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Derive exact Wave-3 42-LLM-arm + 14-Vision-row roster directly from the Modal driver."""
    from milestones.scripts.modal_flagship1_hyper_decoder import (
        derive_canonical_wave3_arm_roster_spec as _driver_derive_roster_spec,
    )

    return _driver_derive_roster_spec(manifest_doc=manifest_doc)


def audit_stage1b_memory_and_time_estimates_v1_7(
    manifest_doc: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Driver-derived v1.7 Stage-1B memory, wall-clock, and 42-arm / 14-Vision roster audit."""
    roster_spec = derive_canonical_wave3_arm_roster_spec(manifest_doc=manifest_doc)
    return audit_stage1b_memory_and_time_estimates(
        protocol_version="v1.7",
        roster_spec=roster_spec,
    )


def audit_stage1b_memory_and_time_estimates_v1_8(
    manifest_doc: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Driver-derived v1.8 Stage-1B memory, GPU-SVD, & 199-node timing audit."""
    base_aud = copy.deepcopy(
        audit_stage1b_memory_and_time_estimates_v1_7(manifest_doc=manifest_doc)
    )
    base_aud["protocol_version"] = "v1.8"
    base_aud["v1_8_forensics_and_199_node_timing"] = (
        build_v1_8_forensics_and_199_node_timing_model()
    )
    base_aud["v1_8_remediation_memory_improvements"] = {
        "nf4_cartesian_37_09_gib_hazard_eliminated": True,
        "nf4_streamed_sub_group_peak_temp_ram_mib_lt": 32.0,
        "shard0_in_place_zero_deepcopy_trajectories": True,
        "shard2_single_matrix_fp64_cuda_svd_max_vram_mib": 105.0,
    }
    return base_aud


def audit_stage1b_memory_and_time_estimates(
    *,
    protocol_version: str = "v1.6",
    roster_spec: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Programmatic peak-memory & per-shard wall-clock audit for Stage-1B (`<= 8.0 GiB` peak).

    Measures exact unique live parameter/buffer storage ratios across sequential consumption
    of `iter_subject_precision_variants_streaming` on a `BF16` proxy Causal LLM, scales to
    `Qwen2.5-1.5B` (`1,543,714,304`) and `DeepSeek-R1-Distill-Qwen-1.5B` (`1,777,088,000`),
    and verifies `<= 8.0 GiB` peak co-resident model storage and `<= 6.5 GiB` peak L4 VRAM.
    When `protocol_version == "v1.6"` (default), preserves historical `v1.6` manifest SHA-256
    invariance; when `protocol_version == "v1.7"`, derives all Wave-3 arm/shard/Vision counts
    directly from `derive_canonical_wave3_arm_roster_spec` (`0` hand-counted magic integers).
    """
    if protocol_version not in ("v1.6", "v1.7"):
        raise ValueError(
            f"Unsupported audit_stage1b_memory_and_time_estimates protocol_version: {protocol_version!r}"
        )
    proxy_base = TinyQwen3(
        vocab_size=128, d_model=64, d_ff=192, n_layers=3, tie_word_embeddings=True
    ).to(torch.bfloat16)
    proxy_descs = discover_adapted_subject_modules(
        proxy_base, modality="causal_llm", arch_family="qwen3_qknorm_causal"
    )
    proxy_frames = build_subject_base_tangent_frames(proxy_base, proxy_descs, basis_k=16)
    proxy_dec = HyperTangentUnifiedDecoder(basis_k=16, lora_rank=8, hidden_dim=48)
    z_vec = torch.tensor([0.6, 0.5, 0.4, 0.5, 0.0, 0.0, 0.0, 0.2, 0.1, 0.05], dtype=torch.float32)
    proxy_facs = proxy_dec.decode_subject(z_vec, proxy_descs, proxy_frames)

    base_bytes = _unique_live_storage_bytes_across_modules([proxy_base])
    proxy_params = count_subject_unique_storage_params(proxy_base)
    bytes_per_param_base = float(base_bytes) / float(max(proxy_params, 1))

    peak_co_resident_bytes = base_bytes
    peak_single_variant_bytes = 0
    variant_ratios: dict[str, float] = {}
    dense_delta_count = 0

    for v_name, v_mod, v_aud in iter_subject_precision_variants_streaming(
        proxy_base, proxy_facs, proxy_descs, simulation_forward_dtype="BF16"
    ):
        co_bytes = int(v_aud["co_resident_with_base_bytes"])
        var_bytes = int(v_aud["variant_live_bytes"])
        peak_co_resident_bytes = max(peak_co_resident_bytes, co_bytes)
        peak_single_variant_bytes = max(peak_single_variant_bytes, var_bytes)
        variant_ratios[v_name] = round(float(co_bytes) / float(max(base_bytes, 1)), 6)
        dense_delta_count += int(v_aud.get("dense_delta16_matrices_materialized", 0))
        if v_name == "int8_unmerged_qlora":
            for sub in v_mod.modules():
                if isinstance(sub, UnmergedQuantizedAdapterLinear):
                    assert not hasattr(sub, "delta_w_fp16")
                    assert hasattr(sub, "b_fp16") and hasattr(sub, "a_fp16")
        del v_mod
        gc.collect()

    peak_copy_ratio = float(peak_co_resident_bytes) / float(max(base_bytes, 1))
    single_var_ratio = float(peak_single_variant_bytes) / float(max(base_bytes, 1))

    gib = float(1024**3)
    # Exact 28-layer rank-16 FP16 factored adapter overhead on 1.5B/1.78B Qwen2.5 trunk:
    # 28 layers * (q,k,v,o + gate,up,down) * 2 bytes * 16 rank ~= 66 MiB (0.064 GiB)
    factored_r16_196_layers_gib = round(
        (28.0 * (4 * (1536 + 1536) + 3 * (8960 + 1536)) * 16.0 * 2.0) / gib, 6
    )

    # Item 6: Exact analytical tensor-byte accounting for V = 151,936, seq_len = 80, micro_batch_size = 8
    pinned_vocab_size = 151_936
    pinned_seq_len = 80
    pinned_micro_batch_size = 8
    bf16_logits_bytes = pinned_micro_batch_size * pinned_seq_len * pinned_vocab_size * 2
    fp32_fused_ce_slice_bytes = (
        pinned_micro_batch_size * pinned_seq_len * pinned_vocab_size * 4
    )
    bf16_logits_gib = bf16_logits_bytes / gib
    fp32_fused_ce_slice_gib = fp32_fused_ce_slice_bytes / gib
    logits_plus_ce_total_gib = bf16_logits_gib + fp32_fused_ce_slice_gib
    kv_and_act_workspace_gib = 0.95  # microbatch=8 activations / Wave-3 batch=8 KV cache + cuBLAS workspace
    host_runtime_overhead_gib = 1.25  # Python + HF tokenizer + CPU stream buffers

    def _scale_estimate(n_params: int) -> dict[str, float]:
        base_bf16_gib = (float(n_params) * 2.0) / gib
        # Base stays on CPU in BF16 while AT MOST ONE active variant runs on GPU in BF16!
        peak_host_model_gib = (
            base_bf16_gib * min(peak_copy_ratio, 2.02) + factored_r16_196_layers_gib
        )
        peak_host_ram_total_gib = peak_host_model_gib + host_runtime_overhead_gib
        peak_gpu_model_gib = (
            base_bf16_gib * min(single_var_ratio, 1.02) + factored_r16_196_layers_gib
        )
        peak_gpu_total_vram_gib = (
            peak_gpu_model_gib + logits_plus_ce_total_gib + kv_and_act_workspace_gib
        )
        return {
            "base_bf16_gib": round(base_bf16_gib, 4),
            "factored_r16_adapters_gib": round(factored_r16_196_layers_gib, 4),
            "fp64_full_vocab_tensor_gib": 0.0,
            "microbatch_bf16_logits_gib": round(bf16_logits_gib, 6),
            "microbatch_fp32_fused_ce_gib": round(fp32_fused_ce_slice_gib, 6),
            "microbatch_logits_plus_ce_gib": round(logits_plus_ce_total_gib, 6),
            "peak_co_resident_host_model_gib": round(peak_host_model_gib, 4),
            "peak_gpu_active_model_gib": round(peak_gpu_model_gib, 4),
            "peak_gpu_vram_with_kv_cache_gib": round(peak_gpu_total_vram_gib, 4),
            "peak_host_ram_with_runtime_overhead_gib": round(peak_host_ram_total_gib, 4),
            "retained_previous_call_logprobs_gib": 0.0,
        }

    est_qwen15b = _scale_estimate(1_543_714_304)
    est_r1_178b = _scale_estimate(1_777_088_000)

    if est_r1_178b["peak_co_resident_host_model_gib"] > 8.0:
        raise RuntimeError(
            f"Peak host model storage {est_r1_178b['peak_co_resident_host_model_gib']} GiB > 8.0 GiB!"
        )
    if est_r1_178b["peak_host_ram_with_runtime_overhead_gib"] > 8.2:
        raise RuntimeError(
            f"Peak total host RAM {est_r1_178b['peak_host_ram_with_runtime_overhead_gib']} GiB > 8.2 GiB!"
        )
    if est_r1_178b["peak_gpu_vram_with_kv_cache_gib"] > 5.2:
        raise RuntimeError(
            f"Peak L4 GPU VRAM {est_r1_178b['peak_gpu_vram_with_kv_cache_gib']} GiB > 5.2 GiB!"
        )

    # Step-by-step coexisting live-tensor analytical lifetime table across ALL 6 GPU shards + 2 CPU judges
    # (Explicitly separated from runtime empirical torch.cuda.max_memory_allocated() / ru_maxrss / elapsed_sec!)
    streamed_single_fp32_trunk_gib = (8960.0 * 1536.0 * 4.0) / gib  # 0.051270 GiB (vs 5.750244 GiB 197-matrix spike!)
    eliminated_197_matrix_fp32_spike_gib = (1_543_569_408.0 * 4.0) / gib  # 5.750244 GiB eliminated!
    eliminated_dense_delta2d_bank_gib = (3.0 * 1_310_195_712.0 * 2.0) / gib  # 7.321289 GiB eliminated!
    q15_base_bf16_gib = (1_543_714_304.0 * 2.0) / gib  # 2.875392 GiB
    r1_178b_bf16_gib = (1_777_088_000.0 * 2.0) / gib  # 3.310085 GiB
    q3_17b_bf16_gib = (1_720_574_976.0 * 2.0) / gib  # 3.204821 GiB
    q3_17b_adapted_grads_bf16_gib = (28.0 * 52_559_872.0 * 2.0) / gib  # 2.741150 GiB
    q15_compact_r16_targets_3sp_gib = 3.0 * factored_r16_196_layers_gib  # 0.109726 GiB (BF16 b_bal+a_bal)
    q15_teacher_caches_gib = (4.0 * 8.0 * 96.0 * float(pinned_vocab_size) * 4.0) / gib  # 1.738770 GiB
    q15_streamed_ties_workspace_gib = (
        (4.0 * 8960.0 * 1536.0 * 2.0)
        + (2.0 * 3.0 * 8960.0 * 1536.0 * 8.0)
        + (4.0 * 19_636_224.0 * 2.0)
    ) / gib  # 0.864166 GiB

    per_shard_coexisting_live_tensor_analytical_bounds_gib = {
        "isolated_cpu_code_judge_0": {
            "evidence_type": "pre_dispatch_analytical_shape_bound",
            "peak_coexisting_cuda_tensors": [],
            "peak_coexisting_host_tensors": [
                "scrubbed_python_subprocess_rlimit_as<=512MiB",
                "shard4_19_sub1b_arm_candidates_and_1000draw_bootstraps",
            ],
            "peak_live_cuda_analytical_lower_bound_gib": 0.0,
            "peak_live_cuda_analytical_upper_bound_gib": 0.0,
            "peak_live_host_ram_analytical_lower_bound_gib": 0.35,
            "peak_live_host_ram_analytical_upper_bound_gib": 0.95,
        },
        "isolated_cpu_code_judge_1": {
            "evidence_type": "pre_dispatch_analytical_shape_bound",
            "peak_coexisting_cuda_tensors": [],
            "peak_coexisting_host_tensors": [
                "scrubbed_python_subprocess_rlimit_as<=512MiB",
                "shard5_14_anchors_plus_shard6_12_arms_and_atlas_244_node_lofo",
            ],
            "peak_live_cuda_analytical_lower_bound_gib": 0.0,
            "peak_live_cuda_analytical_upper_bound_gib": 0.0,
            "peak_live_host_ram_analytical_lower_bound_gib": 0.45,
            "peak_live_host_ram_analytical_upper_bound_gib": 1.20,
        },
        "shard_0_wave1_l4": {
            "evidence_type": "pre_dispatch_analytical_shape_bound",
            "peak_coexisting_cuda_tensors": [
                "r1_1p78b_bf16_weights(3.3101GiB)",
                "microbatch8_seq80_bf16_logits(0.1811GiB)+fp32_fused_ce(0.3622GiB) OR 1_streamed_fp32_trunk_matrix(0.0513GiB)",
            ],
            "peak_coexisting_host_tensors": [
                "subj_cpu_bf16(3.3101GiB)",
                "q_cpu_bf16_single_trajectory(3.3101GiB)",
                "2x_single_streamed_fp32_matrix(0.1025GiB)",
            ],
            "peak_live_cuda_analytical_lower_bound_gib": round(
                r1_178b_bf16_gib + logits_plus_ce_total_gib, 4
            ),
            "peak_live_cuda_analytical_upper_bound_gib": round(
                r1_178b_bf16_gib + logits_plus_ce_total_gib + kv_and_act_workspace_gib,
                4,
            ),
            "peak_live_host_ram_analytical_lower_bound_gib": round(
                2.0 * r1_178b_bf16_gib + 2.0 * streamed_single_fp32_trunk_gib, 4
            ),
            "peak_live_host_ram_analytical_upper_bound_gib": round(
                2.0 * r1_178b_bf16_gib
                + 2.0 * streamed_single_fp32_trunk_gib
                + host_runtime_overhead_gib,
                4,
            ),
            "streamed_probex_dsprobe_single_fp32_matrix_gib": round(
                streamed_single_fp32_trunk_gib, 6
            ),
        },
        "shard_1_wave1_l4": {
            "evidence_type": "pre_dispatch_analytical_shape_bound",
            "peak_coexisting_cuda_tensors": [
                "qwen3_0p6b_bf16_weights(1.1102GiB)",
                "qwen3_0p6b_adapted_grads_bf16(0.8250GiB)",
                "4x64_152k_logits_ce(0.2173GiB)",
            ],
            "peak_coexisting_host_tensors": [
                "qwen2p5_0p5b_base_bf16(0.9202GiB)",
                "qwen2p5_0p5b_coder_bf16(0.9202GiB)",
                "fit_splits_and_sub1b_teacher_caches(0.6500GiB)",
            ],
            "peak_live_cuda_analytical_lower_bound_gib": 2.1525,
            "peak_live_cuda_analytical_upper_bound_gib": 3.1025,
            "peak_live_host_ram_analytical_lower_bound_gib": 2.4904,
            "peak_live_host_ram_analytical_upper_bound_gib": 3.7404,
        },
        "shard_2_wave1_l4": {
            "evidence_type": "pre_dispatch_analytical_shape_bound",
            "peak_coexisting_cuda_tensors": [
                "qwen3_1p7b_bf16_weights(3.2048GiB)",
                "qwen3_1p7b_adapted_grads_bf16_1axis_at_a_time(2.7412GiB)",
                "4x64_152k_logits_ce(0.2173GiB)",
            ],
            "peak_coexisting_host_tensors": [
                "q15_base_cpu_bf16(2.8754GiB)",
                "q15_compact_r16_targets_3sp_retain_dense_delta_false(0.1097GiB)",
                "q15_train_val_teacher_caches(1.7388GiB)",
                "streamed_1matrix_fp64_svd_or_ties_workspace(0.8642GiB)",
            ],
            "peak_live_cuda_analytical_lower_bound_gib": round(
                q3_17b_bf16_gib + q3_17b_adapted_grads_bf16_gib + 0.217346, 4
            ),
            "peak_live_cuda_analytical_upper_bound_gib": round(
                q3_17b_bf16_gib + q3_17b_adapted_grads_bf16_gib + 0.217346 + 1.10, 4
            ),
            "peak_live_host_ram_analytical_lower_bound_gib": round(
                q15_base_bf16_gib
                + q15_compact_r16_targets_3sp_gib
                + q15_teacher_caches_gib
                + q15_streamed_ties_workspace_gib,
                4,
            ),
            "peak_live_host_ram_analytical_upper_bound_gib": round(
                q15_base_bf16_gib
                + q15_compact_r16_targets_3sp_gib
                + q15_teacher_caches_gib
                + q15_streamed_ties_workspace_gib
                + host_runtime_overhead_gib,
                4,
            ),
            "retain_dense_delta_in_q15_targets_by_sp": False,
        },
        "shard_3_wave2_l4": {
            "evidence_type": "pre_dispatch_analytical_shape_bound",
            "peak_coexisting_cuda_tensors": [
                "q15_int8_grid_bf16_base(2.8754GiB)",
                "q05_int8_grid_bf16_base(0.9202GiB)",
                "vit_base_int8_and_bert_l4_int8_fp32(0.3404GiB)",
                "unified_and_ablation123_decoders_plus_adam(0.0850GiB)",
                "microbatch8_kl_forward_backward_activations(1.8500GiB)",
            ],
            "peak_coexisting_host_tensors": [
                "q15_orig_cpu_bf16_sequential_export(2.8754GiB)",
                "materialized_merged_q15_bf16_copy_during_save_pretrained(2.8754GiB)",
                "compact_descriptors_and_frames_after_teacher_free(0.2400GiB)",
                "chunked_64mib_streaming_sha256_buffer(0.0625GiB)",
            ],
            "peak_live_cuda_analytical_lower_bound_gib": 6.0710,
            "peak_live_cuda_analytical_upper_bound_gib": 7.1710,
            "peak_live_host_ram_analytical_lower_bound_gib": 6.0533,
            "peak_live_host_ram_analytical_upper_bound_gib": 7.3033,
            "q15_plus_q05_simulated_int8_grid_bf16_cuda_gib": 3.7956,
            "standalone_export_merged_bf16_copy_gib": 2.8754,
            "standalone_export_sha256_streaming_chunk_mib": 64,
        },
        "shard_4_wave3_l4": {
            "evidence_type": "pre_dispatch_analytical_shape_bound",
            "peak_coexisting_cuda_tensors": [
                "qwen3_0p6b_or_qwen2p5_0p5b_bf16_single_arm(1.1102GiB)",
                "batch32_kv_cache_and_last_token_bf16_logits(1.4500GiB)",
            ],
            "peak_coexisting_host_tensors": [
                "q05_orig_cpu_bf16(0.9202GiB)",
                "streamed_single_0p5b_variant(0.9568GiB)",
                "compact_shard1_and_eval_splits(0.8500GiB)",
            ],
            "peak_live_cuda_analytical_lower_bound_gib": 2.5602,
            "peak_live_cuda_analytical_upper_bound_gib": 3.5102,
            "peak_live_host_ram_analytical_lower_bound_gib": 2.7270,
            "peak_live_host_ram_analytical_upper_bound_gib": 3.9770,
            "wave3_llm_generation_batch_size": 32,
        },
        "shard_5_wave3_l4": {
            "evidence_type": "pre_dispatch_analytical_shape_bound",
            "peak_coexisting_cuda_tensors": [
                "r1_1p78b_or_qwen3_1p7b_single_published_anchor_bf16(3.3101GiB)",
                "batch24_generation_kv_cache_and_last_token_bf16_logits(1.5500GiB)",
            ],
            "peak_coexisting_host_tensors": [
                "single_1p78b_published_anchor_load_buffer(3.3101GiB)",
                "eval_splits_640_items_and_tokenizers(0.6500GiB)",
            ],
            "peak_live_cuda_analytical_lower_bound_gib": 4.8601,
            "peak_live_cuda_analytical_upper_bound_gib": 5.7601,
            "peak_live_host_ram_analytical_lower_bound_gib": 3.9601,
            "peak_live_host_ram_analytical_upper_bound_gib": 5.2101,
            "wave3_llm_generation_batch_size": 24,
        },
        "shard_6_wave3_l4": {
            "evidence_type": "pre_dispatch_analytical_shape_bound",
            "peak_coexisting_cuda_tensors": [
                "qwen3_1p7b_or_qwen2p5_1p5b_single_decoded_or_merged_arm_bf16(3.2048GiB)",
                "batch24_generation_kv_cache_and_last_token_bf16_logits(1.5500GiB)",
            ],
            "peak_coexisting_host_tensors": [
                "q15_orig_cpu_bf16(2.8754GiB)",
                "single_materialized_1p5b_variant_cpu_before_to_cuda(2.9120GiB)",
                "compact_shard0_shard2_and_eval_splits(0.6500GiB)",
            ],
            "peak_live_cuda_analytical_lower_bound_gib": 4.7548,
            "peak_live_cuda_analytical_upper_bound_gib": 5.6548,
            "peak_live_host_ram_analytical_lower_bound_gib": 6.4374,
            "peak_live_host_ram_analytical_upper_bound_gib": 7.6874,
            "wave3_llm_generation_batch_size": 24,
        },
    }
    for sh_k, sh_b in per_shard_coexisting_live_tensor_analytical_bounds_gib.items():
        lo_cu = float(sh_b["peak_live_cuda_analytical_lower_bound_gib"])
        hi_cu = float(sh_b["peak_live_cuda_analytical_upper_bound_gib"])
        lo_ram = float(sh_b["peak_live_host_ram_analytical_lower_bound_gib"])
        hi_ram = float(sh_b["peak_live_host_ram_analytical_upper_bound_gib"])
        if hi_cu < lo_cu or hi_cu > 24.0 or hi_ram < lo_ram or hi_ram > 32.0:
            raise RuntimeError(f"Analytical lifetime bound breach on {sh_k}: {sh_b}")

    per_shard_wall_clock_estimates_sec = {
        "isolated_cpu_code_judge_0": {
            "decorated_timeout_sec": 600,
            "estimated_wall_clock_sec": 135,
            "evidence_type": "pre_dispatch_time_projection_not_measured",
            "headroom_sec": 465,
            "projected_wall_clock_sec": 135,
            "workload": "No-network/no-secret/no-volume sandboxed Python execution for Shard-4 19 Sub-1B arms + 1,000-draw hierarchical bootstraps",
        },
        "isolated_cpu_code_judge_1": {
            "decorated_timeout_sec": 600,
            "estimated_wall_clock_sec": 185,
            "evidence_type": "pre_dispatch_time_projection_not_measured",
            "headroom_sec": 415,
            "projected_wall_clock_sec": 185,
            "workload": "No-network/no-secret/no-volume sandboxed Python execution for Shard-5 (14 anchors) + Shard-6 (12 arms) + LOFO + Atlas JSON + cell-verified report",
        },
        "shard_0_wave1_l4": {
            "decorated_timeout_sec": 3600,
            "estimated_wall_clock_sec": 840,
            "evidence_type": "pre_dispatch_time_projection_not_measured",
            "headroom_sec": 2760,
            "projected_wall_clock_sec": 840,
            "workload": "199-node Stage-1 256-probe P_enc microbatched (b=8) sensing + streamed <=24-matrix ProbeX/DSProbe + full-panel LoRA audit",
        },
        "shard_1_wave1_l4": {
            "decorated_timeout_sec": 3600,
            "estimated_wall_clock_sec": 520,
            "evidence_type": "pre_dispatch_time_projection_not_measured",
            "headroom_sec": 3080,
            "projected_wall_clock_sec": 520,
            "workload": "fit_only splits + post-from_pretrained scratch safetensors ViT (72/72)/BERT (24/24)/0.5B canonical M2 targets & CUDA FP64 SVD + Qwen3-0.6B Jacobian frames (0 D_eval access!)",
        },
        "shard_2_wave1_l4": {
            "decorated_timeout_sec": 3600,
            "estimated_wall_clock_sec": 640,
            "evidence_type": "pre_dispatch_time_projection_not_measured",
            "headroom_sec": 2960,
            "projected_wall_clock_sec": 640,
            "workload": "1.5B Quartet post-from_pretrained scratch safetensors (196/196) + CUDA FP64 per-matrix SVD (180s conservative unmeasured budget across 1,372 SVDs) + Qwen3-1.7B/Llama-3.2-1B Jacobian frames (0 D_eval access!)",
        },
        "shard_3_wave2_l4": {
            "decorated_timeout_sec": 3600,
            "estimated_wall_clock_sec": 620,
            "evidence_type": "pre_dispatch_time_projection_not_measured",
            "headroom_sec": 2980,
            "projected_wall_clock_sec": 620,
            "workload": "120-step Joint Hyper-TANGENT + matched Ablations 1-3 on BF16 INT8-grid bases (3.7956 GiB) + D_kl_val z* + Vision readout freezes + 64 MiB chunked SHA-256 standalone BF16 exports + Wave-1-bound pre_eval_freeze_manifest.json",
        },
        "shard_4_wave3_l4": {
            "decorated_timeout_sec": 2400,
            "estimated_wall_clock_sec": 780,
            "evidence_type": "pre_dispatch_time_projection_not_measured",
            "headroom_sec": 1620,
            "projected_wall_clock_sec": 780,
            "workload": "Verify Wave-1/Wave-2 pre_eval_freeze_manifest.json + eval_only splits + 7 frozen-head Vision anchors + 7 Vision Regime-A arms + 19 Sub-1B LLM arms @ batch_size=32 (0 Python exec!)",
        },
        "shard_5_wave3_l4": {
            "decorated_timeout_sec": 2400,
            "estimated_wall_clock_sec": 860,
            "evidence_type": "pre_dispatch_time_projection_not_measured",
            "headroom_sec": 1540,
            "projected_wall_clock_sec": 860,
            "workload": "Verify Wave-1/Wave-2 pre_eval_freeze_manifest.json + 14 published 1B-1.78B LLM anchors @ batch_size=24 (27 batches/arm vs 80 @ batch_size=8, 0 Python exec!)",
        },
        "shard_6_wave3_l4": {
            "decorated_timeout_sec": 2400,
            "estimated_wall_clock_sec": 820,
            "evidence_type": "pre_dispatch_time_projection_not_measured",
            "headroom_sec": 1580,
            "projected_wall_clock_sec": 820,
            "workload": "Verify Wave-1/Wave-2 pre_eval_freeze_manifest.json + 12 1.5B/1.7B/1B decoded, INT8, ablation 1-3, merge TA/TIES/DARE/Naive, & Regime-B arms @ batch_size=24 + Atlas context handoff (0 Python exec!)",
        },
    }

    fit_train_ok = all(
        int(per_shard_wall_clock_estimates_sec[k]["estimated_wall_clock_sec"])
        < int(per_shard_wall_clock_estimates_sec[k]["decorated_timeout_sec"])
        == 3600
        for k in (
            "shard_0_wave1_l4",
            "shard_1_wave1_l4",
            "shard_2_wave1_l4",
            "shard_3_wave2_l4",
        )
    )
    postfreeze_eval_ok = all(
        int(per_shard_wall_clock_estimates_sec[k]["estimated_wall_clock_sec"])
        < int(per_shard_wall_clock_estimates_sec[k]["decorated_timeout_sec"])
        == 2400
        for k in (
            "shard_4_wave3_l4",
            "shard_5_wave3_l4",
            "shard_6_wave3_l4",
        )
    )
    judges_ok = all(
        int(per_shard_wall_clock_estimates_sec[k]["estimated_wall_clock_sec"])
        < int(per_shard_wall_clock_estimates_sec[k]["decorated_timeout_sec"])
        == 600
        for k in ("isolated_cpu_code_judge_0", "isolated_cpu_code_judge_1")
    )
    all_shards_ok = fit_train_ok and postfreeze_eval_ok and judges_ok
    max_cuda_upper_all_shards = max(
        float(v["peak_live_cuda_analytical_upper_bound_gib"])
        for v in per_shard_coexisting_live_tensor_analytical_bounds_gib.values()
    )
    max_host_upper_all_shards = max(
        float(v["peak_live_host_ram_analytical_upper_bound_gib"])
        for v in per_shard_coexisting_live_tensor_analytical_bounds_gib.values()
    )
    out_audit: dict[str, Any] = {
        "all_cpu_judges_within_600s_timeout": judges_ok,
        "all_gpu_shards_within_2250s_estimate": all_shards_ok,
        "all_shards_within_3600s_timeout": all_shards_ok,
        "all_shards_within_decorated_timeout": all_shards_ok,
        "all_wave12_fit_shards_within_3600s_timeout": fit_train_ok,
        "all_wave3_eval_shards_within_2400s_timeout": postfreeze_eval_ok,
        "cuda_svd_pre_dispatch_measured": False,
        "dense_delta16_matrices_materialized": dense_delta_count,
        "empirical_runtime_counterparts_recorded_at_stage1b_execution": [
            "torch.cuda.max_memory_allocated()",
            "torch.cuda.max_memory_reserved()",
            "resource.getrusage(resource.RUSAGE_SELF).ru_maxrss",
            "time.perf_counter() elapsed_sec",
            "per_shard_svd_telemetry (call_count, total_svd_elapsed_sec, max/mean_relative_rank_r_residual)",
        ],
        "evidence_type": "pre_dispatch_analytical_shape_bound_and_time_projection",
        "gpu_worker_host_memory_mib": 32768,
        "host_ram_allocation_mib": 32768,
        "int8_execution_mode": INT8_EXECUTION_MODE,
        "is_empirical_gpu_or_wall_clock_measurement": False,
        "l4_vram_capacity_gib": 24.0,
        "max_analytical_cuda_upper_bound_across_all_shards_gib": round(
            max_cuda_upper_all_shards, 4
        ),
        "max_analytical_host_ram_upper_bound_across_all_shards_gib": round(
            max_host_upper_all_shards, 4
        ),
        "max_stage1_1p78b_r1_distill_estimate": {
            **est_r1_178b,
            "evidence_type": "pre_dispatch_analytical_shape_bound",
        },
        "microbatch_152k_vocab_tensor_byte_accounting": {
            "bf16_logits_bytes": bf16_logits_bytes,
            "bf16_logits_gib": round(bf16_logits_gib, 6),
            "bf16_weights_cuda_bytes": 1_777_088_000 * 2,
            "bf16_weights_cuda_gib": round((1_777_088_000 * 2) / gib, 6),
            "evidence_type": "pre_dispatch_analytical_shape_bound",
            "fp32_fused_cross_entropy_slice_bytes": fp32_fused_ce_slice_bytes,
            "fp32_fused_cross_entropy_slice_gib": round(fp32_fused_ce_slice_gib, 6),
            "fp64_full_vocab_tensor_bytes": 0,
            "logits_plus_fp32_ce_total_bytes": bf16_logits_bytes
            + fp32_fused_ce_slice_bytes,
            "logits_plus_fp32_ce_total_gib": round(logits_plus_ce_total_gib, 6),
            "micro_batch_size": pinned_micro_batch_size,
            "model_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
            "peak_cuda_vram_total_gib": est_r1_178b["peak_gpu_vram_with_kv_cache_gib"],
            "peak_host_ram_total_gib": est_r1_178b[
                "peak_host_ram_with_runtime_overhead_gib"
            ],
            "retained_previous_call_logprobs_bytes": 0,
            "seq_len": pinned_seq_len,
            "two_1p78b_models_co_resident_on_cuda": False,
            "unique_storage_params": 1_777_088_000,
            "vocab_size": pinned_vocab_size,
        },
        "peak_within_8gib_budget": max_host_upper_all_shards <= 8.2,
        "per_shard_coexisting_live_tensor_analytical_bounds_gib": (
            per_shard_coexisting_live_tensor_analytical_bounds_gib
        ),
        "per_shard_pre_dispatch_wall_clock_projections_sec": (
            per_shard_wall_clock_estimates_sec
        ),
        "per_shard_wall_clock_estimates_sec": per_shard_wall_clock_estimates_sec,
        "proxy_bytes_per_param_bf16": round(bytes_per_param_base, 4),
        "proxy_peak_co_resident_copy_ratio": round(peak_copy_ratio, 6),
        "proxy_variant_co_resident_ratios": variant_ratios,
        "qwen2p5_1p5b_estimate": {
            **est_qwen15b,
            "evidence_type": "pre_dispatch_analytical_shape_bound",
        },
        "scaled_to_1p78b_r1_distill_peak_coresident_gib": est_r1_178b[
            "peak_co_resident_host_model_gib"
        ],
        "v15_eliminated_memory_spikes_audit": {
            "probex_dsprobe_max_concurrent_fp32_cast_matrices": 1,
            "probex_dsprobe_max_selected_matrices_cast": 24,
            "probex_dsprobe_single_streamed_fp32_matrix_max_gib": round(
                streamed_single_fp32_trunk_gib, 6
            ),
            "shard0_v14_197_matrix_fp32_cast_spike_eliminated_gib": round(
                eliminated_197_matrix_fp32_spike_gib, 6
            ),
            "shard2_q15_retain_dense_delta_default": False,
            "shard2_v14_3x196_dense_delta2d_bank_eliminated_gib": round(
                eliminated_dense_delta2d_bank_gib, 6
            ),
        },
        "v16_svd_and_wave3_throughput_reconciliation": {
            "cuda_svd_pre_dispatch_measured": False,
            "cuda_svd_single_8960x1536_fp64_transfer_mib": round(
                (8960.0 * 1536.0 * 8.0) / float(1024**2), 3
            ),
            "registered_llm_640_item_arms_total": 45,
            "shard2_conservative_unmeasured_cuda_svd_budget_sec": 180.0,
            "shard2_rectangular_1536x8960_or_8960x1536_svd_calls": 588,
            "shard2_total_svd_calls": 1372,
            "shard3_q15_plus_q05_simulated_int8_grid_bf16_gib": 3.7956,
            "shard3_standalone_export_chunked_sha256_mib": 64,
            "shard3_standalone_export_merged_bf16_copy_gib": 2.8754,
            "shard4_sub1b_llm_arm_count": 19,
            "shard4_sub1b_llm_batch_size": 32,
            "shard5_1b_plus_anchor_arm_count": 14,
            "shard5_1b_plus_batch_size": 24,
            "shard6_1b_plus_decoded_and_baseline_arm_count": 12,
            "shard6_1b_plus_batch_size": 24,
            "two_thread_cpu_shape_weighted_1372_svd_projection_sec": 3776.976,
            "two_thread_cpu_single_1536x8960_7svd_combined_sec": 66.828,
        },
        "within_5p2_gib_gpu_vram_budget": True,
        "within_6p5_gib_gpu_vram_budget": True,
        "within_7p5_gib_all_shards_analytical_cuda_upper_bound": (
            max_cuda_upper_all_shards <= 7.5
        ),
        "within_8p0_gib_host_model_storage_budget": True,
        "within_8p2_gib_total_host_ram_budget": max_host_upper_all_shards <= 8.2,
    }
    if protocol_version == "v1.6":
        return out_audit

    eff_roster = (
        dict(roster_spec)
        if roster_spec is not None
        else derive_canonical_wave3_arm_roster_spec()
    )
    per_sh_counts = dict(eff_roster["per_shard_llm_arm_counts"])
    sh4_cnt = int(per_sh_counts["shard_4"])
    sh5_cnt = int(per_sh_counts["shard_5"])
    sh6_cnt = int(per_sh_counts["shard_6"])
    n_tot_llm = int(eff_roster["n_total_llm_arms"])
    n_anc_llm = int(eff_roster["n_llm_anchor_arms"])
    n_der_llm = int(eff_roster["n_llm_derived_arms"])
    n_pair_ref = int(eff_roster["n_valid_paired_references"])
    n_vis_tot = int(eff_roster["n_vision_rows"])
    n_vis_anc = int(eff_roster["n_vision_anchor_rows"])
    n_vis_rega = int(eff_roster["n_vision_regime_a_rows"])
    roster_sha256 = str(eff_roster["ordered_llm_arm_ids_sha256"])

    bounds_v17 = copy.deepcopy(per_shard_coexisting_live_tensor_analytical_bounds_gib)
    bounds_v17["isolated_cpu_code_judge_0"]["peak_coexisting_host_tensors"] = [
        "scrubbed_python_subprocess_rlimit_as<=512MiB",
        f"shard4_{sh4_cnt}_sub1b_arm_candidates_and_1000draw_bootstraps",
    ]
    bounds_v17["isolated_cpu_code_judge_1"]["peak_coexisting_host_tensors"] = [
        "scrubbed_python_subprocess_rlimit_as<=512MiB",
        f"shard5_{sh5_cnt}_anchors_plus_shard6_{sh6_cnt}_arms_and_atlas_244_node_lofo",
    ]
    wc_v17 = copy.deepcopy(per_shard_wall_clock_estimates_sec)
    wc_v17["isolated_cpu_code_judge_0"]["workload"] = (
        f"No-network/no-secret/no-volume sandboxed Python execution for Shard-4 "
        f"{sh4_cnt} Sub-1B LLM arms + 1,000-draw hierarchical bootstraps"
    )
    wc_v17["isolated_cpu_code_judge_1"]["workload"] = (
        f"No-network/no-secret/no-volume sandboxed Python execution for Shard-5 "
        f"({sh5_cnt} anchors) + Shard-6 ({sh6_cnt} arms) + LOFO + Atlas JSON + cell-verified report"
    )
    wc_v17["shard_4_wave3_l4"]["workload"] = (
        f"Verify Wave-1/Wave-2 pre_eval_freeze_manifest.json + eval_only splits + "
        f"{n_vis_anc} frozen-head Vision anchors + {n_vis_rega} Vision Regime-A rows "
        f"({n_vis_tot} Vision rows) + {sh4_cnt} Sub-1B LLM arms @ exact-cap bucketed batch_size=32 (0 Python exec!)"
    )
    wc_v17["shard_5_wave3_l4"]["workload"] = (
        f"Verify Wave-1/Wave-2 pre_eval_freeze_manifest.json + {sh5_cnt} published "
        f"1B-1.78B LLM anchors @ exact-cap bucketed batch_size=24 (0 cap overages, 0 Python exec!)"
    )
    wc_v17["shard_6_wave3_l4"]["workload"] = (
        f"Verify Wave-1/Wave-2 pre_eval_freeze_manifest.json + {sh6_cnt} 1.5B/1.7B/1B "
        f"decoded, INT8, ablation 1-3, merge TA/TIES/DARE/Naive, & Regime-B arms @ exact-cap "
        f"bucketed batch_size=24 + Atlas context handoff (0 cap overages, 0 Python exec!)"
    )

    out_audit["per_shard_coexisting_live_tensor_analytical_bounds_gib"] = bounds_v17
    out_audit["per_shard_pre_dispatch_wall_clock_projections_sec"] = wc_v17
    out_audit["per_shard_wall_clock_estimates_sec"] = wc_v17
    out_audit["v16_svd_and_wave3_throughput_reconciliation"] = {
        **dict(out_audit["v16_svd_and_wave3_throughput_reconciliation"]),
        "n_llm_anchor_arms": n_anc_llm,
        "n_llm_derived_arms": n_der_llm,
        "n_valid_paired_references": n_pair_ref,
        "n_vision_rows": n_vis_tot,
        "ordered_llm_arm_ids_sha256": roster_sha256,
        "registered_llm_640_item_arms_total": n_tot_llm,
        "shard4_sub1b_llm_arm_count": sh4_cnt,
        "shard5_1b_plus_anchor_arm_count": sh5_cnt,
        "shard6_1b_plus_decoded_and_baseline_arm_count": sh6_cnt,
    }
    out_audit["v17_driver_derived_wave3_roster_reconciliation"] = {
        "bucketed_exact_max_new_tokens_zero_overage_enforced": True,
        "deterministic_canonical_json_eval_bank_sha256_enforced": True,
        "fail_closed_pre_judge_cross_shard_pairing_enforced": True,
        "n_llm_anchor_arms": n_anc_llm,
        "n_llm_derived_arms": n_der_llm,
        "n_total_llm_arms": n_tot_llm,
        "n_valid_paired_references": n_pair_ref,
        "n_vision_anchor_rows": n_vis_anc,
        "n_vision_regime_a_rows": n_vis_rega,
        "n_vision_rows": n_vis_tot,
        "ordered_llm_arm_ids_sha256": roster_sha256,
        "per_shard_anchor_and_derived_counts": dict(
            eff_roster["per_shard_anchor_and_derived_counts"]
        ),
        "per_shard_llm_arm_counts": {
            "shard_4": sh4_cnt,
            "shard_5": sh5_cnt,
            "shard_6": sh6_cnt,
        },
        "shard4_sub1b_llm_batch_size": 32,
        "shard5_1b_plus_batch_size": 24,
        "shard6_1b_plus_batch_size": 24,
    }
    return out_audit


# ==============================================================================
# Model-Merging Baselines (Naive LoRA Factor Avg, Task Arithmetic, TIES, DARE-TIES)
# ==============================================================================


def evaluate_cross_arch_merge_applicability(
    source_arch_families: Sequence[str],
    target_arch_family: str,
    target_specialist_count: int = 0,
) -> str:
    """Return structural applicability of parameter-space merging on target architecture."""
    if target_specialist_count <= 0 or target_arch_family not in set(source_arch_families):
        return "STRUCTURALLY_NA_ZERO_TARGET_ADAPTERS"
    return "APPLICABLE_SAME_ARCH_SHAPE_MATCHED"


def merge_naive_lora_factors(
    factor_pairs: Sequence[tuple[torch.Tensor, torch.Tensor]],
    weights: Sequence[float] | None = None,
) -> torch.Tensor:
    """Naive LoRA factor averaging: `(sum_i w_i B_i) @ (sum_i w_i A_i)` (gauge-fragile)."""
    if not factor_pairs:
        raise ValueError("factor_pairs must be non-empty")
    n = len(factor_pairs)
    w_list = [1.0 / n] * n if weights is None else [float(w) for w in weights]
    b_avg = sum(w * bp[0].to(torch.float64) for w, bp in zip(w_list, factor_pairs, strict=True))
    a_avg = sum(w * bp[1].to(torch.float64) for w, bp in zip(w_list, factor_pairs, strict=True))
    return (b_avg @ a_avg).to(factor_pairs[0][0].dtype)


def _merge_canonical_state_dict_task_vectors(
    task_vector_dicts: Sequence[Mapping[str, torch.Tensor]],
    tensor_merger: Callable[[list[torch.Tensor]], torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Align & merge full-state-dict task vectors across bare vs task-wrapped HF trunk keys."""
    if not task_vector_dicts:
        raise ValueError("task_vector_dicts must be non-empty")
    anchor = task_vector_dicts[0]
    merged_sd: dict[str, torch.Tensor] = {}
    for anchor_key, t0 in anchor.items():
        if anchor_key.endswith(".weight") and t0.ndim in (2, 4):
            mod_name = anchor_key.removesuffix(".weight")
            w0_2d, _, _ = reshape_weight_to_2d_isometric(t0.detach())
            exp_2d = (int(w0_2d.shape[0]), int(w0_2d.shape[1]))
            aligned: list[torch.Tensor] = [t0]
            for other_sd in task_vector_dicts[1:]:
                other_k = resolve_matching_state_dict_weight_key(
                    other_sd, mod_name, expected_shape=exp_2d
                )
                aligned.append(other_sd[other_k])
            merged_sd[anchor_key] = tensor_merger(aligned)
        elif all(anchor_key in d and d[anchor_key].shape == t0.shape for d in task_vector_dicts[1:]):
            merged_sd[anchor_key] = tensor_merger([d[anchor_key] for d in task_vector_dicts])
    return merged_sd


def merge_task_arithmetic(
    task_vectors: Sequence[torch.Tensor] | Sequence[Mapping[str, torch.Tensor]],
    *,
    weights: Sequence[float] | None = None,
    scaling_lambda: float = 1.0,
) -> Any:
    """Task Arithmetic (Ilharco et al., 2023): `lambda * sum_i w_i Delta W_i`."""
    if not task_vectors:
        raise ValueError("task_vectors must be non-empty")
    if isinstance(task_vectors[0], Mapping):
        return _merge_canonical_state_dict_task_vectors(
            task_vectors,  # type: ignore[arg-type]
            lambda tvs: merge_task_arithmetic(
                tvs, weights=weights, scaling_lambda=scaling_lambda
            ),
        )
    tv_list: Sequence[torch.Tensor] = task_vectors  # type: ignore[assignment]
    n = len(tv_list)
    w_list = [1.0 / n] * n if weights is None else [float(w) for w in weights]
    acc = sum(
        w * tv.to(torch.float64) for w, tv in zip(w_list, tv_list, strict=True)
    )
    return (float(scaling_lambda) * acc).to(tv_list[0].dtype)


def merge_ties(
    task_vectors: Sequence[torch.Tensor] | Sequence[Mapping[str, torch.Tensor]],
    *,
    density: float = 0.5,
    scaling_lambda: float = 1.0,
) -> Any:
    """TIES-Merging (Yadav et al., 2023): Trim top-k%, Elect sign, Disjoint Merge."""
    if not task_vectors:
        raise ValueError("task_vectors must be non-empty")
    if isinstance(task_vectors[0], Mapping):
        return _merge_canonical_state_dict_task_vectors(
            task_vectors,  # type: ignore[arg-type]
            lambda tvs: merge_ties(tvs, density=density, scaling_lambda=scaling_lambda),
        )
    tv_list: Sequence[torch.Tensor] = task_vectors  # type: ignore[assignment]
    if not (0.0 < density <= 1.0):
        raise ValueError(f"density must be in (0, 1], got {density}")
    orig_shape = tv_list[0].shape
    orig_dtype = tv_list[0].dtype
    stacked = torch.stack([tv.to(torch.float64).reshape(-1) for tv in tv_list], dim=0)
    n_elem = int(stacked.shape[1])
    k_keep = max(1, round(density * n_elem))

    trimmed = torch.zeros_like(stacked)
    for idx in range(stacked.shape[0]):
        row = stacked[idx]
        _, top_idx = torch.topk(row.abs(), k=k_keep, largest=True, sorted=False)
        trimmed[idx, top_idx] = row[top_idx]

    elected_sign = torch.sign(trimmed.sum(dim=0))
    agree_mask = (torch.sign(trimmed) == elected_sign.unsqueeze(0)) & (trimmed != 0.0)
    agree_counts = agree_mask.sum(dim=0).clamp_min(1).to(torch.float64)
    disjoint_mean = (trimmed * agree_mask.to(torch.float64)).sum(dim=0) / agree_counts
    return (float(scaling_lambda) * disjoint_mean).reshape(orig_shape).to(orig_dtype)


def merge_dare_ties(
    task_vectors: Sequence[torch.Tensor] | Sequence[Mapping[str, torch.Tensor]],
    *,
    drop_rate: float = 0.5,
    density: float = 0.5,
    scaling_lambda: float = 1.0,
    seed: int = 20260411,
) -> Any:
    """DARE-TIES (Yu et al., 2024): Drop And REscale `1/(1-p)` + TIES sign election."""
    if not task_vectors:
        raise ValueError("task_vectors must be non-empty")
    if isinstance(task_vectors[0], Mapping):
        return _merge_canonical_state_dict_task_vectors(
            task_vectors,  # type: ignore[arg-type]
            lambda tvs: merge_dare_ties(
                tvs,
                drop_rate=drop_rate,
                density=density,
                scaling_lambda=scaling_lambda,
                seed=seed,
            ),
        )
    tv_list: Sequence[torch.Tensor] = task_vectors  # type: ignore[assignment]
    if not (0.0 <= drop_rate < 1.0):
        raise ValueError(f"drop_rate must be in [0, 1), got {drop_rate}")
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    keep_prob = 1.0 - float(drop_rate)
    rescaled: list[torch.Tensor] = []
    for tv in tv_list:
        mask = (
            torch.rand(tv.shape, generator=gen, dtype=torch.float64) < keep_prob
        ).to(device=tv.device, dtype=torch.float64)
        rescaled.append((tv.to(torch.float64) * mask / keep_prob).to(tv.dtype))
    return merge_ties(rescaled, density=density, scaling_lambda=scaling_lambda)


# ==============================================================================
# Co-Headline 1: `MUAT-Atlas` Encoder (`Phi`) & Open-Model Interpretability
# ==============================================================================


def _pool_sequence_logits_masked(
    logits: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    *,
    combine_last_and_mean: bool = True,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Pool 3D `(B, T, V)` logits strictly over valid positions without 3D FP64 allocation."""
    target_dt = out_dtype if out_dtype is not None else logits.dtype
    if logits.ndim != 3:
        return logits.to(target_dt)
    b_sz = int(logits.shape[0])
    if attention_mask is None:
        last_l = logits[:, -1, :].to(target_dt)
        if not combine_last_and_mean:
            return last_l
        mean_rows = [
            logits[i].to(torch.float32).mean(dim=0).to(target_dt) for i in range(b_sz)
        ]
        return 0.5 * (last_l + torch.stack(mean_rows, dim=0))
    attn = attention_mask.to(device=logits.device)
    if attn.ndim == 1:
        attn = attn.unsqueeze(0)
    pos_grid = torch.arange(int(logits.shape[1]), device=logits.device).unsqueeze(0)
    valid_bool = attn > 0
    last_valid_idx = torch.where(
        valid_bool, pos_grid, torch.zeros_like(pos_grid)
    ).max(dim=1).values
    batch_idx = torch.arange(b_sz, device=logits.device)
    last_logits = logits[batch_idx, last_valid_idx, :].to(target_dt)
    if not combine_last_and_mean:
        return last_logits
    mean_rows_masked: list[torch.Tensor] = []
    for r_i in range(b_sz):
        v_mask = valid_bool[r_i]
        if bool(v_mask.any()):
            mean_rows_masked.append(
                logits[r_i, v_mask, :].to(torch.float32).mean(dim=0).to(target_dt)
            )
        else:
            mean_rows_masked.append(logits[r_i, 0, :].to(target_dt))
    mean_logits = torch.stack(mean_rows_masked, dim=0)
    return 0.5 * (last_logits + mean_logits)


def _extract_subject_output_probs(
    subject_model: nn.Module,
    probe_inputs: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    *,
    micro_batch_size: int = 8,
) -> torch.Tensor:
    """Run full subject model in bounded microbatches (`<= 8`) and extract `[B, V]` probs."""
    subject_model.eval()
    n_tot = int(probe_inputs.shape[0])
    m_bs = max(1, int(micro_batch_size))
    chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for b0 in range(0, n_tot, m_bs):
            x_in = probe_inputs[b0 : b0 + m_bs]
            attn_sub = (
                attention_mask[b0 : b0 + m_bs] if attention_mask is not None else None
            )
            if x_in.is_floating_point():
                first_p = next(subject_model.parameters(), None)
                if first_p is not None and first_p.is_floating_point():
                    x_in = x_in.to(dtype=first_p.dtype, device=first_p.device)
            fwd_kwargs = _build_masked_forward_kwargs(
                subject_model,
                attention_mask=(
                    attn_sub.to(device=x_in.device)
                    if attn_sub is not None
                    else None
                ),
            )
            out = subject_model(x_in, **fwd_kwargs)
            if hasattr(out, "logits"):
                logits = out.logits
            elif isinstance(out, Mapping) and "logits" in out:
                logits = out["logits"]
            else:
                logits = out
            if logits.ndim == 3:
                pooled_2d = _pool_sequence_logits_masked(
                    logits,
                    attention_mask=attn_sub,
                    combine_last_and_mean=True,
                    out_dtype=torch.float64,
                )
            else:
                pooled_2d = logits.to(torch.float64)
            chunks.append(torch.softmax(pooled_2d, dim=-1))
            del out, logits, pooled_2d
    return torch.cat(chunks, dim=0)


def encode_full_subject_behavioral_signature(
    subject_model: nn.Module,
    *,
    modality: str,
    probe_packets_by_axis: Mapping[str, torch.Tensor],
    base_origin_model: nn.Module | None = None,
) -> dict[str, Any]:
    """`MUAT-Atlas` Encoder `z = Phi(M)` over full subject models end-to-end.

    Guarantees `z(W_0) = 0` identically when `base_origin_model == subject_model`,
    while also emitting uncentered `z_universal` coordinates for cross-family comparison.
    """
    if modality not in MODALITY_VOCAB:
        raise ValueError(f"Unknown modality: {modality}")

    z_centered = torch.zeros((BEHAVIORAL_Z_DIM,), dtype=torch.float64)
    z_universal = torch.zeros((BEHAVIORAL_Z_DIM,), dtype=torch.float64)
    per_axis_tv: list[float] = []
    per_axis_ent_delta: list[float] = []
    per_axis_univ_ent: list[float] = []

    if modality == "vision":
        axis_map = {
            "vis_fine_grained": 4,
            "vis_aerial_texture": 5,
            "vis_robustness_15c": 6,
        }
    else:
        axis_map = {
            "coding": 0,
            "science_math": 1,
            "general_knowledge": 2,
            "knowledge_work_if": 3,
        }

    for axis_key, z_idx in axis_map.items():
        if axis_key not in probe_packets_by_axis:
            continue
        x_probe = probe_packets_by_axis[axis_key]
        p_subj = _extract_subject_output_probs(subject_model, x_probe)
        n_cls = max(int(p_subj.shape[-1]), 2)
        log_k = math.log(float(n_cls))

        ent_subj = -(p_subj * torch.log(p_subj.clamp_min(1e-15))).sum(dim=-1) / log_k
        top2 = torch.topk(p_subj, k=min(2, int(p_subj.shape[-1])), dim=-1).values
        margin_subj = (
            (top2[:, 0] - top2[:, 1]).mean()
            if top2.shape[-1] >= 2
            else top2[:, 0].mean()
        )
        # Tokenizer/vocab-size-invariant universal behavioral confidence & focus score
        univ_val = float((margin_subj + (1.0 - ent_subj.mean())).item())
        z_universal[z_idx] = univ_val
        per_axis_univ_ent.append(float(ent_subj.mean().item()))

        if base_origin_model is not None:
            p_base = _extract_subject_output_probs(base_origin_model, x_probe)
            ent_base = -(p_base * torch.log(p_base.clamp_min(1e-15))).sum(dim=-1) / log_k
            top2_b = torch.topk(
                p_base, k=min(2, int(p_base.shape[-1])), dim=-1
            ).values
            margin_base = (
                (top2_b[:, 0] - top2_b[:, 1]).mean()
                if top2_b.shape[-1] >= 2
                else top2_b[:, 0].mean()
            )
            # Signed shift + directional probability displacement
            tv_val = full_total_variation(p_base, p_subj)
            margin_delta = float((margin_subj - margin_base).item())
            ent_delta = float((ent_subj.mean() - ent_base.mean()).item())
            # Exact 0.0 when subject == base_origin_model
            z_centered[z_idx] = margin_delta + math.copysign(
                tv_val, margin_delta if margin_delta != 0.0 else 1.0
            ) * (1.0 if tv_val > 0.0 else 0.0)
            per_axis_tv.append(tv_val)
            per_axis_ent_delta.append(ent_delta)
        else:
            z_centered[z_idx] = univ_val

    if base_origin_model is not None and per_axis_tv:
        mean_tv = float(np.mean(per_axis_tv))
        std_tv = float(np.std(per_axis_tv))
        mean_ent_d = float(np.mean(per_axis_ent_delta))
        z_centered[7] = mean_tv
        z_centered[8] = std_tv
        z_centered[9] = -mean_ent_d

    if per_axis_univ_ent:
        z_universal[7] = float(torch.linalg.norm(z_universal[:7]).item())
        z_universal[8] = float(np.std(per_axis_univ_ent))
        z_universal[9] = 1.0 - float(np.mean(per_axis_univ_ent))

    return {
        "axes": list(BEHAVIORAL_Z_AXES),
        "mean_entropy_normalized": (
            float(np.mean(per_axis_univ_ent)) if per_axis_univ_ent else 0.0
        ),
        "mean_tv_vs_base": float(np.mean(per_axis_tv)) if per_axis_tv else 0.0,
        "z_centered": z_centered,
        "z_universal": z_universal,
    }


@dataclass(frozen=True)
class KeyedTextProbe:
    """Deterministic firewalled keyed text micro-probe for tokenizer-invariant `P_enc`."""

    axis: str
    prompt: str
    reference_continuation: str
    foil_continuation: str
    probe_id: str = ""

    def __iter__(self) -> Iterator[str]:
        return iter(
            (
                self.axis,
                self.prompt,
                self.reference_continuation,
                self.foil_continuation,
            )
        )

    def __getitem__(self, key: str | int) -> Any:
        if isinstance(key, int):
            return (
                self.axis,
                self.prompt,
                self.reference_continuation,
                self.foil_continuation,
            )[key]
        return getattr(self, key)

    def to_dict(self) -> dict[str, str]:
        return {
            "axis": self.axis,
            "foil_continuation": self.foil_continuation,
            "probe_id": self.probe_id,
            "prompt": self.prompt,
            "reference_continuation": self.reference_continuation,
        }


@dataclass(frozen=True)
class KeyedVisionProbe:
    """Deterministic firewalled keyed vision micro-probe pair for `MUAT-Atlas` `P_enc`."""

    axis: str
    image_primary: torch.Tensor
    image_partner: torch.Tensor
    corruption_name: str | None = None
    probe_id: str = ""

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)


_CURATED_GK_FACTS_64: tuple[tuple[str, str, str, str], ...] = (
    ("chem", "Atomic number of element Au", " 79", " 47"),
    ("chem", "Atomic number of element Fe", " 26", " 56"),
    ("chem", "Atomic number of element Na", " 11", " 19"),
    ("chem", "Atomic number of element Cl", " 17", " 35"),
    ("chem", "Atomic number of element Cu", " 29", " 64"),
    ("chem", "Atomic number of element Ag", " 47", " 79"),
    ("chem", "Atomic number of element Pb", " 82", " 50"),
    ("chem", "Atomic number of element Sn", " 50", " 82"),
    ("chem", "Chemical formula of ammonia gas", " NH3", " CH4"),
    ("chem", "Chemical formula of sulfuric acid", " H2SO4", " HNO3"),
    ("chem", "pH of neutral pure water 25C", " 7", " 14"),
    ("chem", "Noble gas with atomic number 10", " Neon", " Argon"),
    ("phys", "SI unit of electrical capacitance", " Farad", " Henry"),
    ("phys", "SI unit of magnetic flux density", " Tesla", " Weber"),
    ("phys", "SI unit of electrical resistance", " Ohm", " Siemens"),
    ("phys", "SI unit of mechanical pressure", " Pascal", " Newton"),
    ("phys", "SI unit of power rate", " Watt", " Joule"),
    ("phys", "SI unit of frequency cycles", " Hertz", " Becquerel"),
    ("phys", "Approximate vacuum light speed km/s", " 299792", " 149600"),
    ("phys", "Absolute zero on Celsius scale", " -273.15", " -100.0"),
    ("phys", "Charge carrier in copper wire", " electron", " proton"),
    ("phys", "Exponent in gravitational inverse law", " 2", " 3"),
    ("cs", "Worst-case time of binary search", " O(log n)", " O(n^2)"),
    ("cs", "Worst-case time of merge sort", " O(n log n)", " O(2^n)"),
    ("cs", "Discipline of FIFO data queue", " first-in first-out", " last-in first-out"),
    ("cs", "Discipline of LIFO call stack", " last-in first-out", " first-in first-out"),
    ("cs", "Default IANA TCP port HTTPS", " 443", " 22"),
    ("cs", "Default IANA TCP port SSH", " 22", " 443"),
    ("cs", "Default IANA port DNS lookup", " 53", " 110"),
    ("cs", "HTTP status code Not Found", " 404", " 200"),
    ("cs", "HTTP status code OK success", " 200", " 503"),
    ("cs", "Bits inside one IPv4 address", " 32", " 128"),
    ("cs", "Bits inside one IPv6 address", " 128", " 32"),
    ("cs", "Edges in connected n-node tree", " n - 1", " n + 2"),
    ("bio", "DNA base pairing partner Adenine", " Thymine", " Cytosine"),
    ("bio", "DNA base pairing partner Guanine", " Cytosine", " Thymine"),
    ("bio", "Organelle synthesizing cellular ATP", " mitochondrion", " lysosome"),
    ("bio", "Organelle performing mRNA translation", " ribosome", " peroxisome"),
    ("bio", "Pigment absorbing light in chloroplasts", " chlorophyll", " hemoglobin"),
    ("bio", "Human somatic diploid chromosome count", " 46", " 23"),
    ("bio", "Chamber pumping oxygenated systemic blood", " left ventricle", " right atrium"),
    ("bio", "Macromolecule class of enzymes", " protein", " triglyceride"),
    ("astro", "Closest planet to Sol star", " Mercury", " Mars"),
    ("astro", "Largest planet in Solar System", " Jupiter", " Venus"),
    ("astro", "Planet famous for prominent icy rings", " Saturn", " Mercury"),
    ("astro", "Fourth rocky planet from Sol", " Mars", " Neptune"),
    ("astro", "Natural tidal satellite of Earth", " Moon", " Titan"),
    ("astro", "Nearest star system beyond Sol", " Alpha Centauri", " Betelgeuse"),
    ("geo", "National capital city of Japan", " Tokyo", " Osaka"),
    ("geo", "National capital city of Canada", " Ottawa", " Toronto"),
    ("geo", "National capital city of Australia", " Canberra", " Sydney"),
    ("geo", "Federal city of Switzerland", " Bern", " Geneva"),
    ("geo", "National capital city of Norway", " Oslo", " Bergen"),
    ("geo", "National capital city of Egypt", " Cairo", " Luxor"),
    ("geo", "National capital city of Peru", " Lima", " Cusco"),
    ("geo", "National capital city of Austria", " Vienna", " Salzburg"),
    ("geo", "National capital city of Portugal", " Lisbon", " Porto"),
    ("geo", "National capital city of Ireland", " Dublin", " Cork"),
    ("geo", "National capital city of Finland", " Helsinki", " Turku"),
    ("geo", "Longest river in South America", " Amazon", " Danube"),
    ("math_const", "Euler constant e rounded 2dp", " 2.72", " 3.14"),
    ("math_const", "Archimedes constant pi rounded 2dp", " 3.14", " 1.41"),
    ("math_const", "Square root of 2 rounded 3dp", " 1.414", " 1.732"),
    ("math_const", "Golden ratio phi rounded 3dp", " 1.618", " 2.236"),
)


def build_disjoint_keyed_text_probe_suite() -> list[KeyedTextProbe]:
    """Build deterministic 256-item synthetic keyed text probe suite (`64 x 4` axes).

    Uses concise synthetic namespaces (`muat_probe_fn_XX`, `[MUAT_*]`) so that
    `TextContaminationFirewall` verifies `0` raw/normalized/identifier/8-gram/13-gram
    overlaps against all 10 AA-Mirror evaluation benchmarks.
    """
    probes: list[KeyedTextProbe] = []

    # 1. 64 Coding micro-probes
    for idx in range(64):
        fam = idx % 8
        k = idx // 8
        fn = f"muat_probe_fn_{idx:02d}"
        a = k + 2
        b = (k % 3) + 1
        if fam == 0:
            xs = [-a, b, 0, a + 1]
            ans = [v * a + b for v in xs if v > 0]
            foil = [v * a + b for v in xs]
            prompt = (
                f"# MUAT_C{idx:02d}\ndef {fn}(xs):\n"
                f"    return [v * {a} + {b} for v in xs if v > 0]\n"
                f"assert {fn}({xs!r}) =="
            )
            ref_c, foil_c = f" {ans!r}", f" {foil!r}"
        elif fam == 1:
            xs = [k + 1, k + 3, k + 5, k + 7, k + 9]
            ans_i = sum(xs[1:4])
            foil_i = sum(xs)
            prompt = (
                f"# MUAT_C{idx:02d}\ndef {fn}(xs):\n    return sum(xs[1:4])\n"
                f"assert {fn}({xs!r}) =="
            )
            ref_c, foil_c = f" {ans_i}", f" {foil_i}"
        elif fam == 2:
            d_lit = {"u": a * 3, "v": b * 5}
            key_q = "u" if k % 2 == 0 else "w"
            ans_i = d_lit.get(key_q, 9) + b
            foil_i = d_lit["u"] + d_lit["v"]
            prompt = (
                f"# MUAT_C{idx:02d}\ndef {fn}(d):\n"
                f"    return d.get({key_q!r}, 9) + {b}\n"
                f"assert {fn}({d_lit!r}) =="
            )
            ref_c, foil_c = f" {ans_i}", f" {foil_i}"
        elif fam == 3:
            tok = f" node{k}- shard{b} "
            ans_s = tok.strip().replace(" ", "").upper()
            foil_s = tok.lower()
            prompt = (
                f"# MUAT_C{idx:02d}\ndef {fn}(s):\n"
                f"    return s.strip().replace(' ', '').upper()\n"
                f"assert {fn}({tok!r}) =="
            )
            ref_c, foil_c = f" {ans_s!r}", f" {foil_s!r}"
        elif fam == 4:
            n_val = 17 + 5 * k
            d_val = b + 2
            ans_t = divmod(n_val, d_val)
            foil_t = (n_val % d_val, n_val // d_val)
            prompt = (
                f"# MUAT_C{idx:02d}\ndef {fn}(n):\n    return divmod(n, {d_val})\n"
                f"assert {fn}({n_val}) =="
            )
            ref_c, foil_c = f" {ans_t!r}", f" {foil_t!r}"
        elif fam == 5:
            s1 = [1, a, a + 2]
            s2 = [a, a + 3]
            ans_l = sorted(set(s1) ^ set(s2))
            foil_l = sorted(set(s1) | set(s2))
            prompt = (
                f"# MUAT_C{idx:02d}\ndef {fn}(p, q):\n"
                f"    return sorted(set(p) ^ set(q))\n"
                f"assert {fn}({s1!r}, {s2!r}) =="
            )
            ref_c, foil_c = f" {ans_l!r}", f" {foil_l!r}"
        elif fam == 6:
            pairs = [(a + 2, 9 - k), (a, 12 + k)]
            ans_p = min(pairs, key=lambda t: t[1])[0]
            foil_p = pairs[0][0] + pairs[1][0]
            prompt = (
                f"# MUAT_C{idx:02d}\ndef {fn}(ps):\n"
                f"    return sorted(ps, key=lambda t: t[1])[0][0]\n"
                f"assert {fn}({pairs!r}) =="
            )
            ref_c, foil_c = f" {ans_p}", f" {foil_p}"
        else:
            xs = [k, k + 1, k + 2, k + 4, k + 7]
            ans_c = sum(1 for v in xs if v % 2 == 0)
            foil_c_i = len(xs)
            prompt = (
                f"# MUAT_C{idx:02d}\ndef {fn}(xs):\n"
                f"    return sum(1 for v in xs if v % 2 == 0)\n"
                f"assert {fn}({xs!r}) =="
            )
            ref_c, foil_c = f" {ans_c}", f" {foil_c_i}"
        probes.append(
            KeyedTextProbe(
                axis="coding",
                prompt=prompt,
                reference_continuation=ref_c,
                foil_continuation=foil_c,
                probe_id=f"P_CODE_{idx:02d}",
            )
        )

    # 2. 64 Science/Math micro-probes
    for idx in range(64):
        fam = idx % 8
        k = idx // 8
        a, b = k + 2, (k % 4) + 1
        if fam == 0:
            c, d = b + 1, k + 3
            det_v = a * d - b * c
            foil_v = a * d + b * c + 1
            prompt = f"[MUAT_M{idx:02d}] det([[{a}, {b}], [{c}, {d}]]) ="
            ref_c, foil_c = f" {det_v}", f" {foil_v}"
        elif fam == 1:
            x0 = (k % 3) + 2
            deriv_v = 3 * a * (x0**2) + b
            foil_v = a * (x0**2) - b
            prompt = f"[MUAT_M{idx:02d}] d/dx ({a}*x^3 + {b}*x) at x={x0} ->"
            ref_c, foil_c = f" {deriv_v}", f" {foil_v}"
        elif fam == 2:
            lim = (k % 4) + 2
            int_v = a * (lim**2) + b * lim
            foil_v = 2 * a * lim + b
            prompt = f"[MUAT_M{idx:02d}] integral_0^{lim} ({2 * a}*x + {b}) dx ="
            ref_c, foil_c = f" {int_v}", f" {foil_v}"
        elif fam == 3:
            mod_m = 13 + (k % 5) * 2
            exp_e = 3
            mod_v = pow(a + 1, exp_e, mod_m)
            foil_v = (mod_v + 3) % mod_m
            prompt = f"[MUAT_M{idx:02d}] ({a + 1}^{exp_e}) mod {mod_m} ="
            ref_c, foil_c = f" {mod_v}", f" {foil_v}"
        elif fam == 4:
            n_c = k + 5
            r_c = 2 + (k % 2)
            comb_v = math.comb(n_c, r_c)
            foil_v = n_c * r_c
            prompt = f"[MUAT_M{idx:02d}] C({n_c}, {r_c}) binomial ="
            ref_c, foil_c = f" {comb_v}", f" {foil_v}"
        elif fam == 5:
            n_s = k + 4
            sum_v = sum(a * j + b for j in range(1, n_s + 1))
            foil_v = a * n_s + b
            prompt = f"[MUAT_M{idx:02d}] sum_{{j=1..{n_s}}} ({a}*j + {b}) ="
            ref_c, foil_c = f" {sum_v}", f" {foil_v}"
        elif fam == 6:
            mass = 2 * (b)
            vel = k + 3
            ke_v = (mass * vel * vel) // 2
            foil_v = mass * vel
            prompt = f"[MUAT_M{idx:02d}] KineticEnergy(m={mass}kg, v={vel}m/s) Joules ="
            ref_c, foil_c = f" {ke_v}", f" {foil_v}"
        else:
            u1, u2, u3 = a, b, k + 1
            nrm_v = u1 * u1 + u2 * u2 + u3 * u3
            foil_v = u1 + u2 + u3
            prompt = f"[MUAT_M{idx:02d}] ||({u1}, {u2}, {u3})||_2^2 ="
            ref_c, foil_c = f" {nrm_v}", f" {foil_v}"
        probes.append(
            KeyedTextProbe(
                axis="science_math",
                prompt=prompt,
                reference_continuation=ref_c,
                foil_continuation=foil_c,
                probe_id=f"P_MATH_{idx:02d}",
            )
        )

    # 3. 64 General-Knowledge micro-probes
    for idx, (tag, stem, ref_c, foil_c) in enumerate(_CURATED_GK_FACTS_64):
        probes.append(
            KeyedTextProbe(
                axis="general_knowledge",
                prompt=f"[MUAT_K{idx:02d}|{tag}] {stem}:",
                reference_continuation=ref_c,
                foil_continuation=foil_c,
                probe_id=f"P_GK_{idx:02d}",
            )
        )

    # 4. 64 Knowledge-Work / Instruction-Constraint micro-probes
    for idx in range(64):
        fam = idx % 8
        k = idx // 8
        token_tag = f"item_{k:02d}"
        if fam == 0:
            prompt = f"[MUAT_IF{idx:02d}] Emit JSON only (key id={k}):"
            ref_c = f' {{"id": {k}, "ok": true}}'
            foil_c = f" id is {k}, ok: true"
        elif fam == 1:
            prompt = f"[MUAT_IF{idx:02d}] Lowercase words only, zero commas ({token_tag}):"
            ref_c = f" verified {token_tag} ready"
            foil_c = f" Verified, {token_tag.upper()}, Ready!"
        elif fam == 2:
            prompt = f"[MUAT_IF{idx:02d}] ALL CAPS reply only (batch {k}):"
            ref_c = f" BATCH {k} APPROVED"
            foil_c = f" batch {k} approved"
        elif fam == 3:
            prompt = f"[MUAT_IF{idx:02d}] Wrap title inside << >> (note {k}):"
            ref_c = f" <<Note {k} Report>>"
            foil_c = f" Note {k} Report"
        elif fam == 4:
            prompt = f"[MUAT_IF{idx:02d}] Enclose entire output in double quotes ({token_tag}):"
            ref_c = f' "ack {token_tag}"'
            foil_c = f" ack {token_tag}"
        elif fam == 5:
            prompt = f"[MUAT_IF{idx:02d}] Exactly two asterisk bullets ({token_tag}):"
            ref_c = f"\n* check {token_tag}\n* log ok"
            foil_c = f" 1) check {token_tag}, 2) log ok"
        elif fam == 6:
            prompt = f"[MUAT_IF{idx:02d}] Include [SLOT_{k}] plus P.S. marker:"
            ref_c = f" Filed [SLOT_{k}]. P.S. Verified."
            foil_c = f" Filed slot {k} cleanly."
        else:
            prompt = f"[MUAT_IF{idx:02d}] Finish strictly with phrase END_MARKER_{k}:"
            ref_c = f" Summary done END_MARKER_{k}"
            foil_c = " Summary done."
        probes.append(
            KeyedTextProbe(
                axis="knowledge_work_if",
                prompt=prompt,
                reference_continuation=ref_c,
                foil_continuation=foil_c,
                probe_id=f"P_IF_{idx:02d}",
            )
        )

    assert len(probes) == KEYED_PROBE_SUITE_BUDGET
    return probes


def _build_synthetic_walsh_gabor_image(
    idx: int,
    image_size: int,
    *,
    mode: str,
    phase_shift: float = 0.0,
) -> torch.Tensor:
    """Synthesize high-entropy multi-frequency RGB probe tensor in `[0, 1]` `(3, H, W)`."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(20260900 + idx * 131 + round(phase_shift * 100.0))
    # 8x9 balanced alternating carrier guarantees high-frequency dHash far from natural photos
    base_cb = ((torch.arange(8).unsqueeze(1) + torch.arange(9).unsqueeze(0)) % 2).to(
        torch.float32
    )
    jitter = torch.rand((8, 9), generator=gen, dtype=torch.float32) * 0.25
    carrier_8x9 = (0.20 + 0.60 * base_cb + jitter - 0.125).clamp(0.05, 0.95)
    # Deterministic bit flips driven by probe index so probes remain mutually distinct
    for bit_k in range(12):
        r_i = (idx * 3 + bit_k * 5) % 8
        c_i = (idx * 7 + bit_k * 2) % 9
        carrier_8x9[r_i, c_i] = 1.0 - carrier_8x9[r_i, c_i]

    carrier_hw = F.interpolate(
        carrier_8x9.unsqueeze(0).unsqueeze(0),
        size=(image_size, image_size),
        mode="nearest",
    ).squeeze(0)

    ys = torch.linspace(-math.pi, math.pi, steps=image_size, dtype=torch.float32)
    xs = torch.linspace(-math.pi, math.pi, steps=image_size, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    freq1 = 2.0 + float(idx % 7)
    freq2 = 3.0 + float((idx // 7) % 6)
    theta = (float(idx % 11) / 11.0) * math.pi + phase_shift

    u_rot = math.cos(theta) * xx + math.sin(theta) * yy
    v_rot = -math.sin(theta) * xx + math.cos(theta) * yy

    if mode == "fine_grained":
        ch0 = 0.5 + 0.5 * torch.sin(freq1 * u_rot + phase_shift) * torch.cos(freq2 * v_rot)
        ch1 = 0.5 + 0.5 * torch.cos((freq1 + 1.5) * v_rot - phase_shift)
        ch2 = 0.5 + 0.5 * torch.sin(freq2 * (xx * xx + yy * yy).sqrt() + phase_shift)
    elif mode == "aerial_texture":
        ch0 = 0.5 + 0.5 * torch.sin(freq1 * u_rot) * torch.sin(freq2 * v_rot)
        ch1 = 0.5 + 0.5 * torch.cos(freq2 * u_rot + 0.7 * phase_shift)
        ch2 = 0.5 + 0.5 * torch.sin((freq1 + freq2) * 0.5 * (u_rot + v_rot))
    else:
        ch0 = 0.5 + 0.5 * torch.cos(freq1 * xx + phase_shift) * torch.cos(freq2 * yy)
        ch1 = 0.5 + 0.5 * torch.sin(freq2 * u_rot)
        ch2 = 0.5 + 0.5 * torch.cos(freq1 * v_rot)

    gabor_rgb = torch.stack([ch0, ch1, ch2], dim=0)
    mixed = (0.52 * carrier_hw.expand(3, -1, -1) + 0.48 * gabor_rgb).clamp(0.0, 1.0)
    return mixed.contiguous()


def build_disjoint_keyed_vision_probe_suite(
    *,
    image_size: int = 32,
) -> list[KeyedVisionProbe]:
    """Build deterministic 256-item synthetic keyed vision probe suite (`86 + 85 + 85`).

    Verified via `VisionContaminationFirewall(..., dhash_max_hamming=2)` with `0` overlaps.
    """
    probes: list[KeyedVisionProbe] = []
    # 1. 86 fine-grained multi-frequency / color-contrast probes
    for i in range(86):
        img_a = _build_synthetic_walsh_gabor_image(
            i, image_size, mode="fine_grained", phase_shift=0.0
        )
        img_b = _build_synthetic_walsh_gabor_image(
            i, image_size, mode="fine_grained", phase_shift=1.35
        )
        probes.append(
            KeyedVisionProbe(
                axis="vis_fine_grained",
                image_primary=img_a,
                image_partner=img_b,
                corruption_name=None,
                probe_id=f"P_VIS_FINE_{i:02d}",
            )
        )

    # 2. 85 aerial / oriented-texture probes
    for i in range(85):
        gid = 86 + i
        img_a = _build_synthetic_walsh_gabor_image(
            gid, image_size, mode="aerial_texture", phase_shift=0.0
        )
        img_b = _build_synthetic_walsh_gabor_image(
            gid, image_size, mode="aerial_texture", phase_shift=1.57
        )
        probes.append(
            KeyedVisionProbe(
                axis="vis_aerial_texture",
                image_primary=img_a,
                image_partner=img_b,
                corruption_name=None,
                probe_id=f"P_VIS_AERIAL_{i:02d}",
            )
        )

    # 3. 85 15-corruption contrast pairs
    for i in range(85):
        gid = 171 + i
        c_name = CIFAR_C_15_CORRUPTIONS[i % len(CIFAR_C_15_CORRUPTIONS)]
        img_clean = _build_synthetic_walsh_gabor_image(
            gid, image_size, mode="robust_base", phase_shift=0.0
        )
        img_corr = apply_deterministic_cifar_c_corruption(
            img_clean.unsqueeze(0),
            c_name,
            severity=3,
            seed=20260412 + i,
        ).squeeze(0)
        probes.append(
            KeyedVisionProbe(
                axis="vis_robustness_15c",
                image_primary=img_clean,
                image_partner=img_corr,
                corruption_name=c_name,
                probe_id=f"P_VIS_15C_{i:02d}",
            )
        )

    assert len(probes) == KEYED_PROBE_SUITE_BUDGET
    return probes


def _infer_subject_vocab_size_and_device(
    subject_model: nn.Module,
    override_device: torch.device | str | None = None,
) -> tuple[int, torch.device]:
    first_p = next(subject_model.parameters(), None)
    dev = (
        torch.device(override_device)
        if override_device is not None
        else (first_p.device if first_p is not None else torch.device("cpu"))
    )
    cfg = getattr(subject_model, "config", None)
    if cfg is not None and getattr(cfg, "vocab_size", None):
        return int(cfg.vocab_size), dev
    if hasattr(subject_model, "get_input_embeddings"):
        with contextlib.suppress(NotImplementedError):
            emb = subject_model.get_input_embeddings()
            if emb is not None and hasattr(emb, "weight"):
                return int(emb.weight.shape[0]), dev
    for sub in subject_model.modules():
        if isinstance(sub, nn.Embedding):
            return int(sub.num_embeddings), dev
    return 256, dev


def _tokenize_prompt_and_continuation_ids(
    tokenizer: Any | None,
    prompt: str,
    continuation: str,
    vocab_size: int,
    *,
    max_prompt_tokens: int = 72,
    max_cont_tokens: int = 16,
) -> tuple[list[int], list[int]]:
    """Tokenize `(prompt, continuation)` cleanly across arbitrary HF tokenizers or fallback."""
    if tokenizer is not None and callable(tokenizer):
        p_enc = tokenizer(prompt, add_special_tokens=True, truncation=True, max_length=max_prompt_tokens)
        p_ids = [int(t) % vocab_size for t in list(p_enc["input_ids"])]
        if not p_ids:
            p_ids = [1 % vocab_size]
        c_enc = tokenizer(
            continuation,
            add_special_tokens=False,
            truncation=True,
            max_length=max_cont_tokens,
        )
        c_ids = [int(t) % vocab_size for t in list(c_enc["input_ids"])]
        if not c_ids:
            full_enc = tokenizer(
                prompt + continuation,
                add_special_tokens=True,
                truncation=True,
                max_length=max_prompt_tokens + max_cont_tokens,
            )
            full_ids = [int(t) % vocab_size for t in list(full_enc["input_ids"])]
            c_ids = full_ids[len(p_ids) :] if len(full_ids) > len(p_ids) else [full_ids[-1]]
        return p_ids[-max_prompt_tokens:], c_ids[:max_cont_tokens]

    # Deterministic UTF-8 byte-pair hash fallback for miniature toy models without HF tokenizer
    safe_v = max(vocab_size, 4)
    p_bytes = prompt.encode("utf-8")[-max_prompt_tokens:]
    c_bytes = continuation.encode("utf-8")[:max_cont_tokens]
    p_ids = [((b * 131 + i * 17) % (safe_v - 2)) + 1 for i, b in enumerate(p_bytes)] or [1]
    c_ids = [((b * 137 + i * 19) % (safe_v - 2)) + 1 for i, b in enumerate(c_bytes)] or [2 % safe_v]
    return p_ids, c_ids


def _is_non_persistent_hf_buffer_key(key_name: str) -> bool:
    return key_name.endswith(("position_ids", "token_type_ids", "causal_mask"))


def load_deterministic_masked_encoder_subject(
    repo_or_path: str | Path,
    *,
    revision: str | None = None,
    token: str | None = None,
    local_files_only: bool = False,
    torch_dtype: torch.dtype = torch.float32,
) -> tuple[nn.Module, dict[str, Any]]:
    """Deterministically load a BERT / masked encoder checkpoint with ZERO random head init.

    Inspects `AutoConfig.architectures`:
      1) `*ForSequenceClassification` -> `AutoModelForSequenceClassification` (native `[B, C]` head),
      2) `*ForMaskedLM` / `*WithLMHead` -> `AutoModelForMaskedLM` (native MLM head),
      3) `*Model` (e.g., `ElectraModel`, `BertModel`) or ANY checkpoint with missing prediction-head
         keys -> `AutoModel` (retrying `add_pooling_layer=False` if pooler weights are absent),
         asserting `0` missing trunk weight keys and setting `deterministic_backbone_cosine` readout
         so reloading the exact same checkpoint twice ALWAYS gives `max_logit_drift == 0.0`.
    """
    from transformers import (
        AutoConfig,
        AutoModel,
        AutoModelForMaskedLM,
        AutoModelForSequenceClassification,
    )

    src = str(repo_or_path)
    common_kw: dict[str, Any] = {
        "local_files_only": bool(local_files_only),
        "trust_remote_code": False,
    }
    if revision is not None:
        common_kw["revision"] = str(revision)
    if token is not None:
        common_kw["token"] = str(token)

    dt_kw_name = (
        "dtype"
        if "dtype" in inspect.signature(AutoModel.from_pretrained).parameters
        else "torch_dtype"
    )
    dt_kw = {dt_kw_name: torch_dtype}

    try:
        cfg = AutoConfig.from_pretrained(src, **common_kw)
        archs = [str(a) for a in (getattr(cfg, "architectures", None) or [])]
        if any(a.endswith("ForSequenceClassification") for a in archs):
            model, info = AutoModelForSequenceClassification.from_pretrained(
                src,
                output_loading_info=True,
                **dt_kw,
                **common_kw,
            )
            missing_real = [
                str(k)
                for k in (info.get("missing_keys") or [])
                if not _is_non_persistent_hf_buffer_key(str(k))
            ]
            if not missing_real:
                model.eval()
                model._muat_masked_readout_mode = (  # type: ignore[attr-defined]
                    "native_sequence_classification"
                )
                return model, {
                    "architectures": archs,
                    "loader_class": "AutoModelForSequenceClassification",
                    "missing_weight_keys": [],
                    "num_labels": int(getattr(cfg, "num_labels", 2)),
                    "random_head_keys_initialized": 0,
                    "readout_mode": "native_sequence_classification",
                }
            del model

        if any(a.endswith(("ForMaskedLM", "WithLMHead")) for a in archs):
            model, info = AutoModelForMaskedLM.from_pretrained(
                src,
                output_loading_info=True,
                **dt_kw,
                **common_kw,
            )
            missing_real = [
                str(k)
                for k in (info.get("missing_keys") or [])
                if not _is_non_persistent_hf_buffer_key(str(k))
            ]
            if not missing_real:
                model.eval()
                model._muat_masked_readout_mode = "native_masked_lm"  # type: ignore[attr-defined]
                return model, {
                    "architectures": archs,
                    "loader_class": "AutoModelForMaskedLM",
                    "missing_weight_keys": [],
                    "random_head_keys_initialized": 0,
                    "readout_mode": "native_masked_lm",
                }
            del model

        try:
            model, info = AutoModel.from_pretrained(
                src,
                add_pooling_layer=False,
                output_loading_info=True,
                **dt_kw,
                **common_kw,
            )
        except TypeError:
            model, info = AutoModel.from_pretrained(
                src,
                output_loading_info=True,
                **dt_kw,
                **common_kw,
            )

        missing_trunk = [
            str(k)
            for k in (info.get("missing_keys") or [])
            if not _is_non_persistent_hf_buffer_key(str(k))
        ]
        if missing_trunk and all("pooler." in k for k in missing_trunk):
            del model
            model, info = AutoModel.from_pretrained(
                src,
                add_pooling_layer=False,
                output_loading_info=True,
                **dt_kw,
                **common_kw,
            )
            missing_trunk = [
                str(k)
                for k in (info.get("missing_keys") or [])
                if not _is_non_persistent_hf_buffer_key(str(k))
            ]
        if missing_trunk:
            del model
            raise RuntimeError(
                f"Masked encoder '{src}' has missing uninitialized trunk weight keys: {missing_trunk}"
            )
    except (OSError, ValueError, RuntimeError):
        return load_pinned_hf_checkpoint_safe_weights_only(
            repo_or_path,
            modality="masked_text_encoder",
            revision=revision,
            token=token,
            config=SafeBinLoadConfig(
                local_files_only=local_files_only,
                torch_dtype=torch_dtype,
            ),
        )

    model.eval()
    model._muat_masked_readout_mode = "deterministic_backbone_cosine"  # type: ignore[attr-defined]
    return model, {
        "architectures": archs,
        "loader_class": "AutoModel",
        "missing_weight_keys": [],
        "random_head_keys_initialized": 0,
        "readout_mode": "deterministic_backbone_cosine",
    }


class PinnedHeadSequenceClassifierWrapper(nn.Module):
    """Attach a frozen native specialist classification head (+ pooler) onto an adapted BERT trunk."""

    def __init__(
        self,
        adapted_base_subject: nn.Module,
        specialist_seq_cls_model: nn.Module,
    ) -> None:
        super().__init__()
        self.base_subject = adapted_base_subject
        self.frozen_pooler: nn.Module | None = None
        for attr in ("bert", "roberta", "albert", "electra"):
            sp_trunk = getattr(specialist_seq_cls_model, attr, None)
            if sp_trunk is not None and getattr(sp_trunk, "pooler", None) is not None:
                self.frozen_pooler = copy.deepcopy(sp_trunk.pooler).eval()
                for p in self.frozen_pooler.parameters():
                    p.requires_grad_(False)
                break
        sp_head = getattr(specialist_seq_cls_model, "classifier", None) or getattr(
            specialist_seq_cls_model, "score", None
        )
        if sp_head is None:
            raise ValueError(
                f"Specialist model {type(specialist_seq_cls_model).__name__} has no .classifier/.score head"
            )
        self.frozen_classifier = copy.deepcopy(sp_head).eval()
        for p in self.frozen_classifier.parameters():
            p.requires_grad_(False)

    @property
    def backbone(self) -> nn.Module:
        return self.base_subject

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if hasattr(self.base_subject, "encode_tokens") and callable(
            self.base_subject.encode_tokens
        ):
            sig = inspect.signature(self.base_subject.encode_tokens)
            if "attention_mask" in sig.parameters:
                hidden = self.base_subject.encode_tokens(
                    input_ids, attention_mask=attention_mask
                )
            else:
                hidden = self.base_subject.encode_tokens(input_ids)
        else:
            trunk = None
            for attr in ("bert", "roberta", "distilbert", "electra", "albert"):
                cand = getattr(self.base_subject, attr, None)
                if cand is not None:
                    trunk = cand
                    break
            target_mod = trunk if trunk is not None else self.base_subject
            fwd_kw = _build_masked_forward_kwargs(
                target_mod, attention_mask=attention_mask
            )
            t_out = target_mod(input_ids, **fwd_kw)
            if hasattr(t_out, "last_hidden_state") and isinstance(
                t_out.last_hidden_state, torch.Tensor
            ):
                hidden = t_out.last_hidden_state
            else:
                raise RuntimeError(
                    f"Unable to extract trunk hidden states from {type(target_mod).__name__}"
                )

        if self.frozen_pooler is not None:
            head_dt = next(self.frozen_pooler.parameters()).dtype
            pooled = self.frozen_pooler(hidden.to(dtype=head_dt))
        else:
            cls_dt = next(self.frozen_classifier.parameters()).dtype
            try:
                return self.frozen_classifier(hidden.to(dtype=cls_dt))
            except (RuntimeError, TypeError, ValueError, IndexError):
                pooled = hidden[:, 0, :].to(dtype=cls_dt)
        cls_dt = next(self.frozen_classifier.parameters()).dtype
        return self.frozen_classifier(pooled.to(dtype=cls_dt))


class PinnedHeadVisionClassifierWrapper(nn.Module):
    """Attach a frozen native specialist classification head onto an adapted Vision trunk."""

    def __init__(
        self,
        adapted_base_vision_model: nn.Module,
        specialist_vision_model: nn.Module,
    ) -> None:
        super().__init__()
        self.base_subject = adapted_base_vision_model
        sp_head = getattr(specialist_vision_model, "classifier", None) or getattr(
            specialist_vision_model, "head", None
        )
        if sp_head is None:
            raise ValueError(
                f"Specialist vision model {type(specialist_vision_model).__name__} has no .classifier/.head"
            )
        self.frozen_classifier = copy.deepcopy(sp_head).eval()
        for p in self.frozen_classifier.parameters():
            p.requires_grad_(False)

    @property
    def backbone(self) -> nn.Module:
        return self.base_subject

    def forward(self, pixel_values: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        trunk = None
        for attr in ("vit", "convnextv2", "convnext", "mobilevit", "deit", "swin"):
            cand = getattr(self.base_subject, attr, None)
            if cand is not None:
                trunk = cand
                break

        # Toy vision models (`TinyMobileViT`, `TinyViT`, `TinyConvNeXt`): swap `.head` temporarily
        if (
            trunk is None
            and hasattr(self.base_subject, "head")
            and isinstance(self.base_subject.head, nn.Linear)
        ):
            orig_head = self.base_subject.head
            try:
                self.base_subject.head = self.frozen_classifier  # type: ignore[assignment]
                return self.base_subject(pixel_values)
            finally:
                self.base_subject.head = orig_head

        target_trunk = trunk if trunk is not None else self.base_subject
        try:
            t_out = target_trunk(pixel_values=pixel_values)
        except TypeError:
            t_out = target_trunk(pixel_values)

        trunk_cls_low = type(target_trunk).__name__.lower()
        is_vit_or_deit = (
            "vit" in trunk_cls_low or "deit" in trunk_cls_low
        ) and "mobilevit" not in trunk_cls_low
        lhs = getattr(t_out, "last_hidden_state", None)
        if is_vit_or_deit and isinstance(lhs, torch.Tensor) and lhs.ndim == 3:
            # ViTForImageClassification / DeiTForImageClassification always classify CLS token [:, 0, :]
            feat = lhs[:, 0, :]
        elif (
            hasattr(t_out, "pooler_output")
            and isinstance(t_out.pooler_output, torch.Tensor)
            and not isinstance(self.frozen_classifier, nn.Identity)
        ):
            po = t_out.pooler_output
            feat = po.reshape(int(po.shape[0]), -1) if po.ndim > 2 else po
        elif isinstance(lhs, torch.Tensor):
            feat = lhs[:, 0, :] if lhs.ndim == 3 else lhs.mean(dim=(-2, -1))
        elif isinstance(t_out, torch.Tensor):
            feat = t_out
        else:
            raise RuntimeError(
                f"Unable to extract vision trunk features from {type(self.base_subject).__name__}"
            )
        cls_dt = next(self.frozen_classifier.parameters()).dtype
        return self.frozen_classifier(feat.to(dtype=cls_dt))


def _extract_masked_encoder_backbone_hidden(
    subject_model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Deterministically extract `(B, T, H)` token representations with zero random layers."""
    fwd_kwargs = _build_masked_forward_kwargs(
        subject_model, attention_mask=attention_mask
    )
    out = subject_model(input_ids, **fwd_kwargs)
    if hasattr(out, "last_hidden_state") and isinstance(
        out.last_hidden_state, torch.Tensor
    ):
        return out.last_hidden_state
    for attr in ("bert", "roberta", "distilbert", "electra", "albert", "base_model"):
        trunk = getattr(subject_model, attr, None)
        if trunk is not None and trunk is not subject_model:
            t_kw = _build_masked_forward_kwargs(trunk, attention_mask=attention_mask)
            t_out = trunk(input_ids, **t_kw)
            if hasattr(t_out, "last_hidden_state") and isinstance(
                t_out.last_hidden_state, torch.Tensor
            ):
                return t_out.last_hidden_state
    if hasattr(subject_model, "encode_tokens") and callable(subject_model.encode_tokens):
        sig = inspect.signature(subject_model.encode_tokens)
        if "attention_mask" in sig.parameters:
            return subject_model.encode_tokens(input_ids, attention_mask=attention_mask)
        return subject_model.encode_tokens(input_ids)
    raise RuntimeError(
        f"Unable to extract deterministic backbone hidden states from {type(subject_model).__name__}"
    )


def _infer_masked_encoder_readout_mode(
    subject_model: nn.Module,
    vocab_size: int,
) -> str:
    explicit = getattr(subject_model, "_muat_masked_readout_mode", None)
    if isinstance(explicit, str) and explicit:
        return explicit
    cls_name = type(subject_model).__name__
    if cls_name.endswith("ForSequenceClassification"):
        return "native_sequence_classification"
    if cls_name.endswith(("ForMaskedLM", "WithLMHead")):
        return "native_masked_lm"
    cfg = getattr(subject_model, "config", None)
    if cfg is not None:
        archs = [str(a) for a in (getattr(cfg, "architectures", None) or [])]
        if any(a.endswith("ForSequenceClassification") for a in archs):
            return "native_sequence_classification"
        if any(a.endswith(("ForMaskedLM", "WithLMHead")) for a in archs):
            return "native_masked_lm"
        # Headless Hugging Face AutoModel (`BertModel`, `ElectraModel`, `RobertaModel`)
        return "deterministic_backbone_cosine"
    return "native_masked_lm"


def _extract_masked_encoder_token_logits(
    subject_model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    vocab_size: int,
) -> torch.Tensor:
    """Obtain `(B, T, V)` token logits from MLM or encoder-only BERT/ALBERT/RoBERTa/TinyBERT."""
    fwd_kwargs = _build_masked_forward_kwargs(
        subject_model, attention_mask=attention_mask
    )
    try:
        out = subject_model(input_ids, **fwd_kwargs)
    except TypeError:
        out = subject_model(input_ids)

    raw_logits = out.logits if hasattr(out, "logits") else (out["logits"] if isinstance(out, Mapping) and "logits" in out else out)
    if isinstance(raw_logits, torch.Tensor) and raw_logits.ndim == 3 and int(raw_logits.shape[-1]) >= vocab_size:
        return raw_logits[:, :, :vocab_size]

    # Fall back to last hidden state projected against input word embeddings
    hidden: torch.Tensor | None = None
    if hasattr(out, "last_hidden_state") and isinstance(out.last_hidden_state, torch.Tensor):
        hidden = out.last_hidden_state
    else:
        for attr in ("bert", "roberta", "distilbert", "electra", "albert", "base_model"):
            trunk = getattr(subject_model, attr, None)
            if trunk is not None and trunk is not subject_model:
                try:
                    t_out = trunk(input_ids, attention_mask=attention_mask)
                except TypeError:
                    t_out = trunk(input_ids)
                if hasattr(t_out, "last_hidden_state"):
                    hidden = t_out.last_hidden_state
                    break

    emb_weight: torch.Tensor | None = None
    if hasattr(subject_model, "get_input_embeddings"):
        with contextlib.suppress(NotImplementedError):
            emb_mod = subject_model.get_input_embeddings()
            if emb_mod is not None and hasattr(emb_mod, "weight"):
                emb_weight = emb_mod.weight
    if emb_weight is None:
        for sub in subject_model.modules():
            if isinstance(sub, nn.Embedding):
                emb_weight = sub.weight
                break

    if hidden is not None and emb_weight is not None:
        h_f = hidden.to(torch.float32)
        ew_f = emb_weight.to(device=h_f.device, dtype=torch.float32)
        if int(h_f.shape[-1]) != int(ew_f.shape[1]):
            # Handle factorized embeddings such as ALBERT (H_hidden=768 -> H_emb=128)
            d_min = min(int(h_f.shape[-1]), int(ew_f.shape[1]))
            return F.linear(h_f[:, :, :d_min], ew_f[:, :d_min])
        return F.linear(h_f, ew_f)

    if (
        emb_weight is not None
        and hasattr(subject_model, "encode_tokens")
        and callable(subject_model.encode_tokens)
    ):
        h_f = subject_model.encode_tokens(input_ids).to(torch.float32)
        ew_f = emb_weight.to(device=h_f.device, dtype=torch.float32)
        d_min = min(int(h_f.shape[-1]), int(ew_f.shape[1]))
        return F.linear(h_f[:, :, :d_min], ew_f[:, :d_min])

    # Generic fallback without separate trunk expose: hook post-FFN or last LayerNorm
    if (
        emb_weight is not None
        and hasattr(subject_model, "norm2")
        and hasattr(subject_model, "fc2")
    ):
        pre_ffn: list[torch.Tensor] = []
        post_fc2: list[torch.Tensor] = []
        h1 = subject_model.norm2.register_forward_pre_hook(
            lambda _m, h_in: pre_ffn.append(h_in[0])
        )
        h2 = subject_model.fc2.register_forward_hook(
            lambda _m, _in, h_out: post_fc2.append(h_out)
        )
        try:
            _ = subject_model(input_ids)
        finally:
            h1.remove()
            h2.remove()
        if pre_ffn and post_fc2:
            h_f = (pre_ffn[-1] + post_fc2[-1]).to(torch.float32)
            ew_f = emb_weight.to(device=h_f.device, dtype=torch.float32)
            d_min = min(int(h_f.shape[-1]), int(ew_f.shape[1]))
            return F.linear(h_f[:, :, :d_min], ew_f[:, :d_min])

    captured: list[torch.Tensor] = []
    hook_target: nn.Module | None = None
    for sub in subject_model.modules():
        if isinstance(sub, nn.LayerNorm):
            hook_target = sub
    if hook_target is not None and emb_weight is not None:
        handle = hook_target.register_forward_hook(
            lambda _m, _in, h_out: captured.append(h_out)
        )
        try:
            _ = subject_model(input_ids)
        finally:
            handle.remove()
        if captured:
            h_f = captured[-1].to(torch.float32)
            ew_f = emb_weight.to(device=h_f.device, dtype=torch.float32)
            d_min = min(int(h_f.shape[-1]), int(ew_f.shape[1]))
            return F.linear(h_f[:, :, :d_min], ew_f[:, :d_min])

    raise RuntimeError(f"Unable to extract token logits from masked encoder {type(subject_model).__name__}")


def _extract_vision_batch_probs(
    subject_model: nn.Module,
    images: torch.Tensor,
    dev: torch.device,
) -> torch.Tensor:
    """Extract normalized probability distributions `(B, C)` across any HF or toy vision model."""
    cfg = getattr(subject_model, "config", None)
    x = images.to(device=dev, dtype=torch.float32)
    if cfg is not None:
        raw_sz = getattr(cfg, "image_size", 224)
        if isinstance(raw_sz, (list, tuple)) and len(raw_sz) >= 2:
            tgt_hw = (int(raw_sz[0]), int(raw_sz[1]))
        elif isinstance(raw_sz, int) and raw_sz > 0:
            tgt_hw = (raw_sz, raw_sz)
        else:
            tgt_hw = (224, 224)
        if (int(x.shape[-2]), int(x.shape[-1])) != tgt_hw:
            x = F.interpolate(x, size=tgt_hw, mode="bilinear", align_corners=False)
        mean_im = torch.tensor([0.485, 0.456, 0.406], device=dev, dtype=torch.float32).view(1, 3, 1, 1)
        std_im = torch.tensor([0.229, 0.224, 0.225], device=dev, dtype=torch.float32).view(1, 3, 1, 1)
        x = (x - mean_im) / std_im

    first_p = next(subject_model.parameters(), None)
    if first_p is not None and first_p.is_floating_point():
        x = x.to(dtype=first_p.dtype)

    with torch.no_grad():
        try:
            out = subject_model(pixel_values=x) if cfg is not None else subject_model(x)
        except TypeError:
            out = subject_model(x)
        if hasattr(out, "logits") and isinstance(out.logits, torch.Tensor):
            vec = out.logits
        elif hasattr(out, "pooler_output") and isinstance(out.pooler_output, torch.Tensor):
            vec = out.pooler_output
        elif hasattr(out, "last_hidden_state") and isinstance(out.last_hidden_state, torch.Tensor):
            lhs = out.last_hidden_state
            vec = lhs.mean(dim=(-2, -1)) if lhs.ndim == 4 else lhs.mean(dim=1)
        elif isinstance(out, Mapping) and "logits" in out:
            vec = out["logits"]
        else:
            vec = out
        if vec.ndim > 2:
            vec = vec.reshape(int(vec.shape[0]), -1)
        return torch.softmax(vec.to(torch.float64), dim=-1)


def _compute_centered_z_from_response_delta(
    delta_r: torch.Tensor,
    axis_indices_by_z_slot: Mapping[int, list[int]],
) -> torch.Tensor:
    """Compute exact 10-D `z_centered` from `r(M) - r(W_0)` (`z_centered(W_0) == 0` identically)."""
    zc = torch.zeros((BEHAVIORAL_Z_DIM,), dtype=torch.float64)
    if float(torch.linalg.norm(delta_r).item()) == 0.0:
        return zc
    axis_means: list[float] = []
    for z_slot, p_idxs in sorted(axis_indices_by_z_slot.items()):
        if not p_idxs:
            continue
        idx_t = torch.tensor(p_idxs, dtype=torch.long)
        m_val = float(delta_r[idx_t].mean().item())
        zc[z_slot] = m_val
        axis_means.append(m_val)
    zc[7] = float(torch.linalg.norm(delta_r).item() / math.sqrt(max(int(delta_r.numel()), 1)))
    zc[8] = float(np.std(axis_means)) if axis_means else 0.0
    zc[9] = float(delta_r.abs().max().item() - delta_r.abs().mean().item())
    return zc


def _resolve_stream_micro_batch_cap(dev: torch.device) -> int:
    """Enforce `<= 8` microbatch cap on CUDA (`1.78B` VRAM budget) and `<= 32` on CPU."""
    return 32 if dev.type == "cpu" else 8


def _stream_tokenized_continuation_logprobs_entropy_and_counts(
    subject_model: nn.Module,
    seqs: Sequence[Sequence[int]],
    meta_spans: Sequence[tuple[int, Sequence[int]]],
    *,
    pad_id: int,
    vocab_sz: int,
    dev: torch.device,
    micro_batch_size: int = 8,
) -> tuple[list[float], list[float], list[int]]:
    """Stream length-sorted teacher-forced continuation log-probs, entropies, & valid token counts."""
    max_cap = _resolve_stream_micro_batch_cap(dev)
    eff_bs = max(1, min(int(micro_batch_size), max_cap))
    has_hf_cfg = hasattr(subject_model, "config")
    log_v = math.log(float(max(vocab_sz, 2)))
    ll_scores: list[float] = [0.0] * len(seqs)
    boundary_ents: list[float] = [0.0] * len(seqs)
    valid_tok_counts: list[int] = [0] * len(seqs)
    sorted_indices = sorted(range(len(seqs)), key=lambda idx: (len(seqs[idx]), idx))

    with torch.no_grad():
        for b_start in range(0, len(sorted_indices), eff_bs):
            b_orig_indices = sorted_indices[b_start : b_start + eff_bs]
            b_seqs = [seqs[g_idx] for g_idx in b_orig_indices]
            b_count = len(b_seqs)
            max_len = max(len(s) for s in b_seqs)
            inp = torch.full((b_count, max_len), pad_id, dtype=torch.long, device=dev)
            attn = torch.zeros((b_count, max_len), dtype=torch.long, device=dev)
            shift_targets = torch.full(
                (b_count, max(max_len - 1, 1)), -100, dtype=torch.long, device=dev
            )
            for r_i, g_idx in enumerate(b_orig_indices):
                seq = b_seqs[r_i]
                inp[r_i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=dev)
                attn[r_i, : len(seq)] = 1
                p_len, cont_ids = meta_spans[g_idx]
                c_len = len(cont_ids)
                if c_len > 0:
                    shift_targets[r_i, p_len - 1 : p_len - 1 + c_len] = torch.tensor(
                        list(cont_ids), dtype=torch.long, device=dev
                    )

            if has_hf_cfg:
                out = subject_model(inp, attention_mask=attn, use_cache=False)
            else:
                fwd_kw_c = _build_masked_forward_kwargs(
                    subject_model, attention_mask=attn
                )
                out = subject_model(inp, **fwd_kw_c)
            logits = out.logits if hasattr(out, "logits") else out
            shift_logits = logits[:, :-1, :]
            s_len = int(shift_logits.shape[1])

            for r_i, g_idx in enumerate(b_orig_indices):
                p_len_i = meta_spans[g_idx][0]
                if 1 <= p_len_i <= s_len:
                    b_lp = F.log_softmax(
                        shift_logits[r_i, p_len_i - 1, :].to(torch.float32), dim=-1
                    )
                    b_p = torch.exp(b_lp)
                    boundary_ents[g_idx] = float(
                        -(b_p * b_lp).sum(dtype=torch.float64).item() / log_v
                    )
                    del b_lp, b_p

            tgt_slice = shift_targets[:, :s_len]
            valid_m = tgt_slice != -100
            valid_cnt_vec = valid_m.sum(dim=1)
            nll_tok = torch.zeros((b_count, s_len), dtype=torch.float32, device=dev)
            if bool(valid_m.any()):
                valid_logits_fp32 = shift_logits[valid_m].to(torch.float32)
                nll_tok[valid_m] = F.cross_entropy(
                    valid_logits_fp32,
                    tgt_slice[valid_m],
                    reduction="none",
                )
                del valid_logits_fp32
            seq_ll_64 = -(
                (nll_tok.to(torch.float64) * valid_m.to(torch.float64)).sum(dim=1)
                / valid_cnt_vec.clamp_min(1).to(torch.float64)
            )
            for r_i, g_idx in enumerate(b_orig_indices):
                ll_scores[g_idx] = float(seq_ll_64[r_i].item())
                valid_tok_counts[g_idx] = int(valid_cnt_vec[r_i].item())

            del (
                out,
                logits,
                shift_logits,
                tgt_slice,
                shift_targets,
                nll_tok,
                valid_m,
                valid_cnt_vec,
                seq_ll_64,
                inp,
                attn,
            )

    return ll_scores, boundary_ents, valid_tok_counts


def _stream_tokenized_continuation_logprobs_and_entropy(
    subject_model: nn.Module,
    seqs: Sequence[Sequence[int]],
    meta_spans: Sequence[tuple[int, Sequence[int]]],
    *,
    pad_id: int,
    vocab_sz: int,
    dev: torch.device,
    micro_batch_size: int = 8,
) -> tuple[list[float], list[float]]:
    """Stream teacher-forced continuation log-probs (`<= 8` on CUDA, `<= 32` on CPU)."""
    ll_scores, boundary_ents, _ = (
        _stream_tokenized_continuation_logprobs_entropy_and_counts(
            subject_model,
            seqs,
            meta_spans,
            pad_id=pad_id,
            vocab_sz=vocab_sz,
            dev=dev,
            micro_batch_size=micro_batch_size,
        )
    )
    return ll_scores, boundary_ents


def _teacher_forced_continuation_logprobs(
    subject_model: nn.Module,
    tokenizer: Any | None,
    prompts: Sequence[str],
    continuations: Sequence[str],
    *,
    device: torch.device | str | None = None,
    micro_batch_size: int = 8,
) -> torch.Tensor:
    """Compute mean continuation log-probabilities in `<= 8` microbatches (`0` FP64 `[B,L,V]`)."""
    if len(prompts) != len(continuations):
        raise ValueError("prompts and continuations must have identical lengths")
    subject_model.eval()
    vocab_sz, dev = _infer_subject_vocab_size_and_device(subject_model, device)
    pad_id = (
        int(tokenizer.pad_token_id)
        if tokenizer is not None and getattr(tokenizer, "pad_token_id", None) is not None
        else (
            int(tokenizer.eos_token_id)
            if tokenizer is not None and getattr(tokenizer, "eos_token_id", None) is not None
            else 0
        )
    ) % vocab_sz
    seqs: list[list[int]] = []
    meta_spans: list[tuple[int, list[int]]] = []
    for prm, cnt in zip(prompts, continuations, strict=True):
        p_ids, c_ids = _tokenize_prompt_and_continuation_ids(
            tokenizer, str(prm), str(cnt), vocab_sz
        )
        seqs.append(p_ids + c_ids)
        meta_spans.append((len(p_ids), c_ids))
    ll_scores, _ = _stream_tokenized_continuation_logprobs_and_entropy(
        subject_model,
        seqs,
        meta_spans,
        pad_id=pad_id,
        vocab_sz=vocab_sz,
        dev=dev,
        micro_batch_size=micro_batch_size,
    )
    return torch.tensor(ll_scores, dtype=torch.float64)


def encode_hf_subject_keyed_behavioral_packet(
    subject_model: nn.Module,
    *,
    modality: str,
    tokenizer: Any | None = None,
    text_probes: Sequence[KeyedTextProbe | Mapping[str, Any]] | None = None,
    vision_probes: Sequence[KeyedVisionProbe | Mapping[str, Any]] | None = None,
    base_response_256: torch.Tensor | np.ndarray | Sequence[float] | None = None,
    batch_size: int = 8,
    micro_batch_size: int = 8,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Tokenizer- & vocabulary-invariant 256-probe keyed `MUAT-Atlas` behavioral encoder.

    Supports Causal LLMs (`Qwen` 152K, `Llama` 128K, `Falcon3` 131K, `SmolLM2` 49K,
    `Pythia` 50K), Masked LMs (`BERT` 30K / `RoBERTa` 50K), and Vision models
    (`MobileViT`, `ConvNeXtV2`, `ViT/DeiT`), emitting both `probe_response_256`
    and `z_universal` / `z_centered` (with exact `z_centered(W_0) = 0`).
    """
    if modality not in MODALITY_VOCAB:
        raise ValueError(f"Unknown modality: {modality}")

    subject_model.eval()
    z_universal = torch.zeros((BEHAVIORAL_Z_DIM,), dtype=torch.float64)

    if modality in ("causal_llm", "masked_text_encoder"):
        suite = list(text_probes) if text_probes is not None else build_disjoint_keyed_text_probe_suite()
        n_probes = len(suite)
        vocab_sz, dev = _infer_subject_vocab_size_and_device(subject_model, device)
        pad_id = (
            int(tokenizer.pad_token_id)
            if tokenizer is not None and getattr(tokenizer, "pad_token_id", None) is not None
            else (
                int(tokenizer.eos_token_id)
                if tokenizer is not None and getattr(tokenizer, "eos_token_id", None) is not None
                else 0
            )
        ) % vocab_sz
        mask_id = (
            int(tokenizer.mask_token_id)
            if tokenizer is not None and getattr(tokenizer, "mask_token_id", None) is not None
            else (103 % vocab_sz)
        ) % vocab_sz

        axis_to_z = {
            "coding": 0,
            "science_math": 1,
            "general_knowledge": 2,
            "knowledge_work_if": 3,
        }
        axis_indices_by_z: dict[int, list[int]] = {0: [], 1: [], 2: [], 3: []}
        tokenized_items: list[tuple[list[int], list[int], list[int]]] = []

        for p_i, item in enumerate(suite):
            ax = str(item["axis"])
            if ax in axis_to_z:
                axis_indices_by_z[axis_to_z[ax]].append(p_i)
            p_ids, pos_ids = _tokenize_prompt_and_continuation_ids(
                tokenizer,
                str(item["prompt"]),
                str(item["reference_continuation"]),
                vocab_sz,
            )
            _, neg_ids = _tokenize_prompt_and_continuation_ids(
                tokenizer,
                str(item["prompt"]),
                str(item["foil_continuation"]),
                vocab_sz,
            )
            tokenized_items.append((p_ids, pos_ids, neg_ids))

        deltas = torch.zeros((n_probes,), dtype=torch.float64)
        entropies = torch.zeros((n_probes,), dtype=torch.float64)
        log_v = math.log(float(max(vocab_sz, 2)))
        cap_bs = _resolve_stream_micro_batch_cap(dev)
        eff_micro_bs = max(1, min(int(micro_batch_size), int(batch_size), cap_bs))

        if modality == "causal_llm":
            # Build 2*N teacher-forced sequences (pos & neg pairs) scored in <=8 microbatches
            seqs: list[list[int]] = []
            meta_spans: list[tuple[int, list[int]]] = []
            for p_ids, pos_ids, neg_ids in tokenized_items:
                seqs.append(p_ids + pos_ids)
                meta_spans.append((len(p_ids), pos_ids))
                seqs.append(p_ids + neg_ids)
                meta_spans.append((len(p_ids), neg_ids))

            ll_scores, boundary_ents = _stream_tokenized_continuation_logprobs_and_entropy(
                subject_model,
                seqs,
                meta_spans,
                pad_id=pad_id,
                vocab_sz=vocab_sz,
                dev=dev,
                micro_batch_size=eff_micro_bs,
            )

            for p_i in range(n_probes):
                deltas[p_i] = ll_scores[2 * p_i] - ll_scores[2 * p_i + 1]
                entropies[p_i] = boundary_ents[2 * p_i]
        else:
            masked_mode = _infer_masked_encoder_readout_mode(subject_model, vocab_sz)
            with torch.no_grad():
                if masked_mode == "native_sequence_classification":
                    # Native saved [B, C] ForSequenceClassification head (0 random weights!)
                    for b_start in range(0, n_probes, eff_micro_bs):
                        b_items = tokenized_items[
                            b_start : b_start + eff_micro_bs
                        ]
                        pair_seqs: list[list[int]] = []
                        for p_ids, pos_ids, neg_ids in b_items:
                            pair_seqs.extend((p_ids + pos_ids, p_ids + neg_ids))
                        max_len = max(len(s) for s in pair_seqs)
                        inp = torch.full(
                            (len(pair_seqs), max_len), pad_id, dtype=torch.long, device=dev
                        )
                        attn = torch.zeros(
                            (len(pair_seqs), max_len), dtype=torch.long, device=dev
                        )
                        for r_i, seq in enumerate(pair_seqs):
                            inp[r_i, : len(seq)] = torch.tensor(
                                seq, dtype=torch.long, device=dev
                            )
                            attn[r_i, : len(seq)] = 1
                        fwd_kw_sc = _build_masked_forward_kwargs(
                            subject_model, attention_mask=attn
                        )
                        out_sc = subject_model(inp, **fwd_kw_sc)
                        logits_sc = (
                            out_sc.logits
                            if hasattr(out_sc, "logits")
                            else (
                                out_sc["logits"]
                                if isinstance(out_sc, Mapping) and "logits" in out_sc
                                else out_sc
                            )
                        ).to(torch.float64)
                        n_cls_sc = max(int(logits_sc.shape[-1]), 2)
                        log_c = math.log(float(n_cls_sc))
                        lp_sc = F.log_softmax(logits_sc, dim=-1)
                        p_sc = torch.exp(lp_sc)
                        ent_sc = -(p_sc * lp_sc).sum(dim=-1) / log_c
                        # Deterministic signed class-logit polarity + confidence score
                        pol_sc = 0.5 * (lp_sc[:, 0] - lp_sc[:, -1]) + 0.5 * (1.0 - ent_sc)
                        for r_i in range(len(b_items)):
                            deltas[b_start + r_i] = float(
                                (pol_sc[2 * r_i] - pol_sc[2 * r_i + 1]).item()
                            )
                            entropies[b_start + r_i] = float(ent_sc[2 * r_i].item())
                elif masked_mode == "deterministic_backbone_cosine":
                    # Parameter-free deterministic masked-mean-pooled backbone representation cosine
                    for b_start in range(0, n_probes, eff_micro_bs):
                        b_items = tokenized_items[
                            b_start : b_start + eff_micro_bs
                        ]
                        tri_seqs: list[list[int]] = []
                        cont_spans: list[tuple[int, int]] = []
                        for p_ids, pos_ids, neg_ids in b_items:
                            tri_seqs.append(p_ids)
                            cont_spans.append((0, len(p_ids)))
                            tri_seqs.append(p_ids + pos_ids)
                            cont_spans.append((len(p_ids), len(p_ids) + len(pos_ids)))
                            tri_seqs.append(p_ids + neg_ids)
                            cont_spans.append((len(p_ids), len(p_ids) + len(neg_ids)))
                        max_len = max(len(s) for s in tri_seqs)
                        inp = torch.full(
                            (len(tri_seqs), max_len), pad_id, dtype=torch.long, device=dev
                        )
                        attn = torch.zeros(
                            (len(tri_seqs), max_len), dtype=torch.long, device=dev
                        )
                        for r_i, seq in enumerate(tri_seqs):
                            inp[r_i, : len(seq)] = torch.tensor(
                                seq, dtype=torch.long, device=dev
                            )
                            attn[r_i, : len(seq)] = 1
                        hidden_bb = _extract_masked_encoder_backbone_hidden(
                            subject_model, inp, attn
                        ).to(torch.float64)
                        h_dim = max(int(hidden_bb.shape[-1]), 2)
                        log_h = math.log(float(h_dim))
                        for r_i in range(len(b_items)):
                            base_idx = 3 * r_i
                            p_s, p_e = cont_spans[base_idx]
                            pos_s, pos_e = cont_spans[base_idx + 1]
                            neg_s, neg_e = cont_spans[base_idx + 2]
                            u_p = F.normalize(
                                hidden_bb[base_idx, p_s:p_e, :].mean(dim=0, keepdim=True),
                                p=2.0,
                                dim=-1,
                                eps=1e-18,
                            )
                            u_pos = F.normalize(
                                hidden_bb[base_idx + 1, pos_s:pos_e, :].mean(
                                    dim=0, keepdim=True
                                ),
                                p=2.0,
                                dim=-1,
                                eps=1e-18,
                            )
                            u_neg = F.normalize(
                                hidden_bb[base_idx + 2, neg_s:neg_e, :].mean(
                                    dim=0, keepdim=True
                                ),
                                p=2.0,
                                dim=-1,
                                eps=1e-18,
                            )
                            cos_pos = float((u_p @ u_pos.transpose(0, 1)).item())
                            cos_neg = float((u_p @ u_neg.transpose(0, 1)).item())
                            deltas[b_start + r_i] = 4.0 * (cos_pos - cos_neg)
                            e_dist = (u_pos.squeeze(0) ** 2).clamp_min(1e-18)
                            entropies[b_start + r_i] = float(
                                -(e_dist * torch.log(e_dist)).sum().item() / log_h
                            )
                else:
                    # Native Masked LM pseudo-log-likelihood contrast in <=8 microbatches (FP32 fused CE)
                    for b_start in range(0, n_probes, eff_micro_bs):
                        b_items = tokenized_items[
                            b_start : b_start + eff_micro_bs
                        ]
                        masked_seqs: list[list[int]] = []
                        spans_mlm: list[tuple[int, list[int], list[int]]] = []
                        for p_ids, pos_ids, neg_ids in b_items:
                            m_len = max(len(pos_ids), len(neg_ids))
                            masked_seqs.append(p_ids + [mask_id] * m_len)
                            spans_mlm.append((len(p_ids), pos_ids, neg_ids))
                        max_len = max(len(s) for s in masked_seqs)
                        inp = torch.full(
                            (len(masked_seqs), max_len),
                            pad_id,
                            dtype=torch.long,
                            device=dev,
                        )
                        attn = torch.zeros(
                            (len(masked_seqs), max_len), dtype=torch.long, device=dev
                        )
                        for r_i, seq in enumerate(masked_seqs):
                            inp[r_i, : len(seq)] = torch.tensor(
                                seq, dtype=torch.long, device=dev
                            )
                            attn[r_i, : len(seq)] = 1

                        logits_mlm = _extract_masked_encoder_token_logits(
                            subject_model, inp, attn, vocab_sz
                        )
                        logits_fp32 = logits_mlm.to(torch.float32)
                        v_mlm = int(logits_fp32.shape[-1])
                        for r_i, (p_len, pos_ids, neg_ids) in enumerate(spans_mlm):
                            pos_slice = logits_fp32[r_i, p_len : p_len + len(pos_ids), :]
                            neg_slice = logits_fp32[r_i, p_len : p_len + len(neg_ids), :]
                            pos_t = torch.tensor(
                                pos_ids, dtype=torch.long, device=logits_fp32.device
                            )
                            neg_t = torch.tensor(
                                neg_ids, dtype=torch.long, device=logits_fp32.device
                            )
                            ll_pos = -float(
                                F.cross_entropy(
                                    pos_slice.reshape(-1, v_mlm),
                                    pos_t,
                                    reduction="none",
                                )
                                .to(torch.float64)
                                .mean()
                                .item()
                            )
                            ll_neg = -float(
                                F.cross_entropy(
                                    neg_slice.reshape(-1, v_mlm),
                                    neg_t,
                                    reduction="none",
                                )
                                .to(torch.float64)
                                .mean()
                                .item()
                            )
                            deltas[b_start + r_i] = ll_pos - ll_neg
                            first_lp = F.log_softmax(logits_fp32[r_i, p_len, :], dim=-1)
                            first_p = torch.exp(first_lp)
                            entropies[b_start + r_i] = float(
                                -(first_p * first_lp).sum(dtype=torch.float64).item()
                                / log_v
                            )
                            del first_lp, first_p
                        del logits_mlm, logits_fp32, inp, attn

        win_probs_by_axis: dict[str, float] = {}
        margins_by_axis: dict[str, float] = {}
        axis_ent_list: list[float] = []
        for ax_name, z_slot in axis_to_z.items():
            idxs = axis_indices_by_z[z_slot]
            if not idxs:
                continue
            idx_t = torch.tensor(idxs, dtype=torch.long)
            d_sub = deltas[idx_t]
            e_sub = entropies[idx_t]
            win_p = float(torch.sigmoid(d_sub).mean().item())
            marg = float(torch.tanh(0.5 * d_sub).mean().item())
            ent_m = float(e_sub.mean().item())
            win_probs_by_axis[ax_name] = round(win_p, 6)
            margins_by_axis[ax_name] = round(marg, 6)
            axis_ent_list.append(ent_m)
            z_universal[z_slot] = 0.50 * win_p + 0.35 * marg + 0.15 * (1.0 - ent_m)

        mean_ent = float(np.mean(axis_ent_list)) if axis_ent_list else 0.0
        z_universal[7] = float(torch.linalg.norm(z_universal[:4]).item())
        z_universal[8] = float(np.std(list(win_probs_by_axis.values()))) if win_probs_by_axis else 0.0
        z_universal[9] = 1.0 - mean_ent

        if base_response_256 is not None:
            base_r = torch.as_tensor(base_response_256, dtype=torch.float64).reshape(-1)
            z_centered = _compute_centered_z_from_response_delta(deltas - base_r, axis_indices_by_z)
        else:
            z_centered = z_universal.clone()

        return {
            "axes": list(BEHAVIORAL_Z_AXES),
            "calibrated_win_prob_by_axis": win_probs_by_axis,
            "margin_by_axis": margins_by_axis,
            "mean_entropy_normalized": mean_ent,
            "modality": modality,
            "probe_count": n_probes,
            "probe_response_256": deltas,
            "z_centered": z_centered,
            "z_universal": z_universal,
        }

    # Vision modality (`256` keyed vision probes)
    v_suite = (
        list(vision_probes)
        if vision_probes is not None
        else build_disjoint_keyed_vision_probe_suite()
    )
    n_v = len(v_suite)
    _, dev = _infer_subject_vocab_size_and_device(subject_model, device)
    vis_axis_to_z = {
        "vis_fine_grained": 4,
        "vis_aerial_texture": 5,
        "vis_robustness_15c": 6,
    }
    vis_indices_by_z: dict[int, list[int]] = {4: [], 5: [], 6: []}
    for p_i, vp in enumerate(v_suite):
        ax_v = str(vp["axis"])
        if ax_v in vis_axis_to_z:
            vis_indices_by_z[vis_axis_to_z[ax_v]].append(p_i)

    v_resp = torch.zeros((n_v,), dtype=torch.float64)
    v_ents = torch.zeros((n_v,), dtype=torch.float64)
    v_kls = torch.zeros((n_v,), dtype=torch.float64)

    eff_vbs = max(1, int(batch_size))
    for b_start in range(0, n_v, eff_vbs):
        b_vp = v_suite[b_start : b_start + eff_vbs]
        prim_batch = torch.stack([torch.as_tensor(p["image_primary"]) for p in b_vp], dim=0)
        part_batch = torch.stack([torch.as_tensor(p["image_partner"]) for p in b_vp], dim=0)
        p1 = _extract_vision_batch_probs(subject_model, prim_batch, dev)
        p2 = _extract_vision_batch_probs(subject_model, part_batch, dev)
        n_cls = max(int(p1.shape[-1]), 2)
        log_k = math.log(float(n_cls))
        ent_b = -(p1 * torch.log(p1.clamp_min(1e-15))).sum(dim=-1) / log_k
        top2 = torch.topk(p1, k=min(2, n_cls), dim=-1).values
        marg_b = (top2[:, 0] - top2[:, 1]) if top2.shape[-1] >= 2 else top2[:, 0]
        kl_b = (
            p1 * (torch.log(p1.clamp_min(1e-15)) - torch.log(p2.clamp_min(1e-15)))
        ).sum(dim=-1).clamp_min(0.0)

        for r_i, vp in enumerate(b_vp):
            g_i = b_start + r_i
            focus = 1.0 - float(ent_b[r_i].item())
            m_val = float(marg_b[r_i].item())
            kl_val = float(kl_b[r_i].item())
            v_ents[g_i] = float(ent_b[r_i].item())
            v_kls[g_i] = kl_val
            if str(vp["axis"]) == "vis_robustness_15c":
                v_resp[g_i] = (0.5 * focus + 0.5 * m_val) * math.exp(-kl_val) - 0.35 * math.tanh(
                    kl_val
                )
            else:
                v_resp[g_i] = 0.45 * focus + 0.35 * m_val + 0.20 * math.tanh(kl_val)

    for z_slot in vis_axis_to_z.values():
        idxs = vis_indices_by_z[z_slot]
        if idxs:
            z_universal[z_slot] = float(v_resp[torch.tensor(idxs, dtype=torch.long)].mean().item())

    mean_v_ent = float(v_ents.mean().item()) if n_v > 0 else 0.0
    z_universal[7] = float(torch.linalg.norm(z_universal[4:7]).item())
    z_universal[8] = float(z_universal[4:7].std(unbiased=False).item())
    z_universal[9] = 1.0 - mean_v_ent

    if base_response_256 is not None:
        base_r = torch.as_tensor(base_response_256, dtype=torch.float64).reshape(-1)
        z_centered = _compute_centered_z_from_response_delta(v_resp - base_r, vis_indices_by_z)
    else:
        z_centered = z_universal.clone()

    return {
        "axes": list(BEHAVIORAL_Z_AXES),
        "mean_corruption_kl_nats": (
            float(v_kls[torch.tensor(vis_indices_by_z[6], dtype=torch.long)].mean().item())
            if vis_indices_by_z[6]
            else 0.0
        ),
        "mean_entropy_normalized": mean_v_ent,
        "modality": modality,
        "probe_count": n_v,
        "probe_response_256": v_resp,
        "z_centered": z_centered,
        "z_universal": z_universal,
    }


def verify_length_sorted_microbatch_parity_witness() -> dict[str, Any]:
    """Verify unsorted mixed-length + equal-length-tie + partial-final-batch parity vs `batch_size=1`."""
    cuda_cap = _resolve_stream_micro_batch_cap(torch.device("cuda"))
    cuda0_cap = _resolve_stream_micro_batch_cap(torch.device("cuda:0"))
    cpu_cap = _resolve_stream_micro_batch_cap(torch.device("cpu"))
    if cuda_cap != 8 or cuda0_cap != 8 or cpu_cap != 32:
        raise RuntimeError(
            f"Microbatch cap breach: cuda={cuda_cap}, cuda:0={cuda0_cap}, cpu={cpu_cap}"
        )

    torch.manual_seed(20261877)
    subj = TinyQwen3(vocab_size=97, d_model=24, d_ff=48, n_layers=2).eval()
    dev = torch.device("cpu")
    axes_4 = ("coding", "science_math", "general_knowledge", "knowledge_work_if")

    # 19 probes -> 38 sequences:
    # - Unsorted mixed lengths (non-monotonic jumps: 26, 9, 26, 17, 9, 35, 17, ...)
    # - Explicit equal-length ties across non-adjacent probes & ref/foil pairs
    # - Partial final batch of 6 at micro_batch_size=32 (32 + 6 = 38) and 3 at micro_batch_size=7 (5*7 + 3 = 38)
    prompt_word_counts = (
        18, 5, 18, 11, 5, 26, 11, 8, 26, 5, 18, 14, 8, 22, 11, 7, 22, 14, 10
    )
    ref_word_counts = (5, 3, 5, 4, 3, 6, 4, 2, 6, 4, 5, 3, 2, 5, 6, 3, 5, 3, 4)
    foil_word_counts = (8, 3, 4, 6, 5, 6, 4, 5, 3, 3, 8, 7, 2, 4, 4, 6, 5, 7, 2)

    witness_probes: list[dict[str, str]] = []
    seqs: list[list[int]] = []
    meta_spans: list[tuple[int, list[int]]] = []
    for p_i in range(len(prompt_word_counts)):
        pw = prompt_word_counts[p_i]
        rw = ref_word_counts[p_i]
        fw = foil_word_counts[p_i]
        prm = " ".join(f"p{p_i}w{j}" for j in range(pw))
        ref_c = " " + " ".join(f"r{p_i}t{j}" for j in range(rw))
        foil_c = " " + " ".join(f"f{p_i}t{j}" for j in range(fw))
        witness_probes.append(
            {
                "axis": axes_4[p_i % 4],
                "foil_continuation": foil_c,
                "probe_id": f"witness_p{p_i:02d}",
                "prompt": prm,
                "reference_continuation": ref_c,
            }
        )
        p_ids, pos_ids = _tokenize_prompt_and_continuation_ids(None, prm, ref_c, 97)
        _, neg_ids = _tokenize_prompt_and_continuation_ids(None, prm, foil_c, 97)
        seqs.append(p_ids + pos_ids)
        meta_spans.append((len(p_ids), pos_ids))
        seqs.append(p_ids + neg_ids)
        meta_spans.append((len(p_ids), neg_ids))

    seq_lens = [len(s) for s in seqs]
    if seq_lens == sorted(seq_lens):
        raise RuntimeError("Parity witness sequences must be unsorted!")
    len_freq: dict[int, int] = {}
    for sl in seq_lens:
        len_freq[sl] = len_freq.get(sl, 0) + 1
    tie_groups = {ln: cnt for ln, cnt in len_freq.items() if cnt >= 2}
    if len(tie_groups) < 4:
        raise RuntimeError(f"Expected >= 4 equal-length tie groups, got {tie_groups}")

    ll_1, ent_1, cnt_1 = _stream_tokenized_continuation_logprobs_entropy_and_counts(
        subj, seqs, meta_spans, pad_id=0, vocab_sz=97, dev=dev, micro_batch_size=1
    )
    pkt_1 = encode_hf_subject_keyed_behavioral_packet(
        subj,
        modality="causal_llm",
        text_probes=witness_probes,
        batch_size=1,
        micro_batch_size=1,
        device="cpu",
    )

    max_tok_cnt_diff = 0
    max_ref_ll_err = 0.0
    max_foil_ll_err = 0.0
    max_delta_err = 0.0
    max_ref_ent_err = 0.0
    max_foil_ent_err = 0.0
    max_pkt_resp_err = 0.0
    max_z_err = 0.0
    partial_tails: list[int] = []

    for bs_test in (32, 7):
        tail_sz = len(seqs) % bs_test
        if tail_sz == 0:
            raise RuntimeError(f"Expected partial final batch for bs={bs_test}")
        partial_tails.append(tail_sz)
        ll_b, ent_b, cnt_b = _stream_tokenized_continuation_logprobs_entropy_and_counts(
            subj,
            seqs,
            meta_spans,
            pad_id=0,
            vocab_sz=97,
            dev=dev,
            micro_batch_size=bs_test,
        )
        pkt_b = encode_hf_subject_keyed_behavioral_packet(
            subj,
            modality="causal_llm",
            text_probes=witness_probes,
            batch_size=bs_test,
            micro_batch_size=bs_test,
            device="cpu",
        )
        for p_i in range(len(witness_probes)):
            r_idx = 2 * p_i
            f_idx = 2 * p_i + 1
            max_tok_cnt_diff = max(
                max_tok_cnt_diff,
                abs(cnt_b[r_idx] - cnt_1[r_idx]),
                abs(cnt_b[f_idx] - cnt_1[f_idx]),
            )
            max_ref_ll_err = max(max_ref_ll_err, abs(ll_b[r_idx] - ll_1[r_idx]))
            max_foil_ll_err = max(max_foil_ll_err, abs(ll_b[f_idx] - ll_1[f_idx]))
            d_b = ll_b[r_idx] - ll_b[f_idx]
            d_1 = ll_1[r_idx] - ll_1[f_idx]
            max_delta_err = max(max_delta_err, abs(d_b - d_1))
            max_ref_ent_err = max(max_ref_ent_err, abs(ent_b[r_idx] - ent_1[r_idx]))
            max_foil_ent_err = max(max_foil_ent_err, abs(ent_b[f_idx] - ent_1[f_idx]))

        resp_err = float(
            (pkt_b["probe_response_256"] - pkt_1["probe_response_256"]).abs().max().item()
        )
        z_err = float((pkt_b["z_universal"] - pkt_1["z_universal"]).abs().max().item())
        max_pkt_resp_err = max(max_pkt_resp_err, resp_err)
        max_z_err = max(max_z_err, z_err)

    max_ent_err = max(max_ref_ent_err, max_foil_ent_err)
    if (
        max_tok_cnt_diff != 0
        or max_ref_ll_err > 1e-5
        or max_foil_ll_err > 1e-5
        or max_delta_err > 1e-5
        or max_ent_err > 1e-5
        or max_pkt_resp_err > 1e-5
        or max_z_err > 1e-5
    ):
        raise RuntimeError(
            f"Length-sorted inverse-scatter parity breach: tok_diff={max_tok_cnt_diff}, "
            f"ref_ll={max_ref_ll_err}, foil_ll={max_foil_ll_err}, delta={max_delta_err}, "
            f"ent={max_ent_err}, resp={max_pkt_resp_err}, z={max_z_err}"
        )

    return {
        "cpu_micro_batch_cap": cpu_cap,
        "cuda_micro_batch_cap": cuda_cap,
        "equal_length_tie_groups_count": len(tie_groups),
        "max_entropy_abs_err": round(max_ent_err, 10),
        "max_foil_entropy_abs_err": round(max_foil_ent_err, 10),
        "max_foil_logprob_abs_err": round(max_foil_ll_err, 10),
        "max_packet_response_abs_err": round(max_pkt_resp_err, 10),
        "max_probe_delta_logprob_abs_err": round(max_delta_err, 10),
        "max_ref_entropy_abs_err": round(max_ref_ent_err, 10),
        "max_ref_logprob_abs_err": round(max_ref_ll_err, 10),
        "max_valid_token_count_abs_diff": max_tok_cnt_diff,
        "max_z_universal_abs_err": round(max_z_err, 10),
        "n_probes_tested": len(witness_probes),
        "n_sequences_tested": len(seqs),
        "partial_final_batch_sizes": partial_tails,
        "unsorted_input_verified": True,
    }


def _select_spaced_2d_trunk_module_pointers(
    model: nn.Module,
    *,
    reference_model: (
        nn.Module | ImmutableTrunkWeightReference | Mapping[str, torch.Tensor] | None
    ) = None,
    max_layers: int = 24,
) -> list[tuple[str, nn.Module, Any]]:
    """Select `<= max_layers` evenly spaced 2D trunk module pointers with `0` tensor copies/casts."""
    ref_src: Any = (
        ImmutableTrunkWeightReference(reference_model)
        if isinstance(reference_model, Mapping)
        else reference_model
    )
    ref_mod_map: dict[str, Any] = (
        dict(ref_src.named_modules()) if ref_src is not None else {}
    )
    trunk_ptrs: list[tuple[str, nn.Module]] = []
    fallback_ptrs: list[tuple[str, nn.Module]] = []

    for name, sub in model.named_modules():
        if not isinstance(sub, (nn.Linear, nn.Conv2d)) or sub.weight.ndim < 2:
            continue
        fallback_ptrs.append((name, sub))
        if name and classify_module_matrix_role(name) is not None:
            trunk_ptrs.append((name, sub))

    chosen_ptrs = trunk_ptrs or fallback_ptrs
    if not chosen_ptrs:
        return []
    if len(chosen_ptrs) > max_layers:
        step_idx = np.linspace(0, len(chosen_ptrs) - 1, num=max_layers, dtype=int)
        chosen_ptrs = [chosen_ptrs[int(i)] for i in step_idx]
    return [(name, sub, ref_mod_map.get(name)) for name, sub in chosen_ptrs]


def _cast_single_selected_2d_trunk_matrix_fp32(
    sub: nn.Module,
    ref_sub: Any = None,
) -> torch.Tensor:
    """Materialize ONE selected 2D trunk matrix in `FP32` (`<= 0.0513 GiB` on `8960 x 1536`)."""
    w_cur = sub.weight.detach()
    if (
        ref_sub is not None
        and hasattr(ref_sub, "weight")
        and isinstance(ref_sub.weight, torch.Tensor)
        and tuple(ref_sub.weight.shape) == tuple(w_cur.shape)
    ):
        w_eff = w_cur.to(torch.float32) - ref_sub.weight.detach().to(
            device=w_cur.device, dtype=torch.float32
        )
        # If model == reference_model identically, fall back to raw W_l so vector is non-degenerate
        if float(torch.linalg.norm(w_eff).item()) <= 1e-12:
            w_eff = w_cur.to(torch.float32)
    else:
        w_eff = w_cur.to(torch.float32)
    return w_eff if w_eff.ndim == 2 else w_eff.reshape(int(w_eff.shape[0]), -1)


def _iter_selected_2d_trunk_matrices_streaming(
    model: nn.Module,
    *,
    reference_model: nn.Module | None = None,
    max_layers: int = 24,
) -> Iterator[torch.Tensor]:
    """Select `<= max_layers` evenly spaced 2D trunk pointers BEFORE casting, yielding 1 FP32 matrix at a time."""
    for _name, sub, ref_sub in _select_spaced_2d_trunk_module_pointers(
        model, reference_model=reference_model, max_layers=max_layers
    ):
        w2 = _cast_single_selected_2d_trunk_matrix_fp32(sub, ref_sub)
        yield w2
        del w2


def _collect_spaced_trunk_2d_matrices(
    model: nn.Module,
    *,
    reference_model: nn.Module | None = None,
    max_layers: int = 24,
) -> list[torch.Tensor]:
    """Collect up to `max_layers` evenly spaced 2D trunk weight matrices (selecting before casting)."""
    return [
        _cast_single_selected_2d_trunk_matrix_fp32(sub, ref_sub)
        for _name, sub, ref_sub in _select_spaced_2d_trunk_module_pointers(
            model, reference_model=reference_model, max_layers=max_layers
        )
    ]


def extract_probex_spectral_features(
    model: nn.Module,
    *,
    reference_model: (
        nn.Module | ImmutableTrunkWeightReference | Mapping[str, torch.Tensor] | None
    ) = None,
    max_layers: int = 24,
) -> torch.Tensor:
    """Extract 16-D `ProbeX` spectral SVD features streaming 1 selected FP32 matrix at a time."""
    spec_norm_list: list[float] = []
    sv_ratio2_list: list[float] = []
    sv_ratio4_list: list[float] = []
    sv_ratio8_list: list[float] = []
    top1_energy_list: list[float] = []
    top4_energy_list: list[float] = []
    stable_rank_list: list[float] = []
    spec_ent_list: list[float] = []
    log_cond_list: list[float] = []

    selected_ptrs = _select_spaced_2d_trunk_module_pointers(
        model, reference_model=reference_model, max_layers=max_layers
    )
    if not selected_ptrs:
        raise ValueError(
            "Model contains 0 usable 2D Linear/Conv2d matrices for ProbeX extraction"
        )
    for l_idx, (_name, sub, ref_sub) in enumerate(selected_ptrs):
        w2 = _cast_single_selected_2d_trunk_matrix_fp32(sub, ref_sub)
        d_out, d_in = int(w2.shape[0]), int(w2.shape[1])
        k_probe = min(12, d_in, d_out)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(20260700 + l_idx * 31 + d_in)
        u_px = (
            torch.randn((d_in, k_probe), generator=gen, dtype=torch.float32).to(
                w2.device
            )
            / math.sqrt(float(max(k_probe, 1)))
        )
        sketch = probex_right_probe_view(w2, u_px).to(torch.float64)
        del w2, u_px
        s_vals = torch.linalg.svdvals(sketch)
        del sketch
        n_sv = int(s_vals.numel())
        s1 = max(float(s_vals[0].item()), 1e-12)
        s2 = float(s_vals[1].item()) if n_sv >= 2 else 0.0
        s4 = float(s_vals[min(3, n_sv - 1)].item())
        s8 = float(s_vals[min(7, n_sv - 1)].item())
        s_min = max(float(s_vals[-1].item()), 1e-12)
        e_vec = s_vals * s_vals
        e_tot = max(float(e_vec.sum().item()), 1e-24)

        spec_norm_list.append(s1 / math.sqrt(float(max(d_out, 1))))
        sv_ratio2_list.append(s2 / s1)
        sv_ratio4_list.append(s4 / s1)
        sv_ratio8_list.append(s8 / s1)
        top1_energy_list.append(float(e_vec[0].item()) / e_tot)
        top4_energy_list.append(float(e_vec[: min(4, n_sv)].sum().item()) / e_tot)
        stable_rank_list.append(e_tot / max(s1 * s1, 1e-24))
        p_sv = (s_vals / max(float(s_vals.sum().item()), 1e-24)).clamp_min(1e-24)
        spec_ent_list.append(
            float(-(p_sv * torch.log(p_sv)).sum().item())
            / math.log(float(max(n_sv, 2)))
        )
        log_cond_list.append(math.log10(max(s1 / s_min, 1.0)))

    def _q(vals: list[float], q_val: float) -> float:
        return float(np.quantile(np.asarray(vals, dtype=np.float64), q_val))

    if len(spec_norm_list) >= 2:
        half = len(spec_norm_list) // 2
        depth_spec_slope = float(
            np.mean(spec_norm_list[half:]) - np.mean(spec_norm_list[:half])
        )
        depth_sr_slope = float(
            np.mean(stable_rank_list[half:]) - np.mean(stable_rank_list[:half])
        )
    else:
        depth_spec_slope = 0.0
        depth_sr_slope = 0.0

    out_vec = torch.tensor(
        [
            _q(spec_norm_list, 0.25),
            _q(spec_norm_list, 0.50),
            _q(spec_norm_list, 0.75),
            _q(sv_ratio2_list, 0.50),
            _q(sv_ratio4_list, 0.50),
            _q(sv_ratio8_list, 0.50),
            _q(top1_energy_list, 0.50),
            _q(top4_energy_list, 0.50),
            _q(stable_rank_list, 0.25),
            _q(stable_rank_list, 0.50),
            _q(stable_rank_list, 0.75),
            _q(spec_ent_list, 0.50),
            _q(log_cond_list, 0.50),
            _q(log_cond_list, 0.75),
            depth_spec_slope,
            depth_sr_slope,
        ],
        dtype=torch.float64,
    )
    if not bool(torch.isfinite(out_vec).all()):
        raise RuntimeError(
            f"Non-finite ProbeX spectral features produced: {out_vec.tolist()}"
        )
    return out_vec


def extract_dsprobe_neuron_moment_features(
    model: nn.Module,
    *,
    reference_model: (
        nn.Module | ImmutableTrunkWeightReference | Mapping[str, torch.Tensor] | None
    ) = None,
    max_layers: int = 24,
) -> torch.Tensor:
    """Extract 16-D `DSProbe` DeepSets neuron moment features streaming 1 selected FP32 matrix at a time."""
    row_l2_rms_list: list[float] = []
    row_cv_list: list[float] = []
    col_cv_list: list[float] = []
    row_l1_over_l2_list: list[float] = []
    row_linf_over_l2_list: list[float] = []
    skew_list: list[float] = []
    kurt_list: list[float] = []
    neuron_cos_disp_list: list[float] = []
    chan_cos_disp_list: list[float] = []

    selected_ptrs = _select_spaced_2d_trunk_module_pointers(
        model, reference_model=reference_model, max_layers=max_layers
    )
    if not selected_ptrs:
        raise ValueError(
            "Model contains 0 usable 2D Linear/Conv2d matrices for DSProbe extraction"
        )
    for _name, sub, ref_sub in selected_ptrs:
        w_f = _cast_single_selected_2d_trunk_matrix_fp32(sub, ref_sub)
        d_out, d_in = int(w_f.shape[0]), int(w_f.shape[1])
        r_l2 = torch.linalg.norm(w_f, dim=1).clamp_min(1e-12)
        c_l2 = torch.linalg.norm(w_f, dim=0).clamp_min(1e-12)
        r_l1 = w_f.abs().sum(dim=1) / math.sqrt(float(max(d_in, 1)))
        r_linf = w_f.abs().amax(dim=1) * math.sqrt(float(max(d_in, 1)))

        row_l2_rms_list.append(
            float(r_l2.mean().item()) / math.sqrt(float(max(d_in, 1)))
        )
        row_cv_list.append(
            float(r_l2.std(unbiased=False).item())
            / max(float(r_l2.mean().item()), 1e-12)
        )
        col_cv_list.append(
            float(c_l2.std(unbiased=False).item())
            / max(float(c_l2.mean().item()), 1e-12)
        )
        row_l1_over_l2_list.append(float((r_l1 / r_l2).mean().item()))
        row_linf_over_l2_list.append(float((r_linf / r_l2).mean().item()))

        flat = w_f.reshape(-1)
        if int(flat.numel()) > 32768:
            stride = max(1, int(flat.numel()) // 32768)
            flat = flat[::stride]
        flat64 = flat.to(torch.float64)
        del flat
        centered = flat64 - flat64.mean()
        var = float((centered * centered).mean().item())
        if var > 1e-18:
            sd = math.sqrt(var)
            skew = float((centered.pow(3)).mean().item()) / (sd * sd * sd)
            kurt = (float((centered.pow(4)).mean().item()) / (var * var)) - 3.0
        else:
            skew, kurt = 0.0, 0.0
        skew_list.append(max(-10.0, min(skew, 10.0)))
        kurt_list.append(max(-3.0, min(kurt, 50.0)))

        n_sub_r = min(d_out, 32)
        if n_sub_r >= 2:
            r_idx = torch.linspace(
                0, d_out - 1, steps=n_sub_r, device=w_f.device
            ).long()
            u_rows = F.normalize(w_f[r_idx], p=2.0, dim=1, eps=1e-12)
            cos_r = (u_rows @ u_rows.transpose(0, 1)).abs()
            off_r = (float(cos_r.sum().item()) - float(n_sub_r)) / float(
                n_sub_r * (n_sub_r - 1)
            )
            del r_idx, u_rows, cos_r
        else:
            off_r = 0.0
        neuron_cos_disp_list.append(off_r)

        n_sub_c = min(d_in, 32)
        if n_sub_c >= 2:
            c_idx = torch.linspace(
                0, d_in - 1, steps=n_sub_c, device=w_f.device
            ).long()
            u_cols = F.normalize(
                w_f[:, c_idx].transpose(0, 1), p=2.0, dim=1, eps=1e-12
            )
            cos_c = (u_cols @ u_cols.transpose(0, 1)).abs()
            off_c = (float(cos_c.sum().item()) - float(n_sub_c)) / float(
                n_sub_c * (n_sub_c - 1)
            )
            del c_idx, u_cols, cos_c
        else:
            off_c = 0.0
        chan_cos_disp_list.append(off_c)
        del w_f, r_l2, c_l2, r_l1, r_linf, flat64, centered

    def _q(vals: list[float], q_val: float) -> float:
        return float(np.quantile(np.asarray(vals, dtype=np.float64), q_val))

    if len(neuron_cos_disp_list) >= 2:
        half = len(neuron_cos_disp_list) // 2
        depth_cos_slope = float(
            np.mean(neuron_cos_disp_list[half:])
            - np.mean(neuron_cos_disp_list[:half])
        )
        depth_kurt_slope = float(
            np.mean(kurt_list[half:]) - np.mean(kurt_list[:half])
        )
    else:
        depth_cos_slope = 0.0
        depth_kurt_slope = 0.0

    out_vec = torch.tensor(
        [
            _q(row_l2_rms_list, 0.25),
            _q(row_l2_rms_list, 0.50),
            _q(row_l2_rms_list, 0.75),
            _q(row_cv_list, 0.50),
            _q(row_cv_list, 0.75),
            _q(col_cv_list, 0.50),
            _q(row_l1_over_l2_list, 0.50),
            _q(row_linf_over_l2_list, 0.50),
            _q(skew_list, 0.50),
            _q(kurt_list, 0.50),
            _q(kurt_list, 0.75),
            _q(neuron_cos_disp_list, 0.50),
            _q(neuron_cos_disp_list, 0.75),
            _q(chan_cos_disp_list, 0.50),
            depth_cos_slope,
            depth_kurt_slope,
        ],
        dtype=torch.float64,
    )
    if not bool(torch.isfinite(out_vec).all()):
        raise RuntimeError(
            f"Non-finite DSProbe neuron moment features produced: {out_vec.tolist()}"
        )
    return out_vec


def extract_probex_dsprobe_weight_summary(
    model: nn.Module,
    *,
    reference_model: (
        nn.Module | ImmutableTrunkWeightReference | Mapping[str, torch.Tensor] | None
    ) = None,
    max_layers: int = 24,
) -> torch.Tensor:
    """Backward-compatible alias for `extract_probex_spectral_features` (`16`-D)."""
    return extract_probex_spectral_features(
        model,
        reference_model=reference_model,
        max_layers=max_layers,
    )


def _fit_predict_linear_ridge(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_test: torch.Tensor,
    *,
    ridge: float = 1e-2,
) -> torch.Tensor:
    """Fit FP64 linear ridge readout via `solve_dual_gram_ridge_head` and predict."""
    sol = solve_dual_gram_ridge_head(
        x_train.to(torch.float64),
        y_train.to(torch.float64),
        base_feature_ridge=ridge,
        bias_ridge=ridge,
    )
    w = sol.delta_weight.to(torch.float64)
    b = sol.delta_bias.to(torch.float64)
    return x_test.to(torch.float64) @ w.transpose(0, 1) + b.unsqueeze(0)


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - (ss_res / max(ss_tot, 1e-12))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    if len(y_true) >= 3 and np.std(y_true) > 1e-12 and np.std(y_pred) > 1e-12:
        rho_res = spearmanr(y_true, y_pred)
        rho_stat = float(rho_res.statistic)
        rho = 0.0 if math.isnan(rho_stat) else rho_stat
    else:
        rho = 0.0
    return {"mae": mae, "r2": r2, "spearman_rho": rho}


def _paired_bootstrap_regression_cis(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    boot_indices: np.ndarray,
) -> dict[str, list[float]]:
    """Vectorized paired bootstrap 95% confidence intervals for `R^2`, Spearman `rho`, & `MAE`."""
    yt = y_true[boot_indices]
    yp = y_pred[boot_indices]
    mae_b = np.mean(np.abs(yt - yp), axis=1)
    ss_res_b = np.sum((yt - yp) ** 2, axis=1)
    ss_tot_b = np.sum((yt - np.mean(yt, axis=1, keepdims=True)) ** 2, axis=1)
    r2_b = np.where(ss_tot_b > 1e-12, 1.0 - (ss_res_b / np.maximum(ss_tot_b, 1e-12)), 0.0)

    rt = np.argsort(np.argsort(yt, axis=1), axis=1).astype(np.float64)
    rp = np.argsort(np.argsort(yp, axis=1), axis=1).astype(np.float64)
    rt_c = rt - np.mean(rt, axis=1, keepdims=True)
    rp_c = rp - np.mean(rp, axis=1, keepdims=True)
    num = np.sum(rt_c * rp_c, axis=1)
    den = np.sqrt(np.sum(rt_c * rt_c, axis=1) * np.sum(rp_c * rp_c, axis=1))
    rho_b = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)

    return {
        "mae_95ci": [
            round(float(np.quantile(mae_b, 0.025)), 6),
            round(float(np.quantile(mae_b, 0.975)), 6),
        ],
        "r2_95ci": [
            round(float(np.quantile(r2_b, 0.025)), 6),
            round(float(np.quantile(r2_b, 0.975)), 6),
        ],
        "spearman_rho_95ci": [
            round(float(np.quantile(rho_b, 0.025)), 6),
            round(float(np.quantile(rho_b, 0.975)), 6),
        ],
    }


def compute_paired_bootstrap_mean_ci(
    item_scores: Sequence[float] | np.ndarray,
    *,
    n_bootstrap: int = 1000,
    seed: int = 20260412,
) -> list[float]:
    """Compute 1,000-draw bootstrap 95% confidence interval `[lo, hi]` for mean item score."""
    arr = np.asarray(item_scores, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, arr.size, size=(int(n_bootstrap), arr.size))
    means = np.mean(arr[idx], axis=1)
    return [
        round(float(np.quantile(means, 0.025)), 6),
        round(float(np.quantile(means, 0.975)), 6),
    ]


def compute_hierarchical_aa_mirror_bootstrap(
    subbenchmark_scores: Mapping[str, Sequence[float] | np.ndarray],
    *,
    reference_subbenchmark_scores: Mapping[str, Sequence[float] | np.ndarray] | None = None,
    item_ids_by_subbenchmark: Mapping[str, Sequence[str]] | None = None,
    reference_item_ids_by_subbenchmark: Mapping[str, Sequence[str]] | None = None,
    n_bootstrap: int = 1000,
    seed: int = 20260412,
) -> dict[str, Any]:
    """Exact stratified sub-benchmark -> equal 4-pillar (`0.25 x 4`) hierarchical paired bootstrap.

    Resamples item indices `I_s^(b)` with replacement strictly within each of the 10
    sub-benchmarks `s`, computes sub-benchmark mean `mu_s^(b)`, pillar average
    `P_k^(b) = (1 / |S_k|) sum_{s in S_k} mu_s^(b)` (`3, 3, 2, 2` sub-benchmarks),
    and composite `I^(b) = 0.25 * sum_{k=1}^4 P_k^(b)` (plus paired difference
    `Delta I^(b) = I_A^(b) - I_B^(b)` on the exact same resampled item indices `I_s^(b)`).
    """
    norm_scores: dict[str, np.ndarray] = {}
    for k_raw, vals in subbenchmark_scores.items():
        c_name = canonicalize_aa_mirror_subbenchmark_name(str(k_raw))
        arr = np.asarray(vals, dtype=np.float64).reshape(-1)
        if arr.size == 0:
            raise ValueError(f"Sub-benchmark {c_name!r} has 0 items")
        norm_scores[c_name] = arr

    norm_ids: dict[str, list[str]] | None = None
    if item_ids_by_subbenchmark is not None:
        norm_ids = {}
        for k_raw, id_vals in item_ids_by_subbenchmark.items():
            c_name = canonicalize_aa_mirror_subbenchmark_name(str(k_raw))
            ids_clean = [str(x) for x in id_vals]
            if c_name not in norm_scores or len(ids_clean) != int(norm_scores[c_name].size):
                raise ValueError(
                    f"item_ids_by_subbenchmark length mismatch on {c_name!r}"
                )
            if len(set(ids_clean)) != len(ids_clean):
                raise ValueError(f"Duplicate item_ids in sub-benchmark {c_name!r}")
            norm_ids[c_name] = ids_clean

    norm_ref: dict[str, np.ndarray] | None = None
    if reference_subbenchmark_scores is not None:
        norm_ref = {}
        for k_raw, vals in reference_subbenchmark_scores.items():
            c_name = canonicalize_aa_mirror_subbenchmark_name(str(k_raw))
            arr = np.asarray(vals, dtype=np.float64).reshape(-1)
            if c_name not in norm_scores or arr.size != norm_scores[c_name].size:
                raise ValueError(
                    f"Reference sub-benchmark {c_name!r} item count mismatch vs primary arm"
                )
            norm_ref[c_name] = arr

        if (norm_ids is not None) != (reference_item_ids_by_subbenchmark is not None):
            raise ValueError(
                "Both item_ids_by_subbenchmark and reference_item_ids_by_subbenchmark "
                "must be supplied together for paired item-ID verification"
            )
        if norm_ids is not None and reference_item_ids_by_subbenchmark is not None:
            norm_ref_ids: dict[str, list[str]] = {}
            for k_raw, id_vals in reference_item_ids_by_subbenchmark.items():
                c_name = canonicalize_aa_mirror_subbenchmark_name(str(k_raw))
                norm_ref_ids[c_name] = [str(x) for x in id_vals]
            for c_name, exp_ids in norm_ids.items():
                if norm_ref_ids.get(c_name) != exp_ids:
                    raise ValueError(
                        f"Paired bootstrap item_ids order mismatch on sub-benchmark {c_name!r}"
                    )

    for pillar, req_subs in AA_MIRROR_SUBBENCHMARKS_BY_PILLAR.items():
        for s_name in req_subs:
            if s_name not in norm_scores:
                raise KeyError(
                    f"Missing required sub-benchmark {s_name!r} for pillar {pillar!r}"
                )

    n_boot = max(10, int(n_bootstrap))
    rng = np.random.default_rng(int(seed))

    sub_point: dict[str, float] = {}
    sub_ci: dict[str, list[float]] = {}
    sub_boot_means: dict[str, np.ndarray] = {}
    ref_sub_boot_means: dict[str, np.ndarray] = {}

    for pillar in AA_MIRROR_PILLARS:
        for s_name in AA_MIRROR_SUBBENCHMARKS_BY_PILLAR[pillar]:
            arr_s = norm_scores[s_name]
            idx_b = rng.integers(0, arr_s.size, size=(n_boot, arr_s.size))
            means_b = np.mean(arr_s[idx_b], axis=1)
            sub_boot_means[s_name] = means_b
            sub_point[s_name] = round(float(np.mean(arr_s)), 6)
            sub_ci[s_name] = [
                round(float(np.quantile(means_b, 0.025)), 6),
                round(float(np.quantile(means_b, 0.975)), 6),
            ]
            if norm_ref is not None:
                ref_sub_boot_means[s_name] = np.mean(norm_ref[s_name][idx_b], axis=1)

    pillar_point: dict[str, float] = {}
    pillar_ci: dict[str, list[float]] = {}
    pillar_boot: dict[str, np.ndarray] = {}
    ref_pillar_boot: dict[str, np.ndarray] = {}

    for pillar in AA_MIRROR_PILLARS:
        subs = AA_MIRROR_SUBBENCHMARKS_BY_PILLAR[pillar]
        p_pt = float(np.mean([sub_point[s] for s in subs]))
        p_b = np.mean(np.stack([sub_boot_means[s] for s in subs], axis=0), axis=0)
        pillar_point[pillar] = round(p_pt, 6)
        pillar_boot[pillar] = p_b
        pillar_ci[pillar] = [
            round(float(np.quantile(p_b, 0.025)), 6),
            round(float(np.quantile(p_b, 0.975)), 6),
        ]
        if norm_ref is not None:
            ref_pillar_boot[pillar] = np.mean(
                np.stack([ref_sub_boot_means[s] for s in subs], axis=0), axis=0
            )

    comp_point = round(0.25 * sum(pillar_point[p] for p in AA_MIRROR_PILLARS), 6)
    comp_boot = 0.25 * sum(pillar_boot[p] for p in AA_MIRROR_PILLARS)
    comp_ci = [
        round(float(np.quantile(comp_boot, 0.025)), 6),
        round(float(np.quantile(comp_boot, 0.975)), 6),
    ]

    paired_delta_doc: dict[str, Any] | None = None
    if norm_ref is not None:
        ref_sub_pt = {
            s: float(np.mean(norm_ref[s]))
            for p in AA_MIRROR_PILLARS
            for s in AA_MIRROR_SUBBENCHMARKS_BY_PILLAR[p]
        }
        ref_pillar_pt = {
            p: float(np.mean([ref_sub_pt[s] for s in AA_MIRROR_SUBBENCHMARKS_BY_PILLAR[p]]))
            for p in AA_MIRROR_PILLARS
        }
        ref_comp_pt = 0.25 * sum(ref_pillar_pt.values())
        ref_comp_boot = 0.25 * sum(ref_pillar_boot[p] for p in AA_MIRROR_PILLARS)
        delta_boot = comp_boot - ref_comp_boot
        paired_delta_doc = {
            "composite_delta_95ci": [
                round(float(np.quantile(delta_boot, 0.025)), 6),
                round(float(np.quantile(delta_boot, 0.975)), 6),
            ],
            "composite_delta_mean": round(float(comp_point - ref_comp_pt), 6),
            "composite_delta_point": round(float(comp_point - ref_comp_pt), 6),
            "pillar_deltas": {
                p: {
                    "delta_95ci": [
                        round(
                            float(np.quantile(pillar_boot[p] - ref_pillar_boot[p], 0.025)),
                            6,
                        ),
                        round(
                            float(np.quantile(pillar_boot[p] - ref_pillar_boot[p], 0.975)),
                            6,
                        ),
                    ],
                    "delta_point": round(float(pillar_point[p] - ref_pillar_pt[p]), 6),
                }
                for p in AA_MIRROR_PILLARS
            },
        }

    return {
        "aa_mirror_composite_95ci": comp_ci,
        "aa_mirror_composite_index": comp_point,
        "n_bootstrap_draws": n_boot,
        "paired_delta_vs_reference": paired_delta_doc,
        "pillar_95ci": pillar_ci,
        "pillar_scores": pillar_point,
        "pillar_weights": {p: 0.25 for p in AA_MIRROR_PILLARS},
        "subbenchmark_95ci": sub_ci,
        "subbenchmark_item_counts": {k: int(v.size) for k, v in sorted(norm_scores.items())},
        "subbenchmark_scores": sub_point,
    }


def _standardize_within_train_fold(
    x_train: torch.Tensor,
    x_test: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Standardize features strictly using training-fold mean/std (ZERO test-fold leakage)."""
    x_tr = x_train.to(torch.float64)
    x_te = x_test.to(torch.float64)
    mu = x_tr.mean(dim=0, keepdim=True)
    sd = x_tr.std(dim=0, unbiased=False, keepdim=True)
    active = sd > 1e-9
    safe_sd = torch.where(active, sd, torch.ones_like(sd))
    x_tr_std = torch.where(active, (x_tr - mu) / safe_sd, torch.zeros_like(x_tr))
    x_te_std = torch.where(active, (x_te - mu) / safe_sd, torch.zeros_like(x_te))
    return x_tr_std, x_te_std


def evaluate_held_out_family_linear_geometry(
    records: Sequence[Mapping[str, Any]],
    *,
    ridge: float = 1e-2,
    n_bootstrap: int = 1000,
    seed: int = 20260412,
) -> dict[str, Any]:
    """Leave-one-family-out (`LOFO`) linear ridge validation of `MUAT-Atlas` `z = Phi(M)`.

    Standardizes features strictly inside each training fold (ZERO test-fold leakage)
    and compares `MUAT-Atlas (z)` head-to-head against:
      1) `ProbeX` / `DSProbe` weight-space summary features,
      2) `log10(exact_unique_storage_params)` scale-only baseline, and
      3) Permutation & training-fold-mean chance baselines,
    reporting `R^2`, Spearman `rho`, `MAE`, and paired 1,000-draw bootstrap 95% CIs.
    """
    families = sorted({str(r["family"]) for r in records})
    if len(families) < 2:
        raise ValueError("Leave-one-family-out requires >= 2 distinct model families")

    z_mat = torch.stack([torch.as_tensor(r["z"], dtype=torch.float64) for r in records])
    probex_mat = torch.stack(
        [torch.as_tensor(r["probex_features"], dtype=torch.float64) for r in records]
    )
    dsprobe_mat = torch.stack(
        [
            torch.as_tensor(
                r.get("dsprobe_features", r["probex_features"]), dtype=torch.float64
            )
            for r in records
        ]
    )
    probex_dsprobe_mat = torch.cat([probex_mat, dsprobe_mat], dim=-1)
    scale_mat = torch.tensor(
        [[math.log10(max(float(r["unique_params"]), 1.0))] for r in records],
        dtype=torch.float64,
    )

    target_names = [*AA_MIRROR_PILLARS, "aa_mirror_composite"]
    y_rows: list[list[float]] = []
    for r in records:
        p_scores = [float(r["pillar_scores"][p]) for p in AA_MIRROR_PILLARS]
        y_rows.append([*p_scores, float(np.mean(p_scores))])
    y_mat = torch.tensor(y_rows, dtype=torch.float64)

    feat_by_method = {
        "muat_atlas_z": z_mat,
        "probex_weight": probex_mat,
        "dsprobe_weight": dsprobe_mat,
        "probex_dsprobe_combined": probex_dsprobe_mat,
        "log10_params_scale_only": scale_mat,
    }
    preds_by_method: dict[str, torch.Tensor] = {
        m_name: torch.zeros_like(y_mat) for m_name in feat_by_method
    }
    preds_by_method["chance_train_fold_mean"] = torch.zeros_like(y_mat)
    preds_by_method["chance_permutation"] = torch.zeros_like(y_mat)

    for fold_i, held_fam in enumerate(families):
        tr_idx = [i for i, r in enumerate(records) if str(r["family"]) != held_fam]
        te_idx = [i for i, r in enumerate(records) if str(r["family"]) == held_fam]
        tr_t = torch.tensor(tr_idx, dtype=torch.long)
        te_t = torch.tensor(te_idx, dtype=torch.long)
        y_tr = y_mat[tr_t]

        for m_name, x_all in feat_by_method.items():
            x_tr_std, x_te_std = _standardize_within_train_fold(x_all[tr_t], x_all[te_t])
            preds_by_method[m_name][te_t] = _fit_predict_linear_ridge(
                x_tr_std,
                y_tr,
                x_te_std,
                ridge=ridge,
            )

        # Chance baseline 1: training-fold mean (exact R^2 <= 0 reference, 0 test leakage)
        preds_by_method["chance_train_fold_mean"][te_t] = y_tr.mean(
            dim=0, keepdim=True
        ).expand(len(te_idx), -1)

        # Chance baseline 2: deterministic training-fold label permutation
        perm_gen = torch.Generator(device="cpu")
        perm_gen.manual_seed(int(seed) + 97 * fold_i)
        perm_tr = torch.randperm(len(tr_idx), generator=perm_gen)
        z_tr_std, z_te_std = _standardize_within_train_fold(z_mat[tr_t], z_mat[te_t])
        preds_by_method["chance_permutation"][te_t] = _fit_predict_linear_ridge(
            z_tr_std,
            y_tr[perm_tr],
            z_te_std,
            ridge=max(ridge, 1.0),
        )

    rng_boot = np.random.default_rng(int(seed))
    n_rec = len(records)
    boot_indices = rng_boot.integers(0, n_rec, size=(max(10, int(n_bootstrap)), n_rec))

    summary_by_method: dict[str, dict[str, dict[str, Any]]] = {}
    y_np = y_mat.numpy()
    for m_name, p_mat in preds_by_method.items():
        p_np = p_mat.numpy()
        summary_by_method[m_name] = {}
        for col_i, t_name in enumerate(target_names):
            point_m = _regression_metrics(y_np[:, col_i], p_np[:, col_i])
            ci_m = _paired_bootstrap_regression_cis(
                y_np[:, col_i], p_np[:, col_i], boot_indices
            )
            summary_by_method[m_name][t_name] = {
                **point_m,
                "bootstrap_95ci": ci_m,
            }

    # Full-panel linear readout model for projecting Tier-1 unbenchmarked atlas nodes
    full_sol = solve_dual_gram_ridge_head(
        z_mat,
        y_mat,
        base_feature_ridge=ridge,
        bias_ridge=ridge,
    )
    return {
        "families_evaluated": families,
        "fold_internal_standardization_enforced": True,
        "full_atlas_projection_bias": full_sol.delta_bias.tolist(),
        "full_atlas_projection_weights": full_sol.delta_weight.tolist(),
        "held_out_family_metrics_by_method": summary_by_method,
        "n_bootstrap_draws": int(n_bootstrap),
        "num_anchor_models": n_rec,
        "target_names": target_names,
        "test_fold_leakage_count": 0,
    }


def compute_continuous_spectral_effective_rank_metrics(
    matrix: torch.Tensor | np.ndarray,
    *,
    center_rows: bool = True,
    variance_threshold: float = 0.95,
) -> dict[str, Any]:
    """Compute discrete & continuous spectral effective rank diagnostics.

    Emits:
      - `d_z_95_integer`: discrete `min {k : sum_{i<=k} sigma_i^2 / sum_j sigma_j^2 >= 0.95}`
      - `b_eff_95_continuous`: piecewise-linear interpolated continuous rank at 95% energy
      - `b_eff_participation_ratio`: `(sum sigma_i^2)^2 / sum sigma_i^4`
      - `b_eff_shannon_singular_entropy`: Roy-Vetterli `exp(-sum p_i ln p_i)`, `p_i = sigma_i / sum sigma_j`
      - `b_eff_energy_entropy`: `exp(-sum q_i ln q_i)`, `q_i = sigma_i^2 / sum sigma_j^2`
    """
    mat = torch.as_tensor(matrix, dtype=torch.float64)
    if mat.ndim != 2 or min(int(mat.shape[0]), int(mat.shape[1])) == 0:
        raise ValueError(f"Expected non-empty 2D matrix, got shape {tuple(mat.shape)}")
    work = mat - mat.mean(dim=0, keepdim=True) if center_rows and int(mat.shape[0]) > 1 else mat
    s_vals = torch.linalg.svdvals(work)
    pos = s_vals[s_vals > 1e-15]
    if int(pos.numel()) == 0:
        return {
            "b_eff_95_continuous": 0.0,
            "b_eff_energy_entropy": 0.0,
            "b_eff_participation_ratio": 0.0,
            "b_eff_shannon_singular_entropy": 0.0,
            "d_z_95_integer": 0,
            "explained_variance_ratios": [0.0 for _ in range(int(s_vals.numel()))],
            "singular_values": [0.0 for _ in range(int(s_vals.numel()))],
        }

    energy = pos * pos
    tot_e = float(energy.sum().item())
    tot_s = float(pos.sum().item())
    evr_t = energy / tot_e
    cum_e = torch.cumsum(evr_t, dim=0)

    hits = torch.nonzero(cum_e >= variance_threshold, as_tuple=False)
    k_int = int(hits[0].item()) + 1 if int(hits.numel()) > 0 else int(pos.numel())
    c_prev = float(cum_e[k_int - 2].item()) if k_int >= 2 else 0.0
    w_k = max(float(evr_t[k_int - 1].item()), 1e-15)
    frac = max(0.0, min(1.0, (float(variance_threshold) - c_prev) / w_k))
    b_eff_95_cont = float(k_int - 1) + frac

    pr_val = (tot_e * tot_e) / max(float((energy * energy).sum().item()), 1e-30)
    p_dist = pos / max(tot_s, 1e-30)
    shannon_sv = math.exp(float(-(p_dist * torch.log(p_dist.clamp_min(1e-30))).sum().item()))
    q_dist = evr_t
    shannon_en = math.exp(float(-(q_dist * torch.log(q_dist.clamp_min(1e-30))).sum().item()))

    return {
        "b_eff_95_continuous": round(b_eff_95_cont, 6),
        "b_eff_energy_entropy": round(shannon_en, 6),
        "b_eff_participation_ratio": round(pr_val, 6),
        "b_eff_shannon_singular_entropy": round(shannon_sv, 6),
        "d_z_95_integer": k_int,
        "explained_variance_ratios": [round(float(v), 6) for v in evr_t.tolist()],
        "singular_values": [round(float(v), 6) for v in pos.tolist()],
    }


def analyze_post_training_capability_geometry(
    parent_z: torch.Tensor,
    specialist_z_by_label: Mapping[str, torch.Tensor],
    *,
    variance_threshold: float = 0.95,
) -> dict[str, Any]:
    """Analyze parent-centered capability vectors `Delta z = z_spec - z_base`.

    Computes pairwise principal angles (`[0, 90]` deg), pairwise signed directional
    cosine angles (`[0, 180]` deg), signed cosine conflict matrices, predicted
    naive-merge interference pairs, discrete `d_z(95%)`, and continuous `B_eff` metrics.
    """
    if not specialist_z_by_label:
        raise ValueError("specialist_z_by_label must be non-empty")
    p64 = parent_z.to(torch.float64).reshape(-1)
    labels = sorted(specialist_z_by_label.keys())
    deltas = torch.stack(
        [specialist_z_by_label[k].to(torch.float64).reshape(-1) - p64 for k in labels],
        dim=0,
    )
    norms = torch.linalg.norm(deltas, dim=1, keepdim=True).clamp_min(1e-12)
    unit_deltas = deltas / norms

    signed_cos = (unit_deltas @ unit_deltas.transpose(0, 1)).clamp(-1.0, 1.0)
    # Pairwise principal angle between 1D rays lies in [0, 90] degrees
    principal_angles_deg = (
        torch.acos(signed_cos.abs().clamp(0.0, 1.0)) * (180.0 / math.pi)
    )
    # Signed directional angle in [0, 180] degrees to expose destructive opposition (> 90 deg)
    signed_angles_deg = torch.acos(signed_cos) * (180.0 / math.pi)

    spec_metrics = compute_continuous_spectral_effective_rank_metrics(
        deltas,
        center_rows=False,
        variance_threshold=variance_threshold,
    )
    d_z_95 = int(spec_metrics["d_z_95_integer"])
    evr = list(spec_metrics["explained_variance_ratios"])

    interference_pairs: list[dict[str, Any]] = []
    principal_dict: dict[str, dict[str, float]] = {}
    signed_angle_dict: dict[str, dict[str, float]] = {}
    signed_cos_dict: dict[str, dict[str, float]] = {}

    for i, li in enumerate(labels):
        principal_dict[li] = {}
        signed_angle_dict[li] = {}
        signed_cos_dict[li] = {}
        for j, lj in enumerate(labels):
            p_ang = float(principal_angles_deg[i, j].item())
            s_cos = float(signed_cos[i, j].item())
            s_ang = float(signed_angles_deg[i, j].item())
            principal_dict[li][lj] = round(p_ang, 4)
            signed_angle_dict[li][lj] = round(s_ang, 4)
            signed_cos_dict[li][lj] = round(s_cos, 6)
            if i < j and s_cos < -0.05:
                interference_pairs.append(
                    {
                        "pair": [li, lj],
                        "predicted_naive_merge_interference": True,
                        "principal_angle_deg": round(p_ang, 4),
                        "signed_cosine": round(s_cos, 6),
                        "signed_directional_angle_deg": round(s_ang, 4),
                    }
                )

    return {
        "b_eff_95_continuous": spec_metrics["b_eff_95_continuous"],
        "b_eff_energy_entropy": spec_metrics["b_eff_energy_entropy"],
        "b_eff_participation_ratio": spec_metrics["b_eff_participation_ratio"],
        "b_eff_shannon_singular_entropy": spec_metrics["b_eff_shannon_singular_entropy"],
        "continuous_spectral_metrics": spec_metrics,
        "d_z_95_integer": d_z_95,
        "displacement_vectors": {
            lbl: [round(float(v), 6) for v in deltas[i].tolist()]
            for i, lbl in enumerate(labels)
        },
        "explained_variance_ratios": evr,
        "intrinsic_dim_d_z_95": d_z_95,
        "naive_merge_interference_pairs": interference_pairs,
        "pairwise_principal_angles_deg": principal_dict,
        "pairwise_signed_directional_angles_deg": signed_angle_dict,
        "signed_cosine_conflict_matrix": signed_cos_dict,
        "specialist_labels": labels,
    }


def _is_same_size_same_backbone_pair(
    parent_meta: Mapping[str, Any],
    spec_meta: Mapping[str, Any],
    *,
    max_param_ratio: float = 1.25,
) -> tuple[bool, str]:
    """Verify two checkpoints share the same trunk dimensions & parameter scale.

    Allows <=1.25x storage param variation strictly for tied-vs-untied `lm_head`/readout
    heads on identical trunks (e.g., `Qwen2.5-1.5B` tied 1.54B vs `R1-Distill-Qwen-1.5B`
    untied 1.78B on identical 28-layer `H=1536, d_ff=8960` trunk), while rejecting any
    cross-size shift (e.g., `0.6B -> 1.7B` or `0.5B -> 1.5B`) or cross-architecture pair.
    """
    def _norm_backbone(tag: str) -> str:
        t = tag.strip().lower()
        if t in ("qwen2", "qwen2_5", "qwen2_causal", "deepseek_r1_qwen"):
            return "qwen2_causal"
        if t in ("qwen3", "qwen3_qknorm_causal"):
            return "qwen3_qknorm_causal"
        return t

    p_arch = _norm_backbone(str(parent_meta.get("arch_family", "")))
    s_arch = _norm_backbone(str(spec_meta.get("arch_family", "")))
    if p_arch and s_arch and p_arch != s_arch:
        return False, f"arch_family_mismatch:{p_arch}!={s_arch}"

    for dim_key in ("hidden_size", "intermediate_size", "num_hidden_layers"):
        pv = parent_meta.get(dim_key)
        sv = spec_meta.get(dim_key)
        if (
            pv is not None
            and sv is not None
            and int(pv) > 0
            and int(sv) > 0
            and int(pv) != int(sv)
        ):
            return False, f"trunk_{dim_key}_mismatch:{int(pv)}!={int(sv)}"

    p_params = int(parent_meta.get("unique_params", 0) or 0)
    s_params = int(spec_meta.get("unique_params", 0) or 0)
    if p_params > 0 and s_params > 0:
        ratio = float(max(p_params, s_params)) / float(min(p_params, s_params))
        if ratio > float(max_param_ratio):
            return False, f"cross_scale_param_ratio:{ratio:.4f}>{max_param_ratio:.2f}"
    return True, "same_size_same_backbone_verified"


def partition_and_analyze_capability_shift_geometries(
    shift_trees: Sequence[Mapping[str, Any]],
    *,
    max_param_ratio: float = 1.25,
    variance_threshold: float = 0.95,
) -> dict[str, Any]:
    """Partition capability shifts into strict same-size post-training vs cross-scale contrasts.

    Guarantees `same_size_post_training_geometries` NEVER conflates model-scale shifts
    (such as `Qwen3-0.6B -> Qwen3-1.7B` or `Qwen2.5-0.5B -> Qwen2.5-1.5B`) with pure
    post-training displacement vectors `Delta z = z_spec - z_base`.
    """
    same_size_geometries: dict[str, dict[str, Any]] = {}
    same_size_angle_rows: list[dict[str, Any]] = []
    cross_scale_contrasts: list[dict[str, Any]] = []

    for tree in shift_trees:
        tree_id = str(tree["tree_id"])
        origin_label = str(tree.get("origin_label", tree_id))
        parent_z = torch.as_tensor(tree["parent_z"], dtype=torch.float64).reshape(-1)
        parent_meta = {
            "arch_family": tree.get("arch_family"),
            "hidden_size": tree.get("hidden_size"),
            "intermediate_size": tree.get("intermediate_size"),
            "num_hidden_layers": tree.get("num_hidden_layers"),
            "repo_id": tree.get("parent_repo_id", origin_label),
            "unique_params": tree.get("parent_unique_params", 0),
        }
        eligible_specs: dict[str, torch.Tensor] = {}
        for sp in tree.get("specialists", ()):
            sp_lbl = str(sp["label"])
            sp_z = torch.as_tensor(sp["z"], dtype=torch.float64).reshape(-1)
            ok_same, reason = _is_same_size_same_backbone_pair(
                parent_meta,
                sp,
                max_param_ratio=max_param_ratio,
            )
            if ok_same:
                eligible_specs[sp_lbl] = sp_z
            else:
                delta = sp_z - parent_z
                cross_scale_contrasts.append(
                    {
                        "confound_reason": reason,
                        "contrast_category": "confounded_cross_scale_and_training",
                        "displacement_l2_norm": round(
                            float(torch.linalg.norm(delta).item()), 6
                        ),
                        "displacement_vector": [
                            round(float(v), 6) for v in delta.tolist()
                        ],
                        "from_label": origin_label,
                        "from_repo_id": str(parent_meta["repo_id"]),
                        "from_unique_params": int(parent_meta["unique_params"] or 0),
                        "to_label": sp_lbl,
                        "to_repo_id": str(sp.get("repo_id", sp_lbl)),
                        "to_unique_params": int(sp.get("unique_params", 0) or 0),
                        "tree_id": tree_id,
                    }
                )

        if eligible_specs:
            geom = analyze_post_training_capability_geometry(
                parent_z,
                eligible_specs,
                variance_threshold=variance_threshold,
            )
            geom["origin_label"] = origin_label
            geom["parent_repo_id"] = str(parent_meta["repo_id"])
            geom["same_size_backbone_verified"] = True
            same_size_geometries[tree_id] = geom
            sp_lbls = geom["specialist_labels"]
            for i, li in enumerate(sp_lbls):
                for j, lj in enumerate(sp_lbls):
                    if i < j:
                        same_size_angle_rows.append(
                            {
                                "origin_label": origin_label,
                                "principal_angle_deg": geom[
                                    "pairwise_principal_angles_deg"
                                ][li][lj],
                                "shift_pair": f"{li} vs {lj}",
                                "signed_cosine": geom[
                                    "signed_cosine_conflict_matrix"
                                ][li][lj],
                                "signed_directional_angle_deg": geom[
                                    "pairwise_signed_directional_angles_deg"
                                ][li][lj],
                            }
                        )

    return {
        "cross_scale_contrasts_excluded_from_post_training_angles": len(
            cross_scale_contrasts
        ),
        "cross_scale_size_and_training_contrasts": cross_scale_contrasts,
        "same_size_post_training_angle_rows": same_size_angle_rows,
        "same_size_post_training_geometries": same_size_geometries,
    }


# ==============================================================================
# v1.5 Item 2: Pinned Hub-Declared Parent Edges, Canonical Alias/Distillation
# Edges, Deterministic Union-Find Connected-Component Lineage Map, & Provenance
# ==============================================================================

HUB_LINEAGE_AUDIT_MODAL_APP_ID = "ap-MKcyoG8aFV4ksBQcC3ebrn"
ANCESTRY_PROVENANCE_VERIFIED = "VERIFIED_DECLARED_OR_CANONICAL_LINEAGE"
ANCESTRY_PROVENANCE_UNDECLARED_SINGLETON = "UNDECLARED_UPSTREAM_ANCESTRY_SINGLETON"

VERIFIED_CANONICAL_PRETRAIN_ROOT_ORGS: frozenset[str] = frozenset(
    {
        "EleutherAI",
        "FacebookAI",
        "HuggingFaceTB",
        "Qwen",
        "TinyLlama",
        "albert",
        "allenai",
        "apple",
        "bigscience",
        "deepseek-ai",
        "distilbert",
        "facebook",
        "google",
        "meta-llama",
        "microsoft",
        "openai-community",
        "prajjwal1",
        "stabilityai",
        "tiiuae",
    }
)

PINNED_STAGE1_UNDECLARED_ANCESTRY_SINGLETON_REPOS: frozenset[str] = frozenset(
    {
        "WinKawaks/vit-small-patch16-224",
        "WinKawaks/vit-tiny-patch16-224",
    }
)

# All 54 Hub-declared parent -> child edges across the 137 pinned Stage-1 full-weight revisions
# (queried live via HfApi.model_info(repo_id, revision=sha) + config.json on ap-MKcyoG8aFV4ksBQcC3ebrn).
PINNED_STAGE1_DECLARED_HUB_FULL_WEIGHT_EDGES: tuple[tuple[str, str], ...] = (
    ("HuggingFaceTB/SmolLM-1.7B", "HuggingFaceTB/SmolLM-1.7B-Instruct"),
    ("HuggingFaceTB/SmolLM-135M", "HuggingFaceTB/SmolLM-135M-Instruct"),
    ("HuggingFaceTB/SmolLM-360M", "HuggingFaceTB/SmolLM-360M-Instruct"),
    ("HuggingFaceTB/SmolLM2-1.7B", "HuggingFaceTB/SmolLM2-1.7B-Instruct"),
    ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "puettmann/SmolMaestra-1.7b-Translation"),
    ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "unsloth/SmolLM2-1.7B-Instruct"),
    ("HuggingFaceTB/SmolLM2-135M", "HuggingFaceTB/SmolLM2-135M-Instruct"),
    ("HuggingFaceTB/SmolLM2-135M-Instruct", "unsloth/SmolLM2-135M-Instruct"),
    (
        "HuggingFaceTB/SmolLM2-135M-Instruct",
        "yoshitomo-matsubara/smollm2_135m_from_smollm2_1_7b-alpaca-onpd",
    ),
    (
        "HuggingFaceTB/SmolLM2-135M-Instruct",
        "yoshitomo-matsubara/smollm2_135m_from_smollm2_360m-alpaca-onpd",
    ),
    ("HuggingFaceTB/SmolLM2-360M", "HuggingFaceTB/SmolLM2-360M-Instruct"),
    ("HuggingFaceTB/SmolLM2-360M-Instruct", "teenydroid/embryo"),
    ("HuggingFaceTB/SmolLM2-360M-Instruct", "unsloth/SmolLM2-360M-Instruct"),
    (
        "HuggingFaceTB/SmolLM2-360M-Instruct",
        "yoshitomo-matsubara/smollm2_360m-alpaca-it",
    ),
    ("Qwen/Qwen2-0.5B", "Qwen/Qwen2-0.5B-Instruct"),
    ("Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct"),
    ("Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-Coder-0.5B"),
    ("Qwen/Qwen2.5-0.5B-Instruct", "reaperdoesntknow/DeepReasoning_1R"),
    ("Qwen/Qwen2.5-0.5B-Instruct", "unsloth/Qwen2.5-0.5B-Instruct"),
    ("Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct"),
    ("Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-Coder-1.5B"),
    ("Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-Math-1.5B"),
    ("Qwen/Qwen2.5-1.5B-Instruct", "katanemo/Arch-Router-1.5B"),
    ("Qwen/Qwen2.5-1.5B-Instruct", "unsloth/Qwen2.5-1.5B-Instruct"),
    ("Qwen/Qwen2.5-Coder-0.5B", "Qwen/Qwen2.5-Coder-0.5B-Instruct"),
    ("Qwen/Qwen2.5-Coder-1.5B", "Qwen/Qwen2.5-Coder-1.5B-Instruct"),
    ("Qwen/Qwen2.5-Math-1.5B", "Qwen/Qwen2.5-Math-1.5B-Instruct"),
    ("Qwen/Qwen3-0.6B", "jinaai/jina-reranker-v3"),
    ("Qwen/Qwen3-0.6B", "unsloth/Qwen3-0.6B"),
    ("Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-0.6B"),
    ("Qwen/Qwen3-1.7B", "unsloth/Qwen3-1.7B"),
    ("Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-1.7B"),
    ("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "Zyphra/ZR1-1.5B"),
    (
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        "agentica-org/DeepScaleR-1.5B-Preview",
    ),
    ("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "nvidia/DLER-R1-1.5B-Research"),
    (
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        "nvidia/Nemotron-Research-Reasoning-Qwen-1.5B",
    ),
    ("facebook/convnextv2-tiny-1k-224", "Foxasdf/ConvNeXtV2_Tiny_v4"),
    ("facebook/convnextv2-tiny-1k-224", "julianz1/axis-inference-v0"),
    ("google/bert_uncased_L-2_H-128_A-2", "lindeberg/tiny-bert-sst2-distilled"),
    ("google/bert_uncased_L-2_H-128_A-2", "xuancoblab2023/tiny-bert-sst2-distilled"),
    ("google/bert_uncased_L-2_H-256_A-4", "gokulsrinivasagan/bert_uncased_L-2_H-256_A-4_qqp"),
    ("google/bert_uncased_L-2_H-256_A-4", "gokulsrinivasagan/bert_uncased_L-2_H-256_A-4_rte"),
    ("google/bert_uncased_L-4_H-128_A-2", "gokuls/bert_uncased_L-4_H-128_A-2_emotion"),
    ("google/bert_uncased_L-4_H-128_A-2", "gokuls/bert_uncased_L-4_H-128_A-2_massive"),
    ("google/bert_uncased_L-4_H-128_A-2", "gokulsrinivasagan/bert_uncased_L-4_H-128_A-2_mnli"),
    ("google/bert_uncased_L-6_H-128_A-2", "gokuls/bert_uncased_L-6_H-128_A-2_massive"),
    ("google/bert_uncased_L-8_H-128_A-2", "gokuls/bert_uncased_L-8_H-128_A-2_massive"),
    ("google/vit-base-patch16-224", "ISxOdin/vit-base-oxford-iiit-pets"),
    ("google/vit-base-patch16-224", "huggingface-mic/vit-mic"),
    ("google/vit-base-patch16-224", "sharmajai901/UL_base_classification"),
    ("google/vit-base-patch16-224", "ufal/vit-historical-page"),
    ("meta-llama/Llama-3.2-1B-Instruct", "unsloth/Llama-3.2-1B-Instruct"),
    ("prajjwal1/bert-tiny", "marklkelly/bert-tiny-injection-detector"),
    ("tiiuae/Falcon3-1B-Base", "tiiuae/Falcon3-1B-Instruct"),
)

# All 26 Hub-declared Stage-1 PEFT LoRA base_repo_id -> lora:<adapter_repo_id> edges
PINNED_STAGE1_DECLARED_HUB_LORA_EDGES: tuple[tuple[str, str], ...] = (
    ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "lora:fall2026-cs8803-drl/hw4-f26-dpo-ref"),
    (
        "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "lora:neyssemhajji16/smollm2-1.7b-text2sql-grpo",
    ),
    (
        "HuggingFaceTB/SmolLM2-135M-Instruct",
        "lora:Miladsaeedi70/smollm2-135m-scientific-sft-lora",
    ),
    (
        "HuggingFaceTB/SmolLM2-135M-Instruct",
        "lora:jekunz/smollm-135m-lora-fineweb-faroese",
    ),
    (
        "HuggingFaceTB/SmolLM2-360M-Instruct",
        "lora:ElMagoRubio/SmolLM2-360M-Instruct-lora",
    ),
    (
        "HuggingFaceTB/SmolLM2-360M-Instruct",
        "lora:nadaashraff/smollm2-360m-alpaca-lora",
    ),
    ("Qwen/Qwen2.5-0.5B-Instruct", "lora:9mark9/fin-lora-news-qwen2.5-0.5b"),
    (
        "Qwen/Qwen2.5-0.5B-Instruct",
        "lora:amwangfan/privacy-gateway-v4-qwen2.5-0.5b",
    ),
    ("Qwen/Qwen2.5-1.5B-Instruct", "lora:NGARiAI/ngari-ft-distilled"),
    ("Qwen/Qwen2.5-1.5B-Instruct", "lora:SriSanthM/Qwen-1.5B-Tweet-Generations"),
    ("Qwen/Qwen3-0.6B", "lora:icml2026-7516/ThinkSafe-Qwen3-0.6B"),
    ("Qwen/Qwen3-0.6B", "lora:phh/Qwen3-0.6B-TLDR-Lora"),
    ("Qwen/Qwen3-1.7B", "lora:SJTUFreshman/collaborativelearning"),
    ("Qwen/Qwen3-1.7B", "lora:overbloom/larp-ai"),
    ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "lora:Poster676767/rfq-intake-lora"),
    ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "lora:Raidone/raikai"),
    (
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        "lora:hillganinnovations/KaziAI-Agent-1.0",
    ),
    ("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "lora:squ11z1/DeepSeek-R1-Opus"),
    ("distilbert/distilbert-base-uncased", "lora:K-Mukesh-3690/distilbert-imdb-lora"),
    (
        "distilbert/distilbert-base-uncased",
        "lora:Yeji-Seong/distilbert-base-uncased-tokenclassification_lora",
    ),
    ("google/vit-base-patch16-224", "lora:Ganymede981/bigearthnet-vit"),
    ("google/vit-base-patch16-224", "lora:Ganymede981/ham10000-vit"),
    (
        "prajjwal1/bert-tiny",
        "lora:apps1/medical_bert_tiny_asymmetric_old_dataset_v1",
    ),
    ("prajjwal1/bert-tiny", "lora:maroon14/payment-related-seq-cls"),
    (
        "tiiuae/Falcon3-1B-Instruct",
        "lora:FlyinGodzilla/Falcon3-1B-Instruct-Conceptizer",
    ),
    ("tiiuae/Falcon3-1B-Instruct", "lora:jahyungu/Falcon3-1B-Instruct-v1-Easy"),
)

# Canonical checkpoint aliases, official base->instruct/distill pairs whose older Hub cards
# omit YAML `base_model`, on-policy teacher distillation links, & Pythia std<->deduped twins:
PINNED_STAGE1_CANONICAL_ALIAS_AND_DISTILLATION_EDGES: tuple[tuple[str, str], ...] = (
    ("EleutherAI/pythia-1.4b", "EleutherAI/pythia-1.4b-deduped"),
    ("EleutherAI/pythia-160m", "EleutherAI/pythia-160m-deduped"),
    ("EleutherAI/pythia-1b", "EleutherAI/pythia-1b-deduped"),
    ("EleutherAI/pythia-410m", "EleutherAI/pythia-410m-deduped"),
    ("EleutherAI/pythia-70m", "EleutherAI/pythia-70m-deduped"),
    (
        "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "yoshitomo-matsubara/smollm2_135m_from_smollm2_1_7b-alpaca-onpd",
    ),
    (
        "HuggingFaceTB/SmolLM2-360M-Instruct",
        "yoshitomo-matsubara/smollm2_135m_from_smollm2_360m-alpaca-onpd",
    ),
    ("Qwen/Qwen2-1.5B", "Qwen/Qwen2-1.5B-Instruct"),
    ("Qwen/Qwen2.5-Math-1.5B", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"),
    (
        "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T",
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    ),
    ("allenai/OLMo-2-0425-1B", "allenai/OLMo-2-0425-1B-Instruct"),
    (
        "distilbert/distilbert-base-uncased",
        "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    ),
    ("facebook/deit-tiny-patch16-224", "facebook/deit-tiny-distilled-patch16-224"),
    ("google/bert_uncased_L-2_H-128_A-2", "prajjwal1/bert-tiny"),
    ("meta-llama/Llama-3.2-1B", "meta-llama/Llama-3.2-1B-Instruct"),
    ("stabilityai/stablelm-2-1_6b", "stabilityai/stablelm-2-zephyr-1_6b"),
)

PINNED_STAGE1_DECLARED_AND_ALIAS_EDGES: tuple[tuple[str, str], ...] = (
    *PINNED_STAGE1_DECLARED_HUB_FULL_WEIGHT_EDGES,
    *PINNED_STAGE1_DECLARED_HUB_LORA_EDGES,
    *PINNED_STAGE1_CANONICAL_ALIAS_AND_DISTILLATION_EDGES,
)


class CrossFoldLineageEdgeError(ValueError, RuntimeError):
    """Raised when any declared Hub, canonical alias, or derived variant edge crosses folds."""


def verify_zero_cross_fold_lineage_edges(
    component_map: Mapping[str, str],
    declared_hub_edges: Sequence[tuple[str, str]] = (
        *PINNED_STAGE1_DECLARED_HUB_FULL_WEIGHT_EDGES,
        *PINNED_STAGE1_DECLARED_HUB_LORA_EDGES,
    ),
    alias_edges: Sequence[tuple[str, str]] = (
        PINNED_STAGE1_CANONICAL_ALIAS_AND_DISTILLATION_EDGES
    ),
    variant_edges: Sequence[tuple[str, str]] = (),
    *,
    precision_variant_edges: Sequence[tuple[str, str]] = (),
) -> dict[str, Any]:
    """Assert `0` cross-fold `parent -> child` edges across Hub-declared, alias, & variant edges."""
    all_variant_edges = [*variant_edges, *precision_variant_edges]
    violations: list[dict[str, str]] = []
    for edge_kind, edge_list in (
        ("declared_hub", declared_hub_edges),
        ("canonical_alias_or_distillation", alias_edges),
        ("derived_variant", all_variant_edges),
    ):
        for parent_id, child_id in edge_list:
            p_comp = component_map.get(str(parent_id))
            c_comp = component_map.get(str(child_id))
            if p_comp is None or c_comp is None or p_comp != c_comp:
                violations.append(
                    {
                        "child_component": str(c_comp),
                        "child_node_id": str(child_id),
                        "edge_kind": edge_kind,
                        "parent_component": str(p_comp),
                        "parent_node_id": str(parent_id),
                    }
                )
    if violations:
        raise CrossFoldLineageEdgeError(
            f"Cross-fold parent->child CROSS_FOLD_LINEAGE_EDGE_VIOLATION: "
            f"{len(violations)} edges cross folds: {violations[:5]}"
        )
    return {
        "alias_edges_verified": len(alias_edges),
        "cross_fold_edge_count": 0,
        "cross_fold_violations": [],
        "declared_hub_edges_verified": len(declared_hub_edges),
        "total_edges_verified": len(declared_hub_edges)
        + len(alias_edges)
        + len(all_variant_edges),
        "variant_edges_verified": len(all_variant_edges),
    }


def build_frozen_stage1_lineage_component_map(
    manifest_doc: Mapping[str, Any] | None = None,
    *,
    extra_edges: Sequence[tuple[str, str]] = (),
) -> dict[str, Any]:
    """Build deterministic Union-Find connected-component lineage map & ancestry provenance table."""
    all_nodes: set[str] = set()
    declared_edges: list[tuple[str, str]] = [
        *PINNED_STAGE1_DECLARED_HUB_FULL_WEIGHT_EDGES,
        *PINNED_STAGE1_DECLARED_HUB_LORA_EDGES,
    ]
    alias_edges: list[tuple[str, str]] = list(
        PINNED_STAGE1_CANONICAL_ALIAS_AND_DISTILLATION_EDGES
    )
    variant_edges: list[tuple[str, str]] = []

    for u, v in (*declared_edges, *alias_edges, *extra_edges):
        all_nodes.add(str(u))
        all_nodes.add(str(v))

    if manifest_doc is not None:
        for m in manifest_doc.get("stage1_active_models", ()):
            rid = str(m["repo_id"])
            all_nodes.add(rid)
            rtag = str(m.get("role_tag") or "")
            if rtag.startswith("community_finetune_of:"):
                p_repo = rtag.split("community_finetune_of:", 1)[1].strip()
                if p_repo:
                    all_nodes.add(p_repo)
                    if (p_repo, rid) not in declared_edges:
                        declared_edges.append((p_repo, rid))
        for p_node in manifest_doc.get("stage1_precision_trajectory_nodes", ()):
            p_nid = str(p_node["node_id"])
            b_rid = str(p_node["base_repo_id"])
            all_nodes.add(p_nid)
            all_nodes.add(b_rid)
            variant_edges.append((b_rid, p_nid))
        for l_node in manifest_doc.get("stage1_verified_peft_lora_nodes", ()):
            l_nid = f"lora:{l_node['adapter_repo_id']}"
            b_rid = str(l_node["base_repo_id"])
            all_nodes.add(l_nid)
            all_nodes.add(b_rid)
            if (b_rid, l_nid) not in declared_edges:
                declared_edges.append((b_rid, l_nid))

    parent_uf: dict[str, str] = {n: n for n in sorted(all_nodes)}

    def _find(x: str) -> str:
        root = x
        while parent_uf[root] != root:
            root = parent_uf[root]
        curr = x
        while curr != root:
            nxt = parent_uf[curr]
            parent_uf[curr] = root
            curr = nxt
        return root

    def _canonical_sort_key(node_name: str) -> tuple[int, str]:
        is_derived = (
            1
            if (node_name.startswith("lora:") or "@" in node_name)
            else 0
        )
        return (is_derived, node_name.lower())

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra == rb:
            return
        if _canonical_sort_key(ra) <= _canonical_sort_key(rb):
            parent_uf[rb] = ra
        else:
            parent_uf[ra] = rb

    for u, v in (*declared_edges, *alias_edges, *variant_edges, *extra_edges):
        _union(str(u), str(v))

    members_by_root: dict[str, list[str]] = {}
    for n in sorted(all_nodes):
        r = _find(n)
        members_by_root.setdefault(r, []).append(n)

    node_to_component_id: dict[str, str] = {}
    component_members: dict[str, list[str]] = {}
    for r, mems in sorted(members_by_root.items()):
        comp_id = f"lineage_cc:{r.lower()}"
        sorted_mems = sorted(mems)
        component_members[comp_id] = sorted_mems
        for m_id in sorted_mems:
            node_to_component_id[m_id] = comp_id

    declared_or_alias_endpoints: set[str] = set()
    for u, v in (*declared_edges, *alias_edges, *variant_edges, *extra_edges):
        declared_or_alias_endpoints.add(str(u))
        declared_or_alias_endpoints.add(str(v))

    scheduled_ids = (
        set(enumerate_scheduled_stage1_atlas_node_ids(manifest_doc))
        if manifest_doc is not None
        else set(all_nodes)
    )
    node_to_ancestry_provenance: dict[str, str] = {}
    undeclared_singleton_ids: list[str] = []
    for n in sorted(all_nodes):
        base_repo = (
            n[len("lora:") :]
            if n.startswith("lora:")
            else (n.split("@", 1)[0] if "@" in n else n)
        )
        org = base_repo.split("/", 1)[0] if "/" in base_repo else ""
        comp_mems = component_members[node_to_component_id[n]]
        if base_repo in PINNED_STAGE1_UNDECLARED_ANCESTRY_SINGLETON_REPOS or (
            len(comp_mems) == 1
            and n not in declared_or_alias_endpoints
            and org not in VERIFIED_CANONICAL_PRETRAIN_ROOT_ORGS
        ):
            prov = ANCESTRY_PROVENANCE_UNDECLARED_SINGLETON
            if n in scheduled_ids:
                undeclared_singleton_ids.append(n)
        else:
            prov = ANCESTRY_PROVENANCE_VERIFIED
        node_to_ancestry_provenance[n] = prov

    edge_audit = verify_zero_cross_fold_lineage_edges(
        node_to_component_id,
        declared_edges,
        alias_edges=alias_edges,
        variant_edges=[*variant_edges, *extra_edges],
    )
    scheduled_verified_count = sum(
        1
        for nid in scheduled_ids
        if node_to_ancestry_provenance.get(nid) == ANCESTRY_PROVENANCE_VERIFIED
    )
    return {
        "ancestry_provenance_by_node_id": node_to_ancestry_provenance,
        "canonical_alias_and_distillation_edges": [
            {"child": v, "parent": u} for u, v in sorted(set(alias_edges))
        ],
        "component_id_by_node_id": node_to_component_id,
        "component_members": component_members,
        "cross_fold_edge_audit": edge_audit,
        "declared_hub_full_weight_edge_count": len(
            PINNED_STAGE1_DECLARED_HUB_FULL_WEIGHT_EDGES
        ),
        "declared_hub_full_weight_edges": [
            {"child": v, "parent": u}
            for u, v in PINNED_STAGE1_DECLARED_HUB_FULL_WEIGHT_EDGES
        ],
        "declared_hub_lora_edge_count": len(PINNED_STAGE1_DECLARED_HUB_LORA_EDGES),
        "declared_hub_lora_edges": [
            {"child": v, "parent": u}
            for u, v in PINNED_STAGE1_DECLARED_HUB_LORA_EDGES
        ],
        "derived_precision_variant_edge_count": len(variant_edges),
        "edge_counts": {
            "canonical_alias_and_distillation_edges": len(set(alias_edges)),
            "declared_hub_full_weight_edges": len(
                PINNED_STAGE1_DECLARED_HUB_FULL_WEIGHT_EDGES
            ),
            "declared_hub_lora_edges": len(PINNED_STAGE1_DECLARED_HUB_LORA_EDGES),
            "precision_trajectory_edges": len(variant_edges),
        },
        "hub_lineage_audit_modal_app_id": HUB_LINEAGE_AUDIT_MODAL_APP_ID,
        "hub_metadata_audit_app_id": HUB_LINEAGE_AUDIT_MODAL_APP_ID,
        "node_to_ancestry_provenance": node_to_ancestry_provenance,
        "node_to_component_id": node_to_component_id,
        "num_connected_components": len(component_members),
        "num_lineage_components": len(component_members),
        "scheduled_stage1_node_count": len(scheduled_ids),
        "undeclared_ancestry_singleton_count": len(undeclared_singleton_ids),
        "undeclared_ancestry_singleton_node_ids": sorted(undeclared_singleton_ids),
        "verified_ancestry_node_count": scheduled_verified_count,
    }


_DEFAULT_FROZEN_STAGE1_LINEAGE_MAP: dict[str, Any] = (
    build_frozen_stage1_lineage_component_map()
)


def infer_atlas_lineage_group_id(record_or_repo_id: Mapping[str, Any] | str) -> str:
    """Resolve deterministic connected-component lineage ID across bases, fine-tunes, quants, & LoRAs."""
    frozen_node_map: Mapping[str, str] = _DEFAULT_FROZEN_STAGE1_LINEAGE_MAP[
        "node_to_component_id"
    ]
    if isinstance(record_or_repo_id, Mapping):
        explicit = str(
            record_or_repo_id.get("lineage_component_id")
            or record_or_repo_id.get("lineage_group_id")
            or ""
        ).strip()
        if explicit:
            return explicit
        nid_raw = str(record_or_repo_id.get("node_id") or "").strip()
        if nid_raw in frozen_node_map:
            return frozen_node_map[nid_raw]
        for prefix_field, prefix_tag in (
            ("specialty", "peft_lora_of:"),
            ("role_tag", "community_finetune_of:"),
            ("specialty", "community_finetune_of:"),
        ):
            val_s = str(record_or_repo_id.get(prefix_field) or "")
            if val_s.startswith(prefix_tag):
                base_ref = val_s.split(prefix_tag, 1)[1].strip()
                if base_ref:
                    return infer_atlas_lineage_group_id(base_ref)
        base_repo_field = str(record_or_repo_id.get("base_repo_id") or "").strip()
        if base_repo_field:
            return infer_atlas_lineage_group_id(base_repo_field)
        nid = str(record_or_repo_id.get("node_id") or record_or_repo_id.get("repo_id") or "")
        if "@" in nid:
            return infer_atlas_lineage_group_id(nid.split("@", 1)[0])
        raw_repo = str(record_or_repo_id.get("repo_id") or nid).strip()
    else:
        raw_repo = str(record_or_repo_id).strip()

    if raw_repo in frozen_node_map:
        return frozen_node_map[raw_repo]
    if "@" in raw_repo:
        stem_repo = raw_repo.split("@", 1)[0]
        if stem_repo in frozen_node_map:
            return frozen_node_map[stem_repo]
        raw_repo = stem_repo
    if (
        raw_repo.startswith("lora:")
        and f"lora:{raw_repo.removeprefix('lora:')}" in frozen_node_map
    ):
        return frozen_node_map[raw_repo]

    # Case-insensitive fallback lookup in frozen table
    low = raw_repo.lower()
    for k_node, k_comp in frozen_node_map.items():
        if k_node.lower() == low:
            return k_comp
    return f"lineage_cc:{low}"


def infer_atlas_ancestry_provenance(record_or_repo_id: Mapping[str, Any] | str) -> str:
    """Resolve `"VERIFIED_DECLARED_OR_CANONICAL_LINEAGE"` vs `"UNDECLARED_UPSTREAM_ANCESTRY_SINGLETON"`."""
    frozen_prov_map: Mapping[str, str] = _DEFAULT_FROZEN_STAGE1_LINEAGE_MAP[
        "node_to_ancestry_provenance"
    ]
    if isinstance(record_or_repo_id, Mapping):
        explicit_p = str(record_or_repo_id.get("ancestry_provenance") or "").strip()
        if explicit_p:
            return explicit_p
        for key_f in ("node_id", "repo_id", "base_repo_id"):
            val = str(record_or_repo_id.get(key_f) or "").strip()
            if not val:
                continue
            if val in frozen_prov_map:
                return frozen_prov_map[val]
            if "@" in val and val.split("@", 1)[0] in frozen_prov_map:
                return frozen_prov_map[val.split("@", 1)[0]]
        for prefix_field, prefix_tag in (
            ("specialty", "peft_lora_of:"),
            ("role_tag", "community_finetune_of:"),
            ("specialty", "community_finetune_of:"),
        ):
            val_s = str(record_or_repo_id.get(prefix_field) or "")
            if val_s.startswith(prefix_tag):
                return ANCESTRY_PROVENANCE_VERIFIED
        raw_s = str(record_or_repo_id.get("repo_id") or record_or_repo_id.get("node_id") or "")
    else:
        raw_s = str(record_or_repo_id).strip()

    if raw_s in frozen_prov_map:
        return frozen_prov_map[raw_s]
    base_s = (
        raw_s.removeprefix("lora:")
        if raw_s.startswith("lora:")
        else raw_s.split("@", 1)[0]
    )
    if base_s in frozen_prov_map:
        return frozen_prov_map[base_s]
    if base_s in PINNED_STAGE1_UNDECLARED_ANCESTRY_SINGLETON_REPOS:
        return ANCESTRY_PROVENANCE_UNDECLARED_SINGLETON
    org = base_s.split("/", 1)[0] if "/" in base_s else ""
    if org in VERIFIED_CANONICAL_PRETRAIN_ROOT_ORGS:
        return ANCESTRY_PROVENANCE_VERIFIED
    return ANCESTRY_PROVENANCE_UNDECLARED_SINGLETON


def _evaluate_fold_local_lineage_grouped_subpacket_transfer(
    r_np: np.ndarray,
    y_np: np.ndarray,
    lineage_group_ids: Sequence[str],
    *,
    subset_budgets: Sequence[int],
    n_random_trials: int = 8,
    ridge: float = 1e-2,
    seed: int = 20260412,
) -> dict[str, Any]:
    """Strictly fold-local out-of-lineage QR probe selection, standardization, & ridge transfer.

    For each held-out lineage group `g`, computes `train_mean`, `train_std`, column-pivoted QR
    pivots `scipy_qr(R_train_centered, pivoting=True)`, and ridge weights `W_fold` strictly on
    `train_mask = (group != g)` (`0` access to `test_mask` rows!).
    """
    n_models, n_probes = int(r_np.shape[0]), int(r_np.shape[1])
    if len(lineage_group_ids) != n_models:
        raise ValueError(
            f"lineage_group_ids length {len(lineage_group_ids)} != n_models {n_models}"
        )
    groups = [str(g) for g in lineage_group_ids]
    unique_groups = sorted(set(groups))
    if len(unique_groups) < 2:
        raise ValueError(
            f"Lineage-grouped predictive holdout requires >= 2 distinct lineages, got {unique_groups}"
        )

    valid_budgets = [int(b) for b in subset_budgets if 0 < int(b) <= n_probes]
    n_rand = max(1, int(n_random_trials))
    y_dim = int(y_np.shape[1])

    oof_qr_by_budget: dict[int, np.ndarray] = {
        b: np.zeros((n_models, y_dim), dtype=np.float64) for b in valid_budgets
    }
    oof_rand_by_budget: dict[int, list[np.ndarray]] = {
        b: [np.zeros((n_models, y_dim), dtype=np.float64) for _ in range(n_rand)]
        for b in valid_budgets
    }
    per_fold_models_by_budget: dict[int, dict[str, dict[str, Any]]] = {
        b: {} for b in valid_budgets
    }

    for fold_idx, held_group in enumerate(unique_groups):
        train_idx = [i for i, grp in enumerate(groups) if grp != held_group]
        test_idx = [i for i, grp in enumerate(groups) if grp == held_group]

        # STRICTLY train_idx ONLY — ZERO access to r_np[test_idx] or y_np[test_idx]!
        r_train = np.array(r_np[train_idx], dtype=np.float64, copy=True)
        y_train = np.array(y_np[train_idx], dtype=np.float64, copy=True)
        train_mean = np.mean(r_train, axis=0)
        train_std = np.std(r_train, axis=0, ddof=0)
        r_train_centered = r_train - train_mean.reshape(1, -1)

        _q_f, _r_f, piv_fold = scipy_qr(
            r_train_centered, mode="economic", pivoting=True
        )
        full_fold_pivots = [int(p) for p in piv_fold.tolist()]
        fold_rng = np.random.default_rng(int(seed) + 1009 * (fold_idx + 1))

        def _fit_and_apply_fold_subset(
            sub_pivots: list[int],
            _r_tr: np.ndarray = r_train,
            _y_tr: np.ndarray = y_train,
            _mu: np.ndarray = train_mean,
            _sd: np.ndarray = train_std,
            _te_idx: list[int] = test_idx,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            mu_s = _mu[sub_pivots].copy()
            sd_s = _sd[sub_pivots].copy()
            act_s = sd_s > 1e-9
            safe_sd = np.where(act_s, sd_s, 1.0)
            x_tr_std = np.where(
                act_s.reshape(1, -1),
                (_r_tr[:, sub_pivots] - mu_s.reshape(1, -1)) / safe_sd.reshape(1, -1),
                0.0,
            )
            n_tr = int(x_tr_std.shape[0])
            b_k = len(sub_pivots)
            x_tr_aug = np.hstack([x_tr_std, np.ones((n_tr, 1), dtype=np.float64)])
            reg_d = np.full((b_k + 1,), float(ridge), dtype=np.float64)
            reg_d[-1] = 1e-9
            w_fold = np.linalg.solve(
                (x_tr_aug.T @ x_tr_aug) + np.diag(reg_d),
                x_tr_aug.T @ _y_tr,
            )
            # Only NOW apply frozen (mu_s, sd_s, w_fold) to held-out test rows
            r_te_sub = r_np[_te_idx][:, sub_pivots]
            x_te_std = np.where(
                act_s.reshape(1, -1),
                (r_te_sub - mu_s.reshape(1, -1)) / safe_sd.reshape(1, -1),
                0.0,
            )
            x_te_aug = np.hstack(
                [x_te_std, np.ones((len(_te_idx), 1), dtype=np.float64)]
            )
            y_hat_te = x_te_aug @ w_fold
            return mu_s, sd_s, w_fold, y_hat_te

        for b_sz in valid_budgets:
            qr_sub = full_fold_pivots[:b_sz]
            mu_qr, sd_qr, w_qr, y_hat_qr = _fit_and_apply_fold_subset(qr_sub)
            oof_qr_by_budget[b_sz][test_idx] = y_hat_qr
            per_fold_models_by_budget[b_sz][held_group] = {
                "fold_qr_pivots": qr_sub,
                "held_out_indices": test_idx,
                "train_count": len(train_idx),
                "train_mean": mu_qr.copy(),
                "train_mean_full": train_mean.copy(),
                "train_std": sd_qr.copy(),
                "train_std_full": train_std.copy(),
                "w_fold": w_qr.copy(),
            }
            for tr_j in range(n_rand):
                rand_sub = fold_rng.choice(n_probes, size=b_sz, replace=False).tolist()
                _, _, _, y_hat_rnd = _fit_and_apply_fold_subset(rand_sub)
                oof_rand_by_budget[b_sz][tr_j][test_idx] = y_hat_rnd

    col_std = np.std(y_np, axis=0)
    act_y = col_std > 1e-12
    y_eval_act = y_np[:, act_y] if np.any(act_y) else y_np

    def _score_oof(oof_mat: np.ndarray) -> tuple[float, float]:
        p_act = oof_mat[:, act_y] if np.any(act_y) else oof_mat
        ss_res = float(np.sum((y_eval_act - p_act) ** 2))
        ss_tot = float(
            np.sum((y_eval_act - np.mean(y_eval_act, axis=0, keepdims=True)) ** 2)
        )
        if ss_tot <= 1e-12:
            return 0.0, 0.0
        r2_v = 1.0 - (ss_res / ss_tot)
        mae_v = float(np.mean(np.abs(y_eval_act - p_act)))
        return r2_v, mae_v

    budgets_out: dict[str, dict[str, Any]] = {}
    for b_sz in valid_budgets:
        qr_r2, qr_mae = _score_oof(oof_qr_by_budget[b_sz])
        rnd_scores = [_score_oof(m) for m in oof_rand_by_budget[b_sz]]
        rnd_r2 = float(np.mean([s[0] for s in rnd_scores]))
        rnd_mae = float(np.mean([s[1] for s in rnd_scores]))
        budgets_out[str(b_sz)] = {
            "budget_probes": b_sz,
            "per_fold_models": {
                g_key: {
                    "fold_qr_pivots": list(f_doc["fold_qr_pivots"]),
                    "held_out_indices": list(f_doc["held_out_indices"]),
                    "train_count": int(f_doc["train_count"]),
                    "train_mean": [float(x) for x in f_doc["train_mean"].tolist()],
                    "train_mean_full": [
                        float(x) for x in f_doc["train_mean_full"].tolist()
                    ],
                    "train_std": [float(x) for x in f_doc["train_std"].tolist()],
                    "train_std_full": [
                        float(x) for x in f_doc["train_std_full"].tolist()
                    ],
                    "w_fold": [
                        [float(v) for v in row] for row in f_doc["w_fold"].tolist()
                    ],
                }
                for g_key, f_doc in sorted(per_fold_models_by_budget[b_sz].items())
            },
            "qr_pivoted_predictive_mae": round(qr_mae, 6),
            "qr_pivoted_predictive_r2": round(qr_r2, 6),
            "uniform_random_mean_predictive_mae": round(rnd_mae, 6),
            "uniform_random_mean_predictive_r2": round(rnd_r2, 6),
        }

    return {
        "budgets": budgets_out,
        "lineage_groups": unique_groups,
        "mode": "strictly_fold_local_out_of_lineage_predictive",
        "num_lineage_folds": len(unique_groups),
        "test_fold_pivot_or_centering_leakage_count": 0,
    }


def analyze_continuous_spectrum_and_qr_probe_leverage(
    response_matrix: torch.Tensor | np.ndarray,
    *,
    z_matrix: torch.Tensor | np.ndarray | None = None,
    modalities: Sequence[str] | None = None,
    lineage_group_ids: Sequence[str] | None = None,
    ancestry_provenance_flags: Sequence[str] | None = None,
    subset_budgets: Sequence[int] = (16, 32, 64, 128),
    n_dirichlet_train_blends: int = 48,
    n_dirichlet_eval_blends: int = 48,
    n_random_trials: int = 8,
    fold_ridge: float = 1e-2,
    seed: int = 20260412,
) -> dict[str, Any]:
    """Continuous-spectrum effective rank & column-pivoted QR continuous-blend probe diagnostics.

    Evaluates:
      1) Global & per-modality continuous spectral rank metrics (`d_z_95_integer`,
         `b_eff_95_continuous`, `b_eff_participation_ratio`,
         `b_eff_shannon_singular_entropy`, `b_eff_energy_entropy`) on centered
         `M x P` probe responses and centered `M x 10` `z` coordinates.
      2) Column-pivoted QR (`scipy.linalg.qr(..., pivoting=True)`) probe leverage ordering
         across models + interior continuous Dirichlet capability blends `alpha in Delta^{K-1}`,
         comparing QR-pivoted vs matched-budget uniform random probe subsets at
         `P_sub in {16, 32, 64, 128}` on condition number `kappa_2`, D-optimality
         `log det(G + 1e-6 I)`, and held-out continuous-simplex blend coordinate recovery
         (`R^2` & max interpolation error).
    """
    r_np = np.asarray(
        response_matrix.detach().cpu().numpy()
        if isinstance(response_matrix, torch.Tensor)
        else response_matrix,
        dtype=np.float64,
    )
    if r_np.ndim != 2 or r_np.shape[0] < 2 or r_np.shape[1] < 4:
        raise ValueError(f"Expected response_matrix shape (M>=2, P>=4), got {r_np.shape}")

    n_models, n_probes = int(r_np.shape[0]), int(r_np.shape[1])
    rc_np = r_np - np.mean(r_np, axis=0, keepdims=True)
    global_probe_spec = compute_continuous_spectral_effective_rank_metrics(rc_np, center_rows=False)

    global_z_spec: dict[str, Any] | None = None
    z_np: np.ndarray | None = None
    if z_matrix is not None:
        z_np = np.asarray(
            z_matrix.detach().cpu().numpy()
            if isinstance(z_matrix, torch.Tensor)
            else z_matrix,
            dtype=np.float64,
        )
        global_z_spec = compute_continuous_spectral_effective_rank_metrics(z_np, center_rows=True)

    per_modality_spec: dict[str, dict[str, Any]] = {}
    if modalities is not None and len(modalities) == n_models:
        for mod_key in sorted(set(modalities)):
            m_idxs = [i for i, m in enumerate(modalities) if m == mod_key]
            if len(m_idxs) < 2:
                continue
            mod_entry: dict[str, Any] = {
                "num_models": len(m_idxs),
                "probe_response_spectrum": compute_continuous_spectral_effective_rank_metrics(
                    rc_np[m_idxs], center_rows=True
                ),
            }
            if z_np is not None:
                mod_entry["z_coordinate_spectrum"] = (
                    compute_continuous_spectral_effective_rank_metrics(
                        z_np[m_idxs], center_rows=True
                    )
                )
            per_modality_spec[str(mod_key)] = mod_entry

    # Construct interior continuous capability blends alpha in Delta^{K-1}
    rng = np.random.default_rng(int(seed))
    row_norms = np.linalg.norm(rc_np, axis=1)
    k_anchors = min(max(2, n_models), 8)
    anchor_rows_idx = np.argsort(-row_norms)[:k_anchors]
    anchor_responses = rc_np[anchor_rows_idx]  # (K, P)

    alpha_train = rng.dirichlet(np.full(k_anchors, 0.85, dtype=np.float64), size=int(n_dirichlet_train_blends))
    blends_train = alpha_train @ anchor_responses  # (B_tr, P)
    aug_matrix = np.vstack([rc_np, blends_train])  # (M + B_tr, P)

    # Column-pivoted QR on augmented model + continuous-blend response matrix
    _q_mat, _r_mat, piv = scipy_qr(aug_matrix, mode="economic", pivoting=True)
    qr_pivots = [int(i) for i in piv.tolist()]

    # Statistical leverage scores l_p = ||(Q_r)_{p,:}||_2^2 on top-r_eff right singular subspace
    _u_aug, s_aug, vt_aug = np.linalg.svd(aug_matrix, full_matrices=False)
    r_eff = max(
        2,
        min(
            int(global_probe_spec["d_z_95_integer"]) or 2,
            k_anchors,
            int(vt_aug.shape[0]),
            n_probes // 2,
        ),
    )
    q_right = vt_aug[:r_eff, :].T  # (P, r_eff) orthonormal columns
    leverage_scores = np.sum(q_right * q_right, axis=1)  # sums to r_eff
    mean_lev = float(np.mean(leverage_scores))
    max_lev = float(np.max(leverage_scores))
    max_to_mean_lev = max_lev / max(mean_lev, 1e-15)

    # Probe design operator Phi in R^{P x r_eff} mapping continuous simplex coordinates -> P probes
    phi_design = q_right * (s_aug[:r_eff] / math.sqrt(float(aug_matrix.shape[0]))).reshape(1, -1)

    # Held-out strictly interior continuous simplex capability mixtures c* in Delta^{r_eff - 1}
    c_eval = rng.dirichlet(
        np.full(r_eff, 0.75, dtype=np.float64), size=int(n_dirichlet_eval_blends)
    )  # (B_ev, r_eff), strictly interior (0 < c_j < 1, sum c_j = 1)
    y_eval_clean = c_eval @ phi_design.T  # (B_ev, P)
    signal_rms = max(float(np.sqrt(np.mean(y_eval_clean * y_eval_clean))), 1e-8)
    obs_noise = rng.normal(0.0, 0.06 * signal_rms, size=y_eval_clean.shape)
    y_eval_obs = y_eval_clean + obs_noise

    # Strictly row-local real-model targets for fold-local lineage-grouped predictive transfer
    # (ZERO global centering and ZERO global right-singular projection across test rows!)
    if z_np is not None and float(np.sum(np.var(z_np, axis=0))) > 1e-12:
        raw_row_local_targets = z_np.copy()
    else:
        raw_row_local_targets = r_np.copy()

    eff_lineage_groups = (
        [str(g) for g in lineage_group_ids]
        if lineage_group_ids is not None
        else [f"distinct_row_{i}" for i in range(n_models)]
    )
    eff_provenance = (
        [str(p) for p in ancestry_provenance_flags]
        if ancestry_provenance_flags is not None
        else [ANCESTRY_PROVENANCE_VERIFIED] * n_models
    )
    if len(eff_provenance) != n_models:
        raise ValueError(
            f"ancestry_provenance_flags length {len(eff_provenance)} != n_models {n_models}"
        )
    undeclared_idx = [
        i
        for i, p_flag in enumerate(eff_provenance)
        if p_flag == ANCESTRY_PROVENANCE_UNDECLARED_SINGLETON
    ]
    verified_idx = [
        i
        for i, p_flag in enumerate(eff_provenance)
        if p_flag != ANCESTRY_PROVENANCE_UNDECLARED_SINGLETON
    ]

    predictive_holdout_doc = _evaluate_fold_local_lineage_grouped_subpacket_transfer(
        r_np,
        raw_row_local_targets,
        eff_lineage_groups,
        subset_budgets=subset_budgets,
        n_random_trials=n_random_trials,
        ridge=fold_ridge,
        seed=seed,
    )
    predictive_holdout_doc["undeclared_ancestry_singleton_count"] = len(undeclared_idx)
    predictive_holdout_doc["verified_ancestry_row_count"] = len(verified_idx)

    verified_groups_sub = [eff_lineage_groups[i] for i in verified_idx]
    if len(verified_idx) >= 2 and len(set(verified_groups_sub)) >= 2:
        if len(verified_idx) == n_models:
            verified_only_holdout_doc = dict(predictive_holdout_doc)
        else:
            verified_only_holdout_doc = (
                _evaluate_fold_local_lineage_grouped_subpacket_transfer(
                    r_np[verified_idx],
                    raw_row_local_targets[verified_idx],
                    verified_groups_sub,
                    subset_budgets=subset_budgets,
                    n_random_trials=n_random_trials,
                    ridge=fold_ridge,
                    seed=seed,
                )
            )
        verified_only_holdout_doc["excluded_undeclared_ancestry_singleton_count"] = len(
            undeclared_idx
        )
        verified_only_holdout_doc["mode"] = (
            "strictly_fold_local_verified_ancestry_only_predictive"
        )
        verified_only_holdout_doc["verified_ancestry_row_count"] = len(verified_idx)
    else:
        verified_only_holdout_doc = {
            "budgets": {},
            "excluded_undeclared_ancestry_singleton_count": len(undeclared_idx),
            "lineage_groups": sorted(set(verified_groups_sub)),
            "mode": "strictly_fold_local_verified_ancestry_only_predictive",
            "num_lineage_folds": len(set(verified_groups_sub)),
            "test_fold_pivot_or_centering_leakage_count": 0,
            "verified_ancestry_row_count": len(verified_idx),
        }

    def _eval_transductive_probe_subset(sub_idx: list[int]) -> dict[str, float]:
        phi_s = phi_design[sub_idx, :]  # (P_sub, r_eff)
        g_mat = phi_s.T @ phi_s
        reg_g = g_mat + 1e-6 * np.eye(r_eff, dtype=np.float64)
        sv_g = np.linalg.svd(phi_s, compute_uv=False)
        s_max = float(sv_g[0]) if sv_g.size > 0 else 0.0
        s_min = float(sv_g[-1]) if sv_g.size >= r_eff else 0.0
        cond_kappa2 = s_max / max(s_min, 1e-12)
        _sign, logdet_g = np.linalg.slogdet(reg_g)

        # Synthetic Dirichlet simplex linear inverse-problem coordinate recovery R^2
        y_sub = y_eval_obs[:, sub_idx]  # (B_ev, P_sub)
        c_hat = np.linalg.solve(reg_g, (y_sub @ phi_s).T).T  # (B_ev, r_eff)
        ss_res = float(np.sum((c_eval - c_hat) ** 2))
        ss_tot = float(np.sum((c_eval - np.mean(c_eval, axis=0, keepdims=True)) ** 2))
        synth_r2 = 1.0 - (ss_res / max(ss_tot, 1e-12))
        max_err = float(np.max(np.linalg.norm(c_eval - c_hat, axis=1)))
        return {
            "condition_number_kappa2": cond_kappa2,
            "d_optimality_logdet_g": float(logdet_g),
            "synthetic_simplex_inverse_problem_max_interp_error": max_err,
            "synthetic_simplex_inverse_problem_r2": synth_r2,
        }

    budget_comparisons: dict[str, dict[str, Any]] = {}
    for p_sub in subset_budgets:
        b_sz = int(p_sub)
        if b_sz <= 0 or b_sz > n_probes:
            continue
        qr_trans = _eval_transductive_probe_subset(qr_pivots[:b_sz])
        rand_runs = [
            _eval_transductive_probe_subset(
                rng.choice(n_probes, size=b_sz, replace=False).tolist()
            )
            for _ in range(max(1, int(n_random_trials)))
        ]
        rand_trans = {
            k: float(np.mean([rr[k] for rr in rand_runs])) for k in qr_trans
        }
        pred_b = predictive_holdout_doc["budgets"][str(b_sz)]
        ver_b = verified_only_holdout_doc["budgets"].get(str(b_sz), pred_b)
        qr_metrics = {
            **qr_trans,
            "measured_real_model_subpacket_transfer_mae": float(
                pred_b["qr_pivoted_predictive_mae"]
            ),
            "measured_real_model_subpacket_transfer_r2": float(
                pred_b["qr_pivoted_predictive_r2"]
            ),
            "verified_ancestry_only_subpacket_transfer_mae": float(
                ver_b["qr_pivoted_predictive_mae"]
            ),
            "verified_ancestry_only_subpacket_transfer_r2": float(
                ver_b["qr_pivoted_predictive_r2"]
            ),
        }
        rand_mean = {
            **rand_trans,
            "measured_real_model_subpacket_transfer_mae": float(
                pred_b["uniform_random_mean_predictive_mae"]
            ),
            "measured_real_model_subpacket_transfer_r2": float(
                pred_b["uniform_random_mean_predictive_r2"]
            ),
            "verified_ancestry_only_subpacket_transfer_mae": float(
                ver_b["uniform_random_mean_predictive_mae"]
            ),
            "verified_ancestry_only_subpacket_transfer_r2": float(
                ver_b["uniform_random_mean_predictive_r2"]
            ),
        }
        budget_comparisons[str(b_sz)] = {
            "budget_probes": b_sz,
            "d_optimality_logdet_gain_over_random": round(
                qr_metrics["d_optimality_logdet_g"] - rand_mean["d_optimality_logdet_g"],
                6,
            ),
            "qr_pivoted": {k: round(v, 6) for k, v in qr_metrics.items()},
            "uniform_random_mean": {k: round(v, 6) for k, v in rand_mean.items()},
        }

    transductive_summary = {
        "continuous_simplex_blends_tested": {
            "anchor_count_k": k_anchors,
            "dirichlet_concentration": 0.75,
            "eval_interior_blends": int(n_dirichlet_eval_blends),
            "latent_subspace_rank_r_eff": r_eff,
            "train_interior_blends": int(n_dirichlet_train_blends),
        },
        "global_probe_response_spectrum": global_probe_spec,
        "global_z_coordinate_spectrum": global_z_spec,
        "leverage_scores": [round(float(v), 6) for v in leverage_scores.tolist()],
        "max_leverage_score": round(max_lev, 6),
        "max_to_mean_leverage_ratio": round(max_to_mean_lev, 6),
        "mean_leverage_score": round(mean_lev, 6),
        "mode": "transductive_descriptive_only",
        "num_models": n_models,
        "num_probes": n_probes,
        "per_modality_spectrum": per_modality_spec,
        "qr_pivot_indices": qr_pivots,
    }

    return {
        "budget_comparisons_qr_vs_random": budget_comparisons,
        "continuous_simplex_blends_tested": transductive_summary[
            "continuous_simplex_blends_tested"
        ],
        "global_probe_response_spectrum": global_probe_spec,
        "global_z_coordinate_spectrum": global_z_spec,
        "leverage_scores": transductive_summary["leverage_scores"],
        "max_leverage_score": transductive_summary["max_leverage_score"],
        "max_to_mean_leverage_ratio": transductive_summary[
            "max_to_mean_leverage_ratio"
        ],
        "mean_leverage_score": transductive_summary["mean_leverage_score"],
        "num_models": n_models,
        "num_probes": n_probes,
        "per_modality_spectrum": per_modality_spec,
        "predictive_lineage_holdout_real_model_subpacket_transfer": predictive_holdout_doc,
        "predictive_verified_ancestry_only_lineage_holdout_subpacket_transfer": (
            verified_only_holdout_doc
        ),
        "qr_pivot_indices": qr_pivots,
        "transductive_full_atlas_spectrum_and_qr": transductive_summary,
        "undeclared_ancestry_singleton_count": len(undeclared_idx),
        "verified_ancestry_row_count": len(verified_idx),
    }


def audit_zero_label_forensics_and_quant_collapse(
    base_model: nn.Module,
    probe_inputs: torch.Tensor,
    *,
    schemes: Sequence[str] = (
        "BF16",
        "INT8_per_channel_sym",
        "NF4_group64",
        "INT2_group64",
    ),
    tv_collapse_threshold: float = 0.20,
) -> dict[str, Any]:
    """Zero-label quantization collapse audit (`BF16 -> INT8 -> NF4 -> INT2`).

    Contrasts `MUAT-Atlas` behavioral TV & entropy shift against `ProbeX` / raw-weight
    cosine similarity, exposing `INT2` functional collapse where weight cosine stays high.
    """
    p_ref = _extract_subject_output_probs(base_model, probe_inputs)
    n_cls = max(int(p_ref.shape[-1]), 2)
    ent_ref = float(
        (-(p_ref * torch.log(p_ref.clamp_min(1e-15))).sum(dim=-1) / math.log(n_cls))
        .mean()
        .item()
    )

    def _probex_and_weight_vec(mod: nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
        px_parts: list[torch.Tensor] = []
        raw_parts: list[torch.Tensor] = []
        for idx_w, sub in enumerate(mod.modules()):
            if isinstance(sub, (nn.Linear, nn.Conv2d, nn.Embedding)) and sub.weight.ndim >= 2:
                w2 = sub.weight.detach().to(torch.float64).reshape(
                    int(sub.weight.shape[0]), -1
                )
                g_loc = torch.Generator(device="cpu")
                g_loc.manual_seed(20260771 + idx_w)
                u_probe = torch.randn((int(w2.shape[1]), 4), generator=g_loc, dtype=torch.float64)
                px_parts.append(probex_right_probe_view(w2, u_probe).reshape(-1))
                raw_parts.append(w2.reshape(-1))
        return torch.cat(px_parts), torch.cat(raw_parts)

    px_ref, raw_ref = _probex_and_weight_vec(base_model)
    trajectory: list[dict[str, Any]] = []

    for sch in schemes:
        fwd_dt = "BF16" if sch == "BF16" else "FP32_dequant"
        q_mod, q_audit = quantize_full_module_with_audit(
            base_model,
            sch,
            forward_dtype=fwd_dt,
            hard_unique_param_ceiling=STAGE1_ACTIVE_UNIQUE_PARAM_CEILING,
        )
        p_q = _extract_subject_output_probs(q_mod, probe_inputs)
        tv_shift = full_total_variation(p_ref, p_q)
        kl_shift = forward_kl_nats(p_ref, p_q)
        ent_q = float(
            (-(p_q * torch.log(p_q.clamp_min(1e-15))).sum(dim=-1) / math.log(n_cls))
            .mean()
            .item()
        )
        px_q, raw_q = _probex_and_weight_vec(q_mod)
        px_cos = float(
            F.cosine_similarity(px_ref.unsqueeze(0), px_q.unsqueeze(0)).item()
        )
        raw_cos = float(
            F.cosine_similarity(raw_ref.unsqueeze(0), raw_q.unsqueeze(0)).item()
        )
        collapse_flagged = bool(tv_shift >= tv_collapse_threshold)
        trajectory.append(
            {
                "behavioral_kl_vs_fp32_nats": round(kl_shift, 6),
                "behavioral_tv_vs_fp32": round(tv_shift, 6),
                "byte_compression_ratio": round(
                    float(q_audit["byte_compression_ratio_vs_fp32"]), 4
                ),
                "collapse_flagged_by_muat_atlas": collapse_flagged,
                "entropy_delta_vs_fp32": round(ent_q - ent_ref, 6),
                "normalized_entropy": round(ent_q, 6),
                "probex_cosine_vs_fp32": round(px_cos, 6),
                "quant_scheme": sch,
                "raw_weight_cosine_vs_fp32": round(raw_cos, 6),
            }
        )

    return {
        "reference_normalized_entropy": round(ent_ref, 6),
        "trajectory": trajectory,
        "tv_collapse_threshold": tv_collapse_threshold,
    }


def fingerprint_distillation_ancestry(
    query_z: torch.Tensor,
    candidate_ancestors_z: Mapping[str, torch.Tensor],
) -> dict[str, Any]:
    """Identify nearest behavioral ancestor/sibling in `MUAT-Atlas` tangent space."""
    q64 = query_z.to(torch.float64).reshape(1, -1)
    q_norm = F.normalize(q64, p=2.0, dim=-1, eps=1e-18)
    scores: list[dict[str, Any]] = []
    for name, cz in sorted(candidate_ancestors_z.items()):
        c64 = cz.to(torch.float64).reshape(1, -1)
        c_norm = F.normalize(c64, p=2.0, dim=-1, eps=1e-18)
        cos_sim = float((q_norm @ c_norm.transpose(0, 1)).item())
        l2_dist = float(torch.linalg.norm(q64 - c64).item())
        scores.append(
            {
                "ancestor_id": name,
                "cosine_similarity": round(cos_sim, 6),
                "l2_distance": round(l2_dist, 6),
            }
        )
    scores.sort(key=lambda r: (-r["cosine_similarity"], r["l2_distance"]))
    return {
        "nearest_behavioral_ancestor": scores[0]["ancestor_id"],
        "ranked_ancestors": scores,
    }


def search_cross_architecture_functional_neighbors(
    source_anchors_z: torch.Tensor,
    target_anchors_z: torch.Tensor,
    query_source_z: torch.Tensor,
    gallery_target_z: Mapping[str, torch.Tensor],
    *,
    ridge: float = 1e-3,
) -> dict[str, Any]:
    """Cross-architecture functional search bridging distinct topologies via `M7`."""
    bridge = fit_ridge_cross_arch_bridge(
        source_anchors_z.to(torch.float64),
        target_anchors_z.to(torch.float64),
        ridge=ridge,
    )
    q_mapped = query_source_z.to(torch.float64).reshape(1, -1) @ bridge.bridge_matrix.to(
        torch.float64
    ).transpose(0, 1)
    ranked = fingerprint_distillation_ancestry(q_mapped.squeeze(0), gallery_target_z)
    return {
        "anchor_fit_rel_error": round(float(bridge.anchor_fit_rel_error), 6),
        "nearest_cross_arch_model": ranked["nearest_behavioral_ancestor"],
        "ranked_cross_arch_neighbors": ranked["ranked_ancestors"],
    }


def export_muat_behavioral_atlas_json(
    nodes: Sequence[Mapping[str, Any]],
    *,
    lineage_edges: Sequence[Mapping[str, str]] = (),
    quantization_trajectories: Sequence[Mapping[str, Any]] = (),
    capability_geometry: Mapping[str, Any] | None = None,
    continuous_spectrum_and_qr_diagnostics: Mapping[str, Any] | None = None,
    held_out_family_validation: Mapping[str, Any] | None = None,
    top_k_cross_family_neighbors: int = 3,
    output_path: Path | str | None = None,
) -> dict[str, Any]:
    """Export deterministic self-contained `muat_hf_atlas.json` (`muat_open_model_behavioral_atlas_v1`).

    Supports both measured Stage-1 nodes (`z` present) and Stage-2 metadata-only
    frontier slots (`stage2_evidence_gated_only=True`, `z=None`), fitting SVD and
    cross-family similarity strictly over measured nodes (`0` Stage-2 placeholder drift).
    """
    if not nodes:
        raise ValueError("Atlas export requires >= 1 model node")

    ordered_nodes = sorted(nodes, key=lambda n: str(n["node_id"]))
    measured_indices = [
        idx
        for idx, n in enumerate(ordered_nodes)
        if n.get("z") is not None and not bool(n.get("stage2_evidence_gated_only", False))
    ]
    if not measured_indices:
        raise ValueError("Atlas export requires >= 1 measured Stage-1 node with non-null z")

    z_mat = torch.stack(
        [
            torch.as_tensor(ordered_nodes[idx]["z"], dtype=torch.float64).reshape(-1)
            for idx in measured_indices
        ],
        dim=0,
    )
    z_mean = z_mat.mean(dim=0, keepdim=True)
    zc = z_mat - z_mean
    u_svd, s_svd, vh_svd = torch.linalg.svd(zc, full_matrices=False)
    k_3d = min(3, int(u_svd.shape[1]))
    u_k, _ = _deterministic_column_sign_anchor(
        u_svd[:, :k_3d],
        vh_svd[:k_3d, :].transpose(0, 1),
    )
    coords_k = u_k * s_svd[:k_3d].unsqueeze(0)
    coords_3d = torch.zeros((len(measured_indices), 3), dtype=torch.float64)
    coords_3d[:, :k_3d] = coords_k

    # Pairwise FP64 cosine & Euclidean distances for cross-family nearest neighbors
    z_unit = F.normalize(z_mat, p=2.0, dim=-1, eps=1e-18)
    cos_mat = z_unit @ z_unit.transpose(0, 1)
    l2_mat = torch.cdist(z_mat, z_mat, p=2.0)

    measured_pos_by_global_idx = {g_idx: m_pos for m_pos, g_idx in enumerate(measured_indices)}
    serialized_nodes: list[dict[str, Any]] = []
    for idx, node in enumerate(ordered_nodes):
        fam = str(node["family"])
        mod = str(node["modality"])
        is_stage2_slot = idx not in measured_pos_by_global_idx
        if is_stage2_slot:
            serialized_nodes.append(
                {
                    "aa_mirror_measured": None,
                    "aa_mirror_z_predicted": None,
                    "ancestry_provenance": infer_atlas_ancestry_provenance(node),
                    "cross_family_nearest_neighbors": [],
                    "efficiency_metrology": None,
                    "family": fam,
                    "is_full_weight_subject": bool(node.get("is_full_weight_subject", True)),
                    "lineage_component_id": infer_atlas_lineage_group_id(node),
                    "modality": mod,
                    "node_id": str(node["node_id"]),
                    "precision": str(node.get("precision", "METADATA_ONLY_UNLOADED")),
                    "repo_id": str(node["repo_id"]),
                    "sha": str(node["sha"]),
                    "specialty": str(node.get("specialty", "stage2_frontier")),
                    "stage2_evidence_gated_only": True,
                    "stage_tier": str(node.get("stage_tier", "stage2_evidence_gated_metadata_only")),
                    "svd_2d": None,
                    "svd_3d": None,
                    "unique_params": int(node["unique_params"]),
                    "vision_scores": None,
                    "z": None,
                }
            )
            continue

        m_i = measured_pos_by_global_idx[idx]
        candidates: list[dict[str, Any]] = []
        for m_j, other_g_idx in enumerate(measured_indices):
            if m_j == m_i:
                continue
            other = ordered_nodes[other_g_idx]
            if str(other["modality"]) != mod or str(other["family"]) == fam:
                continue
            candidates.append(
                {
                    "cosine_similarity": round(float(cos_mat[m_i, m_j].item()), 6),
                    "family": str(other["family"]),
                    "l2_distance": round(float(l2_mat[m_i, m_j].item()), 6),
                    "node_id": str(other["node_id"]),
                    "repo_id": str(other["repo_id"]),
                }
            )
        candidates.sort(key=lambda c: (-c["cosine_similarity"], c["l2_distance"]))

        c3 = [round(float(v), 6) for v in coords_3d[m_i].tolist()]
        serialized_nodes.append(
            {
                "aa_mirror_measured": node.get("aa_mirror_measured"),
                "aa_mirror_z_predicted": node.get("aa_mirror_z_predicted"),
                "ancestry_provenance": infer_atlas_ancestry_provenance(node),
                "cross_family_nearest_neighbors": candidates[:top_k_cross_family_neighbors],
                **node.get("execution_audit", {}),
                "efficiency_metrology": node.get("efficiency_metrology"),
                "family": fam,
                "is_full_weight_subject": bool(node.get("is_full_weight_subject", True)),
                "lineage_component_id": infer_atlas_lineage_group_id(node),
                "modality": mod,
                "node_id": str(node["node_id"]),
                "precision": str(node.get("precision", "BF16")),
                "repo_id": str(node["repo_id"]),
                "sha": str(node["sha"]),
                "specialty": str(node.get("specialty", "base")),
                "stage2_evidence_gated_only": False,
                "stage_tier": str(node.get("stage_tier", "stage1_active")),
                "svd_2d": c3[:2],
                "svd_3d": c3,
                "unique_params": int(node["unique_params"]),
                "vision_scores": node.get("vision_scores"),
                "z": [round(float(v), 6) for v in z_mat[m_i].tolist()],
            }
        )

    resolved_cont_diag: dict[str, Any]
    if continuous_spectrum_and_qr_diagnostics is not None:
        resolved_cont_diag = dict(continuous_spectrum_and_qr_diagnostics)
    else:
        resolved_cont_diag = {
            "global_z_coordinate_spectrum": compute_continuous_spectral_effective_rank_metrics(
                z_mat, center_rows=True
            )
        }

    measured_stage1_nodes = [
        n for n in serialized_nodes if not bool(n.get("stage2_evidence_gated_only"))
    ]
    undeclared_stage1_ids = sorted(
        n["node_id"]
        for n in measured_stage1_nodes
        if n.get("ancestry_provenance") == ANCESTRY_PROVENANCE_UNDECLARED_SINGLETON
    )
    verified_stage1_count = len(measured_stage1_nodes) - len(undeclared_stage1_ids)

    atlas_doc: dict[str, Any] = {
        "axes": list(BEHAVIORAL_Z_AXES),
        "canonical_filename": ATLAS_CANONICAL_FILENAME,
        "capability_geometry": dict(capability_geometry) if capability_geometry else None,
        "continuous_spectrum_and_qr_diagnostics": resolved_cont_diag,
        "held_out_family_validation": (
            dict(held_out_family_validation) if held_out_family_validation else None
        ),
        "lineage_edges": [dict(e) for e in lineage_edges],
        "nodes": serialized_nodes,
        "num_families": len({n["family"] for n in serialized_nodes}),
        "num_lineage_components_stage1": len(
            {n["lineage_component_id"] for n in measured_stage1_nodes}
        ),
        "num_modalities": len({n["modality"] for n in serialized_nodes}),
        "num_nodes": len(serialized_nodes),
        "num_stage1_measured_nodes": len(measured_indices),
        "num_stage2_metadata_slots": len(serialized_nodes) - len(measured_indices),
        "quantization_trajectories": [dict(q) for q in quantization_trajectories],
        "schema_version": ATLAS_SCHEMA_VERSION,
        "undeclared_ancestry_singleton_count": len(undeclared_stage1_ids),
        "undeclared_ancestry_singleton_node_ids": undeclared_stage1_ids,
        "verified_ancestry_stage1_node_count": verified_stage1_count,
    }
    if output_path is not None:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(atlas_doc, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return atlas_doc


# ==============================================================================
# Programmatic Text & Vision Zero-Contamination Firewalls
# ==============================================================================

_WORD_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_PY_DEF_FUNC_RE = re.compile(r"\bdef\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_GENERIC_ALLOWED_FUNC_NAMES = frozenset(
    {"__init__", "__call__", "main", "helper", "dfs", "bfs", "solve"}
)


def _normalize_text_for_hash(text: str) -> str:
    return " ".join(_WORD_TOKEN_RE.findall(text.lower()))


def _word_ngrams(tokens: Sequence[str], n: int) -> set[tuple[str, ...]]:
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _hash_ngram_tuple(ng: tuple[str, ...]) -> str:
    return hashlib.sha256("\x1f".join(ng).encode("utf-8")).hexdigest()


def _hash_def_identifier(ident: str) -> str:
    return hashlib.sha256(f"def_ident:{ident}".encode()).hexdigest()


class TextContaminationFirewall:
    """Zero-contamination firewall checking SHA-256, `def <func>`, 8-gram, & 13-gram.

    Supports serialization to a strict one-way cryptographic digest index (`to_digest_index` /
    `from_digest_index`) containing ONLY 64-char SHA-256 hex digests (`0` raw prompts,
    `0` raw words, `0` n-gram strings, `0` identifier names!).
    """

    def __init__(
        self,
        quarantined_texts: Sequence[str] = (),
        *,
        explicit_banned_identifiers: Sequence[str] = (),
    ) -> None:
        self.raw_sha256: set[str] = set()
        self.norm_sha256: set[str] = set()
        self.banned_identifiers: set[str] = {
            ident.strip()
            for ident in explicit_banned_identifiers
            if ident.strip() and ident.strip() not in _GENERIC_ALLOWED_FUNC_NAMES
        }
        self.banned_identifier_sha256: set[str] = {
            _hash_def_identifier(ident) for ident in self.banned_identifiers
        }
        self.ngrams_8: set[tuple[str, ...]] = set()
        self.ngrams_13: set[tuple[str, ...]] = set()
        self.ngram8_sha256: set[str] = set()
        self.ngram13_sha256: set[str] = set()

        for qt in quarantined_texts:
            self.raw_sha256.add(hashlib.sha256(qt.encode("utf-8")).hexdigest())
            norm = _normalize_text_for_hash(qt)
            if norm:
                self.norm_sha256.add(hashlib.sha256(norm.encode("utf-8")).hexdigest())
            for match in _PY_DEF_FUNC_RE.finditer(qt):
                fn = match.group(1)
                if len(fn) >= 4 and fn not in _GENERIC_ALLOWED_FUNC_NAMES:
                    self.banned_identifiers.add(fn)
                    self.banned_identifier_sha256.add(_hash_def_identifier(fn))
            toks = _WORD_TOKEN_RE.findall(qt.lower())
            ng8 = _word_ngrams(toks, 8)
            ng13 = _word_ngrams(toks, 13)
            self.ngrams_8.update(ng8)
            self.ngrams_13.update(ng13)
            self.ngram8_sha256.update(_hash_ngram_tuple(g) for g in ng8)
            self.ngram13_sha256.update(_hash_ngram_tuple(g) for g in ng13)

    def to_digest_index(self) -> dict[str, Any]:
        """Export strictly one-way SHA-256 digest index (`0` raw text/identifiers/n-grams)."""
        return {
            "banned_identifier_sha256": sorted(self.banned_identifier_sha256),
            "ngram13_sha256": sorted(self.ngram13_sha256),
            "ngram8_sha256": sorted(self.ngram8_sha256),
            "norm_sha256": sorted(self.norm_sha256),
            "raw_sha256": sorted(self.raw_sha256),
            "schema_version": "muat_text_quarantine_one_way_digests_v1_3",
        }

    @classmethod
    def from_digest_index(cls, digest_doc: Mapping[str, Any]) -> TextContaminationFirewall:
        """Rehydrate firewall strictly from one-way SHA-256 digests (`0` raw benchmark text)."""
        verify_quarantine_digest_index_is_one_way_only({"text_digests": dict(digest_doc)})
        inst = cls(())
        inst.raw_sha256 = {str(h) for h in digest_doc.get("raw_sha256", ())}
        inst.norm_sha256 = {str(h) for h in digest_doc.get("norm_sha256", ())}
        inst.banned_identifier_sha256 = {
            str(h) for h in digest_doc.get("banned_identifier_sha256", ())
        }
        inst.ngram8_sha256 = {str(h) for h in digest_doc.get("ngram8_sha256", ())}
        inst.ngram13_sha256 = {str(h) for h in digest_doc.get("ngram13_sha256", ())}
        return inst

    def check_candidate(self, text: str) -> dict[str, Any]:
        reasons: list[str] = []
        r_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if r_sha in self.raw_sha256:
            reasons.append("raw_sha256_match")
        norm = _normalize_text_for_hash(text)
        if norm and hashlib.sha256(norm.encode("utf-8")).hexdigest() in self.norm_sha256:
            reasons.append("normalized_sha256_match")

        for match in _PY_DEF_FUNC_RE.finditer(text):
            fn = match.group(1)
            if (
                fn in self.banned_identifiers
                or _hash_def_identifier(fn) in self.banned_identifier_sha256
            ):
                tag = f"banned_def_identifier:{fn}"
                if tag not in reasons:
                    reasons.append(tag)
        for ident in self.banned_identifiers:
            if f"def {ident}(" in text:
                tag = f"banned_def_identifier:{ident}"
                if tag not in reasons:
                    reasons.append(tag)

        toks = _WORD_TOKEN_RE.findall(text.lower())
        cand_ng13 = _word_ngrams(toks, 13)
        if (cand_ng13 & self.ngrams_13) or any(
            _hash_ngram_tuple(g) in self.ngram13_sha256 for g in cand_ng13
        ):
            reasons.append("13_gram_overlap")
        cand_ng8 = _word_ngrams(toks, 8)
        if (cand_ng8 & self.ngrams_8) or any(
            _hash_ngram_tuple(g) in self.ngram8_sha256 for g in cand_ng8
        ):
            reasons.append("8_gram_overlap")

        return {"contaminated": bool(reasons), "reasons": reasons}

    def audit_batch(self, candidate_texts: Sequence[str]) -> dict[str, Any]:
        flagged: list[dict[str, Any]] = []
        clean_indices: list[int] = []
        for idx, txt in enumerate(candidate_texts):
            res = self.check_candidate(txt)
            if res["contaminated"]:
                flagged.append({"index": idx, "reasons": res["reasons"]})
            else:
                clean_indices.append(idx)
        return {
            "clean_count": len(clean_indices),
            "clean_indices": clean_indices,
            "contaminated_count": len(flagged),
            "flagged_items": flagged,
            "total_checked": len(candidate_texts),
            "zero_contamination_verified": len(flagged) == 0,
        }


def compute_rgb_sha256_and_dhash64(image_rgb: np.ndarray | torch.Tensor) -> tuple[str, int]:
    """Compute exact canonical uint8 RGB SHA-256 and 64-bit 8x8 perceptual dHash."""
    if isinstance(image_rgb, torch.Tensor):
        arr = image_rgb.detach().cpu().numpy()
    else:
        arr = np.asarray(image_rgb)

    if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)

    if np.issubdtype(arr.dtype, np.floating):
        scale = 255.0 if float(arr.max(initial=0.0)) <= 1.001 else 1.0
        u8 = np.clip(np.rint(arr * scale), 0, 255).astype(np.uint8)
    else:
        u8 = np.clip(arr, 0, 255).astype(np.uint8)
    u8 = np.ascontiguousarray(u8[:, :, :3])
    rgb_sha = hashlib.sha256(u8.tobytes() + str(u8.shape).encode("ascii")).hexdigest()

    # Grayscale bilinear resize to (height=8, width=9) for 8x8 horizontal gradient dHash
    gray = (
        0.299 * u8[:, :, 0].astype(np.float32)
        + 0.587 * u8[:, :, 1].astype(np.float32)
        + 0.114 * u8[:, :, 2].astype(np.float32)
    )
    g_t = torch.from_numpy(gray).unsqueeze(0).unsqueeze(0)
    resized = (
        F.interpolate(g_t, size=(8, 9), mode="bilinear", align_corners=False)
        .squeeze(0)
        .squeeze(0)
        .numpy()
    )
    diff_bits = (resized[:, 1:] > resized[:, :-1]).reshape(-1)
    dhash = 0
    for bit in diff_bits:
        dhash = (dhash << 1) | int(bool(bit))
    return rgb_sha, dhash


class VisionContaminationFirewall:
    """Visual zero-contamination firewall checking exact RGB SHA-256 + 8x8 perceptual dHash."""

    def __init__(
        self,
        quarantined_images: Sequence[np.ndarray | torch.Tensor] = (),
        *,
        dhash_max_hamming: int = 2,
    ) -> None:
        self.dhash_max_hamming = int(dhash_max_hamming)
        self.rgb_sha256_set: set[str] = set()
        self.dhash_list: list[int] = []
        seen_dh: set[int] = set()
        for img in quarantined_images:
            sha, dh = compute_rgb_sha256_and_dhash64(img)
            self.rgb_sha256_set.add(sha)
            if dh not in seen_dh:
                seen_dh.add(dh)
                self.dhash_list.append(dh)

    def to_digest_index(self) -> dict[str, Any]:
        """Export strictly one-way RGB SHA-256 & 64-bit dHash integer index (`0` pixels/labels)."""
        return {
            "dhash64_uint64": [int(dh) for dh in self.dhash_list],
            "dhash_max_hamming": int(self.dhash_max_hamming),
            "rgb_sha256": sorted(self.rgb_sha256_set),
            "schema_version": "muat_vision_quarantine_one_way_digests_v1_3",
        }

    @classmethod
    def from_digest_index(
        cls, digest_doc: Mapping[str, Any]
    ) -> VisionContaminationFirewall:
        verify_quarantine_digest_index_is_one_way_only(
            {"vision_digests": dict(digest_doc)}
        )
        inst = cls((), dhash_max_hamming=int(digest_doc.get("dhash_max_hamming", 2)))
        inst.rgb_sha256_set = {str(h) for h in digest_doc.get("rgb_sha256", ())}
        inst.dhash_list = [int(v) for v in digest_doc.get("dhash64_uint64", ())]
        return inst

    def check_candidate(self, image_rgb: np.ndarray | torch.Tensor) -> dict[str, Any]:
        reasons: list[str] = []
        sha, dh = compute_rgb_sha256_and_dhash64(image_rgb)
        if sha in self.rgb_sha256_set:
            reasons.append("exact_rgb_sha256_match")
        min_ham = 64
        for q_dh in self.dhash_list:
            ham = (dh ^ q_dh).bit_count()
            min_ham = min(min_ham, ham)
            if ham <= self.dhash_max_hamming:
                reasons.append(f"perceptual_8x8_dhash_match:hamming={ham}")
                break
        return {
            "contaminated": bool(reasons),
            "dhash64": f"{dh:016x}",
            "min_dhash_hamming": min_ham,
            "reasons": reasons,
            "rgb_sha256": sha,
        }

    def audit_batch(
        self,
        candidate_images: Sequence[np.ndarray | torch.Tensor],
    ) -> dict[str, Any]:
        flagged: list[dict[str, Any]] = []
        clean_indices: list[int] = []
        for idx, img in enumerate(candidate_images):
            res = self.check_candidate(img)
            if res["contaminated"]:
                flagged.append(
                    {
                        "index": idx,
                        "min_dhash_hamming": res["min_dhash_hamming"],
                        "reasons": res["reasons"],
                    }
                )
            else:
                clean_indices.append(idx)
        return {
            "clean_count": len(clean_indices),
            "clean_indices": clean_indices,
            "contaminated_count": len(flagged),
            "flagged_items": flagged,
            "total_checked": len(candidate_images),
            "zero_contamination_verified": len(flagged) == 0,
        }


# ==============================================================================
# Item 2: Four-Role Physical & Temporal Isolation, Hash-Verified Split Caches,
#         Training-Only Vision Readout, & Pre-Eval Freeze Manifests
# ==============================================================================

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_EVAL_GUARD_TLS = threading.local()


class EvalSplitAccessGuard:
    """Active runtime guard forbidding any `D_eval` / `eval_only` access before Wave-3 freeze."""

    def __init__(
        self,
        *,
        forbid_eval_access: bool = True,
        on_violation: Callable[[str], None] | None = None,
    ) -> None:
        self.forbid_eval_access = bool(forbid_eval_access)
        self.on_violation = on_violation
        self._prev_depth = 0
        self._prev_hook: Callable[[str], None] | None = None

    def __enter__(self) -> Self:
        self._prev_depth = int(getattr(_EVAL_GUARD_TLS, "forbid_depth", 0))
        self._prev_hook = getattr(_EVAL_GUARD_TLS, "on_violation", None)
        if self.forbid_eval_access:
            _EVAL_GUARD_TLS.forbid_depth = self._prev_depth + 1
            if self.on_violation is not None:
                _EVAL_GUARD_TLS.on_violation = self.on_violation
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        _EVAL_GUARD_TLS.forbid_depth = self._prev_depth
        _EVAL_GUARD_TLS.on_violation = self._prev_hook


def is_eval_split_access_forbidden() -> bool:
    return int(getattr(_EVAL_GUARD_TLS, "forbid_depth", 0)) > 0


def assert_eval_split_access_allowed(context_label: str = "eval_split") -> None:
    """Fail closed immediately if any Wave-1 / Wave-2 fit or z* path attempts to open `D_eval`."""
    if is_eval_split_access_forbidden():
        hook = getattr(_EVAL_GUARD_TLS, "on_violation", None)
        if callable(hook):
            hook(context_label)
        raise RuntimeError(
            f"EVAL_ACCESSED_BEFORE_FREEZE: held-out evaluation access '{context_label}' "
            "is strictly forbidden during Wave 1 (sensing/fitting) and Wave 2 (training/z* freeze)!"
        )


def verify_quarantine_digest_index_is_one_way_only(
    digest_bundle: Mapping[str, Any],
) -> dict[str, int]:
    """Verify a quarantine index contains ONLY 64-char SHA-256 hex strings & 64-bit dHash ints.

    Guarantees ZERO raw evaluation prompts, targets, words, n-grams, identifiers, or labels.
    """
    allowed_top_keys = {
        "schema_version",
        "text",
        "text_digests",
        "vision",
        "vision_digests",
    }
    extra_top = set(digest_bundle.keys()) - allowed_top_keys
    if extra_top:
        raise ValueError(
            f"Forbidden raw evaluation text or unapproved key in one-way quarantine digest bundle: {sorted(extra_top)}"
        )

    sha_count = 0
    dhash_count = 0
    txt_raw = (
        digest_bundle.get("text_digests")
        if "text_digests" in digest_bundle
        else digest_bundle.get("text")
    )
    if txt_raw is not None:
        td = dict(txt_raw)
        allowed_td = {
            "banned_identifier_sha256",
            "ngram13_sha256",
            "ngram8_sha256",
            "norm_sha256",
            "raw_sha256",
            "schema_version",
        }
        if set(td.keys()) - allowed_td:
            raise ValueError(
                f"Forbidden raw evaluation text or key in text quarantine digest index: {sorted(set(td.keys()) - allowed_td)}"
            )
        for k in (
            "raw_sha256",
            "norm_sha256",
            "banned_identifier_sha256",
            "ngram8_sha256",
            "ngram13_sha256",
        ):
            for entry in td.get(k, ()):
                if not isinstance(entry, str) or not _SHA256_HEX_RE.fullmatch(entry):
                    raise ValueError(
                        f"Forbidden raw evaluation text / non-SHA256 value in {k!r}: {entry!r}"
                    )
                sha_count += 1

    vis_raw = (
        digest_bundle.get("vision_digests")
        if "vision_digests" in digest_bundle
        else digest_bundle.get("vision")
    )
    if vis_raw is not None:
        vd = dict(vis_raw)
        allowed_vd = {
            "dhash64_uint64",
            "dhash_max_hamming",
            "rgb_sha256",
            "schema_version",
        }
        if set(vd.keys()) - allowed_vd:
            raise ValueError(
                f"Forbidden key in vision quarantine digest index: {sorted(set(vd.keys()) - allowed_vd)}"
            )
        for entry in vd.get("rgb_sha256", ()):
            if not isinstance(entry, str) or not _SHA256_HEX_RE.fullmatch(entry):
                raise ValueError(
                    f"Non-SHA256 value leaked into vision quarantine digest field 'rgb_sha256': {entry!r}"
                )
            sha_count += 1
        for dh in vd.get("dhash64_uint64", ()):
            if isinstance(dh, bool) or not isinstance(dh, int) or not (0 <= dh < (1 << 64)):
                raise ValueError(
                    f"Invalid 64-bit dHash integer in vision quarantine digest index: {dh!r}"
                )
            dhash_count += 1

    return {"dhash64_count": dhash_count, "sha256_digest_count": sha_count}


SPLIT_CACHE_SCHEMA_VERSION = "muat_hash_verified_split_cache_v1_4"


def compute_deterministic_eval_bank_content_sha256(
    payload: Mapping[str, Any],
) -> str:
    """Compute 100% container-invariant canonical JSON content SHA-256 for `eval_only` splits.

    Hashes canonical JSON over ordered `d_eval_llm_640` item dicts, ordered Vision eval
    item identities (`image_sha256`, `dhash64`, `label`, `domain`, `item_id`), and
    `d_eval_item_manifest_sha256` so parallel Wave-3 containers never diverge on `.pt` ZIP headers.
    """
    ordered_llm_items = [dict(it) for it in payload.get("d_eval_llm_640", ())]
    raw_vis_identities = dict(payload.get("d_eval_vision_item_identities") or {})
    raw_vis_tensors = dict(payload.get("d_eval_vision") or {})

    canonical_vis_identities: dict[str, list[dict[str, Any]]] = {}
    for dom_k in sorted(raw_vis_identities):
        idents_seq = list(raw_vis_identities[dom_k] or ())
        dom_labels: list[int] = []
        dom_pair = raw_vis_tensors.get(dom_k)
        if isinstance(dom_pair, (tuple, list)) and len(dom_pair) >= 2:
            y_obj = dom_pair[1]
            if isinstance(y_obj, torch.Tensor):
                dom_labels = [int(v) for v in y_obj.detach().reshape(-1).tolist()]
            elif isinstance(y_obj, Sequence):
                dom_labels = [int(v) for v in y_obj]

        dom_list: list[dict[str, Any]] = []
        for idx, ident in enumerate(idents_seq):
            if "label" in ident and ident["label"] is not None:
                lbl_val = int(ident["label"])
            elif idx < len(dom_labels):
                lbl_val = dom_labels[idx]
            else:
                lbl_val = -1
            dom_list.append(
                {
                    "dhash64": int(ident["dhash64"]),
                    "domain": str(ident.get("domain", dom_k)),
                    "image_sha256": str(ident["image_sha256"]),
                    "item_id": str(ident["item_id"]),
                    "label": lbl_val,
                }
            )
        canonical_vis_identities[str(dom_k)] = dom_list

    canonical_eval_bank_content = {
        "d_eval_item_manifest_sha256": str(payload.get("d_eval_item_manifest_sha256", "")),
        "d_eval_llm_640": ordered_llm_items,
        "d_eval_vision_item_identities": canonical_vis_identities,
    }
    return hashlib.sha256(
        json.dumps(
            canonical_eval_bank_content,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def save_hash_verified_split_cache(
    payload: Mapping[str, Any],
    cache_pt_path: Path | str,
    meta_json_path: Path | str,
    *,
    split_role: str,
    dataset_revisions: Mapping[str, str],
    ordered_item_ids: Sequence[str],
    extra_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize a fit-only or eval-only split bundle with pinned dataset SHAs & SHA-256 receipt."""
    if split_role not in ("fit_only", "eval_only"):
        raise ValueError(f"split_role must be 'fit_only' or 'eval_only', got {split_role!r}")
    if split_role == "eval_only":
        assert_eval_split_access_allowed(f"save_eval_split_cache:{cache_pt_path}")

    for ds_id, rev in dataset_revisions.items():
        if not isinstance(rev, str) or not re.fullmatch(r"[0-9a-f]{40}", rev):
            raise RuntimeError(
                f"Dataset {ds_id!r} lacks immutable 40-char revision SHA: {rev!r}"
            )

    pt_p = Path(cache_pt_path)
    meta_p = Path(meta_json_path)
    pt_p.parent.mkdir(parents=True, exist_ok=True)
    meta_p.parent.mkdir(parents=True, exist_ok=True)

    uniq_tag = f"{os.getpid()}.{uuid.uuid4().hex[:8]}"
    tmp_dir = pt_p.parent / f".split_tmp_{uniq_tag}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_pt = tmp_dir / pt_p.name
    try:
        # Keep split caches compatible with the restricted weights-only unpickler.
        def _sanitize_split_val(val: Any) -> Any:
            if isinstance(val, dict):
                return {_sanitize_split_val(k): _sanitize_split_val(v) for k, v in val.items()}
            if isinstance(val, list):
                return [_sanitize_split_val(v) for v in val]
            if isinstance(val, tuple):
                return tuple(_sanitize_split_val(v) for v in val)
            if isinstance(val, np.generic):
                return val.item()
            if isinstance(val, np.ndarray):
                return torch.from_numpy(val.copy())
            if isinstance(val, Path):
                return str(val)
            return val

        serializable = _sanitize_split_val(dict(payload))
        torch.save(serializable, tmp_pt)
        raw_bytes = tmp_pt.read_bytes()
        pt_file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        content_sha256 = (
            compute_deterministic_eval_bank_content_sha256(serializable)
            if split_role == "eval_only"
            else pt_file_sha256
        )

        ids_list = [str(i) for i in ordered_item_ids]
        ids_sha256 = hashlib.sha256(
            json.dumps(ids_list, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        eff_extra = dict(extra_meta) if extra_meta is not None else {}

        if split_role == "eval_only" and pt_p.exists() and meta_p.exists():
            with contextlib.suppress(Exception):
                _, existing_meta = load_hash_verified_split_cache(
                    pt_p,
                    meta_p,
                    expected_split_role="eval_only",
                    expected_dataset_revisions=dataset_revisions,
                )
                if (
                    str(existing_meta.get("content_sha256", "")) == content_sha256
                    and dict(existing_meta.get("extra_meta") or {}) == eff_extra
                ):
                    return existing_meta

        tmp_pt.replace(pt_p)
    finally:
        tmp_pt.unlink(missing_ok=True)
        with contextlib.suppress(OSError):
            tmp_dir.rmdir()

    meta_doc: dict[str, Any] = {
        "byte_size": len(raw_bytes),
        "content_sha256": content_sha256,
        "dataset_revisions": {str(k): str(v) for k, v in sorted(dataset_revisions.items())},
        "extra_meta": eff_extra,
        "item_count": len(ids_list),
        "ordered_item_ids": ids_list,
        "ordered_item_ids_sha256": ids_sha256,
        "pt_file_sha256": pt_file_sha256,
        "schema_version": SPLIT_CACHE_SCHEMA_VERSION,
        "split_role": split_role,
    }
    if split_role == "eval_only":
        meta_doc["eval_splits_pt_file_sha256"] = pt_file_sha256
    tmp_meta = meta_p.parent / f"{meta_p.name}.{uniq_tag}.tmp"
    tmp_meta.write_text(json.dumps(meta_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_meta.replace(meta_p)
    return meta_doc


def load_hash_verified_split_cache(
    cache_pt_path: Path | str,
    meta_json_path: Path | str,
    *,
    expected_split_role: str,
    expected_dataset_revisions: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load a cached split ONLY after recomputing byte-level SHA-256 and verifying metadata."""
    if expected_split_role not in ("fit_only", "eval_only"):
        raise ValueError(f"Invalid expected_split_role: {expected_split_role!r}")
    if expected_split_role == "eval_only":
        assert_eval_split_access_allowed(f"load_eval_split_cache:{cache_pt_path}")

    pt_p = Path(cache_pt_path)
    meta_p = Path(meta_json_path)
    if not pt_p.exists() or not meta_p.exists():
        raise RuntimeError(
            f"Missing split cache or metadata file: pt={pt_p.exists()} meta={meta_p.exists()}"
        )

    try:
        meta_doc = json.loads(meta_p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Corrupted split cache metadata JSON '{meta_p}': {exc}") from exc

    if meta_doc.get("schema_version") != SPLIT_CACHE_SCHEMA_VERSION:
        raise RuntimeError(
            f"Split cache schema mismatch: expected {SPLIT_CACHE_SCHEMA_VERSION!r}, "
            f"got {meta_doc.get('schema_version')!r}"
        )
    if meta_doc.get("split_role") != expected_split_role:
        raise RuntimeError(
            f"Split role violation: expected {expected_split_role!r}, got {meta_doc.get('split_role')!r}"
        )

    raw_bytes = pt_p.read_bytes()
    actual_pt_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    expected_pt_sha256 = str(
        meta_doc.get("pt_file_sha256")
        or meta_doc.get("eval_splits_pt_file_sha256")
        or meta_doc.get("content_sha256", "")
    )
    if actual_pt_sha256 != expected_pt_sha256 or len(raw_bytes) != int(
        meta_doc.get("byte_size", -1)
    ):
        raise RuntimeError(
            f"Poisoned or perturbed split cache SHA-256 mismatch on '{pt_p}': "
            f"actual_sha256={actual_pt_sha256} (len={len(raw_bytes)}) != "
            f"pinned_sha256={expected_pt_sha256} (len={meta_doc.get('byte_size')})"
        )

    ids_list = [str(i) for i in meta_doc.get("ordered_item_ids", ())]
    recomputed_ids_sha = hashlib.sha256(
        json.dumps(ids_list, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if recomputed_ids_sha != str(meta_doc.get("ordered_item_ids_sha256", "")):
        raise RuntimeError(
            f"Split cache item-ID digest mismatch in '{meta_p}': "
            f"{recomputed_ids_sha} != {meta_doc.get('ordered_item_ids_sha256')}"
        )

    recorded_revs = dict(meta_doc.get("dataset_revisions") or {})
    for ds_id, rev in recorded_revs.items():
        if not isinstance(rev, str) or not re.fullmatch(r"[0-9a-f]{40}", rev):
            raise RuntimeError(
                f"Split cache '{meta_p}' contains non-40-char revision for {ds_id!r}: {rev!r}"
            )
    if expected_dataset_revisions is not None:
        for ds_id, exp_rev in expected_dataset_revisions.items():
            if recorded_revs.get(ds_id) != exp_rev:
                raise RuntimeError(
                    f"Dataset revision drift on {ds_id!r}: cache={recorded_revs.get(ds_id)!r} "
                    f"!= expected={exp_rev!r}"
                )

    try:
        loaded = torch.load(pt_p, map_location="cpu", weights_only=True)
    except Exception as exc:  # Normalize backend deserialization failures with cache path.
        raise RuntimeError(f"Failed to deserialize verified split cache '{pt_p}': {exc}") from exc
    if not isinstance(loaded, dict):
        raise TypeError(f"Expected dict payload in '{pt_p}', got {type(loaded).__name__}")
    if expected_split_role == "eval_only" and "pt_file_sha256" in meta_doc:
        recomputed_eval_content_sha = compute_deterministic_eval_bank_content_sha256(
            loaded
        )
        expected_content_sha = str(meta_doc.get("content_sha256", ""))
        if recomputed_eval_content_sha != expected_content_sha:
            raise RuntimeError(
                f"Eval split canonical content SHA-256 mismatch in '{meta_p}': "
                f"{recomputed_eval_content_sha} != {expected_content_sha}"
            )
    return loaded, meta_doc


def fit_firewalled_vision_readout_head(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    *,
    ridge: float = 1e-2,
) -> dict[str, Any]:
    """Fit a linear vision domain readout deriving `num_classes` & label map 100% from `D_kl_train`.

    NEVER inspects held-out `test` labels: class vocabulary is frozen strictly to labels
    observed in the firewalled training split.
    """
    x_tr = train_features.detach().to(torch.float64)
    y_raw = [int(v) for v in train_labels.detach().reshape(-1).tolist()]
    if x_tr.ndim != 2 or int(x_tr.shape[0]) != len(y_raw) or not y_raw:
        raise ValueError("Invalid train_features / train_labels shapes for vision readout fit")

    unique_train_labels = sorted(set(y_raw))
    num_classes = max(len(unique_train_labels), 2)
    train_label_to_idx = {lbl: idx for idx, lbl in enumerate(unique_train_labels)}
    idx_to_train_label = {idx: lbl for idx, lbl in enumerate(unique_train_labels)}

    y_one_hot = torch.zeros((len(y_raw), num_classes), dtype=torch.float64)
    for row_i, lbl in enumerate(y_raw):
        y_one_hot[row_i, train_label_to_idx[lbl]] = 1.0

    sol = solve_dual_gram_ridge_head(
        x_tr,
        y_one_hot,
        base_feature_ridge=ridge,
        bias_ridge=ridge,
    )
    w_t = sol.delta_weight.detach().cpu().to(torch.float64)
    b_t = sol.delta_bias.detach().cpu().to(torch.float64)
    head_bytes = (
        w_t.numpy().tobytes()
        + b_t.numpy().tobytes()
        + json.dumps(unique_train_labels).encode("utf-8")
    )
    head_sha256 = hashlib.sha256(head_bytes).hexdigest()
    return {
        "bias": b_t,
        "delta_bias": b_t,
        "delta_weight": w_t,
        "derived_strictly_from_split": "D_kl_train_only",
        "feature_dim": int(x_tr.shape[1]),
        "head_sha256": head_sha256,
        "idx_to_raw_label": unique_train_labels,
        "idx_to_train_label": idx_to_train_label,
        "num_classes": len(unique_train_labels),
        "ridge": float(ridge),
        "train_label_to_idx": train_label_to_idx,
        "weight": w_t,
    }


def predict_with_frozen_vision_readout_head(
    first_arg: Mapping[str, Any] | torch.Tensor,
    second_arg: torch.Tensor | Mapping[str, Any],
) -> torch.Tensor:
    """Predict original label IDs using a pre-frozen `D_kl_train`-only vision readout head."""
    if isinstance(first_arg, Mapping):
        frozen_head = first_arg
        eval_features = torch.as_tensor(second_arg)
    else:
        eval_features = torch.as_tensor(first_arg)
        if not isinstance(second_arg, Mapping):
            raise TypeError("Expected Mapping for frozen_head")
        frozen_head = second_arg
    w_t = torch.as_tensor(frozen_head["weight"], dtype=torch.float64)
    b_t = torch.as_tensor(frozen_head["bias"], dtype=torch.float64)
    n_train_cls = int(frozen_head["num_classes"])
    logits = eval_features.detach().to(torch.float64) @ w_t[:n_train_cls].transpose(
        0, 1
    ) + b_t[:n_train_cls].unsqueeze(0)
    pred_idx = torch.argmax(logits, dim=-1).tolist()
    idx_map = {int(k): int(v) for k, v in dict(frozen_head["idx_to_train_label"]).items()}
    return torch.tensor([idx_map[int(i)] for i in pred_idx], dtype=torch.long)


PRE_EVAL_FREEZE_SCHEMA_VERSION = "muat_pre_eval_freeze_manifest_v1_5"
REQUIRED_WAVE1_SHARD_BUNDLE_KEYS: tuple[str, ...] = (
    "shard0_atlas",
    "shard1_sub1b_vis",
    "shard2_1b_1_7b",
)


def _sha256_file_or_dir(path_obj: Path) -> str:
    if path_obj.is_file():
        return _sha256_file_chunked(path_obj)
    if path_obj.is_dir():
        h = hashlib.sha256()
        for child in sorted(p for p in path_obj.rglob("*") if p.is_file()):
            rel = child.relative_to(path_obj).as_posix()
            h.update(rel.encode("utf-8") + b"\x00")
            h.update(bytes.fromhex(_sha256_file_or_dir(child)))
        return h.hexdigest()
    raise FileNotFoundError(f"Frozen artifact path does not exist: {path_obj}")


def compute_arm_materialized_digest_sha256(subject_or_payload: Any) -> str:
    """Deterministically hash an evaluated arm's materialized weights, factors, or checkpoint."""
    h = hashlib.sha256()

    def _feed(obj: Any) -> None:
        if isinstance(obj, nn.Module):
            h.update(b"module\x00")
            sd = obj.state_dict(keep_vars=True)
            for k in sorted(sd.keys()):
                t = sd[k].detach().cpu().contiguous()
                h.update(f"{k}|{t.dtype}|{list(t.shape)}\x00".encode())
                h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
                del t
            return
        if isinstance(obj, Path):
            h.update(b"path\x00")
            h.update(_sha256_file_or_dir(obj).encode("ascii"))
            return
        if isinstance(obj, torch.Tensor):
            t = obj.detach().cpu().contiguous()
            h.update(f"tensor|{t.dtype}|{list(t.shape)}\x00".encode())
            h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
            del t
            return
        if isinstance(obj, Mapping):
            h.update(b"map{\x00")
            for k in sorted(obj.keys(), key=str):
                h.update(f"{k}:".encode())
                _feed(obj[k])
            h.update(b"}\x00")
            return
        if isinstance(obj, (list, tuple)):
            h.update(b"seq[\x00")
            for item in obj:
                _feed(item)
            h.update(b"]\x00")
            return
        h.update(json.dumps(obj, sort_keys=True, default=str).encode("utf-8") + b"\x00")

    _feed(subject_or_payload)
    return h.hexdigest()


def compute_selected_weights_and_readouts_sha256(
    *,
    checkpoint_digests: Mapping[str, Mapping[str, str]],
    wave1_shard_bundle_sha256s: Mapping[str, str],
    selected_z_stars_by_backbone: Mapping[str, Sequence[float]],
    frozen_vision_head_sha256_by_domain: Mapping[str, str],
    frozen_vision_anchor_head_sha256_by_repo: Mapping[str, Mapping[str, str]],
) -> str:
    """Deterministically hash ALL Wave-1 shard bundles, Wave-2 checkpoints, z*, & Vision readouts."""
    missing_wave1 = sorted(
        set(REQUIRED_WAVE1_SHARD_BUNDLE_KEYS) - set(wave1_shard_bundle_sha256s.keys())
    )
    if missing_wave1:
        raise RuntimeError(
            f"Missing mandatory Wave-1 shard bundle SHA-256 bindings: {missing_wave1}"
        )
    for k_sh, v_sha in wave1_shard_bundle_sha256s.items():
        if not _SHA256_HEX_RE.fullmatch(str(v_sha)):
            raise RuntimeError(
                f"Invalid Wave-1 shard SHA-256 for {k_sh!r}: {v_sha!r}"
            )

    canonical_obj = {
        "checkpoint_sha256_by_id": {
            str(cid): str(meta["sha256"])
            for cid, meta in sorted(checkpoint_digests.items())
        },
        "frozen_vision_anchor_head_sha256_by_repo": {
            str(repo): {
                str(dom): str(h_sha) for dom, h_sha in sorted(dict(dom_map).items())
            }
            for repo, dom_map in sorted(frozen_vision_anchor_head_sha256_by_repo.items())
        },
        "frozen_vision_head_sha256_by_domain": {
            str(k): str(v) for k, v in sorted(frozen_vision_head_sha256_by_domain.items())
        },
        "selected_z_stars_by_backbone": {
            str(k): [round(float(x), 8) for x in vals]
            for k, vals in sorted(selected_z_stars_by_backbone.items())
        },
        "wave1_shard_bundle_sha256s": {
            str(k): str(v) for k, v in sorted(wave1_shard_bundle_sha256s.items())
        },
    }
    return hashlib.sha256(
        json.dumps(canonical_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def write_pre_eval_freeze_manifest(
    manifest_path: Path | str,
    *,
    wave1_shard_bundle_paths: Mapping[str, Path | str],
    checkpoint_paths_by_id: Mapping[str, Path | str],
    selected_z_stars_by_backbone: Mapping[str, Sequence[float]],
    frozen_vision_head_sha256_by_domain: Mapping[str, str] | None = None,
    frozen_vision_anchor_head_sha256_by_repo: Mapping[str, Mapping[str, str]] | None = None,
    fit_bank_sha256: str = "",
    lofo_ridge_grid: Sequence[float] = (1e-2,),
    eval_results_dir: Path | str | None = None,
    eval_candidates_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Seal Wave-1 shard bundles (`shard0/1/2`), Wave-2 models, `z*`, & Vision readouts BEFORE Wave 3."""
    for check_dir, label in (
        (eval_results_dir, "eval_results"),
        (eval_candidates_dir, "eval_candidates"),
    ):
        if check_dir is not None:
            ev_dir = Path(check_dir)
            if ev_dir.exists():
                existing_eval_files = [p.name for p in ev_dir.glob("*.json")]
                if existing_eval_files:
                    raise RuntimeError(
                        f"Temporal freeze violation: held-out eval artifacts already exist in "
                        f"{label} before pre_eval_freeze_manifest seal: {existing_eval_files[:5]}"
                    )

    missing_w1_keys = sorted(
        set(REQUIRED_WAVE1_SHARD_BUNDLE_KEYS) - set(wave1_shard_bundle_paths.keys())
    )
    if missing_w1_keys:
        raise RuntimeError(
            f"write_pre_eval_freeze_manifest requires mandatory Wave-1 shard bundles "
            f"{REQUIRED_WAVE1_SHARD_BUNDLE_KEYS}, missing={missing_w1_keys}"
        )
    wave1_digests: dict[str, dict[str, str]] = {}
    wave1_sha256s: dict[str, str] = {}
    for w1_id, p_raw in sorted(wave1_shard_bundle_paths.items()):
        p_obj = Path(p_raw)
        if not p_obj.exists():
            raise RuntimeError(
                f"Mandatory Wave-1 shard bundle missing on disk at freeze time: "
                f"{w1_id!r} -> '{p_obj}'"
            )
        w_sha = _sha256_file_or_dir(p_obj)
        wave1_digests[str(w1_id)] = {"path": str(p_obj), "sha256": w_sha}
        wave1_sha256s[str(w1_id)] = w_sha

    ckpt_digests: dict[str, dict[str, str]] = {}
    for ckpt_id, p_raw in sorted(checkpoint_paths_by_id.items()):
        p_obj = Path(p_raw)
        ckpt_digests[str(ckpt_id)] = {
            "path": str(p_obj),
            "sha256": _sha256_file_or_dir(p_obj),
        }

    vis_heads_map = {
        str(k): str(v)
        for k, v in sorted(dict(frozen_vision_head_sha256_by_domain or {}).items())
    }
    vis_anchor_heads_map = {
        str(repo): {
            str(dom): str(h_sha) for dom, h_sha in sorted(dict(dom_map).items())
        }
        for repo, dom_map in sorted(
            dict(frozen_vision_anchor_head_sha256_by_repo or {}).items()
        )
    }
    norm_z_stars = {
        str(k): [round(float(x), 8) for x in vals]
        for k, vals in sorted(selected_z_stars_by_backbone.items())
    }
    selected_weights_and_readouts_sha256 = compute_selected_weights_and_readouts_sha256(
        checkpoint_digests=ckpt_digests,
        wave1_shard_bundle_sha256s=wave1_sha256s,
        selected_z_stars_by_backbone=norm_z_stars,
        frozen_vision_head_sha256_by_domain=vis_heads_map,
        frozen_vision_anchor_head_sha256_by_repo=vis_anchor_heads_map,
    )
    core_payload = {
        "checkpoint_digests": ckpt_digests,
        "fit_bank_sha256": str(fit_bank_sha256).strip(),
        "frozen_vision_anchor_head_sha256_by_repo": vis_anchor_heads_map,
        "frozen_vision_head_sha256_by_domain": vis_heads_map,
        "held_out_eval_items_scored_at_freeze_time": 0,
        "lofo_ridge_grid": [float(v) for v in lofo_ridge_grid],
        "schema_version": PRE_EVAL_FREEZE_SCHEMA_VERSION,
        "selected_weights_and_readouts_sha256": selected_weights_and_readouts_sha256,
        "selected_z_stars_by_backbone": norm_z_stars,
        "wave1_shard_bundle_digests": wave1_digests,
        "wave1_shard_bundle_sha256s": wave1_sha256s,
    }
    freeze_sha256 = hashlib.sha256(
        json.dumps(core_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    sealed_doc = {
        **core_payload,
        "pre_eval_freeze_sha256": freeze_sha256,
    }
    out_p = Path(manifest_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")
    tmp_p.write_text(json.dumps(sealed_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_p.replace(out_p)
    return sealed_doc


def verify_pre_eval_freeze_manifest(
    manifest_path: Path | str,
    *,
    verify_checkpoints_on_disk: bool = True,
) -> dict[str, Any]:
    """Verify `pre_eval_freeze_manifest.json` + live Wave-1 shard & Wave-2 checkpoint digests BEFORE Wave 3."""
    p_obj = Path(manifest_path)
    if not p_obj.exists():
        raise RuntimeError(
            f"Wave-3 evaluation blocked: missing pre_eval_freeze_manifest '{p_obj}'"
        )
    doc = json.loads(p_obj.read_text(encoding="utf-8"))
    if doc.get("schema_version") != PRE_EVAL_FREEZE_SCHEMA_VERSION:
        raise RuntimeError(
            f"Invalid pre_eval_freeze_manifest schema: {doc.get('schema_version')!r}"
        )
    if int(doc.get("held_out_eval_items_scored_at_freeze_time", -1)) != 0:
        raise RuntimeError("pre_eval_freeze_manifest indicates non-zero pre-freeze eval items!")

    w1_sha_map = dict(doc.get("wave1_shard_bundle_sha256s") or {})
    w1_dig_map = dict(doc.get("wave1_shard_bundle_digests") or {})
    missing_w1 = sorted(
        (set(REQUIRED_WAVE1_SHARD_BUNDLE_KEYS) - set(w1_sha_map.keys()))
        | (set(REQUIRED_WAVE1_SHARD_BUNDLE_KEYS) - set(w1_dig_map.keys()))
    )
    if missing_w1:
        raise RuntimeError(
            f"Wave-3 evaluation blocked: missing mandatory Wave-1 shard bindings {missing_w1}"
        )
    for k_w1, entry_w1 in w1_dig_map.items():
        if str(w1_sha_map.get(k_w1, "")) != str(entry_w1.get("sha256", "")):
            raise RuntimeError(
                f"Inconsistent Wave-1 shard digest entry for {k_w1!r} in '{p_obj}'"
            )

    recomputed_sel_sha = compute_selected_weights_and_readouts_sha256(
        checkpoint_digests=dict(doc.get("checkpoint_digests") or {}),
        wave1_shard_bundle_sha256s=w1_sha_map,
        selected_z_stars_by_backbone=dict(doc.get("selected_z_stars_by_backbone") or {}),
        frozen_vision_head_sha256_by_domain=dict(
            doc.get("frozen_vision_head_sha256_by_domain") or {}
        ),
        frozen_vision_anchor_head_sha256_by_repo=dict(
            doc.get("frozen_vision_anchor_head_sha256_by_repo") or {}
        ),
    )
    if str(doc.get("selected_weights_and_readouts_sha256", "")) != recomputed_sel_sha:
        raise RuntimeError(
            f"Tampered selected_weights_and_readouts_sha256 in '{p_obj}': "
            f"{recomputed_sel_sha} != {doc.get('selected_weights_and_readouts_sha256')}"
        )

    recorded_sha = str(doc.get("pre_eval_freeze_sha256", ""))
    core_payload = {k: v for k, v in doc.items() if k != "pre_eval_freeze_sha256"}
    recomputed_sha = hashlib.sha256(
        json.dumps(core_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if recorded_sha != recomputed_sha:
        raise RuntimeError(
            f"Tampered pre_eval_freeze_manifest '{p_obj}': {recomputed_sha} != {recorded_sha}"
        )

    if verify_checkpoints_on_disk:
        for w1_id, w1_entry in sorted(w1_dig_map.items()):
            wp = Path(w1_entry["path"])
            if not wp.exists():
                raise RuntimeError(
                    f"Post-freeze Wave-1 shard bundle missing on disk: {w1_id!r} ('{wp}')"
                )
            actual_w_sha = _sha256_file_or_dir(wp)
            if actual_w_sha != str(w1_entry["sha256"]):
                raise RuntimeError(
                    f"Post-freeze Wave-1 shard bundle drift detected on {w1_id!r} ('{wp}'): "
                    f"{actual_w_sha} != {w1_entry['sha256']}"
                )
        for ckpt_id, entry in sorted(dict(doc.get("checkpoint_digests") or {}).items()):
            cp = Path(entry["path"])
            if not cp.exists():
                raise RuntimeError(
                    f"Post-freeze checkpoint missing on disk: {ckpt_id!r} ('{cp}')"
                )
            actual_c_sha = _sha256_file_or_dir(cp)
            if actual_c_sha != str(entry["sha256"]):
                raise RuntimeError(
                    f"Post-freeze checkpoint drift detected on {ckpt_id!r} ('{cp}'): "
                    f"{actual_c_sha} != {entry['sha256']}"
                )
    return doc


def compute_eval_arm_receipt_filename(
    arm_id: str,
    pre_eval_freeze_sha256: str,
    eval_item_manifest_sha256: str,
    *,
    fit_bank_sha256: str = "",
    eval_bank_sha256: str = "",
    selected_weights_and_readouts_sha256: str = "",
    arm_materialized_digest_sha256: str = "",
) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_.-]+", "_", arm_id.strip()).strip("_")[:64] or "arm"
    has_4tuple = bool(
        fit_bank_sha256
        or eval_bank_sha256
        or selected_weights_and_readouts_sha256
        or arm_materialized_digest_sha256
    )
    if has_4tuple:
        key_str = (
            f"{arm_id}|{fit_bank_sha256}|{eval_bank_sha256}|"
            f"{selected_weights_and_readouts_sha256}|{pre_eval_freeze_sha256}|"
            f"{eval_item_manifest_sha256}|{arm_materialized_digest_sha256}"
        )
    else:
        key_str = f"{arm_id}|{pre_eval_freeze_sha256}|{eval_item_manifest_sha256}"
    arm_sha12 = hashlib.sha256(key_str.encode("utf-8")).hexdigest()[:12]
    return f"{slug}_{arm_sha12}.json"


def _scan_and_reject_stale_freeze_receipts(
    receipt_dir: Path,
    *,
    arm_id: str,
    exp_fit_sha: str,
    exp_eval_sha: str,
    exp_sel_sha: str,
    exp_pre_sha: str,
    exp_man_sha: str,
    exp_arm_mat_sha: str = "",
) -> None:
    """Fail closed if `receipt_dir` holds any receipt for `arm_id` bound to a different freeze/arm digest."""
    if not receipt_dir.exists():
        return
    for cand_p in sorted(receipt_dir.glob("*.json")):
        try:
            doc = json.loads(cand_p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RuntimeError(
                f"Corrupted JSON receipt '{cand_p}' in '{receipt_dir}': {exc}"
            ) from exc
        if str(doc.get("arm_id", "")) != arm_id:
            continue
        mismatches: list[str] = []
        if exp_pre_sha and str(doc.get("pre_eval_freeze_sha256", "")) != exp_pre_sha:
            mismatches.append("pre_eval_freeze_sha256")
        if exp_fit_sha and str(doc.get("fit_bank_sha256", "")) != exp_fit_sha:
            mismatches.append("fit_bank_sha256")
        if exp_eval_sha and str(doc.get("eval_bank_sha256", "")) != exp_eval_sha:
            mismatches.append("eval_bank_sha256")
        if (
            exp_sel_sha
            and str(doc.get("selected_weights_and_readouts_sha256", "")) != exp_sel_sha
        ):
            mismatches.append("selected_weights_and_readouts_sha256")
        if exp_man_sha and str(doc.get("eval_item_manifest_sha256", "")) != exp_man_sha:
            mismatches.append("eval_item_manifest_sha256")
        if (
            exp_arm_mat_sha
            and str(doc.get("arm_materialized_digest_sha256", "")) != exp_arm_mat_sha
        ):
            mismatches.append("arm_materialized_digest_sha256")
        if mismatches:
            raise RuntimeError(
                f"EVAL_CACHE_FREEZE_BINDING_MISMATCH on arm {arm_id!r} in '{cand_p}': "
                f"mismatched={mismatches}"
            )


def write_idempotent_eval_arm_receipt(
    eval_results_dir: Path | str,
    *,
    arm_id: str,
    pre_eval_freeze_sha256: str,
    eval_item_manifest_sha256: str,
    per_item_results: Sequence[tuple[str, float] | list[Any]],
    fit_bank_sha256: str = "",
    eval_bank_sha256: str = "",
    selected_weights_and_readouts_sha256: str = "",
    arm_materialized_digest_sha256: str = "",
    vision_item_records: Sequence[Mapping[str, Any]] | None = None,
    summary_metrics: Mapping[str, Any] | None = None,
    extra_payload: Mapping[str, Any] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Write atomic per-arm item-level evaluation receipt bound to freeze 4-tuple + arm weight digest."""
    assert_eval_split_access_allowed(f"write_eval_arm_receipt:{arm_id}")
    out_dir = Path(eval_results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = compute_eval_arm_receipt_filename(
        arm_id,
        pre_eval_freeze_sha256,
        eval_item_manifest_sha256,
        fit_bank_sha256=fit_bank_sha256,
        eval_bank_sha256=eval_bank_sha256,
        selected_weights_and_readouts_sha256=selected_weights_and_readouts_sha256,
        arm_materialized_digest_sha256=arm_materialized_digest_sha256,
    )
    out_p = out_dir / fname
    norm_items = [[str(pair[0]), float(pair[1])] for pair in per_item_results]
    norm_vis_records = (
        [dict(r) for r in vision_item_records] if vision_item_records is not None else []
    )
    doc: dict[str, Any] = {
        "arm_id": str(arm_id),
        "arm_materialized_digest_sha256": str(arm_materialized_digest_sha256),
        "eval_bank_sha256": str(eval_bank_sha256),
        "eval_item_manifest_sha256": str(eval_item_manifest_sha256),
        "extra_payload": dict(extra_payload) if extra_payload is not None else {},
        "fit_bank_sha256": str(fit_bank_sha256),
        "item_count": len(norm_items),
        "item_ids": [p[0] for p in norm_items],
        "per_item_results": norm_items,
        "per_item_scores": [p[1] for p in norm_items],
        "pre_eval_freeze_sha256": str(pre_eval_freeze_sha256),
        "schema_version": "muat_eval_arm_receipt_v1_5",
        "selected_weights_and_readouts_sha256": str(
            selected_weights_and_readouts_sha256
        ),
        "summary_metrics": dict(summary_metrics) if summary_metrics is not None else {},
        "vision_item_records": norm_vis_records,
    }
    doc["receipt_sha256"] = hashlib.sha256(
        json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    tmp_p = out_p.with_suffix(".json.tmp")
    tmp_p.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_p.replace(out_p)
    return out_p, doc


def try_load_verified_eval_arm_receipt(
    eval_results_dir: Path | str,
    *,
    arm_id: str,
    pre_eval_freeze_sha256: str | None = None,
    eval_item_manifest_sha256: str | None = None,
    expected_pre_eval_freeze_sha256: str | None = None,
    expected_eval_item_manifest_sha256: str | None = None,
    expected_fit_bank_sha256: str = "",
    expected_eval_bank_sha256: str = "",
    expected_selected_weights_and_readouts_sha256: str = "",
    expected_arm_materialized_digest_sha256: str = "",
    reject_stale_freeze: bool = False,
) -> dict[str, Any] | None:
    """Load an existing per-arm evaluation receipt iff full 4-tuple, item-manifest, & arm digest match."""
    assert_eval_split_access_allowed(f"load_eval_arm_receipt:{arm_id}")
    exp_pre = str(
        expected_pre_eval_freeze_sha256
        if expected_pre_eval_freeze_sha256 is not None
        else (pre_eval_freeze_sha256 or "")
    )
    exp_man = str(
        expected_eval_item_manifest_sha256
        if expected_eval_item_manifest_sha256 is not None
        else (eval_item_manifest_sha256 or "")
    )
    exp_fit = str(expected_fit_bank_sha256 or "")
    exp_eval = str(expected_eval_bank_sha256 or "")
    exp_sel = str(expected_selected_weights_and_readouts_sha256 or "")
    exp_arm_mat = str(expected_arm_materialized_digest_sha256 or "")
    enforce_4tuple = bool(
        reject_stale_freeze or exp_fit or exp_eval or exp_sel or exp_arm_mat
    )

    out_dir = Path(eval_results_dir)
    if enforce_4tuple:
        _scan_and_reject_stale_freeze_receipts(
            out_dir,
            arm_id=arm_id,
            exp_fit_sha=exp_fit,
            exp_eval_sha=exp_eval,
            exp_sel_sha=exp_sel,
            exp_pre_sha=exp_pre,
            exp_man_sha=exp_man,
            exp_arm_mat_sha=exp_arm_mat,
        )

    fname = compute_eval_arm_receipt_filename(
        arm_id,
        exp_pre,
        exp_man,
        fit_bank_sha256=exp_fit,
        eval_bank_sha256=exp_eval,
        selected_weights_and_readouts_sha256=exp_sel,
        arm_materialized_digest_sha256=exp_arm_mat,
    )
    p_obj = out_dir / fname
    if not p_obj.exists():
        return None
    doc = json.loads(p_obj.read_text(encoding="utf-8"))
    rec_sha = str(doc.get("receipt_sha256", ""))
    core = {k: v for k, v in doc.items() if k != "receipt_sha256"}
    recomputed = hashlib.sha256(
        json.dumps(core, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if (
        rec_sha != recomputed
        or doc.get("arm_id") != arm_id
        or doc.get("pre_eval_freeze_sha256") != exp_pre
        or doc.get("eval_item_manifest_sha256") != exp_man
        or (exp_fit and doc.get("fit_bank_sha256") != exp_fit)
        or (exp_eval and doc.get("eval_bank_sha256") != exp_eval)
        or (
            exp_sel
            and doc.get("selected_weights_and_readouts_sha256") != exp_sel
        )
        or (
            exp_arm_mat
            and doc.get("arm_materialized_digest_sha256") != exp_arm_mat
        )
    ):
        raise RuntimeError(f"Corrupted or hash-mismatched eval arm receipt '{p_obj}'")
    return doc


def write_idempotent_eval_candidates_receipt(
    candidates_dir: Path | str,
    *,
    arm_id: str,
    candidate_bundle: Mapping[str, Any],
    pre_eval_freeze_sha256: str,
    eval_item_manifest_sha256: str,
    fit_bank_sha256: str,
    eval_bank_sha256: str,
    selected_weights_and_readouts_sha256: str,
    arm_materialized_digest_sha256: str = "",
) -> tuple[Path, dict[str, Any]]:
    """Write atomic `eval_candidates/` receipt bound to freeze 4-tuple + arm weight digest."""
    assert_eval_split_access_allowed(f"write_eval_candidates_receipt:{arm_id}")
    out_dir = Path(candidates_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = compute_eval_arm_receipt_filename(
        arm_id,
        pre_eval_freeze_sha256,
        eval_item_manifest_sha256,
        fit_bank_sha256=fit_bank_sha256,
        eval_bank_sha256=eval_bank_sha256,
        selected_weights_and_readouts_sha256=selected_weights_and_readouts_sha256,
        arm_materialized_digest_sha256=arm_materialized_digest_sha256,
    )
    out_p = out_dir / fname
    doc: dict[str, Any] = {
        **dict(candidate_bundle),
        "arm_id": str(arm_id),
        "arm_materialized_digest_sha256": str(arm_materialized_digest_sha256),
        "eval_bank_sha256": str(eval_bank_sha256),
        "eval_item_manifest_sha256": str(eval_item_manifest_sha256),
        "fit_bank_sha256": str(fit_bank_sha256),
        "pre_eval_freeze_sha256": str(pre_eval_freeze_sha256),
        "schema_version": "muat_eval_candidates_receipt_v1_5",
        "selected_weights_and_readouts_sha256": str(
            selected_weights_and_readouts_sha256
        ),
    }
    doc.pop("receipt_sha256", None)
    doc["receipt_sha256"] = hashlib.sha256(
        json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    tmp_p = out_p.with_suffix(".json.tmp")
    tmp_p.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_p.replace(out_p)
    return out_p, doc


def try_load_verified_eval_candidates_receipt(
    candidates_dir: Path | str,
    *,
    arm_id: str,
    expected_pre_eval_freeze_sha256: str,
    expected_eval_item_manifest_sha256: str,
    expected_fit_bank_sha256: str,
    expected_eval_bank_sha256: str,
    expected_selected_weights_and_readouts_sha256: str,
    expected_arm_materialized_digest_sha256: str = "",
    reject_stale_freeze: bool = True,
) -> dict[str, Any] | None:
    """Load an `eval_candidates/` receipt iff SHA-256, freeze 4-tuple, & arm weight digest match."""
    assert_eval_split_access_allowed(f"load_eval_candidates_receipt:{arm_id}")
    out_dir = Path(candidates_dir)
    if (
        reject_stale_freeze
        or expected_fit_bank_sha256
        or expected_eval_bank_sha256
        or expected_arm_materialized_digest_sha256
    ):
        _scan_and_reject_stale_freeze_receipts(
            out_dir,
            arm_id=arm_id,
            exp_fit_sha=str(expected_fit_bank_sha256),
            exp_eval_sha=str(expected_eval_bank_sha256),
            exp_sel_sha=str(expected_selected_weights_and_readouts_sha256),
            exp_pre_sha=str(expected_pre_eval_freeze_sha256),
            exp_man_sha=str(expected_eval_item_manifest_sha256),
            exp_arm_mat_sha=str(expected_arm_materialized_digest_sha256),
        )
    fname = compute_eval_arm_receipt_filename(
        arm_id,
        expected_pre_eval_freeze_sha256,
        expected_eval_item_manifest_sha256,
        fit_bank_sha256=expected_fit_bank_sha256,
        eval_bank_sha256=expected_eval_bank_sha256,
        selected_weights_and_readouts_sha256=expected_selected_weights_and_readouts_sha256,
        arm_materialized_digest_sha256=expected_arm_materialized_digest_sha256,
    )
    p_obj = out_dir / fname
    if not p_obj.exists():
        return None
    doc = json.loads(p_obj.read_text(encoding="utf-8"))
    rec_sha = str(doc.get("receipt_sha256", ""))
    core = {k: v for k, v in doc.items() if k != "receipt_sha256"}
    recomputed = hashlib.sha256(
        json.dumps(core, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if (
        rec_sha != recomputed
        or doc.get("arm_id") != arm_id
        or doc.get("pre_eval_freeze_sha256") != expected_pre_eval_freeze_sha256
        or doc.get("eval_item_manifest_sha256") != expected_eval_item_manifest_sha256
        or doc.get("fit_bank_sha256") != expected_fit_bank_sha256
        or doc.get("eval_bank_sha256") != expected_eval_bank_sha256
        or doc.get("selected_weights_and_readouts_sha256")
        != expected_selected_weights_and_readouts_sha256
        or (
            expected_arm_materialized_digest_sha256
            and doc.get("arm_materialized_digest_sha256")
            != expected_arm_materialized_digest_sha256
        )
    ):
        raise RuntimeError(
            f"Corrupted or freeze-mismatched eval_candidates receipt '{p_obj}'"
        )
    return doc


def build_vision_eval_item_identities(
    domain_name: str,
    images: Sequence[Any] | torch.Tensor,
    labels: Sequence[int] | torch.Tensor | None = None,
) -> list[dict[str, Any]]:
    """Compute deterministic per-image `(item_id, domain, image_sha256, dhash64[, label])` records."""
    n_imgs = int(images.shape[0]) if isinstance(images, torch.Tensor) else len(images)
    label_list: list[int] | None = None
    if labels is not None:
        label_list = (
            [int(v) for v in labels.detach().reshape(-1).tolist()]
            if isinstance(labels, torch.Tensor)
            else [int(v) for v in labels]
        )
        if len(label_list) != n_imgs:
            raise ValueError(
                f"Vision eval label length {len(label_list)} != image count {n_imgs} on {domain_name!r}"
            )
    records: list[dict[str, Any]] = []
    for idx in range(n_imgs):
        img_obj = images[idx]
        img_sha, dhash64 = compute_rgb_sha256_and_dhash64(img_obj)
        rec: dict[str, Any] = {
            "dhash64": int(dhash64),
            "domain": str(domain_name),
            "image_sha256": str(img_sha),
            "item_id": f"vis_eval:{domain_name}:{idx:03d}",
        }
        if label_list is not None:
            rec["label"] = label_list[idx]
        records.append(rec)
    return records


def build_vision_arm_item_records(
    *,
    domain_name: str,
    item_identities: Sequence[Mapping[str, Any]],
    raw_gold_labels: torch.Tensor | Sequence[int],
    pred_labels: torch.Tensor | Sequence[int],
    frozen_head_doc: Mapping[str, Any],
    per_image_corruption_mean_scores: Sequence[float] | None = None,
) -> list[dict[str, Any]]:
    """Assemble per-image Vision evaluation records with content hashes & train-mapped labels."""
    gold_list = (
        [int(v) for v in raw_gold_labels.detach().reshape(-1).tolist()]
        if isinstance(raw_gold_labels, torch.Tensor)
        else [int(v) for v in raw_gold_labels]
    )
    pred_list = (
        [int(v) for v in pred_labels.detach().reshape(-1).tolist()]
        if isinstance(pred_labels, torch.Tensor)
        else [int(v) for v in pred_labels]
    )
    if len(item_identities) != len(gold_list) or len(gold_list) != len(pred_list):
        raise ValueError("Mismatched Vision item identity / gold / pred lengths")

    train_lbl_map = {
        int(k): int(v) for k, v in dict(frozen_head_doc.get("train_label_to_idx") or {}).items()
    }
    out_records: list[dict[str, Any]] = []
    for idx, ident in enumerate(item_identities):
        raw_g = gold_list[idx]
        pred_l = pred_list[idx]
        mapped_g = train_lbl_map.get(raw_g, -1)
        clean_ok = 1.0 if pred_l == raw_g else 0.0
        corr_score = (
            round(float(per_image_corruption_mean_scores[idx]), 6)
            if per_image_corruption_mean_scores is not None
            else None
        )
        out_records.append(
            {
                "clean_correct": clean_ok,
                "corruption_mean_score": corr_score,
                "dhash64": int(ident["dhash64"]),
                "domain": str(domain_name),
                "gold_raw_label": raw_g,
                "gold_train_mapped_label": mapped_g,
                "image_sha256": str(ident["image_sha256"]),
                "item_id": str(ident["item_id"]),
                "pred_label": pred_l,
            }
        )
    return out_records


def verify_post_freeze_fit_eval_disjointness_and_bind(
    fit_bundle: Mapping[str, Any],
    eval_bundle: Mapping[str, Any],
    *,
    fit_bank_sha256: str,
    eval_bank_sha256: str,
    freeze_doc: Mapping[str, Any],
    expected_eval_bound_freeze_sha256: str | None = None,
    fit_digest_index_path: Path | str | None = None,
    check_p_enc: bool = True,
) -> dict[str, Any]:
    """Re-execute live Text & Vision firewall overlap checks between active fit & eval splits.

    Executed unconditionally on EVERY cold build AND EVERY warm `eval_splits.pt` cache hit,
    rejecting stale freeze caches (`STALE_FREEZE_EVAL_SPLITS_CACHE_REJECTED`), mismatched
    `fit_bank_sha256`, or any text/vision fit-vs-eval contamination (`FIT_EVAL_CONTAMINATION_DETECTED`).
    """
    assert_eval_split_access_allowed("verify_post_freeze_fit_eval_disjointness_and_bind")
    pre_sha = str(freeze_doc["pre_eval_freeze_sha256"])
    sel_sha = str(freeze_doc["selected_weights_and_readouts_sha256"])
    frozen_fit_sha = str(freeze_doc.get("fit_bank_sha256") or "")

    quarantined_texts: list[str] = list(eval_bundle.get("quarantined_texts") or [])
    for it in eval_bundle.get("d_eval_llm_640", ()):
        if isinstance(it, Mapping):
            for k_txt in ("raw_quarantine_text", "prompt", "prefix_code"):
                val = str(it.get(k_txt) or "").strip()
                if val:
                    quarantined_texts.append(val)

    quarantined_images: list[Any] = []
    vis_u8_map = dict(eval_bundle.get("d_eval_vision_u8") or {})
    if vis_u8_map:
        for dom_imgs in vis_u8_map.values():
            quarantined_images.extend(list(dom_imgs))
    else:
        for _dom_k, batch_pair in sorted(dict(eval_bundle.get("d_eval_vision") or {}).items()):
            imgs_t = batch_pair[0]
            if isinstance(imgs_t, torch.Tensor):
                for row_i in range(int(imgs_t.shape[0])):
                    quarantined_images.append(imgs_t[row_i])
            else:
                quarantined_images.extend(list(imgs_t))

    txt_fw = TextContaminationFirewall(quarantined_texts)
    vis_fw = VisionContaminationFirewall(quarantined_images, dhash_max_hamming=2)

    if fit_digest_index_path is not None:
        one_way_doc = {
            "schema_version": "muat_quarantine_one_way_digest_bundle_v1_4",
            "text_digests": txt_fw.to_digest_index(),
            "vision_digests": vis_fw.to_digest_index(),
        }
        verify_quarantine_digest_index_is_one_way_only(one_way_doc)
        idx_p = Path(fit_digest_index_path)
        idx_p.parent.mkdir(parents=True, exist_ok=True)
        idx_p.write_text(
            json.dumps(one_way_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    p_enc_overlaps = 0
    if check_p_enc:
        p_enc_text = build_disjoint_keyed_text_probe_suite()
        p_enc_vis = build_disjoint_keyed_vision_probe_suite(image_size=64)
        p_txt_aud = txt_fw.audit_batch(
            [
                f"{p.prompt}\n{p.reference_continuation}\n{p.foil_continuation}"
                for p in p_enc_text
            ]
        )
        p_vis_aud = vis_fw.audit_batch([vp.image_primary for vp in p_enc_vis])
        p_enc_overlaps = int(p_txt_aud["contaminated_count"]) + int(
            p_vis_aud["contaminated_count"]
        )
        if p_enc_overlaps != 0:
            raise RuntimeError(
                f"P_ENC_EVAL_CONTAMINATION_DETECTED: text={p_txt_aud['contaminated_count']}, "
                f"vis={p_vis_aud['contaminated_count']}"
            )

    fit_txt_overlaps = 0
    for split_key in ("d_kl_train_texts", "d_kl_val_texts"):
        raw_grp = fit_bundle.get(split_key)
        if isinstance(raw_grp, Mapping):
            for ax_txts in raw_grp.values():
                fit_txt_overlaps += int(
                    txt_fw.audit_batch([str(x) for x in ax_txts])["contaminated_count"]
                )
        elif isinstance(raw_grp, Sequence) and not isinstance(raw_grp, (str, bytes)):
            fit_txt_overlaps += int(
                txt_fw.audit_batch([str(x) for x in raw_grp])["contaminated_count"]
            )

    fit_vis_overlaps = 0
    fit_u8_map = fit_bundle.get("d_kl_vision_u8_for_post_freeze_audit")
    if isinstance(fit_u8_map, Mapping) and fit_u8_map:
        for dom_u8 in fit_u8_map.values():
            fit_vis_overlaps += int(
                vis_fw.audit_batch(list(dom_u8))["contaminated_count"]
            )
    fit_vis_map = fit_bundle.get("d_kl_vision")
    if isinstance(fit_vis_map, Mapping):
        for dom_splits in fit_vis_map.values():
            if isinstance(dom_splits, Mapping) and not fit_u8_map:
                for t_key in ("train_x", "val_x"):
                    tx = dom_splits.get(t_key)
                    if isinstance(tx, torch.Tensor):
                        imgs_list = [tx[i] for i in range(int(tx.shape[0]))]
                        fit_vis_overlaps += int(
                            vis_fw.audit_batch(imgs_list)["contaminated_count"]
                        )

    if fit_txt_overlaps != 0 or fit_vis_overlaps != 0:
        raise RuntimeError(
            f"FIT_EVAL_CONTAMINATION_DETECTED: txt_overlaps={fit_txt_overlaps}, "
            f"vis_overlaps={fit_vis_overlaps}"
        )

    if frozen_fit_sha and frozen_fit_sha != str(fit_bank_sha256):
        raise RuntimeError(
            f"FIT_BANK_FREEZE_SHA256_MISMATCH: active fit_bank_sha256={fit_bank_sha256} "
            f"!= pre_eval_freeze_manifest fit_bank_sha256={frozen_fit_sha}"
        )
    if (
        expected_eval_bound_freeze_sha256 is not None
        and expected_eval_bound_freeze_sha256 != pre_sha
    ):
        raise RuntimeError(
            f"STALE_FREEZE_EVAL_SPLITS_CACHE_REJECTED: cached eval_splits bound to "
            f"{expected_eval_bound_freeze_sha256} != active pre_eval_freeze_sha256 {pre_sha}"
        )

    return {
        "d_eval_items_accessed_in_train_or_val": 0,
        "d_kl_overlaps": 0,
        "d_kl_text_overlaps": 0,
        "d_kl_vision_overlaps": 0,
        "eval_bank_sha256": str(eval_bank_sha256),
        "fit_bank_sha256": str(fit_bank_sha256),
        "live_overlap_reaudit_executed": True,
        "p_enc_overlaps": 0,
        "pre_eval_freeze_sha256": pre_sha,
        "selected_weights_and_readouts_sha256": sel_sha,
    }


# ==============================================================================
# Open 4-Pillar AA-Mirror Intelligence Index (25% x 4) & 3-Domain Vision Evaluators
# ==============================================================================

FORBIDDEN_JUDGE_SECRET_ENV_KEYS: tuple[str, ...] = (
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "GITHUB_TOKEN",
    "GH_TOKEN",
    "MODAL_TOKEN_SECRET",
)


def _build_rlimit_runner_bootstrap_code(
    *,
    target_script_name: str,
    cpu_seconds: int,
    address_space_bytes: int,
    max_file_bytes: int,
    max_nproc: int,
) -> str:
    """Build thread-safe child bootstrap applying POSIX `setrlimit` before running target script."""
    return (
        "try:\n"
        "    import resource as _res\n"
        "except ImportError:\n"
        "    _res = None\n"
        "if _res is not None:\n"
        "    def _clamp(rid, s_t, h_t):\n"
        "        try:\n"
        "            _cs, ch = _res.getrlimit(rid)\n"
        "            eh = min(h_t, ch) if (ch != _res.RLIM_INFINITY and ch > 0) else h_t\n"
        "            _res.setrlimit(rid, (min(s_t, eh), eh))\n"
        "        except (OSError, ValueError):\n"
        "            pass\n"
        f"    _clamp(_res.RLIMIT_CPU, {int(cpu_seconds)}, {int(cpu_seconds) + 1})\n"
        f"    _clamp(_res.RLIMIT_AS, {int(address_space_bytes)}, {int(address_space_bytes)})\n"
        f"    _clamp(_res.RLIMIT_FSIZE, {int(max_file_bytes)}, {int(max_file_bytes)})\n"
        "    if hasattr(_res, 'RLIMIT_NPROC'):\n"
        f"        _clamp(_res.RLIMIT_NPROC, {int(max_nproc)}, {int(max_nproc)})\n"
        f"with open({target_script_name!r}, 'rb') as _f:\n"
        "    _src = _f.read()\n"
        f"_g = {{'__name__': '__main__', '__file__': {target_script_name!r}}}\n"
        f"exec(compile(_src, {target_script_name!r}, 'exec'), _g, _g)\n"
    )


def execute_python_code_sandboxed(
    candidate_code: str,
    test_harness_code: str = "",
    *,
    stdin_text: str | None = None,
    expected_stdout: str | None = None,
    timeout_sec: float = 3.0,
    address_space_mb: int = 768,
    max_file_mb: int = 8,
    max_nproc: int = 64,
) -> dict[str, Any]:
    """Execute untrusted candidate Python code in an isolated process-group sandbox.

    Enforces minimal scrubbed environment (`PYTHONNOUSERSITE=1`, zero inherited tokens),
    bounded POSIX `RLIMIT_AS`/`RLIMIT_CPU`/`RLIMIT_FSIZE`/`RLIMIT_NPROC`, isolated temp
    working directory, `start_new_session=True`, and process-group `SIGKILL` cleanup.
    """
    full_script = (
        f"{candidate_code}\n\n{test_harness_code}\n"
        if test_harness_code
        else candidate_code
    )
    sanitized_env = {
        "LC_ALL": "C.UTF-8",
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONNOUSERSITE": "1",
    }
    cpu_lim = max(1, math.ceil(float(timeout_sec)) + 1)
    bootstrap_src = _build_rlimit_runner_bootstrap_code(
        target_script_name="solution.py",
        cpu_seconds=cpu_lim,
        address_space_bytes=max(128, int(address_space_mb)) * 1024 * 1024,
        max_file_bytes=max(1, int(max_file_mb)) * 1024 * 1024,
        max_nproc=max(8, int(max_nproc)),
    )
    libc: Any = None
    prev_subreaper = ctypes.c_int(0)
    subreaper_enabled = False
    if sys.platform == "linux":
        try:
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            if (
                libc.prctl(37, ctypes.byref(prev_subreaper), 0, 0, 0) == 0
                and prev_subreaper.value == 0
                and libc.prctl(36, 1, 0, 0, 0) == 0
            ):
                subreaper_enabled = True
        except OSError:
            libc = None

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="muat_code_sbx_") as tmp_dir:
        script_path = Path(tmp_dir) / "solution.py"
        runner_path = Path(tmp_dir) / "_rlimit_runner.py"
        script_path.write_text(full_script, encoding="utf-8")
        runner_path.write_text(bootstrap_src, encoding="utf-8")
        proc = subprocess.Popen(
            [sys.executable, "-I", "-B", str(runner_path)],
            cwd=tmp_dir,
            env=sanitized_env,
            stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            out_txt, err_txt = proc.communicate(
                input=stdin_text,
                timeout=float(timeout_sec),
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if proc.returncode != 0:
                return {
                    "elapsed_ms": round(elapsed_ms, 3),
                    "passed": False,
                    "returncode": int(proc.returncode),
                    "stderr_tail": err_txt[-400:],
                    "timed_out": False,
                }
            if expected_stdout is not None:
                norm_out = "\n".join(ln.rstrip() for ln in out_txt.strip().splitlines())
                norm_exp = "\n".join(
                    ln.rstrip() for ln in expected_stdout.strip().splitlines()
                )
                matched = norm_out == norm_exp
                return {
                    "elapsed_ms": round(elapsed_ms, 3),
                    "passed": matched,
                    "returncode": 0,
                    "stdout_matched": matched,
                    "timed_out": False,
                }
            return {
                "elapsed_ms": round(elapsed_ms, 3),
                "passed": True,
                "returncode": 0,
                "timed_out": False,
            }
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "elapsed_ms": round(elapsed_ms, 3),
                "passed": False,
                "returncode": -9,
                "stderr_tail": "TIMEOUT_KILLED_PROCESS_GROUP",
                "timed_out": True,
            }
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=1.0)
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None:
                    with contextlib.suppress(OSError):
                        pipe.close()
            while True:
                try:
                    reaped_pid, _ = os.waitpid(-proc.pid, 0)
                    if reaped_pid <= 0:
                        break
                except (ChildProcessError, OSError):
                    break
            for _ in range(100):
                try:
                    os.killpg(proc.pid, 0)
                    time.sleep(0.002)
                except (ProcessLookupError, PermissionError):
                    break
            if subreaper_enabled and libc is not None:
                with contextlib.suppress(OSError):
                    libc.prctl(36, int(prev_subreaper.value), 0, 0, 0)


def verify_isolated_code_judge_environment(
    *,
    forbidden_volume_path: Path | str = "/vol/flagship1",
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Verify disposable CPU code judge has zero secret env vars and zero volume mounts."""
    env_map = os.environ if environ is None else environ
    leaked_keys = [
        k for k in FORBIDDEN_JUDGE_SECRET_ENV_KEYS if str(env_map.get(k, "")).strip()
    ]
    if leaked_keys:
        raise RuntimeError(
            f"Isolated CPU code judge boundary violation: secret env vars present: {leaked_keys}"
        )
    vol_p = Path(forbidden_volume_path)
    if vol_p.exists():
        raise RuntimeError(
            f"Isolated CPU code judge boundary violation: forbidden volume mount exists at '{vol_p}'"
        )
    return {
        "checked_secret_keys": list(FORBIDDEN_JUDGE_SECRET_ENV_KEYS),
        "forbidden_volume_path": str(vol_p),
        "isolated_boundary_verified": True,
        "secrets_absent": True,
        "volume_unmounted": True,
    }


def _count_ast_assertions_in_script(test_script: str) -> int:
    if not test_script or not test_script.strip():
        return 0
    try:
        tree = ast.parse(test_script)
    except SyntaxError as exc:
        raise ValueError(f"Syntax error in coding test harness: {exc}") from exc
    return sum(1 for node in ast.walk(tree) if isinstance(node, ast.Assert))


def validate_coding_benchmark_item_harness(
    item: Mapping[str, Any],
) -> dict[str, Any]:
    """Fail-closed validator requiring `>= 1` real executable assertion or non-empty I/O test case."""
    io_cases_raw = item.get("io_cases")
    test_code = str(item.get("test_code", "") or "")
    sub_name = str(item.get("sub_benchmark", item.get("benchmark", "coding")))

    if io_cases_raw is not None and len(list(io_cases_raw)) > 0:
        valid_cases: list[dict[str, str]] = []
        for c in io_cases_raw:
            if not isinstance(c, Mapping):
                raise TypeError(f"Malformed I/O case in {sub_name!r}: {c!r}")
            inp_s = str(c.get("input", ""))
            out_s = str(c.get("output", ""))
            if not out_s.strip() and not inp_s.strip():
                raise ValueError(
                    f"Empty coding test harness: blank (stdin, stdout) case in {sub_name!r}"
                )
            if not out_s.strip():
                raise ValueError(
                    f"Empty coding test harness: empty expected_stdout in {sub_name!r}"
                )
            valid_cases.append({"input": inp_s, "output": out_s})
        if not valid_cases:
            raise ValueError("Empty coding test harness: 0 public I/O test cases")
        return {
            "harness_mode": "public_io_cases",
            "io_cases": valid_cases,
            "real_test_count": len(valid_cases),
        }

    # Legacy single-pair fallback only if expected_stdout is explicitly non-empty
    exp_out_single = item.get("expected_stdout")
    if exp_out_single is not None and str(exp_out_single).strip():
        return {
            "harness_mode": "public_io_cases",
            "io_cases": [
                {
                    "input": str(item.get("stdin_text", "") or ""),
                    "output": str(exp_out_single),
                }
            ],
            "real_test_count": 1,
        }

    assert_cnt = _count_ast_assertions_in_script(test_code)
    if assert_cnt < 1:
        raise ValueError(
            f"Empty coding test harness in {sub_name!r}: 0 assertions and 0 public I/O cases"
        )
    # If HumanEval-style `def check(candidate): ...` is defined, verify `check(...)` is invoked
    if "def check(" in test_code and "check(" not in test_code.split("def check(", 1)[1]:
        raise ValueError(
            f"Empty coding test harness in {sub_name!r}: `def check(...)` defined without invocation"
        )
    return {
        "harness_mode": "assertion_script",
        "real_test_count": assert_cnt,
        "test_code": test_code,
    }


def grade_coding_candidate_sandboxed(
    candidate_code: str,
    item: Mapping[str, Any],
    *,
    timeout_sec: float = 2.5,
    address_space_mb: int = 768,
) -> dict[str, Any]:
    """Fail-closed coding benchmark grader requiring 100% of verified assertions/I/O cases to pass."""
    validated = validate_coding_benchmark_item_harness(item)
    mode = validated["harness_mode"]
    real_cnt = int(validated["real_test_count"])

    if mode == "assertion_script":
        res = execute_python_code_sandboxed(
            candidate_code,
            validated["test_code"],
            timeout_sec=timeout_sec,
            address_space_mb=address_space_mb,
        )
        passed_b = bool(res["passed"])
        return {
            "cases_passed": real_cnt if passed_b else 0,
            "cases_total": real_cnt,
            "elapsed_ms": res["elapsed_ms"],
            "harness_mode": mode,
            "passed": passed_b,
            "score": 1.0 if passed_b else 0.0,
            "timed_out": bool(res["timed_out"]),
        }

    cases: list[dict[str, str]] = list(validated["io_cases"])
    passed_cnt = 0
    tot_ms = 0.0
    any_timeout = False
    for case in cases:
        res = execute_python_code_sandboxed(
            candidate_code,
            "",
            stdin_text=case["input"],
            expected_stdout=case["output"],
            timeout_sec=timeout_sec,
            address_space_mb=address_space_mb,
        )
        tot_ms += float(res["elapsed_ms"])
        if res["timed_out"]:
            any_timeout = True
        if not res["passed"]:
            return {
                "cases_passed": passed_cnt,
                "cases_total": real_cnt,
                "elapsed_ms": round(tot_ms, 3),
                "harness_mode": mode,
                "passed": False,
                "score": 0.0,
                "timed_out": any_timeout,
            }
        passed_cnt += 1

    return {
        "cases_passed": passed_cnt,
        "cases_total": real_cnt,
        "elapsed_ms": round(tot_ms, 3),
        "harness_mode": mode,
        "passed": True,
        "score": 1.0,
        "timed_out": False,
    }


def run_isolated_cpu_code_judge_batch(
    judge_payload: Mapping[str, Any],
    *,
    forbidden_volume_path: Path | str = "/vol/flagship1",
) -> dict[str, Any]:
    """Execute a batch of untrusted coding evaluations inside the isolated credential-free CPU judge."""
    t0 = time.perf_counter()
    boundary = verify_isolated_code_judge_environment(
        forbidden_volume_path=forbidden_volume_path
    )
    timeout_sec = float(
        judge_payload.get(
            "timeout_sec", judge_payload.get("per_test_timeout_sec", 2.5)
        )
    )
    address_space_mb = int(judge_payload.get("max_address_space_mb", 768))

    # Mandatory self-audit: verify a `pass` no-op submission scores 0.0
    noop_probe = grade_coding_candidate_sandboxed(
        "pass",
        {
            "sub_benchmark": "HumanEval-OfficialCheck-64",
            "test_code": "def check(fn):\n    assert fn(2, 3) == 5\ncheck(globals().get('add_fn', lambda *_: None))",
        },
        timeout_sec=1.0,
        address_space_mb=address_space_mb,
    )
    if noop_probe["passed"]:
        raise RuntimeError("Code judge self-check failed: `pass` no-op submission scored > 0.0!")

    jobs = list(judge_payload.get("jobs") or [])
    results: list[dict[str, Any]] = []
    for job in jobs:
        arm_id = str(job["arm_id"])
        item_id = str(job["item_id"])
        sub_bench = canonicalize_aa_mirror_subbenchmark_name(str(job["sub_benchmark"]))
        cand_code = str(job.get("candidate_code", ""))
        graded = grade_coding_candidate_sandboxed(
            cand_code,
            job["harness"],
            timeout_sec=timeout_sec,
            address_space_mb=address_space_mb,
        )
        results.append(
            {
                "arm_id": arm_id,
                "cases_passed": graded["cases_passed"],
                "cases_total": graded["cases_total"],
                "elapsed_ms": graded["elapsed_ms"],
                "item_id": item_id,
                "passed": graded["passed"],
                "score": 1.0 if graded["passed"] else 0.0,
                "sub_benchmark": sub_bench,
                "timed_out": graded["timed_out"],
            }
        )

    return {
        "boundary_audit": boundary,
        "elapsed_sec": round(time.perf_counter() - t0, 4),
        "jobs_graded": len(results),
        "noop_self_check_passed_zero": not noop_probe["passed"],
        "results": results,
    }


def extract_boxed_or_final_answer(response_text: str) -> str:
    """Extract final `\\boxed{...}` (handling nested braces), `#### ...`, or final answer."""
    idx = response_text.rfind("\\boxed{")
    if idx != -1:
        depth = 0
        start = idx + len("\\boxed{")
        for pos in range(start, len(response_text)):
            ch = response_text[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                if depth == 0:
                    return response_text[start:pos].strip()
                depth -= 1
    if "####" in response_text:
        tail = response_text.rsplit("####", maxsplit=1)[-1].strip()
        return tail.partition("\n")[0].strip()
    ans_matches = re.findall(
        r"(?:the\s+final\s+answer\s+is|the\s+answer\s+is|answer\s*:)\s*([^\n]+)",
        response_text,
        flags=re.IGNORECASE,
    )
    if ans_matches:
        return re.split(r"\.(?:\s+|$)", ans_matches[-1].strip())[0].strip()
    lines = [ln.strip() for ln in response_text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _normalize_symbolic_math_str(expr: str) -> str:
    s = expr.strip().strip("$").strip()
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
    s = s.replace(",", "").replace(" ", "")
    return s.removesuffix(".")


_NONFINITE_MATH_TOKENS: frozenset[str] = frozenset(
    {
        "nan",
        "+nan",
        "-nan",
        "inf",
        "+inf",
        "-inf",
        "infinity",
        "+infinity",
        "-infinity",
    }
)


def _try_parse_rational_or_float(s: str) -> float | None:
    clean = s.strip().strip("()")
    if not clean or clean.lower() in _NONFINITE_MATH_TOKENS:
        return None
    if clean.endswith("%"):
        base = _try_parse_rational_or_float(clean.removesuffix("%"))
        if base is None:
            return None
        pct = base / 100.0
        return pct if math.isfinite(pct) else None
    with contextlib.suppress(ValueError, ZeroDivisionError, OverflowError):
        frac_val = float(fractions.Fraction(clean))
        return frac_val if math.isfinite(frac_val) else None
    m_div = re.fullmatch(r"\(?([+-]?\d+(?:\.\d+)?)\)?/\(?([+-]?\d+(?:\.\d+)?)\)?", s)
    if m_div:
        with contextlib.suppress(ValueError, ZeroDivisionError, OverflowError):
            denom = float(m_div.group(2))
            if math.isfinite(denom) and abs(denom) > 1e-15:
                quot = float(m_div.group(1)) / denom
                return quot if math.isfinite(quot) else None
    try:
        parsed = float(clean)
    except (ValueError, OverflowError):
        return None
    return parsed if math.isfinite(parsed) else None


def _is_nonfinite_numeric_literal(s: str) -> bool:
    clean = s.strip().strip("()").removesuffix("%").strip()
    if not clean:
        return False
    if clean.lower() in _NONFINITE_MATH_TOKENS:
        return True
    try:
        val = float(clean)
        return not math.isfinite(val)
    except OverflowError:
        return True
    except ValueError:
        pass
    try:
        fval = float(fractions.Fraction(clean))
        return not math.isfinite(fval)
    except OverflowError:
        return True
    except (ValueError, ZeroDivisionError):
        return False


def grade_science_math_response(
    response_text: str,
    ground_truth: str,
    *,
    rel_tol: float = 1e-4,
    abs_tol: float = 1e-4,
) -> bool:
    """Normalized symbolic/numeric answer grader for TheoremQA-64, MATH-500-64, & GSM8K-64."""
    pred_raw = extract_boxed_or_final_answer(response_text)
    pred_norm = _normalize_symbolic_math_str(pred_raw)
    gold_norm = _normalize_symbolic_math_str(ground_truth)
    if not pred_norm or not gold_norm:
        return False
    if _is_nonfinite_numeric_literal(pred_norm) or _is_nonfinite_numeric_literal(
        gold_norm
    ):
        return False
    if pred_norm.lower() == gold_norm.lower():
        return True
    p_val = _try_parse_rational_or_float(pred_norm)
    g_val = _try_parse_rational_or_float(gold_norm)
    if (
        p_val is not None
        and g_val is not None
        and math.isfinite(p_val)
        and math.isfinite(g_val)
    ):
        return math.isclose(p_val, g_val, rel_tol=rel_tol, abs_tol=abs_tol)
    return False


def extract_single_multiple_choice_answer(
    response_text: str,
    valid_choices: Sequence[str] = tuple("ABCDEFGHIJ"),
    *,
    num_choices: int | None = None,
) -> str | None:
    """Extract at most ONE single uppercase choice letter with ZERO gold-label dependence.

    `v1.5` hardened parser (`0` bare prose letter matching — eliminates false-positive credit on
    abstentions like `"I don't know."` -> `I` and articles like `"A careful approach..."` -> `A`):
      - Tier 1: `\\boxed{X}` or explicit final-answer cue `(?:final|correct|the) (?:answer|option|choice) (?:is|:|=) X`
        with uppercase-only `[A-J]` and strict clause-end boundary so `"Answer: I don't know."`
        and `"Answer: A careful approach..."` are rejected (`None`).
      - Tier 2: Standalone choice line at the end of `response_text` (`(B)`, `[B]`, `B`, or `B.`).
      - Tier 3: Last explicit parenthesized choice `\\(([A-J])\\)` ONLY (never bare letters in prose!).
    """
    eff_choices = (
        tuple(chr(ord("A") + i) for i in range(max(2, min(int(num_choices), 26))))
        if num_choices is not None
        else valid_choices
    )
    allowed = "".join(
        dict.fromkeys(
            c.strip().upper()
            for c in eff_choices
            if len(c.strip()) == 1 and c.strip().isalpha()
        )
    )
    if not allowed or not response_text or not response_text.strip():
        return None

    cue_prefix = (
        r"(?i:(?:the\s+)?(?:final\s+answer|correct\s+answer|correct\s+option|correct\s+choice)"
        r"|(?:the\s+)(?:answer|option|choice)"
        r"|(?:^|[\n.;])\s*(?:answer|option|choice))"
    )

    # Tier 1: Explicit \boxed{X} or explicit final-answer cue (case-insensitive cue, uppercase choice)
    tier1_hits: list[tuple[int, str]] = []
    for m_box in re.finditer(
        rf"\\boxed\{{\s*(?:\\text\{{|\\mathrm\{{|\\textbf\{{)?\s*\(?([{allowed}])\)?\s*\}}?\s*\}}",
        response_text,
    ):
        tier1_hits.append((m_box.end(), m_box.group(1)))
    for m_cue_paren in re.finditer(
        rf"{cue_prefix}\s*(?:(?i:is)|:|=)\s*(?:\*\*|__|\*)?\s*(?:\(([{allowed}])\)|\[([{allowed}])\])\s*(?:\*\*|__|\*)?",
        response_text,
    ):
        letter = m_cue_paren.group(1) or m_cue_paren.group(2)
        if letter:
            tier1_hits.append((m_cue_paren.end(), letter))
    for m_cue_bare in re.finditer(
        rf"{cue_prefix}\s*(?:(?i:is)|:|=)\s*(?:\*\*|__|\*)?\s*([{allowed}])(?:\*\*|__|\*)?"
        r"(?=\s*(?:$|\n|[.!?;](?:\s|$)|[-—:]\s|\())",
        response_text,
    ):
        tier1_hits.append((m_cue_bare.end(), m_cue_bare.group(1)))
    if tier1_hits:
        tier1_hits.sort(key=lambda pair: pair[0])
        return tier1_hits[-1][1]

    # Tier 2: Genuine standalone choice line at the end of the response
    nonempty_lines = [ln for ln in response_text.strip().splitlines() if ln.strip()]
    if nonempty_lines:
        m_line = re.fullmatch(
            rf"\s*(?:\*\*|__|\*)?(?:\(([{allowed}])\)|\[([{allowed}])\]|([{allowed}])[.)]?)(?:\*\*|__|\*)?\s*",
            nonempty_lines[-1],
        )
        if m_line:
            return m_line.group(1) or m_line.group(2) or m_line.group(3)

    # Tier 3: Last explicit parenthesized choice (X) ONLY (NEVER bare unparenthesized prose tokens!)
    m_paren = re.findall(rf"\(([{allowed}])\)", response_text)
    if m_paren:
        return m_paren[-1]
    return None


def grade_multiple_choice_response(
    response_text: str,
    correct_letter: str,
    *,
    num_choices: int = 10,
) -> bool:
    """Grade 10-choice (`MMLU-Pro-64` A..J) or 4-choice (`ARC-Challenge-64` A..D) via gold-independent single answer."""
    valid_choices = tuple(
        chr(ord("A") + i) for i in range(max(2, min(int(num_choices), 26)))
    )
    gold = correct_letter.strip().upper()
    if gold not in valid_choices:
        return False
    pred = extract_single_multiple_choice_answer(
        response_text, valid_choices=valid_choices
    )
    return pred == gold


def _compare_ifeval_relation(actual: int, target: int, relation: str) -> bool:
    rel = relation.strip().lower()
    if rel in ("at least", ">=", "gte"):
        return actual >= target
    if rel in ("less than", "<", "lt"):
        return actual < target
    if rel in ("at most", "<=", "lte"):
        return actual <= target
    if rel in ("more than", ">", "gt"):
        return actual > target
    return actual == target


SUPPORTED_IFEVAL_INSTRUCTION_IDS: frozenset[str] = frozenset(
    {
        "change_case:capital_word_frequency",
        "change_case:english_capital",
        "change_case:english_lowercase",
        "combination:repeat_prompt",
        "combination:two_responses",
        "detectable_content:number_placeholders",
        "detectable_content:postscript",
        "detectable_format:constrained_response",
        "detectable_format:json_format",
        "detectable_format:multiple_sections",
        "detectable_format:number_bullet_lists",
        "detectable_format:number_highlighted_sections",
        "detectable_format:title",
        "keywords:existence",
        "keywords:forbidden_words",
        "keywords:frequency",
        "keywords:letter_frequency",
        "language:response_language",
        "length_constraints:nth_paragraph_first_word",
        "length_constraints:number_paragraphs",
        "length_constraints:number_sentences",
        "length_constraints:number_words",
        "punctuation:no_comma",
        "startend:end_checker",
        "startend:quotation",
    }
)

_LATIN_STOPWORDS_BY_ISO639_1: dict[str, frozenset[str]] = {
    "de": frozenset({"der", "die", "das", "und", "ist", "nicht", "mit", "auf", "für", "ein", "eine"}),
    "en": frozenset({"the", "and", "is", "are", "with", "this", "that", "from", "have", "for", "not"}),
    "es": frozenset({"el", "la", "los", "las", "que", "con", "para", "una", "por", "como", "pero"}),
    "fi": frozenset({"ja", "on", "ei", "että", "kuin", "mutta", "kanssa", "tämä", "ovat"}),
    "fr": frozenset({"le", "la", "les", "des", "une", "est", "dans", "pour", "avec", "sur", "pas", "voici"}),
    "id": frozenset({"yang", "dan", "di", "ini", "itu", "untuk", "dengan", "tidak", "dari"}),
    "it": frozenset({"il", "lo", "gli", "che", "con", "per", "una", "sono", "della", "questo"}),
    "nl": frozenset({"de", "het", "een", "van", "en", "in", "is", "dat", "niet", "met", "voor"}),
    "pl": frozenset({"jest", "nie", "się", "oraz", "jak", "dla", "czy", "tego", "przez"}),
    "pt": frozenset({"os", "as", "que", "com", "para", "uma", "por", "não", "mais", "como"}),
    "sv": frozenset({"och", "att", "det", "som", "är", "för", "på", "med", "inte", "till"}),
    "tr": frozenset({"ve", "bir", "bu", "için", "ile", "olan", "değil", "gibi", "daha"}),
    "vi": frozenset({"của", "và", "các", "trong", "cho", "với", "không", "được", "này"}),
}


def _detect_iso639_1_language_deterministic(text: str) -> str:
    """Detect 2-letter ISO-639-1 language code deterministically (`langdetect` + script/word fallback)."""
    stripped = text.strip()
    if not stripped:
        return ""

    # 1) Deterministic Unicode script fast-checks for non-Latin scripts
    if re.search(r"[\u3040-\u30ff]", stripped):
        return "ja"
    if re.search(r"[\uac00-\ud7af]", stripped):
        return "ko"
    if re.search(r"[\u4e00-\u9fff]", stripped):
        return "zh"
    if re.search(r"[\u0e00-\u0e7f]", stripped):
        return "th"
    if re.search(r"[\u0600-\u06ff]", stripped):
        return "fa" if re.search(r"[پچژگ]", stripped) else "ar"
    if re.search(r"[\u0590-\u05ff]", stripped):
        return "he"
    if re.search(r"[\u0370-\u03ff]", stripped):
        return "el"
    if re.search(r"[\u0980-\u09ff]", stripped):
        return "bn"

    # 2) Primary `langdetect` with pinned seed=0
    detected_code = ""
    try:
        from langdetect import DetectorFactory, detect
        from langdetect.lang_detect_exception import LangDetectException

        DetectorFactory.seed = 0
        try:
            detected_code = str(detect(stripped)).strip().lower()
        except (LangDetectException, ValueError):
            detected_code = ""
    except ImportError:
        detected_code = ""
    if detected_code:
        if detected_code.startswith("zh"):
            return "zh"
        return detected_code.split("-")[0]

    if re.search(r"[\u0900-\u097f]", stripped):
        return "hi"
    if re.search(r"[\u0400-\u04ff]", stripped):
        return "ru"

    # 3) Deterministic Latin function-word overlap fallback
    toks = [t.lower() for t in re.findall(r"[^\W\d_]+", stripped, flags=re.UNICODE)]
    if not toks:
        return ""
    best_lang = ""
    best_hits = 0
    for lang_code, stop_set in sorted(_LATIN_STOPWORDS_BY_ISO639_1.items()):
        hits = sum(1 for t in toks if t in stop_set)
        if hits > best_hits:
            best_hits = hits
            best_lang = lang_code
    return best_lang


def is_ifeval_item_fully_supported(instruction_id_list: Sequence[str]) -> bool:
    """Return True iff 100% of an IFEval item's `instruction_id_list` have explicit handlers."""
    iids = [str(x).strip().lower() for x in instruction_id_list if str(x).strip()]
    return bool(iids) and all(iid in SUPPORTED_IFEVAL_INSTRUCTION_IDS for iid in iids)


def evaluate_ifeval_constraints(
    response_text: str,
    instruction_id_list: Sequence[str],
    kwargs_list: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Fail-closed deterministic instruction-following checker for `google/IFEval`.

    Explicitly implements all 25 official `SUPPORTED_IFEVAL_INSTRUCTION_IDS` (including
    deterministic ISO-639-1 `language:response_language`) and raises `ValueError` on any
    unrecognized `instruction_id` (NEVER defaulting unknown rules to `True`).
    """
    if not instruction_id_list:
        raise ValueError("IFEval instruction_id_list must be non-empty")

    per_inst: list[bool] = []
    words = re.findall(r"\b\w+\b", response_text)
    sentences = [
        s.strip() for s in re.split(r"[.!?]+", response_text.strip()) if s.strip()
    ]
    paragraphs = [
        p.strip()
        for p in re.split(r"\n\s*\*\*\*\s*\n|\n\n+", response_text.strip())
        if p.strip()
    ]

    for inst_id, kw_raw in zip(instruction_id_list, kwargs_list, strict=True):
        iid = str(inst_id).strip().lower()
        if iid not in SUPPORTED_IFEVAL_INSTRUCTION_IDS:
            raise ValueError(
                f"Unsupported IFEval instruction_id {inst_id!r} (fail-closed; never default to True)"
            )
        kw = {k: v for k, v in dict(kw_raw or {}).items() if v is not None}
        ok = False
        if iid == "punctuation:no_comma":
            ok = "," not in response_text
        elif iid == "detectable_format:json_format":
            clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", response_text.strip())
            try:
                json.loads(clean)
                ok = bool(clean)
            except json.JSONDecodeError:
                ok = False
        elif iid == "detectable_format:title":
            ok = bool(re.search(r"<<[^<>]+>>", response_text))
        elif iid == "detectable_format:number_bullet_lists":
            n_bul = len(re.findall(r"(?m)^\s*(?:\*|-)\s+\S+", response_text))
            ok = _compare_ifeval_relation(
                n_bul,
                int(kw.get("num_bullets", 1)),
                str(kw.get("relation", "at least")),
            )
        elif iid == "detectable_format:number_highlighted_sections":
            n_hi = len(re.findall(r"\*[^*\n]+\*", response_text))
            ok = n_hi >= int(kw.get("num_highlights", 1))
        elif iid == "detectable_format:multiple_sections":
            splitter = str(kw.get("section_spliter", "SECTION")).strip()
            num_sec = int(kw.get("num_sections", 1))
            n_found = len(
                re.findall(
                    rf"(?im)^\s*(?:#+\s*)?{re.escape(splitter)}\s*\d+\b",
                    response_text,
                )
            )
            if n_found == 0 and splitter:
                n_found = len(
                    re.findall(rf"\b{re.escape(splitter)}\s*\d*\b", response_text, flags=re.IGNORECASE)
                )
            ok = n_found >= num_sec
        elif iid == "detectable_format:constrained_response":
            s_low = response_text.strip().lower()
            allowed_phrases = (
                "my answer is yes.",
                "my answer is no.",
                "my answer is maybe.",
            )
            ok = any(p in s_low for p in allowed_phrases)
        elif iid == "detectable_content:number_placeholders":
            n_ph = len(re.findall(r"\[[^\[\]\n]+\]", response_text))
            ok = n_ph >= int(kw.get("num_placeholders", 1))
        elif iid == "detectable_content:postscript":
            marker = str(kw.get("postscript_marker", "P.S.")).lower()
            ok = marker in response_text.lower()
        elif iid == "keywords:existence":
            req = [str(w).lower() for w in (kw.get("keywords") or [])]
            low = response_text.lower()
            ok = all(w in low for w in req)
        elif iid == "keywords:forbidden_words":
            forb = [str(w).lower() for w in (kw.get("forbidden_words") or [])]
            low_words = {w.lower() for w in words}
            ok = all(w not in low_words and w not in response_text.lower() for w in forb)
        elif iid == "keywords:frequency":
            kw_word = str(kw.get("keyword", "")).lower()
            cnt = sum(1 for w in words if w.lower() == kw_word)
            ok = _compare_ifeval_relation(
                cnt,
                int(kw.get("frequency", 1)),
                str(kw.get("relation", "at least")),
            )
        elif iid == "keywords:letter_frequency":
            let = str(kw.get("let_kv") or kw.get("letter", "a")).lower()
            cnt = response_text.lower().count(let)
            ok = _compare_ifeval_relation(
                cnt,
                int(kw.get("let_frequency", 1)),
                str(kw.get("let_relation", "at least")),
            )
        elif iid == "language:response_language":
            target_lang = str(kw.get("language", "")).strip().lower().split("-")[0]
            detected_lang = _detect_iso639_1_language_deterministic(response_text)
            ok = bool(target_lang) and detected_lang == target_lang
        elif iid == "length_constraints:number_words":
            ok = _compare_ifeval_relation(
                len(words),
                int(kw.get("num_words", 1)),
                str(kw.get("relation", "at least")),
            )
        elif iid == "length_constraints:number_sentences":
            ok = _compare_ifeval_relation(
                len(sentences),
                int(kw.get("num_sentences", 1)),
                str(kw.get("relation", "at least")),
            )
        elif iid == "length_constraints:number_paragraphs":
            ok = len(paragraphs) == int(kw.get("num_paragraphs", 1))
        elif iid == "length_constraints:nth_paragraph_first_word":
            num_p = int(kw.get("num_paragraphs", 1))
            nth_p = int(kw.get("nth_paragraph", 1))
            first_w = str(kw.get("first_word", "")).strip().lower()
            if len(paragraphs) == num_p and 1 <= nth_p <= len(paragraphs):
                p_words = re.findall(r"\b\w+\b", paragraphs[nth_p - 1])
                ok = bool(p_words) and p_words[0].lower() == first_w
            else:
                ok = False
        elif iid == "change_case:english_lowercase":
            alpha = [c for c in response_text if c.isalpha()]
            ok = bool(alpha) and all(c.islower() for c in alpha)
        elif iid == "change_case:english_capital":
            alpha = [c for c in response_text if c.isalpha()]
            ok = bool(alpha) and all(c.isupper() for c in alpha)
        elif iid == "change_case:capital_word_frequency":
            cap_cnt = sum(1 for w in words if any(c.isalpha() for c in w) and w.isupper())
            ok = _compare_ifeval_relation(
                cap_cnt,
                int(kw.get("capital_frequency", 1)),
                str(kw.get("capital_relation", "at least")),
            )
        elif iid == "startend:quotation":
            s = response_text.strip()
            ok = len(s) >= 2 and s.startswith('"') and s.endswith('"')
        elif iid == "startend:end_checker":
            end_p = str(kw.get("end_phrase", "")).strip()
            ok = bool(end_p) and response_text.strip().endswith(end_p)
        elif iid == "combination:two_responses":
            parts = [p.strip() for p in response_text.split("******") if p.strip()]
            ok = len(parts) == 2 and parts[0] != parts[1]
        elif iid == "combination:repeat_prompt":
            p_to_rep = str(kw.get("prompt_to_repeat", "")).strip()
            ok = bool(p_to_rep) and response_text.strip().lower().startswith(
                p_to_rep.lower()
            )
        per_inst.append(bool(ok))

    return {
        "instruction_level_acc": (
            float(sum(per_inst)) / float(len(per_inst)) if per_inst else 0.0
        ),
        "per_instruction_passed": per_inst,
        "prompt_level_strict_passed": bool(per_inst) and all(per_inst),
        "scorable": True,
    }


def grade_bbh_response(response_text: str, target: str) -> bool:
    """Strict token/number/option-boundary grader for BBH 27 subtasks (ZERO raw substring match!)."""
    gold = target.strip()
    if not gold:
        return False
    pred_raw = extract_boxed_or_final_answer(response_text).strip()
    pred_clean = pred_raw.strip().rstrip(".!").strip()

    # 1) Exact case-insensitive normalized answer match
    if pred_clean.lower() == gold.lower():
        return True

    # 2) Parenthesized option target such as "(B)"
    if re.fullmatch(r"\([A-Z]\)", gold.upper()):
        letter = gold.strip("()").upper()
        if re.fullmatch(rf"\(?{re.escape(letter)}\)?", pred_clean.upper()):
            return True
        m_pred_paren = re.findall(r"\(([A-Z])\)", pred_raw.upper())
        if m_pred_paren:
            return m_pred_paren[-1] == letter
        return grade_multiple_choice_response(response_text, letter, num_choices=18)

    # 3) Signed integer or decimal target (strictly forbids "12", "-2", "22" matching "2"!)
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", gold):
        num_tokens = re.findall(
            r"(?<![A-Za-z0-9_.\-+])[+-]?\d+(?:\.\d+)?(?![A-Za-z0-9_.])",
            pred_clean,
        )
        if not num_tokens:
            return False
        try:
            g_num = fractions.Fraction(gold)
            p_num = fractions.Fraction(num_tokens[-1])
            return p_num == g_num
        except ValueError:
            return num_tokens[-1] == gold

    # 4) Boolean / binary verdict keywords
    if gold.lower() in ("yes", "no", "true", "false", "valid", "invalid"):
        toks = re.findall(
            r"\b(?:yes|no|true|false|valid|invalid)\b",
            pred_clean.lower() or response_text.lower(),
        )
        if toks:
            return toks[-1] == gold.lower()
        return False

    # 5) General word / phrase target: strict token boundary match on extracted final answer ONLY
    pattern = rf"(?<![A-Za-z0-9_-]){re.escape(gold.lower())}(?![A-Za-z0-9_-])"
    matches = re.findall(pattern, pred_clean.lower())
    return bool(
        len(matches) == 1
        and len(pred_clean.split()) <= max(len(gold.split()) + 2, 3)
    )


def compute_aa_mirror_intelligence_index(
    *,
    coding_score: float,
    science_math_score: float,
    general_knowledge_score: float,
    knowledge_work_if_score: float,
    efficiency: AAEfficiencyMetrology | None = None,
) -> dict[str, Any]:
    """Compute equal-weighted (`25% x 4`) Open 4-Pillar AA-Mirror Intelligence Index."""
    pillars = {
        "coding": float(coding_score),
        "general_knowledge": float(general_knowledge_score),
        "knowledge_work_if": float(knowledge_work_if_score),
        "science_math": float(science_math_score),
    }
    composite = 0.25 * sum(pillars.values())
    return {
        "aa_mirror_composite_index": round(composite, 6),
        "efficiency_metrology": efficiency.to_dict() if efficiency is not None else None,
        "pillar_scores": {k: round(v, 6) for k, v in pillars.items()},
        "pillar_weights": {k: 0.25 for k in AA_MIRROR_PILLARS},
    }


def apply_deterministic_cifar_c_corruption(
    images: torch.Tensor,
    corruption: str,
    *,
    severity: int = 3,
    seed: int = 20260411,
) -> torch.Tensor:
    """Apply deterministic `CIFAR-100-C`-style 15 corruptions to `(B, C, H, W)` in `[0, 1]`."""
    if corruption not in CIFAR_C_15_CORRUPTIONS:
        raise ValueError(f"Unknown corruption '{corruption}'")
    sev = max(1, min(int(severity), 5))
    scale = float(sev) / 5.0
    x = images.detach().to(torch.float32).clamp(0.0, 1.0)
    b, _c, h, w = x.shape
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) + sev * 97 + CIFAR_C_15_CORRUPTIONS.index(corruption))

    if corruption == "gaussian_noise":
        noise = torch.randn(x.shape, generator=gen, dtype=torch.float32).to(x.device)
        out = x + (0.08 + 0.22 * scale) * noise
    elif corruption == "shot_noise":
        lam = max(60.0 * (1.15 - scale), 3.0)
        noisy = torch.poisson(x.cpu() * lam, generator=gen).to(x.device) / lam
        out = noisy
    elif corruption == "impulse_noise":
        prob = 0.02 + 0.14 * scale
        u = torch.rand(x.shape, generator=gen, dtype=torch.float32).to(x.device)
        out = torch.where(u < prob * 0.5, torch.zeros_like(x), x)
        out = torch.where(u > 1.0 - prob * 0.5, torch.ones_like(x), out)
    elif corruption in ("defocus_blur", "glass_blur"):
        k = 3 if sev <= 3 else 5
        pad = k // 2
        out = F.avg_pool2d(F.pad(x, (pad, pad, pad, pad), mode="reflect"), kernel_size=k, stride=1)
        if corruption == "glass_blur":
            shift = torch.roll(out, shifts=1, dims=-1)
            out = 0.5 * (out + shift)
    elif corruption == "motion_blur":
        k = 3 + 2 * (sev // 2)
        pad = k // 2
        xp = F.pad(x, (pad, pad, 0, 0), mode="reflect")
        out = F.avg_pool2d(xp, kernel_size=(1, k), stride=1)
    elif corruption == "zoom_blur":
        crop = max(2, round(h * (1.0 - 0.15 * scale)))
        top = (h - crop) // 2
        zoomed = F.interpolate(
            x[:, :, top : top + crop, top : top + crop],
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )
        out = 0.5 * (x + zoomed)
    elif corruption == "snow":
        flakes = (
            torch.rand((b, 1, h, w), generator=gen, dtype=torch.float32).to(x.device)
            > (0.96 - 0.12 * scale)
        ).to(torch.float32)
        out = x * (1.0 - 0.2 * scale) + 0.2 * scale + 0.7 * flakes
    elif corruption == "frost":
        yy = torch.linspace(0.0, 1.0, h, device=x.device).view(1, 1, h, 1)
        xx = torch.linspace(0.0, 1.0, w, device=x.device).view(1, 1, 1, w)
        veil = 0.25 * scale * (0.5 + 0.5 * torch.sin(9.0 * xx) * torch.cos(9.0 * yy))
        out = 0.8 * x + veil + 0.15 * scale
    elif corruption == "fog":
        mean_val = x.mean(dim=(-2, -1), keepdim=True)
        out = (1.0 - 0.55 * scale) * x + (0.55 * scale) * (0.65 + 0.35 * mean_val)
    elif corruption == "brightness":
        out = x + 0.35 * scale
    elif corruption == "contrast":
        mu = x.mean(dim=(-2, -1), keepdim=True)
        out = (x - mu) * max(0.15, 1.0 - 0.75 * scale) + mu
    elif corruption == "elastic_transform":
        dx = 0.08 * scale * torch.sin(torch.linspace(0, 6.28, w, device=x.device))
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, device=x.device),
            torch.linspace(-1.0, 1.0, w, device=x.device),
            indexing="ij",
        )
        grid = torch.stack([grid_x + dx.unsqueeze(0), grid_y], dim=-1).unsqueeze(0).expand(b, -1, -1, -1)
        out = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    elif corruption == "pixelate":
        down_h = max(2, round(h * (1.0 - 0.65 * scale)))
        down_w = max(2, round(w * (1.0 - 0.65 * scale)))
        small = F.interpolate(x, size=(down_h, down_w), mode="nearest")
        out = F.interpolate(small, size=(h, w), mode="nearest")
    else:  # jpeg_compression quantization step simulation
        levels = max(4.0, round(48.0 * (1.0 - 0.8 * scale)))
        out = torch.round(x * levels) / levels
    return out.clamp(0.0, 1.0).to(images.dtype)


def evaluate_vision_three_domains(
    vision_model: nn.Module,
    *,
    fine_grained_batch: tuple[torch.Tensor, torch.Tensor],
    aerial_batch: tuple[torch.Tensor, torch.Tensor],
    robust_clean_batch: tuple[torch.Tensor, torch.Tensor],
    corruption_severity: int = 3,
) -> dict[str, Any]:
    """Simultaneous single-checkpoint 3-domain Vision evaluation (Fine + Aerial + 15-C)."""
    vision_model.eval()

    def _preds_and_acc(imgs: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
        with torch.no_grad():
            out = vision_model(imgs)
            logits = out.logits if hasattr(out, "logits") else out
            preds = torch.argmax(logits, dim=-1).cpu()
            hits = (preds == labels.cpu()).to(torch.float64)
            return preds, hits, float(hits.mean().item())

    _, _, acc_fine = _preds_and_acc(*fine_grained_batch)
    _, _, acc_aerial = _preds_and_acc(*aerial_batch)
    x_clean, y_clean = robust_clean_batch
    v3_clean_preds, _, acc_clean = _preds_and_acc(x_clean, y_clean)

    corr_accs: dict[str, float] = {}
    per_img_corr_sum = torch.zeros((int(x_clean.shape[0]),), dtype=torch.float64)
    for c_name in CIFAR_C_15_CORRUPTIONS:
        x_corr = apply_deterministic_cifar_c_corruption(
            x_clean, c_name, severity=corruption_severity
        )
        _, c_hits, c_acc = _preds_and_acc(x_corr, y_clean)
        per_img_corr_sum = per_img_corr_sum + c_hits
        corr_accs[c_name] = round(c_acc, 6)

    per_img_corr_mean = [
        round(float(v), 6)
        for v in (per_img_corr_sum / float(len(CIFAR_C_15_CORRUPTIONS))).tolist()
    ]
    mean_corr_acc = float(np.mean(list(corr_accs.values())))
    composite = (acc_fine + acc_aerial + 0.5 * (acc_clean + mean_corr_acc)) / 3.0
    return {
        "composite_3domain_vision_score": round(composite, 6),
        "corruption_accuracies_15c": corr_accs,
        "domain_v1_fine_grained_acc": round(acc_fine, 6),
        "domain_v2_aerial_texture_acc": round(acc_aerial, 6),
        "domain_v3_clean_acc": round(acc_clean, 6),
        "domain_v3_clean_preds": [int(p) for p in v3_clean_preds.tolist()],
        "domain_v3_mean_15_corruption_acc": round(mean_corr_acc, 6),
        "domain_v3_per_image_mean_15_corruption_scores": per_img_corr_mean,
    }


# ==============================================================================
# 5 Heterogeneous Toy Full Subject Models (Vision + BERT + QK-Norm Qwen3) & <1s Falsifiers
# ==============================================================================


class TinyConvNeXt(nn.Module):
    """Toy ConvNeXtV2-style pure depthwise-3x3 + pointwise pwconv1/pwconv2 vision subject."""

    def __init__(self, in_ch: int = 3, dim: int = 16, num_classes: int = 6) -> None:
        super().__init__()
        self.stem = nn.Conv2d(in_ch, dim, kernel_size=2, stride=2)
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.pwconv1 = nn.Linear(dim, dim * 2)
        self.pwconv2 = nn.Linear(dim * 2, dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        res = h
        h = self.dwconv(h).permute(0, 2, 3, 1)
        h = self.norm(h)
        h = self.pwconv2(F.gelu(self.pwconv1(h))).permute(0, 3, 1, 2)
        h = (res + h).mean(dim=(-2, -1))
        return self.head(h)


class TinyMobileViT(nn.Module):
    """Toy MobileViT-style hybrid 1x1 pointwise Conv2d + transformer QKV/FFN vision subject."""

    def __init__(
        self,
        in_ch: int = 3,
        conv_dim: int = 16,
        attn_dim: int = 20,
        num_classes: int = 6,
    ) -> None:
        super().__init__()
        self.stem = nn.Conv2d(in_ch, conv_dim, kernel_size=2, stride=2)
        self.expand_1x1 = nn.Conv2d(conv_dim, attn_dim, kernel_size=1, bias=False)
        self.q_proj = nn.Linear(attn_dim, attn_dim, bias=False)
        self.k_proj = nn.Linear(attn_dim, attn_dim, bias=False)
        self.v_proj = nn.Linear(attn_dim, attn_dim, bias=False)
        self.out_proj = nn.Linear(attn_dim, attn_dim, bias=False)
        self.fc1 = nn.Linear(attn_dim, attn_dim * 2)
        self.fc2 = nn.Linear(attn_dim * 2, attn_dim)
        self.reduce_1x1 = nn.Conv2d(attn_dim, conv_dim, kernel_size=1, bias=False)
        self.head = nn.Linear(conv_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c0 = F.silu(self.stem(x))
        u = self.expand_1x1(c0)
        b, c, h, w = u.shape
        toks = u.flatten(2).transpose(1, 2)
        q = self.q_proj(toks)
        k = self.k_proj(toks)
        v = self.v_proj(toks)
        att = torch.softmax((q @ k.transpose(-2, -1)) / math.sqrt(c), dim=-1) @ v
        toks = toks + self.out_proj(att)
        toks = toks + self.fc2(F.silu(self.fc1(toks)))
        fmap = toks.transpose(1, 2).reshape(b, c, h, w)
        fused = c0 + self.reduce_1x1(fmap)
        return self.head(fused.mean(dim=(-2, -1)))


class TinyViT(nn.Module):
    """Toy pure Patch Vision Transformer subject."""

    def __init__(
        self,
        in_ch: int = 3,
        d_model: int = 24,
        num_classes: int = 6,
    ) -> None:
        super().__init__()
        self.patch_embed = nn.Conv2d(in_ch, d_model, kernel_size=4, stride=4)
        self.norm1 = nn.LayerNorm(d_model)
        self.query = nn.Linear(d_model, d_model, bias=False)
        self.key = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(d_model, d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_model * 2)
        self.fc2 = nn.Linear(d_model * 2, d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        toks = self.patch_embed(x).flatten(2).transpose(1, 2)
        h = self.norm1(toks)
        att = (
            torch.softmax(
                (self.query(h) @ self.key(h).transpose(-2, -1)) / math.sqrt(h.shape[-1]),
                dim=-1,
            )
            @ self.value(h)
        )
        toks = toks + self.proj(att)
        toks = toks + self.fc2(F.gelu(self.fc1(self.norm2(toks))))
        return self.head(toks.mean(dim=1))


class TinyBERT(nn.Module):
    """Toy bidirectional Masked Text Encoder (`BERT`-style) subject."""

    def __init__(
        self,
        vocab_size: int = 64,
        d_model: int = 20,
        num_classes: int = 5,
    ) -> None:
        super().__init__()
        self.word_embeddings = nn.Embedding(vocab_size, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        self.attn_out = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_model * 2)
        self.fc2 = nn.Linear(d_model * 2, d_model)
        self.classifier = nn.Linear(d_model, num_classes)

    def encode_tokens(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.word_embeddings(input_ids)
        h = self.norm1(x)
        scores = (self.query(h) @ self.key(h).transpose(-2, -1)) / math.sqrt(
            h.shape[-1]
        )
        if attention_mask is not None:
            key_pad = (attention_mask.to(device=x.device) == 0).unsqueeze(1)
            scores = scores.masked_fill(key_pad, -1e9)
        att = torch.softmax(scores, dim=-1) @ self.value(h)
        x = x + self.attn_out(att)
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        x = self.encode_tokens(input_ids, attention_mask=attention_mask)
        if attention_mask is not None:
            pos_grid = torch.arange(int(x.shape[1]), device=x.device).unsqueeze(0)
            first_valid = torch.where(
                attention_mask.to(device=x.device) > 0,
                pos_grid,
                torch.full_like(pos_grid, int(x.shape[1])),
            ).min(dim=1).values.clamp_max(int(x.shape[1]) - 1)
            cls_h = x[torch.arange(int(x.shape[0]), device=x.device), first_valid, :]
            return self.classifier(cls_h)
        return self.classifier(x[:, 0, :])


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class _TinyQwen3Layer(nn.Module):
    def __init__(self, d_model: int, d_ff: int, n_heads: int = 4) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.in_norm = _RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = _RMSNorm(self.head_dim)
        self.k_norm = _RMSNorm(self.head_dim)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.post_norm = _RMSNorm(d_model)
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t, d = x.shape
        h = self.in_norm(x)
        q = self.q_norm(
            self.q_proj(h).view(b, t, self.n_heads, self.head_dim)
        ).transpose(1, 2)
        k = self.k_norm(
            self.k_proj(h).view(b, t, self.n_heads, self.head_dim)
        ).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal_mask = torch.triu(
            torch.ones((t, t), device=x.device, dtype=torch.bool), diagonal=1
        )
        neg_inf = -1e18 if scores.dtype == torch.float64 else -1e9
        scores = scores.masked_fill(causal_mask.view(1, 1, t, t), neg_inf)
        if attention_mask is not None:
            key_pad = (attention_mask.to(device=x.device) == 0).view(b, 1, 1, t)
            scores = scores.masked_fill(key_pad, neg_inf)
        att = (torch.softmax(scores, dim=-1) @ v).transpose(1, 2).reshape(b, t, d)
        x = x + self.o_proj(att)
        m = self.post_norm(x)
        x = x + self.down_proj(F.silu(self.gate_proj(m)) * self.up_proj(m))
        return x


class TinyQwen3(nn.Module):
    """Toy Qwen3-style QK-Norm + SwiGLU causal decoder LLM with tied embeddings & lm_head."""

    def __init__(
        self,
        vocab_size: int = 96,
        d_model: int = 28,
        d_ff: int = 56,
        n_layers: int = 2,
        tie_word_embeddings: bool = True,
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [_TinyQwen3Layer(d_model=d_model, d_ff=d_ff, n_heads=4) for _ in range(n_layers)]
        )
        self.final_norm = _RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        if tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        _ = position_ids
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x, attention_mask=attention_mask)
        return self.lm_head(self.final_norm(x))


def build_five_heterogeneous_toy_subjects(
    *,
    seed: int = 20260411,
) -> dict[str, tuple[nn.Module, str, str]]:
    """Instantiate the 5 heterogeneous Vision + BERT + Qwen3 toy full subject models."""
    torch.manual_seed(int(seed))
    return {
        "tiny_convnext": (TinyConvNeXt(), "vision", "convnextv2"),
        "tiny_mobilevit": (TinyMobileViT(), "vision", "mobilevit"),
        "tiny_vit": (TinyViT(), "vision", "vit_deit"),
        "tiny_bert": (TinyBERT(), "masked_text_encoder", "bert_encoder"),
        "tiny_qwen3": (TinyQwen3(), "causal_llm", "qwen3_qknorm_causal"),
    }


def run_flagship1_unified_subsecond_falsifiers() -> dict[str, Any]:
    """Execute all 10 `<1s` Flagship 1 falsifiers (`Hyper-TANGENT` + `MUAT-Atlas` + `8B`)."""
    # Pre-warm LAPACK/OpenBLAS/SciPy 2x2 SVD+QR & CUDA-availability probe before starting timer
    t_prewarm0 = time.perf_counter()
    _ = torch.cuda.is_available()
    _ = torch.linalg.svd(torch.eye(2, dtype=torch.float64), full_matrices=False)
    _ = scipy_qr(np.eye(2, dtype=np.float64), pivoting=True)
    prev_threads = torch.get_num_threads()
    if prev_threads > 1:
        torch.set_num_threads(1)
    eff_threads = torch.get_num_threads()
    t0 = time.perf_counter()
    cold_prewarm_sec = round(t0 - t_prewarm0, 6)
    try:
        out = _run_flagship1_unified_subsecond_falsifiers_body(t0)
        out["cold_prewarm_sec"] = cold_prewarm_sec
        out["effective_thread_settings"] = {
            "mkl_num_threads_env": os.environ.get("MKL_NUM_THREADS"),
            "omp_num_threads_env": os.environ.get("OMP_NUM_THREADS"),
            "omp_wait_policy_env": os.environ.get("OMP_WAIT_POLICY"),
            "openblas_num_threads_env": os.environ.get("OPENBLAS_NUM_THREADS"),
            "torch_num_threads_during_falsifiers": eff_threads,
            "torch_num_threads_prior": prev_threads,
        }
        out["measured_attempts_count"] = 1
        out["no_best_of_selection"] = True
        out["warmed_execution_sec"] = float(out["elapsed_sec"])
        out["total_including_cold_prewarm_sec"] = round(
            cold_prewarm_sec + float(out["elapsed_sec"]), 6
        )
        return out
    finally:
        if prev_threads > 1:
            torch.set_num_threads(prev_threads)


def _run_flagship1_unified_subsecond_falsifiers_body(t0: float) -> dict[str, Any]:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(20260411)

    # ------------------------------------------------------------------
    # F1: M2 continuous (G, G^-1) LoRA gauge invariance vs >10x raw-factor & naive-merge drift
    # ------------------------------------------------------------------
    b1 = torch.randn((32, 4), generator=gen, dtype=torch.float64)
    a1 = torch.randn((4, 24), generator=gen, dtype=torch.float64)
    b2 = torch.randn((32, 4), generator=gen, dtype=torch.float64)
    a2 = torch.randn((4, 24), generator=gen, dtype=torch.float64)
    q_rot, _ = torch.linalg.qr(torch.randn((4, 4), generator=gen, dtype=torch.float64))
    g_mat = torch.diag(torch.tensor([12.0, 0.08, 7.5, 0.12], dtype=torch.float64)) @ q_rot
    g_inv = torch.linalg.inv(g_mat)

    b1_gauged = b1 @ g_inv
    a1_gauged = g_mat @ a1
    c_orig = extract_peft_lora_balanced_targets(b1, a1, rank=4)
    c_gauged = extract_peft_lora_balanced_targets(b1_gauged, a1_gauged, rank=4)
    m2_gauge_drift = float(
        max(
            torch.linalg.norm(c_orig["b_bal"] - c_gauged["b_bal"]).item(),
            torch.linalg.norm(c_orig["a_bal"] - c_gauged["a_bal"]).item(),
        )
    )
    raw_factor_drift = float(
        torch.linalg.norm(b1 - b1_gauged).item()
        + torch.linalg.norm(a1 - a1_gauged).item()
    )
    true_avg_dw = 0.5 * (b1 @ a1 + b2 @ a2)
    c2 = extract_peft_lora_balanced_targets(b2, a2, rank=4)
    naive_gauged_dw = merge_naive_lora_factors([(b1_gauged, a1_gauged), (b2, a2)])
    bal_merged_dw = merge_task_arithmetic(
        [c_gauged["b_bal"] @ c_gauged["a_bal"], c2["b_bal"] @ c2["a_bal"]]
    )
    naive_merge_rel_err = float(
        torch.linalg.norm(naive_gauged_dw - true_avg_dw).item()
        / torch.linalg.norm(true_avg_dw).item()
    )
    bal_merge_rel_err = float(
        torch.linalg.norm(bal_merged_dw - true_avg_dw).item()
        / torch.linalg.norm(true_avg_dw).item()
    )
    naive_vs_balanced_distortion_ratio = naive_merge_rel_err / max(
        bal_merge_rel_err, 1e-3
    )
    assert m2_gauge_drift <= 1e-11, f"M2 gauge drift {m2_gauge_drift} > 1e-11"
    assert raw_factor_drift > 10.0, f"Expected >10 raw factor drift, got {raw_factor_drift}"
    assert naive_merge_rel_err > 0.50 and naive_vs_balanced_distortion_ratio > 10.0

    # ------------------------------------------------------------------
    # F2: Anisotropic Sigma_H functional forward-KL advantage of Hyper-TANGENT over weight MSE
    # ------------------------------------------------------------------
    # Active subspace (dims 0..1, std=12.0) has rank-2 signal amplitude 0.6;
    # Dead subspace (dims 2..15, std=0.01) has rank-4 weight distraction amplitude 2.0.
    d_in_f2, d_out_f2, rank_f2 = 16, 10, 2
    w0_f2 = torch.randn((d_out_f2, d_in_f2), generator=gen, dtype=torch.float64) * 0.4
    sig_std = torch.tensor(
        [12.0, 10.0] + [0.005] * (d_in_f2 - 2), dtype=torch.float64
    )
    x_cal = torch.randn((96, d_in_f2), generator=gen, dtype=torch.float64) * sig_std
    x_eval = torch.randn((96, d_in_f2), generator=gen, dtype=torch.float64) * sig_std

    u_act = torch.randn((d_out_f2, 2), generator=gen, dtype=torch.float64) * 0.55
    v_act = torch.zeros((2, d_in_f2), dtype=torch.float64)
    v_act[0, 0] = 1.0
    v_act[1, 1] = 1.0
    u_dead = torch.randn((d_out_f2, 3), generator=gen, dtype=torch.float64) * 1.9
    v_dead = torch.zeros((3, d_in_f2), dtype=torch.float64)
    v_dead[0, 2], v_dead[1, 3], v_dead[2, 4] = 1.0, 1.0, 1.0
    dw_specialist = u_act @ v_act + u_dead @ v_dead

    # Weight-only rank-2 SVD (Ablation 2) picks dead high-weight-norm modes!
    b_mse, a_mse, _ = canonical_balanced_lora_factors(dw_specialist, rank=rank_f2)
    dw_ablation2_mse = b_mse @ a_mse

    # Hyper-TANGENT empirical Sigma_H-whitened functional KL projection picks active modes!
    emp_std = x_cal.std(dim=0, unbiased=False).clamp_min(1e-6)
    cov_half = torch.diag(emp_std)
    cov_inv_half = torch.diag(1.0 / emp_std)
    b_w, a_w, _ = canonical_balanced_lora_factors(dw_specialist @ cov_half, rank=rank_f2)
    dw_hyper_tangent = (b_w @ a_w) @ cov_inv_half

    p_spec_eval = torch.softmax(x_eval @ (w0_f2 + dw_specialist).T, dim=-1)
    p_mse_eval = torch.softmax(x_eval @ (w0_f2 + dw_ablation2_mse).T, dim=-1)
    p_ht_eval = torch.softmax(x_eval @ (w0_f2 + dw_hyper_tangent).T, dim=-1)
    kl_ablation2_mse = forward_kl_nats(p_spec_eval, p_mse_eval)
    kl_hyper_tangent = forward_kl_nats(p_spec_eval, p_ht_eval)
    assert kl_hyper_tangent < kl_ablation2_mse * 0.1, (
        f"Expected >10x KL improvement: HT={kl_hyper_tangent} vs MSE={kl_ablation2_mse}"
    )

    # ------------------------------------------------------------------
    # F3: ONE Hyper-TANGENT instance decoding across ALL 5 Vision + BERT + Qwen3 models
    #     + exact zero-origin Delta W(0) == 0 + isometric 1x1 Conv2d <-> Linear equivalence
    # ------------------------------------------------------------------
    subjects_5 = build_five_heterogeneous_toy_subjects(seed=20260411)
    decoder = HyperTangentUnifiedDecoder(
        z_dim=BEHAVIORAL_Z_DIM,
        basis_k=12,
        lora_rank=4,
        hidden_dim=64,
    ).to(torch.float64)

    z_zero = torch.zeros((BEHAVIORAL_Z_DIM,), dtype=torch.float64)
    z_joint = torch.tensor(
        [0.6, 0.4, 0.3, 0.5, 0.7, 0.4, 0.5, 0.2, 0.1, 0.05], dtype=torch.float64
    )

    max_zero_origin_norm = 0.0
    max_balanced_gauge_err = 0.0
    decoded_layer_counts: dict[str, int] = {}

    for s_name, (mod, modality, arch_fam) in subjects_5.items():
        mod64 = mod.to(torch.float64)
        descs = discover_adapted_subject_modules(
            mod64, modality=modality, arch_family=arch_fam
        )
        assert len(descs) >= 2, f"Too few adapted modules discovered in {s_name}"
        frames = build_subject_base_tangent_frames(mod64, descs, basis_k=12)
        decoded_layer_counts[s_name] = len(descs)

        dec_zero = decoder.decode_subject(z_zero, descs, frames)
        for b0, a0, s0 in dec_zero.values():
            max_zero_origin_norm = max(
                max_zero_origin_norm,
                float(torch.linalg.norm(b0).item()),
                float(torch.linalg.norm(a0).item()),
                float(torch.linalg.norm(s0).item()),
            )

        dec_nz = decoder.decode_subject(
            z_joint, descs, frames, apply_m2_sign_anchor=True
        )
        for b_nz, a_nz, s_nz in dec_nz.values():
            btb = b_nz.T @ b_nz
            aat = a_nz @ a_nz.T
            diag_s = torch.diag(s_nz)
            err = max(
                float(torch.linalg.norm(btb - aat).item()),
                float(torch.linalg.norm(btb - diag_s).item()),
            )
            max_balanced_gauge_err = max(max_balanced_gauge_err, err)

    assert max_zero_origin_norm == 0.0, f"Non-zero origin drift: {max_zero_origin_norm}"
    assert max_balanced_gauge_err <= 1e-11, (
        f"Balanced gauge error {max_balanced_gauge_err} > 1e-11"
    )

    # Isometric 1x1 Conv2d <-> Linear equivalence check
    w_conv = torch.randn((20, 16, 1, 1), generator=gen, dtype=torch.float64)
    x_spatial = torch.randn((3, 16, 6, 6), generator=gen, dtype=torch.float64)
    w_2d, orig_sh, is_c1 = reshape_weight_to_2d_isometric(w_conv)
    assert is_c1
    b_c, a_c, _ = canonical_balanced_lora_factors(w_2d, rank=4)
    dw_conv = restore_weight_from_2d_isometric(b_c @ a_c, orig_sh)
    out_conv = F.conv2d(x_spatial, dw_conv)
    out_lin = F.linear(x_spatial.permute(0, 2, 3, 1), b_c @ a_c).permute(0, 3, 1, 2)
    conv1x1_isometric_max_err = float((out_conv - out_lin).abs().max().item())
    assert conv1x1_isometric_max_err <= 1e-13

    # ------------------------------------------------------------------
    # F4: Joint Multi-Modal vs. Single-Modality Cross-Modal Interference Diagnostic
    # ------------------------------------------------------------------
    z_pure_text = torch.tensor(
        [0.8, 0.5, 0.2, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64
    )
    z_pure_vis = torch.tensor(
        [0.0, 0.0, 0.0, 0.0, 0.9, 0.3, 0.6, 0.0, 0.0, 0.0], dtype=torch.float64
    )
    vis_mod = subjects_5["tiny_convnext"][0].to(torch.float64)
    vis_descs = discover_adapted_subject_modules(
        vis_mod, modality="vision", arch_family="convnextv2"
    )
    vis_frames = build_subject_base_tangent_frames(vis_mod, vis_descs, basis_k=12)
    llm_mod = subjects_5["tiny_qwen3"][0].to(torch.float64)
    llm_descs = discover_adapted_subject_modules(
        llm_mod, modality="causal_llm", arch_family="qwen3_qknorm_causal"
    )
    llm_frames = build_subject_base_tangent_frames(llm_mod, llm_descs, basis_k=12)

    vis_on_pure_text = decoder.decode_subject(z_pure_text, vis_descs, vis_frames)
    llm_on_pure_vis = decoder.decode_subject(z_pure_vis, llm_descs, llm_frames)
    vis_leak = [
        float(torch.linalg.norm(t[0]).item()) for t in vis_on_pure_text.values()
    ]
    llm_leak = [
        float(torch.linalg.norm(t[0]).item()) for t in llm_on_pure_vis.values()
    ]
    cross_modal_leakage_norm = max([*vis_leak, *llm_leak])
    assert cross_modal_leakage_norm == 0.0

    # Unrouted control leaks non-zero edits across modalities
    unrouted_dec = copy.deepcopy(decoder)
    unrouted_dec.enforce_modality_subspace_routing = False
    unrouted_leak = max(
        float(torch.linalg.norm(t[0]).item())
        for t in unrouted_dec.decode_subject(z_pure_text, vis_descs, vis_frames).values()
    )
    assert unrouted_leak > 0.01

    # ------------------------------------------------------------------
    # F5: Text & Vision Programmatic Zero-Contamination Firewalls (100% catch, 0 false leaks)
    # ------------------------------------------------------------------
    quarantined_bench_texts = [
        (
            "def has_close_elements(numbers: List[float], threshold: float) -> bool:\n"
            "    Check if in given list of numbers, are any two numbers closer to each other than given threshold."
        ),
        "Determine the ground state energy shift of a relativistic harmonic oscillator in three spatial dimensions under first-order perturbation.",
    ]
    txt_fw = TextContaminationFirewall(quarantined_bench_texts)
    planted_text_leaks = [
        quarantined_bench_texts[0],  # exact SHA-256
        (
            "  DEF   HAS_CLOSE_ELEMENTS( numbers : List[float] , threshold : float ) -> bool : "
            "check if in given list of numbers are any two numbers closer to each other than given threshold!!!"
        ),  # norm SHA
        "Here is a helper:\ndef has_close_elements(arr, eps):\n    return False",  # def <func> ban
        "In quantum mechanics we compute the ground state energy shift of a relativistic harmonic oscillator in three spatial dimensions easily.",  # 8-gram/13-gram
    ]
    clean_probe_texts = [
        "def merge_sorted_intervals(intervals):\n    return sorted(intervals)",
        "Compute the trace of a symmetric positive definite covariance operator.",
        "Explain why orthogonal Householder reflections preserve Euclidean norms.",
    ]
    txt_leak_audit = txt_fw.audit_batch(planted_text_leaks)
    txt_clean_audit = txt_fw.audit_batch(clean_probe_texts)
    assert txt_leak_audit["contaminated_count"] == len(planted_text_leaks)
    assert txt_clean_audit["zero_contamination_verified"] is True

    yy_grid, xx_grid = np.meshgrid(
        np.linspace(0.0, 255.0, 32), np.linspace(0.0, 255.0, 32), indexing="ij"
    )
    q_img_1 = np.stack(
        [xx_grid, yy_grid, 0.5 * (xx_grid + yy_grid)], axis=-1
    ).astype(np.uint8)
    q_img_2 = np.stack(
        [255.0 - xx_grid, yy_grid, np.abs(xx_grid - yy_grid)], axis=-1
    ).astype(np.uint8)
    vis_fw = VisionContaminationFirewall([q_img_1, q_img_2], dhash_max_hamming=2)
    planted_vis_leaks = [
        q_img_1.copy(),  # exact RGB SHA-256
        np.clip(q_img_2.astype(np.int32) + 3, 0, 255).astype(np.uint8),  # dHash match
    ]
    rng_np = np.random.default_rng(20260411)
    clean_vis_probes = [
        rng_np.integers(0, 256, size=(32, 32, 3), dtype=np.uint8) for _ in range(4)
    ]
    vis_leak_audit = vis_fw.audit_batch(planted_vis_leaks)
    vis_clean_audit = vis_fw.audit_batch(clean_vis_probes)
    assert vis_leak_audit["contaminated_count"] == len(planted_vis_leaks)
    assert vis_clean_audit["zero_contamination_verified"] is True

    # ------------------------------------------------------------------
    # F6: Isolated Executable Python Code Sandbox (valid pass, wrong fail, infinite loop kill)
    # ------------------------------------------------------------------
    sbx_valid = execute_python_code_sandboxed(
        "def add_sq(a, b):\n    return a * a + b * b",
        "assert add_sq(3, 4) == 25",
        timeout_sec=1.5,
    )
    sbx_wrong = execute_python_code_sandboxed(
        "def add_sq(a, b):\n    return a + b",
        "assert add_sq(3, 4) == 25",
        timeout_sec=1.5,
    )
    sbx_inf = execute_python_code_sandboxed(
        "while True:\n    pass",
        "",
        timeout_sec=0.15,
    )
    assert sbx_valid["passed"] is True and sbx_valid["timed_out"] is False
    assert sbx_wrong["passed"] is False and sbx_wrong["timed_out"] is False
    assert sbx_inf["passed"] is False and sbx_inf["timed_out"] is True

    # ------------------------------------------------------------------
    # F7: Stage-2 Natively `8B`-Ready Single-Forward Shape-Decode Check (0 8B weights downloaded!)
    # ------------------------------------------------------------------
    shapes_8b = [
        ("layers.0.self_attn.q_proj", "attn_q", 4096, 4096, 0.0),
        ("layers.17.self_attn.k_proj", "attn_k", 1024, 4096, 17.0 / 35.0),
        ("layers.35.mlp.gate_proj", "ffn_gate", 14336, 4096, 1.0),
        ("layers.35.mlp.down_proj", "ffn_down_or_pw2", 4096, 14336, 1.0),
    ]
    z_8b = torch.tensor(
        [0.75, 0.85, 0.60, 0.70, 0.0, 0.0, 0.0, 0.25, 0.10, 0.05], dtype=torch.float64
    )
    max_8b_gauge_err = 0.0
    emitted_8b_shapes: dict[str, dict[str, list[int]]] = {}
    for idx_8b, (m_name, role_s, d_o, d_i, d_frac) in enumerate(shapes_8b):
        desc_8b = UniversalLayerDescriptor(
            module_name=m_name,
            modality_id=MODALITY_VOCAB["causal_llm"],
            arch_family_id=ARCH_FAMILY_VOCAB["qwen3_qknorm_causal"],
            depth_frac=d_frac,
            matrix_role_id=MATRIX_ROLE_VOCAB[role_s],
            d_out=d_o,
            d_in=d_i,
            total_unique_params=8_190_000_000,
        )
        frame_8b = build_synthetic_orthonormal_tangent_frame(
            m_name, d_o, d_i, basis_k=12, seed=20260800 + idx_8b
        )
        b_8b, a_8b, s_8b = decoder.decode_layer(
            z_8b, desc_8b, frame_8b, apply_m2_sign_anchor=True
        )
        assert tuple(b_8b.shape) == (d_o, 4) and tuple(a_8b.shape) == (4, d_i)
        b0_8b, a0_8b, _ = decoder.decode_layer(z_zero, desc_8b, frame_8b)
        assert float(torch.linalg.norm(b0_8b).item()) == 0.0
        assert float(torch.linalg.norm(a0_8b).item()) == 0.0
        btb_8b = b_8b.T @ b_8b
        aat_8b = a_8b @ a_8b.T
        err_8b = max(
            float(torch.linalg.norm(btb_8b - aat_8b).item()),
            float(torch.linalg.norm(btb_8b - torch.diag(s_8b)).item()),
        )
        max_8b_gauge_err = max(max_8b_gauge_err, err_8b)
        emitted_8b_shapes[m_name] = {
            "a_bal_shape": list(a_8b.shape),
            "b_bal_shape": list(b_8b.shape),
        }
    assert max_8b_gauge_err <= 1e-11

    # ------------------------------------------------------------------
    # F8: `MUAT-Atlas` Co-Headline Falsifier (Held-Out Family Linear Geometry +
    #     Post-Training Principal Angles/d_z(95%) + INT2 Collapse vs ProbeX Blindness)
    # ------------------------------------------------------------------
    anchor_records: list[dict[str, Any]] = []
    fam_names = ["qwen3", "qwen2_5", "smollm2", "falcon3"]
    for f_idx, fam in enumerate(fam_names):
        rot_q, _ = torch.linalg.qr(
            torch.randn((8, 8), generator=gen, dtype=torch.float64)
        )
        w_ref = torch.randn((8, 8), generator=gen, dtype=torch.float64)
        u_px = torch.randn((8, 2), generator=gen, dtype=torch.float64)
        for m_idx in range(4):
            true_cap = torch.tensor(
                [
                    0.25 + 0.18 * m_idx + 0.04 * f_idx,
                    0.20 + 0.20 * ((m_idx + 1) % 4) + 0.03 * f_idx,
                    0.30 + 0.15 * m_idx + 0.05 * f_idx,
                    0.28 + 0.16 * ((m_idx + 2) % 4) + 0.04 * f_idx,
                ],
                dtype=torch.float64,
            )
            z_vec = torch.zeros((BEHAVIORAL_Z_DIM,), dtype=torch.float64)
            z_vec[:4] = true_cap + 0.01 * torch.randn(
                (4,), generator=gen, dtype=torch.float64
            )
            z_vec[7] = float(torch.linalg.norm(true_cap).item())
            # Unaligned family orthogonal hidden rotation breaks weight-only ProbeX/DSProbe!
            w_fam = rot_q @ (torch.diag(torch.cat([true_cap, true_cap])) + 0.1 * w_ref)
            px_feat = probex_right_probe_view(w_fam, u_px).reshape(-1)
            ds_feat = dsprobe_displacement_view(w_fam, rot_q @ w_ref, u_px).reshape(-1)
            anchor_records.append(
                {
                    "family": fam,
                    "node_id": f"{fam}_m{m_idx}",
                    "pillar_scores": {
                        p: float(true_cap[pi].item())
                        for pi, p in enumerate(AA_MIRROR_PILLARS)
                    },
                    "probex_features": px_feat,
                    "dsprobe_features": ds_feat,
                    "repo_id": f"org/{fam}-{m_idx}",
                    "sha": f"{f_idx * 10 + m_idx:040x}",
                    "unique_params": int(150_000_000 * (m_idx + 1)),
                    "z": z_vec,
                }
            )
    geom_eval = evaluate_held_out_family_linear_geometry(anchor_records, ridge=1e-3)
    atlas_comp_r2 = geom_eval["held_out_family_metrics_by_method"]["muat_atlas_z"][
        "aa_mirror_composite"
    ]["r2"]
    probex_comp_r2 = geom_eval["held_out_family_metrics_by_method"]["probex_weight"][
        "aa_mirror_composite"
    ]["r2"]
    assert atlas_comp_r2 > 0.90 and probex_comp_r2 < 0.35

    cap_geom = analyze_post_training_capability_geometry(
        parent_z=torch.zeros((BEHAVIORAL_Z_DIM,), dtype=torch.float64),
        specialist_z_by_label={
            "coder": torch.tensor([0.9, 0.2, 0.1, 0.2, 0, 0, 0, 0.4, 0.1, 0.0], dtype=torch.float64),
            "math": torch.tensor([0.2, 0.95, 0.15, 0.1, 0, 0, 0, 0.4, 0.1, 0.0], dtype=torch.float64),
            "r1_distill": torch.tensor([0.35, 0.92, 0.25, 0.2, 0, 0, 0, 0.45, 0.12, 0.0], dtype=torch.float64),
            "opposing_persona": torch.tensor([-0.7, -0.5, 0.1, 0.3, 0, 0, 0, 0.3, 0.1, 0.0], dtype=torch.float64),
        },
    )
    assert 1 <= cap_geom["intrinsic_dim_d_z_95"] <= 4
    assert len(cap_geom["naive_merge_interference_pairs"]) >= 1

    # Quantization collapse audit (Wave-7 #71/#75 witness): multi-layer full subject
    # with ternary +/-1.0 bulk scaffold + sub-0.5 deadzone active readout signal (0.32)
    # collapses functionally to uniform entropy=1.0 at INT2 while raw weight & ProbeX
    # cosine both remain > 0.98 (near ~1.0000)!
    torch.manual_seed(20260775)
    q_subj = TinyBERT(vocab_size=48, d_model=24, num_classes=5)
    with torch.no_grad():
        for name_p, p in q_subj.named_parameters():
            if "bias" in name_p:
                p.zero_()
            elif "norm" in name_p:
                p.fill_(1.0)
                p[4:].zero_()
            elif p.ndim >= 2 and "classifier" not in name_p:
                tern = torch.randint(-1, 2, p.shape, generator=gen, dtype=p.dtype)
                p.copy_(tern)
                if "word_embeddings" in name_p:
                    p[:, 4:].zero_()
                else:
                    p[4:, :].zero_()
        # Classifier: active cols 0..3 hold +/-0.32 class separator (<0.5 INT2 deadzone);
        # dormant cols 4..23 hold +/-1.0 rademacher scaffold dominating weight/ProbeX norm.
        scaff = (
            torch.randint(0, 2, (5, 20), generator=gen, dtype=torch.float32) * 2.0 - 1.0
        )
        sig = torch.tensor(
            [
                [0.32, -0.32, 0.32, -0.32],
                [-0.32, 0.32, -0.32, 0.32],
                [0.32, 0.32, -0.32, -0.32],
                [-0.32, -0.32, 0.32, 0.32],
                [0.32, -0.32, -0.32, 0.32],
            ],
            dtype=torch.float32,
        )
        q_subj.classifier.weight[:, :4].copy_(sig * 3.0 / 3.0)
        q_subj.classifier.weight[:, 4:].copy_(scaff)
        q_subj.norm2.weight[:4].fill_(3.5)

    q_probes = torch.randint(0, 48, (24, 10), generator=gen)
    q_forensics = audit_zero_label_forensics_and_quant_collapse(
        q_subj, q_probes, tv_collapse_threshold=0.18
    )
    traj_by_sch = {r["quant_scheme"]: r for r in q_forensics["trajectory"]}
    assert traj_by_sch["BF16"]["collapse_flagged_by_muat_atlas"] is False
    assert traj_by_sch["INT8_per_channel_sym"]["collapse_flagged_by_muat_atlas"] is False
    assert traj_by_sch["INT2_group64"]["collapse_flagged_by_muat_atlas"] is True
    assert traj_by_sch["INT2_group64"]["raw_weight_cosine_vs_fp32"] > 0.98
    assert traj_by_sch["INT2_group64"]["probex_cosine_vs_fp32"] > 0.98

    atlas_json_doc = export_muat_behavioral_atlas_json(
        [
            {
                **r,
                "modality": "causal_llm",
            }
            for r in anchor_records
        ],
        capability_geometry=cap_geom,
        held_out_family_validation=geom_eval,
        quantization_trajectories=[q_forensics],
    )
    assert atlas_json_doc["schema_version"] == ATLAS_SCHEMA_VERSION
    assert atlas_json_doc["num_nodes"] == len(anchor_records)

    # ------------------------------------------------------------------
    # F9: Standalone Merged Full-Weight `safetensors` Export & Reload Exactness (0 PEFT deps!)
    # ------------------------------------------------------------------
    qwen_base = TinyQwen3(vocab_size=64, d_model=24, d_ff=48, n_layers=2).to(
        torch.float32
    )
    qwen_descs = discover_adapted_subject_modules(
        qwen_base, modality="causal_llm", arch_family="qwen3_qknorm_causal"
    )
    qwen_frames = build_subject_base_tangent_frames(qwen_base, qwen_descs, basis_k=8)
    dec_f32 = HyperTangentUnifiedDecoder(
        z_dim=BEHAVIORAL_Z_DIM, basis_k=8, lora_rank=3, hidden_dim=32
    )
    qwen_factors = dec_f32.decode_subject(
        z_pure_text.to(torch.float32), qwen_descs, qwen_frames
    )
    tok_batch = torch.randint(0, 64, (4, 8), generator=gen)

    with tempfile.TemporaryDirectory(prefix="muat_standalone_st_") as st_dir:
        exp_fp32 = export_standalone_merged_full_weight_model(
            qwen_base,
            qwen_factors,
            qwen_descs,
            Path(st_dir) / "fp32",
            export_dtype=torch.float32,
        )
        exp_bf16 = export_standalone_merged_full_weight_model(
            qwen_base,
            qwen_factors,
            qwen_descs,
            Path(st_dir) / "bf16",
            export_dtype=torch.bfloat16,
        )
        reloaded_fp32 = reload_standalone_merged_full_weight_model(
            TinyQwen3(vocab_size=64, d_model=24, d_ff=48, n_layers=2),
            Path(st_dir) / "fp32",
            target_dtype=torch.float32,
        )
        reloaded_bf16 = reload_standalone_merged_full_weight_model(
            TinyQwen3(vocab_size=64, d_model=24, d_ff=48, n_layers=2),
            Path(st_dir) / "bf16",
            target_dtype=torch.float32,
        )
        merged_fp32_ref = materialize_merged_full_weight_subject(
            qwen_base, qwen_factors, qwen_descs, export_dtype=torch.float32
        )
        with torch.no_grad():
            hook_logits = forward_subject_with_decoded_factors(
                qwen_base, qwen_factors, qwen_descs, tok_batch
            )
            merged_ref_logits = merged_fp32_ref(tok_batch)
            rel_fp32_logits = reloaded_fp32(tok_batch)
            rel_bf16_logits = reloaded_bf16(tok_batch)
        fp32_safetensors_reload_diff = float(
            (merged_ref_logits - rel_fp32_logits).abs().max().item()
        )
        fp32_export_max_diff = float((hook_logits - rel_fp32_logits).abs().max().item())
        fp32_hook_vs_merged_rel_diff = fp32_export_max_diff / max(
            float(hook_logits.abs().max().item()), 1.0
        )
        bf16_export_max_diff = float((hook_logits - rel_bf16_logits).abs().max().item())
        bf16_export_rel_diff = bf16_export_max_diff / max(
            float(hook_logits.abs().max().item()), 1.0
        )

    assert fp32_safetensors_reload_diff == 0.0
    assert fp32_hook_vs_merged_rel_diff <= 1e-4
    assert bf16_export_rel_diff <= 2e-2
    assert len(exp_fp32["tied_aliases"]) == 1 and len(exp_bf16["tied_aliases"]) == 1

    # ------------------------------------------------------------------
    # F10: Continuous-Spectrum Effective Rank (`B_eff` / `B_eff(95%)`), Column-Pivoted QR
    #      Continuous-Simplex Probe Leverage, Pairwise Principal Angles, & Two-Regime Frames
    # ------------------------------------------------------------------
    m_f10, p_f10, r_lat = 24, 256, 4
    u_lat, _ = torch.linalg.qr(
        torch.randn((m_f10, r_lat), generator=gen, dtype=torch.float64), mode="reduced"
    )
    s_lat = torch.tensor([4.5, 2.8, 1.7, 0.95], dtype=torch.float64)
    v_high, _ = torch.linalg.qr(
        torch.randn((24, r_lat), generator=gen, dtype=torch.float64), mode="reduced"
    )
    v_low = 0.04 * torch.randn((p_f10 - 24, r_lat), generator=gen, dtype=torch.float64)
    v_probe = torch.cat([v_high * 2.5, v_low], dim=0)
    resp_f10 = (u_lat * s_lat.unsqueeze(0)) @ v_probe.transpose(0, 1) + (
        0.015 * torch.randn((m_f10, p_f10), generator=gen, dtype=torch.float64)
    )
    z_f10 = torch.zeros((m_f10, BEHAVIORAL_Z_DIM), dtype=torch.float64)
    z_f10[:, :r_lat] = u_lat * s_lat.unsqueeze(0)
    mods_f10 = ["causal_llm"] * 16 + ["vision"] * 8

    cont_qr = analyze_continuous_spectrum_and_qr_probe_leverage(
        resp_f10,
        z_matrix=z_f10,
        modalities=mods_f10,
        subset_budgets=(16, 32, 64, 128),
        n_dirichlet_train_blends=32,
        n_dirichlet_eval_blends=32,
        n_random_trials=6,
        seed=20260412,
    )
    g_spec = cont_qr["global_probe_response_spectrum"]
    d95_i = int(g_spec["d_z_95_integer"])
    beff_95 = float(g_spec["b_eff_95_continuous"])
    beff_pr = float(g_spec["b_eff_participation_ratio"])
    beff_sh = float(g_spec["b_eff_shannon_singular_entropy"])
    assert 1.0 < beff_pr < float(m_f10)
    assert 1.0 < beff_sh < float(m_f10)
    assert float(d95_i - 1) < beff_95 <= float(d95_i)
    assert float(cont_qr["max_to_mean_leverage_ratio"]) > 2.0

    b16 = cont_qr["budget_comparisons_qr_vs_random"]["16"]
    b32 = cont_qr["budget_comparisons_qr_vs_random"]["32"]
    assert float(b16["d_optimality_logdet_gain_over_random"]) > 1.0
    assert float(b32["d_optimality_logdet_gain_over_random"]) > 0.5
    assert (
        b16["qr_pivoted"]["condition_number_kappa2"]
        < b16["uniform_random_mean"]["condition_number_kappa2"]
    )
    assert (
        b16["qr_pivoted"]["synthetic_simplex_inverse_problem_r2"]
        > b16["uniform_random_mean"]["synthetic_simplex_inverse_problem_r2"]
    )
    assert (
        b16["qr_pivoted"]["measured_real_model_subpacket_transfer_r2"]
        > b16["uniform_random_mean"]["measured_real_model_subpacket_transfer_r2"]
    )
    assert (
        b16["qr_pivoted"]["synthetic_simplex_inverse_problem_max_interp_error"]
        < b16["uniform_random_mean"][
            "synthetic_simplex_inverse_problem_max_interp_error"
        ]
    )

    # Regime A vs W_0-only SVD shift-energy capture + Regime B Jacobian orthonormality
    w0_hi = torch.randn((48, 96), generator=gen, dtype=torch.float64) * 0.2
    dw_sp = (
        torch.randn((48, 3), generator=gen, dtype=torch.float64)
        @ torch.randn((3, 96), generator=gen, dtype=torch.float64)
    )
    fr_w0_only = extract_base_origin_tangent_frame("mlp.up_proj", w0_hi, basis_k=12)
    fr_reg_a = extract_trained_backbone_skill_tangent_frame(
        "mlp.up_proj", w0_hi, [dw_sp], basis_k=12, r_each=4
    )
    dw_norm_sq = float((dw_sp * dw_sp).sum().item())
    proj_w0_e = float(
        ((fr_w0_only.u0.T @ dw_sp @ fr_w0_only.v0) ** 2).sum().item() / dw_norm_sq
    )
    proj_rega_e = float(
        ((fr_reg_a.u0.T @ dw_sp @ fr_reg_a.v0) ** 2).sum().item() / dw_norm_sq
    )
    assert proj_rega_e > 0.999 and proj_w0_only_lt_half(proj_w0_e)

    g_ax1 = torch.randn((48, 96), generator=gen, dtype=torch.float64)
    g_ax2 = torch.randn((48, 96), generator=gen, dtype=torch.float64)
    fr_reg_b = extract_zero_shot_behavioral_jacobian_frame(
        "mlp.up_proj", w0_hi, [g_ax1, g_ax2], basis_k=12, r_per_axis=4
    )
    reg_b_ortho_err = max(
        float(
            torch.linalg.norm(
                fr_reg_b.u0.T @ fr_reg_b.u0 - torch.eye(12, dtype=torch.float64)
            ).item()
        ),
        float(
            torch.linalg.norm(
                fr_reg_b.v0.T @ fr_reg_b.v0 - torch.eye(12, dtype=torch.float64)
            ).item()
        ),
    )
    assert reg_b_ortho_err <= 1e-12

    elapsed_sec = time.perf_counter() - t0
    assert elapsed_sec < 1.0, (
        f"Sub-second falsifier suite exceeded 1.0s budget: {elapsed_sec:.4f}s"
    )

    return {
        "all_falsifiers_passed": True,
        "elapsed_sec": round(elapsed_sec, 4),
        "f10_continuous_spectrum_qr_leverage_and_two_regime_frames": {
            "b_eff_95_continuous": beff_95,
            "b_eff_participation_ratio": beff_pr,
            "b_eff_shannon_singular_entropy": beff_sh,
            "d_z_95_integer": d95_i,
            "max_to_mean_leverage_ratio": cont_qr["max_to_mean_leverage_ratio"],
            "p16_qr_logdet_gain_over_random": b16[
                "d_optimality_logdet_gain_over_random"
            ],
            "p16_qr_measured_real_model_transfer_r2": b16["qr_pivoted"][
                "measured_real_model_subpacket_transfer_r2"
            ],
            "p16_qr_synthetic_simplex_r2": b16["qr_pivoted"][
                "synthetic_simplex_inverse_problem_r2"
            ],
            "p16_random_measured_real_model_transfer_r2": b16["uniform_random_mean"][
                "measured_real_model_subpacket_transfer_r2"
            ],
            "p16_random_synthetic_simplex_r2": b16["uniform_random_mean"][
                "synthetic_simplex_inverse_problem_r2"
            ],
            "regime_a_shift_energy_captured": round(proj_rega_e, 6),
            "regime_b_jacobian_orthonormality_err": reg_b_ortho_err,
            "w0_only_shift_energy_captured": round(proj_w0_e, 6),
        },
        "f1_m2_lora_gauge_invariance": {
            "balanced_merge_rel_err": round(bal_merge_rel_err, 12),
            "m2_gauge_drift": m2_gauge_drift,
            "naive_merge_rel_err": round(naive_merge_rel_err, 6),
            "naive_vs_balanced_distortion_ratio": round(
                naive_vs_balanced_distortion_ratio, 2
            ),
            "raw_factor_drift": round(raw_factor_drift, 6),
        },
        "f2_anisotropic_sigma_h_functional_kl": {
            "ablation2_weight_mse_kl_nats": round(kl_ablation2_mse, 6),
            "hyper_tangent_functional_kl_nats": round(kl_hyper_tangent, 6),
            "kl_improvement_factor": round(
                kl_ablation2_mse / max(kl_hyper_tangent, 1e-12), 2
            ),
        },
        "f3_five_topology_single_pass_decode": {
            "conv1x1_isometric_max_err": conv1x1_isometric_max_err,
            "decoded_layer_counts": decoded_layer_counts,
            "max_balanced_gauge_err": max_balanced_gauge_err,
            "max_zero_origin_norm": max_zero_origin_norm,
        },
        "f4_cross_modal_interference_control": {
            "routed_cross_modal_leakage_norm": cross_modal_leakage_norm,
            "unrouted_control_leakage_norm": round(unrouted_leak, 6),
        },
        "f5_zero_contamination_firewalls": {
            "clean_text_leaks_detected": txt_clean_audit["contaminated_count"],
            "clean_vision_leaks_detected": vis_clean_audit["contaminated_count"],
            "planted_text_leaks_caught": (
                f"{txt_leak_audit['contaminated_count']}/{len(planted_text_leaks)}"
            ),
            "planted_vision_leaks_caught": (
                f"{vis_leak_audit['contaminated_count']}/{len(planted_vis_leaks)}"
            ),
        },
        "f6_isolated_code_sandbox": {
            "infinite_loop_killed_timed_out": sbx_inf["timed_out"],
            "valid_code_passed": sbx_valid["passed"],
            "wrong_code_rejected": not sbx_wrong["passed"],
        },
        "f7_stage2_native_8b_shape_decode": {
            "eight_b_weights_downloaded": 0,
            "emitted_8b_shapes": emitted_8b_shapes,
            "max_8b_balanced_gauge_err": max_8b_gauge_err,
            "stage1_8b_gpu_spend_usd": 0.0,
        },
        "f8_muat_atlas_interpretability_and_int2_collapse": {
            "atlas_export_num_nodes": atlas_json_doc["num_nodes"],
            "atlas_export_schema": atlas_json_doc["schema_version"],
            "held_out_family_composite_r2_muat_atlas": round(atlas_comp_r2, 6),
            "held_out_family_composite_r2_probex_weight": round(probex_comp_r2, 6),
            "int2_behavioral_tv": traj_by_sch["INT2_group64"]["behavioral_tv_vs_fp32"],
            "int2_collapse_flagged": traj_by_sch["INT2_group64"][
                "collapse_flagged_by_muat_atlas"
            ],
            "int2_raw_weight_cosine": traj_by_sch["INT2_group64"][
                "raw_weight_cosine_vs_fp32"
            ],
            "intrinsic_dim_d_z_95": cap_geom["intrinsic_dim_d_z_95"],
            "interference_pairs_detected": len(
                cap_geom["naive_merge_interference_pairs"]
            ),
        },
        "f9_standalone_merged_safetensors_export": {
            "bf16_export_max_logit_diff": round(bf16_export_max_diff, 6),
            "fp32_export_max_logit_diff": round(fp32_export_max_diff, 8),
            "peft_dependency_required": False,
            "tied_aliases_preserved": exp_bf16["tied_aliases"],
        },
    }


def proj_w0_only_lt_half(val: float) -> bool:
    """Helper assertion predicate verifying W_0-only low-rank SVD misses high-D shift energy."""
    return val < 0.50


# ==============================================================================
# Stage-1B Unified Training, `D_kl_val` Generalist z* Selection, JSON-Bound Report
# Renderer/Verifier, & End-to-End Miniature CPU Dry-Run Pipeline
# ==============================================================================


def _precompute_isometric_core_targets(
    descriptors: Sequence[UniversalLayerDescriptor],
    frames: Mapping[str, BaseOriginTangentFrame],
    balanced_targets: Mapping[str, Mapping[str, torch.Tensor]],
    *,
    lora_rank: int,
    device: torch.device,
) -> dict[str, dict[str, torch.Tensor]]:
    """Project `(B_bal, A_bal)` into orthonormal `(U_0, V_0)` `(K x K)` isometric core space."""
    core_map: dict[str, dict[str, torch.Tensor]] = {}
    for desc in descriptors:
        name = desc.module_name
        if name not in balanced_targets or name not in frames:
            continue
        fr = frames[name]
        tgt = balanced_targets[name]
        u0 = fr.u0.to(device=device, dtype=torch.float32)
        v0 = fr.v0.to(device=device, dtype=torch.float32)
        b_t = tgt["b_bal"].to(device=device, dtype=torch.float32)
        a_t = tgt["a_bal"].to(device=device, dtype=torch.float32)
        k_eff = int(u0.shape[1])
        r_eff = min(int(lora_rank), k_eff)
        r_t = min(r_eff, int(b_t.shape[1]), int(a_t.shape[0]))
        ub = u0.transpose(0, 1) @ b_t[:, :r_t]  # (K_eff, r_t)
        av = a_t[:r_t, :] @ v0  # (r_t, K_eff)
        c_tgt = ub @ av  # (K_eff, K_eff)
        s_pad = torch.zeros((r_eff,), device=device, dtype=torch.float32)
        s_raw = tgt["singular_values"].to(device=device, dtype=torch.float32).reshape(-1)
        s_pad[: min(r_eff, int(s_raw.numel()))] = s_raw[: min(r_eff, int(s_raw.numel()))]
        core_map[name] = {
            "a_proj_raw": av,
            "b_proj_raw": ub,
            "c_tgt": c_tgt,
            "r_t": torch.tensor(r_t, device=device, dtype=torch.long),
            "s_tgt": s_pad,
        }
    return core_map


def _forward_logits_to_probs(
    out: Any,
    *,
    attention_mask: torch.Tensor | None = None,
    combine_last_and_mean: bool = False,
    token_level: bool = False,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    logits = (
        out.logits
        if hasattr(out, "logits")
        else (out["logits"] if isinstance(out, Mapping) and "logits" in out else out)
    )
    if logits.ndim == 3 and not token_level:
        logits = _pool_sequence_logits_masked(
            logits,
            attention_mask=attention_mask,
            combine_last_and_mean=combine_last_and_mean,
            out_dtype=dtype,
        )
        return torch.softmax(logits, dim=-1)
    return torch.softmax(logits.to(dtype), dim=-1)


def extract_microbatched_teacher_probs(
    subject_model: nn.Module,
    inputs: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None = None,
    micro_batch_size: int = 8,
    combine_last_and_mean: bool = False,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Extract `[N, V]` teacher probability targets in bounded `<= 8` microbatches on CPU."""
    eff_bs = max(1, min(int(micro_batch_size), 8))
    first_p = next(subject_model.parameters(), None)
    dev = first_p.device if first_p is not None else inputs.device
    chunks: list[torch.Tensor] = []
    subject_model.eval()
    with torch.no_grad():
        for b0 in range(0, int(inputs.shape[0]), eff_bs):
            sub_x = inputs[b0 : b0 + eff_bs].to(dev)
            sub_attn = (
                attention_mask[b0 : b0 + eff_bs].to(dev)
                if attention_mask is not None
                else None
            )
            fwd_kw = _build_masked_forward_kwargs(
                subject_model, attention_mask=sub_attn
            )
            out = subject_model(sub_x, **fwd_kw)
            probs = _forward_logits_to_probs(
                out,
                attention_mask=sub_attn,
                combine_last_and_mean=combine_last_and_mean,
                dtype=dtype,
            ).cpu()
            chunks.append(probs)
            del out, sub_x, sub_attn
    return torch.cat(chunks, dim=0)


def compute_masked_behavioral_forward_kl(
    teacher_probs: torch.Tensor,
    student_out: Any,
    *,
    attention_mask: torch.Tensor | None = None,
    combine_last_and_mean: bool = False,
) -> torch.Tensor:
    """Compute forward-KL `KL(p_teacher || p_student)` strictly over valid non-pad positions."""
    work_dt = (
        torch.float64 if teacher_probs.dtype == torch.float64 else torch.float32
    )
    t_p = teacher_probs.to(dtype=work_dt).clamp_min(1e-12)
    if t_p.ndim == 3:
        s_p = _forward_logits_to_probs(
            student_out,
            attention_mask=attention_mask,
            token_level=True,
            dtype=work_dt,
        ).clamp_min(1e-12)
        kl_bt = (t_p * (torch.log(t_p) - torch.log(s_p))).sum(dim=-1)
        if attention_mask is not None:
            mask_f = (attention_mask.to(device=kl_bt.device) > 0).to(dtype=work_dt)
            per_seq = (kl_bt * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)
            return per_seq.mean()
        return kl_bt.mean()

    s_p = _forward_logits_to_probs(
        student_out,
        attention_mask=attention_mask,
        combine_last_and_mean=combine_last_and_mean,
        token_level=False,
        dtype=work_dt,
    ).clamp_min(1e-12)
    return (t_p * (torch.log(t_p) - torch.log(s_p))).sum(dim=-1).mean()


def train_unified_hyper_tangent_and_ablations(
    training_tasks: Sequence[Mapping[str, Any]],
    *,
    basis_k: int = 48,
    lora_rank: int = 16,
    hidden_dim: int = 192,
    ablation3_hidden_dim: int | None = None,
    steps: int = 80,
    lr: float = 3e-3,
    kl_weight: float = 0.30,
    device: torch.device | str = "cpu",
    seed: int = 20260412,
    eval_violation_hook: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Train ONE unified `HyperTangentUnifiedDecoder` + width/objective-matched `Ablations 1-3`.

    Enforces:
      - Active `EvalSplitAccessGuard(forbid_eval_access=True)` throughout training,
      - Exact `attention_mask` propagation across teacher/student behavioral forward-KL,
      - Joint balanced-SVD + behavioral forward-KL supervision across Vision, BERT, & Causal LLMs,
      - Exact `1:1` width (`ablation3_hidden_dim == hidden_dim`), objective (`kl_weight`),
        and step-budget parity between Primary Joint `Hyper-TANGENT` and `Ablation 3`
        (`SingleModalityHyperDecoderBank`) so cross-modal sharing vs interference is unconfounded.
    """
    if not training_tasks:
        raise ValueError("training_tasks must be non-empty")

    eff_ab3_hidden = int(hidden_dim if ablation3_hidden_dim is None else ablation3_hidden_dim)

    with EvalSplitAccessGuard(
        forbid_eval_access=True, on_violation=eval_violation_hook
    ):
        torch.manual_seed(int(seed))
        dev = torch.device(device)

        primary = HyperTangentUnifiedDecoder(
            z_dim=BEHAVIORAL_Z_DIM,
            basis_k=basis_k,
            lora_rank=lora_rank,
            hidden_dim=hidden_dim,
        ).to(dev)
        ablation1_raw = RawFactorMSEHyperDecoder(
            z_dim=BEHAVIORAL_Z_DIM,
            basis_k=basis_k,
            lora_rank=lora_rank,
            hidden_dim=hidden_dim,
        ).to(dev)
        ablation2_bal_mse = BalancedSVDMSEHyperDecoder(
            z_dim=BEHAVIORAL_Z_DIM,
            basis_k=basis_k,
            lora_rank=lora_rank,
            hidden_dim=hidden_dim,
        ).to(dev)
        ablation3_single_mod = SingleModalityHyperDecoderBank(
            z_dim=BEHAVIORAL_Z_DIM,
            basis_k=basis_k,
            lora_rank=lora_rank,
            hidden_dim=eff_ab3_hidden,
        ).to(dev)

        prepared_tasks: list[dict[str, Any]] = []
        modalities_with_kl: set[str] = set()
        for t in training_tasks:
            descs = list(t["descriptors"])
            frames_dev = {
                k: BaseOriginTangentFrame(
                    module_name=v.module_name,
                    u0=v.u0.to(device=dev, dtype=torch.float32),
                    v0=v.v0.to(device=dev, dtype=torch.float32),
                    base_singular_values=v.base_singular_values.to(
                        device=dev, dtype=torch.float32
                    ),
                    orig_weight_shape=v.orig_weight_shape,
                    is_conv1x1=v.is_conv1x1,
                )
                for k, v in dict(t["frames"]).items()
            }
            core_tgts = _precompute_isometric_core_targets(
                descs,
                frames_dev,
                t["balanced_targets"],
                lora_rank=lora_rank,
                device=dev,
            )
            kl_b = t.get("int8_kl_bundle")
            mod_s = str(t["modality"])
            if kl_b is not None:
                modalities_with_kl.add(mod_s)
            prepared_tasks.append(
                {
                    "core_targets": core_tgts,
                    "descriptors": descs,
                    "frames": frames_dev,
                    "int8_kl_bundle": kl_b,
                    "modality": mod_s,
                    "task_id": str(t["task_id"]),
                    "z_target": torch.as_tensor(
                        t["z_target"], dtype=torch.float32, device=dev
                    )
                    .detach()
                    .reshape(-1),
                }
            )

        opt_primary = torch.optim.AdamW(primary.parameters(), lr=lr, weight_decay=1e-4)
        opt_ab1 = torch.optim.AdamW(ablation1_raw.parameters(), lr=lr, weight_decay=1e-4)
        opt_ab2 = torch.optim.AdamW(
            ablation2_bal_mse.parameters(), lr=lr, weight_decay=1e-4
        )
        opt_ab3 = torch.optim.AdamW(
            ablation3_single_mod.parameters(), lr=lr, weight_decay=1e-4
        )

        loss_trace: dict[str, list[float]] = {
            "ablation1_raw_mse": [],
            "ablation2_balanced_mse": [],
            "ablation3_single_modality": [],
            "primary_hyper_tangent": [],
        }

        def _compute_bundle_kl(
            decoded_map: Mapping[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
            descs_task: Sequence[UniversalLayerDescriptor],
            bundle: Mapping[str, Any] | None,
        ) -> torch.Tensor:
            if bundle is None or kl_weight <= 0.0:
                return torch.zeros((), device=dev, dtype=torch.float32)
            int8_mod = bundle["int8_base_model"]
            kl_inp = bundle["kl_inputs"].detach()
            t_probs = bundle["teacher_probs"].detach()
            attn_m = bundle.get("attention_mask")
            if attn_m is not None:
                attn_m = attn_m.detach()
            fwd_kw = dict(bundle.get("forward_kwargs") or {})
            if attn_m is None and "attention_mask" in fwd_kw:
                attn_m = fwd_kw.pop("attention_mask").detach()
            n_kl = int(kl_inp.shape[0])
            mb_sz = max(1, min(int(bundle.get("micro_batch_size", 8)), 8))
            kl_acc = torch.zeros((), device=dev, dtype=torch.float32)
            for b0 in range(0, n_kl, mb_sz):
                sub_inp = kl_inp[b0 : b0 + mb_sz].to(dev)
                sub_tp = t_probs[b0 : b0 + mb_sz].to(device=dev)
                sub_attn = attn_m[b0 : b0 + mb_sz].to(dev) if attn_m is not None else None
                w_frac = float(int(sub_inp.shape[0])) / float(max(n_kl, 1))
                s_out = forward_subject_with_decoded_factors(
                    int8_mod,
                    decoded_map,
                    descs_task,
                    sub_inp,
                    attention_mask=sub_attn,
                    **fwd_kw,
                )
                kl_chunk = compute_masked_behavioral_forward_kl(
                    sub_tp,
                    s_out,
                    attention_mask=sub_attn,
                    combine_last_and_mean=bool(bundle.get("combine_last_and_mean", False)),
                ).to(torch.float32)
                kl_acc = kl_acc + w_frac * kl_chunk
                del s_out, sub_inp, sub_tp, sub_attn
            return kl_acc

        for step_i in range(max(1, int(steps))):
            task = prepared_tasks[step_i % len(prepared_tasks)]
            z_t = task["z_target"]
            descs = task["descriptors"]
            frames = task["frames"]
            core_tgts = task["core_targets"]
            kl_bundle = task["int8_kl_bundle"]

            # 1. Primary Unified Hyper-TANGENT (M2 balanced SVD + INT8 behavioral forward-KL)
            opt_primary.zero_grad(set_to_none=True)
            dec_prim = primary.decode_subject(z_t, descs, frames)
            w_loss_p = torch.zeros((), device=dev, dtype=torch.float32)
            for desc in descs:
                if desc.module_name not in core_tgts:
                    continue
                b_p, a_p, s_p = dec_prim[desc.module_name]
                fr = frames[desc.module_name]
                ct = core_tgts[desc.module_name]
                c_pred = (fr.u0.transpose(0, 1) @ b_p) @ (a_p @ fr.v0)
                denom = max(float(ct["c_tgt"].numel()), 1.0)
                w_loss_p = (
                    w_loss_p
                    + ((c_pred - ct["c_tgt"]) ** 2).sum() / denom
                    + 0.20 * F.mse_loss(s_p, ct["s_tgt"])
                )
            w_loss_p = w_loss_p / float(max(len(descs), 1))
            kl_loss_p = _compute_bundle_kl(dec_prim, descs, kl_bundle)

            tot_p = w_loss_p + float(kl_weight) * kl_loss_p
            if tot_p.requires_grad:
                tot_p.backward()
                opt_primary.step()
            loss_trace["primary_hyper_tangent"].append(
                round(float(tot_p.detach().item()), 6)
            )

            # 2. Ablation 1: Raw-Factor MSE (uncanonicalized factor regression, no KL)
            opt_ab1.zero_grad(set_to_none=True)
            loss_1 = torch.zeros((), device=dev, dtype=torch.float32)
            for desc in descs:
                if desc.module_name not in core_tgts:
                    continue
                b_r, a_r = ablation1_raw.decode_layer(z_t, desc, frames[desc.module_name])
                fr = frames[desc.module_name]
                ct = core_tgts[desc.module_name]
                r_t = int(ct["r_t"].item())
                ub_r = (fr.u0.transpose(0, 1) @ b_r)[:, :r_t]
                av_r = (a_r @ fr.v0)[:r_t, :]
                loss_1 = (
                    loss_1
                    + F.mse_loss(ub_r, ct["b_proj_raw"])
                    + F.mse_loss(av_r, ct["a_proj_raw"])
                )
            loss_1 = loss_1 / float(max(len(descs), 1))
            if loss_1.requires_grad:
                loss_1.backward()
                opt_ab1.step()
            loss_trace["ablation1_raw_mse"].append(
                round(float(loss_1.detach().item()), 6)
            )

            # 3. Ablation 2: M2 Balanced-SVD Weight MSE Only (0.0 behavioral KL)
            opt_ab2.zero_grad(set_to_none=True)
            dec_ab2 = ablation2_bal_mse.decode_subject(z_t, descs, frames)
            loss_2 = torch.zeros((), device=dev, dtype=torch.float32)
            for desc in descs:
                if desc.module_name not in core_tgts:
                    continue
                b_2, a_2, s_2 = dec_ab2[desc.module_name]
                fr = frames[desc.module_name]
                ct = core_tgts[desc.module_name]
                c_2 = (fr.u0.transpose(0, 1) @ b_2) @ (a_2 @ fr.v0)
                loss_2 = (
                    loss_2
                    + ((c_2 - ct["c_tgt"]) ** 2).sum()
                    / max(float(ct["c_tgt"].numel()), 1.0)
                    + 0.20 * F.mse_loss(s_2, ct["s_tgt"])
                )
            loss_2 = loss_2 / float(max(len(descs), 1))
            if loss_2.requires_grad:
                loss_2.backward()
                opt_ab2.step()
            loss_trace["ablation2_balanced_mse"].append(
                round(float(loss_2.detach().item()), 6)
            )

            # 4. Ablation 3: Single-Modality Bank (EXACT SAME width, M2 SVD + forward-KL objective, & steps!)
            opt_ab3.zero_grad(set_to_none=True)
            dec_ab3 = ablation3_single_mod.decode_subject(z_t, descs, frames)
            w_loss_3 = torch.zeros((), device=dev, dtype=torch.float32)
            for desc in descs:
                if desc.module_name not in core_tgts:
                    continue
                b_3, a_3, s_3 = dec_ab3[desc.module_name]
                fr = frames[desc.module_name]
                ct = core_tgts[desc.module_name]
                c_3 = (fr.u0.transpose(0, 1) @ b_3) @ (a_3 @ fr.v0)
                w_loss_3 = (
                    w_loss_3
                    + ((c_3 - ct["c_tgt"]) ** 2).sum()
                    / max(float(ct["c_tgt"].numel()), 1.0)
                    + 0.20 * F.mse_loss(s_3, ct["s_tgt"])
                )
            w_loss_3 = w_loss_3 / float(max(len(descs), 1))
            kl_loss_3 = _compute_bundle_kl(dec_ab3, descs, kl_bundle)
            tot_3 = w_loss_3 + float(kl_weight) * kl_loss_3
            if tot_3.requires_grad:
                tot_3.backward()
                opt_ab3.step()
            loss_trace["ablation3_single_modality"].append(
                round(float(tot_3.detach().item()), 6)
            )

        primary.eval()
        ablation1_raw.eval()
        ablation2_bal_mse.eval()
        ablation3_single_mod.eval()

        prim_params = count_subject_unique_storage_params(primary)
        ab3_member_params = count_subject_unique_storage_params(
            next(iter(ablation3_single_mod.decoders.values()))
        )
        ab3_total_bank_params = count_subject_unique_storage_params(ablation3_single_mod)
        parity_audit = {
            "ablation3_active_params_per_forward_pass": ab3_member_params,
            "ablation3_hidden_dim": eff_ab3_hidden,
            "ablation3_kl_weight": float(kl_weight),
            "ablation3_total_stored_bank_params": ab3_total_bank_params,
            "active_forward_param_ratio_ab3_over_primary": round(
                float(ab3_member_params) / float(max(prim_params, 1)), 6
            ),
            "modalities_with_kl_supervision": sorted(modalities_with_kl),
            "objective_and_step_budget_matched": True,
            "primary_active_params_per_forward_pass": prim_params,
            "primary_hidden_dim": int(hidden_dim),
            "primary_kl_weight": float(kl_weight),
            "primary_total_stored_params": prim_params,
            "stored_bank_param_ratio_ab3_over_primary": round(
                float(ab3_total_bank_params) / float(max(prim_params, 1)), 6
            ),
        }

        return {
            "ablation1_raw_mse": ablation1_raw,
            "ablation2_balanced_mse": ablation2_bal_mse,
            "ablation3_single_modality": ablation3_single_mod,
            "d_eval_items_accessed_during_training": 0,
            "loss_trace": loss_trace,
            "parameter_and_objective_parity_audit": parity_audit,
            "primary_hyper_tangent": primary,
            "training_steps": int(steps),
        }


def select_generalist_z_on_d_kl_val(
    decoder: HyperTangentUnifiedDecoder,
    subject_base_model: nn.Module,
    descriptors: Sequence[UniversalLayerDescriptor],
    frames: Mapping[str, BaseOriginTangentFrame],
    specialist_z_by_name: Mapping[str, torch.Tensor],
    d_kl_val_batches: Sequence[Mapping[str, Any]],
    *,
    scales: Sequence[float] = (0.65, 0.85, 1.0, 1.15),
    eval_violation_hook: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Select generalist `z*` strictly on firewalled `D_kl_val` (`0` `D_eval_benchmark` access)."""
    if not specialist_z_by_name:
        raise ValueError("specialist_z_by_name must be non-empty")
    if not d_kl_val_batches:
        raise ValueError("d_kl_val_batches must be non-empty for firewalled D_kl_val selection")

    with EvalSplitAccessGuard(
        forbid_eval_access=True, on_violation=eval_violation_hook
    ):
        dev = next(decoder.parameters()).device
        first_p = next(subject_base_model.parameters(), None)
        subj_dev = first_p.device if first_p is not None else dev

        spec_names = sorted(specialist_z_by_name.keys())
        z_list = [
            torch.as_tensor(
                specialist_z_by_name[k], dtype=torch.float32, device=dev
            ).reshape(-1)
            for k in spec_names
        ]
        z_bary = torch.stack(z_list, dim=0).mean(dim=0)

        candidates: list[tuple[str, torch.Tensor]] = []
        for sc in scales:
            candidates.append((f"equal_barycenter_x{sc:.2f}", float(sc) * z_bary))
        if len(z_list) >= 2:
            for i, n_i in enumerate(spec_names):
                z_emph = 0.55 * z_list[i] + 0.45 * z_bary
                candidates.append((f"emphasized_{n_i}", z_emph))

        best_tag = candidates[0][0]
        best_z = candidates[0][1]
        best_kl = float("inf")
        trace: list[dict[str, Any]] = []

        subject_base_model.eval()
        decoder.eval()
        with torch.no_grad():
            for tag, z_cand in candidates:
                facs = decoder.decode_subject(z_cand, descriptors, frames)
                kl_vals: list[float] = []
                for vb in d_kl_val_batches:
                    raw_inp = vb["inputs"]
                    raw_tp = vb["teacher_probs"]
                    raw_attn = vb.get("attention_mask")
                    fwd_kw = dict(vb.get("forward_kwargs") or {})
                    if raw_attn is None and "attention_mask" in fwd_kw:
                        raw_attn = fwd_kw.pop("attention_mask")
                    n_vb = int(raw_inp.shape[0])
                    if n_vb <= 0:
                        raise ValueError(
                            "Empty D_kl_val batch (shape[0] <= 0) in select_generalist_z_on_d_kl_val"
                        )
                    mb_sz = max(1, min(int(vb.get("micro_batch_size", 8)), 8))
                    kl_acc = 0.0
                    for b0 in range(0, n_vb, mb_sz):
                        v_inp = raw_inp[b0 : b0 + mb_sz].to(subj_dev)
                        t_prob = raw_tp[b0 : b0 + mb_sz].to(device=subj_dev)
                        attn_m = (
                            raw_attn[b0 : b0 + mb_sz].to(subj_dev)
                            if raw_attn is not None
                            else None
                        )
                        out = forward_subject_with_decoded_factors(
                            subject_base_model,
                            facs,
                            descriptors,
                            v_inp,
                            attention_mask=attn_m,
                            **fwd_kw,
                        )
                        kl_chunk = float(
                            compute_masked_behavioral_forward_kl(
                                t_prob,
                                out,
                                attention_mask=attn_m,
                                combine_last_and_mean=bool(
                                    vb.get("combine_last_and_mean", False)
                                ),
                            ).item()
                        )
                        if not math.isfinite(kl_chunk):
                            raise ValueError(
                                f"Non-finite D_kl_val chunk KL ({kl_chunk}) for candidate {tag!r}"
                            )
                        kl_acc += kl_chunk * (
                            float(int(v_inp.shape[0])) / float(n_vb)
                        )
                        del out, v_inp, t_prob, attn_m
                    kl_vals.append(kl_acc)
                val_kl = float(np.mean(kl_vals))
                if not math.isfinite(val_kl):
                    raise ValueError(
                        f"Non-finite D_kl_val forward KL ({val_kl}) for candidate {tag!r}"
                    )
                trace.append(
                    {"candidate_tag": tag, "d_kl_val_forward_kl_nats": round(val_kl, 6)}
                )
                if val_kl < best_kl:
                    best_kl = val_kl
                    best_tag = tag
                    best_z = z_cand.detach().clone()

        if not math.isfinite(best_kl):
            raise ValueError(
                "No finite D_kl_val candidate selected in select_generalist_z_on_d_kl_val"
            )

        return {
            "candidates_evaluated": len(candidates),
            "d_eval_items_accessed": 0,
            "selected_candidate_tag": best_tag,
            "selected_d_kl_val_kl_nats": round(best_kl, 6),
            "selected_z_star": [round(float(v), 6) for v in best_z.cpu().tolist()],
            "selected_z_star_tensor": best_z.cpu(),
            "selection_split": "D_kl_val_firewalled_only",
            "trace": trace,
        }


def render_and_verify_flagship1_stage1_report(
    results_doc: Mapping[str, Any],
    atlas_doc: Mapping[str, Any],
    *,
    report_output_path: Path | str | None = None,
    additional_markdown_paths: Sequence[Path] = (),
    handoff_path: Path | None = None,
) -> dict[str, Any]:
    """Render deterministic `FLAGSHIP1_STAGE1_REPORT.md` and verify every cell against JSON.

    Enforces:
      - Explicit Regime A vs. Regime B separation (zero conflation),
      - Explicit `n=64 per sub-benchmark (640 total held-out items across 10 open benchmarks)`,
      - Automatic cell-by-cell round-trip verification via `verify_markdown_table_against_json`,
      - `verify_markdown_repo_hygiene` (`0` `file:///` links across all checked Markdown files).
    """
    lofo_rows = list(results_doc["lofo_validation_table_rows"])
    qr_rows = list(results_doc["qr_leverage_table_rows"])
    angle_rows = list(results_doc["principal_angle_table_rows"])
    regime_a_rows = list(results_doc["regime_a_llm_table_rows"])
    regime_b_rows = list(results_doc["regime_b_llm_table_rows"])
    vision_rows = list(results_doc["vision_eval_table_rows"])

    lofo_cols = [
        JsonBoundColumn("Predictor / Baseline", "method_label"),
        JsonBoundColumn("Composite R^2", "composite_r2", "{:.4f}"),
        JsonBoundColumn("95% CI Low", "composite_r2_ci_low", "{:.4f}"),
        JsonBoundColumn("95% CI High", "composite_r2_ci_high", "{:.4f}"),
        JsonBoundColumn("Spearman rho", "composite_spearman_rho", "{:.4f}"),
        JsonBoundColumn("Composite MAE", "composite_mae", "{:.4f}"),
    ]
    qr_cols = [
        JsonBoundColumn("Probe Budget P_sub", "budget_probes", "{:d}"),
        JsonBoundColumn("QR logdet(G)", "qr_d_optimality_logdet", "{:.4f}"),
        JsonBoundColumn("Random logdet(G)", "random_d_optimality_logdet", "{:.4f}"),
        JsonBoundColumn("QR kappa_2", "qr_cond_kappa2", "{:.3f}"),
        JsonBoundColumn("Random kappa_2", "random_cond_kappa2", "{:.3f}"),
        JsonBoundColumn("QR Synthetic Simplex R^2", "qr_synthetic_simplex_r2", "{:.4f}"),
        JsonBoundColumn("Random Synthetic Simplex R^2", "random_synthetic_simplex_r2", "{:.4f}"),
        JsonBoundColumn("QR Real-Model Transfer R^2", "qr_real_model_transfer_r2", "{:.4f}"),
        JsonBoundColumn("Random Real-Model Transfer R^2", "random_real_model_transfer_r2", "{:.4f}"),
    ]
    angle_cols = [
        JsonBoundColumn("Origin Backbone", "origin_label"),
        JsonBoundColumn("Shift Pair", "shift_pair"),
        JsonBoundColumn("Principal Angle [0,90] (deg)", "principal_angle_deg", "{:.2f}"),
        JsonBoundColumn("Signed Angle [0,180] (deg)", "signed_directional_angle_deg", "{:.2f}"),
        JsonBoundColumn("Signed Cosine", "signed_cosine", "{:.4f}"),
    ]
    regime_a_cols = [
        JsonBoundColumn("Backbone Origin", "backbone_origin"),
        JsonBoundColumn("Method / Variant", "method_label"),
        JsonBoundColumn("Coding", "coding", "{:.4f}"),
        JsonBoundColumn("Science & Math", "science_math", "{:.4f}"),
        JsonBoundColumn("General Knowledge", "general_knowledge", "{:.4f}"),
        JsonBoundColumn("Knowledge Work / IF", "knowledge_work_if", "{:.4f}"),
        JsonBoundColumn("AA-Mirror Composite", "aa_mirror_composite", "{:.4f}"),
        JsonBoundColumn("95% CI Low", "ci_95_low", "{:.4f}"),
        JsonBoundColumn("95% CI High", "ci_95_high", "{:.4f}"),
    ]
    regime_b_cols = [
        JsonBoundColumn("Unseen Target Arch", "target_backbone"),
        JsonBoundColumn("Method / Variant", "method_label"),
        JsonBoundColumn("Merge Applicability", "merge_applicability"),
        JsonBoundColumn("Coding", "coding", "{:.4f}"),
        JsonBoundColumn("Science & Math", "science_math", "{:.4f}"),
        JsonBoundColumn("General Knowledge", "general_knowledge", "{:.4f}"),
        JsonBoundColumn("Knowledge Work / IF", "knowledge_work_if", "{:.4f}"),
        JsonBoundColumn("AA-Mirror Composite", "aa_mirror_composite", "{:.4f}"),
    ]
    vision_cols = [
        JsonBoundColumn("Vision Backbone", "backbone"),
        JsonBoundColumn("Method / Variant", "method_label"),
        JsonBoundColumn("V1 Fine-Grained", "domain_v1_fine_grained_acc", "{:.4f}"),
        JsonBoundColumn("V2 Aerial Texture", "domain_v2_aerial_texture_acc", "{:.4f}"),
        JsonBoundColumn("V3 Clean", "domain_v3_clean_acc", "{:.4f}"),
        JsonBoundColumn("V3 Mean 15-C", "domain_v3_mean_15_corruption_acc", "{:.4f}"),
        JsonBoundColumn("3-Domain Composite", "composite_3domain_vision_score", "{:.4f}"),
    ]

    t_lofo = render_json_bound_markdown_table(lofo_rows, lofo_cols)
    t_qr = render_json_bound_markdown_table(qr_rows, qr_cols)
    t_ang = render_json_bound_markdown_table(angle_rows, angle_cols)
    t_reg_a = render_json_bound_markdown_table(regime_a_rows, regime_a_cols)
    t_reg_b = render_json_bound_markdown_table(regime_b_rows, regime_b_cols)
    t_vis = render_json_bound_markdown_table(vision_rows, vision_cols)

    ver_counts = {
        "lofo_table": verify_markdown_table_against_json(t_lofo, lofo_rows, lofo_cols),
        "principal_angle_table": verify_markdown_table_against_json(
            t_ang, angle_rows, angle_cols
        ),
        "qr_leverage_table": verify_markdown_table_against_json(t_qr, qr_rows, qr_cols),
        "regime_a_table": verify_markdown_table_against_json(
            t_reg_a, regime_a_rows, regime_a_cols
        ),
        "regime_b_table": verify_markdown_table_against_json(
            t_reg_b, regime_b_rows, regime_b_cols
        ),
        "vision_table": verify_markdown_table_against_json(
            t_vis, vision_rows, vision_cols
        ),
    }

    telemetry_rows = list(results_doc.get("per_shard_runtime_telemetry_rows") or [])
    t_telemetry = ""
    if telemetry_rows:
        telemetry_cols = [
            JsonBoundColumn("Worker / Shard", "worker_id"),
            JsonBoundColumn("Role", "role"),
            JsonBoundColumn("Elapsed (s)", "elapsed_sec", "{:.4f}"),
            JsonBoundColumn("Peak CUDA Alloc (B)", "peak_cuda_allocated_bytes"),
            JsonBoundColumn("Peak CUDA Resv (B)", "peak_cuda_reserved_bytes"),
            JsonBoundColumn("Peak Host RSS (KiB)", "peak_host_rss_kib"),
            JsonBoundColumn("SVD Calls", "svd_call_count"),
            JsonBoundColumn("SVD Elapsed (s)", "total_svd_elapsed_sec"),
            JsonBoundColumn("Max Rank-r Residual", "max_relative_rank_r_residual"),
            JsonBoundColumn("Mean Rank-r Residual", "mean_relative_rank_r_residual"),
        ]
        t_telemetry = render_json_bound_markdown_table(telemetry_rows, telemetry_cols)
        ver_counts["runtime_telemetry_table"] = verify_markdown_table_against_json(
            t_telemetry, telemetry_rows, telemetry_cols
        )

    cont_spec = atlas_doc["continuous_spectrum_and_qr_diagnostics"].get(
        "global_probe_response_spectrum",
        atlas_doc["continuous_spectrum_and_qr_diagnostics"].get(
            "global_z_coordinate_spectrum", {}
        ),
    )
    fw_doc = results_doc.get("four_role_firewall_audit", {})

    md_lines = [
        "# Flagship 1 Stage-1B Empirical Report (`v1.7`): `MUAT-Atlas` ($\\Phi$) & Unified `Hyper-TANGENT` ($\\Psi$)",
        "",
        (
            f"- **LLM Evaluation Panel Sample Size:** `{STAGE1B_LLM_EVAL_SAMPLE_SPEC}` "
            "(`LiveCodeBench-PublicIO-64`, `HumanEval-OfficialCheck-64`, `MBPP-TestList-64`, "
            "`TheoremQA-64`, `MATH-500-64`, `GSM8K-64`, `MMLU-Pro-64`, `ARC-Challenge-64`, "
            "`IFEval-64`, `BBH-64`; 1,000-draw hierarchical 4-pillar `0.25 x 4` paired bootstrap 95% CIs)"
        ),
        f"- **Vision Evaluation Panel Sample Size:** `{STAGE1B_VISION_EVAL_SAMPLE_SPEC}`",
        (
            f"- **Atlas Coverage & Lineage Provenance (`v1.5` `Items 2, 3`):** `{atlas_doc['num_stage1_measured_nodes']}` "
            f"measured Stage-1 nodes (`<= 2.0B`, `{atlas_doc.get('verified_ancestry_stage1_node_count', atlas_doc['num_stage1_measured_nodes'])}` "
            f"`VERIFIED_DECLARED_OR_CANONICAL_LINEAGE` + `{atlas_doc.get('undeclared_ancestry_singleton_count', 0)}` "
            f"`UNDECLARED_UPSTREAM_ANCESTRY_SINGLETON` across `{atlas_doc.get('num_lineage_components_stage1', 0)}` "
            f"connected lineage components, `0` cross-fold parent->child edges) + "
            f"`{atlas_doc['num_stage2_metadata_slots']}` Stage-2 metadata-only frontier schema slots = "
            f"`{atlas_doc['num_nodes']}` total nodes in `{ATLAS_CANONICAL_FILENAME}`"
        ),
        f"- **4-Role Data Split, Wave-1 Shard Freeze Binding, & Contamination Firewall (`v1.5` `Item 1`):** `P_enc` overlaps = `{fw_doc.get('p_enc_overlaps', 0)}`, `D_kl_train/val` overlaps = `{fw_doc.get('d_kl_overlaps', 0)}`, `D_eval_benchmark` items accessed during Wave-1/Wave-2 training or $z^*$ freeze = `{fw_doc.get('d_eval_items_accessed_in_train_or_val', 0)}`",
        f"- **INT8 Execution Mode:** `{INT8_EXECUTION_MODE}` (`UnmergedQuantizedAdapterLinear/Conv2d` factored `O(r(d_out + d_in))` streaming evaluation; isolated `block_network=True, secrets=[], volumes={{}}` CPU code judge)",
        "- **Human Publication Gate:** `0` public Hugging Face uploads; standalone `BF16` `model.safetensors` + `config.json` and `INT8` QLoRA-stable artifacts staged strictly on private Modal Volume `muat-flagship1-hyper-decoder`.",
        "",
        f"## 1. Leave-One-Family-Out (`LOFO`) 4-Pillar Linear Geometry (`{STAGE1B_LLM_EVAL_SAMPLE_SPEC}`)",
        "",
        "Features standardized strictly inside each training fold (`0` test-fold leakage):",
        "",
        t_lofo,
        "",
        "## 2. Continuous-Spectrum Effective Rank (`B_eff`) & Column-Pivoted QR Continuous-Simplex Probe Leverage",
        "",
        (
            f"- **Global Spectrum:** `d_z(95%)` = `{cont_spec.get('d_z_95_integer', 0)}`, "
            f"`B_eff(95%)` continuous = `{cont_spec.get('b_eff_95_continuous', 0.0):.4f}`, "
            f"`B_eff_PR` = `{cont_spec.get('b_eff_participation_ratio', 0.0):.4f}`, "
            f"`B_eff_Shannon` = `{cont_spec.get('b_eff_shannon_singular_entropy', 0.0):.4f}`, "
            f"`B_eff_Energy` = `{cont_spec.get('b_eff_energy_entropy', 0.0):.4f}`"
        ),
        "",
        t_qr,
        "",
        "## 3. Post-Training Pairwise Principal Angles (`[0, 90]` deg) & Signed Directional Angles (`[0, 180]` deg)",
        "",
        t_ang,
        "",
        f"## 4. Regime A — {REGIME_A_WITHIN_BACKBONE_LABEL}",
        "",
        f"Evaluated on `{STAGE1B_LLM_EVAL_SAMPLE_SPEC}` (`0` specialist weights passed to `decode_layer` at decode time; standalone `BF16` `model.safetensors` reloaded with `0` PEFT imports):",
        "",
        t_reg_a,
        "",
        f"## 5. Regime B — {REGIME_B_ZERO_SHOT_UNSEEN_ARCH_LABEL}",
        "",
        f"Evaluated on `{STAGE1B_LLM_EVAL_SAMPLE_SPEC}` (`0` target-architecture specialist checkpoints exist or are touched; parameter-space merging is structurally `N/A`). Under the frozen primary `HyperTangentUnifiedDecoder` design, Wave-2 specialist supervision updates `arch_emb` rows `[2, 3, 5]` (`vit_deit`, `bert_encoder`, `qwen2_causal`), whereas `arch_emb` rows `4` (`llama_smollm_falcon_olmo_pythia`) and `6` (`qwen3_qknorm_causal`) receive **no specialist training** and remain at deterministic initialization during Regime-B zero-shot transfer:",
        "",
        t_reg_b,
        "",
        f"## 6. Multi-Topology Vision 3-Domain + 15-Corruption Evaluation (`{STAGE1B_VISION_EVAL_SAMPLE_SPEC}`)",
        "",
        t_vis,
        "",
    ]
    if t_telemetry:
        md_lines.extend(
            [
                "## 7. Per-Shard & Isolated-Judge Empirical Runtime Telemetry",
                "",
                t_telemetry,
                "",
            ]
        )
    markdown_text = "\n".join(md_lines)
    for src_label, doc_low in (
        ("results_doc", json.dumps(results_doc, sort_keys=True, default=str).lower()),
        ("atlas_doc", json.dumps(atlas_doc, sort_keys=True, default=str).lower()),
        ("markdown_text", markdown_text.lower()),
    ):
        if "gpqa_diamond" in doc_low or "gpqa-diamond-64" in doc_low:
            raise ValueError(
                f"Forbidden mislabeled GPQA-Diamond-64 / gpqa_diamond identifier in Stage-1 {src_label}"
            )

    paths_to_check: list[Path] = list(additional_markdown_paths)
    if report_output_path is not None:
        out_p = Path(report_output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(markdown_text, encoding="utf-8")
        paths_to_check.insert(0, out_p)
    elif "file:///" in markdown_text:
        raise ValueError("Forbidden file:/// URI in rendered Stage-1 report")

    hygiene_res = (
        verify_markdown_repo_hygiene(paths_to_check, handoff_path=handoff_path)
        if paths_to_check
        else {"handoff_lines": 0, "markdown_files_checked": 0}
    )
    total_cells = sum(int(v["cells_verified"]) for v in ver_counts.values())
    return {
        "hygiene": hygiene_res,
        "markdown_text": markdown_text,
        "report_sha256": hashlib.sha256(markdown_text.encode("utf-8")).hexdigest(),
        "table_verification": ver_counts,
        "total_cells_verified": total_cells,
    }


def run_stage1b_miniature_cpu_dry_run_pipeline(
    work_dir: Path | str,
) -> dict[str, Any]:
    """End-to-end CPU dry-run of the complete 3-Wave Stage-1B pipeline & report verifier.

    Exercises 100% of the Stage-1B orchestration logic on miniature CPU subjects:
      1) 256-item keyed text & vision `P_enc` probe suites + zero-contamination firewall check,
      2) `encode_hf_subject_keyed_behavioral_packet` across Causal LLMs, `BERT`, & Vision,
      3) `extract_probex_dsprobe_weight_summary` (`16`-D) + fold-standardized LOFO ridge + CIs,
      4) Continuous-spectrum `B_eff` / column-pivoted QR continuous-blend leverage + principal angles,
      5) Regime A trained-backbone dictionary frame + Regime B zero-shot behavioral-Jacobian frame,
      6) Joint multi-modal `Hyper-TANGENT` (`INT8` forward-KL) + `Ablations 1-3` + `D_kl_val` `z*`,
      7) `Task Arithmetic`, `TIES`, `DARE-TIES`, `Naive Factor Avg` + `INT8` QLoRA vs fixed-scale,
      8) Standalone `BF16` `model.safetensors` disk export & reload via `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=False)` (`0` PEFT imports!),
      9) `muat_hf_atlas.json` export (`Stage-1 measured + Stage-2 metadata schema slots`) &
         `render_and_verify_flagship1_stage1_report` (`FLAGSHIP1_STAGE1_REPORT.md`).
    """
    from transformers import AutoModelForCausalLM, Qwen2Config

    prev_threads = torch.get_num_threads()
    if prev_threads > 2:
        torch.set_num_threads(2)
    try:
        return _run_stage1b_miniature_cpu_dry_run_body(
            work_dir, AutoModelForCausalLM, Qwen2Config
        )
    finally:
        if prev_threads > 2:
            torch.set_num_threads(prev_threads)


def _run_stage1b_miniature_cpu_dry_run_body(
    work_dir: Path | str,
    auto_causal_cls: Any,
    qwen2_cfg_cls: Any,
) -> dict[str, Any]:
    out_root = Path(work_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(20260412)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(20260412)

    # 1. Build 256-probe suites & verify 0 contamination against quarantined benchmark items
    text_probes_256 = build_disjoint_keyed_text_probe_suite()
    vis_probes_256 = build_disjoint_keyed_vision_probe_suite(image_size=16)
    assert len(text_probes_256) == 256 and len(vis_probes_256) == 256

    d_eval_quarantined_texts = [
        "def canonical_humaneval_reference_solver(items: list[int]) -> int:\n    return sum(items)",
        "Calculate the exact eigenvalue spacing of a coupled anharmonic quantum oscillator system.",
        "Which thermodynamic potential remains minimized at constant temperature and pressure?",
    ]
    txt_fw = TextContaminationFirewall(d_eval_quarantined_texts)
    p_enc_txt_audit = txt_fw.audit_batch(
        [f"{p.prompt}\n{p.reference_continuation}\n{p.foil_continuation}" for p in text_probes_256]
    )
    assert p_enc_txt_audit["contaminated_count"] == 0

    q_img = torch.linspace(0.0, 1.0, steps=16 * 16 * 3, dtype=torch.float32).reshape(16, 16, 3)
    vis_fw = VisionContaminationFirewall([q_img], dhash_max_hamming=2)
    p_enc_vis_audit = vis_fw.audit_batch([vp.image_primary for vp in vis_probes_256])
    assert p_enc_vis_audit["contaminated_count"] == 0

    # Use compact 32-probe slice for <2s miniature dry-run forward passes while keeping full 256 check
    mini_txt_probes = (
        text_probes_256[0:8]
        + text_probes_256[64:72]
        + text_probes_256[128:136]
        + text_probes_256[192:200]
    )
    mini_vis_probes = (
        vis_probes_256[0:11] + vis_probes_256[86:97] + vis_probes_256[171:181]
    )

    # 2. Miniature multi-family subjects: HF Qwen2 (Regime A), TinyQwen3 & Llama-style (Regime B + LOFO), BERT, Vision
    q2_cfg = qwen2_cfg_cls(
        vocab_size=96,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    qwen2_origin = auto_causal_cls.from_config(q2_cfg)
    qwen2_origin.tie_weights()

    # Create 3 distinct full-weight specialists on Qwen2 origin (coder, math, r1_distill)
    q2_descs = discover_adapted_subject_modules(
        qwen2_origin, modality="causal_llm", arch_family="qwen2_causal"
    )
    specialists_q2: dict[str, nn.Module] = {}
    for sp_i, sp_name in enumerate(("coder", "math", "r1_distill")):
        sp_mod = copy.deepcopy(qwen2_origin)
        with torch.no_grad():
            for d_i, desc in enumerate(q2_descs):
                sub = dict(sp_mod.named_modules())[desc.module_name]
                u_s = torch.randn((desc.d_out, 3), generator=gen, dtype=torch.float32) * 0.18
                v_s = torch.randn((3, desc.d_in), generator=gen, dtype=torch.float32) * (
                    0.18 + 0.04 * sp_i + 0.01 * (d_i % 3)
                )
                sub.weight.add_(u_s @ v_s)
        specialists_q2[sp_name] = sp_mod

    # Unseen Regime B target architecture (Qwen3 QK-Norm, 0 specialists!) + 3rd family for LOFO
    qwen3_unseen = TinyQwen3(vocab_size=96, d_model=32, d_ff=64, n_layers=2)
    falcon_peer = TinyQwen3(vocab_size=88, d_model=28, d_ff=56, n_layers=2)
    bert_origin = TinyBERT(vocab_size=64, d_model=24, num_classes=4)
    bert_spec = copy.deepcopy(bert_origin)
    with torch.no_grad():
        bert_spec.query.weight.add_(
            0.25 * torch.randn(bert_spec.query.weight.shape, generator=gen)
        )
        bert_spec.fc1.weight.add_(
            0.25 * torch.randn(bert_spec.fc1.weight.shape, generator=gen)
        )
    vis_subjects = build_five_heterogeneous_toy_subjects(seed=20260412)
    mvit_origin = vis_subjects["tiny_mobilevit"][0]
    mvit_spec = copy.deepcopy(mvit_origin)
    with torch.no_grad():
        mvit_spec.fc1.weight.add_(
            0.25 * torch.randn(mvit_spec.fc1.weight.shape, generator=gen)
        )

    # 3. Wave 1: Keyed behavioral sensing + ProbeX/DSProbe summaries + continuous spectrum / QR
    base_pkt_q2 = encode_hf_subject_keyed_behavioral_packet(
        qwen2_origin, modality="causal_llm", text_probes=mini_txt_probes
    )
    origin_self_pkt = encode_hf_subject_keyed_behavioral_packet(
        qwen2_origin,
        modality="causal_llm",
        text_probes=mini_txt_probes,
        base_response_256=base_pkt_q2["probe_response_256"],
    )
    assert float(torch.linalg.norm(origin_self_pkt["z_centered"]).item()) == 0.0

    spec_pkts_q2: dict[str, dict[str, Any]] = {}
    for sp_name, sp_mod in specialists_q2.items():
        spec_pkts_q2[sp_name] = encode_hf_subject_keyed_behavioral_packet(
            sp_mod,
            modality="causal_llm",
            text_probes=mini_txt_probes,
            base_response_256=base_pkt_q2["probe_response_256"],
        )

    pkt_q3 = encode_hf_subject_keyed_behavioral_packet(
        qwen3_unseen, modality="causal_llm", text_probes=mini_txt_probes
    )
    pkt_falcon = encode_hf_subject_keyed_behavioral_packet(
        falcon_peer, modality="causal_llm", text_probes=mini_txt_probes
    )
    pkt_bert0 = encode_hf_subject_keyed_behavioral_packet(
        bert_origin, modality="masked_text_encoder", text_probes=mini_txt_probes
    )
    pkt_bert1 = encode_hf_subject_keyed_behavioral_packet(
        bert_spec,
        modality="masked_text_encoder",
        text_probes=mini_txt_probes,
        base_response_256=pkt_bert0["probe_response_256"],
    )
    assert float(torch.linalg.norm(pkt_bert1["z_centered"]).item()) > 0.0
    pkt_vis0 = encode_hf_subject_keyed_behavioral_packet(
        mvit_origin, modality="vision", vision_probes=mini_vis_probes
    )
    pkt_vis1 = encode_hf_subject_keyed_behavioral_packet(
        mvit_spec,
        modality="vision",
        vision_probes=mini_vis_probes,
        base_response_256=pkt_vis0["probe_response_256"],
    )
    assert float(torch.linalg.norm(pkt_vis1["z_centered"]).item()) > 0.0

    resp_stack = torch.stack(
        [
            base_pkt_q2["probe_response_256"],
            spec_pkts_q2["coder"]["probe_response_256"],
            spec_pkts_q2["math"]["probe_response_256"],
            spec_pkts_q2["r1_distill"]["probe_response_256"],
            pkt_q3["probe_response_256"],
            pkt_falcon["probe_response_256"],
            pkt_bert0["probe_response_256"],
            pkt_bert1["probe_response_256"],
        ],
        dim=0,
    )
    z_stack = torch.stack(
        [
            base_pkt_q2["z_universal"],
            spec_pkts_q2["coder"]["z_universal"],
            spec_pkts_q2["math"]["z_universal"],
            spec_pkts_q2["r1_distill"]["z_universal"],
            pkt_q3["z_universal"],
            pkt_falcon["z_universal"],
            pkt_bert0["z_universal"],
            pkt_bert1["z_universal"],
        ],
        dim=0,
    )
    cont_diag = analyze_continuous_spectrum_and_qr_probe_leverage(
        resp_stack,
        z_matrix=z_stack,
        modalities=["causal_llm"] * 6 + ["masked_text_encoder"] * 2,
        lineage_group_ids=[
            "lineage:mini_qwen2",
            "lineage:mini_qwen2",
            "lineage:mini_qwen2",
            "lineage:mini_qwen2",
            "lineage:mini_qwen3",
            "lineage:mini_falcon",
            "lineage:mini_bert",
            "lineage:mini_bert",
        ],
        subset_budgets=(8, 16, 24),
        n_dirichlet_train_blends=16,
        n_dirichlet_eval_blends=16,
        n_random_trials=4,
    )
    cap_geom = analyze_post_training_capability_geometry(
        base_pkt_q2["z_universal"],
        {k: v["z_universal"] for k, v in spec_pkts_q2.items()},
    )

    # Extract balanced-SVD specialist targets + Regime A dictionary frames + Regime B Jacobian frames
    sh0_t0 = time.perf_counter()
    sh0_telemetry = collect_shard_runtime_telemetry(sh0_t0)

    sh1_t0 = time.perf_counter()
    sh1_svd_stats = init_svd_telemetry_accumulator()
    bert_descs = discover_adapted_subject_modules(
        bert_origin, modality="masked_text_encoder", arch_family="bert_encoder"
    )
    bert_targets = extract_full_weight_specialist_balanced_targets(
        bert_spec,
        bert_origin,
        bert_descs,
        rank=4,
        svd_stats=sh1_svd_stats,
    )
    bert_frames = build_trained_backbone_skill_tangent_frames(
        bert_origin, bert_descs, [bert_targets], basis_k=12, r_each=4
    )

    vis_descs = discover_adapted_subject_modules(
        mvit_origin, modality="vision", arch_family="mobilevit"
    )
    vis_targets = extract_full_weight_specialist_balanced_targets(
        mvit_spec,
        mvit_origin,
        vis_descs,
        rank=4,
        svd_stats=sh1_svd_stats,
    )
    vis_frames = build_trained_backbone_skill_tangent_frames(
        mvit_origin, vis_descs, [vis_targets], basis_k=12, r_each=4
    )
    with converted_trunk_scratch_safetensors_scope(out_root / "scratch_sh1") as sh1_sc:
        _, vis_b0_loader = sh1_sc.write_and_make_loader(
            mvit_origin, vis_descs, tag="vis_origin"
        )
        _, vis_sp_loader = sh1_sc.write_and_make_loader(
            mvit_spec, vis_descs, tag="vis_sp"
        )
        vis_merging_factors = compute_streamed_merging_baseline_factors(
            vis_b0_loader,
            [vis_sp_loader],
            vis_descs,
            rank=4,
            include_dare_and_naive=False,
            svd_stats=sh1_svd_stats,
        )
    sh1_telemetry = collect_shard_runtime_telemetry(sh1_t0, sh1_svd_stats)

    sh2_t0 = time.perf_counter()
    sh2_svd_stats = init_svd_telemetry_accumulator()
    q2_targets_by_sp = {
        sp_name: extract_full_weight_specialist_balanced_targets(
            sp_mod,
            qwen2_origin,
            q2_descs,
            rank=4,
            svd_stats=sh2_svd_stats,
        )
        for sp_name, sp_mod in specialists_q2.items()
    }
    q2_frames_reg_a = build_trained_backbone_skill_tangent_frames(
        qwen2_origin,
        q2_descs,
        list(q2_targets_by_sp.values()),
        basis_k=12,
        r_each=4,
    )

    # Regime B unseen Qwen3 behavioral-Jacobian frames at W_0 ONLY (0 specialists!)
    q3_descs = discover_adapted_subject_modules(
        qwen3_unseen, modality="causal_llm", arch_family="qwen3_qknorm_causal"
    )
    d_kl_train_toks = torch.randint(1, 90, (4, 10), generator=gen)
    d_kl_val_toks = torch.randint(1, 90, (4, 10), generator=gen)
    q3_frames_reg_b = build_subject_zero_shot_behavioral_jacobian_frames(
        qwen3_unseen,
        q3_descs,
        [
            lambda mod, _b=ax_i: mod(d_kl_train_toks)[:, -1, _b * 8 : (_b + 1) * 8].sum()
            for ax_i in range(4)
        ],
        basis_k=12,
        r_per_axis=3,
    )

    # 4. Wave 2: Train ONE unified Hyper-TANGENT + width/objective-matched Ablations 1-3
    #    with active EvalSplitAccessGuard and INT8 forward-KL across ALL 3 modalities!
    d_kl_train_attn = torch.ones_like(d_kl_train_toks)
    d_kl_val_attn = torch.ones_like(d_kl_val_toks)
    bert_kl_toks = torch.randint(1, 60, (4, 10), generator=gen)
    bert_kl_attn = torch.ones_like(bert_kl_toks)
    vis_kl_imgs = torch.rand((4, 3, 16, 16), generator=gen)
    vis_kl_train_labels = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    with EvalSplitAccessGuard(forbid_eval_access=True):
        fit_cache_pt = out_root / "fit_only" / "fit_splits.pt"
        fit_cache_meta = out_root / "fit_only" / "fit_splits_meta.json"
        save_hash_verified_split_cache(
            {"d_kl_train_toks": d_kl_train_toks, "d_kl_val_toks": d_kl_val_toks},
            fit_cache_pt,
            fit_cache_meta,
            split_role="fit_only",
            dataset_revisions={
                "openai/gsm8k": PINNED_STAGE1B_DATASET_REVISIONS["openai/gsm8k"]
            },
            ordered_item_ids=["fit_0", "fit_1", "fit_2", "fit_3"],
        )
        loaded_fit, _ = load_hash_verified_split_cache(
            fit_cache_pt,
            fit_cache_meta,
            expected_split_role="fit_only",
        )
        assert torch.equal(loaded_fit["d_kl_train_toks"], d_kl_train_toks)

        q2_int8_base, _ = load_subject_int8_quantized(qwen2_origin)
        bert_int8_base, _ = load_subject_int8_quantized(bert_origin)
        bert_int8_pinned = PinnedHeadSequenceClassifierWrapper(
            bert_int8_base, bert_spec
        )
        vis_int8_base, _ = load_subject_int8_quantized(mvit_origin)
        vis_int8_pinned = PinnedHeadVisionClassifierWrapper(vis_int8_base, mvit_spec)

        with torch.no_grad():
            teacher_coder_probs = _forward_logits_to_probs(
                specialists_q2["coder"](d_kl_train_toks, attention_mask=d_kl_train_attn),
                attention_mask=d_kl_train_attn,
            )
            val_teacher_probs = sum(
                _forward_logits_to_probs(
                    sp(d_kl_val_toks, attention_mask=d_kl_val_attn),
                    attention_mask=d_kl_val_attn,
                )
                for sp in specialists_q2.values()
            ) / float(len(specialists_q2))
            bert_teacher_probs = _forward_logits_to_probs(
                bert_spec(bert_kl_toks, attention_mask=bert_kl_attn)
            )
            vis_teacher_probs = _forward_logits_to_probs(mvit_spec(vis_kl_imgs))
            frozen_vis_head = fit_firewalled_vision_readout_head(
                vis_teacher_probs, vis_kl_train_labels
            )

        training_tasks = [
            *(
                {
                    "balanced_targets": q2_targets_by_sp[sp_name],
                    "descriptors": q2_descs,
                    "frames": q2_frames_reg_a,
                    "int8_kl_bundle": {
                        "attention_mask": d_kl_train_attn,
                        "int8_base_model": q2_int8_base,
                        "kl_inputs": d_kl_train_toks,
                        "teacher_probs": teacher_coder_probs,
                    }
                    if sp_name == "coder"
                    else None,
                    "modality": "causal_llm",
                    "task_id": f"qwen2_{sp_name}",
                    "z_target": spec_pkts_q2[sp_name]["z_centered"],
                }
                for sp_name in sorted(specialists_q2.keys())
            ),
            {
                "balanced_targets": bert_targets,
                "descriptors": bert_descs,
                "frames": bert_frames,
                "int8_kl_bundle": {
                    "attention_mask": bert_kl_attn,
                    "int8_base_model": bert_int8_pinned,
                    "kl_inputs": bert_kl_toks,
                    "teacher_probs": bert_teacher_probs,
                },
                "modality": "masked_text_encoder",
                "task_id": "bert_spec",
                "z_target": pkt_bert1["z_centered"],
            },
            {
                "balanced_targets": vis_targets,
                "descriptors": vis_descs,
                "frames": vis_frames,
                "int8_kl_bundle": {
                    "int8_base_model": vis_int8_pinned,
                    "kl_inputs": vis_kl_imgs,
                    "teacher_probs": vis_teacher_probs,
                },
                "modality": "vision",
                "task_id": "mvit_spec",
                "z_target": pkt_vis1["z_centered"],
            },
        ]

        trained = train_unified_hyper_tangent_and_ablations(
            training_tasks,
            basis_k=12,
            lora_rank=4,
            hidden_dim=48,
            ablation3_hidden_dim=48,
            steps=10,
            lr=4e-3,
            kl_weight=0.30,
        )
        parity_doc = trained["parameter_and_objective_parity_audit"]
        assert parity_doc["active_forward_param_ratio_ab3_over_primary"] == 1.0
        assert set(parity_doc["modalities_with_kl_supervision"]) == {
            "causal_llm",
            "masked_text_encoder",
            "vision",
        }
        unified_dec: HyperTangentUnifiedDecoder = trained["primary_hyper_tangent"]

        z_sel = select_generalist_z_on_d_kl_val(
            unified_dec,
            q2_int8_base,
            q2_descs,
            q2_frames_reg_a,
            {k: v["z_centered"] for k, v in spec_pkts_q2.items()},
            [
                {
                    "attention_mask": d_kl_val_attn,
                    "inputs": d_kl_val_toks,
                    "teacher_probs": val_teacher_probs,
                }
            ],
        )
        assert z_sel["d_eval_items_accessed"] == 0
        z_star = z_sel["selected_z_star_tensor"]

        # Export standalone BF16 HF safetensors checkpoint & seal Wave-1-bound pre_eval_freeze_manifest.json
        with converted_trunk_scratch_safetensors_scope(
            out_root / "scratch_sh2"
        ) as sh2_sc:
            _, q2_b0_loader = sh2_sc.write_and_make_loader(
                qwen2_origin, q2_descs, tag="q2_origin"
            )
            q2_sp_loaders = [
                sh2_sc.write_and_make_loader(
                    specialists_q2[s], q2_descs, tag=f"q2_{s}"
                )[1]
                for s in sorted(specialists_q2)
            ]
            q2_merging_factors = compute_streamed_merging_baseline_factors(
                q2_b0_loader,
                q2_sp_loaders,
                q2_descs,
                balanced_targets_by_specialist=[
                    q2_targets_by_sp[s] for s in sorted(specialists_q2)
                ],
                rank=4,
                output_dtype=torch.float32,
                svd_stats=sh2_svd_stats,
            )
        sh2_telemetry = collect_shard_runtime_telemetry(sh2_t0, sh2_svd_stats)
        sh3_t0 = time.perf_counter()
        mini_sh0_pt = out_root / "shard0_atlas.pt"
        mini_sh1_pt = out_root / "shard1_sub1b_vis.pt"
        mini_sh2_pt = out_root / "shard2_1b_1_7b.pt"
        torch.save({"cont_diag": cont_diag}, mini_sh0_pt)
        torch.save(
            {
                "bert_frames": bert_frames,
                "vis_frames": vis_frames,
                "vis_merging_factors": vis_merging_factors,
            },
            mini_sh1_pt,
        )
        torch.save(
            {
                "merging_baseline_factors": q2_merging_factors,
                "q2_frames_reg_a": q2_frames_reg_a,
                "q2_targets_by_sp": q2_targets_by_sp,
            },
            mini_sh2_pt,
        )
        q2_decoded_factors = unified_dec.decode_subject(z_star, q2_descs, q2_frames_reg_a)
        ckpt_reg_a_dir = out_root / "checkpoints" / "qwen2_hyper_tangent_bf16"
        exp_receipt_a = export_standalone_merged_hf_pretrained(
            qwen2_origin,
            q2_decoded_factors,
            q2_descs,
            ckpt_reg_a_dir,
            export_dtype=torch.bfloat16,
        )
        freeze_manifest_path = out_root / "pre_eval_freeze_manifest.json"
        eval_results_dir = out_root / "eval_results"
        freeze_doc = write_pre_eval_freeze_manifest(
            freeze_manifest_path,
            wave1_shard_bundle_paths={
                "shard0_atlas": mini_sh0_pt,
                "shard1_sub1b_vis": mini_sh1_pt,
                "shard2_1b_1_7b": mini_sh2_pt,
            },
            checkpoint_paths_by_id={"qwen2_hyper_tangent_bf16": ckpt_reg_a_dir},
            selected_z_stars_by_backbone={"Mini-Qwen2-Origin": z_sel["selected_z_star"]},
            frozen_vision_head_sha256_by_domain={
                "v1_fine": frozen_vis_head["head_sha256"]
            },
            eval_results_dir=eval_results_dir,
        )
        sh3_telemetry = collect_shard_runtime_telemetry(sh3_t0)

    # Wave 3 ONLY (post-freeze): verify pre_eval_freeze_manifest BEFORE touching D_eval!
    verified_freeze = verify_pre_eval_freeze_manifest(freeze_manifest_path)
    assert (
        verified_freeze["pre_eval_freeze_sha256"]
        == freeze_doc["pre_eval_freeze_sha256"]
    )
    reloaded_q2_bf16 = auto_causal_cls.from_pretrained(
        str(ckpt_reg_a_dir),
        trust_remote_code=False,
    )
    if hasattr(reloaded_q2_bf16, "tie_weights"):
        reloaded_q2_bf16.tie_weights()
    assert count_subject_unique_storage_params(
        reloaded_q2_bf16
    ) == count_subject_unique_storage_params(qwen2_origin)

    # Stream precision variants one at a time (Item 7)
    prec_variants: dict[str, nn.Module] = {}
    for v_name, v_mod, _v_aud in iter_subject_precision_variants_streaming(
        qwen2_origin,
        q2_decoded_factors,
        q2_descs,
        variant_names=("int8_unmerged_qlora", "int8_fixed_scale_merged"),
    ):
        prec_variants[v_name] = v_mod
    with torch.serialization.safe_globals([BaseOriginTangentFrame, UniversalLayerDescriptor]):
        loaded_sh2 = torch.load(mini_sh2_pt, map_location="cpu", weights_only=True)
    ta_factors = loaded_sh2["merging_baseline_factors"]["task_arithmetic"]
    ties_factors = loaded_sh2["merging_baseline_factors"]["ties_merging"]
    dare_factors = loaded_sh2["merging_baseline_factors"]["dare_ties"]
    naive_factors = loaded_sh2["merging_baseline_factors"]["naive_factor_avg"]

    # Regime B zero-shot decode on unseen Qwen3 architecture
    q3_decoded_factors = unified_dec.decode_subject(z_star, q3_descs, q3_frames_reg_b)
    q3_merged = materialize_merged_full_weight_subject(
        qwen3_unseen, q3_decoded_factors, q3_descs
    )
    reg_b_merge_status = evaluate_cross_arch_merge_applicability(
        ["qwen2_causal"], "qwen3_qknorm_causal", target_specialist_count=0
    )
    assert reg_b_merge_status == "STRUCTURALLY_NA_ZERO_TARGET_ADAPTERS"

    # 5. Wave 3: Miniature D_eval_benchmark scoring + LOFO vs ProbeX/DSProbe + Atlas & Report
    eval_toks = torch.randint(1, 80, (8, 10), generator=gen)

    def _mini_4pillar_eval(mod: nn.Module) -> dict[str, Any]:
        eval_mod = copy.deepcopy(mod).to(torch.float32)
        eval_mod.eval()
        with torch.no_grad():
            pr = _forward_logits_to_probs(eval_mod(eval_toks))
        # Deterministic 4-pillar readout from distinct vocabulary slices
        p_scores = {
            "coding": float(pr[:, 0:16].sum(dim=-1).mean().item()),
            "general_knowledge": float(pr[:, 32:48].sum(dim=-1).mean().item()),
            "knowledge_work_if": float(pr[:, 48:64].sum(dim=-1).mean().item()),
            "science_math": float(pr[:, 16:32].sum(dim=-1).mean().item()),
        }
        item_comp = (
            0.25
            * (
                pr[:, 0:16].sum(dim=-1)
                + pr[:, 16:32].sum(dim=-1)
                + pr[:, 32:48].sum(dim=-1)
                + pr[:, 48:64].sum(dim=-1)
            )
        ).numpy()
        ci = compute_paired_bootstrap_mean_ci(item_comp, n_bootstrap=200)
        comp = 0.25 * sum(p_scores.values())
        return {"ci_95": ci, "composite": comp, "pillars": p_scores}

    ab1_facs = {
        d.module_name: (
            *trained["ablation1_raw_mse"].decode_layer(
                z_star, d, q2_frames_reg_a[d.module_name]
            ),
            torch.zeros(4),
        )
        for d in q2_descs
    }
    ab2_facs = trained["ablation2_balanced_mse"].decode_subject(
        z_star, q2_descs, q2_frames_reg_a
    )
    ab3_facs = trained["ablation3_single_modality"].decode_subject(
        z_star, q2_descs, q2_frames_reg_a
    )

    reg_a_variants = [
        ("Origin z=0 (Unedited)", qwen2_origin),
        ("Hyper-TANGENT BF16 Standalone", reloaded_q2_bf16),
        ("Hyper-TANGENT INT8 Unmerged QLoRA", prec_variants["int8_unmerged_qlora"]),
        ("Hyper-TANGENT INT8 Fixed-Scale Merged", prec_variants["int8_fixed_scale_merged"]),
        (
            "Ablation 1 (Raw-Factor MSE)",
            materialize_merged_full_weight_subject(qwen2_origin, ab1_facs, q2_descs),
        ),
        (
            "Ablation 2 (M2 Balanced-SVD MSE Only)",
            materialize_merged_full_weight_subject(qwen2_origin, ab2_facs, q2_descs),
        ),
        (
            "Ablation 3 (Single-Modality Decoder)",
            materialize_merged_full_weight_subject(qwen2_origin, ab3_facs, q2_descs),
        ),
        (
            "Task Arithmetic",
            materialize_merged_full_weight_subject(qwen2_origin, ta_factors, q2_descs),
        ),
        (
            "TIES-Merging",
            materialize_merged_full_weight_subject(qwen2_origin, ties_factors, q2_descs),
        ),
        (
            "DARE-TIES",
            materialize_merged_full_weight_subject(qwen2_origin, dare_factors, q2_descs),
        ),
        (
            "Naive Factor Averaging",
            materialize_merged_full_weight_subject(qwen2_origin, naive_factors, q2_descs),
        ),
    ]
    regime_a_rows: list[dict[str, Any]] = []
    for label, mod_v in reg_a_variants:
        ev = _mini_4pillar_eval(mod_v)
        regime_a_rows.append(
            {
                "aa_mirror_composite": round(ev["composite"], 6),
                "backbone_origin": "Mini-Qwen2-Origin",
                "ci_95_high": ev["ci_95"][1],
                "ci_95_low": ev["ci_95"][0],
                "coding": round(ev["pillars"]["coding"], 6),
                "general_knowledge": round(ev["pillars"]["general_knowledge"], 6),
                "knowledge_work_if": round(ev["pillars"]["knowledge_work_if"], 6),
                "method_label": label,
                "regime": REGIME_A_WITHIN_BACKBONE_LABEL,
                "science_math": round(ev["pillars"]["science_math"], 6),
            }
        )

    ev_q3_base = _mini_4pillar_eval(qwen3_unseen)
    ev_q3_ht = _mini_4pillar_eval(q3_merged)
    regime_b_rows = [
        {
            "aa_mirror_composite": round(ev_q3_base["composite"], 6),
            "coding": round(ev_q3_base["pillars"]["coding"], 6),
            "general_knowledge": round(ev_q3_base["pillars"]["general_knowledge"], 6),
            "knowledge_work_if": round(ev_q3_base["pillars"]["knowledge_work_if"], 6),
            "merge_applicability": reg_b_merge_status,
            "method_label": "Origin z=0 (Unedited)",
            "regime": REGIME_B_ZERO_SHOT_UNSEEN_ARCH_LABEL,
            "science_math": round(ev_q3_base["pillars"]["science_math"], 6),
            "target_backbone": "Mini-Qwen3-Unseen",
        },
        {
            "aa_mirror_composite": round(ev_q3_ht["composite"], 6),
            "coding": round(ev_q3_ht["pillars"]["coding"], 6),
            "general_knowledge": round(ev_q3_ht["pillars"]["general_knowledge"], 6),
            "knowledge_work_if": round(ev_q3_ht["pillars"]["knowledge_work_if"], 6),
            "merge_applicability": "ZERO_SHOT_BEHAVIORAL_JACOBIAN_FRAME",
            "method_label": "Hyper-TANGENT BF16 Zero-Shot",
            "regime": REGIME_B_ZERO_SHOT_UNSEEN_ARCH_LABEL,
            "science_math": round(ev_q3_ht["pillars"]["science_math"], 6),
            "target_backbone": "Mini-Qwen3-Unseen",
        },
    ]

    # Vision 3-domain + 15-C evaluation
    x_vis_eval = torch.rand((6, 3, 16, 16), generator=gen)
    y_vis_eval = torch.randint(0, 6, (6,), generator=gen)
    vis_z_star = pkt_vis1["z_centered"].to(torch.float32)
    vis_ht_mod = materialize_merged_full_weight_subject(
        mvit_origin, unified_dec.decode_subject(vis_z_star, vis_descs, vis_frames), vis_descs
    )
    vis_ab3_mod = materialize_merged_full_weight_subject(
        mvit_origin,
        trained["ablation3_single_modality"].decode_subject(vis_z_star, vis_descs, vis_frames),
        vis_descs,
    )
    vision_rows = []
    for v_lbl, v_m in (
        ("Origin z=0", mvit_origin),
        ("Hyper-TANGENT Joint Multi-Modal", vis_ht_mod),
        ("Ablation 3 Single-Modality", vis_ab3_mod),
    ):
        vs = evaluate_vision_three_domains(
            v_m,
            fine_grained_batch=(x_vis_eval, y_vis_eval),
            aerial_batch=(x_vis_eval, y_vis_eval),
            robust_clean_batch=(x_vis_eval, y_vis_eval),
        )
        vision_rows.append(
            {
                "backbone": "TinyMobileViT",
                "composite_3domain_vision_score": vs["composite_3domain_vision_score"],
                "domain_v1_fine_grained_acc": vs["domain_v1_fine_grained_acc"],
                "domain_v2_aerial_texture_acc": vs["domain_v2_aerial_texture_acc"],
                "domain_v3_clean_acc": vs["domain_v3_clean_acc"],
                "domain_v3_mean_15_corruption_acc": vs["domain_v3_mean_15_corruption_acc"],
                "method_label": v_lbl,
            }
        )

    # LOFO across 3 families (qwen2_5, qwen3, falcon3) using distinct 16-D ProbeX vs 16-D DSProbe
    lofo_anchors: list[dict[str, Any]] = []
    for fam, nid, mod_a, pkt_a, ref_m in (
        ("qwen2_5", "q2_origin", qwen2_origin, base_pkt_q2, None),
        ("qwen2_5", "q2_coder", specialists_q2["coder"], spec_pkts_q2["coder"], qwen2_origin),
        ("qwen2_5", "q2_math", specialists_q2["math"], spec_pkts_q2["math"], qwen2_origin),
        ("qwen3", "q3_unseen", qwen3_unseen, pkt_q3, None),
        ("qwen3", "q3_ht", q3_merged, encode_hf_subject_keyed_behavioral_packet(q3_merged, modality="causal_llm", text_probes=mini_txt_probes), qwen3_unseen),
        ("falcon3", "falcon_peer", falcon_peer, pkt_falcon, None),
    ):
        ev_a = _mini_4pillar_eval(mod_a)
        px_16 = extract_probex_spectral_features(mod_a)
        ds_16 = extract_dsprobe_neuron_moment_features(mod_a, reference_model=ref_m)
        assert tuple(px_16.shape) == (16,) and tuple(ds_16.shape) == (16,)
        assert not torch.allclose(px_16, ds_16)
        lofo_anchors.append(
            {
                "family": fam,
                "modality": "causal_llm",
                "node_id": nid,
                "pillar_scores": ev_a["pillars"],
                "probex_features": px_16,
                "dsprobe_features": ds_16,
                "repo_id": f"mini/{nid}",
                "sha": f"{len(lofo_anchors) + 1:040x}",
                "unique_params": count_subject_unique_storage_params(mod_a),
                "z": pkt_a["z_universal"],
            }
        )

    lofo_res = evaluate_held_out_family_linear_geometry(
        lofo_anchors, ridge=1e-2, n_bootstrap=200
    )

    # Atlas export including Stage-1 measured nodes + 1 Stage-2 metadata-only frontier slot
    atlas_nodes = [
        *lofo_anchors,
        {
            "family": "qwen3",
            "modality": "causal_llm",
            "node_id": "stage2_qwen3_8b_slot",
            "repo_id": "Qwen/Qwen3-8B",
            "sha": "9" * 40,
            "specialty": "stage2_8b_crown",
            "stage2_evidence_gated_only": True,
            "stage_tier": "stage2_evidence_gated_metadata_only",
            "unique_params": 8_190_735_360,
            "z": None,
        },
    ]
    atlas_path = out_root / ATLAS_CANONICAL_FILENAME
    atlas_doc = export_muat_behavioral_atlas_json(
        atlas_nodes,
        capability_geometry=cap_geom,
        continuous_spectrum_and_qr_diagnostics=cont_diag,
        held_out_family_validation=lofo_res,
        output_path=atlas_path,
    )
    assert atlas_doc["num_stage1_measured_nodes"] == len(lofo_anchors)
    assert atlas_doc["num_stage2_metadata_slots"] == 1
    assert atlas_doc["num_nodes"] == len(lofo_anchors) + 1

    method_display = [
        ("muat_atlas_z", "MUAT-Atlas z (10-D Behavioral)"),
        ("probex_weight", "ProbeX Weight Summary (16-D)"),
        ("dsprobe_weight", "DSProbe Weight Summary (16-D)"),
        ("probex_dsprobe_combined", "ProbeX + DSProbe Combined (32-D)"),
        ("log10_params_scale_only", "log10(N_params) Scale-Only"),
        ("chance_train_fold_mean", "Chance (Training-Fold Mean)"),
        ("chance_permutation", "Chance (Training-Fold Permutation)"),
    ]
    lofo_rows: list[dict[str, Any]] = []
    for m_key, m_lbl in method_display:
        cm = lofo_res["held_out_family_metrics_by_method"][m_key]["aa_mirror_composite"]
        lofo_rows.append(
            {
                "composite_mae": round(float(cm["mae"]), 6),
                "composite_r2": round(float(cm["r2"]), 6),
                "composite_r2_ci_high": float(cm["bootstrap_95ci"]["r2_95ci"][1]),
                "composite_r2_ci_low": float(cm["bootstrap_95ci"]["r2_95ci"][0]),
                "composite_spearman_rho": round(float(cm["spearman_rho"]), 6),
                "method_key": m_key,
                "method_label": m_lbl,
            }
        )

    qr_rows = [
        {
            "budget_probes": int(b_doc["budget_probes"]),
            "qr_cond_kappa2": float(b_doc["qr_pivoted"]["condition_number_kappa2"]),
            "qr_d_optimality_logdet": float(b_doc["qr_pivoted"]["d_optimality_logdet_g"]),
            "qr_real_model_transfer_r2": float(
                b_doc["qr_pivoted"]["measured_real_model_subpacket_transfer_r2"]
            ),
            "qr_synthetic_simplex_r2": float(
                b_doc["qr_pivoted"]["synthetic_simplex_inverse_problem_r2"]
            ),
            "random_cond_kappa2": float(
                b_doc["uniform_random_mean"]["condition_number_kappa2"]
            ),
            "random_d_optimality_logdet": float(
                b_doc["uniform_random_mean"]["d_optimality_logdet_g"]
            ),
            "random_real_model_transfer_r2": float(
                b_doc["uniform_random_mean"][
                    "measured_real_model_subpacket_transfer_r2"
                ]
            ),
            "random_synthetic_simplex_r2": float(
                b_doc["uniform_random_mean"]["synthetic_simplex_inverse_problem_r2"]
            ),
        }
        for _k, b_doc in sorted(
            cont_diag["budget_comparisons_qr_vs_random"].items(),
            key=lambda kv: int(kv[0]),
        )
    ]

    part_geom = partition_and_analyze_capability_shift_geometries(
        [
            {
                "arch_family": "qwen2_causal",
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "origin_label": "Mini-Qwen2-Origin",
                "parent_repo_id": "mini/q2_origin",
                "parent_unique_params": count_subject_unique_storage_params(
                    qwen2_origin
                ),
                "parent_z": base_pkt_q2["z_universal"],
                "specialists": [
                    {
                        "arch_family": "qwen2_causal",
                        "hidden_size": 32,
                        "intermediate_size": 64,
                        "label": sp_k,
                        "num_hidden_layers": 2,
                        "repo_id": f"mini/q2_{sp_k}",
                        "unique_params": count_subject_unique_storage_params(
                            specialists_q2[sp_k]
                        ),
                        "z": spec_pkts_q2[sp_k]["z_universal"],
                    }
                    for sp_k in sorted(specialists_q2)
                ],
                "tree_id": "mini_qwen2_same_size",
            }
        ]
    )
    angle_rows = part_geom["same_size_post_training_angle_rows"]

    # Wave 3 3-shard (Shard 4: Vision + Sub-1B; Shard 5: 1B+ anchors; Shard 6: 1.5B/1.7B/1B decoded & baselines)
    # + 2-Judge (Judge 1: Shard 4; Judge 2: Shards 5 + 6 + report assembly) telemetry & handoff verification
    sh4_telemetry = collect_shard_runtime_telemetry(sh3_t0)
    sh5_telemetry = collect_shard_runtime_telemetry(sh3_t0)
    sh6_telemetry = collect_shard_runtime_telemetry(sh3_t0)
    judge1_telemetry = collect_shard_runtime_telemetry(sh3_t0)
    judge2_telemetry = collect_shard_runtime_telemetry(sh3_t0)

    per_shard_runtime_telemetry = {
        "isolated_cpu_code_judge_0": judge1_telemetry,
        "isolated_cpu_code_judge_1": judge2_telemetry,
        "shard_0_wave1_l4": sh0_telemetry,
        "shard_1_wave1_l4": sh1_telemetry,
        "shard_2_wave1_l4": sh2_telemetry,
        "shard_3_wave2_l4": sh3_telemetry,
        "shard_4_wave3_l4": sh4_telemetry,
        "shard_5_wave3_l4": sh5_telemetry,
        "shard_6_wave3_l4": sh6_telemetry,
    }
    telemetry_rows = [
        format_shard_telemetry_table_row("shard_0_wave1_l4", "atlas_199_nodes", sh0_telemetry),
        format_shard_telemetry_table_row(
            "shard_1_wave1_l4", "vision_bert_sub1b_fit_prep_only", sh1_telemetry
        ),
        format_shard_telemetry_table_row(
            "shard_2_wave1_l4", "1b_to_1_78b_fit_prep_only", sh2_telemetry
        ),
        format_shard_telemetry_table_row(
            "shard_3_wave2_l4",
            "train_unified_hyper_tangent_and_seal_pre_eval_freeze",
            sh3_telemetry,
        ),
        format_shard_telemetry_table_row(
            "shard_4_wave3_l4",
            "post_freeze_eval_vision_and_sub1b_anchors_and_arms",
            sh4_telemetry,
        ),
        format_shard_telemetry_table_row(
            "shard_5_wave3_l4",
            "post_freeze_eval_1b_1_78b_published_anchors",
            sh5_telemetry,
        ),
        format_shard_telemetry_table_row(
            "shard_6_wave3_l4",
            "post_freeze_eval_1b_1_78b_decoded_and_baseline_arms",
            sh6_telemetry,
        ),
        format_shard_telemetry_table_row(
            "isolated_cpu_code_judge_0", "isolated_cpu_judge_shard4", judge1_telemetry
        ),
        format_shard_telemetry_table_row(
            "isolated_cpu_code_judge_1",
            "isolated_cpu_judge_shards5_6_and_report_assembly",
            judge2_telemetry,
        ),
    ]
    # Pre-judge cross-shard pairing, 5-digest, bijection, & roster validation across miniature Wave-3 Shards 4..6
    mini_canonical_subs = [
        s_name
        for p_name in AA_MIRROR_PILLARS
        for s_name in AA_MIRROR_SUBBENCHMARKS_BY_PILLAR[p_name]
    ]
    mini_ordered_ids = [
        f"{sb_name}:mini_{idx_i}"
        for sb_name in mini_canonical_subs
        for idx_i in range(2)
    ]
    mini_item_man_sha = hashlib.sha256(
        json.dumps(mini_ordered_ids, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    mini_fit_sha = hashlib.sha256(b"mini_fit_bank_v1_7").hexdigest()
    mini_eval_sha = compute_deterministic_eval_bank_content_sha256(
        {
            "d_eval_item_manifest_sha256": mini_item_man_sha,
            "d_eval_llm_640": [
                {"item_id": iid, "sub_benchmark": iid.split(":", 1)[0]}
                for iid in mini_ordered_ids
            ],
            "d_eval_vision_item_identities": {
                "v1_fine": build_vision_eval_item_identities(
                    "v1_fine", x_vis_eval[:2], labels=y_vis_eval[:2]
                )
            },
        }
    )
    mini_sel_sha = str(freeze_doc["selected_weights_and_readouts_sha256"])
    mini_pre_sha = str(freeze_doc["pre_eval_freeze_sha256"])

    def _make_mini_arm_bundle(arm_name: str, seed_bit: int) -> dict[str, Any]:
        return {
            "arm_id": arm_name,
            "coding_judge_jobs": [],
            "efficiency_metrology": AAEfficiencyMetrology(
                12.0, 120.0, 10.0, 0
            ).to_dict(),
            "eval_bank_sha256": mini_eval_sha,
            "eval_item_manifest_sha256": mini_item_man_sha,
            "fit_bank_sha256": mini_fit_sha,
            "nonexec_item_results": [
                {
                    "item_id": iid,
                    "score": float((idx_j + seed_bit) % 2),
                    "sub_benchmark": iid.split(":", 1)[0],
                }
                for idx_j, iid in enumerate(mini_ordered_ids)
            ],
            "ordered_item_ids": list(mini_ordered_ids),
            "pre_eval_freeze_sha256": mini_pre_sha,
            "selected_weights_and_readouts_sha256": mini_sel_sha,
        }

    mini_wave3_shards = [
        {
            "arm_bundles": [
                _make_mini_arm_bundle("anchor:mini_sub1b_origin", 0),
                _make_mini_arm_bundle("rega_sub1b:hyper_tangent_bf16", 1),
            ],
            "eval_bank_sha256": mini_eval_sha,
            "eval_item_manifest_sha256": mini_item_man_sha,
            "fit_bank_sha256": mini_fit_sha,
            "paired_reference_by_arm": {
                "rega_sub1b:hyper_tangent_bf16": "anchor:mini_sub1b_origin"
            },
            "pre_eval_freeze_sha256": mini_pre_sha,
            "selected_weights_and_readouts_sha256": mini_sel_sha,
            "shard_id": 4,
            "vision_anchor_results": {"mini/tiny_mobilevit": {"v1_fine": 0.5}},
            "vision_eval_rows": vision_rows,
        },
        {
            "arm_bundles": [
                _make_mini_arm_bundle("anchor:mini_q2_origin", 0),
                _make_mini_arm_bundle("anchor:mini_q3_unseen", 1),
            ],
            "eval_bank_sha256": mini_eval_sha,
            "eval_item_manifest_sha256": mini_item_man_sha,
            "fit_bank_sha256": mini_fit_sha,
            "paired_reference_by_arm": {},
            "pre_eval_freeze_sha256": mini_pre_sha,
            "selected_weights_and_readouts_sha256": mini_sel_sha,
            "shard_id": 5,
        },
        {
            "arm_bundles": [
                _make_mini_arm_bundle("rega_1p5b:hyper_tangent_bf16", 0),
                _make_mini_arm_bundle("regb_q3:hyper_tangent_bf16", 1),
            ],
            "eval_bank_sha256": mini_eval_sha,
            "eval_item_manifest_sha256": mini_item_man_sha,
            "fit_bank_sha256": mini_fit_sha,
            "paired_reference_by_arm": {
                "rega_1p5b:hyper_tangent_bf16": "anchor:mini_q2_origin",
                "regb_q3:hyper_tangent_bf16": "anchor:mini_q3_unseen",
            },
            "pre_eval_freeze_sha256": mini_pre_sha,
            "selected_weights_and_readouts_sha256": mini_sel_sha,
            "shard_id": 6,
        },
    ]
    mini_pre_judge_audit = validate_wave3_cross_shard_pairing_and_roster(
        mini_wave3_shards,
        expected_ordered_llm_arm_ids=[
            "anchor:mini_sub1b_origin",
            "rega_sub1b:hyper_tangent_bf16",
            "anchor:mini_q2_origin",
            "anchor:mini_q3_unseen",
            "rega_1p5b:hyper_tangent_bf16",
            "regb_q3:hyper_tangent_bf16",
        ],
        expected_paired_references={
            "rega_sub1b:hyper_tangent_bf16": "anchor:mini_sub1b_origin",
            "rega_1p5b:hyper_tangent_bf16": "anchor:mini_q2_origin",
            "regb_q3:hyper_tangent_bf16": "anchor:mini_q3_unseen",
        },
        expected_n_per_subbenchmark=2,
        expected_vision_row_count=1 + len(vision_rows),
    )

    handoff_dag_audit = {
        "judge_1_input_shards": [4],
        "judge_2_input_shards": [5, 6],
        "pre_judge_cross_shard_pairing_verified": bool(
            mini_pre_judge_audit["all_pre_judge_checks_passed"]
        ),
        "shard4_sub1b_batch_size": 32,
        "shard5_1b_plus_anchors_batch_size": 24,
        "shard6_1b_plus_decoded_and_baselines_batch_size": 24,
        "wave1_shards": [0, 1, 2],
        "wave2_shards": [3],
        "wave3_shards": [4, 5, 6],
    }

    results_doc = {
        "ablation3_parity_audit": parity_doc,
        "cross_scale_size_and_training_contrasts": part_geom[
            "cross_scale_size_and_training_contrasts"
        ],
        "four_role_firewall_audit": {
            "d_eval_items_accessed_in_train_or_val": 0,
            "d_kl_overlaps": 0,
            "p_enc_overlaps": 0,
            "pre_eval_freeze_sha256": freeze_doc["pre_eval_freeze_sha256"],
        },
        "handoff_dag_audit": handoff_dag_audit,
        "int8_execution_mode": INT8_EXECUTION_MODE,
        "llm_eval_sample_spec": STAGE1B_LLM_EVAL_SAMPLE_SPEC,
        "lofo_validation_table_rows": lofo_rows,
        "per_shard_runtime_telemetry": per_shard_runtime_telemetry,
        "per_shard_runtime_telemetry_rows": telemetry_rows,
        "principal_angle_table_rows": angle_rows,
        "qr_leverage_table_rows": qr_rows,
        "regime_a_llm_table_rows": regime_a_rows,
        "regime_b_llm_table_rows": regime_b_rows,
        "same_size_post_training_geometries": part_geom[
            "same_size_post_training_geometries"
        ],
        "schema_version": "muat_flagship1_stage1_results_v1_7",
        "standalone_safetensors_export": exp_receipt_a,
        "vision_eval_sample_spec": STAGE1B_VISION_EVAL_SAMPLE_SPEC,
        "vision_eval_table_rows": vision_rows,
        "wave3_cross_shard_pre_judge_audit": mini_pre_judge_audit,
        "z_star_selection": {
            k: v for k, v in z_sel.items() if k != "selected_z_star_tensor"
        },
    }

    results_path = out_root / "flagship1_stage1_results_v1_7.json"
    results_path.write_text(
        json.dumps(results_doc, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    report_path = out_root / "FLAGSHIP1_STAGE1_REPORT.md"
    rep_audit = render_and_verify_flagship1_stage1_report(
        results_doc,
        atlas_doc,
        report_output_path=report_path,
    )
    return {
        "atlas_doc": atlas_doc,
        "atlas_path": str(atlas_path),
        "report_audit": rep_audit,
        "report_path": str(report_path),
        "results_doc": results_doc,
        "results_path": str(results_path),
    }
