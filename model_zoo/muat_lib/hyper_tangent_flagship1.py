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

import copy
import ctypes
import fractions
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors_file
from safetensors.torch import save_file as save_safetensors_file
from scipy.stats import spearmanr
from torch import nn

from .full_ckpt_quant_transfer import (
    UnmergedQuantizedAdapterConv2d,
    UnmergedQuantizedAdapterLinear,
    quantize_full_module_with_audit,
    quantize_weight_tensor_with_exact_audit,
)
from .m1_sensing import dsprobe_displacement_view, probex_right_probe_view
from .m2_tokenization_gauge import canonical_balanced_lora_factors
from .m5_compilation_engine import solve_dual_gram_ridge_head
from .m7_cross_tree_bridge import fit_ridge_cross_arch_bridge
from .m8_scaling_metrology import forward_kl_nats, full_total_variation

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

AA_MIRROR_PILLARS: tuple[str, ...] = (
    "coding",
    "science_math",
    "general_knowledge",
    "knowledge_work_if",
)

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
            for idx in range(len(parts)):
                valid_suffixes.add(".".join(parts[idx:]))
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


def extract_base_origin_tangent_frame(
    module_name: str,
    w0: torch.Tensor,
    basis_k: int = 16,
    input_cov_sqrt: torch.Tensor | None = None,
) -> BaseOriginTangentFrame:
    """Compute frozen orthonormal tangent frame (U_0, V_0) strictly from unedited W_0.

    Uses exact FP64 SVD for min(d_out, d_in) <= 512 and randomized subspace SVD +
    FP64 QR re-orthonormalization for large (e.g. 4B/7B/8B 14336 x 4096) matrices.
    """
    mat_2d, orig_shape, is_conv1x1 = reshape_weight_to_2d_isometric(w0.detach())
    d_out, d_in = int(mat_2d.shape[0]), int(mat_2d.shape[1])
    k_eff = min(int(basis_k), d_out, d_in)
    if k_eff <= 0:
        raise ValueError(f"Invalid dimensions for tangent frame: {orig_shape}")

    work64 = mat_2d.to(torch.float64)
    if input_cov_sqrt is not None:
        cov64 = input_cov_sqrt.to(device=work64.device, dtype=torch.float64)
        work64 = work64 @ cov64

    if min(d_out, d_in) <= 512:
        u_full, s_vals, vh_full = torch.linalg.svd(work64, full_matrices=False)
        u_k = u_full[:, :k_eff]
        v_k = vh_full[:k_eff, :].transpose(0, 1)
        s_k = s_vals[:k_eff]
    else:
        q_sub = min(k_eff + 8, d_out, d_in)
        torch.manual_seed(20260411)
        u_sub, s_sub, v_sub = torch.svd_lowrank(work64, q=q_sub, niter=2)
        u_q, _ = torch.linalg.qr(u_sub[:, :k_eff], mode="reduced")
        v_q, _ = torch.linalg.qr(v_sub[:, :k_eff], mode="reduced")
        u_k = u_q[:, :k_eff]
        v_k = v_q[:, :k_eff]
        s_k = s_sub[:k_eff]

    if input_cov_sqrt is not None:
        v_k, _ = torch.linalg.qr(v_k, mode="reduced")

    u_k, v_k = _deterministic_column_sign_anchor(u_k, v_k)
    out_dtype = (
        w0.dtype
        if w0.dtype in (torch.float32, torch.float64)
        else torch.float32
    )
    return BaseOriginTangentFrame(
        module_name=module_name,
        u0=u_k.to(out_dtype).contiguous(),
        v0=v_k.to(out_dtype).contiguous(),
        base_singular_values=s_k.to(out_dtype).contiguous(),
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


def classify_module_matrix_role(module_name: str) -> str | None:
    """Map heterogeneous Vision Conv/ViT, BERT, and LLM module paths to shared roles."""
    low = module_name.lower()
    leaf = low.split(".")[-1]
    if any(
        skip in low
        for skip in (
            "classifier",
            "lm_head",
            "head",
            "embed",
            "stem",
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
    if leaf in ("up_proj", "pwconv1", "fc1", "wi", "expand_1x1", "w3"):
        return "ffn_up_or_pw1"
    if "intermediate.dense" in low:
        return "ffn_up_or_pw1"
    if leaf in ("down_proj", "pwconv2", "fc2", "wo", "reduce_1x1", "w2"):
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
) -> dict[str, BaseOriginTangentFrame]:
    """Extract frozen base-origin orthonormal frames across all adapted modules of W_0."""
    mod_map = dict(base_model.named_modules())
    frames: dict[str, BaseOriginTangentFrame] = {}
    for desc in descriptors:
        sub = mod_map[desc.module_name]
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
        )
    return frames


def extract_full_weight_specialist_balanced_targets(
    specialist_model_or_state: nn.Module | Mapping[str, torch.Tensor],
    base_model_or_state: nn.Module | Mapping[str, torch.Tensor],
    descriptors: Sequence[UniversalLayerDescriptor],
    *,
    rank: int = 8,
) -> dict[str, dict[str, torch.Tensor]]:
    """Extract canonical M2 balanced-SVD targets from full-weight specialist shifts W_full - W_0."""
    spec_sd = (
        dict(specialist_model_or_state.state_dict())
        if isinstance(specialist_model_or_state, nn.Module)
        else dict(specialist_model_or_state)
    )
    base_sd = (
        dict(base_model_or_state.state_dict())
        if isinstance(base_model_or_state, nn.Module)
        else dict(base_model_or_state)
    )
    out: dict[str, dict[str, torch.Tensor]] = {}
    for desc in descriptors:
        w_key = f"{desc.module_name}.weight"
        if w_key not in spec_sd or w_key not in base_sd:
            raise KeyError(f"Missing weight key '{w_key}' in specialist/base state dict")
        w_spec_2d, orig_shape, _ = reshape_weight_to_2d_isometric(spec_sd[w_key].detach())
        w_base_2d, base_shape, _ = reshape_weight_to_2d_isometric(base_sd[w_key].detach())
        if orig_shape != base_shape:
            raise ValueError(
                f"Shape mismatch on '{w_key}': specialist {orig_shape} vs base {base_shape}"
            )
        delta_2d = w_spec_2d.to(torch.float64) - w_base_2d.to(torch.float64)
        b_bal, a_bal, s_vals = canonical_balanced_lora_factors(delta_2d, rank=rank)
        out[desc.module_name] = {
            "b_bal": b_bal.to(w_base_2d.dtype),
            "a_bal": a_bal.to(w_base_2d.dtype),
            "singular_values": s_vals.to(w_base_2d.dtype),
            "delta_2d": delta_2d.to(w_base_2d.dtype),
        }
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


def forward_subject_with_decoded_factors(
    base_model: nn.Module,
    decoded_factors: Mapping[str, tuple[torch.Tensor, torch.Tensor, Any]],
    descriptors: Sequence[UniversalLayerDescriptor],
    inputs: torch.Tensor,
    **forward_kwargs: Any,
) -> torch.Tensor:
    """Differentiable forward pass through `W_0 + B_bal(z) @ A_bal(z)` via forward hooks."""
    desc_by_name = {d.module_name: d for d in descriptors}
    mod_map = dict(base_model.named_modules())
    handles = []
    try:
        for name, factor_tuple in decoded_factors.items():
            b_bal, a_bal = factor_tuple[0], factor_tuple[1]
            desc = desc_by_name[name]
            sub = mod_map[name]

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
        return base_model(inputs, **forward_kwargs)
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
    mod_map = dict(merged.named_modules())
    valid_names = {d.module_name for d in descriptors}
    with torch.no_grad():
        for name, factor_tuple in decoded_factors.items():
            if name not in valid_names:
                raise KeyError(f"Unknown adapted module '{name}'")
            b_bal, a_bal = factor_tuple[0], factor_tuple[1]
            sub = mod_map[name]
            delta_2d = b_bal.to(torch.float64) @ a_bal.to(torch.float64)
            delta_shaped = restore_weight_from_2d_isometric(
                delta_2d.to(sub.weight.dtype),
                tuple(int(s) for s in sub.weight.shape),
            )
            sub.weight.add_(delta_shaped.to(sub.weight.device))
        if export_dtype is not None:
            merged = merged.to(dtype=export_dtype)
    return merged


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
    so tied embeddings / `lm_head` serialize cleanly just like native `transformers` / `vLLM`.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    merged = materialize_merged_full_weight_subject(
        base_model,
        decoded_factors,
        descriptors,
        export_dtype=export_dtype,
    )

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

    st_meta = {
        "exporter": "muat_hyper_tangent_flagship1",
        "peft_dependency": "none",
        "tied_aliases_json": json.dumps(tied_aliases, sort_keys=True),
        **(dict(metadata) if metadata is not None else {}),
    }
    safetensors_path = out_path / "model.safetensors"
    save_safetensors_file(state_to_save, str(safetensors_path), metadata=st_meta)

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
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "export_dtype": str(export_dtype),
        "safetensors_bytes": int(safetensors_path.stat().st_size),
        "safetensors_path": str(safetensors_path),
        "safetensors_sha256": hashlib.sha256(safetensors_path.read_bytes()).hexdigest(),
        "saved_tensor_count": len(state_to_save),
        "tied_aliases": tied_aliases,
        "unique_storage_params": count_subject_unique_storage_params(merged),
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


def load_subject_int8_quantized(
    base_model: nn.Module,
) -> tuple[nn.Module, dict[str, Any]]:
    """Quantize a full subject model to INT8 per-channel symmetric (Lane C audited)."""
    q_mod, q_aud = quantize_full_module_with_audit(
        base_model,
        "INT8_per_channel_sym",
        forward_dtype="FP32_dequant",
        hard_unique_param_ceiling=STAGE1_ACTIVE_UNIQUE_PARAM_CEILING,
    )
    q_aud = {
        **q_aud,
        "byte_compression_ratio": q_aud["byte_compression_ratio_vs_fp32"],
    }
    return q_mod, q_aud


def deploy_subject_precision_variants(
    base_model: nn.Module,
    decoded_factors: Mapping[str, tuple[torch.Tensor, torch.Tensor, Any]],
    descriptors: Sequence[UniversalLayerDescriptor],
) -> dict[str, nn.Module]:
    """Construct BF16, INT8 Unmerged QLoRA-Stable, and INT8 Fixed-Scale Merged variants."""
    # 1. BF16->FP32 cast-simulated merged full-weight checkpoint (CPU/GPU universal)
    bf16_merged = materialize_merged_full_weight_subject(
        base_model,
        decoded_factors,
        descriptors,
    )
    with torch.no_grad():
        for p in bf16_merged.parameters():
            p.copy_(p.to(torch.bfloat16).to(p.dtype))

    # 2. INT8 Unmerged QLoRA-Stable: Q_{INT8}(W_0) + B_{16} A_{16}
    q_int8_base, _ = quantize_full_module_with_audit(
        base_model,
        "INT8_per_channel_sym",
        forward_dtype="FP32_dequant",
        hard_unique_param_ceiling=STAGE1_ACTIVE_UNIQUE_PARAM_CEILING,
    )
    qlora_unmerged = copy.deepcopy(q_int8_base)
    desc_by_name = {d.module_name: d for d in descriptors}

    for name, factor_tuple in decoded_factors.items():
        b_16 = factor_tuple[0].detach().to(torch.float16)
        a_16 = factor_tuple[1].detach().to(torch.float16)
        delta_16 = (b_16.to(torch.float32) @ a_16.to(torch.float32)).to(torch.float16)
        desc = desc_by_name[name]
        parts = name.split(".")
        parent: nn.Module = qlora_unmerged
        for part in parts[:-1]:
            parent = getattr(parent, part)
        leaf_mod = getattr(parent, parts[-1])
        if desc.is_conv1x1 and isinstance(leaf_mod, nn.Conv2d):
            d_conv = delta_16.reshape(
                leaf_mod.out_channels, leaf_mod.in_channels, 1, 1
            )
            setattr(
                parent,
                parts[-1],
                UnmergedQuantizedAdapterConv2d(leaf_mod, d_conv),
            )
        elif isinstance(leaf_mod, nn.Linear):
            setattr(
                parent,
                parts[-1],
                UnmergedQuantizedAdapterLinear(leaf_mod, delta_16),
            )

    # 3. INT8 Fixed-Scale Merged: Q_{INT8,fixed}(W_0 + B_{16} A_{16})
    fixed_merged = copy.deepcopy(base_model)
    base_mods = dict(base_model.named_modules())
    fixed_mods = dict(fixed_merged.named_modules())
    with torch.no_grad():
        for name, sub in fixed_mods.items():
            if not isinstance(sub, (nn.Linear, nn.Conv2d, nn.Embedding)):
                continue
            if sub.weight.ndim < 2:
                continue
            w0_rec = quantize_weight_tensor_with_exact_audit(
                base_mods[name].weight.detach(),
                "INT8_per_channel_sym",
            )
            if name in decoded_factors:
                b_16 = decoded_factors[name][0].detach().to(torch.float16)
                a_16 = decoded_factors[name][1].detach().to(torch.float16)
                d_2d = b_16.to(torch.float32) @ a_16.to(torch.float32)
                d_shaped = restore_weight_from_2d_isometric(
                    d_2d, tuple(int(s) for s in sub.weight.shape)
                )
                merged_w = base_mods[name].weight.detach().to(torch.float32) + d_shaped
            else:
                merged_w = base_mods[name].weight.detach().to(torch.float32)
            merged_rec = quantize_weight_tensor_with_exact_audit(
                merged_w,
                "INT8_per_channel_sym",
                fixed_scales=w0_rec.scales_fp16,
            )
            sub.weight.copy_(merged_rec.dequantized_fp32.to(sub.weight.dtype))

    return {
        "bf16_merged": bf16_merged,
        "int8_unmerged_qlora": qlora_unmerged,
        "int8_fixed_scale_merged": fixed_merged,
    }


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


def merge_task_arithmetic(
    task_vectors: Sequence[torch.Tensor],
    *,
    weights: Sequence[float] | None = None,
    scaling_lambda: float = 1.0,
) -> torch.Tensor:
    """Task Arithmetic (Ilharco et al., 2023): `lambda * sum_i w_i Delta W_i`."""
    if not task_vectors:
        raise ValueError("task_vectors must be non-empty")
    n = len(task_vectors)
    w_list = [1.0 / n] * n if weights is None else [float(w) for w in weights]
    acc = sum(
        w * tv.to(torch.float64) for w, tv in zip(w_list, task_vectors, strict=True)
    )
    return (float(scaling_lambda) * acc).to(task_vectors[0].dtype)


def merge_ties(
    task_vectors: Sequence[torch.Tensor],
    *,
    density: float = 0.5,
    scaling_lambda: float = 1.0,
) -> torch.Tensor:
    """TIES-Merging (Yadav et al., 2023): Trim top-k%, Elect sign, Disjoint Merge."""
    if not task_vectors:
        raise ValueError("task_vectors must be non-empty")
    if not (0.0 < density <= 1.0):
        raise ValueError(f"density must be in (0, 1], got {density}")
    orig_shape = task_vectors[0].shape
    orig_dtype = task_vectors[0].dtype
    stacked = torch.stack([tv.to(torch.float64).reshape(-1) for tv in task_vectors], dim=0)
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
    task_vectors: Sequence[torch.Tensor],
    *,
    drop_rate: float = 0.5,
    density: float = 0.5,
    scaling_lambda: float = 1.0,
    seed: int = 20260411,
) -> torch.Tensor:
    """DARE-TIES (Yu et al., 2024): Drop And REscale `1/(1-p)` + TIES sign election."""
    if not (0.0 <= drop_rate < 1.0):
        raise ValueError(f"drop_rate must be in [0, 1), got {drop_rate}")
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    keep_prob = 1.0 - float(drop_rate)
    rescaled: list[torch.Tensor] = []
    for tv in task_vectors:
        mask = (
            torch.rand(tv.shape, generator=gen, dtype=torch.float64) < keep_prob
        ).to(device=tv.device, dtype=torch.float64)
        rescaled.append((tv.to(torch.float64) * mask / keep_prob).to(tv.dtype))
    return merge_ties(rescaled, density=density, scaling_lambda=scaling_lambda)


# ==============================================================================
# Co-Headline 1: `MUAT-Atlas` Encoder (`Phi`) & Open-Model Interpretability
# ==============================================================================


def _extract_subject_output_probs(
    subject_model: nn.Module,
    probe_inputs: torch.Tensor,
) -> torch.Tensor:
    """Run full subject model end-to-end and extract normalized probability vectors."""
    subject_model.eval()
    x_in = probe_inputs
    if x_in.is_floating_point():
        first_p = next(subject_model.parameters(), None)
        if first_p is not None and first_p.is_floating_point():
            x_in = x_in.to(dtype=first_p.dtype, device=first_p.device)
    with torch.no_grad():
        out = subject_model(x_in)
        if hasattr(out, "logits"):
            logits = out.logits
        elif isinstance(out, Mapping) and "logits" in out:
            logits = out["logits"]
        else:
            logits = out
        if logits.ndim == 3:
            # Causal LLM / sequence output: use final token + mean token distribution
            logits = 0.5 * (logits[:, -1, :] + logits.mean(dim=1))
        return torch.softmax(logits.to(torch.float64), dim=-1)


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
        rho = float(rho_res.statistic) if not math.isnan(float(rho_res.statistic)) else 0.0
    else:
        rho = 0.0
    return {"mae": mae, "r2": r2, "spearman_rho": rho}


def evaluate_held_out_family_linear_geometry(
    records: Sequence[Mapping[str, Any]],
    *,
    ridge: float = 1e-2,
) -> dict[str, Any]:
    """Leave-one-family-out linear ridge validation of `MUAT-Atlas` `z = Phi(M)`.

    Predicts all 4 AA-Mirror pillars + composite AA-Mirror score across held-out
    architecture families, comparing `MUAT-Atlas (z)` head-to-head against
    `ProbeX`, `DSProbe`, and `log10(N_params)` scale-only baselines.
    """
    families = sorted({str(r["family"]) for r in records})
    if len(families) < 2:
        raise ValueError("Leave-one-family-out requires >= 2 distinct model families")

    z_mat = torch.stack([torch.as_tensor(r["z"], dtype=torch.float64) for r in records])
    probex_mat = torch.stack(
        [torch.as_tensor(r["probex_features"], dtype=torch.float64) for r in records]
    )
    dsprobe_mat = torch.stack(
        [torch.as_tensor(r["dsprobe_features"], dtype=torch.float64) for r in records]
    )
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

    preds_by_method: dict[str, torch.Tensor] = {
        "muat_atlas_z": torch.zeros_like(y_mat),
        "probex_weight": torch.zeros_like(y_mat),
        "dsprobe_weight": torch.zeros_like(y_mat),
        "log10_params_scale_only": torch.zeros_like(y_mat),
    }
    feat_by_method = {
        "muat_atlas_z": z_mat,
        "probex_weight": probex_mat,
        "dsprobe_weight": dsprobe_mat,
        "log10_params_scale_only": scale_mat,
    }

    for held_fam in families:
        tr_idx = [i for i, r in enumerate(records) if str(r["family"]) != held_fam]
        te_idx = [i for i, r in enumerate(records) if str(r["family"]) == held_fam]
        tr_t = torch.tensor(tr_idx, dtype=torch.long)
        te_t = torch.tensor(te_idx, dtype=torch.long)
        for m_name, x_all in feat_by_method.items():
            preds_by_method[m_name][te_t] = _fit_predict_linear_ridge(
                x_all[tr_t],
                y_mat[tr_t],
                x_all[te_t],
                ridge=ridge,
            )

    summary_by_method: dict[str, dict[str, dict[str, float]]] = {}
    y_np = y_mat.numpy()
    for m_name, p_mat in preds_by_method.items():
        p_np = p_mat.numpy()
        summary_by_method[m_name] = {
            t_name: _regression_metrics(y_np[:, col_i], p_np[:, col_i])
            for col_i, t_name in enumerate(target_names)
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
        "full_atlas_projection_bias": full_sol.delta_bias.tolist(),
        "full_atlas_projection_weights": full_sol.delta_weight.tolist(),
        "held_out_family_metrics_by_method": summary_by_method,
        "num_anchor_models": len(records),
        "target_names": target_names,
    }


def analyze_post_training_capability_geometry(
    parent_z: torch.Tensor,
    specialist_z_by_label: Mapping[str, torch.Tensor],
    *,
    variance_threshold: float = 0.95,
) -> dict[str, Any]:
    """Analyze parent-centered capability vectors `Delta z = z_spec - z_base`.

    Computes pairwise principal angles (degrees), signed cosine conflict matrices,
    predicted naive-merge interference pairs, and intrinsic dimension `d_z(95%)`.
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

    _, s_vals, _ = torch.linalg.svd(deltas, full_matrices=False)
    energy = s_vals * s_vals
    total_energy = float(energy.sum().item())
    if total_energy <= 1e-18:
        evr = [0.0 for _ in range(int(s_vals.numel()))]
        d_z_95 = 0
    else:
        evr_t = energy / total_energy
        cum_evr = torch.cumsum(evr_t, dim=0)
        hits = torch.nonzero(cum_evr >= variance_threshold, as_tuple=False)
        d_z_95 = int(hits[0].item()) + 1 if hits.numel() > 0 else int(s_vals.numel())
        evr = [float(v) for v in evr_t.tolist()]

    interference_pairs: list[dict[str, Any]] = []
    principal_dict: dict[str, dict[str, float]] = {}
    signed_cos_dict: dict[str, dict[str, float]] = {}

    for i, li in enumerate(labels):
        principal_dict[li] = {}
        signed_cos_dict[li] = {}
        for j, lj in enumerate(labels):
            p_ang = float(principal_angles_deg[i, j].item())
            s_cos = float(signed_cos[i, j].item())
            s_ang = float(signed_angles_deg[i, j].item())
            principal_dict[li][lj] = round(p_ang, 4)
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
        "displacement_vectors": {
            lbl: [round(float(v), 6) for v in deltas[i].tolist()]
            for i, lbl in enumerate(labels)
        },
        "explained_variance_ratios": evr,
        "intrinsic_dim_d_z_95": d_z_95,
        "naive_merge_interference_pairs": interference_pairs,
        "pairwise_principal_angles_deg": principal_dict,
        "signed_cosine_conflict_matrix": signed_cos_dict,
        "specialist_labels": labels,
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
    held_out_family_validation: Mapping[str, Any] | None = None,
    top_k_cross_family_neighbors: int = 3,
    output_path: Path | str | None = None,
) -> dict[str, Any]:
    """Export deterministic self-contained `muat_hf_atlas.json` (`muat_open_model_behavioral_atlas_v1`)."""
    if not nodes:
        raise ValueError("Atlas export requires >= 1 model node")

    ordered_nodes = sorted(nodes, key=lambda n: str(n["node_id"]))
    z_mat = torch.stack(
        [torch.as_tensor(n["z"], dtype=torch.float64).reshape(-1) for n in ordered_nodes],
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
    coords_3d = torch.zeros((len(ordered_nodes), 3), dtype=torch.float64)
    coords_3d[:, :k_3d] = coords_k

    # Pairwise FP64 cosine & Euclidean distances for cross-family nearest neighbors
    z_unit = F.normalize(z_mat, p=2.0, dim=-1, eps=1e-18)
    cos_mat = z_unit @ z_unit.transpose(0, 1)
    l2_mat = torch.cdist(z_mat, z_mat, p=2.0)

    serialized_nodes: list[dict[str, Any]] = []
    for idx, node in enumerate(ordered_nodes):
        fam = str(node["family"])
        mod = str(node["modality"])
        candidates: list[dict[str, Any]] = []
        for j, other in enumerate(ordered_nodes):
            if j == idx:
                continue
            if str(other["modality"]) != mod or str(other["family"]) == fam:
                continue
            candidates.append(
                {
                    "cosine_similarity": round(float(cos_mat[idx, j].item()), 6),
                    "family": str(other["family"]),
                    "l2_distance": round(float(l2_mat[idx, j].item()), 6),
                    "node_id": str(other["node_id"]),
                    "repo_id": str(other["repo_id"]),
                }
            )
        candidates.sort(key=lambda c: (-c["cosine_similarity"], c["l2_distance"]))

        c3 = [round(float(v), 6) for v in coords_3d[idx].tolist()]
        serialized_nodes.append(
            {
                "aa_mirror_measured": node.get("aa_mirror_measured"),
                "aa_mirror_z_predicted": node.get("aa_mirror_z_predicted"),
                "cross_family_nearest_neighbors": candidates[:top_k_cross_family_neighbors],
                "efficiency_metrology": node.get("efficiency_metrology"),
                "family": fam,
                "is_full_weight_subject": bool(node.get("is_full_weight_subject", True)),
                "modality": mod,
                "node_id": str(node["node_id"]),
                "precision": str(node.get("precision", "BF16")),
                "repo_id": str(node["repo_id"]),
                "sha": str(node["sha"]),
                "specialty": str(node.get("specialty", "base")),
                "stage_tier": str(node.get("stage_tier", "stage1_active")),
                "svd_2d": c3[:2],
                "svd_3d": c3,
                "unique_params": int(node["unique_params"]),
                "vision_scores": node.get("vision_scores"),
                "z": [round(float(v), 6) for v in z_mat[idx].tolist()],
            }
        )

    atlas_doc: dict[str, Any] = {
        "axes": list(BEHAVIORAL_Z_AXES),
        "canonical_filename": ATLAS_CANONICAL_FILENAME,
        "capability_geometry": dict(capability_geometry) if capability_geometry else None,
        "held_out_family_validation": (
            dict(held_out_family_validation) if held_out_family_validation else None
        ),
        "lineage_edges": [dict(e) for e in lineage_edges],
        "nodes": serialized_nodes,
        "num_families": len({n["family"] for n in serialized_nodes}),
        "num_modalities": len({n["modality"] for n in serialized_nodes}),
        "num_nodes": len(serialized_nodes),
        "quantization_trajectories": [dict(q) for q in quantization_trajectories],
        "schema_version": ATLAS_SCHEMA_VERSION,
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


class TextContaminationFirewall:
    """Zero-contamination firewall checking SHA-256, `def <func>`, 8-gram, & 13-gram."""

    def __init__(
        self,
        quarantined_texts: Sequence[str],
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
        self.ngrams_8: set[tuple[str, ...]] = set()
        self.ngrams_13: set[tuple[str, ...]] = set()

        for qt in quarantined_texts:
            self.raw_sha256.add(hashlib.sha256(qt.encode("utf-8")).hexdigest())
            norm = _normalize_text_for_hash(qt)
            if norm:
                self.norm_sha256.add(hashlib.sha256(norm.encode("utf-8")).hexdigest())
            for match in _PY_DEF_FUNC_RE.finditer(qt):
                fn = match.group(1)
                if len(fn) >= 4 and fn not in _GENERIC_ALLOWED_FUNC_NAMES:
                    self.banned_identifiers.add(fn)
            toks = _WORD_TOKEN_RE.findall(qt.lower())
            self.ngrams_8.update(_word_ngrams(toks, 8))
            self.ngrams_13.update(_word_ngrams(toks, 13))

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
            if fn in self.banned_identifiers:
                reasons.append(f"banned_def_identifier:{fn}")
        for ident in self.banned_identifiers:
            if f"def {ident}(" in text:
                tag = f"banned_def_identifier:{ident}"
                if tag not in reasons:
                    reasons.append(tag)

        toks = _WORD_TOKEN_RE.findall(text.lower())
        if _word_ngrams(toks, 13) & self.ngrams_13:
            reasons.append("13_gram_overlap")
        if _word_ngrams(toks, 8) & self.ngrams_8:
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
        quarantined_images: Sequence[np.ndarray | torch.Tensor],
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
# Open 4-Pillar AA-Mirror Intelligence Index (25% x 4) & 3-Domain Vision Evaluators
# ==============================================================================


def execute_python_code_sandboxed(
    candidate_code: str,
    test_harness_code: str = "",
    *,
    stdin_text: str | None = None,
    expected_stdout: str | None = None,
    timeout_sec: float = 3.0,
) -> dict[str, Any]:
    """Execute untrusted candidate Python code in an isolated process-group sandbox.

    Enforces stripped environment variables, isolated temporary working directory,
    process-group `SIGKILL` on timeout (`while True: pass`), and `3.0s` default timeout.
    """
    full_script = (
        f"{candidate_code}\n\n{test_harness_code}\n"
        if test_harness_code
        else candidate_code
    )
    sanitized_env = {
        "LC_ALL": "C.UTF-8",
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "PYTHONIOENCODING": "utf-8",
    }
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
        script_path.write_text(full_script, encoding="utf-8")
        proc = subprocess.Popen(
            [sys.executable, "-I", "-B", str(script_path)],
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
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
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
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass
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
                try:
                    libc.prctl(36, int(prev_subreaper.value), 0, 0, 0)
                except OSError:
                    pass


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
        return response_text.split("####")[-1].strip().splitlines()[0].strip()
    m_ans = re.search(
        r"(?:the\s+final\s+answer\s+is|the\s+answer\s+is|answer\s*:)\s*([^\n.]+)",
        response_text,
        flags=re.IGNORECASE,
    )
    if m_ans:
        return m_ans.group(1).strip()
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


def _try_parse_rational_or_float(s: str) -> float | None:
    clean = s.strip().strip("()")
    if clean.endswith("%"):
        base = _try_parse_rational_or_float(clean[:-1])
        return (base / 100.0) if base is not None else None
    try:
        return float(fractions.Fraction(clean))
    except (ValueError, ZeroDivisionError):
        pass
    m_div = re.fullmatch(r"\(?([+-]?\d+(?:\.\d+)?)\)?/\(?([+-]?\d+(?:\.\d+)?)\)?", s)
    if m_div:
        denom = float(m_div.group(2))
        if abs(denom) > 1e-15:
            return float(m_div.group(1)) / denom
    try:
        return float(clean)
    except ValueError:
        return None


def grade_science_math_response(
    response_text: str,
    ground_truth: str,
    *,
    rel_tol: float = 1e-4,
    abs_tol: float = 1e-4,
) -> bool:
    """Normalized symbolic/numeric answer grader for GPQA/TheoremQA, MATH-500, & GSM8K."""
    pred_raw = extract_boxed_or_final_answer(response_text)
    pred_norm = _normalize_symbolic_math_str(pred_raw)
    gold_norm = _normalize_symbolic_math_str(ground_truth)
    if pred_norm.lower() == gold_norm.lower():
        return True
    p_val = _try_parse_rational_or_float(pred_norm)
    g_val = _try_parse_rational_or_float(gold_norm)
    if p_val is not None and g_val is not None:
        return math.isclose(p_val, g_val, rel_tol=rel_tol, abs_tol=abs_tol)
    return False


def grade_multiple_choice_response(
    response_text: str,
    correct_letter: str,
    *,
    num_choices: int = 10,
) -> bool:
    """Grade 10-choice (MMLU-Pro A..J) or 4-choice (ARC-Challenge/GPQA A..D) responses."""
    valid_letters = "".join(chr(ord("A") + i) for i in range(max(2, min(num_choices, 26))))
    gold = correct_letter.strip().upper()
    extracted = extract_boxed_or_final_answer(response_text).upper().strip("()[] ")
    if extracted == gold:
        return True
    m_paren = re.findall(rf"\(([{valid_letters}])\)", response_text.upper())
    if m_paren:
        return m_paren[-1] == gold
    m_tok = re.findall(rf"\b([{valid_letters}])\b", response_text.upper())
    if m_tok:
        return m_tok[-1] == gold
    return False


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


def evaluate_ifeval_constraints(
    response_text: str,
    instruction_id_list: Sequence[str],
    kwargs_list: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Deterministic programmatic instruction-following checker for `google/IFEval`."""
    per_inst: list[bool] = []
    words = re.findall(r"\b\w+\b", response_text)
    sentences = [
        s.strip() for s in re.split(r"[.!?]+", response_text.strip()) if s.strip()
    ]
    paragraphs = [
        p.strip() for p in re.split(r"\n\s*\*\*\*\s*\n|\n\n+", response_text.strip()) if p.strip()
    ]

    for inst_id, kw in zip(instruction_id_list, kwargs_list, strict=True):
        iid = inst_id.strip().lower()
        ok = False
        if iid == "punctuation:no_comma":
            ok = "," not in response_text
        elif iid == "detectable_format:json_format":
            clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", response_text.strip())
            try:
                json.loads(clean)
                ok = True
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
        elif iid == "change_case:english_lowercase":
            alpha = [c for c in response_text if c.isalpha()]
            ok = bool(alpha) and all(c.islower() for c in alpha)
        elif iid == "change_case:english_capital":
            alpha = [c for c in response_text if c.isalpha()]
            ok = bool(alpha) and all(c.isupper() for c in alpha)
        elif iid == "startend:quotation":
            s = response_text.strip()
            ok = len(s) >= 2 and s.startswith('"') and s.endswith('"')
        elif iid == "startend:end_checker":
            end_p = str(kw.get("end_phrase", "")).strip()
            ok = response_text.strip().endswith(end_p)
        elif iid == "combination:two_responses":
            parts = [p.strip() for p in response_text.split("******") if p.strip()]
            ok = len(parts) == 2 and parts[0] != parts[1]
        elif iid == "combination:repeat_prompt":
            p_to_rep = str(kw.get("prompt_to_repeat", "")).strip()
            ok = bool(p_to_rep) and response_text.strip().startswith(p_to_rep)
        else:
            ok = len(response_text.strip()) > 0
        per_inst.append(bool(ok))

    return {
        "instruction_level_acc": (
            float(sum(per_inst)) / float(len(per_inst)) if per_inst else 1.0
        ),
        "per_instruction_passed": per_inst,
        "prompt_level_strict_passed": all(per_inst),
    }


def grade_bbh_response(response_text: str, target: str) -> bool:
    """Deterministic exact / parenthesized-option / boolean grader for BBH 27 subtasks."""
    gold = target.strip()
    pred = extract_boxed_or_final_answer(response_text).strip()
    if pred.lower() == gold.lower():
        return True
    if re.fullmatch(r"\([A-Z]\)", gold.upper()):
        return grade_multiple_choice_response(response_text, gold.strip("()"), num_choices=18)
    if gold.lower() in ("yes", "no", "true", "false", "valid", "invalid"):
        toks = re.findall(r"\b(?:yes|no|true|false|valid|invalid)\b", response_text.lower())
        if toks:
            return toks[-1] == gold.lower()
    return gold.lower() in pred.lower()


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

    def _acc(imgs: torch.Tensor, labels: torch.Tensor) -> float:
        with torch.no_grad():
            out = vision_model(imgs)
            logits = out.logits if hasattr(out, "logits") else out
            preds = torch.argmax(logits, dim=-1)
            return float((preds == labels).to(torch.float64).mean().item())

    acc_fine = _acc(*fine_grained_batch)
    acc_aerial = _acc(*aerial_batch)
    x_clean, y_clean = robust_clean_batch
    acc_clean = _acc(x_clean, y_clean)

    corr_accs: dict[str, float] = {}
    for c_name in CIFAR_C_15_CORRUPTIONS:
        x_corr = apply_deterministic_cifar_c_corruption(
            x_clean, c_name, severity=corruption_severity
        )
        corr_accs[c_name] = round(_acc(x_corr, y_clean), 6)

    mean_corr_acc = float(np.mean(list(corr_accs.values())))
    composite = (acc_fine + acc_aerial + 0.5 * (acc_clean + mean_corr_acc)) / 3.0
    return {
        "composite_3domain_vision_score": round(composite, 6),
        "corruption_accuracies_15c": corr_accs,
        "domain_v1_fine_grained_acc": round(acc_fine, 6),
        "domain_v2_aerial_texture_acc": round(acc_aerial, 6),
        "domain_v3_clean_acc": round(acc_clean, 6),
        "domain_v3_mean_15_corruption_acc": round(mean_corr_acc, 6),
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

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.word_embeddings(input_ids)
        h = self.norm1(x)
        att = (
            torch.softmax(
                (self.query(h) @ self.key(h).transpose(-2, -1)) / math.sqrt(h.shape[-1]),
                dim=-1,
            )
            @ self.value(h)
        )
        x = x + self.attn_out(att)
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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
        scores = scores.masked_fill(causal_mask.view(1, 1, t, t), -1e9)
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

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x)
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
    """Execute all 9 `<1s` Flagship 1 falsifiers (`Hyper-TANGENT` + `MUAT-Atlas` + `8B`)."""
    t0 = time.perf_counter()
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
    cross_modal_leakage_norm = max(
        max(float(torch.linalg.norm(t[0]).item()) for t in vis_on_pure_text.values()),
        max(float(torch.linalg.norm(t[0]).item()) for t in llm_on_pure_vis.values()),
    )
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

    elapsed_sec = time.perf_counter() - t0
    assert elapsed_sec < 1.0, (
        f"Sub-second falsifier suite exceeded 1.0s budget: {elapsed_sec:.4f}s"
    )

    return {
        "all_falsifiers_passed": True,
        "elapsed_sec": round(elapsed_sec, 4),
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
