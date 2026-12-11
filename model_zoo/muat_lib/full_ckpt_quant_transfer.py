"""Lane C: True Full-Checkpoint Quantized-Subject Training -> Unseen FP32 Transfer.

Implements full-module (`Embeddings + Trunk Attention/Conv/FFN + Head`) quantization
with tied-storage (`data_ptr()`) preservation, hard runtime zero-`FP32`-subject-forward
enforcement (`ZeroFp32SubjectForwardGuard`), Ryan Xu 4-role probe isolation (`0` shared
tensors across `P_enc_gallery`, `P_enc_query`, `P_opt`, `P_val`, `D_eval_dev`; `0`
`sealed_test` looks), crossed `3 x 4` training-subject x deployed-meta-precision grids
with `0.5x` capacity control and 100% end-to-end resource accounting, multi-layer
full-checkpoint 7-arm post-edit quantization stability, and `<1s` multi-layer
Jacobian-vs-deadzone falsifiers for Wave-8 candidate theory.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .m5_compilation_engine import solve_dual_gram_ridge_head
from .m8_scaling_metrology import forward_kl_nats, full_total_variation
from .real_hf_pilot import (
    FORBIDDEN_SEALED_OR_SKIPPED_SUB1M_REPOS,
    NF4_CODEBOOK_VALUES,
    PINNED_CENSUS_V1_SHA256,
    PINNED_SIDECAR_V1_1_SHA256,
    QUARANTINED_STAGE2_CHILD_REPOS,
    QUARANTINED_STAGE2_PARENT_REPOS,
    BranchSpec,
    all_candidate_code_match_credit,
    all_candidate_tie_aware_argmax_credit,
    assert_repo_allowed_in_stage2,
    count_unique_params_by_data_ptr,
    load_strict_hf_module,
    load_strict_peft_merged_child,
)

__all__ = [
    "COHORT_C1_MAX_UNIQUE_PARAMS",
    "DETERMINISTIC_LANE_C_SEED",
    "HARD_UNIQUE_PARAM_CEILING",
    "LANE_C_EXCLUDED_CONSTANT_CONTROL_REPOS",
    "LANE_C_NON_INFERIORITY_MARGINS",
    "LANE_C_STUDY_ID",
    "LANE_C_STUDY_SUBCAP_USD",
    "SUPPORTED_QUANT_SCHEMES",
    "ControlledFullCkptTransformer",
    "FourRoleProbeBanks",
    "TensorQuantizationRecord",
    "UnmergedQuantizedAdapterLinear",
    "ZeroFp32SubjectForwardGuard",
    "apply_exact_hidden_permutation_gauge",
    "assert_lane_c_repo_eligible",
    "audit_cohort_c2_strict_loads_zero_eval_queries",
    "build_cohort_c1_independent_lineages",
    "build_cohort_c1_probe_banks",
    "evaluate_full_ckpt_multi_precision_retrieval",
    "evaluate_multilayer_full_ckpt_7arm_stability",
    "quantize_full_module_with_audit",
    "quantize_weight_tensor_with_exact_audit",
    "run_crossed_3x4_full_ckpt_efficiency_grid",
    "run_subsecond_multilayer_quantization_falsifiers",
    "tag_fp32_reference_subject",
    "verify_cohort_c2_manifest_and_sidecar",
    "verify_four_role_probe_isolation",
]

HARD_UNIQUE_PARAM_CEILING = 10_000_000
HARD_MIN_COHORT_C2_UNIQUE_PARAMS = 1_000_000
COHORT_C1_MAX_UNIQUE_PARAMS = 34_000
DETERMINISTIC_LANE_C_SEED = 20261218

LANE_C_STUDY_ID = "lane_c_full_quant_transfer"
LANE_C_STUDY_SUBCAP_USD = 2.50

LANE_C_NON_INFERIORITY_MARGINS: dict[str, float] = {
    "max_kl_diff_ucb95_nats": 0.025,
    "max_tv_diff_ucb95": 0.015,
    "min_retrieval_diff_lcb95": -0.050,
}

LANE_C_EXCLUDED_CONSTANT_CONTROL_REPOS: frozenset[str] = frozenset(
    {"evalstate/food101-mobilenet-demo"}
)

SUPPORTED_QUANT_SCHEMES: tuple[str, ...] = (
    "FP32",
    "BF16",
    "INT8_per_channel_sym",
    "INT8_group64_sym",
    "INT4_group64_sym",
    "NF4_group64",
    "INT2_group64",
)

ELIGIBLE_QUANT_MODULE_TYPES = (nn.Linear, nn.Conv2d, nn.Embedding)


@dataclass(frozen=True)
class TensorQuantizationRecord:
    """Exact tensor quantization output with packed code bytes and FP16 scales."""

    dequantized_fp32: torch.Tensor
    scales_fp16: torch.Tensor | None
    weight_code_bytes: int
    scale_bytes: int
    total_payload_bytes: int
    packed_code_blob: bytes
    group_size: int | None
    scale_dtype: str


@dataclass(frozen=True)
class FourRoleProbeBanks:
    """Strictly isolated 4-role probe tensors (`0` shared tensors, `0` sealed looks)."""

    p_enc_gallery: torch.Tensor
    p_enc_query: torch.Tensor
    p_opt: torch.Tensor
    p_val: torch.Tensor
    d_eval_dev: torch.Tensor


def assert_lane_c_repo_eligible(repo_id: str) -> None:
    """Fail closed if `repo_id` is sealed, `<1M`, Stage-2 quarantined, or constant control."""
    rid = repo_id.strip()
    if rid in FORBIDDEN_SEALED_OR_SKIPPED_SUB1M_REPOS:
        raise RuntimeError(
            f"Lane-C escrow/sub-1M violation: repo '{rid}' is strictly forbidden!"
        )
    assert_repo_allowed_in_stage2(rid)
    if (
        rid in QUARANTINED_STAGE2_PARENT_REPOS
        or rid in QUARANTINED_STAGE2_CHILD_REPOS
    ):
        raise RuntimeError(
            f"Lane-C quarantine violation: repo '{rid}' is Stage-2 quarantined!"
        )
    if rid in LANE_C_EXCLUDED_CONSTANT_CONTROL_REPOS:
        raise RuntimeError(
            f"Lane-C negative-control exclusion: '{rid}' is excluded from active Cohort C2!"
        )


def quantize_weight_tensor_with_exact_audit(
    tensor: torch.Tensor,
    scheme: str,
    *,
    fixed_scales: torch.Tensor | None = None,
) -> TensorQuantizationRecord:
    """Deterministically quantize a >=2D weight tensor and pack exact code + FP16 scale bytes."""
    if scheme not in SUPPORTED_QUANT_SCHEMES:
        raise ValueError(f"Unsupported quantization scheme: {scheme}")
    t32 = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if t32.ndim < 2:
        raise ValueError(
            f"quantize_weight_tensor_with_exact_audit requires >=2D tensor, got {t32.shape}"
        )
    n_elem = int(t32.numel())

    if scheme == "FP32":
        raw_b = t32.numpy().tobytes()
        return TensorQuantizationRecord(
            dequantized_fp32=t32.clone(),
            scales_fp16=None,
            weight_code_bytes=n_elem * 4,
            scale_bytes=0,
            total_payload_bytes=n_elem * 4,
            packed_code_blob=raw_b,
            group_size=None,
            scale_dtype="NONE",
        )

    if scheme == "BF16":
        bf = t32.to(torch.bfloat16)
        deq = bf.to(torch.float32)
        raw_b = bf.view(torch.int16).numpy().tobytes()
        return TensorQuantizationRecord(
            dequantized_fp32=deq,
            scales_fp16=None,
            weight_code_bytes=n_elem * 2,
            scale_bytes=0,
            total_payload_bytes=n_elem * 2,
            packed_code_blob=raw_b,
            group_size=None,
            scale_dtype="NONE",
        )

    if scheme == "INT8_per_channel_sym":
        flat = t32.reshape(int(t32.shape[0]), -1)
        sc16 = (
            (flat.abs().amax(dim=1, keepdim=True) / 127.0)
            .clamp_min(1e-8)
            .to(torch.float16)
            if fixed_scales is None
            else fixed_scales.detach().to(device="cpu", dtype=torch.float16).contiguous()
        )
        sc32 = sc16.to(torch.float32)
        q = torch.clamp(torch.round(flat / sc32), -127.0, 127.0).to(torch.int8)
        deq = (q.to(torch.float32) * sc32).reshape(t32.shape)
        w_bytes = int(q.numel())
        s_bytes = int(sc16.numel()) * 2
        blob = q.numpy().tobytes() + sc16.view(torch.int16).numpy().tobytes()
        return TensorQuantizationRecord(
            dequantized_fp32=deq,
            scales_fp16=sc16,
            weight_code_bytes=w_bytes,
            scale_bytes=s_bytes,
            total_payload_bytes=w_bytes + s_bytes,
            packed_code_blob=blob,
            group_size=None,
            scale_dtype="FP16",
        )

    group_size = 64
    rem = n_elem % group_size
    pad_n = (group_size - rem) % group_size
    flat_1d = F.pad(t32.reshape(-1), (0, pad_n)) if pad_n > 0 else t32.reshape(-1)
    groups = flat_1d.reshape(-1, group_size)
    n_groups = int(groups.shape[0])

    if scheme == "INT8_group64_sym":
        sc16 = (
            (groups.abs().amax(dim=1, keepdim=True) / 127.0)
            .clamp_min(1e-8)
            .to(torch.float16)
            if fixed_scales is None
            else fixed_scales.detach().to(device="cpu", dtype=torch.float16).contiguous()
        )
        sc32 = sc16.to(torch.float32)
        q = torch.clamp(torch.round(groups / sc32), -127.0, 127.0).to(torch.int8)
        q_trim = q.reshape(-1)[:n_elem].contiguous()
        deq = (q.to(torch.float32) * sc32).reshape(-1)[:n_elem].reshape(t32.shape)
        w_bytes = n_elem
        s_bytes = n_groups * 2
        blob = q_trim.numpy().tobytes() + sc16.view(torch.int16).numpy().tobytes()
        return TensorQuantizationRecord(
            dequantized_fp32=deq,
            scales_fp16=sc16,
            weight_code_bytes=w_bytes,
            scale_bytes=s_bytes,
            total_payload_bytes=w_bytes + s_bytes,
            packed_code_blob=blob,
            group_size=group_size,
            scale_dtype="FP16",
        )

    if scheme == "INT4_group64_sym":
        sc16 = (
            (groups.abs().amax(dim=1, keepdim=True) / 7.0)
            .clamp_min(1e-8)
            .to(torch.float16)
            if fixed_scales is None
            else fixed_scales.detach().to(device="cpu", dtype=torch.float16).contiguous()
        )
        sc32 = sc16.to(torch.float32)
        q = torch.clamp(torch.round(groups / sc32), -7.0, 7.0).to(torch.int8)
        q_even = q.reshape(-1)[: n_elem + (n_elem % 2)]
        u4 = (q_even + 8).to(torch.uint8).reshape(-1, 2)
        packed_u8 = ((u4[:, 0] << 4) | (u4[:, 1] & 0x0F)).contiguous()
        deq = (q.to(torch.float32) * sc32).reshape(-1)[:n_elem].reshape(t32.shape)
        w_bytes = int(packed_u8.numel())
        s_bytes = n_groups * 2
        blob = packed_u8.numpy().tobytes() + sc16.view(torch.int16).numpy().tobytes()
        return TensorQuantizationRecord(
            dequantized_fp32=deq,
            scales_fp16=sc16,
            weight_code_bytes=w_bytes,
            scale_bytes=s_bytes,
            total_payload_bytes=w_bytes + s_bytes,
            packed_code_blob=blob,
            group_size=group_size,
            scale_dtype="FP16",
        )

    if scheme == "NF4_group64":
        cb = torch.tensor(NF4_CODEBOOK_VALUES, dtype=torch.float32)
        sc16 = (
            groups.abs().amax(dim=1, keepdim=True).clamp_min(1e-8).to(torch.float16)
            if fixed_scales is None
            else fixed_scales.detach().to(device="cpu", dtype=torch.float16).contiguous()
        )
        sc32 = sc16.to(torch.float32)
        normed = torch.clamp(groups / sc32, -1.0, 1.0)
        idx = torch.argmin(
            (normed.unsqueeze(-1) - cb.reshape(1, 1, 16)).abs(), dim=-1
        ).to(torch.uint8)
        idx_even = idx.reshape(-1)[: n_elem + (n_elem % 2)]
        u2 = idx_even.reshape(-1, 2)
        packed_u8 = ((u2[:, 0] << 4) | (u2[:, 1] & 0x0F)).contiguous()
        deq = (cb[idx.to(torch.long)] * sc32).reshape(-1)[:n_elem].reshape(t32.shape)
        w_bytes = int(packed_u8.numel())
        s_bytes = n_groups * 2
        blob = packed_u8.numpy().tobytes() + sc16.view(torch.int16).numpy().tobytes()
        return TensorQuantizationRecord(
            dequantized_fp32=deq,
            scales_fp16=sc16,
            weight_code_bytes=w_bytes,
            scale_bytes=s_bytes,
            total_payload_bytes=w_bytes + s_bytes,
            packed_code_blob=blob,
            group_size=group_size,
            scale_dtype="FP16",
        )

    # scheme == "INT2_group64"
    sc16 = (
        groups.abs().amax(dim=1, keepdim=True).clamp_min(1e-8).to(torch.float16)
        if fixed_scales is None
        else fixed_scales.detach().to(device="cpu", dtype=torch.float16).contiguous()
    )
    sc32 = sc16.to(torch.float32)
    q2 = torch.clamp(torch.round(groups / sc32), -1.0, 1.0).to(torch.int8)
    pad4 = (4 - (n_elem % 4)) % 4
    q2_quad = q2.reshape(-1)[: n_elem + pad4]
    u2_quad = (q2_quad + 1).to(torch.uint8).reshape(-1, 4)
    packed_2b = (
        (u2_quad[:, 0] << 6)
        | ((u2_quad[:, 1] & 0x03) << 4)
        | ((u2_quad[:, 2] & 0x03) << 2)
        | (u2_quad[:, 3] & 0x03)
    ).contiguous()
    deq = (q2.to(torch.float32) * sc32).reshape(-1)[:n_elem].reshape(t32.shape)
    w_bytes = int(packed_2b.numel())
    s_bytes = n_groups * 2
    blob = packed_2b.numpy().tobytes() + sc16.view(torch.int16).numpy().tobytes()
    return TensorQuantizationRecord(
        dequantized_fp32=deq,
        scales_fp16=sc16,
        weight_code_bytes=w_bytes,
        scale_bytes=s_bytes,
        total_payload_bytes=w_bytes + s_bytes,
        packed_code_blob=blob,
        group_size=group_size,
        scale_dtype="FP16",
    )


def _set_dotted_parameter(root: nn.Module, dotted_name: str, param: nn.Parameter) -> None:
    parts = dotted_name.split(".")
    cur: nn.Module = root
    for seg in parts[:-1]:
        cur = getattr(cur, seg)
    setattr(cur, parts[-1], param)


def tag_fp32_reference_subject(module: nn.Module) -> nn.Module:
    """Explicitly tag a native FP32 subject module and all eligible layers for guard hooks."""
    module._muat_subject_precision_scheme = "FP32"  # type: ignore[attr-defined]
    module._muat_forward_arithmetic_dtype = "FP32"  # type: ignore[attr-defined]
    for sub in module.modules():
        if isinstance(sub, ELIGIBLE_QUANT_MODULE_TYPES):
            sub._muat_tensor_precision_scheme = "FP32"  # type: ignore[attr-defined]
    return module


def quantize_full_module_with_audit(
    module: nn.Module,
    scheme: str,
    *,
    forward_dtype: str = "auto",
    fixed_scales_by_canonical_param: Mapping[str, torch.Tensor] | None = None,
    hard_unique_param_ceiling: int = HARD_UNIQUE_PARAM_CEILING,
) -> tuple[nn.Module, dict[str, Any]]:
    """Quantize ALL eligible `Linear`, `Conv2d`, and `Embedding` tensors across a full module.

    Preserves tied parameter storage groups (`untyped_storage().data_ptr()`) 1-for-1,
    enforces `unique_params_by_data_ptr <= hard_unique_param_ceiling`, records exact
    packed weight + `FP16` scale + unquantized LayerNorm/bias bytes, and tags both root
    and inner modules for runtime `ZeroFp32SubjectForwardGuard` verification.
    """
    if scheme not in SUPPORTED_QUANT_SCHEMES:
        raise ValueError(f"Unsupported scheme: {scheme}")

    pre_ptr = count_unique_params_by_data_ptr(module)
    unique_total = int(pre_ptr["unique_params_by_data_ptr"])
    if unique_total > hard_unique_param_ceiling:
        raise RuntimeError(
            f"Full-checkpoint unique_params_by_data_ptr {unique_total} > "
            f"ceiling {hard_unique_param_ceiling}"
        )

    if scheme == "FP32":
        resolved_fwd_label = "FP32"
        torch_fwd_dtype = torch.float32
    elif scheme == "BF16" or forward_dtype in ("auto", "BF16"):
        resolved_fwd_label = "BF16"
        torch_fwd_dtype = torch.bfloat16
    elif forward_dtype == "FP32_dequant":
        resolved_fwd_label = "FP32_dequant"
        torch_fwd_dtype = torch.float32
    else:
        raise ValueError(f"Unsupported forward_dtype='{forward_dtype}' for scheme='{scheme}'")

    # Map original parameter storage groups -> ordered list of dotted parameter names
    storage_key_order: list[tuple[int, int, tuple[int, ...]]] = []
    storage_to_names: dict[tuple[int, int, tuple[int, ...]], list[str]] = {}
    name_to_storage: dict[str, tuple[int, int, tuple[int, ...]]] = {}
    name_to_orig_tensor: dict[str, torch.Tensor] = {}

    for pname, param in module.named_parameters(remove_duplicate=False):
        skey = (
            int(param.untyped_storage().data_ptr()),
            int(param.storage_offset()),
            tuple(int(d) for d in param.shape),
        )
        if skey not in storage_to_names:
            storage_key_order.append(skey)
            storage_to_names[skey] = []
        storage_to_names[skey].append(pname)
        name_to_storage[pname] = skey
        name_to_orig_tensor[pname] = param.detach()

    # Identify all eligible module sites (`Linear`, `Conv2d`, `Embedding`)
    eligible_storage_types: dict[tuple[int, int, tuple[int, ...]], set[str]] = {}
    converted_site_count = 0
    site_counts_by_type: dict[str, int] = {"Conv2d": 0, "Embedding": 0, "Linear": 0}

    for mname, sub in module.named_modules():
        if isinstance(sub, ELIGIBLE_QUANT_MODULE_TYPES):
            w_param = getattr(sub, "weight", None)
            if (
                isinstance(w_param, nn.Parameter)
                and w_param.is_floating_point()
                and w_param.ndim >= 2
            ):
                w_dotted = f"{mname}.weight" if mname else "weight"
                if w_dotted in name_to_storage:
                    skey = name_to_storage[w_dotted]
                    tname = type(sub).__name__
                    eligible_storage_types.setdefault(skey, set()).add(tname)
                    converted_site_count += 1
                    site_counts_by_type[tname] = site_counts_by_type.get(tname, 0) + 1

    q_mod = copy.deepcopy(module).to(device="cpu")
    q_mod.eval()

    converted_tensor_count = 0
    converted_unique_by_type: dict[str, int] = {"Conv2d": 0, "Embedding": 0, "Linear": 0}
    converted_float_elements = 0
    unquantized_tensor_count = 0
    unquantized_float_elements = 0

    weight_code_bytes_total = 0
    scale_bytes_total = 0
    unquant_norm_bias_bytes_total = 0

    scales_by_canonical_param: dict[str, torch.Tensor] = {}
    code_chunks: list[bytes] = []
    group_size_used: int | None = None
    scale_dtype_used = "NONE"

    for skey in storage_key_order:
        alias_names = storage_to_names[skey]
        canonical_name = alias_names[0]
        src_t = name_to_orig_tensor[canonical_name]
        n_el = int(src_t.numel())

        if skey in eligible_storage_types:
            f_sc = (
                fixed_scales_by_canonical_param[canonical_name]
                if fixed_scales_by_canonical_param is not None
                and canonical_name in fixed_scales_by_canonical_param
                else None
            )
            q_rec = quantize_weight_tensor_with_exact_audit(
                src_t, scheme, fixed_scales=f_sc
            )
            new_param = nn.Parameter(
                q_rec.dequantized_fp32.to(dtype=torch_fwd_dtype).contiguous(),
                requires_grad=False,
            )
            for aname in alias_names:
                _set_dotted_parameter(q_mod, aname, new_param)

            converted_tensor_count += 1
            converted_float_elements += n_el
            primary_type = min(eligible_storage_types[skey])
            converted_unique_by_type[primary_type] = (
                converted_unique_by_type.get(primary_type, 0) + 1
            )
            weight_code_bytes_total += q_rec.weight_code_bytes
            scale_bytes_total += q_rec.scale_bytes
            if q_rec.scales_fp16 is not None:
                scales_by_canonical_param[canonical_name] = q_rec.scales_fp16
            if q_rec.group_size is not None:
                group_size_used = q_rec.group_size
            if q_rec.scale_dtype != "NONE":
                scale_dtype_used = q_rec.scale_dtype
            code_chunks.append(canonical_name.encode("utf-8") + b"\x00" + q_rec.packed_code_blob)
        else:
            unquantized_tensor_count += 1
            unquantized_float_elements += n_el
            if scheme == "FP32":
                stored_32 = src_t.to(device="cpu", dtype=torch.float32).contiguous()
                unquant_norm_bias_bytes_total += n_el * 4
                raw_uq = stored_32.numpy().tobytes()
            elif scheme == "BF16":
                bf_uq = src_t.to(device="cpu", dtype=torch.bfloat16).contiguous()
                stored_32 = bf_uq.to(torch.float32)
                unquant_norm_bias_bytes_total += n_el * 2
                raw_uq = bf_uq.view(torch.int16).numpy().tobytes()
            else:
                fp16_uq = src_t.to(device="cpu", dtype=torch.float16).contiguous()
                stored_32 = fp16_uq.to(torch.float32)
                unquant_norm_bias_bytes_total += n_el * 2
                raw_uq = fp16_uq.view(torch.int16).numpy().tobytes()

            new_uq_param = nn.Parameter(
                stored_32.to(dtype=torch_fwd_dtype).contiguous(),
                requires_grad=False,
            )
            for aname in alias_names:
                _set_dotted_parameter(q_mod, aname, new_uq_param)
            code_chunks.append(canonical_name.encode("utf-8") + b"\x00" + raw_uq)

    # Align floating-point non-parameter buffers (e.g. BatchNorm running stats) with forward dtype
    for _bname, buf in q_mod.named_buffers(remove_duplicate=False):
        if buf is not None and buf.is_floating_point() and buf.dtype != torch_fwd_dtype:
            buf.data = buf.data.to(dtype=torch_fwd_dtype)

    if hasattr(q_mod, "tie_weights"):
        # Re-verify without untying our explicitly shared Parameter references
        pass

    q_mod._muat_subject_precision_scheme = scheme  # type: ignore[attr-defined]
    q_mod._muat_forward_arithmetic_dtype = resolved_fwd_label  # type: ignore[attr-defined]
    for sub in q_mod.modules():
        if isinstance(sub, ELIGIBLE_QUANT_MODULE_TYPES):
            sub._muat_tensor_precision_scheme = scheme  # type: ignore[attr-defined]

    post_ptr = count_unique_params_by_data_ptr(q_mod)
    post_unique = int(post_ptr["unique_params_by_data_ptr"])
    if post_unique != unique_total:
        raise RuntimeError(
            f"Tied-storage drift after quantization: {post_unique} != {unique_total}"
        )
    if converted_float_elements + unquantized_float_elements != unique_total:
        raise RuntimeError(
            f"Parameter accounting mismatch: {converted_float_elements} + "
            f"{unquantized_float_elements} != {unique_total}"
        )

    full_code_blob = b"".join(code_chunks)
    code_sha256 = hashlib.sha256(full_code_blob).hexdigest()
    total_bytes = (
        weight_code_bytes_total + scale_bytes_total + unquant_norm_bias_bytes_total
    )
    fp32_bytes = unique_total * 4

    audit = {
        "byte_compression_ratio_vs_fp32": round(
            float(fp32_bytes) / float(max(1, total_bytes)), 6
        ),
        "converted_by_layer_type": converted_unique_by_type,
        "converted_float_elements": converted_float_elements,
        "converted_fraction_of_unique_params": round(
            float(converted_float_elements) / float(max(1, unique_total)), 6
        ),
        "converted_module_site_count": converted_site_count,
        "converted_module_sites_by_type": site_counts_by_type,
        "converted_tensor_count": converted_tensor_count,
        "exact_serialized_total_payload_bytes": total_bytes,
        "fixed_scales_by_canonical_param": scales_by_canonical_param,
        "forward_arithmetic_dtype": resolved_fwd_label,
        "fp32_baseline_bytes": fp32_bytes,
        "group_size": group_size_used,
        "packed_checkpoint_code_blob": full_code_blob,
        "packed_checkpoint_code_sha256": code_sha256,
        "scale_dtype": scale_dtype_used,
        "scheme": scheme,
        "serialized_scale_bytes": scale_bytes_total,
        "serialized_unquantized_norm_bias_bytes": unquant_norm_bias_bytes_total,
        "serialized_weight_code_bytes": weight_code_bytes_total,
        "tied_groups_preserved_count": len(post_ptr["tied_groups"]),
        "unique_params_by_data_ptr": unique_total,
        "unquantized_norm_and_bias_float_elements": unquantized_float_elements,
        "unquantized_norm_and_bias_tensor_count": unquantized_tensor_count,
        "within_10m_ceiling": post_unique <= hard_unique_param_ceiling,
    }
    return q_mod, audit


class ZeroFp32SubjectForwardGuard:
    """Runtime hook guard enforcing `fp32_subject_forwards_during_training == 0`."""

    def __init__(
        self,
        watched_subjects: Sequence[nn.Module],
        *,
        forbid_fp32_subject_forwards: bool,
    ) -> None:
        self.watched_subjects = list(watched_subjects)
        self.forbid_fp32_subject_forwards = bool(forbid_fp32_subject_forwards)
        self.fp32_subject_forwards_during_training = 0
        self.quantized_subject_forwards_during_training = 0
        self.fp32_submodule_forwards_during_training = 0
        self.quantized_submodule_forwards_during_training = 0
        self._handles: list[Any] = []

    def __enter__(self) -> Self:
        seen_roots: set[int] = set()
        for subj in self.watched_subjects:
            if id(subj) in seen_roots:
                continue
            seen_roots.add(id(subj))

            def _root_hook(mod: nn.Module, _inp: tuple[Any, ...]) -> None:
                scheme = str(getattr(mod, "_muat_subject_precision_scheme", "FP32"))
                if scheme == "FP32":
                    self.fp32_subject_forwards_during_training += 1
                    if self.forbid_fp32_subject_forwards:
                        raise RuntimeError(
                            "Zero-FP32-subject-forward violation: attempted root FP32 "
                            "subject forward inside quantized-only training arm!"
                        )
                else:
                    self.quantized_subject_forwards_during_training += 1

            self._handles.append(subj.register_forward_pre_hook(_root_hook))

            for sub in subj.modules():
                if isinstance(sub, ELIGIBLE_QUANT_MODULE_TYPES):

                    def _sub_hook(smod: nn.Module, _sinp: tuple[Any, ...]) -> None:
                        t_scheme = str(
                            getattr(smod, "_muat_tensor_precision_scheme", "FP32")
                        )
                        if t_scheme == "FP32":
                            self.fp32_submodule_forwards_during_training += 1
                            if self.forbid_fp32_subject_forwards:
                                raise RuntimeError(
                                    "Zero-FP32-subject-forward violation: attempted "
                                    f"FP32 submodule ({type(smod).__name__}) forward "
                                    "inside quantized-only training arm!"
                                )
                        else:
                            self.quantized_submodule_forwards_during_training += 1

                    self._handles.append(sub.register_forward_pre_hook(_sub_hook))
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


def _tensor_row_digests(t: torch.Tensor) -> set[str]:
    cpu_t = t.detach().to(device="cpu").contiguous()
    digests: set[str] = set()
    for r_idx in range(int(cpu_t.shape[0])):
        rb = cpu_t[r_idx].numpy().tobytes()
        digests.add(hashlib.sha256(rb).hexdigest())
    return digests


def _storage_byte_interval(t: torch.Tensor) -> tuple[int, int]:
    st = t.untyped_storage()
    start = int(st.data_ptr())
    end = start + int(st.nbytes())
    return start, end


def verify_four_role_probe_isolation(banks: FourRoleProbeBanks) -> dict[str, Any]:
    """Fail-closed check that `P_enc_gallery`, `P_enc_query`, `P_opt`, `P_val`, `D_eval_dev` share 0 storage/rows."""
    named: list[tuple[str, torch.Tensor]] = [
        ("P_enc_gallery", banks.p_enc_gallery),
        ("P_enc_query", banks.p_enc_query),
        ("P_opt", banks.p_opt),
        ("P_val", banks.p_val),
        ("D_eval_dev", banks.d_eval_dev),
    ]
    intervals = {name: _storage_byte_interval(t) for name, t in named}
    row_hashes = {name: _tensor_row_digests(t) for name, t in named}
    bank_digests = {
        name: hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
        for name, t in named
    }

    for idx_a in range(len(named)):
        name_a, t_a = named[idx_a]
        if int(t_a.shape[0]) < 4:
            raise ValueError(f"Role {name_a} must contain >= 4 rows, got {t_a.shape}")
        for idx_b in range(idx_a + 1, len(named)):
            name_b, t_b = named[idx_b]
            if id(t_a) == id(t_b):
                raise RuntimeError(f"Probe isolation violation: {name_a} is {name_b}!")
            s_a, e_a = intervals[name_a]
            s_b, e_b = intervals[name_b]
            if max(s_a, s_b) < min(e_a, e_b):
                raise RuntimeError(
                    f"Storage pointer overlap between {name_a} and {name_b}!"
                )
            shared_rows = row_hashes[name_a] & row_hashes[name_b]
            if shared_rows:
                raise RuntimeError(
                    f"Row leak ({len(shared_rows)} shared examples) between "
                    f"{name_a} and {name_b}!"
                )

    return {
        "bank_row_counts": {name: int(t.shape[0]) for name, t in named},
        "bank_sha256": bank_digests,
        "p_enc_gallery_vs_p_enc_query_shared_rows": 0,
        "p_enc_gallery_vs_p_enc_query_shared_tensors": 0,
        "pairwise_disjoint_pairs_verified": 10,
        "sealed_test_looks_executed": 0,
    }


class ControlledTransformerBlock(nn.Module):
    """Multi-head self-attention + GELU FFN Transformer block with explicit Linear modules."""

    def __init__(self, d_model: int = 40, n_heads: int = 4, d_ff: int = 80) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} not divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.ln1 = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)

        self.ln2 = nn.LayerNorm(d_model)
        self.ffn_in = nn.Linear(d_model, d_ff)
        self.ffn_out = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d_mod = x.shape
        h1 = self.ln1(x)
        q = (
            self.q_proj(h1)
            .view(bsz, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(h1)
            .view(bsz, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(h1)
            .view(bsz, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        scale = 1.0 / math.sqrt(float(self.head_dim))
        attn_scores = (q @ k.transpose(-2, -1)) * scale
        attn_probs = torch.softmax(attn_scores.to(torch.float32), dim=-1).to(x.dtype)
        attn_ctx = (
            (attn_probs @ v)
            .transpose(1, 2)
            .contiguous()
            .view(bsz, seq_len, d_mod)
        )
        x = x + self.o_proj(attn_ctx)
        h2 = self.ln2(x)
        x = x + self.ffn_out(F.gelu(self.ffn_in(h2)))
        return x


class ControlledFullCkptTransformer(nn.Module):
    """Cohort C1 Full-Checkpoint Multi-Layer Transformer (`29,366 <= 34,000` unique params)."""

    def __init__(
        self,
        vocab_size: int = 48,
        max_seq_len: int = 16,
        d_model: int = 40,
        n_heads: int = 4,
        d_ff: int = 80,
        n_layers: int = 2,
        num_classes: int = 6,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.d_model = d_model
        self.num_classes = num_classes

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList(
            [
                ControlledTransformerBlock(
                    d_model=d_model, n_heads=n_heads, d_ff=d_ff
                )
                for _ in range(n_layers)
            ]
        )
        self.final_ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward_with_penultimate(
        self, input_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = int(input_ids.shape[1])
        pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        work_dtype = self.tok_emb.weight.dtype
        x = self.tok_emb(input_ids).to(work_dtype) + self.pos_emb(pos_ids).to(work_dtype)
        for blk in self.blocks:
            x = blk(x)
        pooled = self.final_ln(x.mean(dim=1))
        logits = self.head(pooled)
        return logits, pooled

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_penultimate(input_ids)
        return logits


def apply_exact_hidden_permutation_gauge(
    model: ControlledFullCkptTransformer,
    *,
    seed: int,
) -> ControlledFullCkptTransformer:
    """Return an analytically function-identical clone under FFN + attention-head permutation gauge."""
    cloned = copy.deepcopy(model)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for blk in cloned.blocks:
            assert isinstance(blk, ControlledTransformerBlock)
            d_ff = int(blk.ffn_in.weight.shape[0])
            perm_ff = torch.randperm(d_ff, generator=gen)
            blk.ffn_in.weight.copy_(blk.ffn_in.weight[perm_ff])
            if blk.ffn_in.bias is not None:
                blk.ffn_in.bias.copy_(blk.ffn_in.bias[perm_ff])
            blk.ffn_out.weight.copy_(blk.ffn_out.weight[:, perm_ff])

            head_perm = torch.randperm(blk.n_heads, generator=gen)
            idx_list: list[int] = []
            for h_i in head_perm.tolist():
                base = h_i * blk.head_dim
                idx_list.extend(range(base, base + blk.head_dim))
            p_attn = torch.tensor(idx_list, dtype=torch.long)
            for proj in (blk.q_proj, blk.k_proj, blk.v_proj):
                proj.weight.copy_(proj.weight[p_attn])
                if proj.bias is not None:
                    proj.bias.copy_(proj.bias[p_attn])
            blk.o_proj.weight.copy_(blk.o_proj.weight[:, p_attn])
    tag_fp32_reference_subject(cloned)
    return cloned


def build_cohort_c1_probe_banks(
    *,
    vocab_size: int = 48,
    seq_len: int = 16,
    n_enc_gallery: int = 24,
    n_enc_query: int = 24,
    n_opt: int = 32,
    n_val: int = 24,
    n_eval_dev: int = 48,
    seed: int = DETERMINISTIC_LANE_C_SEED,
) -> FourRoleProbeBanks:
    """Generate strictly disjoint, storage-isolated 4-role token sequence banks."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    total_needed = n_enc_gallery + n_enc_query + n_opt + n_val + n_eval_dev
    seen_hashes: set[str] = set()
    unique_rows: list[torch.Tensor] = []

    while len(unique_rows) < total_needed:
        cand = torch.randint(0, vocab_size, (seq_len,), generator=gen, dtype=torch.long)
        # Ensure balanced protected (`cand[0] < 12`) and active (`cand[0] >= 12`) coverage
        if len(unique_rows) % 4 == 0:
            cand[0] = int(torch.randint(0, 12, (1,), generator=gen).item())
        else:
            cand[0] = int(torch.randint(12, vocab_size, (1,), generator=gen).item())
        rh = hashlib.sha256(cand.numpy().tobytes()).hexdigest()
        if rh not in seen_hashes:
            seen_hashes.add(rh)
            unique_rows.append(cand)

    def _slice_independent(start: int, count: int) -> torch.Tensor:
        return torch.stack(unique_rows[start : start + count], dim=0).clone().contiguous()

    c0 = 0
    g_bank = _slice_independent(c0, n_enc_gallery)
    c0 += n_enc_gallery
    q_bank = _slice_independent(c0, n_enc_query)
    c0 += n_enc_query
    o_bank = _slice_independent(c0, n_opt)
    c0 += n_opt
    v_bank = _slice_independent(c0, n_val)
    c0 += n_val
    e_bank = _slice_independent(c0, n_eval_dev)

    banks = FourRoleProbeBanks(
        p_enc_gallery=g_bank,
        p_enc_query=q_bank,
        p_opt=o_bank,
        p_val=v_bank,
        d_eval_dev=e_bank,
    )
    verify_four_role_probe_isolation(banks)
    return banks


def _cohort_c1_teacher_target_probs(
    input_ids: torch.Tensor,
    u_coord: float,
    v_coord: float,
    style_bias: float,
) -> torch.Tensor:
    """Smooth 6-action behavioral law with protected prefix (`input_ids[:, 0] < 12`)."""
    x_f = input_ids.to(torch.float64)
    is_prot = x_f[:, 0] < 12.0

    s_even = ((x_f[:, 1:9] % 2.0) * 2.0 - 1.0).mean(dim=1)
    s_high = ((x_f[:, 8:16] >= 24.0).to(torch.float64) * 2.0 - 1.0).mean(dim=1)
    s_inter = s_even * s_high

    logits = torch.zeros((int(input_ids.shape[0]), 6), dtype=torch.float64)
    logits[:, 0] = 2.4 * u_coord * s_even + 0.5 * style_bias
    logits[:, 1] = -2.4 * u_coord * s_even - 0.5 * style_bias
    logits[:, 2] = 2.2 * v_coord * s_high + 1.1 * (u_coord * v_coord) * s_inter
    logits[:, 3] = -2.2 * v_coord * s_high - 1.1 * (u_coord * v_coord) * s_inter
    logits[:, 4] = 1.4 * (u_coord - v_coord) * s_inter + 0.3 * s_even
    logits[:, 5] = -1.4 * (u_coord - v_coord) * s_inter - 0.3 * s_even

    prot_logits = torch.zeros_like(logits)
    prot_logits[:, 0] = 1.8 * s_even
    prot_logits[:, 1] = -1.8 * s_even
    prot_logits[:, 4] = 1.2 * s_high
    prot_logits[:, 5] = -1.2 * s_high

    final_logits = torch.where(is_prot.unsqueeze(1), prot_logits, logits)
    return torch.softmax(final_logits, dim=-1).to(torch.float32)


def build_cohort_c1_independent_lineages(
    *,
    n_train_cal: int = 8,
    n_dev_val: int = 6,
    train_steps: int = 85,
    seed: int = DETERMINISTIC_LANE_C_SEED,
) -> dict[str, Any]:
    """Train distinct multi-layer full-checkpoint Transformer lineages under independent SGD gauges."""
    rng = np.random.default_rng(seed + 101)
    train_grid: list[tuple[float, float, float]] = []
    for idx in range(n_train_cal):
        ang = 2.0 * math.pi * float(idx) / float(n_train_cal)
        rad = 0.85 if idx % 2 == 0 else 0.55
        train_grid.append(
            (
                round(rad * math.cos(ang), 4),
                round(rad * math.sin(ang), 4),
                round(float(rng.uniform(-0.25, 0.25)), 4),
            )
        )

    dev_grid: list[tuple[float, float, float]] = []
    for jdx in range(n_dev_val):
        ang = 2.0 * math.pi * (float(jdx) + 0.37) / float(n_dev_val)
        rad = 0.75 if jdx % 2 == 0 else 0.48
        dev_grid.append(
            (
                round(rad * math.cos(ang), 4),
                round(rad * math.sin(ang), 4),
                round(float(rng.uniform(-0.20, 0.20)), 4),
            )
        )

    def _fit_one_subject(
        subj_id: str,
        role: str,
        lineage_author: str,
        init_seed: int,
        coords: tuple[float, float, float],
    ) -> dict[str, Any]:
        torch.manual_seed(init_seed)
        gen = torch.Generator(device="cpu").manual_seed(init_seed)
        mod = ControlledFullCkptTransformer()
        ptr_info = count_unique_params_by_data_ptr(mod)
        if int(ptr_info["unique_params_by_data_ptr"]) > COHORT_C1_MAX_UNIQUE_PARAMS:
            raise RuntimeError(
                f"Cohort C1 subject {subj_id} exceeds {COHORT_C1_MAX_UNIQUE_PARAMS} params!"
            )

        x_tr = torch.randint(0, mod.vocab_size, (256, mod.max_seq_len), generator=gen)
        x_tr[:64, 0] = torch.randint(0, 12, (64,), generator=gen)
        x_tr[64:, 0] = torch.randint(12, mod.vocab_size, (192,), generator=gen)
        y_probs = _cohort_c1_teacher_target_probs(x_tr, coords[0], coords[1], coords[2])

        opt = torch.optim.AdamW(mod.parameters(), lr=1.2e-2, weight_decay=1e-3)
        mod.train()
        for _ in range(train_steps):
            opt.zero_grad()
            log_p = F.log_softmax(mod(x_tr), dim=-1)
            loss = -(y_probs * log_p).sum(dim=-1).mean()
            loss.backward()
            opt.step()
        mod.eval()
        for p in mod.parameters():
            p.requires_grad_(False)
        tag_fp32_reference_subject(mod)
        return {
            "author_lineage": lineage_author,
            "coords_uvs": coords,
            "init_seed": init_seed,
            "model_fp32": mod,
            "role": role,
            "subject_id": subj_id,
            "unique_params_by_data_ptr": int(ptr_info["unique_params_by_data_ptr"]),
        }

    train_subjects = [
        _fit_one_subject(
            f"c1_train_cal_{i:02d}",
            "train_cal",
            f"c1_author_train_{i:02d}",
            11_000 + i * 37,
            train_grid[i],
        )
        for i in range(n_train_cal)
    ]
    dev_subjects = [
        _fit_one_subject(
            f"c1_dev_val_{j:02d}",
            "dev_val",
            f"c1_author_dev_{j:02d}",
            29_000 + j * 53,
            dev_grid[j],
        )
        for j in range(n_dev_val)
    ]

    # Verify independent SGD gauges: trunk + embeddings + head weights all differ pairwise
    w_emb_0 = train_subjects[0]["model_fp32"].tok_emb.weight
    w_trk_0 = train_subjects[0]["model_fp32"].blocks[0].q_proj.weight
    w_hd_0 = train_subjects[0]["model_fp32"].head.weight
    for other in [*train_subjects[1:], *dev_subjects]:
        m_o = other["model_fp32"]
        if (
            torch.allclose(w_emb_0, m_o.tok_emb.weight)
            or torch.allclose(w_trk_0, m_o.blocks[0].q_proj.weight)
            or torch.allclose(w_hd_0, m_o.head.weight)
        ):
            raise RuntimeError(
                f"Cohort C1 subject {other['subject_id']} shares trunk/embedding/head weights!"
            )

    train_authors = {s["author_lineage"] for s in train_subjects}
    dev_authors = {s["author_lineage"] for s in dev_subjects}
    if train_authors & dev_authors:
        raise RuntimeError("Author/lineage overlap in Cohort C1!")

    return {
        "dev_val_subjects": dev_subjects,
        "train_cal_subjects": train_subjects,
        "unique_params_per_subject": train_subjects[0]["unique_params_by_data_ptr"],
        "zero_author_overlap_verified": True,
    }


def _subject_probs_fp64(subject_mod: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        logits = subject_mod(inputs).to(torch.float64)
        return torch.exp(F.log_softmax(logits, dim=-1))


def _subject_signature_fp32(subject_mod: nn.Module, probe_inputs: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        logits = subject_mod(probe_inputs).to(torch.float32)
        probs = torch.softmax(logits, dim=-1)
        return probs.reshape(-1).detach().cpu()


class BehavioralSurfaceMetaNet(nn.Module):
    """Gauge-invariant behavioral signature -> target behavioral logit surface meta-network."""

    def __init__(self, in_dim: int, hidden_width: int, out_dim: int) -> None:
        super().__init__()
        self.enc_fc1 = nn.Linear(in_dim, hidden_width)
        self.enc_ln = nn.LayerNorm(hidden_width)
        self.dec_fc2 = nn.Linear(hidden_width, out_dim)

    def encode(self, sig: torch.Tensor) -> torch.Tensor:
        work_dt = self.enc_fc1.weight.dtype
        h = F.silu(self.enc_ln(self.enc_fc1(sig.to(work_dt))))
        return h.to(torch.float32)

    def forward(self, sig: torch.Tensor) -> torch.Tensor:
        work_dt = self.enc_fc1.weight.dtype
        h = F.silu(self.enc_ln(self.enc_fc1(sig.to(work_dt))))
        return self.dec_fc2(h).to(torch.float32)


def _compile_source_local_multilayer_edit(
    source_fp32: ControlledFullCkptTransformer,
    target_opt_probs_fp64: torch.Tensor,
    p_opt: torch.Tensor,
    p_val: torch.Tensor,
    *,
    lora_rank: int = 4,
    ridge_lam: float = 0.25,
) -> tuple[ControlledFullCkptTransformer, dict[str, torch.Tensor]]:
    """Compile a gauge-equivariant source-local trunk (`-G^T A` SVD_r) + dual-Gram readout edit.

    Respects `OBS-018` / `OBS-021`: operates strictly in `source_fp32`'s own local
    activation and backpropagated Jacobian frame without cross-lineage raw-weight bases.
    """
    edited = copy.deepcopy(source_fp32).to(device="cpu", dtype=torch.float32)
    edited.eval()

    is_prot_opt = p_opt[:, 0] < 12
    with torch.no_grad():
        src_opt_probs = _subject_probs_fp64(edited, p_opt)
    blended_target = torch.where(
        is_prot_opt.unsqueeze(1), src_opt_probs, target_opt_probs_fp64
    )
    centered_target_logits = torch.log(blended_target.clamp_min(1e-7))
    centered_target_logits = centered_target_logits - centered_target_logits.mean(
        dim=-1, keepdim=True
    )

    # 1. Capture local trunk `ffn_out` input activations `A` and output-gradient `G` (`-G^T A`)
    last_blk = edited.blocks[-1]
    assert isinstance(last_blk, ControlledTransformerBlock)
    captured_a: list[torch.Tensor] = []
    captured_g: list[torch.Tensor] = []

    def _fwd_hook(_m: nn.Module, inp: tuple[Any, ...], _out: Any) -> None:
        captured_a.append(inp[0].detach().to(torch.float64))

    def _bwd_hook(_m: nn.Module, _gin: Any, gout: tuple[Any, ...]) -> None:
        captured_g.append(gout[0].detach().to(torch.float64))

    hf = last_blk.ffn_out.register_forward_hook(_fwd_hook)
    hb = last_blk.ffn_out.register_full_backward_hook(_bwd_hook)
    try:
        for p in edited.parameters():
            p.requires_grad_(False)
        last_blk.ffn_in.weight.requires_grad_(True)
        last_blk.ffn_out.weight.requires_grad_(True)
        logits_opt = edited(p_opt)
        log_p = F.log_softmax(logits_opt, dim=-1)
        kl_loss = -(blended_target.to(torch.float32) * log_p).sum(dim=-1).mean()
        kl_loss.backward()
    finally:
        hf.remove()
        hb.remove()
        edited.zero_grad(set_to_none=True)
        for p in edited.parameters():
            p.requires_grad_(False)

    a_tok = captured_a[0].reshape(-1, int(last_blk.ffn_out.in_features))
    g_tok = captured_g[0].reshape(-1, int(last_blk.ffn_out.out_features))
    neg_gt_a = -(g_tok.transpose(0, 1) @ a_tok) / float(max(1, int(p_opt.shape[0])))
    u_svd, s_svd, vh_svd = torch.linalg.svd(neg_gt_a, full_matrices=False)
    r_eff = min(lora_rank, int(s_svd.numel()))
    low_rank_dir = (u_svd[:, :r_eff] * s_svd[:r_eff]) @ vh_svd[:r_eff, :]
    dir_norm = float(torch.linalg.norm(low_rank_dir).item())
    trunk_step = 0.12 / max(dir_norm, 1e-6)
    dw_trunk = (trunk_step * low_rank_dir).to(torch.float32)

    # Validate trunk step vs 0-trunk step on P_val (protected preservation check)
    is_prot_val = p_val[:, 0] < 12
    src_val_probs = _subject_probs_fp64(source_fp32, p_val)

    with torch.no_grad():
        last_blk.ffn_out.weight.add_(dw_trunk)
        _, h_opt_after = edited.forward_with_penultimate(p_opt)

    h_opt_64 = h_opt_after.detach().to(torch.float64)
    w0_64 = edited.head.weight.detach().to(torch.float64)
    b0_64 = (
        edited.head.bias.detach().to(torch.float64)
        if edited.head.bias is not None
        else torch.zeros(edited.num_classes, dtype=torch.float64)
    )
    base_centered = (h_opt_64 @ w0_64.transpose(0, 1) + b0_64)
    base_centered = base_centered - base_centered.mean(dim=-1, keepdim=True)
    residual_y = centered_target_logits - base_centered

    head_sol = solve_dual_gram_ridge_head(
        h_opt_64,
        residual_y,
        base_feature_ridge=ridge_lam,
        bias_ridge=ridge_lam,
    )
    dw_head = head_sol.delta_weight.to(torch.float32)
    db_head = head_sol.delta_bias.to(torch.float32)

    with torch.no_grad():
        edited.head.weight.add_(dw_head)
        if edited.head.bias is not None:
            edited.head.bias.add_(db_head)

    if bool(is_prot_val.any()):
        ed_val_probs = _subject_probs_fp64(edited, p_val)
        prot_val_tv = full_total_variation(
            src_val_probs[is_prot_val], ed_val_probs[is_prot_val]
        )
        if prot_val_tv > 0.12:
            # Dampen update deterministically on P_val step-control
            with torch.no_grad():
                last_blk.ffn_out.weight.sub_(0.5 * dw_trunk)
                edited.head.weight.sub_(0.5 * dw_head)
                if edited.head.bias is not None:
                    edited.head.bias.sub_(0.5 * db_head)
            dw_trunk = 0.5 * dw_trunk
            dw_head = 0.5 * dw_head
            db_head = 0.5 * db_head

    tag_fp32_reference_subject(edited)
    deltas = {
        "blocks.1.ffn_out.weight": dw_trunk,
        "head.bias": db_head,
        "head.weight": dw_head,
    }
    return edited, deltas


def _measure_optimizer_state_bytes(
    params: Sequence[nn.Parameter],
    optimizer: torch.optim.Optimizer,
) -> int:
    total = 0
    for p in params:
        total += int(p.numel()) * int(p.element_size())
        if p.grad is not None:
            total += int(p.grad.numel()) * int(p.grad.element_size())
    for state in optimizer.state.values():
        if isinstance(state, Mapping):
            for sv in state.values():
                if isinstance(sv, torch.Tensor):
                    total += int(sv.numel()) * int(sv.element_size())
    return total


def run_crossed_3x4_full_ckpt_efficiency_grid(
    *,
    cohort_id: str,
    train_subjects: Sequence[Mapping[str, Any]],
    unseen_fp32_dev_subjects: Sequence[Mapping[str, Any]],
    banks: FourRoleProbeBanks,
    primary_meta_hidden: int = 64,
    meta_epochs: int = 90,
) -> dict[str, Any]:
    """Run crossed `3 x 4` full-checkpoint training-subject x deployed-meta precision grid + `0.5x` control."""
    isolation_audit = verify_four_role_probe_isolation(banks)
    n_train = len(train_subjects)
    n_dev = len(unseen_fp32_dev_subjects)
    if n_train < 4 or n_dev < 4:
        raise ValueError("Need >= 4 train_cal and >= 4 unseen dev_val subjects.")

    for s in [*train_subjects, *unseen_fp32_dev_subjects]:
        tag_fp32_reference_subject(s["model_fp32"])

    num_cls = int(train_subjects[0]["model_fp32"].num_classes)
    in_sig_dim = int(banks.p_enc_gallery.shape[0]) * num_cls
    out_opt_dim = int(banks.p_opt.shape[0]) * num_cls

    # Precompute unseen FP32 evaluation ground-truth & independent query signatures (`P_enc_query`)
    # strictly OUTSIDE the training guard!
    all_fp32_gallery_mods = [
        s["model_fp32"] for s in [*train_subjects, *unseen_fp32_dev_subjects]
    ]
    fp32_gallery_sigs = torch.stack(
        [_subject_signature_fp32(m, banks.p_enc_gallery) for m in all_fp32_gallery_mods],
        dim=0,
    )
    unseen_fp32_query_sigs = torch.stack(
        [
            _subject_signature_fp32(s["model_fp32"], banks.p_enc_query)
            for s in unseen_fp32_dev_subjects
        ],
        dim=0,
    )
    unseen_fp32_eval_probs = [
        _subject_probs_fp64(s["model_fp32"], banks.d_eval_dev)
        for s in unseen_fp32_dev_subjects
    ]

    def _run_capacity_family(
        hidden_width: int,
        capacity_tag: str,
        meta_precisions: Sequence[tuple[str, str]],
    ) -> list[dict[str, Any]]:
        cells: list[dict[str, Any]] = []
        ref_tv: np.ndarray | None = None
        ref_kl: np.ndarray | None = None
        ref_hit: np.ndarray | None = None
        ref_wall_ms = 0.0
        ref_peak_mem = 0
        ref_subj_bytes = 0

        train_arms = (
            ("train_FP32_full_subjects", "FP32", False),
            ("train_INT8_full_subjects_only", "INT8_per_channel_sym", True),
            ("train_INT4_full_subjects_only", "INT4_group64_sym", True),
        )

        for train_arm_id, subj_scheme, forbid_fp32 in train_arms:
            # 1. Quantize full checkpoints (`Embeddings + Trunk + Head`) & measure wall-clock + bytes
            t_q0 = time.perf_counter()
            active_train_mods: list[nn.Module] = []
            subj_audits: list[dict[str, Any]] = []
            total_subj_payload_bytes = 0
            for s in train_subjects:
                q_m, q_aud = quantize_full_module_with_audit(
                    s["model_fp32"],
                    subj_scheme,
                    forward_dtype="FP32" if subj_scheme == "FP32" else "BF16",
                )
                active_train_mods.append(q_m)
                subj_audits.append(q_aud)
                total_subj_payload_bytes += int(
                    q_aud["exact_serialized_total_payload_bytes"]
                )
            quant_and_pack_ms = (time.perf_counter() - t_q0) * 1000.0

            # Watch ALL FP32 subjects + ALL active quantized subjects to guarantee 0 FP32 leaks!
            watched: list[nn.Module] = [*all_fp32_gallery_mods, *active_train_mods]

            with ZeroFp32SubjectForwardGuard(
                watched, forbid_fp32_subject_forwards=forbid_fp32
            ) as guard:
                # 2. End-to-end full-checkpoint behavioral signature & target forwards
                t_fwd0 = time.perf_counter()
                tr_sigs: list[torch.Tensor] = []
                tr_opt_targets: list[torch.Tensor] = []
                tr_val_targets: list[torch.Tensor] = []
                for q_m in active_train_mods:
                    tr_sigs.append(_subject_signature_fp32(q_m, banks.p_enc_gallery))
                    p_opt_q = _subject_probs_fp64(q_m, banks.p_opt).to(torch.float32)
                    p_val_q = _subject_probs_fp64(q_m, banks.p_val).to(torch.float32)
                    tr_opt_targets.append(p_opt_q)
                    tr_val_targets.append(p_val_q)
                x_sig_mat = torch.stack(tr_sigs, dim=0)
                y_opt_mat = torch.stack(tr_opt_targets, dim=0)
                _ = torch.stack(tr_val_targets, dim=0)
                sig_fwd_ms = (time.perf_counter() - t_fwd0) * 1000.0

                # 3. Meta-encoder / behavioral predictor optimization
                t_opt0 = time.perf_counter()
                torch.manual_seed(DETERMINISTIC_LANE_C_SEED + hidden_width)
                meta_net = BehavioralSurfaceMetaNet(
                    in_sig_dim, hidden_width, out_opt_dim
                )
                opt_meta = torch.optim.AdamW(
                    meta_net.parameters(), lr=1.5e-2, weight_decay=1e-3
                )
                meta_net.train()
                for _ in range(meta_epochs):
                    opt_meta.zero_grad()
                    pred_flat = meta_net(x_sig_mat).view(
                        n_train, int(banks.p_opt.shape[0]), num_cls
                    )
                    log_pred = F.log_softmax(pred_flat, dim=-1)
                    loss = -(y_opt_mat * log_pred).sum(dim=-1).mean()
                    loss.backward()
                    opt_meta.step()
                meta_net.eval()
                opt_state_bytes = _measure_optimizer_state_bytes(
                    list(meta_net.parameters()), opt_meta
                )
                for mp in meta_net.parameters():
                    mp.requires_grad_(False)
                meta_fit_ms = (time.perf_counter() - t_opt0) * 1000.0

                if forbid_fp32 and (
                    guard.fp32_subject_forwards_during_training != 0
                    or guard.fp32_submodule_forwards_during_training != 0
                ):
                    raise RuntimeError(
                        f"FP32 forward leak in {train_arm_id}: "
                        f"root={guard.fp32_subject_forwards_during_training}, "
                        f"sub={guard.fp32_submodule_forwards_during_training}"
                    )
                fp32_fwds_recorded = guard.fp32_subject_forwards_during_training
                quant_fwds_recorded = guard.quantized_subject_forwards_during_training

            sig_cache_bytes = int(
                x_sig_mat.numel() * 4 + y_opt_mat.numel() * 4
            )
            peak_working_memory_bytes = int(
                total_subj_payload_bytes + opt_state_bytes + sig_cache_bytes
            )

            for meta_tag, meta_scheme in meta_precisions:
                t_deq0 = time.perf_counter()
                q_meta, meta_aud = quantize_full_module_with_audit(
                    meta_net,
                    meta_scheme,
                    forward_dtype="FP32" if meta_scheme == "FP32" else "BF16",
                )
                meta_pack_deq_ms = (time.perf_counter() - t_deq0) * 1000.0
                total_wall_ms = (
                    quant_and_pack_ms + meta_pack_deq_ms + sig_fwd_ms + meta_fit_ms
                )

                # Zero-shot evaluation on unseen author/lineage-disjoint FP32 `dev_val` subjects
                with torch.no_grad():
                    assert isinstance(q_meta, BehavioralSurfaceMetaNet)
                    gal_latents = F.normalize(q_meta.encode(fp32_gallery_sigs), dim=-1)
                    qry_latents = F.normalize(
                        q_meta.encode(unseen_fp32_query_sigs), dim=-1
                    )
                    pred_opt_logits = q_meta(unseen_fp32_query_sigs).view(
                        n_dev, int(banks.p_opt.shape[0]), num_cls
                    )
                    pred_opt_probs = torch.softmax(
                        pred_opt_logits.to(torch.float64), dim=-1
                    )

                per_dev_tv: list[float] = []
                per_dev_kl: list[float] = []
                per_dev_hit: list[float] = []

                for u_idx in range(n_dev):
                    src_idx = (u_idx + 1) % n_dev
                    src_mod_fp32 = unseen_fp32_dev_subjects[src_idx]["model_fp32"]
                    assert isinstance(src_mod_fp32, ControlledFullCkptTransformer)
                    compiled_mod, _ = _compile_source_local_multilayer_edit(
                        src_mod_fp32,
                        pred_opt_probs[u_idx],
                        banks.p_opt,
                        banks.p_val,
                    )
                    p_compiled_eval = _subject_probs_fp64(compiled_mod, banks.d_eval_dev)
                    p_true_eval = unseen_fp32_eval_probs[u_idx]
                    per_dev_tv.append(full_total_variation(p_true_eval, p_compiled_eval))
                    per_dev_kl.append(forward_kl_nats(p_true_eval, p_compiled_eval))

                    sims = (
                        qry_latents[u_idx : u_idx + 1] @ gal_latents.transpose(0, 1)
                    ).squeeze(0)
                    hit_cred, _ = all_candidate_tie_aware_argmax_credit(
                        sims, n_train + u_idx
                    )
                    per_dev_hit.append(hit_cred)

                arr_tv = np.asarray(per_dev_tv, dtype=np.float64)
                arr_kl = np.asarray(per_dev_kl, dtype=np.float64)
                arr_hit = np.asarray(per_dev_hit, dtype=np.float64)

                if (
                    train_arm_id == "train_FP32_full_subjects"
                    and meta_tag == "meta_FP32"
                ):
                    ref_tv = arr_tv
                    ref_kl = arr_kl
                    ref_hit = arr_hit
                    ref_wall_ms = total_wall_ms
                    ref_peak_mem = peak_working_memory_bytes
                    ref_subj_bytes = total_subj_payload_bytes

                assert ref_tv is not None
                assert ref_kl is not None
                assert ref_hit is not None

                rng_boot = np.random.default_rng(DETERMINISTIC_LANE_C_SEED + 909)
                boot_ix = rng_boot.integers(0, n_dev, size=(4000, n_dev))
                diff_tv = (arr_tv - ref_tv)[boot_ix].mean(axis=1)
                diff_kl = (arr_kl - ref_kl)[boot_ix].mean(axis=1)
                diff_hit = (arr_hit - ref_hit)[boot_ix].mean(axis=1)

                tv_ucb95 = float(np.quantile(diff_tv, 0.95))
                kl_ucb95 = float(np.quantile(diff_kl, 0.95))
                hit_lcb95 = float(np.quantile(diff_hit, 0.05))

                ni_pass = bool(
                    tv_ucb95 <= LANE_C_NON_INFERIORITY_MARGINS["max_tv_diff_ucb95"] + 1e-9
                    and kl_ucb95
                    <= LANE_C_NON_INFERIORITY_MARGINS["max_kl_diff_ucb95_nats"] + 1e-9
                    and hit_lcb95
                    >= LANE_C_NON_INFERIORITY_MARGINS["min_retrieval_diff_lcb95"] - 1e-9
                )
                subj_byte_ratio = float(ref_subj_bytes) / float(
                    max(1, total_subj_payload_bytes)
                )
                reduced_time_or_mem = bool(
                    total_wall_ms < ref_wall_ms - 1e-6
                    or peak_working_memory_bytes < ref_peak_mem
                )

                if (
                    train_arm_id == "train_FP32_full_subjects"
                    and meta_tag == "meta_FP32"
                ):
                    verdict = "FP32_FULL_CKPT_REFERENCE"
                elif ni_pass and reduced_time_or_mem:
                    verdict = "TRAINING_EFFICIENCY_CONFIRMED"
                elif ni_pass and subj_byte_ratio >= 3.0:
                    verdict = "STORAGE_COMPRESSION_PASS_ONLY"
                elif ni_pass:
                    verdict = "QUALITY_NON_INFERIOR_NO_RESOURCE_GAIN"
                else:
                    verdict = "QUALITY_NON_INFERIORITY_FAIL"

                sample_aud = subj_audits[0]
                cells.append(
                    {
                        "capacity_arm": capacity_tag,
                        "cohort_id": cohort_id,
                        "converted_fraction_of_unique_params": sample_aud[
                            "converted_fraction_of_unique_params"
                        ],
                        "converted_tensor_count_per_subject": sample_aud[
                            "converted_tensor_count"
                        ],
                        "deployed_meta_precision": meta_tag,
                        "deployed_meta_serialized_bytes": int(
                            meta_aud["exact_serialized_total_payload_bytes"]
                        ),
                        "end_to_end_signature_forward_wall_clock_ms": round(
                            sig_fwd_ms, 3
                        ),
                        "endpoint_scope": (
                            "TRUE_FULL_CHECKPOINT_EMB_TRUNK_HEAD_AUTHOR_DISJOINT_FP32_TRANSFER"
                        ),
                        "fp32_subject_forwards_during_training": fp32_fwds_recorded,
                        "full_ckpt_quantization_wall_clock_ms": round(
                            quant_and_pack_ms, 3
                        ),
                        "kl_diff_ucb95_nats": round(kl_ucb95, 6),
                        "optimizer_and_meta_fit_wall_clock_ms": round(meta_fit_ms, 3),
                        "optimizer_state_bytes": opt_state_bytes,
                        "packing_and_dequantization_wall_clock_ms": round(
                            meta_pack_deq_ms, 3
                        ),
                        "peak_memory_bytes": peak_working_memory_bytes,
                        "quality_non_inferiority_passed": ni_pass,
                        "quantized_subject_forwards_during_training": quant_fwds_recorded,
                        "retrieval_diff_lcb95": round(hit_lcb95, 6),
                        "sealed_test_looks_executed": 0,
                        "serialized_subject_checkpoint_plus_scale_bytes": (
                            total_subj_payload_bytes
                        ),
                        "subject_byte_compression_ratio_vs_fp32": round(
                            subj_byte_ratio, 4
                        ),
                        "subject_forward_arithmetic_dtype": sample_aud[
                            "forward_arithmetic_dtype"
                        ],
                        "total_end_to_end_training_wall_clock_ms": round(
                            total_wall_ms, 3
                        ),
                        "train_subject_arm": train_arm_id,
                        "tv_diff_ucb95": round(tv_ucb95, 6),
                        "unseen_fp32_edit_kl_nats": round(float(arr_kl.mean()), 6),
                        "unseen_fp32_edit_tv": round(float(arr_tv.mean()), 6),
                        "unseen_fp32_retrieval_top1": round(float(arr_hit.mean()), 6),
                        "verdict": verdict,
                    }
                )
        return cells

    primary_precisions = (
        ("meta_FP32", "FP32"),
        ("meta_BF16", "BF16"),
        ("meta_INT8", "INT8_per_channel_sym"),
        ("meta_INT4", "INT4_group64_sym"),
    )
    half_cap_precisions = (
        ("meta_FP32", "FP32"),
        ("meta_INT8", "INT8_per_channel_sym"),
        ("meta_INT4", "INT4_group64_sym"),
    )

    primary_3x4 = _run_capacity_family(
        primary_meta_hidden, "1p0x_primary", primary_precisions
    )
    half_cap = _run_capacity_family(
        max(8, primary_meta_hidden // 2),
        "0p5x_smaller_meta_capacity",
        half_cap_precisions,
    )
    return {
        "cohort_id": cohort_id,
        "four_role_probe_isolation": isolation_audit,
        "half_capacity_0p5x_cells": half_cap,
        "non_inferiority_margins": dict(LANE_C_NON_INFERIORITY_MARGINS),
        "primary_3x4_cells": primary_3x4,
        "sealed_test_looks_executed": 0,
    }


def _flatten_full_ckpt_params(mod: nn.Module) -> torch.Tensor:
    vecs = [
        p.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
        for _n, p in sorted(mod.named_parameters())
    ]
    return torch.cat(vecs, dim=0)


def _dsprobe_chunk_sketch(
    mod: nn.Module, origin_flat: torch.Tensor, chunk_size: int = 256
) -> torch.Tensor:
    """Origin-anchored fixed-chunk weight summary (mean, std, L2, max-abs per chunk)."""
    delta = _flatten_full_ckpt_params(mod) - origin_flat
    rem = int(delta.numel()) % chunk_size
    pad_n = (chunk_size - rem) % chunk_size
    padded = F.pad(delta, (0, pad_n)) if pad_n > 0 else delta
    chunks = padded.view(-1, chunk_size)
    feats = torch.cat(
        [
            chunks.mean(dim=1, keepdim=True),
            chunks.std(dim=1, unbiased=False, keepdim=True),
            torch.linalg.vector_norm(chunks, dim=1, keepdim=True)
            / math.sqrt(float(chunk_size)),
            chunks.abs().amax(dim=1, keepdim=True),
        ],
        dim=1,
    )
    return F.normalize(feats.reshape(-1), dim=0)


def _h_norm_layer_profile_sketch(
    mod: nn.Module, probe_inputs: torch.Tensor
) -> torch.Tensor:
    """Activation-covariance H-norm per-layer energy profile `||W_l H_l^T||_F / sqrt(n)`."""
    energies: list[float] = []
    handles: list[Any] = []

    for sub in mod.modules():
        if isinstance(sub, nn.Linear):

            def _lin_hook(_m: nn.Module, _inp: tuple[Any, ...], out: Any) -> None:
                out_f = out.detach().to(torch.float64)
                n_rows = max(1, int(out_f.numel() // max(1, int(out_f.shape[-1]))))
                energies.append(float(torch.linalg.norm(out_f).item()) / math.sqrt(n_rows))

            handles.append(sub.register_forward_hook(_lin_hook))
    try:
        with torch.no_grad():
            _ = mod(probe_inputs)
    finally:
        for h in handles:
            h.remove()
    vec = torch.tensor(energies, dtype=torch.float32)
    return F.normalize(vec - vec.mean(), dim=0)


def evaluate_full_ckpt_multi_precision_retrieval(
    *,
    train_subjects: Sequence[Mapping[str, Any]],
    unseen_fp32_dev_subjects: Sequence[Mapping[str, Any]],
    banks: FourRoleProbeBanks,
) -> dict[str, Any]:
    """Compare Wave-7 #75 code-match, ProbeX, DSProbe, H-norm, & MUAT behavioral probing across precisions."""
    verify_four_role_probe_isolation(banks)
    n_train = len(train_subjects)
    n_unseen = len(unseen_fp32_dev_subjects)
    all_gallery_mods = [
        s["model_fp32"] for s in [*train_subjects, *unseen_fp32_dev_subjects]
    ]
    n_gallery = len(all_gallery_mods)
    chance = 1.0 / float(n_gallery)

    origin_flat = torch.stack(
        [_flatten_full_ckpt_params(s["model_fp32"]) for s in train_subjects], dim=0
    ).mean(dim=0)

    gal_probex_mat = F.normalize(
        torch.stack(
            [_flatten_full_ckpt_params(m) - origin_flat for m in all_gallery_mods],
            dim=0,
        ),
        dim=-1,
    )
    gal_dsprobe_mat = torch.stack(
        [_dsprobe_chunk_sketch(m, origin_flat) for m in all_gallery_mods], dim=0
    )
    gal_hnorm_mat = torch.stack(
        [
            _h_norm_layer_profile_sketch(m, banks.p_enc_gallery)
            for m in all_gallery_mods
        ],
        dim=0,
    )
    raw_gal_sigs = torch.stack(
        [_subject_signature_fp32(m, banks.p_enc_gallery) for m in all_gallery_mods],
        dim=0,
    )
    sig_center = raw_gal_sigs[:n_train].mean(dim=0, keepdim=True)
    gal_muat_mat = F.normalize(raw_gal_sigs - sig_center, dim=-1)

    unseen_fp32_eval_probs = [
        _subject_probs_fp64(s["model_fp32"], banks.d_eval_dev)
        for s in unseen_fp32_dev_subjects
    ]

    rows: list[dict[str, Any]] = []
    for scheme in (
        "FP32",
        "BF16",
        "INT8_per_channel_sym",
        "INT4_group64_sym",
        "NF4_group64",
        "INT2_group64",
    ):
        gal_code_blobs = [
            quantize_full_module_with_audit(
                m,
                scheme,
                forward_dtype="FP32" if scheme == "FP32" else "BF16",
            )[1]["packed_checkpoint_code_blob"]
            for m in all_gallery_mods
        ]

        code_hits: list[float] = []
        code_mults: list[int] = []
        probex_hits: list[float] = []
        probex_gauge_blind_hits: list[float] = []
        dsprobe_hits: list[float] = []
        hnorm_hits: list[float] = []
        muat_hits: list[float] = []
        muat_gauge_blind_hits: list[float] = []
        knn_overlaps: list[float] = []
        func_tvs: list[float] = []
        byte_ratios: list[float] = []

        for u_idx, subj in enumerate(unseen_fp32_dev_subjects):
            true_g_idx = n_train + u_idx
            fp32_m = subj["model_fp32"]
            q_m, q_aud = quantize_full_module_with_audit(
                fp32_m,
                scheme,
                forward_dtype="FP32" if scheme == "FP32" else "BF16",
            )
            byte_ratios.append(float(q_aud["byte_compression_ratio_vs_fp32"]))

            # (i) Wave-7 #75 known-quantizer requantization full-checkpoint code-match (`1 / k` credit)
            c_cred, c_mult = all_candidate_code_match_credit(
                gal_code_blobs, q_aud["packed_checkpoint_code_blob"], true_g_idx
            )
            code_hits.append(c_cred)
            code_mults.append(c_mult)

            # (ii-a) Raw-weight ProbeX cosine (aligned init index vs hidden-permutation gauge blinded)
            q_vec = F.normalize(
                (_flatten_full_ckpt_params(q_m) - origin_flat).unsqueeze(0), dim=-1
            )
            sim_px = (q_vec @ gal_probex_mat.transpose(0, 1)).squeeze(0)
            px_cred, _ = all_candidate_tie_aware_argmax_credit(sim_px, true_g_idx)
            probex_hits.append(px_cred)

            # Gauge-blinded unseen twin (`OBS-013` / `OBS-018`)
            assert isinstance(fp32_m, ControlledFullCkptTransformer)
            perm_fp32 = apply_exact_hidden_permutation_gauge(
                fp32_m, seed=70_000 + u_idx
            )
            q_perm, _ = quantize_full_module_with_audit(
                perm_fp32,
                scheme,
                forward_dtype="FP32" if scheme == "FP32" else "BF16",
            )
            qp_vec = F.normalize(
                (_flatten_full_ckpt_params(q_perm) - origin_flat).unsqueeze(0), dim=-1
            )
            sim_px_gb = (qp_vec @ gal_probex_mat.transpose(0, 1)).squeeze(0)
            px_gb_cred, _ = all_candidate_tie_aware_argmax_credit(sim_px_gb, true_g_idx)
            probex_gauge_blind_hits.append(px_gb_cred)

            # (ii-b) DSProbe origin-anchored weight chunk probe
            ds_vec = _dsprobe_chunk_sketch(q_m, origin_flat).unsqueeze(0)
            sim_ds = (ds_vec @ gal_dsprobe_mat.transpose(0, 1)).squeeze(0)
            ds_cred, _ = all_candidate_tie_aware_argmax_credit(sim_ds, true_g_idx)
            dsprobe_hits.append(ds_cred)

            # (ii-c) H-norm activation-weighted layer-chunk probe (on disjoint `P_enc_query`!)
            hn_vec = _h_norm_layer_profile_sketch(q_m, banks.p_enc_query).unsqueeze(0)
            sim_hn = (hn_vec @ gal_hnorm_mat.transpose(0, 1)).squeeze(0)
            hn_cred, _ = all_candidate_tie_aware_argmax_credit(sim_hn, true_g_idx)
            hnorm_hits.append(hn_cred)

            # (iii) MUAT end-to-end behavioral probe on strictly disjoint `P_enc_query`!
            q_sig = F.normalize(
                _subject_signature_fp32(q_m, banks.p_enc_query).unsqueeze(0)
                - sig_center,
                dim=-1,
            )
            sim_muat = (q_sig @ gal_muat_mat.transpose(0, 1)).squeeze(0)
            muat_cred, _ = all_candidate_tie_aware_argmax_credit(sim_muat, true_g_idx)
            muat_hits.append(muat_cred)

            q_perm_sig = F.normalize(
                _subject_signature_fp32(q_perm, banks.p_enc_query).unsqueeze(0)
                - sig_center,
                dim=-1,
            )
            sim_muat_gb = (q_perm_sig @ gal_muat_mat.transpose(0, 1)).squeeze(0)
            muat_gb_cred, _ = all_candidate_tie_aware_argmax_credit(
                sim_muat_gb, true_g_idx
            )
            muat_gauge_blind_hits.append(muat_gb_cred)

            # Alias/self-removed k=3 behavioral neighbor preservation
            ref_row = (
                gal_muat_mat[true_g_idx : true_g_idx + 1]
                @ gal_muat_mat.transpose(0, 1)
            ).squeeze(0)
            ref_row[true_g_idx] = -2.0
            q_row_noself = sim_muat.clone()
            q_row_noself[true_g_idx] = -2.0
            k_nn = min(3, n_gallery - 1)
            top_ref = set(torch.topk(ref_row, k=k_nn).indices.tolist())
            top_q = set(torch.topk(q_row_noself, k=k_nn).indices.tolist())
            knn_overlaps.append(float(len(top_ref & top_q)) / float(k_nn))

            p_q_eval = _subject_probs_fp64(q_m, banks.d_eval_dev)
            func_tvs.append(full_total_variation(unseen_fp32_eval_probs[u_idx], p_q_eval))

        rows.append(
            {
                "alias_removed_k3_neighbor_overlap": round(
                    float(np.mean(knn_overlaps)), 6
                ),
                "dsprobe_origin_chunk_top1": round(float(np.mean(dsprobe_hits)), 6),
                "full_ckpt_byte_compression_ratio": round(
                    float(np.mean(byte_ratios)), 4
                ),
                "functional_tv_vs_fp32_full_ckpt": round(float(np.mean(func_tvs)), 6),
                "gallery_candidates": n_gallery,
                "h_norm_layer_chunk_top1": round(float(np.mean(hnorm_hits)), 6),
                "known_quantizer_code_match_top1": round(float(np.mean(code_hits)), 6),
                "mean_code_collision_multiplicity": round(
                    float(np.mean(code_mults)), 4
                ),
                "metadata_shape_chance": round(chance, 6),
                "muat_behavioral_gauge_blinded_top1": round(
                    float(np.mean(muat_gauge_blind_hits)), 6
                ),
                "muat_behavioral_probe_top1": round(float(np.mean(muat_hits)), 6),
                "probex_raw_weight_aligned_top1": round(
                    float(np.mean(probex_hits)), 6
                ),
                "probex_raw_weight_gauge_blinded_top1": round(
                    float(np.mean(probex_gauge_blind_hits)), 6
                ),
                "quant_scheme": scheme,
                "unseen_queries": n_unseen,
            }
        )

    return {
        "disjoint_gallery_rows": int(banks.p_enc_gallery.shape[0]),
        "disjoint_query_rows": int(banks.p_enc_query.shape[0]),
        "retrieval_by_precision": rows,
        "sealed_test_looks_executed": 0,
    }


class UnmergedQuantizedAdapterLinear(nn.Module):
    """QLoRA-style unmerged frozen quantized base `Q(W)` + FP16 weight/bias delta branch."""

    def __init__(
        self,
        frozen_quant_linear: nn.Linear,
        delta_w_fp16: torch.Tensor,
        delta_b_fp16: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.frozen_quant_linear = frozen_quant_linear
        self.register_buffer(
            "delta_w_fp16", delta_w_fp16.detach().to(torch.float16).contiguous()
        )
        self.register_buffer(
            "delta_b_fp16",
            delta_b_fp16.detach().to(torch.float16).contiguous()
            if delta_b_fp16 is not None
            else None,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.frozen_quant_linear(x)
        dw = self.delta_w_fp16.to(dtype=x.dtype, device=x.device)
        db = (
            self.delta_b_fp16.to(dtype=x.dtype, device=x.device)
            if self.delta_b_fp16 is not None
            else None
        )
        delta_out = F.linear(x, dw, db)
        return base_out + delta_out


def evaluate_multilayer_full_ckpt_7arm_stability(
    *,
    source_subject: Mapping[str, Any],
    target_subject: Mapping[str, Any],
    banks: FourRoleProbeBanks,
) -> list[dict[str, Any]]:
    """Multi-layer full-checkpoint 7-arm post-edit quantization stability (`Trunk + Head`)."""
    verify_four_role_probe_isolation(banks)
    src_mod = source_subject["model_fp32"]
    tgt_mod = target_subject["model_fp32"]
    assert isinstance(src_mod, ControlledFullCkptTransformer)
    assert isinstance(tgt_mod, ControlledFullCkptTransformer)

    p_tgt_opt = _subject_probs_fp64(tgt_mod, banks.p_opt)
    edited_fp32, deltas_32 = _compile_source_local_multilayer_edit(
        src_mod, p_tgt_opt, banks.p_opt, banks.p_val
    )

    # Cast every multi-layer delta (`blocks.1.ffn_out.weight`, `head.weight`, `head.bias`) ONCE to FP16
    dw_trunk_32 = deltas_32["blocks.1.ffn_out.weight"].to(torch.float32)
    dw_head_32 = deltas_32["head.weight"].to(torch.float32)
    db_head_32 = deltas_32["head.bias"].to(torch.float32)

    dw_trunk_16 = dw_trunk_32.to(torch.float16)
    dw_head_16 = dw_head_32.to(torch.float16)
    db_head_16 = db_head_32.to(torch.float16)
    adapter_fp16_bytes = (
        int(dw_trunk_16.numel()) * 2
        + int(dw_head_16.numel()) * 2
        + int(db_head_16.numel()) * 2
    )

    # Arm 2: FP32 base + FP16-cast multi-layer delta control
    mod_w_plus_d16 = copy.deepcopy(src_mod).to(dtype=torch.float32)
    with torch.no_grad():
        blk1 = mod_w_plus_d16.blocks[1]
        assert isinstance(blk1, ControlledTransformerBlock)
        blk1.ffn_out.weight.add_(dw_trunk_16.to(torch.float32))
        mod_w_plus_d16.head.weight.add_(dw_head_16.to(torch.float32))
        if mod_w_plus_d16.head.bias is not None:
            mod_w_plus_d16.head.bias.add_(db_head_16.to(torch.float32))

    is_prot_eval = banks.d_eval_dev[:, 0] < 12
    is_act_eval = ~is_prot_eval
    p_src_eval = _subject_probs_fp64(src_mod, banks.d_eval_dev)
    p_tgt_eval = _subject_probs_fp64(tgt_mod, banks.d_eval_dev)
    y_tgt_top1 = torch.argmax(p_tgt_eval[is_act_eval], dim=-1)

    p_fp32_edit_eval = _subject_probs_fp64(edited_fp32, banks.d_eval_dev)
    dp_fp32_ref = p_fp32_edit_eval[is_act_eval] - p_src_eval[is_act_eval]
    fp32_base_bytes = int(count_unique_params_by_data_ptr(src_mod)["unique_params_by_data_ptr"]) * 4

    results: list[dict[str, Any]] = []
    for scheme in ("INT8_per_channel_sym", "INT4_group64_sym"):
        q_unedited, aud_unedited = quantize_full_module_with_audit(
            src_mod, scheme, forward_dtype="BF16"
        )
        fixed_scales = aud_unedited["fixed_scales_by_canonical_param"]
        base_q_bytes = int(aud_unedited["exact_serialized_total_payload_bytes"])

        # Arm 4: Q(W + 0) fixed-scale idempotence control across ALL converted tensors
        q_zero, aud_zero = quantize_full_module_with_audit(
            src_mod,
            scheme,
            forward_dtype="BF16",
            fixed_scales_by_canonical_param=fixed_scales,
        )
        max_zero_diff = max(
            float((pa.float() - pb.float()).abs().max().item())
            for (_na, pa), (_nb, pb) in zip(
                q_unedited.named_parameters(), q_zero.named_parameters()
            )
        )
        if (
            max_zero_diff != 0.0
            or aud_zero["packed_checkpoint_code_blob"]
            != aud_unedited["packed_checkpoint_code_blob"]
        ):
            raise RuntimeError(f"Multi-layer Q(W + 0) idempotence failed on {scheme}!")

        # Arm 5 & 6: Q(W + Delta16) with fixed scales vs refit scales
        q_fixed, aud_fixed = quantize_full_module_with_audit(
            mod_w_plus_d16,
            scheme,
            forward_dtype="BF16",
            fixed_scales_by_canonical_param=fixed_scales,
        )
        q_refit, aud_refit = quantize_full_module_with_audit(
            mod_w_plus_d16,
            scheme,
            forward_dtype="BF16",
            fixed_scales_by_canonical_param=None,
        )

        # Arm 7: frozen Q(W) + Delta16 unmerged QLoRA-style multi-layer adapter (`Trunk + Head`)
        q_unmerged = copy.deepcopy(q_unedited)
        assert isinstance(q_unmerged, ControlledFullCkptTransformer)
        q_blk1 = q_unmerged.blocks[1]
        assert isinstance(q_blk1, ControlledTransformerBlock)
        q_blk1.ffn_out = UnmergedQuantizedAdapterLinear(  # type: ignore[assignment]
            q_blk1.ffn_out, dw_trunk_16, None
        )
        q_unmerged.head = UnmergedQuantizedAdapterLinear(  # type: ignore[assignment]
            q_unmerged.head, dw_head_16, db_head_16
        )

        p_qw_eval = _subject_probs_fp64(q_unedited, banks.d_eval_dev)

        arm_specs: list[tuple[str, nn.Module, torch.Tensor, int]] = [
            (
                "W_plus_Delta32_fp32_reference",
                edited_fp32,
                p_src_eval,
                fp32_base_bytes,
            ),
            (
                "W_plus_Delta16_cast_only_fp32_base_control",
                mod_w_plus_d16,
                p_src_eval,
                fp32_base_bytes + adapter_fp16_bytes,
            ),
            (
                "Q_W_unedited_quantization_drift_only",
                q_unedited,
                p_qw_eval,
                base_q_bytes,
            ),
            (
                "Q_W_plus_zero_idempotence_control",
                q_zero,
                p_qw_eval,
                base_q_bytes,
            ),
            (
                "Q_W_plus_Delta16_fixed_scales",
                q_fixed,
                p_qw_eval,
                int(aud_fixed["exact_serialized_total_payload_bytes"]),
            ),
            (
                "Q_W_plus_Delta16_probe_refit_scales",
                q_refit,
                p_qw_eval,
                int(aud_refit["exact_serialized_total_payload_bytes"]),
            ),
            (
                "frozen_Q_W_plus_Delta16_qlora_unmerged_adapter",
                q_unmerged,
                p_qw_eval,
                base_q_bytes + adapter_fp16_bytes,
            ),
        ]

        for arm_id, arm_mod, origin_eval_probs, total_bytes in arm_specs:
            p_arm = _subject_probs_fp64(arm_mod, banks.d_eval_dev)
            p_arm_act = p_arm[is_act_eval]
            dp_arm = p_arm_act - origin_eval_probs[is_act_eval]

            effect_gap_tv = float(
                (0.5 * (dp_arm - dp_fp32_ref).abs().sum(dim=-1)).mean().item()
            )
            target_tv_vs_tgt = full_total_variation(p_tgt_eval[is_act_eval], p_arm_act)
            src_tv_vs_tgt = full_total_variation(
                p_tgt_eval[is_act_eval], p_src_eval[is_act_eval]
            )
            target_gain_tv = src_tv_vs_tgt - target_tv_vs_tgt
            kl_vs_fp32_edit = forward_kl_nats(p_fp32_edit_eval[is_act_eval], p_arm_act)
            prot_drift_tv = full_total_variation(
                p_src_eval[is_prot_eval], p_arm[is_prot_eval]
            )

            arm_top1_acc = float(
                (torch.argmax(p_arm_act, dim=-1) == y_tgt_top1)
                .to(torch.float64)
                .mean()
                .item()
            )
            arm_nll = float(
                -torch.log(
                    p_arm_act.gather(1, y_tgt_top1.unsqueeze(1)).clamp_min(1e-12)
                )
                .mean()
                .item()
            )

            results.append(
                {
                    "arm_id": arm_id,
                    "edited_layers": ["blocks.1.ffn_out", "head"],
                    "edit_effect_tv_gap_vs_fp32_edit": round(effect_gap_tv, 6),
                    "kl_vs_fp32_edit_nats": round(kl_vs_fp32_edit, 6),
                    "native_task_nll": round(arm_nll, 6),
                    "native_task_top1_acc": round(arm_top1_acc, 6),
                    "protected_drift_tv": round(prot_drift_tv, 6),
                    "quant_scheme": scheme,
                    "source_subject_id": str(source_subject["subject_id"]),
                    "target_gain_tv": round(target_gain_tv, 6),
                    "target_subject_id": str(target_subject["subject_id"]),
                    "total_serialized_bytes_incl_scales_and_adapter": total_bytes,
                    "zero_delta_idempotence_max_diff": max_zero_diff,
                }
            )
    return results


def _uniform_quant_step(x: torch.Tensor, step: float) -> torch.Tensor:
    return step * torch.floor(x / step + 0.5)


def run_subsecond_multilayer_quantization_falsifiers() -> dict[str, Any]:
    """Execute `<1s` exact numerical/rational multi-layer quantization propagation falsifiers.

    Verifies:
      1. Multi-layer (`L = 2, 3, 4` and full `ControlledFullCkptTransformer`) deadzone
         total erasure: distributed trunk+head edits `|Delta W_l| < Delta_step/2 - mu`
         suffer `100%` erasure under merged fixed-scale requantization (`Q(W_l + Delta_l) == Q(W_l)`),
         even when `FP32` and unmerged `frozen Q(W_l) + Delta_l` exhibit depth-amplified
         macroscopic multi-layer steering.
      2. Exact 2-layer bilinear cross-term identity:
         `(f_{Q(W)+Delta}(x) - f_{Q(W)}(x)) - (f_{W+Delta}(x) - f_W(x)) = ((Q(W_2)-W_2)Delta_1 + Delta_2(Q(W_1)-W_1))x`
         plus `4 x 4` smooth `GELU` multi-layer `nn.Module` scaling grid confirming
         uniformly bounded ratio `||mismatch|| / (||Q(W)-W|| * ||Delta||)`.
      3. Red-team `ReLU` zero-margin kink sharpness counterexample proving why `C^1`
         Lipschitz-Jacobian activations (`GELU`/`SiLU`/`tanh`) or positive kink margin
         is a necessary hypothesis in Candidate Wave-8 Theorem `#76`.
    """
    t0 = time.perf_counter()

    # 1. Exact rational depth-4 amplification vs 100% requantization deadzone erasure
    step = 1.0
    mu = 0.2
    delta_amp = 0.25  # |0.25| < 0.5 - 0.2 = 0.30
    if not (abs(delta_amp) < 0.5 * step - mu):
        raise RuntimeError("Invalid deadzone margin setup!")
    d_dim = 4
    eye_d = torch.eye(d_dim, dtype=torch.float64)
    w_layers = [(1.2 * eye_d).clone() for _ in range(4)]  # K = I_d, |1.2 - 1| = 0.2 <= mu
    d_layers = [(delta_amp * eye_d).clone() for _ in range(4)]
    x_unit = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)

    def _eval_chain(mats: Sequence[torch.Tensor], vec: torch.Tensor) -> torch.Tensor:
        cur = vec
        for m in mats:
            cur = m @ cur
        return cur

    qw_layers = [_uniform_quant_step(w, step) for w in w_layers]
    qw_merged_layers = [
        _uniform_quant_step(w + d, step) for w, d in zip(w_layers, d_layers)
    ]
    for q_base, q_mrg in zip(qw_layers, qw_merged_layers):
        if not torch.equal(q_base, q_mrg):
            raise RuntimeError("Deadzone erasure condition violated on depth-4 witness!")

    fp32_shift = _eval_chain(
        [w + d for w, d in zip(w_layers, d_layers)], x_unit
    ) - _eval_chain(w_layers, x_unit)
    merged_q_shift = _eval_chain(qw_merged_layers, x_unit) - _eval_chain(
        qw_layers, x_unit
    )
    unmerged_q_shift = _eval_chain(
        [qw + d for qw, d in zip(qw_layers, d_layers)], x_unit
    ) - _eval_chain(qw_layers, x_unit)

    expected_fp32_l4 = (29.0 / 20.0) ** 4 - (6.0 / 5.0) ** 4
    expected_unmerged_l4 = (5.0 / 4.0) ** 4 - 1.0
    if (
        abs(float(fp32_shift[0].item()) - expected_fp32_l4) > 1e-14
        or float(torch.linalg.norm(merged_q_shift).item()) != 0.0
        or abs(float(unmerged_q_shift[0].item()) - expected_unmerged_l4) > 1e-14
    ):
        raise RuntimeError("Depth-4 deadzone amplification witness failed exact check!")

    # Also verify 100% deadzone erasure on full ControlledFullCkptTransformer (`INT4_group64_sym`)!
    torch.manual_seed(DETERMINISTIC_LANE_C_SEED + 77)
    tf_base = ControlledFullCkptTransformer()
    with torch.no_grad():
        for sub_init in tf_base.modules():
            if isinstance(sub_init, nn.Linear):
                sub_init.weight.mul_(3.0)
    tf_base.eval()
    q_tf_base, aud_tf_base = quantize_full_module_with_audit(
        tf_base, "INT4_group64_sym", forward_dtype="FP32_dequant"
    )
    fixed_sc = aud_tf_base["fixed_scales_by_canonical_param"]

    # Construct snapped base W_snap = Q(tf_base) so cell margin mu == 0, then add |Delta_l| = 0.35 * scale_l < 0.5 * scale_l
    tf_snapped = copy.deepcopy(q_tf_base).to(dtype=torch.float32)
    tf_edited_subhalf = copy.deepcopy(tf_snapped)
    tf_unmerged = copy.deepcopy(tf_snapped)
    edited_tensor_count = 0
    with torch.no_grad():
        for mname, sub_ed in tf_edited_subhalf.named_modules():
            if isinstance(sub_ed, nn.Linear):
                w_key = f"{mname}.weight" if mname else "weight"
                if w_key in fixed_sc:
                    sc_elem = (
                        fixed_sc[w_key]
                        .to(torch.float32)
                        .expand(-1, 64)
                        .reshape(-1)[: sub_ed.weight.numel()]
                        .reshape(sub_ed.weight.shape)
                    )
                    sign_pat = torch.where(sub_ed.weight >= 0.0, 1.0, -1.0)
                    d_sub = (0.35 * sc_elem * sign_pat).to(torch.float16)
                    sub_ed.weight.add_(d_sub.to(torch.float32))
                    edited_tensor_count += 1

                    # Attach unmerged FP16 delta on corresponding layer in tf_unmerged
                    parts = mname.split(".")
                    parent_m: nn.Module = tf_unmerged
                    for seg in parts[:-1]:
                        parent_m = getattr(parent_m, seg)
                    orig_lin = getattr(parent_m, parts[-1])
                    setattr(
                        parent_m,
                        parts[-1],
                        UnmergedQuantizedAdapterLinear(orig_lin, d_sub, None),
                    )

    q_tf_requant, aud_tf_requant = quantize_full_module_with_audit(
        tf_edited_subhalf,
        "INT4_group64_sym",
        forward_dtype="FP32_dequant",
        fixed_scales_by_canonical_param=fixed_sc,
    )
    x_tok = torch.randint(
        0,
        tf_base.vocab_size,
        (8, tf_base.max_seq_len),
        generator=torch.Generator().manual_seed(202608),
    )
    with torch.no_grad():
        out_snapped = tf_snapped(x_tok).to(torch.float64)
        out_fp32_ed = tf_edited_subhalf(x_tok).to(torch.float64)
        out_requant = q_tf_requant(x_tok).to(torch.float64)
        out_unmerged = tf_unmerged(x_tok).to(torch.float64)

    requant_logit_diff = float((out_requant - out_snapped).abs().max().item())
    unmerged_logit_shift = float((out_unmerged - out_snapped).abs().max().item())
    fp32_ed_logit_shift = float((out_fp32_ed - out_snapped).abs().max().item())
    if (
        aud_tf_requant["packed_checkpoint_code_blob"]
        != aud_tf_base["packed_checkpoint_code_blob"]
        or requant_logit_diff != 0.0
        or unmerged_logit_shift <= 0.05
    ):
        raise RuntimeError(
            "Full-Transformer sub-half-step deadzone erasure falsifier failed!"
        )

    # 2. Exact 2-layer bilinear cross-term identity & matrix norm bound
    # Rational scalar witness: W1=W2=6/5, Q(W1)=Q(W2)=1, Delta1=Delta2=1/4 -> cross-term = -1/10
    df_32_rat = (29.0 / 20.0) ** 2 - (6.0 / 5.0) ** 2
    df_q_rat = (5.0 / 4.0) ** 2 - 1.0
    cross_rat = df_q_rat - df_32_rat
    if abs(cross_rat - (-0.1)) > 1e-15:
        raise RuntimeError(f"Rational cross-term witness mismatch: {cross_rat}")

    gen_m = torch.Generator(device="cpu").manual_seed(202688)
    w1_m = torch.randn((10, 8), generator=gen_m, dtype=torch.float64) * 0.6
    w2_m = torch.randn((6, 10), generator=gen_m, dtype=torch.float64) * 0.6
    d1_m = torch.randn((10, 8), generator=gen_m, dtype=torch.float64) * 0.08
    d2_m = torch.randn((6, 10), generator=gen_m, dtype=torch.float64) * 0.08
    x_m = torch.randn((12, 8), generator=gen_m, dtype=torch.float64)

    qw1_m = _uniform_quant_step(w1_m, 0.25)
    qw2_m = _uniform_quant_step(w2_m, 0.25)
    e1_m = qw1_m - w1_m
    e2_m = qw2_m - w2_m

    df_32_m = (w2_m + d2_m) @ ((w1_m + d1_m) @ x_m.T) - w2_m @ (w1_m @ x_m.T)
    df_q_m = (qw2_m + d2_m) @ ((qw1_m + d1_m) @ x_m.T) - qw2_m @ (qw1_m @ x_m.T)
    lhs_cross = df_q_m - df_32_m
    rhs_exact = (e2_m @ d1_m + d2_m @ e1_m) @ x_m.T
    bilinear_identity_residual = float((lhs_cross - rhs_exact).abs().max().item())
    if bilinear_identity_residual > 1e-13:
        raise RuntimeError(
            f"Bilinear cross-term identity residual too large: {bilinear_identity_residual}"
        )

    lhs_frob = float(torch.linalg.norm(lhs_cross).item())
    rhs_frob_bound = (
        float(torch.linalg.norm(e2_m).item()) * float(torch.linalg.norm(d1_m).item())
        + float(torch.linalg.norm(d2_m).item()) * float(torch.linalg.norm(e1_m).item())
    ) * float(torch.linalg.norm(x_m).item())
    if lhs_frob > rhs_frob_bound + 1e-12:
        raise RuntimeError("Bilinear Frobenius upper bound violated!")

    # Smooth GELU 3-layer nn.Module 4x4 scaling grid over (||Q(W)-W||, ||Delta||)
    def _unit_frob(mat: torch.Tensor) -> torch.Tensor:
        return mat / torch.linalg.norm(mat)

    u1_dir = _unit_frob(torch.randn((12, 8), generator=gen_m, dtype=torch.float64))
    u2_dir = _unit_frob(torch.randn((10, 12), generator=gen_m, dtype=torch.float64))
    u3_dir = _unit_frob(torch.randn((5, 10), generator=gen_m, dtype=torch.float64))
    v1_dir = _unit_frob(torch.randn((12, 8), generator=gen_m, dtype=torch.float64))
    v2_dir = _unit_frob(torch.randn((10, 12), generator=gen_m, dtype=torch.float64))
    v3_dir = _unit_frob(torch.randn((5, 10), generator=gen_m, dtype=torch.float64))
    b_w1 = torch.randn((12, 8), generator=gen_m, dtype=torch.float64) * 0.45
    b_w2 = torch.randn((10, 12), generator=gen_m, dtype=torch.float64) * 0.45
    b_w3 = torch.randn((5, 10), generator=gen_m, dtype=torch.float64) * 0.45
    x_g = F.normalize(
        torch.randn((16, 8), generator=gen_m, dtype=torch.float64), dim=-1
    )

    def _gelu3(
        m1: torch.Tensor, m2: torch.Tensor, m3: torch.Tensor, inp: torch.Tensor
    ) -> torch.Tensor:
        h1 = F.gelu(inp @ m1.T)
        h2 = F.gelu(h1 @ m2.T)
        return h2 @ m3.T

    normalized_ratios: list[float] = []
    eps_grid = (0.125, 0.0625, 0.03125, 0.015625)
    for eq in eps_grid:
        for ed in eps_grid:
            e1, e2, e3 = eq * u1_dir, eq * u2_dir, eq * u3_dir
            d1, d2, d3 = ed * v1_dir, ed * v2_dir, ed * v3_dir
            df_w = _gelu3(b_w1 + d1, b_w2 + d2, b_w3 + d3, x_g) - _gelu3(
                b_w1, b_w2, b_w3, x_g
            )
            df_qw = _gelu3(
                b_w1 + e1 + d1, b_w2 + e2 + d2, b_w3 + e3 + d3, x_g
            ) - _gelu3(b_w1 + e1, b_w2 + e2, b_w3 + e3, x_g)
            mismatch_norm = float(torch.linalg.norm(df_qw - df_w).item())
            e_tot = math.sqrt(3.0) * eq
            d_tot = math.sqrt(3.0) * ed
            normalized_ratios.append(mismatch_norm / (e_tot * d_tot))

    min_ratio = float(min(normalized_ratios))
    max_ratio = float(max(normalized_ratios))
    if max_ratio / max(min_ratio, 1e-12) > 1.25:
        raise RuntimeError(
            f"Smooth GELU cross-term failed O(||Q(W)-W||*||Delta||) scaling: "
            f"[{min_ratio}, {max_ratio}]"
        )

    # 3. Red-Team ReLU Zero-Margin Kink Counterexample (necessary boundary condition!)
    # W1 = -eps, Q(W1) = 0 (so |E1| = eps), Delta1 = +eps/2, W2 = 1, Delta2 = 0, x = 1:
    # ReLU((W1 + Delta1)x) - ReLU(W1 x) = ReLU(-eps/2) - ReLU(-eps) = 0,
    # ReLU((Q(W1) + Delta1)x) - ReLU(Q(W1)x) = ReLU(+eps/2) - ReLU(0) = +eps/2!
    # Ratio |mismatch| / (|E1| * |Delta1|) = (eps/2) / (eps * eps/2) = 1 / eps -> +infinity as eps -> 0+!
    relu_kink_ratios: dict[str, float] = {}
    for eps_k in (0.1, 0.01, 0.001):
        w1_k = -eps_k
        qw1_k = 0.0
        d1_k = 0.5 * eps_k
        df_w_k = max(0.0, w1_k + d1_k) - max(0.0, w1_k)
        df_q_k = max(0.0, qw1_k + d1_k) - max(0.0, qw1_k)
        mismatch_k = abs(df_q_k - df_w_k)
        relu_kink_ratios[str(eps_k)] = round(
            mismatch_k / (abs(qw1_k - w1_k) * abs(d1_k)), 4
        )
    if not (
        relu_kink_ratios["0.1"] < relu_kink_ratios["0.01"] < relu_kink_ratios["0.001"]
        and relu_kink_ratios["0.001"] >= 999.0
    ):
        raise RuntimeError("ReLU zero-margin kink sharpness counterexample failed!")

    elapsed_sec = time.perf_counter() - t0
    if elapsed_sec >= 1.0:
        raise RuntimeError(
            f"Sub-second falsifier budget exceeded: {elapsed_sec:.4f}s >= 1.0s"
        )

    return {
        "bilinear_2layer_exact_identity_max_residual": bilinear_identity_residual,
        "bilinear_2layer_frob_lhs": round(lhs_frob, 8),
        "bilinear_2layer_frob_upper_bound": round(rhs_frob_bound, 8),
        "bilinear_rational_1x1_witness_cross_term": cross_rat,
        "depth4_amplification_vs_deadzone_erasure": {
            "fp32_depth4_output_shift": round(expected_fp32_l4, 8),
            "merged_requant_depth4_output_shift": 0.0,
            "merged_requant_erased_fraction": 1.0,
            "unmerged_frozen_qw_plus_delta_depth4_output_shift": round(
                expected_unmerged_l4, 8
            ),
        },
        "elapsed_sec": round(elapsed_sec, 6),
        "full_transformer_13_linear_subhalf_step_erasure": {
            "edited_linear_tensors": edited_tensor_count,
            "fp32_edited_max_logit_shift": round(fp32_ed_logit_shift, 6),
            "merged_fixed_scale_requant_max_logit_shift": requant_logit_diff,
            "packed_code_identical_to_unedited": True,
            "unmerged_frozen_qw_plus_delta16_max_logit_shift": round(
                unmerged_logit_shift, 6
            ),
        },
        "relu_zero_margin_kink_blowup_ratios_1_over_eps": relu_kink_ratios,
        "smooth_gelu_3layer_normalized_cross_term_ratio_band": {
            "grid_points": len(normalized_ratios),
            "max_ratio": round(max_ratio, 6),
            "min_ratio": round(min_ratio, 6),
            "ratio_spread_max_over_min": round(max_ratio / min_ratio, 6),
        },
        "subsecond_budget_passed": True,
    }


def verify_cohort_c2_manifest_and_sidecar(
    manifest_doc: Mapping[str, Any],
    *,
    sidecar_path: Path,
    census_path: Path,
) -> dict[str, Any]:
    """Verify every pinned Cohort C2 repo in `manifest_doc` against `sidecar_v1_1` (`f5399064...`)."""
    census_sha = hashlib.sha256(census_path.read_bytes()).hexdigest()
    if census_sha != PINNED_CENSUS_V1_SHA256:
        raise RuntimeError(
            f"Base census SHA-256 mismatch: {census_sha} != {PINNED_CENSUS_V1_SHA256}"
        )
    sidecar_raw = sidecar_path.read_bytes()
    sidecar_sha = hashlib.sha256(sidecar_raw).hexdigest()
    if sidecar_sha != PINNED_SIDECAR_V1_1_SHA256:
        raise RuntimeError(
            f"Sidecar v1.1 SHA-256 mismatch: {sidecar_sha} != {PINNED_SIDECAR_V1_1_SHA256}"
        )

    sidecar = json.loads(sidecar_raw.decode("utf-8"))
    by_child: dict[str, dict[str, Any]] = {
        str(r["child_repo_id"]): r for r in sidecar["candidate_links_116_classified"]
    }
    strict_parents: dict[str, dict[str, Any]] = dict(
        sidecar.get("strict_cpu_module_and_tied_storage_audits", {})
    )
    peft_by_child: dict[str, dict[str, Any]] = {
        str(r["adapter_repo_id"]): r
        for r in sidecar.get("peft_deep_merge_and_nonzero_ba_audits", [])
    }

    c2 = manifest_doc["cohort_c2_real_hf_1m_to_10m_full_checkpoints"]
    panels = c2["panels"]

    train_authors_all: set[str] = set()
    dev_authors_all: set[str] = set()
    descriptive_authors: set[str] = set()
    checked_branches = 0

    for panel_name, panel in panels.items():
        for entry in panel["branches"]:
            cid = str(entry["child_repo_id"])
            pid = str(entry["parent_repo_id"])
            assert_lane_c_repo_eligible(cid)
            assert_lane_c_repo_eligible(pid)

            if cid not in by_child:
                raise KeyError(f"Repo {cid} missing from sidecar_v1_1!")
            s_rec = by_child[cid]
            if str(s_rec["quarantine_status"]) != "CLEAN_CANDIDATE_110":
                raise RuntimeError(
                    f"Repo {cid} not CLEAN_CANDIDATE_110: {s_rec['quarantine_status']}"
                )
            if (
                str(entry["child_revision"]) != str(s_rec["child_revision"])
                or str(entry["parent_revision"]) != str(s_rec["parent_revision"])
                or pid != str(s_rec["parent_repo_id"])
            ):
                raise RuntimeError(f"Revision/parent mismatch vs sidecar on {cid}!")

            expected_child_n = (
                int(peft_by_child[cid]["post_merge_unique_params"])
                if cid in peft_by_child
                else int(s_rec["child_unique_params"])
            )
            expected_parent_n = (
                int(strict_parents[pid]["unique_params_by_data_ptr"])
                if pid in strict_parents
                and "unique_params_by_data_ptr" in strict_parents[pid]
                else int(s_rec["parent_unique_params"])
            )

            if int(entry["expected_child_unique_params"]) != expected_child_n:
                raise RuntimeError(
                    f"Child param mismatch on {cid}: "
                    f"{entry['expected_child_unique_params']} != {expected_child_n}"
                )
            if int(entry["expected_parent_unique_params"]) != expected_parent_n:
                raise RuntimeError(
                    f"Parent param mismatch on {pid}: "
                    f"{entry['expected_parent_unique_params']} != {expected_parent_n}"
                )

            if not (
                HARD_MIN_COHORT_C2_UNIQUE_PARAMS
                <= expected_child_n
                <= HARD_UNIQUE_PARAM_CEILING
            ):
                raise RuntimeError(
                    f"Child {cid} unique params {expected_child_n} outside [1M, 10M]!"
                )
            if not (
                HARD_MIN_COHORT_C2_UNIQUE_PARAMS
                <= expected_parent_n
                <= HARD_UNIQUE_PARAM_CEILING
            ):
                raise RuntimeError(
                    f"Parent {pid} unique params {expected_parent_n} outside [1M, 10M]!"
                )

            role = str(entry["partition_role"])
            author = str(s_rec["author_namespace"]).lower()
            if author != str(entry["author_namespace"]).lower():
                raise RuntimeError(f"Author mismatch on {cid}")

            if role == "train_cal":
                if not bool(entry["include_in_author_cluster_bootstrap"]):
                    raise RuntimeError(f"train_cal branch {cid} must be bootstrap-eligible")
                train_authors_all.add(author)
            elif role == "dev_val":
                dev_authors_all.add(author)
            elif role == "descriptive_same_author_depth_series":
                if bool(entry["include_in_author_cluster_bootstrap"]):
                    raise RuntimeError(
                        f"Descriptive series {cid} must set include_in_author_cluster_bootstrap=False!"
                    )
                descriptive_authors.add(author)
            else:
                raise ValueError(f"Unexpected partition_role '{role}' in {panel_name}")

            checked_branches += 1

    overlap_tr_dev = train_authors_all & dev_authors_all
    if overlap_tr_dev:
        raise RuntimeError(
            f"Cohort C2 author leakage between train_cal and dev_val: {overlap_tr_dev}"
        )
    if descriptive_authors & (train_authors_all | dev_authors_all):
        raise RuntimeError(
            "Descriptive author series overlaps statistical train_cal/dev_val authors!"
        )

    return {
        "branches_verified": checked_branches,
        "census_v1_sha256": census_sha,
        "descriptive_authors_isolated": sorted(descriptive_authors),
        "dev_val_authors": sorted(dev_authors_all),
        "evalstate_constant_negative_control_excluded": True,
        "quarantined_electra_tiny_excluded": True,
        "sealed_and_sub1m_repos_excluded": True,
        "sidecar_v1_1_sha256": sidecar_sha,
        "train_cal_authors": sorted(train_authors_all),
        "zero_train_dev_author_overlap": True,
    }


def audit_cohort_c2_strict_loads_zero_eval_queries(
    manifest_doc: Mapping[str, Any],
    *,
    token: str | None = None,
) -> dict[str, Any]:
    """Load every pinned Cohort C2 parent & child on CPU with `strict=True` and `0` dataset/eval queries."""
    c2 = manifest_doc["cohort_c2_real_hf_1m_to_10m_full_checkpoints"]
    panels = c2["panels"]

    quant_showcase_children = {
        "Saeid/mobilevit-x-small-finetuned-lora-food101",
        "rajkr/mobilenet-v2-food101",
        "lindeberg/tiny-bert-sst2-distilled",
        "gokulsrinivasagan/bert_uncased_L-4_H-128_A-2_mnli",
    }

    loaded_parents: dict[str, dict[str, Any]] = {}
    loaded_children: dict[str, dict[str, Any]] = {}
    full_quant_audits: list[dict[str, Any]] = []

    for panel in panels.values():
        for entry in panel["branches"]:
            pid = str(entry["parent_repo_id"])
            prev = str(entry["parent_revision"])
            cid = str(entry["child_repo_id"])
            crev = str(entry["child_revision"])
            modality = str(entry["modality"])
            fkind = str(entry["finetune_kind"])
            num_labels = int(entry["num_labels"])

            assert_lane_c_repo_eligible(pid)
            assert_lane_c_repo_eligible(cid)

            if pid not in loaded_parents:
                p_mod, p_meta = load_strict_hf_module(
                    pid,
                    prev,
                    modality=modality,
                    is_causal_lm=False,
                    is_parent=True,
                    token=token,
                )
                p_unique = int(p_meta["unique_params_by_data_ptr"])
                if not (
                    HARD_MIN_COHORT_C2_UNIQUE_PARAMS
                    <= p_unique
                    <= HARD_UNIQUE_PARAM_CEILING
                ):
                    raise RuntimeError(
                        f"Parent {pid} live strict unique params {p_unique} outside [1M, 10M]!"
                    )
                loaded_parents[pid] = {
                    "module_class": str(p_meta["module_class"]),
                    "repo_id": pid,
                    "revision": prev,
                    "strict_true_verified": bool(p_meta["strict_true_verified"]),
                    "tied_groups_count": len(p_meta["tied_groups"]),
                    "unique_params_by_data_ptr": p_unique,
                    "within_10m_ceiling": True,
                }
                del p_mod
                gc.collect()

            if cid not in loaded_children:
                if fkind == "peft_lora_adapter":
                    b_spec = BranchSpec(
                        branch_id=cid.replace("/", "__"),
                        role=str(entry["partition_role"]),
                        scheduled_dev_index=None,
                        modality=modality,
                        size_bucket=str(entry["size_bucket"]),
                        author_namespace=str(entry["author_namespace"]),
                        parent_repo_id=pid,
                        parent_revision=prev,
                        child_repo_id=cid,
                        child_revision=crev,
                        expected_child_unique_params=int(
                            entry["expected_child_unique_params"]
                        ),
                        finetune_kind=fkind,
                        dataset_key=str(entry["dataset_key"]),
                        num_labels=num_labels,
                        is_causal_lm=False,
                        upstream_split_provenance="LANE_C_CPU_STRICT_METADATA_PREFLIGHT",
                        exact_retrieval_status="ELIGIBLE",
                    )
                    c_mod, c_meta = load_strict_peft_merged_child(b_spec, token=token)
                else:
                    c_mod, c_meta = load_strict_hf_module(
                        cid,
                        crev,
                        modality=modality,
                        is_causal_lm=False,
                        is_parent=False,
                        token=token,
                    )

                c_unique = int(c_meta["unique_params_by_data_ptr"])
                if not (
                    HARD_MIN_COHORT_C2_UNIQUE_PARAMS
                    <= c_unique
                    <= HARD_UNIQUE_PARAM_CEILING
                ):
                    raise RuntimeError(
                        f"Child {cid} live unique params {c_unique} outside [1M, 10M]!"
                    )

                loaded_children[cid] = {
                    "finetune_kind": fkind,
                    "manifest_sidecar_child_unique_params": int(
                        entry["expected_child_unique_params"]
                    ),
                    "modality": modality,
                    "module_class": str(c_meta["module_class"]),
                    "repo_id": cid,
                    "revision": crev,
                    "strict_true_verified": bool(c_meta["strict_true_verified"]),
                    "tied_groups_count": len(c_meta["tied_groups"]),
                    "unique_params_by_data_ptr": c_unique,
                    "within_10m_ceiling": True,
                }

                if cid in quant_showcase_children:
                    for q_sch in ("INT8_per_channel_sym", "INT4_group64_sym"):
                        q_m, q_aud = quantize_full_module_with_audit(
                            c_mod, q_sch, forward_dtype="BF16"
                        )
                        full_quant_audits.append(
                            {
                                "byte_compression_ratio_vs_fp32": q_aud[
                                    "byte_compression_ratio_vs_fp32"
                                ],
                                "converted_by_layer_type": q_aud[
                                    "converted_by_layer_type"
                                ],
                                "converted_float_elements": q_aud[
                                    "converted_float_elements"
                                ],
                                "converted_fraction_of_unique_params": q_aud[
                                    "converted_fraction_of_unique_params"
                                ],
                                "converted_tensor_count": q_aud[
                                    "converted_tensor_count"
                                ],
                                "exact_serialized_total_payload_bytes": q_aud[
                                    "exact_serialized_total_payload_bytes"
                                ],
                                "forward_arithmetic_dtype": q_aud[
                                    "forward_arithmetic_dtype"
                                ],
                                "group_size": q_aud["group_size"],
                                "modality": modality,
                                "repo_id": cid,
                                "scale_dtype": q_aud["scale_dtype"],
                                "scheme": q_sch,
                                "serialized_scale_bytes": q_aud[
                                    "serialized_scale_bytes"
                                ],
                                "unique_params_by_data_ptr": q_aud[
                                    "unique_params_by_data_ptr"
                                ],
                                "unquantized_norm_and_bias_float_elements": q_aud[
                                    "unquantized_norm_and_bias_float_elements"
                                ],
                            }
                        )
                        del q_m

                del c_mod
                gc.collect()

    return {
        "children_strict_loaded": [
            loaded_children[k] for k in sorted(loaded_children.keys())
        ],
        "d_eval_dev_queries_executed": 0,
        "full_checkpoint_quantization_showcase_audits": full_quant_audits,
        "parents_strict_loaded": [
            loaded_parents[k] for k in sorted(loaded_parents.keys())
        ],
        "sealed_test_queries_executed": 0,
        "unique_children_verified_count": len(loaded_children),
        "unique_parents_verified_count": len(loaded_parents),
    }
