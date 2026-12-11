"""Lane C (`v1.3`): True Full-Checkpoint Quantized-Subject Training -> Unseen FP32 Transfer.

Implements full-module (`Embeddings + Trunk Attention/Conv/FFN + Head`) quantization
with tied-storage (`data_ptr()`) preservation, `FP16_MIN_SAFE_SCALE = 1e-4` zero-scale
underflow protection across all 5 quantized schemes, hard runtime zero-`FP32`-subject-forward
enforcement (`ZeroFp32SubjectForwardGuard`), Ryan Xu 4-role probe isolation (`0` shared
tensors across `P_enc_gallery`, `P_enc_query`, `P_opt`, `P_val`, `D_eval_dev`; `0`
`sealed_test` looks), set-invariant observable-conditioned behavioral moment signatures
with exact full-Gram ridge solve `(Sigma_{Phi,P} + lambda I)^{-1}` across disjoint `n=64`
`P_enc_gallery` and `P_enc_query`, `FP64 DGEMM` cosine retrieval before `tol = 1e-12`
tie credit across all 7 schemes & 7 retrieval methods, separated live peak working memory
vs. offline serialized payload bytes (`STORAGE_COMPRESSION_PASS_ONLY` reachable & honest),
tamper-evident Phase-A / Phase-B `fitted_packet_sha256` verification, hook-free multi-layer
(`Trunk + Head`) compilation & attribute-proxied 7-arm post-edit quantization stability,
`work_device` GPU threading across Cohort C2, JSON-bound report rendering via
`harness.report_gen`, and `<1s` multi-layer Jacobian-vs-deadzone falsifiers for Wave-8.
"""
from __future__ import annotations

import contextlib
import copy
import gc
import hashlib
import json
import math
import time
import tracemalloc
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .harness.report_gen import (
    JsonBoundColumn,
    render_json_bound_markdown_table,
    verify_markdown_repo_hygiene,
    verify_markdown_table_against_json,
)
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
    _prepare_model_inputs,
    all_candidate_code_match_credit,
    all_candidate_tie_aware_argmax_credit,
    assert_repo_allowed_in_stage2,
    audit_head_hook_parity_on_2_public_examples,
    count_unique_params_by_data_ptr,
    load_strict_hf_module,
    load_strict_peft_merged_child,
    preprocess_text_rows_to_batches,
    preprocess_vision_rows_to_batches,
    resolve_documented_label_bijection,
    stream_and_partition_dataset,
)

__all__ = [
    "COHORT_C1_MAX_UNIQUE_PARAMS",
    "DETERMINISTIC_LANE_C_SEED",
    "FP16_MIN_SAFE_SCALE",
    "HARD_UNIQUE_PARAM_CEILING",
    "LANE_C_EXCLUDED_CONSTANT_CONTROL_REPOS",
    "LANE_C_NON_INFERIORITY_MARGINS",
    "LANE_C_STUDY_ID",
    "LANE_C_STUDY_SUBCAP_USD",
    "PRESERVED_CPU_RECEIPT_V1_1_SHA256",
    "PRESERVED_CPU_RECEIPT_V1_2_SHA256",
    "PRESERVED_CPU_RECEIPT_V1_SHA256",
    "PRESERVED_MANIFEST_V1_1_SHA256",
    "PRESERVED_MANIFEST_V1_2_SHA256",
    "PRESERVED_MANIFEST_V1_SHA256",
    "PROTOCOL_VERSION",
    "SUPPORTED_QUANT_SCHEMES",
    "BehavioralSurfaceMetaNet",
    "ControlledFullCkptTransformer",
    "FourRoleProbeBanks",
    "TensorQuantizationRecord",
    "UnmergedQuantizedAdapterConv2d",
    "UnmergedQuantizedAdapterLinear",
    "ZeroFp32SubjectForwardGuard",
    "aggregate_and_render_lane_c_full_quant_report",
    "apply_exact_hidden_permutation_gauge",
    "apply_real_hf_hidden_ffn_permutation_gauge",
    "assert_lane_c_repo_eligible",
    "audit_cohort_c2_strict_loads_zero_eval_queries",
    "build_cohort_c1_independent_lineages",
    "build_cohort_c1_probe_banks",
    "classify_lane_c_resource_efficiency_verdict",
    "compile_crossed_3x4_pre_eval_packet",
    "compute_lane_c_fitted_packet_sha256",
    "compute_set_invariant_behavioral_signature",
    "evaluate_crossed_3x4_phase_b_packet",
    "evaluate_full_ckpt_multi_precision_retrieval",
    "evaluate_multilayer_7arm_phase_b_packet",
    "evaluate_multilayer_full_ckpt_7arm_stability",
    "extract_unlabeled_observable_features_fp64",
    "fit_crossed_3x4_phase_a_packet",
    "fit_multilayer_7arm_phase_a_packet",
    "quantize_full_module_with_audit",
    "quantize_weight_tensor_with_exact_audit",
    "render_and_verify_lane_c_full_quant_report",
    "run_cohort_c2_full_ckpt_gpu_modality_worker",
    "run_cohort_c2_panel_full_ckpt_evaluation",
    "run_crossed_3x4_full_ckpt_efficiency_grid",
    "run_subsecond_multilayer_quantization_falsifiers",
    "run_v1_2_cohort_c2_live_cpu_dry_runs",
    "tag_fp32_reference_subject",
    "verify_cohort_c2_manifest_and_sidecar",
    "verify_four_role_probe_isolation",
    "verify_lane_c_fitted_packet_untampered",
]

HARD_UNIQUE_PARAM_CEILING = 10_000_000
HARD_MIN_COHORT_C2_UNIQUE_PARAMS = 1_000_000
COHORT_C1_MAX_UNIQUE_PARAMS = 34_000
DETERMINISTIC_LANE_C_SEED = 20261218

# > torch.finfo(torch.float16).smallest_normal (6.103515625e-5) to prevent FP16 0.0 underflow
FP16_MIN_SAFE_SCALE = 1e-4

PROTOCOL_VERSION = "v1.3"

PRESERVED_MANIFEST_V1_SHA256 = (
    "d63646518683990622aca4d5d843f448e3a7d51ff40afa3b558b889781fe1284"
)
PRESERVED_CPU_RECEIPT_V1_SHA256 = (
    "f6382bcb9d2f69a9d049dc0230d6b39a1114a62e0900f323c87dd920f57e31c2"
)
PRESERVED_MANIFEST_V1_1_SHA256 = (
    "e9a5efdb476872f3cf350562ca38b5730b04beec6105ea38ef4673f087da398b"
)
PRESERVED_CPU_RECEIPT_V1_1_SHA256 = (
    "3cef2a5d718a7901723e338413aa889b19a7b8ef7e2cbe80209a3ce33e262c65"
)
PRESERVED_MANIFEST_V1_2_SHA256 = (
    "cf04418eed9a2673cbf1f56219bd6d882cbea855715048a41c1c9c47e4331ed3"
)
PRESERVED_CPU_RECEIPT_V1_2_SHA256 = (
    "f3ba55dc54e42978891bf8e2d41bf33d18eda082a993027da602bd2ac0c15d58"
)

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


def _normalize_rows_fp64(mat: torch.Tensor, *, eps: float = 1e-18) -> torch.Tensor:
    """Cast vectors to `torch.float64` BEFORE L2 normalization (`Defect #1` fix)."""
    m64 = mat.detach().to(device="cpu", dtype=torch.float64)
    if m64.ndim == 1:
        m64 = m64.unsqueeze(0)
    return F.normalize(m64.contiguous(), p=2.0, dim=-1, eps=eps)


def _dgemm_cosine_similarity_fp64(
    query_vecs: torch.Tensor,
    gallery_vecs: torch.Tensor,
) -> torch.Tensor:
    """Compute exact `torch.float64` (`DGEMM`) cosine similarity matrix before `tol=1e-12`."""
    q64 = _normalize_rows_fp64(query_vecs)
    g64 = _normalize_rows_fp64(gallery_vecs)
    return (q64 @ g64.transpose(0, 1)).contiguous()


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@contextlib.contextmanager
def _temp_forward_module_on_device(
    mod: nn.Module,
    work_device: torch.device | str,
) -> Iterator[nn.Module]:
    """Execute read-only forwards on `work_device` without mutating or untying `mod` on CPU."""
    w_dev = torch.device(work_device)
    params = list(mod.parameters())
    orig_dev = params[0].device if params else torch.device("cpu")
    if orig_dev == w_dev:
        yield mod
        return
    staged = copy.deepcopy(mod).to(w_dev)
    staged.eval()
    try:
        yield staged
    finally:
        del staged


def _unique_storage_bytes_of_tensors(tensors: Iterable[torch.Tensor]) -> int:
    """Sum physical storage bytes across distinct `untyped_storage().data_ptr()` allocations."""
    seen_ptrs: dict[int, int] = {}
    for t in tensors:
        st = t.untyped_storage()
        ptr = int(st.data_ptr())
        nbytes = int(st.nbytes())
        if ptr != 0 and nbytes > 0:
            seen_ptrs[ptr] = max(seen_ptrs.get(ptr, 0), nbytes)
    return sum(seen_ptrs.values())


def _collect_live_module_tensors(mods: Iterable[nn.Module]) -> list[torch.Tensor]:
    out: list[torch.Tensor] = []
    seen_mods: set[int] = set()
    for m in mods:
        if id(m) in seen_mods:
            continue
        seen_mods.add(id(m))
        for _pn, p in m.named_parameters(remove_duplicate=False):
            out.append(p.detach())
            if p.grad is not None:
                out.append(p.grad.detach())
        for _bn, b in m.named_buffers(remove_duplicate=False):
            if b is not None:
                out.append(b.detach())
    return out


def _collect_optimizer_tensors(optimizer: torch.optim.Optimizer) -> list[torch.Tensor]:
    out: list[torch.Tensor] = []
    for state in optimizer.state.values():
        if isinstance(state, Mapping):
            for sv in state.values():
                if isinstance(sv, torch.Tensor):
                    out.append(sv.detach())
    return out


def classify_lane_c_resource_efficiency_verdict(
    *,
    is_fp32_reference: bool,
    quality_non_inferiority_passed: bool,
    synchronized_training_wall_clock_ms: float,
    fp32_ref_wall_ms: float,
    live_peak_working_memory_bytes: int,
    fp32_ref_live_peak_memory_bytes: int,
    subject_byte_compression_ratio: float,
    is_quantized_subject_training: bool = True,
) -> str:
    """Classify `v1.3` resource efficiency verdict (`Defect #2` + `v1.3` quantized-subject gate)."""
    if is_fp32_reference:
        return "FP32_FULL_CKPT_REFERENCE"
    if not quality_non_inferiority_passed:
        return "NON_INFERIORITY_FAIL"
    if not is_quantized_subject_training:
        return "QUALITY_NON_INFERIOR_NO_RESOURCE_GAIN"
    if (
        synchronized_training_wall_clock_ms < fp32_ref_wall_ms
        or live_peak_working_memory_bytes < fp32_ref_live_peak_memory_bytes
    ):
        return "TRAINING_EFFICIENCY_CONFIRMED"
    if subject_byte_compression_ratio >= 3.0:
        return "STORAGE_COMPRESSION_PASS_ONLY"
    return "QUALITY_NON_INFERIOR_NO_RESOURCE_GAIN"


def compute_lane_c_fitted_packet_sha256(packet_state: Any) -> str:
    """Compute canonical tamper-evident SHA-256 over fitted weights, gallery latents, & deltas."""
    hasher = hashlib.sha256()

    def _feed(prefix: str, obj: Any) -> None:
        if isinstance(obj, nn.Module):
            for pname, param in sorted(obj.named_parameters(remove_duplicate=False)):
                _feed(f"{prefix}.param.{pname}", param)
            for bname, buf in sorted(obj.named_buffers(remove_duplicate=False)):
                _feed(f"{prefix}.buf.{bname}", buf)
        elif isinstance(obj, torch.Tensor):
            cpu_t = obj.detach().to(device="cpu").contiguous()
            if cpu_t.is_floating_point():
                t64 = cpu_t.to(dtype=torch.float64).contiguous()
                raw = t64.numpy().tobytes()
            else:
                raw = cpu_t.numpy().tobytes()
            hasher.update(
                f"{prefix}:tensor:{cpu_t.dtype}:{tuple(int(d) for d in cpu_t.shape)}:".encode()
            )
            hasher.update(raw)
        elif isinstance(obj, Mapping):
            for k in sorted(obj.keys()):
                if str(k) == "fitted_packet_sha256":
                    continue
                _feed(f"{prefix}.{k}", obj[k])
        elif isinstance(obj, (list, tuple)):
            hasher.update(f"{prefix}:seq:{len(obj)}:".encode())
            for idx, item in enumerate(obj):
                _feed(f"{prefix}[{idx}]", item)
        elif isinstance(obj, bytes):
            hasher.update(f"{prefix}:bytes:{len(obj)}:".encode())
            hasher.update(obj)
        elif isinstance(obj, (int, float, str, bool)) or obj is None:
            hasher.update(f"{prefix}:scalar:{obj!r};".encode())

    _feed("lane_c_v1_1_packet", packet_state)
    return hasher.hexdigest()


def verify_lane_c_fitted_packet_untampered(
    packet: Mapping[str, Any],
    *,
    expected_sha256: str | None = None,
) -> str:
    """Fail closed with `ValueError` if fitted meta weights, latents, or deltas mutated."""
    pin_sha = expected_sha256 or str(packet.get("fitted_packet_sha256", ""))
    if not pin_sha:
        raise ValueError("Missing fitted_packet_sha256 in Lane-C packet!")
    state_obj = packet.get("fitted_state", packet)
    actual_sha = compute_lane_c_fitted_packet_sha256(state_obj)
    if actual_sha != pin_sha:
        raise ValueError(
            f"Tamper detected in Lane-C fitted packet: actual SHA-256 {actual_sha} != "
            f"expected {pin_sha}"
        )
    return actual_sha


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


def _safe_fp16_scales(
    raw_scales_fp32: torch.Tensor,
    fixed_scales: torch.Tensor | None,
    *,
    scheme: str,
) -> torch.Tensor:
    """Clamp scales to `FP16_MIN_SAFE_SCALE = 1e-4` BEFORE `.to(torch.float16)` (`Defect #3`)."""
    if fixed_scales is None:
        sc16 = raw_scales_fp32.clamp_min(FP16_MIN_SAFE_SCALE).to(torch.float16).contiguous()
    else:
        sc16 = (
            fixed_scales.detach()
            .to(device=raw_scales_fp32.device, dtype=torch.float32)
            .clamp_min(FP16_MIN_SAFE_SCALE)
            .to(torch.float16)
            .contiguous()
        )
    if not bool(torch.isfinite(sc16).all()) or bool((sc16 == 0).any()):
        raise RuntimeError(f"Zero or non-finite FP16 quantization scale in {scheme}!")
    return sc16


def quantize_weight_tensor_with_exact_audit(
    tensor: torch.Tensor,
    scheme: str,
    *,
    fixed_scales: torch.Tensor | None = None,
    work_device: torch.device | str = "cpu",
) -> TensorQuantizationRecord:
    """Deterministically quantize a >=2D weight tensor and pack exact code + FP16 scale bytes."""
    if scheme not in SUPPORTED_QUANT_SCHEMES:
        raise ValueError(f"Unsupported quantization scheme: {scheme}")
    w_dev = torch.device(work_device)
    t32 = tensor.detach().to(device=w_dev, dtype=torch.float32).contiguous()
    if t32.ndim < 2:
        raise ValueError(
            f"quantize_weight_tensor_with_exact_audit requires >=2D tensor, got {t32.shape}"
        )
    n_elem = int(t32.numel())

    if scheme == "FP32":
        raw_b = t32.detach().cpu().numpy().tobytes()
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
        raw_b = bf.detach().cpu().view(torch.int16).numpy().tobytes()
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
        sc16 = _safe_fp16_scales(
            flat.abs().amax(dim=1, keepdim=True) / 127.0,
            fixed_scales,
            scheme=scheme,
        )
        sc32 = sc16.to(torch.float32)
        q = torch.clamp(torch.round(flat / sc32), -127.0, 127.0).to(torch.int8)
        deq = (q.to(torch.float32) * sc32).reshape(t32.shape)
        if not bool(torch.isfinite(deq).all()):
            raise RuntimeError(f"Non-finite dequantized weights in {scheme}!")
        sc16_cpu = sc16.detach().cpu().contiguous()
        q_cpu = q.detach().cpu().contiguous()
        w_bytes = int(q_cpu.numel())
        s_bytes = int(sc16_cpu.numel()) * 2
        blob = q_cpu.numpy().tobytes() + sc16_cpu.view(torch.int16).numpy().tobytes()
        return TensorQuantizationRecord(
            dequantized_fp32=deq,
            scales_fp16=sc16_cpu,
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
        sc16 = _safe_fp16_scales(
            groups.abs().amax(dim=1, keepdim=True) / 127.0,
            fixed_scales,
            scheme=scheme,
        )
        sc32 = sc16.to(torch.float32)
        q = torch.clamp(torch.round(groups / sc32), -127.0, 127.0).to(torch.int8)
        q_trim = q.reshape(-1)[:n_elem].detach().cpu().contiguous()
        deq = (q.to(torch.float32) * sc32).reshape(-1)[:n_elem].reshape(t32.shape)
        if not bool(torch.isfinite(deq).all()):
            raise RuntimeError(f"Non-finite dequantized weights in {scheme}!")
        sc16_cpu = sc16.detach().cpu().contiguous()
        w_bytes = n_elem
        s_bytes = n_groups * 2
        blob = q_trim.numpy().tobytes() + sc16_cpu.view(torch.int16).numpy().tobytes()
        return TensorQuantizationRecord(
            dequantized_fp32=deq,
            scales_fp16=sc16_cpu,
            weight_code_bytes=w_bytes,
            scale_bytes=s_bytes,
            total_payload_bytes=w_bytes + s_bytes,
            packed_code_blob=blob,
            group_size=group_size,
            scale_dtype="FP16",
        )

    if scheme == "INT4_group64_sym":
        sc16 = _safe_fp16_scales(
            groups.abs().amax(dim=1, keepdim=True) / 7.0,
            fixed_scales,
            scheme=scheme,
        )
        sc32 = sc16.to(torch.float32)
        q = torch.clamp(torch.round(groups / sc32), -7.0, 7.0).to(torch.int8)
        q_even = q.reshape(-1)[: n_elem + (n_elem % 2)]
        u4 = (q_even + 8).to(torch.uint8).reshape(-1, 2)
        packed_u8 = ((u4[:, 0] << 4) | (u4[:, 1] & 0x0F)).detach().cpu().contiguous()
        deq = (q.to(torch.float32) * sc32).reshape(-1)[:n_elem].reshape(t32.shape)
        if not bool(torch.isfinite(deq).all()):
            raise RuntimeError(f"Non-finite dequantized weights in {scheme}!")
        sc16_cpu = sc16.detach().cpu().contiguous()
        w_bytes = int(packed_u8.numel())
        s_bytes = n_groups * 2
        blob = packed_u8.numpy().tobytes() + sc16_cpu.view(torch.int16).numpy().tobytes()
        return TensorQuantizationRecord(
            dequantized_fp32=deq,
            scales_fp16=sc16_cpu,
            weight_code_bytes=w_bytes,
            scale_bytes=s_bytes,
            total_payload_bytes=w_bytes + s_bytes,
            packed_code_blob=blob,
            group_size=group_size,
            scale_dtype="FP16",
        )

    if scheme == "NF4_group64":
        cb = torch.tensor(NF4_CODEBOOK_VALUES, dtype=torch.float32, device=w_dev)
        sc16 = _safe_fp16_scales(
            groups.abs().amax(dim=1, keepdim=True),
            fixed_scales,
            scheme=scheme,
        )
        sc32 = sc16.to(torch.float32)
        normed = torch.clamp(groups / sc32, -1.0, 1.0)
        idx = torch.argmin(
            (normed.unsqueeze(-1) - cb.reshape(1, 1, 16)).abs(), dim=-1
        ).to(torch.uint8)
        idx_even = idx.reshape(-1)[: n_elem + (n_elem % 2)]
        u2 = idx_even.reshape(-1, 2)
        packed_u8 = ((u2[:, 0] << 4) | (u2[:, 1] & 0x0F)).detach().cpu().contiguous()
        deq = (cb[idx.to(torch.long)] * sc32).reshape(-1)[:n_elem].reshape(t32.shape)
        if not bool(torch.isfinite(deq).all()):
            raise RuntimeError(f"Non-finite dequantized weights in {scheme}!")
        sc16_cpu = sc16.detach().cpu().contiguous()
        w_bytes = int(packed_u8.numel())
        s_bytes = n_groups * 2
        blob = packed_u8.numpy().tobytes() + sc16_cpu.view(torch.int16).numpy().tobytes()
        return TensorQuantizationRecord(
            dequantized_fp32=deq,
            scales_fp16=sc16_cpu,
            weight_code_bytes=w_bytes,
            scale_bytes=s_bytes,
            total_payload_bytes=w_bytes + s_bytes,
            packed_code_blob=blob,
            group_size=group_size,
            scale_dtype="FP16",
        )

    # scheme == "INT2_group64"
    sc16 = _safe_fp16_scales(
        groups.abs().amax(dim=1, keepdim=True),
        fixed_scales,
        scheme=scheme,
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
    ).detach().cpu().contiguous()
    deq = (q2.to(torch.float32) * sc32).reshape(-1)[:n_elem].reshape(t32.shape)
    if not bool(torch.isfinite(deq).all()):
        raise RuntimeError(f"Non-finite dequantized weights in {scheme}!")
    sc16_cpu = sc16.detach().cpu().contiguous()
    w_bytes = int(packed_2b.numel())
    s_bytes = n_groups * 2
    blob = packed_2b.numpy().tobytes() + sc16_cpu.view(torch.int16).numpy().tobytes()
    return TensorQuantizationRecord(
        dequantized_fp32=deq,
        scales_fp16=sc16_cpu,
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
    work_device: torch.device | str = "cpu",
    target_device: torch.device | str = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Quantize ALL eligible `Linear`, `Conv2d`, and `Embedding` tensors across a full module."""
    if scheme not in SUPPORTED_QUANT_SCHEMES:
        raise ValueError(f"Unsupported scheme: {scheme}")

    w_dev = torch.device(work_device)
    t_dev = torch.device(target_device)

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

    # Clone module without mutating the caller's `module` device in-place
    q_mod = copy.deepcopy(module)
    if t_dev.type == "cpu":
        q_mod = q_mod.to("cpu")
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
                src_t,
                scheme,
                fixed_scales=f_sc,
                work_device=w_dev,
            )
            new_param = nn.Parameter(
                q_rec.dequantized_fp32.to(device=t_dev, dtype=torch_fwd_dtype).contiguous(),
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
                stored_32 = src_t.to(device=w_dev, dtype=torch.float32).contiguous()
                unquant_norm_bias_bytes_total += n_el * 4
                raw_uq = stored_32.detach().cpu().numpy().tobytes()
            elif scheme == "BF16":
                bf_uq = src_t.to(device=w_dev, dtype=torch.bfloat16).contiguous()
                stored_32 = bf_uq.to(torch.float32)
                unquant_norm_bias_bytes_total += n_el * 2
                raw_uq = bf_uq.detach().cpu().view(torch.int16).numpy().tobytes()
            else:
                fp16_uq = src_t.to(device=w_dev, dtype=torch.float16).contiguous()
                stored_32 = fp16_uq.to(torch.float32)
                unquant_norm_bias_bytes_total += n_el * 2
                raw_uq = fp16_uq.detach().cpu().view(torch.int16).numpy().tobytes()

            new_uq_param = nn.Parameter(
                stored_32.to(device=t_dev, dtype=torch_fwd_dtype).contiguous(),
                requires_grad=False,
            )
            for aname in alias_names:
                _set_dotted_parameter(q_mod, aname, new_uq_param)
            code_chunks.append(canonical_name.encode("utf-8") + b"\x00" + raw_uq)

    for _bname, buf in q_mod.named_buffers(remove_duplicate=False):
        if buf is not None:
            if buf.is_floating_point():
                buf.data = buf.data.to(device=t_dev, dtype=torch_fwd_dtype)
            elif buf.device != t_dev:
                buf.data = buf.data.to(device=t_dev)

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
    live_resident_bytes = _unique_storage_bytes_of_tensors(
        _collect_live_module_tensors([q_mod])
    )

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
        "live_resident_module_bytes": live_resident_bytes,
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
        dev = self.tok_emb.weight.device
        inp = input_ids.to(dev)
        seq_len = int(inp.shape[1])
        pos_ids = torch.arange(seq_len, device=dev).unsqueeze(0)
        work_dtype = self.tok_emb.weight.dtype
        x = self.tok_emb(inp).to(work_dtype) + self.pos_emb(pos_ids).to(work_dtype)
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
            perm_ff = torch.randperm(d_ff, generator=gen).to(blk.ffn_in.weight.device)
            blk.ffn_in.weight.copy_(blk.ffn_in.weight[perm_ff])
            if blk.ffn_in.bias is not None:
                blk.ffn_in.bias.copy_(blk.ffn_in.bias[perm_ff])
            blk.ffn_out.weight.copy_(blk.ffn_out.weight[:, perm_ff])

            head_perm = torch.randperm(blk.n_heads, generator=gen)
            idx_list: list[int] = []
            for h_i in head_perm.tolist():
                base = h_i * blk.head_dim
                idx_list.extend(range(base, base + blk.head_dim))
            p_attn = torch.tensor(
                idx_list, dtype=torch.long, device=blk.q_proj.weight.device
            )
            for proj in (blk.q_proj, blk.k_proj, blk.v_proj):
                proj.weight.copy_(proj.weight[p_attn])
                if proj.bias is not None:
                    proj.bias.copy_(proj.bias[p_attn])
            blk.o_proj.weight.copy_(blk.o_proj.weight[:, p_attn])
    tag_fp32_reference_subject(cloned)
    return cloned


def apply_real_hf_hidden_ffn_permutation_gauge(
    model: nn.Module,
    *,
    seed: int,
) -> tuple[nn.Module, int]:
    """Apply exact intermediate FFN/MLP hidden-unit permutation gauge on HF/timm checkpoints."""
    if isinstance(model, ControlledFullCkptTransformer):
        return apply_exact_hidden_permutation_gauge(model, seed=seed), len(model.blocks) * 2

    cloned = copy.deepcopy(model)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    permuted_pairs = 0

    with torch.no_grad():
        for sub in cloned.modules():
            # 1. HuggingFace BERT / RoBERTa / MobileBERT intermediate.dense -> output.dense
            inter = getattr(sub, "intermediate", None)
            out_blk = getattr(sub, "output", None)
            fc_in = getattr(inter, "dense", None) if inter is not None else None
            fc_out = getattr(out_blk, "dense", None) if out_blk is not None else None
            if (
                isinstance(fc_in, nn.Linear)
                and isinstance(fc_out, nn.Linear)
                and fc_in.out_features == fc_out.in_features
            ):
                perm = torch.randperm(fc_in.out_features, generator=gen).to(
                    fc_in.weight.device
                )
                fc_in.weight.copy_(fc_in.weight[perm])
                if fc_in.bias is not None:
                    fc_in.bias.copy_(fc_in.bias[perm])
                fc_out.weight.copy_(fc_out.weight[:, perm])
                permuted_pairs += 1
                continue

            # 2. MobileViT / ViT MLP (fc1 -> activation -> fc2 without mid-channel norm)
            fc1 = getattr(sub, "fc1", None)
            fc2 = getattr(sub, "fc2", None)
            has_mid_norm = any(
                hasattr(sub, attr_n) for attr_n in ("grn", "norm", "act_norm", "bn")
            )
            if (
                not has_mid_norm
                and isinstance(fc1, nn.Linear)
                and isinstance(fc2, nn.Linear)
                and fc1.out_features == fc2.in_features
            ):
                perm = torch.randperm(fc1.out_features, generator=gen).to(
                    fc1.weight.device
                )
                fc1.weight.copy_(fc1.weight[perm])
                if fc1.bias is not None:
                    fc1.bias.copy_(fc1.bias[perm])
                fc2.weight.copy_(fc2.weight[:, perm])
                permuted_pairs += 1
                continue

            # 3. ConvNeXtV2 pwconv1 -> act -> GRN(weight, bias) -> pwconv2
            pw1 = getattr(sub, "pwconv1", None)
            pw2 = getattr(sub, "pwconv2", None)
            grn = getattr(sub, "grn", None)
            if (
                isinstance(pw1, nn.Linear)
                and isinstance(pw2, nn.Linear)
                and pw1.out_features == pw2.in_features
            ):
                d_mid = pw1.out_features
                perm = torch.randperm(d_mid, generator=gen).to(pw1.weight.device)
                can_perm_grn = True
                if grn is not None:
                    for gp in grn.parameters():
                        if gp.shape[-1] != d_mid:
                            can_perm_grn = False
                if can_perm_grn:
                    pw1.weight.copy_(pw1.weight[perm])
                    if pw1.bias is not None:
                        pw1.bias.copy_(pw1.bias[perm])
                    if grn is not None:
                        for gp in grn.parameters():
                            gp.copy_(gp.index_select(-1, perm))
                    pw2.weight.copy_(pw2.weight[:, perm])
                    permuted_pairs += 1

    tag_fp32_reference_subject(cloned)
    return cloned, permuted_pairs


def build_cohort_c1_probe_banks(
    *,
    vocab_size: int = 48,
    seq_len: int = 16,
    n_enc_gallery: int = 64,
    n_enc_query: int = 64,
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

        x_tr = torch.randint(0, mod.vocab_size, (1024, mod.max_seq_len), generator=gen)
        x_tr[:256, 0] = torch.randint(0, 12, (256,), generator=gen)
        x_tr[256:, 0] = torch.randint(12, mod.vocab_size, (768,), generator=gen)
        y_probs = _cohort_c1_teacher_target_probs(x_tr, coords[0], coords[1], coords[2])

        opt = torch.optim.AdamW(mod.parameters(), lr=8.0e-3, weight_decay=1.0e-2)
        mod.train()
        n_steps = max(train_steps, 96)
        for step_idx in range(n_steps):
            b0 = (step_idx % 4) * 256
            xb = x_tr[b0 : b0 + 256]
            yb = y_probs[b0 : b0 + 256]
            opt.zero_grad()
            log_p = F.log_softmax(mod(xb), dim=-1)
            loss = -(yb * log_p).sum(dim=-1).mean()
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


def _forward_any_subject_logits_fp64(
    subject_mod: nn.Module,
    probe_inputs: torch.Tensor | Mapping[str, torch.Tensor],
    *,
    label_remapper: Sequence[int] | None = None,
) -> torch.Tensor:
    """Evaluate any Cohort C1 or Real-HF Cohort C2 subject and return `[N, K]` FP64 logits."""
    mod_dev = next(subject_mod.parameters()).device
    mod_dt = next(
        (p.dtype for p in subject_mod.parameters() if p.is_floating_point()),
        torch.float32,
    )
    with torch.no_grad():
        if isinstance(probe_inputs, torch.Tensor):
            inp = probe_inputs.to(device=mod_dev)
            if inp.is_floating_point():
                inp = inp.to(dtype=mod_dt)
            raw_out = subject_mod(inp)
        else:
            prepped = _prepare_model_inputs(subject_mod, dict(probe_inputs), mod_dev)
            assert isinstance(prepped, dict)
            for k, v in list(prepped.items()):
                if v.is_floating_point():
                    prepped[k] = v.to(dtype=mod_dt)
            raw_out = subject_mod(**prepped)

        if hasattr(raw_out, "logits"):
            z = raw_out.logits
        elif hasattr(raw_out, "prediction_logits"):
            z = raw_out.prediction_logits
        elif isinstance(raw_out, tuple):
            z = raw_out[0]
        else:
            z = raw_out

        z64 = z.detach().to(device="cpu", dtype=torch.float64)
        if z64.ndim == 3:
            z64 = z64[:, 0, :]
        elif z64.ndim > 2:
            z64 = z64.reshape(int(z64.shape[0]), -1)
        if label_remapper is not None and len(label_remapper) == int(z64.shape[1]):
            idx_t = torch.tensor(list(label_remapper), dtype=torch.long)
            z64 = z64.index_select(1, idx_t)
        return z64.contiguous()


def _subject_probs_fp64(
    subject_mod: nn.Module,
    inputs: torch.Tensor | Mapping[str, torch.Tensor],
    *,
    label_remapper: Sequence[int] | None = None,
) -> torch.Tensor:
    z64 = _forward_any_subject_logits_fp64(
        subject_mod, inputs, label_remapper=label_remapper
    )
    return torch.exp(F.log_softmax(z64, dim=-1))


def _canonical_sort_unlabeled_probe_bank(
    probe_inputs: torch.Tensor | Mapping[str, torch.Tensor],
) -> torch.Tensor | dict[str, torch.Tensor]:
    """Sort unlabeled probe examples canonically by raw input bytes for exact 0.0-ULP set invariance."""
    if isinstance(probe_inputs, torch.Tensor):
        cpu_x = probe_inputs.detach().to(device="cpu").contiguous()
        n_rows = int(cpu_x.shape[0])
        keyed = [(cpu_x[i].numpy().tobytes(), i) for i in range(n_rows)]
        keyed.sort(key=lambda pair: pair[0])
        order = torch.tensor([pair[1] for pair in keyed], dtype=torch.long)
        return probe_inputs.index_select(0, order.to(probe_inputs.device)).contiguous()

    if "label" in probe_inputs or "labels" in probe_inputs:
        raise ValueError("Unlabeled probe bank must NOT contain ground-truth labels!")
    allowed_keys = sorted(k for k in probe_inputs if k not in ("label", "labels"))
    cpu_cols = {
        k: probe_inputs[k].detach().to(device="cpu").contiguous() for k in allowed_keys
    }
    n_rows = int(cpu_cols[allowed_keys[0]].shape[0])
    keyed_d: list[tuple[bytes, int]] = []
    for i in range(n_rows):
        row_blob = b"|".join(cpu_cols[k][i].numpy().tobytes() for k in allowed_keys)
        keyed_d.append((row_blob, i))
    keyed_d.sort(key=lambda pair: pair[0])
    order_d = [pair[1] for pair in keyed_d]
    return {
        k: probe_inputs[k]
        .index_select(0, torch.tensor(order_d, dtype=torch.long, device=probe_inputs[k].device))
        .contiguous()
        for k in allowed_keys
    }


def extract_unlabeled_observable_features_fp64(
    probe_inputs: torch.Tensor | Mapping[str, torch.Tensor],
    *,
    vocab_size: int = 48,
) -> torch.Tensor:
    """Extract deterministic unlabeled observable vector `phi(x) in R^8` (`0` ground-truth labels!)."""
    if isinstance(probe_inputs, torch.Tensor):
        x_cpu = probe_inputs.detach().to(device="cpu")
        if x_cpu.ndim == 2 and not x_cpu.is_floating_point():
            x_f = x_cpu.to(torch.float64)
            seq_len = int(x_f.shape[1])
            v_f = float(max(vocab_size, int(x_cpu.max().item()) + 1))
            q_cut = 0.25 * v_f
            half_v = 0.5 * v_f
            half_pos = max(2, seq_len // 2)
            end_first = min(seq_len, half_pos + 1)
            n1 = float(max(1, end_first - 1))
            n2 = float(max(1, seq_len - half_pos))

            is_prot = (x_f[:, 0] < q_cut).to(torch.float64)
            is_act = 1.0 - is_prot
            s_par = math.sqrt(n1) * ((x_f[:, 1:end_first] % 2.0) * 2.0 - 1.0).mean(dim=1)
            s_hi = math.sqrt(n2) * (
                (x_f[:, half_pos:seq_len] >= half_v).to(torch.float64) * 2.0 - 1.0
            ).mean(dim=1)
            return torch.stack(
                [
                    is_act,
                    is_act * s_par,
                    is_act * s_hi,
                    is_act * s_par * s_hi,
                ],
                dim=1,
            ).contiguous()

        if x_cpu.ndim == 4:
            img = x_cpu.to(torch.float64)
            bsz, ch, h_sz, w_sz = (
                int(img.shape[0]),
                int(img.shape[1]),
                int(img.shape[2]),
                int(img.shape[3]),
            )
            c0 = img[:, 0].mean(dim=(1, 2))
            c1 = img[:, min(1, ch - 1)].mean(dim=(1, 2))
            c2 = img[:, min(2, ch - 1)].mean(dim=(1, 2))
            g_std = img.reshape(bsz, -1).std(dim=1, unbiased=False)
            h0, h1 = h_sz // 4, max(h_sz // 4 + 1, (3 * h_sz) // 4)
            w0, w1 = w_sz // 4, max(w_sz // 4 + 1, (3 * w_sz) // 4)
            center_lum = img[:, :, h0:h1, w0:w1].mean(dim=(1, 2, 3)) - img.mean(
                dim=(1, 2, 3)
            )
            dx = (
                (img[:, :, :, 1:] - img[:, :, :, :-1]).abs().mean(dim=(1, 2, 3))
                if w_sz > 1
                else torch.zeros(bsz, dtype=torch.float64)
            )
            dy = (
                (img[:, :, 1:, :] - img[:, :, :-1, :]).abs().mean(dim=(1, 2, 3))
                if h_sz > 1
                else torch.zeros(bsz, dtype=torch.float64)
            )
            return torch.stack(
                [
                    torch.ones(bsz, dtype=torch.float64),
                    c0,
                    c1,
                    c2,
                    g_std,
                    center_lum,
                    dx,
                    dy,
                ],
                dim=1,
            ).contiguous()

        flat_x = x_cpu.to(torch.float64).reshape(int(x_cpu.shape[0]), -1)
        bsz = int(flat_x.shape[0])
        mid = max(1, int(flat_x.shape[1]) // 2)
        m1 = flat_x[:, :mid].mean(dim=1)
        m2 = flat_x[:, mid:].mean(dim=1)
        sd = flat_x.std(dim=1, unbiased=False)
        mx = flat_x.abs().amax(dim=1)
        return torch.stack(
            [
                torch.ones(bsz, dtype=torch.float64),
                m1,
                m2,
                sd,
                mx,
                m1 * m2,
                m1 - m2,
                (flat_x > 0.0).to(torch.float64).mean(dim=1) * 2.0 - 1.0,
            ],
            dim=1,
        ).contiguous()

    if "label" in probe_inputs or "labels" in probe_inputs:
        raise ValueError("Unlabeled probe bank must NOT contain ground-truth labels!")
    ids = probe_inputs["input_ids"].detach().to(device="cpu", dtype=torch.float64)
    mask = (
        probe_inputs["attention_mask"].detach().to(device="cpu", dtype=torch.float64)
        if "attention_mask" in probe_inputs
        else torch.ones_like(ids)
    )
    bsz, max_l = int(ids.shape[0]), int(ids.shape[1])
    len_act = mask.sum(dim=1).clamp_min(1.0)
    v_mid = 15261.0
    norm_ids = (ids - v_mid) / v_mid

    len_feat = (len_act / float(max(1, max_l))) * 2.0 - 1.0
    mean_id = (norm_ids * mask).sum(dim=1) / len_act
    var_id = (((norm_ids - mean_id.unsqueeze(1)) ** 2) * mask).sum(dim=1) / len_act
    std_id = torch.sqrt(var_id + 1e-8)

    half_l = max(1, max_l // 2)
    mask_h1 = mask[:, :half_l]
    mask_h2 = mask[:, half_l:]
    par_h1 = ((((ids[:, :half_l] % 2.0) * 2.0 - 1.0) * mask_h1).sum(dim=1)) / (
        mask_h1.sum(dim=1).clamp_min(1.0)
    )
    hi_h2 = ((((ids[:, half_l:] >= 2500.0).to(torch.float64) * 2.0 - 1.0) * mask_h2).sum(dim=1)) / (
        mask_h2.sum(dim=1).clamp_min(1.0)
    )
    rare_all = ((((ids >= 8000.0).to(torch.float64) * 2.0 - 1.0) * mask).sum(dim=1)) / len_act
    return torch.stack(
        [
            torch.ones(bsz, dtype=torch.float64),
            len_feat,
            mean_id,
            std_id,
            par_h1,
            hi_h2,
            rare_all,
            par_h1 * hi_h2,
        ],
        dim=1,
    ).contiguous()


def compute_set_invariant_behavioral_signature(
    subject_mod: nn.Module,
    probe_inputs: torch.Tensor | Mapping[str, torch.Tensor],
    *,
    base_probs_fp64: torch.Tensor | None = None,
    label_remapper: Sequence[int] | None = None,
    cross_task_simplex_invariant: bool = False,
    ridge_phi: float = 0.05,
) -> torch.Tensor:
    """Compute set-invariant observable-conditioned behavioral moment signature (`Defect #4`).

    Sorts unlabeled probe examples canonically by raw input bytes before forward pass and
    computes `mu_P(theta) = (1/|P|) sum_{x in P} (p_theta(y|x) - p_base(y|x)) otimes phi(x)`
    (debiased by `(Sigma_{Phi,P} + lambda I)^{-1}` plus centered-logit slope & second/entropy
    moments) in `torch.float64` so disjoint `P_enc_gallery` and `P_enc_query` estimate the
    exact same coordinate functional with `0` shared probe rows and `0.0` row-shuffle error.
    """
    sorted_inputs = _canonical_sort_unlabeled_probe_bank(probe_inputs)
    vocab_sz = int(getattr(subject_mod, "vocab_size", 48) or 48)
    phi_64 = extract_unlabeled_observable_features_fp64(
        sorted_inputs, vocab_size=vocab_sz
    )
    z64 = _forward_any_subject_logits_fp64(
        subject_mod, sorted_inputs, label_remapper=label_remapper
    )
    log_p64 = F.log_softmax(z64, dim=-1)
    probs_64 = torch.exp(log_p64)
    centered_l64 = log_p64 - log_p64.mean(dim=-1, keepdim=True)

    n_rows = int(probs_64.shape[0])
    num_cls = int(probs_64.shape[1])
    d_phi = int(phi_64.shape[1])
    ridge = max(float(ridge_phi), 1e-4)
    gram_phi = (phi_64.transpose(0, 1) @ phi_64) / float(max(1, n_rows)) + (
        ridge * torch.eye(d_phi, dtype=torch.float64, device=phi_64.device)
    )

    if cross_task_simplex_invariant:
        sorted_p, _ = torch.sort(probs_64, dim=-1, descending=True)
        sorted_l, _ = torch.sort(centered_l64, dim=-1, descending=True)
        log_k = math.log(float(max(2, num_cls)))
        ent_norm = -(probs_64 * log_p64).sum(dim=-1) / log_k
        top1_ex = sorted_p[:, 0] - (1.0 / float(num_cls))
        top2_p = (
            sorted_p[:, 1]
            if num_cls >= 2
            else torch.zeros(n_rows, dtype=torch.float64)
        )
        margin_12 = sorted_p[:, 0] - top2_p
        simpson_ex = (probs_64 * probs_64).sum(dim=-1) - (1.0 / float(num_cls))
        perp_ratio = torch.exp(-(probs_64 * log_p64).sum(dim=-1)) / float(num_cls)
        l_std = centered_l64.std(dim=-1, unbiased=False)
        l_max = sorted_l[:, 0]
        tail_mass = (
            (1.0 - sorted_p[:, 0] - top2_p).clamp_min(0.0)
            if num_cls >= 3
            else torch.zeros(n_rows, dtype=torch.float64)
        )
        s_obs = torch.stack(
            [
                ent_norm,
                top1_ex,
                margin_12,
                simpson_ex,
                perp_ratio,
                0.25 * l_std,
                0.25 * l_max,
                tail_mass,
            ],
            dim=1,
        )
        mu_s = (s_obs.transpose(0, 1) @ phi_64) / float(max(1, n_rows))
        b_s = torch.linalg.solve(gram_phi, mu_s.transpose(0, 1)).transpose(0, 1)
        sigma_s = torch.sqrt(
            ((s_obs - s_obs.mean(dim=0, keepdim=True)) ** 2).mean(dim=0) + 1e-12
        )
        return torch.cat([b_s.reshape(-1), 0.20 * sigma_s], dim=0).contiguous()

    if base_probs_fp64 is None:
        p_base = torch.full_like(probs_64, 1.0 / float(max(1, num_cls)))
    else:
        p_base = base_probs_fp64.detach().to(device="cpu", dtype=torch.float64)
    delta_p = probs_64 - p_base

    # Exact preregistered full Gram ridge solve: B_P = mu_P (Sigma_{Phi,P} + lambda I)^{-1}
    mu_p = (delta_p.transpose(0, 1) @ phi_64) / float(max(1, n_rows))
    b_p = torch.linalg.solve(gram_phi, mu_p.transpose(0, 1)).transpose(0, 1)

    mu_l = (centered_l64.transpose(0, 1) @ phi_64) / float(max(1, n_rows))
    b_l = torch.linalg.solve(gram_phi, mu_l.transpose(0, 1)).transpose(0, 1)

    p_mean = probs_64.mean(dim=0, keepdim=True)
    sigma_p = torch.sqrt(((probs_64 - p_mean) ** 2).mean(dim=0) + 1e-12)

    ent = -(probs_64 * log_p64).sum(dim=-1, keepdim=True) / math.log(
        float(max(2, num_cls))
    )
    mu_h = (ent.transpose(0, 1) @ phi_64) / float(max(1, n_rows))
    h_p = torch.linalg.solve(gram_phi, mu_h.transpose(0, 1)).transpose(0, 1).squeeze(0)

    return torch.cat(
        [
            b_p.reshape(-1),
            0.40 * b_l.reshape(-1),
            0.08 * sigma_p,
            0.08 * h_p,
        ],
        dim=0,
    ).contiguous()


def _subject_signature_fp32(
    subject_mod: nn.Module,
    probe_inputs: torch.Tensor | Mapping[str, torch.Tensor],
) -> torch.Tensor:
    """Backward-compatible wrapper returning the set-invariant signature in float32."""
    return compute_set_invariant_behavioral_signature(subject_mod, probe_inputs).to(
        torch.float32
    )


class BehavioralSurfaceMetaNet(nn.Module):
    """Set-invariant behavioral moment signature -> target behavioral logit surface meta-net."""

    def __init__(self, in_dim: int, hidden_width: int, out_dim: int) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_width = hidden_width
        self.out_dim = out_dim
        self.register_buffer(
            "sig_mean", torch.zeros((1, in_dim), dtype=torch.float32)
        )
        self.enc_fc1 = nn.Linear(in_dim, hidden_width)
        self.enc_ln = nn.LayerNorm(hidden_width)
        self.dec_fc2 = nn.Linear(hidden_width, out_dim)
        nn.init.normal_(self.enc_fc1.weight, mean=0.0, std=0.05 / math.sqrt(float(in_dim)))
        nn.init.zeros_(self.enc_fc1.bias)
        nn.init.normal_(
            self.dec_fc2.weight, mean=0.0, std=0.05 / math.sqrt(float(hidden_width))
        )
        nn.init.zeros_(self.dec_fc2.bias)

    def set_train_signature_center(self, train_sig_mat: torch.Tensor) -> None:
        with torch.no_grad():
            mean_v = train_sig_mat.detach().to(
                device=self.sig_mean.device, dtype=self.sig_mean.dtype
            ).mean(dim=0, keepdim=True)
            self.sig_mean.copy_(mean_v)

    def encode(self, sig: torch.Tensor) -> torch.Tensor:
        work_dt = self.enc_fc1.weight.dtype
        work_dev = self.enc_fc1.weight.device
        centered = sig.to(device=work_dev, dtype=work_dt) - self.sig_mean.to(
            device=work_dev, dtype=work_dt
        )
        h = F.silu(self.enc_ln(self.enc_fc1(centered)))
        return h.to(torch.float64)

    def forward(self, sig: torch.Tensor) -> torch.Tensor:
        work_dt = self.enc_fc1.weight.dtype
        work_dev = self.enc_fc1.weight.device
        centered = sig.to(device=work_dev, dtype=work_dt) - self.sig_mean.to(
            device=work_dev, dtype=work_dt
        )
        h = F.silu(self.enc_ln(self.enc_fc1(centered)))
        return self.dec_fc2(h).to(torch.float32)


def _apply_cohort_c1_multilayer_deltas(
    source_fp32: ControlledFullCkptTransformer,
    deltas: Mapping[str, torch.Tensor],
    *,
    work_device: torch.device | str = "cpu",
) -> ControlledFullCkptTransformer:
    """Apply frozen multi-layer deltas onto a fresh clone without mutating `source_fp32` or `deltas`."""
    w_dev = torch.device(work_device)
    edited = copy.deepcopy(source_fp32).to(device=w_dev, dtype=torch.float32)
    edited.eval()
    with torch.no_grad():
        blk1 = edited.blocks[-1]
        assert isinstance(blk1, ControlledTransformerBlock)
        blk1.ffn_out.weight.add_(
            deltas["blocks.1.ffn_out.weight"].detach().to(device=w_dev, dtype=torch.float32)
        )
        edited.head.weight.add_(
            deltas["head.weight"].detach().to(device=w_dev, dtype=torch.float32)
        )
        if edited.head.bias is not None and "head.bias" in deltas:
            edited.head.bias.add_(
                deltas["head.bias"].detach().to(device=w_dev, dtype=torch.float32)
            )
    tag_fp32_reference_subject(edited)
    return edited


def _compile_source_local_multilayer_edit(
    source_fp32: ControlledFullCkptTransformer,
    target_opt_probs_fp64: torch.Tensor,
    p_opt: torch.Tensor,
    p_val: torch.Tensor,
    *,
    lora_rank: int = 4,
    ridge_lam: float = 0.25,
    work_device: torch.device | str = "cpu",
) -> tuple[ControlledFullCkptTransformer, dict[str, torch.Tensor]]:
    """Compile a gauge-equivariant source-local trunk (`-G^T A` SVD_r) + dual-Gram readout edit."""
    w_dev = torch.device(work_device)
    edited = copy.deepcopy(source_fp32).to(device=w_dev, dtype=torch.float32)
    edited.eval()
    p_opt_cpu = p_opt.detach().to(device="cpu")
    p_val_cpu = p_val.detach().to(device="cpu")
    p_opt_dev = p_opt.detach().to(device=w_dev)
    p_val_dev = p_val.detach().to(device=w_dev)
    tgt_opt_cpu = target_opt_probs_fp64.detach().to(device="cpu", dtype=torch.float64)

    is_prot_opt = p_opt_cpu[:, 0] < 12
    with torch.no_grad():
        src_opt_probs = _subject_probs_fp64(edited, p_opt_dev)
    blended_target = torch.where(
        is_prot_opt.unsqueeze(1), src_opt_probs, tgt_opt_cpu
    )
    centered_target_logits = torch.log(blended_target.clamp_min(1e-7))
    centered_target_logits = centered_target_logits - centered_target_logits.mean(
        dim=-1, keepdim=True
    )

    last_blk = edited.blocks[-1]
    assert isinstance(last_blk, ControlledTransformerBlock)
    captured_a: list[torch.Tensor] = []
    captured_g: list[torch.Tensor] = []

    def _fwd_hook(_m: nn.Module, inp: tuple[Any, ...], _out: Any) -> None:
        captured_a.append(inp[0].detach().to(device="cpu", dtype=torch.float64))

    def _bwd_hook(_m: nn.Module, _gin: Any, gout: tuple[Any, ...]) -> None:
        captured_g.append(gout[0].detach().to(device="cpu", dtype=torch.float64))

    hf = last_blk.ffn_out.register_forward_hook(_fwd_hook)
    hb = last_blk.ffn_out.register_full_backward_hook(_bwd_hook)
    try:
        for p in edited.parameters():
            p.requires_grad_(False)
        last_blk.ffn_in.weight.requires_grad_(True)
        last_blk.ffn_out.weight.requires_grad_(True)
        logits_opt = edited(p_opt_dev)
        log_p = F.log_softmax(logits_opt, dim=-1)
        kl_loss = -(
            blended_target.to(device=w_dev, dtype=torch.float32) * log_p
        ).sum(dim=-1).mean()
        kl_loss.backward()
    finally:
        hf.remove()
        hb.remove()
        edited.zero_grad(set_to_none=True)
        for p in edited.parameters():
            p.requires_grad_(False)

    a_tok = captured_a[0].reshape(-1, int(last_blk.ffn_out.in_features))
    g_tok = captured_g[0].reshape(-1, int(last_blk.ffn_out.out_features))
    neg_gt_a = -(g_tok.transpose(0, 1) @ a_tok) / float(max(1, int(p_opt_cpu.shape[0])))
    u_svd, s_svd, vh_svd = torch.linalg.svd(neg_gt_a, full_matrices=False)
    r_eff = min(lora_rank, int(s_svd.numel()))
    low_rank_dir = (u_svd[:, :r_eff] * s_svd[:r_eff]) @ vh_svd[:r_eff, :]
    dir_norm = float(torch.linalg.norm(low_rank_dir).item())
    trunk_step = 0.12 / max(dir_norm, 1e-6)
    dw_trunk = (trunk_step * low_rank_dir).to(device="cpu", dtype=torch.float32)

    is_prot_val = p_val_cpu[:, 0] < 12
    with _temp_forward_module_on_device(source_fp32, w_dev) as src_on_dev:
        src_val_probs = _subject_probs_fp64(src_on_dev, p_val_dev)

    with torch.no_grad():
        last_blk.ffn_out.weight.add_(dw_trunk.to(device=w_dev, dtype=torch.float32))
        _, h_opt_after = edited.forward_with_penultimate(p_opt_dev)

    h_opt_64 = h_opt_after.detach().to(device="cpu", dtype=torch.float64)
    w0_64 = edited.head.weight.detach().to(device="cpu", dtype=torch.float64)
    b0_64 = (
        edited.head.bias.detach().to(device="cpu", dtype=torch.float64)
        if edited.head.bias is not None
        else torch.zeros(edited.num_classes, dtype=torch.float64)
    )
    base_centered = h_opt_64 @ w0_64.transpose(0, 1) + b0_64
    base_centered = base_centered - base_centered.mean(dim=-1, keepdim=True)
    residual_y = centered_target_logits - base_centered

    head_sol = solve_dual_gram_ridge_head(
        h_opt_64,
        residual_y,
        base_feature_ridge=ridge_lam,
        bias_ridge=ridge_lam,
    )
    dw_head = head_sol.delta_weight.to(device="cpu", dtype=torch.float32)
    db_head = head_sol.delta_bias.to(device="cpu", dtype=torch.float32)

    with torch.no_grad():
        edited.head.weight.add_(dw_head.to(device=w_dev, dtype=torch.float32))
        if edited.head.bias is not None:
            edited.head.bias.add_(db_head.to(device=w_dev, dtype=torch.float32))

    if bool(is_prot_val.any()):
        ed_val_probs = _subject_probs_fp64(edited, p_val_dev)
        prot_val_tv = full_total_variation(
            src_val_probs[is_prot_val], ed_val_probs[is_prot_val]
        )
        if prot_val_tv > 0.12:
            with torch.no_grad():
                last_blk.ffn_out.weight.sub_(
                    0.5 * dw_trunk.to(device=w_dev, dtype=torch.float32)
                )
                edited.head.weight.sub_(
                    0.5 * dw_head.to(device=w_dev, dtype=torch.float32)
                )
                if edited.head.bias is not None:
                    edited.head.bias.sub_(
                        0.5 * db_head.to(device=w_dev, dtype=torch.float32)
                    )
            dw_trunk = 0.5 * dw_trunk
            dw_head = 0.5 * dw_head
            db_head = 0.5 * db_head

    edited = edited.to("cpu")
    tag_fp32_reference_subject(edited)
    deltas = {
        "blocks.1.ffn_out.weight": dw_trunk.to(device="cpu", dtype=torch.float32).contiguous(),
        "head.bias": db_head.to(device="cpu", dtype=torch.float32).contiguous(),
        "head.weight": dw_head.to(device="cpu", dtype=torch.float32).contiguous(),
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


def _encode_signatures_rowwise_fp64(
    meta_mod: BehavioralSurfaceMetaNet,
    sig_mat_fp64: torch.Tensor,
) -> torch.Tensor:
    """Encode each subject signature individually `(1, D)` so batch size never causes GEMM tile drift."""
    rows: list[torch.Tensor] = []
    with torch.no_grad():
        for idx in range(int(sig_mat_fp64.shape[0])):
            h_i = meta_mod.encode(sig_mat_fp64[idx : idx + 1].to(torch.float32))
            rows.append(h_i.squeeze(0).detach().to(device="cpu", dtype=torch.float64))
    return _normalize_rows_fp64(torch.stack(rows, dim=0))


def fit_crossed_3x4_phase_a_packet(
    *,
    cohort_id: str,
    train_subjects: Sequence[Mapping[str, Any]],
    gallery_fp32_subjects: Sequence[Mapping[str, Any]],
    p_enc_gallery: torch.Tensor | Mapping[str, torch.Tensor],
    p_opt: torch.Tensor | Mapping[str, torch.Tensor],
    p_val: torch.Tensor | Mapping[str, torch.Tensor],
    primary_meta_hidden: int = 64,
    meta_epochs: int = 90,
    device: torch.device | str = "cpu",
    release_fp32_sources_after_quant: bool = False,
) -> dict[str, Any]:
    """Phase A: Fit `3 x 4` + `0.5x` meta-models strictly on `(P_enc_gallery, P_opt, P_val)`.

    Receives ZERO `P_enc_query` or `D_eval_dev` inputs (`Defect #5` Phase-A isolation).
    """
    dev = torch.device(device)
    n_train = len(train_subjects)
    if n_train < 2:
        raise ValueError("Need >= 2 train_cal subjects for Phase-A fitting.")

    for s in [*train_subjects, *gallery_fp32_subjects]:
        tag_fp32_reference_subject(s["model_fp32"])

    all_fp32_gallery_mods = [s["model_fp32"] for s in gallery_fp32_subjects]
    gal_sig_list: list[torch.Tensor] = []
    for m, s in zip(all_fp32_gallery_mods, gallery_fp32_subjects):
        with _temp_forward_module_on_device(m, dev) as m_on_dev:
            gal_sig_list.append(
                compute_set_invariant_behavioral_signature(
                    m_on_dev,
                    p_enc_gallery,
                    label_remapper=s.get("label_remapper"),
                )
            )
    fp32_gallery_sigs_64 = torch.stack(gal_sig_list, dim=0)
    in_sig_dim = int(fp32_gallery_sigs_64.shape[1])

    with _temp_forward_module_on_device(
        train_subjects[0]["model_fp32"], dev
    ) as tr0_on_dev:
        sample_opt_probs = _subject_probs_fp64(
            tr0_on_dev,
            p_opt,
            label_remapper=train_subjects[0].get("label_remapper"),
        )
    n_opt_rows = int(sample_opt_probs.shape[0])
    num_cls = int(sample_opt_probs.shape[1])
    out_opt_dim = n_opt_rows * num_cls

    def _fit_capacity_family(
        hidden_width: int,
        capacity_tag: str,
        meta_precisions: Sequence[tuple[str, str]],
    ) -> list[dict[str, Any]]:
        fitted_cells: list[dict[str, Any]] = []
        train_arms = (
            ("train_FP32_full_subjects", "FP32", False),
            ("train_INT8_full_subjects_only", "INT8_per_channel_sym", True),
            ("train_INT4_full_subjects_only", "INT4_group64_sym", True),
        )

        for train_arm_id, subj_scheme, forbid_fp32 in train_arms:
            gc.collect()
            cuda_base_bytes = 0
            was_tracing = tracemalloc.is_tracing()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
                _sync_if_cuda(dev)
                cuda_base_bytes = int(torch.cuda.memory_allocated(dev))
                torch.cuda.reset_peak_memory_stats(dev)
            else:
                if not was_tracing:
                    tracemalloc.start()
                else:
                    tracemalloc.reset_peak()

            cpu_tensor_peak = 0
            resident_source_tensors = (
                []
                if release_fp32_sources_after_quant
                else _collect_live_module_tensors([s["model_fp32"] for s in train_subjects])
            )

            # 1. Quantize / stage full checkpoints (`Embeddings + Trunk + Head`)
            _sync_if_cuda(dev)
            t_q0 = time.perf_counter()
            active_train_mods: list[nn.Module] = []
            subj_audits: list[dict[str, Any]] = []
            scale_tensors_live: list[torch.Tensor] = []
            offline_subj_payload_bytes = 0

            if subj_scheme == "FP32":
                for s in train_subjects:
                    src_m = s["model_fp32"]
                    ptr_aud = count_unique_params_by_data_ptr(src_m)
                    u_cnt = int(ptr_aud["unique_params_by_data_ptr"])
                    staged_m = (
                        copy.deepcopy(src_m).to(dev) if dev.type == "cuda" else src_m
                    )
                    tag_fp32_reference_subject(staged_m)
                    active_train_mods.append(staged_m)
                    fp32_b = u_cnt * 4
                    offline_subj_payload_bytes += fp32_b
                    subj_audits.append(
                        {
                            "converted_fraction_of_unique_params": 1.0,
                            "converted_tensor_count": sum(
                                1
                                for sub in staged_m.modules()
                                if isinstance(sub, ELIGIBLE_QUANT_MODULE_TYPES)
                            ),
                            "exact_serialized_total_payload_bytes": fp32_b,
                            "forward_arithmetic_dtype": "FP32",
                            "unique_params_by_data_ptr": u_cnt,
                        }
                    )
                    if dev.type == "cpu":
                        cpu_tensor_peak = max(
                            cpu_tensor_peak,
                            _unique_storage_bytes_of_tensors(
                                [
                                    *resident_source_tensors,
                                    *_collect_live_module_tensors(active_train_mods),
                                ]
                            ),
                        )
            else:
                for s in train_subjects:
                    src_m = s["model_fp32"]
                    if dev.type == "cpu":
                        # Before/during quantizing subject k: already-resident quantized mods + transient source FP32
                        transient_src = _collect_live_module_tensors([src_m])
                    else:
                        transient_src = []
                    q_m, q_aud = quantize_full_module_with_audit(
                        src_m,
                        subj_scheme,
                        forward_dtype="BF16",
                        work_device=dev,
                        target_device=dev,
                    )
                    active_train_mods.append(q_m)
                    subj_audits.append(q_aud)
                    offline_subj_payload_bytes += int(
                        q_aud["exact_serialized_total_payload_bytes"]
                    )
                    scale_tensors_live.extend(
                        q_aud["fixed_scales_by_canonical_param"].values()
                    )
                    if dev.type == "cpu":
                        cpu_tensor_peak = max(
                            cpu_tensor_peak,
                            _unique_storage_bytes_of_tensors(
                                [
                                    *resident_source_tensors,
                                    *transient_src,
                                    *_collect_live_module_tensors(active_train_mods),
                                    *scale_tensors_live,
                                ]
                            ),
                        )

            _sync_if_cuda(dev)
            quant_and_pack_ms = (time.perf_counter() - t_q0) * 1000.0

            watched: list[nn.Module] = [*all_fp32_gallery_mods, *active_train_mods]
            with ZeroFp32SubjectForwardGuard(
                watched, forbid_fp32_subject_forwards=forbid_fp32
            ) as guard:
                # 2. End-to-end full-checkpoint behavioral signature & target forwards
                _sync_if_cuda(dev)
                t_fwd0 = time.perf_counter()
                tr_sigs: list[torch.Tensor] = []
                tr_opt_targets: list[torch.Tensor] = []
                tr_val_targets: list[torch.Tensor] = []
                for q_m, s_info in zip(active_train_mods, train_subjects):
                    remapper = s_info.get("label_remapper")
                    sig_64 = compute_set_invariant_behavioral_signature(
                        q_m, p_enc_gallery, label_remapper=remapper
                    )
                    tr_sigs.append(sig_64.to(device=dev, dtype=torch.float32))
                    p_opt_q = _subject_probs_fp64(
                        q_m, p_opt, label_remapper=remapper
                    ).to(device=dev, dtype=torch.float32)
                    p_val_q = _subject_probs_fp64(
                        q_m, p_val, label_remapper=remapper
                    ).to(device=dev, dtype=torch.float32)
                    tr_opt_targets.append(p_opt_q)
                    tr_val_targets.append(p_val_q)
                x_sig_mat = torch.stack(tr_sigs, dim=0)
                y_opt_mat = torch.stack(tr_opt_targets, dim=0)
                y_val_mat = torch.stack(tr_val_targets, dim=0)
                _sync_if_cuda(dev)
                sig_fwd_ms = (time.perf_counter() - t_fwd0) * 1000.0

                # 3. Meta-encoder / behavioral surface predictor optimization
                _sync_if_cuda(dev)
                t_opt0 = time.perf_counter()
                torch.manual_seed(DETERMINISTIC_LANE_C_SEED + hidden_width)
                meta_net = BehavioralSurfaceMetaNet(
                    in_sig_dim, hidden_width, out_opt_dim
                ).to(dev)
                meta_net.set_train_signature_center(x_sig_mat)
                opt_meta = torch.optim.AdamW(
                    meta_net.parameters(), lr=1.8e-2, weight_decay=2e-2
                )
                meta_net.train()
                for _ in range(meta_epochs):
                    opt_meta.zero_grad()
                    pred_flat = meta_net(x_sig_mat).view(
                        n_train, n_opt_rows, num_cls
                    )
                    log_pred = F.log_softmax(pred_flat, dim=-1)
                    loss = -(y_opt_mat * log_pred).sum(dim=-1).mean()
                    loss.backward()
                    opt_meta.step()
                meta_net.eval()
                opt_state_bytes = _measure_optimizer_state_bytes(
                    list(meta_net.parameters()), opt_meta
                )
                if dev.type == "cpu":
                    cpu_tensor_peak = max(
                        cpu_tensor_peak,
                        _unique_storage_bytes_of_tensors(
                            [
                                *resident_source_tensors,
                                *_collect_live_module_tensors(active_train_mods),
                                *scale_tensors_live,
                                x_sig_mat,
                                y_opt_mat,
                                y_val_mat,
                                *_collect_live_module_tensors([meta_net]),
                                *_collect_optimizer_tensors(opt_meta),
                            ]
                        ),
                    )
                for mp in meta_net.parameters():
                    mp.requires_grad_(False)
                _sync_if_cuda(dev)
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

            if dev.type == "cuda":
                _sync_if_cuda(dev)
                arm_cuda_peak = max(
                    0, int(torch.cuda.max_memory_allocated(dev)) - cuda_base_bytes
                )
                py_heap_peak = 0
                arm_live_resident_subj = _unique_storage_bytes_of_tensors(
                    _collect_live_module_tensors(active_train_mods)
                )
            else:
                _, py_heap_peak = tracemalloc.get_traced_memory()
                if not was_tracing:
                    tracemalloc.stop()
                arm_cuda_peak = 0
                arm_live_resident_subj = _unique_storage_bytes_of_tensors(
                    _collect_live_module_tensors(active_train_mods)
                )

            meta_net_cpu = copy.deepcopy(meta_net).to("cpu")
            train_meta_live_bytes = _unique_storage_bytes_of_tensors(
                _collect_live_module_tensors([meta_net_cpu])
            )
            # Compile Phase-A anchor multi-layer delta strictly on (p_opt, p_val) if C1 Transformer
            phase_a_anchor_deltas: dict[str, torch.Tensor] = {}
            if isinstance(train_subjects[0]["model_fp32"], ControlledFullCkptTransformer) and isinstance(
                p_opt, torch.Tensor
            ) and isinstance(p_val, torch.Tensor):
                with torch.no_grad():
                    anchor_pred = meta_net_cpu(
                        fp32_gallery_sigs_64[1:2].to(torch.float32)
                    ).view(n_opt_rows, num_cls)
                    anchor_probs = torch.softmax(anchor_pred.to(torch.float64), dim=-1)
                _, phase_a_anchor_deltas = _compile_source_local_multilayer_edit(
                    train_subjects[0]["model_fp32"],
                    anchor_probs,
                    p_opt,
                    p_val,
                    work_device=dev,
                )

            for meta_tag, meta_scheme in meta_precisions:
                if meta_scheme == "FP32":
                    q_meta, meta_aud = quantize_full_module_with_audit(
                        meta_net_cpu,
                        meta_scheme,
                        forward_dtype="FP32",
                        work_device="cpu",
                        target_device="cpu",
                    )
                    meta_pack_deq_ms = 0.0
                else:
                    _sync_if_cuda(dev)
                    t_deq0 = time.perf_counter()
                    q_meta, meta_aud = quantize_full_module_with_audit(
                        meta_net_cpu,
                        meta_scheme,
                        forward_dtype="BF16",
                        work_device="cpu",
                        target_device="cpu",
                    )
                    meta_pack_deq_ms = max(
                        0.0, (time.perf_counter() - t_deq0) * 1000.0
                    )
                total_wall_ms = (
                    quant_and_pack_ms + meta_pack_deq_ms + sig_fwd_ms + meta_fit_ms
                )
                assert isinstance(q_meta, BehavioralSurfaceMetaNet)
                gal_latents_fp64 = _encode_signatures_rowwise_fp64(
                    q_meta, fp32_gallery_sigs_64
                )

                q_meta_live_bytes = int(meta_aud["live_resident_module_bytes"])
                if dev.type == "cuda":
                    live_peak_bytes = int(
                        max(
                            arm_cuda_peak,
                            arm_live_resident_subj + train_meta_live_bytes,
                        )
                    )
                else:
                    live_peak_bytes = int(
                        max(
                            cpu_tensor_peak + py_heap_peak,
                            arm_live_resident_subj + train_meta_live_bytes,
                        )
                    )

                sample_aud = subj_audits[0]
                fitted_cells.append(
                    {
                        "capacity_arm": capacity_tag,
                        "cohort_id": cohort_id,
                        "converted_fraction_of_unique_params": sample_aud[
                            "converted_fraction_of_unique_params"
                        ],
                        "converted_tensor_count_per_subject": sample_aud[
                            "converted_tensor_count"
                        ],
                        "cuda_max_memory_allocated_bytes": arm_cuda_peak,
                        "deployed_meta_live_resident_bytes": q_meta_live_bytes,
                        "deployed_meta_module": q_meta,
                        "deployed_meta_precision": meta_tag,
                        "deployed_meta_serialized_bytes": int(
                            meta_aud["exact_serialized_total_payload_bytes"]
                        ),
                        "end_to_end_signature_forward_wall_clock_ms": round(
                            sig_fwd_ms, 3
                        ),
                        "fp32_subject_forwards_during_training": fp32_fwds_recorded,
                        "full_ckpt_quantization_wall_clock_ms": round(
                            quant_and_pack_ms, 3
                        ),
                        "gallery_latents_fp64": gal_latents_fp64,
                        "live_peak_working_memory_bytes": live_peak_bytes,
                        "live_resident_subject_working_bytes": arm_live_resident_subj,
                        "offline_serialized_subject_payload_bytes": (
                            offline_subj_payload_bytes
                        ),
                        "optimizer_and_meta_fit_wall_clock_ms": round(meta_fit_ms, 3),
                        "optimizer_state_bytes": opt_state_bytes,
                        "packing_and_dequantization_wall_clock_ms": round(
                            meta_pack_deq_ms, 3
                        ),
                        "phase_a_anchor_deltas": {
                            dk: dv.clone() for dk, dv in phase_a_anchor_deltas.items()
                        },
                        "python_tracemalloc_peak_bytes": int(py_heap_peak),
                        "quantized_subject_forwards_during_training": quant_fwds_recorded,
                        "subject_forward_arithmetic_dtype": sample_aud[
                            "forward_arithmetic_dtype"
                        ],
                        "synchronized_training_wall_clock_ms": round(total_wall_ms, 3),
                        "train_subject_arm": train_arm_id,
                    }
                )

            if dev.type == "cuda":
                del active_train_mods, meta_net, opt_meta, x_sig_mat, y_opt_mat, y_val_mat
                gc.collect()
                torch.cuda.empty_cache()

        return fitted_cells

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

    primary_fitted = _fit_capacity_family(
        primary_meta_hidden, "1p0x_primary", primary_precisions
    )
    half_fitted = _fit_capacity_family(
        max(8, primary_meta_hidden // 2),
        "0p5x_smaller_meta_capacity",
        half_cap_precisions,
    )

    fitted_state = {
        "cohort_id": cohort_id,
        "fp32_gallery_sigs_fp64": fp32_gallery_sigs_64,
        "half_capacity_0p5x_fitted": half_fitted,
        "n_opt_rows": n_opt_rows,
        "n_train": n_train,
        "num_classes": num_cls,
        "primary_3x4_fitted": primary_fitted,
    }
    packet_sha = compute_lane_c_fitted_packet_sha256(fitted_state)
    return {
        "fitted_packet_sha256": packet_sha,
        "fitted_state": fitted_state,
        "phase_a_d_eval_dev_queries": 0,
        "phase_a_p_enc_query_queries": 0,
    }


def _compile_real_hf_head_and_trunk_edit_on_opt_val(
    parent_fp32: nn.Module,
    target_opt_probs_fp64: torch.Tensor,
    p_opt: torch.Tensor | Mapping[str, torch.Tensor],
    p_val: torch.Tensor | Mapping[str, torch.Tensor],
    *,
    ridge_lam: float = 0.35,
    work_device: torch.device | str = "cpu",
) -> tuple[nn.Module, dict[str, torch.Tensor], list[str]]:
    """Compile hook-free local-frame `Trunk + Head` edit on `(P_opt, P_val)` on `work_device`."""
    w_dev = torch.device(work_device)
    edited = copy.deepcopy(parent_fp32).to(device=w_dev, dtype=torch.float32)
    edited.eval()

    head_name, head_mod, trunk_name, trunk_mod, _, _ = (
        audit_head_hook_parity_on_2_public_examples(edited, p_opt)
    )
    tgt_probs = target_opt_probs_fp64.detach().to(device="cpu", dtype=torch.float64)
    centered_tgt = torch.log(tgt_probs.clamp_min(1e-7))
    centered_tgt = centered_tgt - centered_tgt.mean(dim=-1, keepdim=True)

    deltas: dict[str, torch.Tensor] = {}
    edited_layer_names: list[str] = []

    is_eligible_trunk = trunk_name is not None and (
        isinstance(trunk_mod, nn.Linear)
        or (
            isinstance(trunk_mod, nn.Conv2d)
            and tuple(trunk_mod.kernel_size) == (1, 1)
            and trunk_mod.groups == 1
        )
    )
    if is_eligible_trunk:
        assert trunk_name is not None
        assert isinstance(trunk_mod, (nn.Linear, nn.Conv2d))
        orig_req_grad = {
            pname: bool(p.requires_grad)
            for pname, p in edited.named_parameters(remove_duplicate=False)
        }
        grad_w_64: torch.Tensor | None = None
        try:
            for p in edited.parameters():
                p.requires_grad_(False)
            trunk_mod.weight.requires_grad_(True)
            edited.zero_grad(set_to_none=True)
            with torch.enable_grad():
                if isinstance(p_opt, torch.Tensor):
                    inp_o = (
                        p_opt.to(device=w_dev, dtype=torch.float32)
                        if p_opt.is_floating_point()
                        else p_opt.to(device=w_dev)
                    )
                    out_o = edited(inp_o)
                else:
                    prep_o = _prepare_model_inputs(edited, dict(p_opt), w_dev)
                    assert isinstance(prep_o, dict)
                    out_o = edited(**prep_o)
                z_o = (
                    out_o.logits
                    if hasattr(out_o, "logits")
                    else (
                        out_o.prediction_logits
                        if hasattr(out_o, "prediction_logits")
                        else out_o
                    )
                )
                if isinstance(z_o, tuple):
                    z_o = z_o[0]
                if z_o.ndim == 3:
                    z_o = z_o[:, 0, :]
                elif z_o.ndim > 2:
                    z_o = z_o.reshape(int(z_o.shape[0]), -1)
                if int(z_o.shape[-1]) == int(tgt_probs.shape[-1]):
                    lp_o = F.log_softmax(z_o, dim=-1)
                    loss_o = -(
                        tgt_probs.to(device=w_dev, dtype=torch.float32) * lp_o
                    ).sum(dim=-1).mean()
                else:
                    loss_o = (z_o[:, : min(int(z_o.shape[1]), 8)] ** 2).mean()
                loss_o.backward()
            if trunk_mod.weight.grad is not None:
                grad_w_64 = trunk_mod.weight.grad.detach().to(
                    device="cpu", dtype=torch.float64
                )
        finally:
            edited.zero_grad(set_to_none=True)
            for pname, p in edited.named_parameters(remove_duplicate=False):
                p.requires_grad_(orig_req_grad.get(pname, False))

        if grad_w_64 is not None:
            if isinstance(trunk_mod, nn.Linear):
                neg_grad_2d = -grad_w_64
                u_s, s_s, vh_s = torch.linalg.svd(neg_grad_2d, full_matrices=False)
                r_e = min(8, int(s_s.numel()))
                lr_dir = (u_s[:, :r_e] * s_s[:r_e]) @ vh_s[:r_e, :]
                step_t = 0.08 / max(float(torch.linalg.norm(lr_dir).item()), 1e-6)
                dw_t_cpu = (
                    (step_t * lr_dir).to(device="cpu", dtype=torch.float32).contiguous()
                )
                with torch.no_grad():
                    trunk_mod.weight.add_(
                        dw_t_cpu.to(device=w_dev, dtype=trunk_mod.weight.dtype)
                    )
                deltas[f"{trunk_name}.weight"] = dw_t_cpu
                edited_layer_names.append(trunk_name)
            elif isinstance(trunk_mod, nn.Conv2d):
                out_c = int(trunk_mod.out_channels)
                in_c = int(trunk_mod.in_channels)
                neg_grad_2d = -grad_w_64.reshape(out_c, in_c)
                u_s, s_s, vh_s = torch.linalg.svd(neg_grad_2d, full_matrices=False)
                r_e = min(8, int(s_s.numel()))
                lr_dir = (u_s[:, :r_e] * s_s[:r_e]) @ vh_s[:r_e, :]
                step_t = 0.08 / max(float(torch.linalg.norm(lr_dir).item()), 1e-6)
                dw_c_cpu = (
                    (step_t * lr_dir)
                    .reshape(trunk_mod.weight.shape)
                    .to(device="cpu", dtype=torch.float32)
                    .contiguous()
                )
                with torch.no_grad():
                    trunk_mod.weight.add_(
                        dw_c_cpu.to(device=w_dev, dtype=trunk_mod.weight.dtype)
                    )
                deltas[f"{trunk_name}.weight"] = dw_c_cpu
                edited_layer_names.append(trunk_name)

    # Capture penultimate activations at `head_mod` on `p_opt` and fit dual-Gram readout head
    cap_h: list[torch.Tensor] = []

    def _head_in_hk(_m: nn.Module, inp: tuple[Any, ...], _out: Any) -> None:
        cap_h.append(inp[0].detach().to(device="cpu", dtype=torch.float64))

    hh = head_mod.register_forward_hook(_head_in_hk)
    try:
        with torch.no_grad():
            if isinstance(p_opt, torch.Tensor):
                inp_h = (
                    p_opt.to(device=w_dev, dtype=torch.float32)
                    if p_opt.is_floating_point()
                    else p_opt.to(device=w_dev)
                )
                _ = edited(inp_h)
            else:
                prep_h = _prepare_model_inputs(edited, dict(p_opt), w_dev)
                assert isinstance(prep_h, dict)
                _ = edited(**prep_h)
    finally:
        hh.remove()

    h_raw = cap_h[-1]
    h_opt_64 = h_raw[:, 0, :] if h_raw.ndim == 3 else h_raw.reshape(int(tgt_probs.shape[0]), -1)
    k_tgt = int(tgt_probs.shape[1])
    d_in = int(h_opt_64.shape[1])

    if int(head_mod.out_features) != k_tgt:
        new_head = nn.Linear(d_in, k_tgt, bias=True).to(
            device=w_dev, dtype=torch.float32
        )
        nn.init.zeros_(new_head.weight)
        nn.init.zeros_(new_head.bias)
        _set_dotted_module(edited, head_name, new_head)
        head_mod = new_head

    w0_64 = head_mod.weight.detach().to(device="cpu", dtype=torch.float64)
    b0_64 = (
        head_mod.bias.detach().to(device="cpu", dtype=torch.float64)
        if head_mod.bias is not None
        else torch.zeros(k_tgt, dtype=torch.float64)
    )
    base_c = h_opt_64 @ w0_64.transpose(0, 1) + b0_64
    base_c = base_c - base_c.mean(dim=-1, keepdim=True)
    res_y = centered_tgt - base_c

    sol_h = solve_dual_gram_ridge_head(
        h_opt_64,
        res_y,
        base_feature_ridge=ridge_lam,
        bias_ridge=ridge_lam,
    )
    dw_h = sol_h.delta_weight.to(device="cpu", dtype=torch.float32).contiguous()
    db_h = sol_h.delta_bias.to(device="cpu", dtype=torch.float32).contiguous()
    with torch.no_grad():
        head_mod.weight.add_(dw_h.to(device=w_dev, dtype=head_mod.weight.dtype))
        if head_mod.bias is not None:
            head_mod.bias.add_(db_h.to(device=w_dev, dtype=head_mod.bias.dtype))
    deltas[f"{head_name}.weight"] = dw_h
    if head_mod.bias is not None:
        deltas[f"{head_name}.bias"] = db_h
    edited_layer_names.append(head_name)

    # Touch `p_val` strictly inside pre-eval compilation on `work_device` for finite-logit step verification
    val_probs = _subject_probs_fp64(edited, p_val)
    if not bool(torch.isfinite(val_probs).all()):
        raise RuntimeError("Non-finite validation probabilities during pre-eval edit compilation!")

    edited = edited.to("cpu")
    tag_fp32_reference_subject(edited)
    return edited, deltas, edited_layer_names


def _set_dotted_module(root: nn.Module, dotted_name: str, new_sub: nn.Module) -> None:
    parts = dotted_name.split(".")
    cur: nn.Module = root
    for seg in parts[:-1]:
        cur = getattr(cur, seg)
    setattr(cur, parts[-1], new_sub)
    if (
        parts[-1] == "decoder"
        and isinstance(new_sub, nn.Linear)
        and new_sub.bias is not None
        and isinstance(getattr(cur, "bias", None), nn.Parameter)
    ):
        cur.bias = new_sub.bias


def _apply_generic_multilayer_deltas(
    base_mod: nn.Module,
    deltas: Mapping[str, torch.Tensor],
    *,
    target_num_classes: int | None = None,
    head_name: str | None = None,
    work_device: torch.device | str = "cpu",
) -> nn.Module:
    """Apply frozen multi-layer parameter deltas onto a fresh `FP32` module copy on `work_device`."""
    w_dev = torch.device(work_device)
    cloned = copy.deepcopy(base_mod).to(device=w_dev, dtype=torch.float32)
    cloned.eval()
    if target_num_classes is not None and head_name is not None:
        parts = head_name.split(".")
        cur: nn.Module = cloned
        for seg in parts[:-1]:
            cur = getattr(cur, seg)
        old_h = getattr(cur, parts[-1])
        if isinstance(old_h, nn.Linear) and old_h.out_features != target_num_classes:
            fresh_h = nn.Linear(
                old_h.in_features, target_num_classes, bias=True
            ).to(device=w_dev, dtype=torch.float32)
            nn.init.zeros_(fresh_h.weight)
            nn.init.zeros_(fresh_h.bias)
            _set_dotted_module(cloned, head_name, fresh_h)

    with torch.no_grad():
        param_map = dict(cloned.named_parameters(remove_duplicate=False))
        for d_key, d_val in deltas.items():
            if d_key not in param_map:
                raise KeyError(f"Delta parameter '{d_key}' missing from cloned module!")
            param_map[d_key].add_(d_val.detach().to(device=w_dev, dtype=torch.float32))
    tag_fp32_reference_subject(cloned)
    return cloned


def compile_crossed_3x4_pre_eval_packet(
    phase_a_packet: Mapping[str, Any],
    *,
    unseen_fp32_dev_subjects: Sequence[Mapping[str, Any]],
    p_enc_query: torch.Tensor | Mapping[str, torch.Tensor],
    p_opt: torch.Tensor | Mapping[str, torch.Tensor],
    p_val: torch.Tensor | Mapping[str, torch.Tensor],
    work_device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Compile zero-shot multi-layer deltas on `(P_enc_query, P_opt, P_val)` with `0` `D_eval_dev` access."""
    w_dev = torch.device(work_device)
    phase_a_sha = verify_lane_c_fitted_packet_untampered(phase_a_packet)
    f_state = phase_a_packet["fitted_state"]
    n_opt_rows = int(f_state["n_opt_rows"])
    num_cls = int(f_state["num_classes"])
    n_dev = len(unseen_fp32_dev_subjects)

    qry_sigs_list: list[torch.Tensor] = []
    for s in unseen_fp32_dev_subjects:
        with _temp_forward_module_on_device(s["model_fp32"], w_dev) as m_on_dev:
            qry_sigs_list.append(
                compute_set_invariant_behavioral_signature(
                    m_on_dev,
                    p_enc_query,
                    label_remapper=s.get("label_remapper"),
                )
            )
    unseen_query_sigs_64 = torch.stack(qry_sigs_list, dim=0)

    def _compile_family(fitted_cells: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        out_cells: list[dict[str, Any]] = []
        for cell in fitted_cells:
            q_meta = cell["deployed_meta_module"]
            assert isinstance(q_meta, BehavioralSurfaceMetaNet)
            qry_latents_fp64 = _encode_signatures_rowwise_fp64(
                q_meta, unseen_query_sigs_64
            )
            with torch.no_grad():
                pred_opt_logits = q_meta(unseen_query_sigs_64.to(torch.float32)).view(
                    n_dev, n_opt_rows, num_cls
                )
                pred_opt_probs = torch.softmax(pred_opt_logits.to(torch.float64), dim=-1)

            compiled_dev_deltas: list[dict[str, Any]] = []
            for u_idx in range(n_dev):
                dev_entry = unseen_fp32_dev_subjects[u_idx]
                if "parent_model_fp32" in dev_entry and dev_entry["parent_model_fp32"] is not None:
                    src_mod = dev_entry["parent_model_fp32"]
                    edited_u, deltas_u, ed_layers = (
                        _compile_real_hf_head_and_trunk_edit_on_opt_val(
                            src_mod,
                            pred_opt_probs[u_idx],
                            p_opt,
                            p_val,
                            work_device=w_dev,
                        )
                    )
                    del edited_u
                    head_nm = ed_layers[-1]
                    compiled_dev_deltas.append(
                        {
                            "deltas": deltas_u,
                            "edited_layers": ed_layers,
                            "head_name": head_nm,
                            "is_c1_transformer": False,
                            "source_index": u_idx,
                            "target_num_classes": num_cls,
                        }
                    )
                else:
                    src_idx = (u_idx + 1) % n_dev
                    src_mod_c1 = unseen_fp32_dev_subjects[src_idx]["model_fp32"]
                    assert isinstance(src_mod_c1, ControlledFullCkptTransformer)
                    assert isinstance(p_opt, torch.Tensor)
                    assert isinstance(p_val, torch.Tensor)
                    edited_c1, deltas_c1 = _compile_source_local_multilayer_edit(
                        src_mod_c1,
                        pred_opt_probs[u_idx],
                        p_opt,
                        p_val,
                        work_device=w_dev,
                    )
                    del edited_c1
                    compiled_dev_deltas.append(
                        {
                            "deltas": deltas_c1,
                            "edited_layers": ["blocks.1.ffn_out", "head"],
                            "head_name": "head",
                            "is_c1_transformer": True,
                            "source_index": src_idx,
                            "target_num_classes": num_cls,
                        }
                    )

            out_cells.append(
                {
                    **cell,
                    "compiled_dev_deltas": compiled_dev_deltas,
                    "query_latents_fp64": qry_latents_fp64,
                }
            )
        return out_cells

    compiled_state = {
        "cohort_id": f_state["cohort_id"],
        "fp32_gallery_sigs_fp64": f_state["fp32_gallery_sigs_fp64"],
        "half_capacity_0p5x_compiled": _compile_family(
            f_state["half_capacity_0p5x_fitted"]
        ),
        "n_train": int(f_state["n_train"]),
        "num_classes": num_cls,
        "phase_a_fitted_packet_sha256": phase_a_sha,
        "primary_3x4_compiled": _compile_family(f_state["primary_3x4_fitted"]),
        "unseen_query_sigs_fp64": unseen_query_sigs_64,
    }
    pre_eval_sha = compute_lane_c_fitted_packet_sha256(compiled_state)
    return {
        "d_eval_dev_queries_during_compilation": 0,
        "fitted_packet_sha256": pre_eval_sha,
        "fitted_state": compiled_state,
        "phase_a_fitted_packet_sha256": phase_a_sha,
    }


def evaluate_crossed_3x4_phase_b_packet(
    phase_a_packet: Mapping[str, Any],
    *,
    unseen_fp32_dev_subjects: Sequence[Mapping[str, Any]],
    p_enc_query: torch.Tensor | Mapping[str, torch.Tensor],
    p_opt: torch.Tensor | Mapping[str, torch.Tensor],
    p_val: torch.Tensor | Mapping[str, torch.Tensor],
    d_eval_dev: torch.Tensor | Mapping[str, torch.Tensor],
    precompiled_dev_deltas_packet: Mapping[str, Any] | None = None,
    work_device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Phase B: Verify tamper-evident `fitted_packet_sha256`, evaluate on `D_eval_dev`, & re-verify SHA-256."""
    w_dev = torch.device(work_device)
    phase_a_sha = verify_lane_c_fitted_packet_untampered(phase_a_packet)
    compiled_pkt = (
        dict(precompiled_dev_deltas_packet)
        if precompiled_dev_deltas_packet is not None
        else compile_crossed_3x4_pre_eval_packet(
            phase_a_packet,
            unseen_fp32_dev_subjects=unseen_fp32_dev_subjects,
            p_enc_query=p_enc_query,
            p_opt=p_opt,
            p_val=p_val,
            work_device=w_dev,
        )
    )
    pre_eval_sha = verify_lane_c_fitted_packet_untampered(compiled_pkt)

    c_state = compiled_pkt["fitted_state"]
    n_train = int(c_state["n_train"])
    n_dev = len(unseen_fp32_dev_subjects)

    unseen_fp32_eval_probs: list[torch.Tensor] = []
    for s in unseen_fp32_dev_subjects:
        with _temp_forward_module_on_device(s["model_fp32"], w_dev) as m_on_dev:
            unseen_fp32_eval_probs.append(
                _subject_probs_fp64(
                    m_on_dev,
                    d_eval_dev,
                    label_remapper=s.get("label_remapper"),
                )
            )

    def _score_family(compiled_cells: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        cells_out: list[dict[str, Any]] = []
        ref_tv: np.ndarray | None = None
        ref_kl: np.ndarray | None = None
        ref_hit: np.ndarray | None = None
        ref_wall_ms = 0.0
        ref_live_peak_mem = 0
        ref_offline_subj_bytes = 0

        for cell in compiled_cells:
            gal_latents_64 = cell["gallery_latents_fp64"]
            qry_latents_64 = cell["query_latents_fp64"]
            sims_mat_64 = _dgemm_cosine_similarity_fp64(qry_latents_64, gal_latents_64)

            per_dev_tv: list[float] = []
            per_dev_kl: list[float] = []
            per_dev_hit: list[float] = []

            for u_idx, spec_d in enumerate(cell["compiled_dev_deltas"]):
                if bool(spec_d["is_c1_transformer"]):
                    src_c1 = unseen_fp32_dev_subjects[int(spec_d["source_index"])]["model_fp32"]
                    assert isinstance(src_c1, ControlledFullCkptTransformer)
                    compiled_mod: nn.Module = _apply_cohort_c1_multilayer_deltas(
                        src_c1, spec_d["deltas"], work_device=w_dev
                    )
                else:
                    src_hf = unseen_fp32_dev_subjects[int(spec_d["source_index"])][
                        "parent_model_fp32"
                    ]
                    compiled_mod = _apply_generic_multilayer_deltas(
                        src_hf,
                        spec_d["deltas"],
                        target_num_classes=int(spec_d["target_num_classes"]),
                        head_name=str(spec_d["head_name"]),
                        work_device=w_dev,
                    )

                p_compiled_eval = _subject_probs_fp64(compiled_mod, d_eval_dev)
                del compiled_mod
                p_true_eval = unseen_fp32_eval_probs[u_idx]
                per_dev_tv.append(full_total_variation(p_true_eval, p_compiled_eval))
                per_dev_kl.append(forward_kl_nats(p_true_eval, p_compiled_eval))

                true_gal_idx = int(
                    unseen_fp32_dev_subjects[u_idx].get(
                        "gallery_index", n_train + u_idx
                    )
                )
                hit_cred, _ = all_candidate_tie_aware_argmax_credit(
                    sims_mat_64[u_idx], true_gal_idx, tol=1e-12
                )
                per_dev_hit.append(hit_cred)

            arr_tv = np.asarray(per_dev_tv, dtype=np.float64)
            arr_kl = np.asarray(per_dev_kl, dtype=np.float64)
            arr_hit = np.asarray(per_dev_hit, dtype=np.float64)

            is_ref = (
                cell["train_subject_arm"] == "train_FP32_full_subjects"
                and cell["deployed_meta_precision"] == "meta_FP32"
            )
            if is_ref:
                ref_tv = arr_tv
                ref_kl = arr_kl
                ref_hit = arr_hit
                ref_wall_ms = float(cell["synchronized_training_wall_clock_ms"])
                ref_live_peak_mem = int(cell["live_peak_working_memory_bytes"])
                ref_offline_subj_bytes = int(
                    cell["offline_serialized_subject_payload_bytes"]
                )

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
            offline_bytes = int(cell["offline_serialized_subject_payload_bytes"])
            subj_byte_ratio = float(ref_offline_subj_bytes) / float(
                max(1, offline_bytes)
            )
            wall_ms = float(cell["synchronized_training_wall_clock_ms"])
            live_mem_b = int(cell["live_peak_working_memory_bytes"])

            verdict = classify_lane_c_resource_efficiency_verdict(
                is_fp32_reference=is_ref,
                quality_non_inferiority_passed=ni_pass,
                synchronized_training_wall_clock_ms=wall_ms,
                fp32_ref_wall_ms=ref_wall_ms,
                live_peak_working_memory_bytes=live_mem_b,
                fp32_ref_live_peak_memory_bytes=ref_live_peak_mem,
                subject_byte_compression_ratio=subj_byte_ratio,
                is_quantized_subject_training=(
                    cell["train_subject_arm"] != "train_FP32_full_subjects"
                ),
            )

            cells_out.append(
                {
                    "capacity_arm": cell["capacity_arm"],
                    "cohort_id": cell["cohort_id"],
                    "converted_fraction_of_unique_params": cell[
                        "converted_fraction_of_unique_params"
                    ],
                    "converted_tensor_count_per_subject": cell[
                        "converted_tensor_count_per_subject"
                    ],
                    "cuda_max_memory_allocated_bytes": cell[
                        "cuda_max_memory_allocated_bytes"
                    ],
                    "deployed_meta_live_resident_bytes": int(
                        cell["deployed_meta_live_resident_bytes"]
                    ),
                    "deployed_meta_precision": cell["deployed_meta_precision"],
                    "deployed_meta_serialized_bytes": cell[
                        "deployed_meta_serialized_bytes"
                    ],
                    "end_to_end_signature_forward_wall_clock_ms": cell[
                        "end_to_end_signature_forward_wall_clock_ms"
                    ],
                    "endpoint_scope": (
                        "TRUE_FULL_CHECKPOINT_EMB_TRUNK_HEAD_AUTHOR_DISJOINT_FP32_TRANSFER"
                    ),
                    "fitted_packet_sha256": pre_eval_sha,
                    "fp32_ref_live_peak_working_memory_bytes": ref_live_peak_mem,
                    "fp32_ref_synchronized_training_wall_clock_ms": round(
                        ref_wall_ms, 3
                    ),
                    "fp32_subject_forwards_during_training": cell[
                        "fp32_subject_forwards_during_training"
                    ],
                    "full_ckpt_quantization_wall_clock_ms": cell[
                        "full_ckpt_quantization_wall_clock_ms"
                    ],
                    "kl_diff_ucb95_nats": round(kl_ucb95, 6),
                    "live_peak_working_memory_bytes": live_mem_b,
                    "live_resident_subject_working_bytes": cell[
                        "live_resident_subject_working_bytes"
                    ],
                    "offline_serialized_subject_payload_bytes": offline_bytes,
                    "optimizer_and_meta_fit_wall_clock_ms": cell[
                        "optimizer_and_meta_fit_wall_clock_ms"
                    ],
                    "optimizer_state_bytes": cell["optimizer_state_bytes"],
                    "packing_and_dequantization_wall_clock_ms": cell[
                        "packing_and_dequantization_wall_clock_ms"
                    ],
                    "python_tracemalloc_peak_bytes": cell[
                        "python_tracemalloc_peak_bytes"
                    ],
                    "quality_non_inferiority_passed": ni_pass,
                    "quantized_subject_forwards_during_training": cell[
                        "quantized_subject_forwards_during_training"
                    ],
                    "retrieval_diff_lcb95": round(hit_lcb95, 6),
                    "sealed_test_looks_executed": 0,
                    "serialized_subject_checkpoint_plus_scale_bytes": offline_bytes,
                    "subject_byte_compression_ratio": round(subj_byte_ratio, 4),
                    "subject_byte_compression_ratio_vs_fp32": round(
                        subj_byte_ratio, 4
                    ),
                    "subject_forward_arithmetic_dtype": cell[
                        "subject_forward_arithmetic_dtype"
                    ],
                    "synchronized_training_wall_clock_ms": round(wall_ms, 3),
                    "total_end_to_end_training_wall_clock_ms": round(wall_ms, 3),
                    "train_subject_arm": cell["train_subject_arm"],
                    "tv_diff_ucb95": round(tv_ucb95, 6),
                    "unseen_fp32_edit_kl_nats": round(float(arr_kl.mean()), 6),
                    "unseen_fp32_edit_tv": round(float(arr_tv.mean()), 6),
                    "unseen_fp32_retrieval_top1": round(float(arr_hit.mean()), 6),
                    "verdict": verdict,
                }
            )
        return cells_out

    primary_cells = _score_family(c_state["primary_3x4_compiled"])
    half_cells = _score_family(c_state["half_capacity_0p5x_compiled"])

    post_eval_sha = verify_lane_c_fitted_packet_untampered(
        compiled_pkt, expected_sha256=pre_eval_sha
    )
    post_phase_a_sha = verify_lane_c_fitted_packet_untampered(
        phase_a_packet, expected_sha256=phase_a_sha
    )
    if post_eval_sha != pre_eval_sha or post_phase_a_sha != phase_a_sha:
        raise ValueError("Phase-B evaluation mutated fitted packet SHA-256!")

    return {
        "cohort_id": c_state["cohort_id"],
        "fitted_packet_sha256": pre_eval_sha,
        "fitted_packet_sha256_invariant_across_eval": True,
        "half_capacity_0p5x_cells": half_cells,
        "non_inferiority_margins": dict(LANE_C_NON_INFERIORITY_MARGINS),
        "phase_a_fitted_packet_sha256": phase_a_sha,
        "post_eval_fitted_packet_sha256": post_eval_sha,
        "pre_eval_fitted_packet_sha256": pre_eval_sha,
        "primary_3x4_cells": primary_cells,
        "sealed_test_looks_executed": 0,
    }


def _perturb_eval_bank_adversarially(
    d_eval_dev: torch.Tensor | Mapping[str, torch.Tensor],
) -> torch.Tensor | dict[str, torch.Tensor]:
    if isinstance(d_eval_dev, torch.Tensor):
        if d_eval_dev.is_floating_point():
            return (-1.75 * d_eval_dev.flip(0) + 0.35).contiguous()
        max_v = max(16, int(d_eval_dev.max().item()) + 1)
        return ((d_eval_dev.flip(0) + 17) % max_v).contiguous()
    out: dict[str, torch.Tensor] = {}
    for k, v in d_eval_dev.items():
        if k == "input_ids":
            out[k] = ((v.flip(0) + 113) % 25000).clamp_min(101).contiguous()
        else:
            out[k] = v.flip(0).contiguous()
    return out


def run_crossed_3x4_full_ckpt_efficiency_grid(
    *,
    cohort_id: str,
    train_subjects: Sequence[Mapping[str, Any]],
    unseen_fp32_dev_subjects: Sequence[Mapping[str, Any]],
    banks: FourRoleProbeBanks,
    primary_meta_hidden: int = 64,
    meta_epochs: int = 90,
    device: torch.device | str = "cpu",
    release_fp32_sources_after_quant: bool = False,
) -> dict[str, Any]:
    """Run Phase-A isolated fitting + Phase-B tamper-checked evaluation + adversarial eval invariance check."""
    isolation_audit = verify_four_role_probe_isolation(banks)
    if len(train_subjects) < 2 or len(unseen_fp32_dev_subjects) < 1:
        raise ValueError("Need >= 2 train_cal and >= 1 unseen dev_val subjects.")

    all_gallery_subjects = [*train_subjects, *unseen_fp32_dev_subjects]
    phase_a_pkt = fit_crossed_3x4_phase_a_packet(
        cohort_id=cohort_id,
        train_subjects=train_subjects,
        gallery_fp32_subjects=all_gallery_subjects,
        p_enc_gallery=banks.p_enc_gallery,
        p_opt=banks.p_opt,
        p_val=banks.p_val,
        primary_meta_hidden=primary_meta_hidden,
        meta_epochs=meta_epochs,
        device=device,
        release_fp32_sources_after_quant=release_fp32_sources_after_quant,
    )
    compiled_pkt = compile_crossed_3x4_pre_eval_packet(
        phase_a_pkt,
        unseen_fp32_dev_subjects=unseen_fp32_dev_subjects,
        p_enc_query=banks.p_enc_query,
        p_opt=banks.p_opt,
        p_val=banks.p_val,
        work_device=device,
    )
    phase_b_out = evaluate_crossed_3x4_phase_b_packet(
        phase_a_pkt,
        unseen_fp32_dev_subjects=unseen_fp32_dev_subjects,
        p_enc_query=banks.p_enc_query,
        p_opt=banks.p_opt,
        p_val=banks.p_val,
        d_eval_dev=banks.d_eval_dev,
        precompiled_dev_deltas_packet=compiled_pkt,
        work_device=device,
    )

    # Verify exact SHA-256 invariance under adversarial D_eval_dev perturbation (`Defect #5`)
    adv_eval = _perturb_eval_bank_adversarially(banks.d_eval_dev)
    adv_out = evaluate_crossed_3x4_phase_b_packet(
        phase_a_pkt,
        unseen_fp32_dev_subjects=unseen_fp32_dev_subjects,
        p_enc_query=banks.p_enc_query,
        p_opt=banks.p_opt,
        p_val=banks.p_val,
        d_eval_dev=adv_eval,
        precompiled_dev_deltas_packet=compiled_pkt,
        work_device=device,
    )
    if (
        adv_out["post_eval_fitted_packet_sha256"]
        != phase_b_out["pre_eval_fitted_packet_sha256"]
    ):
        raise ValueError(
            "Adversarial D_eval_dev perturbation altered fitted_packet_sha256!"
        )

    return {
        **phase_b_out,
        "adversarial_d_eval_dev_perturbation_sha256_invariant": True,
        "four_role_probe_isolation": isolation_audit,
    }


def _flatten_full_ckpt_params(
    mod: nn.Module,
    *,
    target_dim: int | None = None,
) -> torch.Tensor:
    """Flatten deduplicated parameters in `torch.float64` (`29,366` dims on C1)."""
    vecs = [
        p.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
        for _n, p in sorted(mod.named_parameters())
    ]
    flat64 = torch.cat(vecs, dim=0)
    if target_dim is None or int(flat64.numel()) == target_dim:
        return flat64.contiguous()
    pooled = F.adaptive_avg_pool1d(
        flat64.view(1, 1, -1), output_size=target_dim
    ).reshape(-1)
    return pooled.to(torch.float64).contiguous()


def _dsprobe_chunk_sketch(
    mod: nn.Module,
    origin_flat: torch.Tensor | None,
    *,
    chunk_size: int = 256,
    fixed_num_chunks: int | None = None,
) -> torch.Tensor:
    """Origin-anchored fixed-chunk weight summary in `torch.float64` before `F.normalize`."""
    raw_flat = _flatten_full_ckpt_params(mod)
    delta = (
        raw_flat - origin_flat.to(torch.float64)
        if origin_flat is not None and int(origin_flat.numel()) == int(raw_flat.numel())
        else raw_flat - raw_flat.mean()
    )
    if fixed_num_chunks is not None:
        n_target = fixed_num_chunks * chunk_size
        if int(delta.numel()) != n_target:
            delta = F.adaptive_avg_pool1d(
                delta.view(1, 1, -1), output_size=n_target
            ).reshape(-1)
        chunks = delta.view(fixed_num_chunks, chunk_size)
    else:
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
    ).to(torch.float64)
    return _normalize_rows_fp64(feats.reshape(-1)).squeeze(0)


def _h_norm_layer_profile_sketch(
    mod: nn.Module,
    probe_inputs: torch.Tensor | Mapping[str, torch.Tensor],
    *,
    fixed_profile_bins: int | None = None,
) -> torch.Tensor:
    """Activation-covariance H-norm per-layer energy profile in `torch.float64` before `F.normalize`."""
    sorted_inputs = _canonical_sort_unlabeled_probe_bank(probe_inputs)
    energies: list[float] = []
    handles: list[Any] = []

    for sub in mod.modules():
        if isinstance(sub, ELIGIBLE_QUANT_MODULE_TYPES):

            def _layer_hook(_m: nn.Module, _inp: tuple[Any, ...], out: Any) -> None:
                out_t = out[0] if isinstance(out, tuple) else out
                if isinstance(out_t, torch.Tensor):
                    out_f = out_t.detach().to(device="cpu", dtype=torch.float64)
                    n_rows = max(1, int(out_f.shape[0]))
                    energies.append(
                        float(torch.linalg.norm(out_f).item()) / math.sqrt(float(n_rows))
                    )

            handles.append(sub.register_forward_hook(_layer_hook))
    try:
        _ = _forward_any_subject_logits_fp64(mod, sorted_inputs)
    finally:
        for h in handles:
            h.remove()

    vec = torch.tensor(energies, dtype=torch.float64)
    if fixed_profile_bins is not None and int(vec.numel()) != fixed_profile_bins:
        vec = F.adaptive_avg_pool1d(
            vec.view(1, 1, -1), output_size=fixed_profile_bins
        ).reshape(-1)
    centered = (vec - vec.mean()).to(torch.float64)
    return _normalize_rows_fp64(centered).squeeze(0)


def evaluate_full_ckpt_multi_precision_retrieval(
    *,
    train_subjects: Sequence[Mapping[str, Any]],
    unseen_fp32_dev_subjects: Sequence[Mapping[str, Any]],
    banks: FourRoleProbeBanks | Mapping[str, Any],
    cross_task_simplex_invariant: bool = False,
    work_device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Evaluate all 7 quantization schemes x 7 retrieval methods using `torch.float64` `DGEMM`."""
    w_dev = torch.device(work_device)
    if isinstance(banks, FourRoleProbeBanks):
        verify_four_role_probe_isolation(banks)
        p_gal: Any = banks.p_enc_gallery
        p_qry: Any = banks.p_enc_query
        d_evl: Any = banks.d_eval_dev
        n_gal_rows = int(banks.p_enc_gallery.shape[0])
        n_qry_rows = int(banks.p_enc_query.shape[0])
    else:
        p_gal = banks["p_enc_gallery"]
        p_qry = banks["p_enc_query"]
        d_evl = banks["d_eval_dev"]
        n_gal_rows = int(
            p_gal.shape[0]
            if isinstance(p_gal, torch.Tensor)
            else p_gal["input_ids"].shape[0]
        )
        n_qry_rows = int(
            p_qry.shape[0]
            if isinstance(p_qry, torch.Tensor)
            else p_qry["input_ids"].shape[0]
        )

    n_train = len(train_subjects)
    n_unseen = len(unseen_fp32_dev_subjects)
    all_gallery_entries = [*train_subjects, *unseen_fp32_dev_subjects]
    all_gallery_mods = [s["model_fp32"] for s in all_gallery_entries]
    n_gallery = len(all_gallery_mods)
    chance = 1.0 / float(max(1, n_gallery))

    param_counts = {
        int(count_unique_params_by_data_ptr(m)["unique_params_by_data_ptr"])
        for m in all_gallery_mods
    }
    homogeneous_arch = len(param_counts) == 1
    px_target_dim = None if homogeneous_arch else 4096
    ds_fixed_chunks = None if homogeneous_arch else 128
    hn_fixed_bins = None if homogeneous_arch else 64

    origin_flat = torch.stack(
        [
            _flatten_full_ckpt_params(s["model_fp32"], target_dim=px_target_dim)
            for s in train_subjects
        ],
        dim=0,
    ).mean(dim=0)

    gal_probex_mat = _normalize_rows_fp64(
        torch.stack(
            [
                _flatten_full_ckpt_params(m, target_dim=px_target_dim) - origin_flat
                for m in all_gallery_mods
            ],
            dim=0,
        )
    )
    gal_dsprobe_mat = _normalize_rows_fp64(
        torch.stack(
            [
                _dsprobe_chunk_sketch(
                    m,
                    origin_flat if homogeneous_arch else None,
                    fixed_num_chunks=ds_fixed_chunks,
                )
                for m in all_gallery_mods
            ],
            dim=0,
        )
    )
    gal_hnorm_rows: list[torch.Tensor] = []
    raw_gal_sigs_rows: list[torch.Tensor] = []
    for m, s in zip(all_gallery_mods, all_gallery_entries):
        with _temp_forward_module_on_device(m, w_dev) as m_on_dev:
            gal_hnorm_rows.append(
                _h_norm_layer_profile_sketch(
                    m_on_dev,
                    s.get("p_enc_gallery", p_gal),
                    fixed_profile_bins=hn_fixed_bins,
                )
            )
            raw_gal_sigs_rows.append(
                compute_set_invariant_behavioral_signature(
                    m_on_dev,
                    s.get("p_enc_gallery", p_gal),
                    label_remapper=s.get("label_remapper"),
                    cross_task_simplex_invariant=cross_task_simplex_invariant,
                )
            )
    gal_hnorm_mat = _normalize_rows_fp64(torch.stack(gal_hnorm_rows, dim=0))
    raw_gal_sigs_64 = torch.stack(raw_gal_sigs_rows, dim=0)
    sig_center_64 = raw_gal_sigs_64[:n_train].mean(dim=0, keepdim=True)
    gal_muat_mat = _normalize_rows_fp64(raw_gal_sigs_64 - sig_center_64)

    unseen_fp32_eval_probs: list[torch.Tensor] = []
    for s in unseen_fp32_dev_subjects:
        with _temp_forward_module_on_device(s["model_fp32"], w_dev) as m_on_dev:
            unseen_fp32_eval_probs.append(
                _subject_probs_fp64(
                    m_on_dev,
                    s.get("d_eval_dev", d_evl),
                    label_remapper=s.get("label_remapper"),
                )
            )

    rows: list[dict[str, Any]] = []
    for scheme in SUPPORTED_QUANT_SCHEMES:
        gal_code_blobs = [
            quantize_full_module_with_audit(
                m,
                scheme,
                forward_dtype="FP32" if scheme == "FP32" else "BF16",
                work_device=w_dev,
                target_device="cpu",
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
        per_query_details: list[dict[str, Any]] = []

        for u_idx, subj in enumerate(unseen_fp32_dev_subjects):
            true_g_idx = int(subj.get("gallery_index", n_train + u_idx))
            fp32_m = subj["model_fp32"]
            subj_p_qry = subj.get("p_enc_query", p_qry)
            subj_d_evl = subj.get("d_eval_dev", d_evl)
            subj_remap = subj.get("label_remapper")

            q_m, q_aud = quantize_full_module_with_audit(
                fp32_m,
                scheme,
                forward_dtype="FP32" if scheme == "FP32" else "BF16",
                work_device=w_dev,
                target_device=w_dev,
            )
            byte_ratios.append(float(q_aud["byte_compression_ratio_vs_fp32"]))

            # (1) Wave-7 #75 known-quantizer requantization full-checkpoint code-match (`1 / k` credit)
            c_cred, c_mult = all_candidate_code_match_credit(
                gal_code_blobs, q_aud["packed_checkpoint_code_blob"], true_g_idx
            )
            code_hits.append(c_cred)
            code_mults.append(c_mult)

            # (2) Raw-weight ProbeX cosine in torch.float64 (`DGEMM`)
            q_vec_64 = _normalize_rows_fp64(
                _flatten_full_ckpt_params(q_m, target_dim=px_target_dim) - origin_flat
            )
            sim_px_64 = _dgemm_cosine_similarity_fp64(q_vec_64, gal_probex_mat).squeeze(0)
            px_cred, px_ties = all_candidate_tie_aware_argmax_credit(
                sim_px_64, true_g_idx, tol=1e-12
            )
            probex_hits.append(px_cred)

            # (3) Gauge-blinded unseen twin (`ProbeX_perm`, `OBS-013` / `OBS-018`) in torch.float64 (`DGEMM`)
            perm_fp32, _ = apply_real_hf_hidden_ffn_permutation_gauge(
                fp32_m, seed=70_000 + u_idx
            )
            q_perm, _ = quantize_full_module_with_audit(
                perm_fp32,
                scheme,
                forward_dtype="FP32" if scheme == "FP32" else "BF16",
                work_device=w_dev,
                target_device=w_dev,
            )
            qp_vec_64 = _normalize_rows_fp64(
                _flatten_full_ckpt_params(q_perm, target_dim=px_target_dim) - origin_flat
            )
            sim_px_gb_64 = _dgemm_cosine_similarity_fp64(
                qp_vec_64, gal_probex_mat
            ).squeeze(0)
            px_gb_cred, px_gb_ties = all_candidate_tie_aware_argmax_credit(
                sim_px_gb_64, true_g_idx, tol=1e-12
            )
            probex_gauge_blind_hits.append(px_gb_cred)

            # (4) DSProbe origin-anchored weight chunk probe in torch.float64 (`DGEMM`)
            ds_vec_64 = _dsprobe_chunk_sketch(
                q_m,
                origin_flat if homogeneous_arch else None,
                fixed_num_chunks=ds_fixed_chunks,
            ).unsqueeze(0)
            sim_ds_64 = _dgemm_cosine_similarity_fp64(ds_vec_64, gal_dsprobe_mat).squeeze(0)
            ds_cred, ds_ties = all_candidate_tie_aware_argmax_credit(
                sim_ds_64, true_g_idx, tol=1e-12
            )
            dsprobe_hits.append(ds_cred)

            # (5) Theta_Hnorm activation-weighted layer-chunk probe on disjoint `P_enc_query` in torch.float64 (`DGEMM`)
            hn_vec_64 = _h_norm_layer_profile_sketch(
                q_m, subj_p_qry, fixed_profile_bins=hn_fixed_bins
            ).unsqueeze(0)
            sim_hn_64 = _dgemm_cosine_similarity_fp64(hn_vec_64, gal_hnorm_mat).squeeze(0)
            hn_cred, hn_ties = all_candidate_tie_aware_argmax_credit(
                sim_hn_64, true_g_idx, tol=1e-12
            )
            hnorm_hits.append(hn_cred)

            # (6) MUAT set-invariant behavioral moment probe on strictly disjoint `P_enc_query` (`FP64 DGEMM`)
            q_sig_64 = _normalize_rows_fp64(
                compute_set_invariant_behavioral_signature(
                    q_m,
                    subj_p_qry,
                    label_remapper=subj_remap,
                    cross_task_simplex_invariant=cross_task_simplex_invariant,
                ).unsqueeze(0)
                - sig_center_64
            )
            sim_muat_64 = _dgemm_cosine_similarity_fp64(q_sig_64, gal_muat_mat).squeeze(0)
            muat_cred, muat_ties = all_candidate_tie_aware_argmax_credit(
                sim_muat_64, true_g_idx, tol=1e-12
            )
            muat_hits.append(muat_cred)

            # (7) MUAT_perm hidden-permutation gauge-blinded behavioral probe (`FP64 DGEMM`)
            q_perm_sig_64 = _normalize_rows_fp64(
                compute_set_invariant_behavioral_signature(
                    q_perm,
                    subj_p_qry,
                    label_remapper=subj_remap,
                    cross_task_simplex_invariant=cross_task_simplex_invariant,
                ).unsqueeze(0)
                - sig_center_64
            )
            sim_muat_gb_64 = _dgemm_cosine_similarity_fp64(
                q_perm_sig_64, gal_muat_mat
            ).squeeze(0)
            muat_gb_cred, muat_gb_ties = all_candidate_tie_aware_argmax_credit(
                sim_muat_gb_64, true_g_idx, tol=1e-12
            )
            muat_gauge_blind_hits.append(muat_gb_cred)

            # Alias/self-removed k=3 behavioral neighbor preservation (`FP64 DGEMM`)
            ref_row = _dgemm_cosine_similarity_fp64(
                gal_muat_mat[true_g_idx : true_g_idx + 1], gal_muat_mat
            ).squeeze(0)
            ref_row[true_g_idx] = -2.0
            q_row_noself = sim_muat_64.clone()
            q_row_noself[true_g_idx] = -2.0
            k_nn = min(3, max(1, n_gallery - 1))
            top_ref = set(torch.topk(ref_row, k=k_nn).indices.tolist())
            top_q = set(torch.topk(q_row_noself, k=k_nn).indices.tolist())
            knn_overlaps.append(float(len(top_ref & top_q)) / float(k_nn))

            p_q_eval = _subject_probs_fp64(q_m, subj_d_evl, label_remapper=subj_remap)
            func_tvs.append(full_total_variation(unseen_fp32_eval_probs[u_idx], p_q_eval))

            per_query_details.append(
                {
                    "code_match": (c_cred, c_mult),
                    "dsprobe": (ds_cred, ds_ties),
                    "h_norm": (hn_cred, hn_ties),
                    "muat_behavioral": (muat_cred, muat_ties),
                    "muat_perm": (muat_gb_cred, muat_gb_ties),
                    "probex": (px_cred, px_ties),
                    "probex_perm": (px_gb_cred, px_gb_ties),
                    "true_gallery_index": true_g_idx,
                }
            )
            del q_m, q_perm, perm_fp32

        rows.append(
            {
                "alias_removed_k3_neighbor_overlap": round(
                    float(np.mean(knn_overlaps)), 6
                ),
                "dsprobe_origin_chunk_top1": round(float(np.mean(dsprobe_hits)), 6),
                "fp64_dgemm_cosine_enforced": True,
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
                "per_query_tie_credits": per_query_details,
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
        "disjoint_gallery_rows": n_gal_rows,
        "disjoint_query_rows": n_qry_rows,
        "fp64_dgemm_cosine_enforced": True,
        "retrieval_by_precision": rows,
        "schemes_evaluated_count": len(rows),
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
        self.in_features = frozen_quant_linear.in_features
        self.out_features = frozen_quant_linear.out_features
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


class UnmergedQuantizedAdapterConv2d(nn.Module):
    """QLoRA-style unmerged frozen quantized `Conv2d` `Q(W)` + FP16 weight/bias delta branch."""

    def __init__(
        self,
        frozen_quant_conv: nn.Conv2d,
        delta_w_fp16: torch.Tensor,
        delta_b_fp16: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.frozen_quant_conv = frozen_quant_conv
        self.stride = frozen_quant_conv.stride
        self.padding = frozen_quant_conv.padding
        self.dilation = frozen_quant_conv.dilation
        self.kernel_size = frozen_quant_conv.kernel_size
        self.groups = frozen_quant_conv.groups
        self.in_channels = frozen_quant_conv.in_channels
        self.out_channels = frozen_quant_conv.out_channels
        self.padding_mode = frozen_quant_conv.padding_mode
        self.transposed = frozen_quant_conv.transposed
        self.output_padding = frozen_quant_conv.output_padding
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
        base_out = self.frozen_quant_conv(x)
        dw = self.delta_w_fp16.to(dtype=x.dtype, device=x.device)
        db = (
            self.delta_b_fp16.to(dtype=x.dtype, device=x.device)
            if self.delta_b_fp16 is not None
            else None
        )
        delta_out = F.conv2d(
            x,
            dw,
            db,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )
        return base_out + delta_out


def fit_multilayer_7arm_phase_a_packet(
    *,
    source_subject: Mapping[str, Any],
    target_subject: Mapping[str, Any],
    p_opt: torch.Tensor | Mapping[str, torch.Tensor],
    p_val: torch.Tensor | Mapping[str, torch.Tensor],
    work_device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Phase A of Multi-Layer 7-Arm Stability: compile `Trunk + Head` edits on `(P_opt, P_val)` (`0` `D_eval_dev`!)."""
    w_dev = torch.device(work_device)
    src_mod = source_subject["model_fp32"]
    tgt_mod = target_subject["model_fp32"]
    tgt_remap = target_subject.get("label_remapper")

    with _temp_forward_module_on_device(tgt_mod, w_dev) as tgt_on_dev:
        p_tgt_opt = _subject_probs_fp64(tgt_on_dev, p_opt, label_remapper=tgt_remap)

    if isinstance(src_mod, ControlledFullCkptTransformer):
        assert isinstance(p_opt, torch.Tensor)
        assert isinstance(p_val, torch.Tensor)
        edited_fp32, deltas_32 = _compile_source_local_multilayer_edit(
            src_mod, p_tgt_opt, p_opt, p_val, work_device=w_dev
        )
        edited_layers = ["blocks.1.ffn_out", "head"]
        head_name = "head"
        aligned_src_fp32: nn.Module = copy.deepcopy(src_mod).to(
            device="cpu", dtype=torch.float32
        )
    else:
        edited_fp32, deltas_32, edited_layers = (
            _compile_real_hf_head_and_trunk_edit_on_opt_val(
                src_mod, p_tgt_opt, p_opt, p_val, work_device=w_dev
            )
        )
        head_name = edited_layers[-1]
        # Ensure aligned_src_fp32 shares identical readout output shape on CPU so W + Delta16 is well-typed
        aligned_src_fp32 = _apply_generic_multilayer_deltas(
            src_mod,
            {k: torch.zeros_like(v) for k, v in deltas_32.items()},
            target_num_classes=int(p_tgt_opt.shape[1]),
            head_name=head_name,
            work_device="cpu",
        )

    deltas_16 = {
        k: v.detach().to(device="cpu", dtype=torch.float16).contiguous()
        for k, v in deltas_32.items()
    }
    fitted_state = {
        "aligned_src_fp32": aligned_src_fp32,
        "deltas_16": deltas_16,
        "deltas_32": {
            k: v.detach().to(device="cpu", dtype=torch.float32).contiguous()
            for k, v in deltas_32.items()
        },
        "edited_layers": edited_layers,
        "head_name": head_name,
        "source_subject_id": str(source_subject["subject_id"]),
        "target_num_classes": int(p_tgt_opt.shape[1]),
        "target_subject_id": str(target_subject["subject_id"]),
    }
    del edited_fp32
    pkt_sha = compute_lane_c_fitted_packet_sha256(fitted_state)
    return {
        "d_eval_dev_queries_in_phase_a": 0,
        "fitted_packet_sha256": pkt_sha,
        "fitted_state": fitted_state,
    }


def _attach_unmerged_fp16_adapters(
    quantized_mod: nn.Module,
    deltas_16: Mapping[str, torch.Tensor],
    edited_layers: Sequence[str],
) -> nn.Module:
    q_unmerged = copy.deepcopy(quantized_mod)
    for layer_name in edited_layers:
        w_key = f"{layer_name}.weight"
        b_key = f"{layer_name}.bias"
        if w_key not in deltas_16:
            continue
        parts = layer_name.split(".")
        parent_m: nn.Module = q_unmerged
        for seg in parts[:-1]:
            parent_m = getattr(parent_m, seg)
        orig_layer = getattr(parent_m, parts[-1])
        dw16 = deltas_16[w_key]
        db16 = deltas_16.get(b_key)
        if isinstance(orig_layer, nn.Linear):
            setattr(
                parent_m,
                parts[-1],
                UnmergedQuantizedAdapterLinear(orig_layer, dw16, db16),
            )
        elif isinstance(orig_layer, nn.Conv2d):
            setattr(
                parent_m,
                parts[-1],
                UnmergedQuantizedAdapterConv2d(orig_layer, dw16, db16),
            )
    return q_unmerged


def evaluate_multilayer_7arm_phase_b_packet(
    phase_a_7arm_packet: Mapping[str, Any],
    *,
    target_subject: Mapping[str, Any],
    d_eval_dev: torch.Tensor | Mapping[str, torch.Tensor],
    work_device: torch.device | str = "cpu",
) -> list[dict[str, Any]]:
    """Phase B of Multi-Layer 7-Arm Stability: verify `fitted_packet_sha256` & score on `D_eval_dev`."""
    pre_sha = verify_lane_c_fitted_packet_untampered(phase_a_7arm_packet)
    w_dev = torch.device(work_device)
    st = phase_a_7arm_packet["fitted_state"]

    aligned_src: nn.Module = st["aligned_src_fp32"]
    deltas_32: dict[str, torch.Tensor] = st["deltas_32"]
    deltas_16: dict[str, torch.Tensor] = st["deltas_16"]
    edited_layers: list[str] = list(st["edited_layers"])
    head_name = str(st["head_name"])
    num_cls = int(st["target_num_classes"])

    edited_fp32 = _apply_generic_multilayer_deltas(
        aligned_src,
        deltas_32,
        target_num_classes=num_cls,
        head_name=head_name,
        work_device=w_dev,
    )
    mod_w_plus_d16 = _apply_generic_multilayer_deltas(
        aligned_src,
        {k: v.to(torch.float32) for k, v in deltas_16.items()},
        target_num_classes=num_cls,
        head_name=head_name,
        work_device=w_dev,
    )
    adapter_fp16_bytes = sum(int(v.numel()) * 2 for v in deltas_16.values())

    if isinstance(d_eval_dev, torch.Tensor) and not d_eval_dev.is_floating_point():
        is_prot_eval = d_eval_dev.detach().cpu()[:, 0] < 12
        is_act_eval = ~is_prot_eval
        has_prot_split = bool(is_prot_eval.any()) and bool(is_act_eval.any())
    else:
        n_ev = int(
            d_eval_dev.shape[0]
            if isinstance(d_eval_dev, torch.Tensor)
            else d_eval_dev["input_ids"].shape[0]
        )
        n_prot = max(2, n_ev // 4)
        is_prot_eval = torch.zeros(n_ev, dtype=torch.bool)
        is_prot_eval[:n_prot] = True
        is_act_eval = ~is_prot_eval
        has_prot_split = True

    if not has_prot_split:
        n_ev2 = int(is_prot_eval.numel())
        is_act_eval = torch.ones(n_ev2, dtype=torch.bool)
        is_prot_eval = torch.ones(n_ev2, dtype=torch.bool)

    tgt_mod_ref = target_subject["model_fp32"]
    with _temp_forward_module_on_device(aligned_src, w_dev) as src_on_dev:
        p_src_eval = _subject_probs_fp64(src_on_dev, d_eval_dev)
    with _temp_forward_module_on_device(tgt_mod_ref, w_dev) as tgt_on_dev:
        p_tgt_eval = _subject_probs_fp64(
            tgt_on_dev,
            d_eval_dev,
            label_remapper=target_subject.get("label_remapper"),
        )
    p_fp32_edit_eval = _subject_probs_fp64(edited_fp32, d_eval_dev)
    p_w_plus_d16_eval = _subject_probs_fp64(mod_w_plus_d16, d_eval_dev)
    edited_fp32 = edited_fp32.to("cpu")
    mod_w_plus_d16 = mod_w_plus_d16.to("cpu")
    y_tgt_top1 = torch.argmax(p_tgt_eval[is_act_eval], dim=-1)
    dp_fp32_ref = p_fp32_edit_eval[is_act_eval] - p_src_eval[is_act_eval]
    fp32_base_bytes = (
        int(count_unique_params_by_data_ptr(aligned_src)["unique_params_by_data_ptr"]) * 4
    )

    results: list[dict[str, Any]] = []
    for scheme in ("INT8_per_channel_sym", "INT4_group64_sym"):
        q_unedited, aud_unedited = quantize_full_module_with_audit(
            aligned_src,
            scheme,
            forward_dtype="BF16",
            work_device=w_dev,
            target_device=w_dev,
        )
        fixed_scales = aud_unedited["fixed_scales_by_canonical_param"]
        base_q_bytes = int(aud_unedited["exact_serialized_total_payload_bytes"])

        q_zero, aud_zero = quantize_full_module_with_audit(
            aligned_src,
            scheme,
            forward_dtype="BF16",
            fixed_scales_by_canonical_param=fixed_scales,
            work_device=w_dev,
            target_device=w_dev,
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

        q_fixed, aud_fixed = quantize_full_module_with_audit(
            mod_w_plus_d16,
            scheme,
            forward_dtype="BF16",
            fixed_scales_by_canonical_param=fixed_scales,
            work_device=w_dev,
            target_device=w_dev,
        )
        q_refit, aud_refit = quantize_full_module_with_audit(
            mod_w_plus_d16,
            scheme,
            forward_dtype="BF16",
            fixed_scales_by_canonical_param=None,
            work_device=w_dev,
            target_device=w_dev,
        )
        q_unmerged = _attach_unmerged_fp16_adapters(
            q_unedited, deltas_16, edited_layers
        ).to(w_dev)

        p_qw_eval = _subject_probs_fp64(q_unedited, d_eval_dev)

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
            if arm_id == "W_plus_Delta32_fp32_reference":
                p_arm = p_fp32_edit_eval
            elif arm_id == "W_plus_Delta16_cast_only_fp32_base_control":
                p_arm = p_w_plus_d16_eval
            else:
                p_arm = _subject_probs_fp64(arm_mod, d_eval_dev)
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
                    "edit_effect_tv_gap_vs_fp32_edit": round(effect_gap_tv, 6),
                    "edited_layers": list(edited_layers),
                    "fitted_packet_sha256": pre_sha,
                    "kl_vs_fp32_edit_nats": round(kl_vs_fp32_edit, 6),
                    "native_task_nll": round(arm_nll, 6),
                    "native_task_top1_acc": round(arm_top1_acc, 6),
                    "post_eval_fitted_packet_sha256": pre_sha,
                    "pre_eval_fitted_packet_sha256": pre_sha,
                    "protected_drift_tv": round(prot_drift_tv, 6),
                    "quant_scheme": scheme,
                    "source_subject_id": str(st["source_subject_id"]),
                    "target_gain_tv": round(target_gain_tv, 6),
                    "target_subject_id": str(st["target_subject_id"]),
                    "total_serialized_bytes_incl_scales_and_adapter": total_bytes,
                    "zero_delta_idempotence_max_diff": max_zero_diff,
                }
            )

        del q_unedited, q_zero, q_fixed, q_refit, q_unmerged

    del edited_fp32, mod_w_plus_d16
    post_sha = verify_lane_c_fitted_packet_untampered(
        phase_a_7arm_packet, expected_sha256=pre_sha
    )
    if post_sha != pre_sha:
        raise ValueError("7-arm Phase-B evaluation altered fitted_packet_sha256!")
    for row in results:
        row["post_eval_fitted_packet_sha256"] = post_sha
    return results


def evaluate_multilayer_full_ckpt_7arm_stability(
    *,
    source_subject: Mapping[str, Any],
    target_subject: Mapping[str, Any],
    banks: FourRoleProbeBanks,
    work_device: torch.device | str = "cpu",
) -> list[dict[str, Any]]:
    """Multi-layer full-checkpoint 7-arm post-edit quantization stability (`Trunk + Head`)."""
    verify_four_role_probe_isolation(banks)
    pkt = fit_multilayer_7arm_phase_a_packet(
        source_subject=source_subject,
        target_subject=target_subject,
        p_opt=banks.p_opt,
        p_val=banks.p_val,
        work_device=work_device,
    )
    return evaluate_multilayer_7arm_phase_b_packet(
        pkt,
        target_subject=target_subject,
        d_eval_dev=banks.d_eval_dev,
        work_device=work_device,
    )


def _uniform_quant_step(x: torch.Tensor, step: float) -> torch.Tensor:
    return step * torch.floor(x / step + 0.5)


def run_subsecond_multilayer_quantization_falsifiers() -> dict[str, Any]:
    """Execute `<1s` exact numerical/rational multi-layer quantization propagation falsifiers."""
    t0 = time.perf_counter()

    step = 1.0
    mu = 0.2
    delta_amp = 0.25
    if not (abs(delta_amp) < 0.5 * step - mu):
        raise RuntimeError("Invalid deadzone margin setup!")
    d_dim = 4
    eye_d = torch.eye(d_dim, dtype=torch.float64)
    w_layers = [(1.2 * eye_d).clone() for _ in range(4)]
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
                                "live_resident_module_bytes": q_aud[
                                    "live_resident_module_bytes"
                                ],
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


def run_v1_2_cohort_c2_live_cpu_dry_runs(
    manifest_doc: Mapping[str, Any],
    *,
    token: str | None = None,
) -> dict[str, Any]:
    """Execute live CPU `v1.2` preflight dry-runs (`batch=4`, synthetic `P_opt`/`P_val`, `0` `D_eval_dev` queries!).

    Verifies:
      1. Fix #1: `timm/mobilenetv3_small_100.lamb_in1k -> omaralshareef/beans-image-classifier`
         hook-free `-trunk_mod.weight.grad` SVD compilation & 7-arm stability (`0` `Hardswish(inplace=True)` hook errors).
      2. Fix #2: `google/mobilenet_v2_1.0_224 -> rajkr/mobilenet-v2-food101` 7-arm multi-layer
         post-edit stability (`UnmergedQuantizedAdapterConv2d` `.stride`/`.padding` proxies across all 7 arms).
      3. Fix #5a: `google/bert_uncased_L-2_H-128_A-2` & `google/bert_uncased_L-4_H-128_A-2`
         `_set_dotted_module` head replacement (`0` dangling `30,522`-element `cls.predictions.bias`).
    """
    panels = manifest_doc["cohort_c2_real_hf_1m_to_10m_full_checkpoints"]["panels"]
    branch_index: dict[str, dict[str, Any]] = {}
    for panel in panels.values():
        for entry in panel["branches"]:
            branch_index[str(entry["child_repo_id"])] = dict(entry)

    gen = torch.Generator(device="cpu").manual_seed(DETERMINISTIC_LANE_C_SEED + 120)
    syn_vis_opt = torch.randn((4, 3, 224, 224), generator=gen, dtype=torch.float32)
    syn_vis_val = torch.randn((4, 3, 224, 224), generator=gen, dtype=torch.float32)
    syn_vis_probe = torch.randn((4, 3, 224, 224), generator=gen, dtype=torch.float32)

    # 1. Fix #1: MobileNetV3-Small (`Hardswish(inplace=True)`) -> omaralshareef/beans-image-classifier
    mbv3_entry = branch_index["omaralshareef/beans-image-classifier"]
    mbv3_parent, _ = load_strict_hf_module(
        str(mbv3_entry["parent_repo_id"]),
        str(mbv3_entry["parent_revision"]),
        modality="vision",
        is_causal_lm=False,
        is_parent=True,
        token=token,
    )
    mbv3_child, _ = load_strict_hf_module(
        str(mbv3_entry["child_repo_id"]),
        str(mbv3_entry["child_revision"]),
        modality="vision",
        is_causal_lm=False,
        is_parent=False,
        token=token,
    )
    tag_fp32_reference_subject(mbv3_parent)
    tag_fp32_reference_subject(mbv3_child)

    mbv3_tgt_probs = _subject_probs_fp64(mbv3_child, syn_vis_opt)
    mbv3_ed, mbv3_deltas, mbv3_layers = _compile_real_hf_head_and_trunk_edit_on_opt_val(
        mbv3_parent,
        mbv3_tgt_probs,
        syn_vis_opt,
        syn_vis_val,
        work_device="cpu",
    )
    if len(mbv3_layers) < 2:
        raise RuntimeError(
            f"Expected Trunk + Head edit on timm/mobilenetv3, got {mbv3_layers}"
        )
    for dk, dv in mbv3_deltas.items():
        if dv.device.type != "cpu" or not bool(torch.isfinite(dv).all()):
            raise RuntimeError(f"Invalid delta tensor {dk} on MobileNetV3 dry-run!")
    mbv3_pkt_a = fit_multilayer_7arm_phase_a_packet(
        source_subject={
            "model_fp32": mbv3_parent,
            "subject_id": str(mbv3_entry["parent_repo_id"]),
        },
        target_subject={
            "model_fp32": mbv3_child,
            "subject_id": str(mbv3_entry["child_repo_id"]),
        },
        p_opt=syn_vis_opt,
        p_val=syn_vis_val,
        work_device="cpu",
    )
    mbv3_7arm_rows = evaluate_multilayer_7arm_phase_b_packet(
        mbv3_pkt_a,
        target_subject={
            "model_fp32": mbv3_child,
            "subject_id": str(mbv3_entry["child_repo_id"]),
        },
        d_eval_dev=syn_vis_probe,
        work_device="cpu",
    )
    if len(mbv3_7arm_rows) != 14:
        raise RuntimeError(f"MobileNetV3 7-arm rows {len(mbv3_7arm_rows)} != 14")
    mbv3_summary = {
        "arms_executed_count": len(mbv3_7arm_rows),
        "batch_size": 4,
        "child_repo_id": str(mbv3_entry["child_repo_id"]),
        "d_eval_dev_dataset_queries": 0,
        "delta_keys_compiled": sorted(mbv3_deltas.keys()),
        "edited_layers": list(mbv3_layers),
        "hook_errors_encountered": 0,
        "parent_repo_id": str(mbv3_entry["parent_repo_id"]),
    }
    del mbv3_parent, mbv3_child, mbv3_ed, mbv3_pkt_a
    gc.collect()

    # 2. Fix #2: MobileNetV2 (`MobileNetV2ConvLayer` `.stride` proxy) -> rajkr/mobilenet-v2-food101
    mbv2_entry = branch_index["rajkr/mobilenet-v2-food101"]
    mbv2_parent, _ = load_strict_hf_module(
        str(mbv2_entry["parent_repo_id"]),
        str(mbv2_entry["parent_revision"]),
        modality="vision",
        is_causal_lm=False,
        is_parent=True,
        token=token,
    )
    mbv2_child, _ = load_strict_hf_module(
        str(mbv2_entry["child_repo_id"]),
        str(mbv2_entry["child_revision"]),
        modality="vision",
        is_causal_lm=False,
        is_parent=False,
        token=token,
    )
    tag_fp32_reference_subject(mbv2_parent)
    tag_fp32_reference_subject(mbv2_child)

    mbv2_pkt_a = fit_multilayer_7arm_phase_a_packet(
        source_subject={
            "model_fp32": mbv2_parent,
            "subject_id": str(mbv2_entry["parent_repo_id"]),
        },
        target_subject={
            "model_fp32": mbv2_child,
            "subject_id": str(mbv2_entry["child_repo_id"]),
        },
        p_opt=syn_vis_opt,
        p_val=syn_vis_val,
        work_device="cpu",
    )
    mbv2_7arm_rows = evaluate_multilayer_7arm_phase_b_packet(
        mbv2_pkt_a,
        target_subject={
            "model_fp32": mbv2_child,
            "subject_id": str(mbv2_entry["child_repo_id"]),
        },
        d_eval_dev=syn_vis_probe,
        work_device="cpu",
    )
    if len(mbv2_7arm_rows) != 14:
        raise RuntimeError(f"MobileNetV2 7-arm rows {len(mbv2_7arm_rows)} != 14")
    mbv2_unmerged_rows = [
        r
        for r in mbv2_7arm_rows
        if r["arm_id"] == "frozen_Q_W_plus_Delta16_qlora_unmerged_adapter"
    ]
    if len(mbv2_unmerged_rows) != 2:
        raise RuntimeError("Missing unmerged QLoRA adapter rows on MobileNetV2!")
    mbv2_summary = {
        "arms_executed_per_scheme": 7,
        "attribute_errors_encountered": 0,
        "batch_size": 4,
        "child_repo_id": str(mbv2_entry["child_repo_id"]),
        "d_eval_dev_dataset_queries": 0,
        "edited_layers": list(mbv2_7arm_rows[0]["edited_layers"]),
        "parent_repo_id": str(mbv2_entry["parent_repo_id"]),
        "total_rows_across_int8_and_int4": len(mbv2_7arm_rows),
        "unmerged_qlora_effect_gap_tv_by_scheme": {
            str(r["quant_scheme"]): float(r["edit_effect_tv_gap_vs_fp32_edit"])
            for r in mbv2_unmerged_rows
        },
    }
    del mbv2_parent, mbv2_child, mbv2_pkt_a
    gc.collect()

    # 3. Fix #5a: BERT L-2 & L-4 zero dangling 30,522-element `cls.predictions.bias` check
    syn_txt_opt = {
        "attention_mask": torch.ones((4, 16), dtype=torch.long),
        "input_ids": torch.randint(105, 4000, (4, 16), generator=gen, dtype=torch.long),
    }
    syn_txt_val = {
        "attention_mask": torch.ones((4, 16), dtype=torch.long),
        "input_ids": torch.randint(105, 4000, (4, 16), generator=gen, dtype=torch.long),
    }
    bert_checks: dict[str, Any] = {}
    for bert_child_id in (
        "lindeberg/tiny-bert-sst2-distilled",
        "gokulsrinivasagan/bert_uncased_L-4_H-128_A-2_mnli",
    ):
        b_ent = branch_index[bert_child_id]
        b_par, _ = load_strict_hf_module(
            str(b_ent["parent_repo_id"]),
            str(b_ent["parent_revision"]),
            modality="text",
            is_causal_lm=False,
            is_parent=True,
            token=token,
        )
        b_chd, _ = load_strict_hf_module(
            str(b_ent["child_repo_id"]),
            str(b_ent["child_revision"]),
            modality="text",
            is_causal_lm=False,
            is_parent=False,
            token=token,
        )
        tag_fp32_reference_subject(b_par)
        tag_fp32_reference_subject(b_chd)

        b_tgt_probs = _subject_probs_fp64(b_chd, syn_txt_opt)
        k_cls = int(b_tgt_probs.shape[1])
        b_ed, b_deltas, b_layers = _compile_real_hf_head_and_trunk_edit_on_opt_val(
            b_par,
            b_tgt_probs,
            syn_txt_opt,
            syn_txt_val,
            work_device="cpu",
        )
        b_applied = _apply_generic_multilayer_deltas(
            b_par,
            b_deltas,
            target_num_classes=k_cls,
            head_name=b_layers[-1],
            work_device="cpu",
        )
        dangling_30522 = [
            pname
            for mod_chk in (b_ed, b_applied)
            for pname, p in mod_chk.named_parameters(remove_duplicate=False)
            if "predictions" in pname and int(p.numel()) == 30522
        ]
        if dangling_30522:
            raise RuntimeError(
                f"Dangling 30,522-element parameter(s) on {bert_child_id}: {dangling_30522}"
            )
        pred_mod = b_applied.cls.predictions  # type: ignore[attr-defined]
        if pred_mod.bias is not pred_mod.decoder.bias or int(pred_mod.bias.numel()) != k_cls:
            raise RuntimeError(
                f"cls.predictions.bias not aliased to {k_cls}-way decoder.bias on {bert_child_id}!"
            )
        bert_checks[str(b_ent["parent_repo_id"])] = {
            "aliased_cls_predictions_bias_numel": int(pred_mod.bias.numel()),
            "bias_aliased_to_decoder_bias": True,
            "child_repo_id": bert_child_id,
            "dangling_30522_cls_predictions_bias_count": 0,
            "edited_layers": list(b_layers),
            "target_num_classes": k_cls,
        }
        del b_par, b_chd, b_ed, b_applied
        gc.collect()

    return {
        "d_eval_dev_dataset_queries_executed": 0,
        "fix1_mobilenetv3_hook_free_inplace_hardswish_dry_run": mbv3_summary,
        "fix2_mobilenetv2_7arm_unmerged_conv2d_proxy_dry_run": mbv2_summary,
        "fix5a_bert_zero_dangling_30522_cls_predictions_bias_check": bert_checks,
        "sealed_test_queries_executed": 0,
    }


def _slice_disjoint_real_hf_four_role_rows(
    dedup_rows: Sequence[dict[str, Any]],
    *,
    dataset_key: str,
) -> dict[str, Any]:
    """Slice 5 pairwise-disjoint Real-HF row banks (`P_enc_gallery`, `P_enc_query`, `P_opt`, `P_val`, `D_eval_dev`)."""
    if len(dedup_rows) < 300:
        counts = (32, 32, 64, 32, 96)
    else:
        counts = (64, 64, 128, 64, 192)
    req = sum(counts)
    if len(dedup_rows) < req:
        raise RuntimeError(
            f"Dataset {dataset_key} has {len(dedup_rows)} dedup rows < {req} required!"
        )
    n_g, n_q, n_o, n_v, n_e = counts
    c = 0
    r_gal = [{k: v for k, v in r.items() if k != "label"} for r in dedup_rows[c : c + n_g]]
    c += n_g
    r_qry = [{k: v for k, v in r.items() if k != "label"} for r in dedup_rows[c : c + n_q]]
    c += n_q
    r_opt = list(dedup_rows[c : c + n_o])
    c += n_o
    r_val = list(dedup_rows[c : c + n_v])
    c += n_v
    r_evl = list(dedup_rows[c : c + n_e])

    role_lists = [
        ("P_enc_gallery", r_gal),
        ("P_enc_query", r_qry),
        ("P_opt", r_opt),
        ("P_val", r_val),
        ("D_eval_dev", r_evl),
    ]
    seen_all: set[str] = set()
    digests: dict[str, str] = {}
    for rname, rlist in role_lists:
        ghs = [str(r["group_hash"]) for r in rlist]
        if set(ghs) & seen_all:
            raise RuntimeError(f"Group-hash overlap detected in {dataset_key} role {rname}!")
        seen_all.update(ghs)
        digests[rname] = hashlib.sha256("|".join(ghs).encode("utf-8")).hexdigest()

    return {
        "bank_sha256": digests,
        "d_eval_dev_rows": r_evl,
        "p_enc_gallery_rows": r_gal,
        "p_enc_query_rows": r_qry,
        "p_opt_rows": r_opt,
        "p_val_rows": r_val,
    }


def _tensorize_real_hf_role_banks_for_entry(
    sliced_rows: Mapping[str, Any],
    entry: Mapping[str, Any],
    child_meta: Mapping[str, Any],
    *,
    token: str | None = None,
) -> dict[str, Any]:
    """Preprocess 5 disjoint row banks into isolated tensors/dicts for a Real-HF branch."""
    modality = str(entry["modality"])
    cid = str(entry["child_repo_id"])
    crev = str(entry["child_revision"])
    pid = str(entry["parent_repo_id"])
    prev = str(entry["parent_revision"])
    is_timm = bool(child_meta.get("is_timm_module", False))

    def _one_role(rows_list: Sequence[dict[str, Any]], unlabeled: bool) -> Any:
        padded = [{**r, "label": 0} for r in rows_list] if unlabeled else list(rows_list)
        if modality == "vision":
            b_list, _ = preprocess_vision_rows_to_batches(
                padded,
                cid,
                crev,
                fallback_repo_id=pid,
                fallback_revision=prev,
                is_timm_module=is_timm,
                batch_size=len(padded),
                token=token,
            )
            return b_list[0].clone().contiguous()
        b_list_t, _, _ = preprocess_text_rows_to_batches(
            padded,
            cid,
            crev,
            pid,
            prev,
            is_causal_lm=False,
            max_length=96,
            batch_size=len(padded),
            token=token,
        )
        return {
            k: v.clone().contiguous()
            for k, v in b_list_t[0].items()
            if k not in ("label", "labels")
        }

    b_gal = _one_role(sliced_rows["p_enc_gallery_rows"], unlabeled=True)
    b_qry = _one_role(sliced_rows["p_enc_query_rows"], unlabeled=True)
    b_opt = _one_role(sliced_rows["p_opt_rows"], unlabeled=False)
    b_val = _one_role(sliced_rows["p_val_rows"], unlabeled=False)
    b_evl = _one_role(sliced_rows["d_eval_dev_rows"], unlabeled=False)

    if modality == "vision":
        verify_four_role_probe_isolation(
            FourRoleProbeBanks(
                p_enc_gallery=b_gal,
                p_enc_query=b_qry,
                p_opt=b_opt,
                p_val=b_val,
                d_eval_dev=b_evl,
            )
        )
    else:
        verify_four_role_probe_isolation(
            FourRoleProbeBanks(
                p_enc_gallery=b_gal["input_ids"],
                p_enc_query=b_qry["input_ids"],
                p_opt=b_opt["input_ids"],
                p_val=b_val["input_ids"],
                d_eval_dev=b_evl["input_ids"],
            )
        )

    return {
        "d_eval_dev": b_evl,
        "p_enc_gallery": b_gal,
        "p_enc_query": b_qry,
        "p_opt": b_opt,
        "p_val": b_val,
    }


def _synthesize_train_cal_temperature_views(
    base_train_entry: Mapping[str, Any],
    *,
    scales: Sequence[float] = (0.70, 1.00, 1.35),
) -> list[dict[str, Any]]:
    """Build strictly within-`train_cal` full-checkpoint readout-temperature views (`0` `dev_val` data)."""
    views: list[dict[str, Any]] = []
    src_mod: nn.Module = base_train_entry["model_fp32"]
    for idx, sc in enumerate(scales):
        if abs(sc - 1.0) < 1e-9:
            v_mod = src_mod
        else:
            v_mod = copy.deepcopy(src_mod).to("cpu")
            lin_layers = [sub for sub in v_mod.modules() if isinstance(sub, nn.Linear)]
            if lin_layers:
                with torch.no_grad():
                    lin_layers[-1].weight.mul_(float(sc))
                    if lin_layers[-1].bias is not None:
                        lin_layers[-1].bias.mul_(float(sc))
            tag_fp32_reference_subject(v_mod)
        views.append(
            {
                **base_train_entry,
                "model_fp32": v_mod,
                "subject_id": f"{base_train_entry['subject_id']}__tview_{idx}",
            }
        )
    return views


def run_cohort_c2_panel_full_ckpt_evaluation(
    *,
    panel_id: str,
    endpoint_kind: str,
    loaded_branches: Sequence[Mapping[str, Any]],
    shared_role_banks: Mapping[str, Any],
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Execute Cohort C2 full-checkpoint quantized-subject transfer, 7-scheme retrieval, & 7-arm stability."""
    dev = torch.device(device)
    is_descriptive = endpoint_kind == "DESCRIPTIVE_SAME_AUTHOR_DEPTH_SERIES_NEVER_BOOTSTRAPPED"
    is_same_task = endpoint_kind == "SAME_TASK_AUTHOR_DISJOINT_FP32_TRANSFER"

    if is_descriptive:
        train_entries = list(loaded_branches[:2])
        dev_entries = list(loaded_branches[2:])
    else:
        train_entries = [
            b for b in loaded_branches if str(b["partition_role"]) == "train_cal"
        ]
        dev_entries = [
            b for b in loaded_branches if str(b["partition_role"]) == "dev_val"
        ]

    # 1. 7-scheme x 7-method FP64 DGEMM cross-precision retrieval
    retrieval_out = evaluate_full_ckpt_multi_precision_retrieval(
        train_subjects=train_entries,
        unseen_fp32_dev_subjects=dev_entries,
        banks=shared_role_banks,
        cross_task_simplex_invariant=not is_same_task,
        work_device=dev,
    )

    # 2. Multi-layer (`Trunk + Head`) 7-arm post-edit quantization stability on first unseen dev_val branch
    target_for_7arm = dev_entries[0] if dev_entries else train_entries[-1]
    src_for_7arm = {
        "model_fp32": target_for_7arm["parent_model_fp32"],
        "subject_id": str(target_for_7arm["parent_repo_id"]),
    }
    pkt_7arm = fit_multilayer_7arm_phase_a_packet(
        source_subject=src_for_7arm,
        target_subject=target_for_7arm,
        p_opt=target_for_7arm.get("p_opt", shared_role_banks["p_opt"]),
        p_val=target_for_7arm.get("p_val", shared_role_banks["p_val"]),
        work_device=dev,
    )
    stability_7arm = evaluate_multilayer_7arm_phase_b_packet(
        pkt_7arm,
        target_subject=target_for_7arm,
        d_eval_dev=target_for_7arm.get("d_eval_dev", shared_role_banks["d_eval_dev"]),
        work_device=dev,
    )

    # 3. Same-task author-disjoint full-checkpoint `3 x 4` + `0.5x` transfer grid
    efficiency_grid: dict[str, Any] | None = None
    if is_same_task and train_entries and dev_entries:
        expanded_train: list[dict[str, Any]] = []
        for tr_e in train_entries:
            expanded_train.extend(_synthesize_train_cal_temperature_views(tr_e))
        gallery_all = [*train_entries, *dev_entries]
        dev_with_gal_ix = [
            {**d_e, "gallery_index": len(train_entries) + u_i}
            for u_i, d_e in enumerate(dev_entries)
        ]

        pa_pkt = fit_crossed_3x4_phase_a_packet(
            cohort_id=panel_id,
            train_subjects=expanded_train,
            gallery_fp32_subjects=gallery_all,
            p_enc_gallery=shared_role_banks["p_enc_gallery"],
            p_opt=shared_role_banks["p_opt"],
            p_val=shared_role_banks["p_val"],
            primary_meta_hidden=48,
            meta_epochs=45,
            device=dev,
            release_fp32_sources_after_quant=True,
        )
        comp_pkt = compile_crossed_3x4_pre_eval_packet(
            pa_pkt,
            unseen_fp32_dev_subjects=dev_with_gal_ix,
            p_enc_query=shared_role_banks["p_enc_query"],
            p_opt=shared_role_banks["p_opt"],
            p_val=shared_role_banks["p_val"],
            work_device=dev,
        )
        efficiency_grid = evaluate_crossed_3x4_phase_b_packet(
            pa_pkt,
            unseen_fp32_dev_subjects=dev_with_gal_ix,
            p_enc_query=shared_role_banks["p_enc_query"],
            p_opt=shared_role_banks["p_opt"],
            p_val=shared_role_banks["p_val"],
            d_eval_dev=shared_role_banks["d_eval_dev"],
            precompiled_dev_deltas_packet=comp_pkt,
            work_device=dev,
        )

    return {
        "crossed_3x4_and_0p5x_grid": efficiency_grid,
        "endpoint_kind": endpoint_kind,
        "include_in_author_cluster_bootstrap": not is_descriptive,
        "multi_precision_retrieval": retrieval_out,
        "multilayer_7arm_post_edit_stability": stability_7arm,
        "panel_id": panel_id,
        "sealed_test_looks_executed": 0,
    }


def run_cohort_c2_full_ckpt_gpu_modality_worker(
    worker_slice: str,
    *,
    manifest_doc: Mapping[str, Any],
    token: str | None = None,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Execute bounded L4 GPU worker slice (`'vision'` or `'text_and_c1'`) with `0` sealed/<1M looks."""
    t0 = time.perf_counter()
    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    c1_out: dict[str, Any] | None = None
    if worker_slice == "text_and_c1":
        c1_banks = build_cohort_c1_probe_banks()
        c1_cohort = build_cohort_c1_independent_lineages(
            n_train_cal=8, n_dev_val=6, train_steps=85
        )
        c1_grid = run_crossed_3x4_full_ckpt_efficiency_grid(
            cohort_id="cohort_c1_controlled_multilayer_transformer_29366p",
            train_subjects=c1_cohort["train_cal_subjects"],
            unseen_fp32_dev_subjects=c1_cohort["dev_val_subjects"],
            banks=c1_banks,
            primary_meta_hidden=64,
            meta_epochs=90,
            device=dev,
            release_fp32_sources_after_quant=True,
        )
        c1_ret = evaluate_full_ckpt_multi_precision_retrieval(
            train_subjects=c1_cohort["train_cal_subjects"],
            unseen_fp32_dev_subjects=c1_cohort["dev_val_subjects"],
            banks=c1_banks,
            work_device=dev,
        )
        c1_7arm = evaluate_multilayer_full_ckpt_7arm_stability(
            source_subject=c1_cohort["dev_val_subjects"][0],
            target_subject=c1_cohort["dev_val_subjects"][1],
            banks=c1_banks,
            work_device=dev,
        )
        c1_out = {
            "crossed_3x4_and_0p5x_grid": c1_grid,
            "multi_precision_retrieval": c1_ret,
            "multilayer_7arm_post_edit_stability": c1_7arm,
            "unique_params_by_data_ptr": c1_cohort["unique_params_per_subject"],
        }
        target_modality = "text"
    elif worker_slice == "vision":
        target_modality = "vision"
    else:
        raise ValueError(f"Unknown Lane-C L4 worker_slice: {worker_slice}")

    panels = manifest_doc["cohort_c2_real_hf_1m_to_10m_full_checkpoints"]["panels"]
    ds_cache: dict[str, dict[str, Any]] = {}
    panel_outputs: dict[str, Any] = {}

    for panel_id, panel_cfg in sorted(panels.items()):
        branches = list(panel_cfg["branches"])
        if not branches or str(branches[0]["modality"]) != target_modality:
            continue

        anchor_ds = str(branches[-1]["dataset_key"])
        if anchor_ds not in ds_cache:
            ds_cache[anchor_ds] = stream_and_partition_dataset(
                anchor_ds, max_needed_rows=900, token=token
            )
        sliced_anchor = _slice_disjoint_real_hf_four_role_rows(
            ds_cache[anchor_ds]["dedup_rows"], dataset_key=anchor_ds
        )
        anchor_label_names = ds_cache[anchor_ds].get("label_names")

        loaded_branch_objs: list[dict[str, Any]] = []
        shared_banks_tensor: dict[str, Any] | None = None

        for entry in branches:
            pid = str(entry["parent_repo_id"])
            prev = str(entry["parent_revision"])
            cid = str(entry["child_repo_id"])
            crev = str(entry["child_revision"])
            fkind = str(entry["finetune_kind"])
            num_lbl = int(entry["num_labels"])

            assert_lane_c_repo_eligible(pid)
            assert_lane_c_repo_eligible(cid)

            p_mod, _ = load_strict_hf_module(
                pid,
                prev,
                modality=target_modality,
                is_causal_lm=False,
                is_parent=True,
                token=token,
            )
            tag_fp32_reference_subject(p_mod)

            if fkind == "peft_lora_adapter":
                b_spec = BranchSpec(
                    branch_id=cid.replace("/", "__"),
                    role=str(entry["partition_role"]),
                    scheduled_dev_index=None,
                    modality=target_modality,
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
                    num_labels=num_lbl,
                    is_causal_lm=False,
                    upstream_split_provenance="LANE_C_L4_FULL_CKPT_TRANSFER",
                    exact_retrieval_status="ELIGIBLE",
                )
                c_mod, c_meta = load_strict_peft_merged_child(b_spec, token=token)
            else:
                c_mod, c_meta = load_strict_hf_module(
                    cid,
                    crev,
                    modality=target_modality,
                    is_causal_lm=False,
                    is_parent=False,
                    token=token,
                )
            tag_fp32_reference_subject(c_mod)

            entry_banks = _tensorize_real_hf_role_banks_for_entry(
                sliced_anchor, entry, c_meta, token=token
            )
            if shared_banks_tensor is None:
                shared_banks_tensor = entry_banks

            remap: list[int] | None = None
            if (
                str(panel_cfg["endpoint_kind"]) == "SAME_TASK_AUTHOR_DISJOINT_FP32_TRANSFER"
                and num_lbl > 1
            ):
                remap, _ = resolve_documented_label_bijection(
                    anchor_label_names, c_meta.get("id2label", {}), num_lbl
                )

            loaded_branch_objs.append(
                {
                    "author_namespace": str(entry["author_namespace"]),
                    "child_repo_id": cid,
                    "d_eval_dev": entry_banks["d_eval_dev"],
                    "include_in_author_cluster_bootstrap": bool(
                        entry["include_in_author_cluster_bootstrap"]
                    ),
                    "label_remapper": remap,
                    "modality": target_modality,
                    "model_fp32": c_mod,
                    "p_enc_gallery": entry_banks["p_enc_gallery"],
                    "p_enc_query": entry_banks["p_enc_query"],
                    "p_opt": entry_banks["p_opt"],
                    "p_val": entry_banks["p_val"],
                    "parent_model_fp32": p_mod,
                    "parent_repo_id": pid,
                    "partition_role": str(entry["partition_role"]),
                    "subject_id": cid,
                    "unique_params_by_data_ptr": int(
                        c_meta["unique_params_by_data_ptr"]
                    ),
                }
            )

        assert shared_banks_tensor is not None
        panel_outputs[panel_id] = run_cohort_c2_panel_full_ckpt_evaluation(
            panel_id=panel_id,
            endpoint_kind=str(panel_cfg["endpoint_kind"]),
            loaded_branches=loaded_branch_objs,
            shared_role_banks=shared_banks_tensor,
            device=dev,
        )
        del loaded_branch_objs
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "cohort_c1": c1_out,
        "cohort_c2_panels": panel_outputs,
        "device_executed": str(dev),
        "elapsed_sec": round(time.perf_counter() - t0, 4),
        "sealed_test_looks_executed": 0,
        "sub_1m_repos_executed": 0,
        "worker_slice": worker_slice,
    }


def render_and_verify_lane_c_full_quant_report(
    results_doc: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    """Render JSON-bound `FULL_CKPT_QUANT_TRANSFER_REPORT.md` & verify every cell via `harness.report_gen`."""
    c1 = results_doc["cohort_c1"]
    c1_grid_rows: list[dict[str, Any]] = [
        *c1["crossed_3x4_and_0p5x_grid"]["primary_3x4_cells"],
        *c1["crossed_3x4_and_0p5x_grid"]["half_capacity_0p5x_cells"],
    ]
    c1_ret_rows: list[dict[str, Any]] = list(
        c1["multi_precision_retrieval"]["retrieval_by_precision"]
    )
    c1_7arm_rows: list[dict[str, Any]] = list(c1["multilayer_7arm_post_edit_stability"])

    grid_cols = [
        JsonBoundColumn("Cap", "capacity_arm"),
        JsonBoundColumn("Train Arm", "train_subject_arm"),
        JsonBoundColumn("Meta Prec", "deployed_meta_precision"),
        JsonBoundColumn("FP32 Fwds", "fp32_subject_forwards_during_training"),
        JsonBoundColumn("Wall ms", "synchronized_training_wall_clock_ms", "{:.2f}"),
        JsonBoundColumn("Live Peak B", "live_peak_working_memory_bytes"),
        JsonBoundColumn("Offline Subj B", "offline_serialized_subject_payload_bytes"),
        JsonBoundColumn("Byte Ratio", "subject_byte_compression_ratio", "{:.4f}"),
        JsonBoundColumn("Edit TV", "unseen_fp32_edit_tv", "{:.4f}"),
        JsonBoundColumn("Edit KL", "unseen_fp32_edit_kl_nats", "{:.4f}"),
        JsonBoundColumn("Ret Top1", "unseen_fp32_retrieval_top1", "{:.4f}"),
        JsonBoundColumn("Verdict", "verdict"),
    ]
    ret_cols = [
        JsonBoundColumn("Scheme", "quant_scheme"),
        JsonBoundColumn("Byte Ratio", "full_ckpt_byte_compression_ratio", "{:.4f}"),
        JsonBoundColumn("CodeMatch", "known_quantizer_code_match_top1", "{:.4f}"),
        JsonBoundColumn("ProbeX", "probex_raw_weight_aligned_top1", "{:.4f}"),
        JsonBoundColumn("ProbeX_perm", "probex_raw_weight_gauge_blinded_top1", "{:.4f}"),
        JsonBoundColumn("DSProbe", "dsprobe_origin_chunk_top1", "{:.4f}"),
        JsonBoundColumn("Theta_Hnorm", "h_norm_layer_chunk_top1", "{:.4f}"),
        JsonBoundColumn("MUAT_behav", "muat_behavioral_probe_top1", "{:.4f}"),
        JsonBoundColumn("MUAT_perm", "muat_behavioral_gauge_blinded_top1", "{:.4f}"),
    ]
    arm7_cols = [
        JsonBoundColumn("Scheme", "quant_scheme"),
        JsonBoundColumn("Arm", "arm_id"),
        JsonBoundColumn("Effect Gap TV", "edit_effect_tv_gap_vs_fp32_edit", "{:.6f}"),
        JsonBoundColumn("KL vs FP32", "kl_vs_fp32_edit_nats", "{:.6f}"),
        JsonBoundColumn("Target Gain TV", "target_gain_tv", "{:.6f}"),
        JsonBoundColumn("Prot Drift TV", "protected_drift_tv", "{:.6f}"),
        JsonBoundColumn("Total Bytes", "total_serialized_bytes_incl_scales_and_adapter"),
    ]

    t_c1_grid = render_json_bound_markdown_table(c1_grid_rows, grid_cols)
    v_c1_grid = verify_markdown_table_against_json(t_c1_grid, c1_grid_rows, grid_cols)

    t_c1_ret = render_json_bound_markdown_table(c1_ret_rows, ret_cols)
    v_c1_ret = verify_markdown_table_against_json(t_c1_ret, c1_ret_rows, ret_cols)

    t_c1_7arm = render_json_bound_markdown_table(c1_7arm_rows, arm7_cols)
    v_c1_7arm = verify_markdown_table_against_json(t_c1_7arm, c1_7arm_rows, arm7_cols)

    c2_sections: list[str] = []
    total_cells_verified = (
        v_c1_grid["cells_verified"]
        + v_c1_ret["cells_verified"]
        + v_c1_7arm["cells_verified"]
    )
    for panel_id, p_data in sorted(results_doc["cohort_c2_panels"].items()):
        p_ret_rows = list(p_data["multi_precision_retrieval"]["retrieval_by_precision"])
        p_7arm_rows = list(p_data["multilayer_7arm_post_edit_stability"])
        t_p_ret = render_json_bound_markdown_table(p_ret_rows, ret_cols)
        v_p_ret = verify_markdown_table_against_json(t_p_ret, p_ret_rows, ret_cols)
        t_p_7arm = render_json_bound_markdown_table(p_7arm_rows, arm7_cols)
        v_p_7arm = verify_markdown_table_against_json(t_p_7arm, p_7arm_rows, arm7_cols)
        total_cells_verified += v_p_ret["cells_verified"] + v_p_7arm["cells_verified"]

        sec_lines = [
            f"### {panel_id} (`{p_data['endpoint_kind']}` · `bootstrap={p_data['include_in_author_cluster_bootstrap']}`)",
            "",
        ]
        if p_data.get("crossed_3x4_and_0p5x_grid") is not None:
            p_g_rows = [
                *p_data["crossed_3x4_and_0p5x_grid"]["primary_3x4_cells"],
                *p_data["crossed_3x4_and_0p5x_grid"]["half_capacity_0p5x_cells"],
            ]
            t_p_g = render_json_bound_markdown_table(p_g_rows, grid_cols)
            v_p_g = verify_markdown_table_against_json(t_p_g, p_g_rows, grid_cols)
            total_cells_verified += v_p_g["cells_verified"]
            sec_lines.extend(["#### Crossed `3 x 4` + `0.5x` Transfer Grid", "", t_p_g, ""])
        sec_lines.extend(
            [
                "#### 7-Scheme `FP64 DGEMM` Cross-Precision Retrieval",
                "",
                t_p_ret,
                "",
                "#### Multi-Layer (`Trunk + Head`) 7-Arm Post-Edit Stability",
                "",
                t_p_7arm,
                "",
            ]
        )
        c2_sections.append("\n".join(sec_lines))

    manifest_sha = str(
        results_doc.get(
            "manifest_v1_3_sha256",
            results_doc.get(
                "manifest_v1_2_sha256", results_doc.get("manifest_v1_1_sha256", "")
            ),
        )
    )
    md_lines = [
        f"# Lane C (`{PROTOCOL_VERSION}`) Empirical Report: True Full-Checkpoint `INT8` / `INT4` Quantized-Subject Training -> Unseen Author-Disjoint `FP32` Transfer",
        "",
        f"- **Modal App ID:** `{results_doc.get('modal_app_id', 'LOCAL_TEST')}`",
        f"- **Manifest (`{PROTOCOL_VERSION}`) SHA-256:** `{manifest_sha}`",
        f"- **Cohort C1 Fitted Packet SHA-256:** `{c1['crossed_3x4_and_0p5x_grid']['fitted_packet_sha256']}`",
        f"- **Sealed Test Looks Executed:** `{results_doc.get('sealed_test_looks_executed', 0)}`",
        "",
        "## 1. Cohort C1 (`ControlledFullCkptTransformer`, `29,366` Unique Params)",
        "",
        "### 1.1 Crossed `3 x 4` + `0.5x` Full-Checkpoint Efficiency & Honest Live-Peak Resource Verdict",
        "",
        t_c1_grid,
        "",
        "### 1.2 7-Scheme x 7-Method `FP64 DGEMM` Cross-Precision Retrieval",
        "",
        t_c1_ret,
        "",
        "### 1.3 14-Arm (`INT8` + `INT4` x 7-Arm) Multi-Layer (`Trunk + Head`) Post-Edit Stability",
        "",
        t_c1_7arm,
        "",
        "## 2. Cohort C2 (`1M-10M` Real-HF Author-Disjoint Full-Checkpoint Panels)",
        "",
        *c2_sections,
    ]
    md_text = "\n".join(md_lines).strip() + "\n"
    if "file:///" in md_text:
        raise ValueError("Forbidden file:/// URI found in generated Lane-C report!")
    return md_text, {"total_cells_verified": total_cells_verified}


def aggregate_and_render_lane_c_full_quant_report(
    vision_out: Mapping[str, Any],
    text_and_c1_out: Mapping[str, Any],
    *,
    modal_app_id: str,
    manifest_v1_3_sha256: str | None = None,
    cpu_receipt_v1_3_sha256: str | None = None,
    manifest_v1_2_sha256: str | None = None,
    cpu_receipt_v1_2_sha256: str | None = None,
    manifest_v1_1_sha256: str | None = None,
    cpu_receipt_v1_1_sha256: str | None = None,
) -> tuple[dict[str, Any], str, str]:
    """Combine `vision` + `text_and_c1` L4 worker outputs and render verified JSON + Markdown."""
    eff_manifest_sha = (
        manifest_v1_3_sha256 or manifest_v1_2_sha256 or manifest_v1_1_sha256 or ""
    )
    eff_receipt_sha = (
        cpu_receipt_v1_3_sha256
        or cpu_receipt_v1_2_sha256
        or cpu_receipt_v1_1_sha256
        or ""
    )
    merged_panels = {
        **dict(vision_out.get("cohort_c2_panels", {})),
        **dict(text_and_c1_out.get("cohort_c2_panels", {})),
    }
    results_doc: dict[str, Any] = {
        "cohort_c1": text_and_c1_out["cohort_c1"],
        "cohort_c2_panels": merged_panels,
        "cpu_falsifier_receipt_v1_3_sha256": eff_receipt_sha,
        "manifest_v1_3_sha256": eff_manifest_sha,
        "modal_app_id": modal_app_id,
        "preserved_cpu_receipt_v1_1_sha256": PRESERVED_CPU_RECEIPT_V1_1_SHA256,
        "preserved_cpu_receipt_v1_2_sha256": PRESERVED_CPU_RECEIPT_V1_2_SHA256,
        "preserved_cpu_receipt_v1_sha256": PRESERVED_CPU_RECEIPT_V1_SHA256,
        "preserved_manifest_v1_1_sha256": PRESERVED_MANIFEST_V1_1_SHA256,
        "preserved_manifest_v1_2_sha256": PRESERVED_MANIFEST_V1_2_SHA256,
        "preserved_manifest_v1_sha256": PRESERVED_MANIFEST_V1_SHA256,
        "protocol_version": PROTOCOL_VERSION,
        "schema_version": "muat_lane_c_full_ckpt_quant_transfer_results_v1_3",
        "sealed_test_looks_executed": 0,
        "sub_1m_repos_executed": 0,
        "worker_elapsed_secs": [
            float(vision_out["elapsed_sec"]),
            float(text_and_c1_out["elapsed_sec"]),
        ],
    }
    md_txt, verify_meta = render_and_verify_lane_c_full_quant_report(results_doc)
    results_doc["report_cell_verification"] = verify_meta
    _ = verify_markdown_repo_hygiene
    json_txt = json.dumps(results_doc, indent=2, sort_keys=True) + "\n"
    return results_doc, json_txt, md_txt
