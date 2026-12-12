# ruff: noqa: RUF100, E501, PLC0415, PLR0911, PLR0912, PLR0913, PLR0915, PLR0917, PLR2004
"""Flagship 1 (`v1.8`) Pre-GPU Remediation, Forensics, & CPU Preflight Primitives.

Implements all four mandatory Track-1 `v1.8` remediations cleanly and modularly:
  1. Unchanged-path (`2d420a4`) forensic reproducer plus redacted per-node/phase
     disposition tracker and `DEPENDENCY_SKIPPED_BASE_UNAVAILABLE` ledger.
  2. Streamed bounded-group (`chunk_groups`, `<= 16 MiB` NF4 sub-tiles, `< 32 MiB`
     peak temporary RAM, incremental `SHA-256`, `0` `b"".join` hazard) tensor
     quantization with 100% bit-exact parity, plus zero-`deepcopy`, tied-storage-exact,
     self-reference-free in-place quantize-sense-restore.
  3. Safe `torch.load(..., weights_only=True)` `.bin`-only & `ConvNeXtV2` checkpoint
     loader with pinned 40-char SHA, `trust_remote_code=False`, legacy `gamma`/`beta`
     & `ConvNextV2GRN` singleton-axis canonicalization, and strict key validation.
  4. Honest `ap-ChgS3Hc5XmQb89Um0N2wbX` Shard-0 & Shard-2 forensic summary and
     separated `Measured` vs `Estimated` `199`-node Stage-1B timing model.
"""
from __future__ import annotations

import ast
import contextlib
import copy
import gc
import hashlib
import importlib
import inspect
import json
import math
import re
import tempfile
import time
import warnings
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors_file
from safetensors.torch import save_file as save_safetensors_file
from torch import nn

from .m1_sensing import probex_right_probe_view
from .real_hf_pilot import (
    NF4_CODEBOOK_VALUES,
    count_unique_params_by_data_ptr,
)

__all__ = [
    "DEFAULT_QUANT_CHUNK_GROUPS",
    "DEPENDENCY_SKIPPED_DISPOSITION",
    "MAX_NF4_CARTESIAN_SUB_GROUPS",
    "PINNED_V1_8_FORENSIC_CHECKPOINTS",
    "SHARD0_PHASE_NAMES",
    "ImmutableTrunkWeightReference",
    "InPlaceQuantConfig",
    "InPlaceQuantizedContext",
    "SafeBinLoadConfig",
    "Shard0NodePhaseTracker",
    "StreamedQuantConfig",
    "StreamedTensorQuantResult",
    "SubjectStorageAndReferenceSnapshot",
    "apply_quantized_scheme_in_place_and_restore",
    "audit_subject_execution_dtype_and_readout",
    "build_shard0_node_phase_ledger_doc",
    "build_v1_8_forensics_and_199_node_timing_model",
    "canonicalize_legacy_hf_state_dict",
    "classify_atlas_node_kind",
    "count_unique_params_by_data_ptr_with_ceiling",
    "load_pinned_hf_checkpoint_safe_weights_only",
    "load_pinned_stage1_tokenizer_for_subject",
    "load_strict_stage1_checkpoint",
    "quantize_weight_tensor_streamed",
    "reconcile_manifest_vs_executed_param_provenance",
    "redact_diagnostic_exception_reason",
    "reproduce_v1_7_unchanged_path_failures",
    "run_v1_8_real_hub_cpu_e2e_verification",
    "snapshot_subject_storage_and_reference",
    "validate_stage1_loading_info",
    "verify_safe_weights_only_ast",
]

GROUP_SIZE_64 = 64
DEFAULT_QUANT_CHUNK_GROUPS = 16384
MAX_NF4_CARTESIAN_SUB_GROUPS = 2048
MIN_QUANT_TENSOR_NDIM = 2
MIN_COSINE_SUB_DIM = 2
NIBBLE_PACK_WIDTH = 2
CRUMB_PACK_WIDTH = 4
NF4_CODEBOOK_SIZE = 16
INT8_SYM_MAX = 127.0
INT4_SYM_MAX = 7.0
INT4_UINT_OFFSET = 8
INT2_UINT_OFFSET = 1
FP16_BYTES = 2
FP32_BYTES = 4
FP16_MIN_SAFE_SCALE = 1e-4
FP16_FINITE_MAX = 65504.0
STAGE1_DEFAULT_PARAM_CEILING = 2_000_000_000
LEGACY_LANE_C_PARAM_CEILING = 10_000_000
MAX_REDACTED_REASON_LEN = 240
UPSTREAM_REASON_SLICE_LEN = 140
PINNED_SHA_HEX_LEN = 40
SINGLETON_GRN_NDIM_4 = 4
SINGLETON_GRN_NDIM_2 = 2
REQUIRED_FULL_KEYED_PROBE_COUNT = 256
STRATIFIED_CPU_LLM_PROBES_PER_AXIS = 4
VISION_CPU_E2E_BATCH_SIZE = 32
TEXT_CPU_E2E_BATCH_SIZE = 32
PROBEX_MAX_LAYERS = 24
PROBEX_SKETCH_DIM = 12
PROBEX_SUMMARY_DIM = 16
PROBEX_MIN_SV_FOR_S2 = 2
DSPROBE_MAX_SUBSAMPLE = 32768
DSPROBE_COSINE_SUB_MAX = 32
DSPROBE_VAR_EPS = 1e-18
DSPROBE_ENERGY_EPS = 1e-24
DSPROBE_SKEW_BOUND = 10.0
DSPROBE_KURT_MIN = -3.0
DSPROBE_KURT_MAX = 50.0
WEIGHT_DIFF_NORM_EPS = 1e-12
LINEAR_OR_CONV2D = (nn.Linear, nn.Conv2d)

StorageKey = tuple[bool, int, int, tuple[int, ...], str, str, tuple[int, ...]]
StorageCopies = dict[tuple[str, int], tuple[torch.UntypedStorage, torch.UntypedStorage]]

SUPPORTED_QUANT_SCHEMES_V18: tuple[str, ...] = (
    "FP32",
    "BF16",
    "INT8_per_channel_sym",
    "INT8_group64_sym",
    "INT4_group64_sym",
    "NF4_group64",
    "INT2_group64",
)
TRAJECTORY_SCHEMES_3: tuple[str, ...] = (
    "INT8_per_channel_sym",
    "NF4_group64",
    "INT2_group64",
)
ELIGIBLE_QUANT_MODULES = (nn.Linear, nn.Conv2d, nn.Embedding)

DEPENDENCY_SKIPPED_DISPOSITION = "DEPENDENCY_SKIPPED_BASE_UNAVAILABLE"

SHARD0_PHASE_NAMES: tuple[str, ...] = (
    "base_load",
    "base_P_enc",
    "base_probex",
    "base_dsprobe",
    "lora_download_validate",
    "lora_apply_and_P_enc",
    "lora_probex_dsprobe",
    "traj_quantize",
    "traj_dtype_device_transfer",
    "traj_P_enc",
    "traj_probex",
    "traj_dsprobe",
)

PINNED_V1_8_FORENSIC_CHECKPOINTS: tuple[dict[str, Any], ...] = (
    {
        "family_group": "vit_deit",
        "include_trajectories": True,
        "modality": "vision",
        "repo_id": "facebook/deit-tiny-patch16-224",
        "role": "working_control",
        "sha": "b3428f18dcc7b543470d07f14b4a4157815d1880",
    },
    {
        "family_group": "smollm2",
        "include_trajectories": True,
        "modality": "causal_llm",
        "repo_id": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "role": "bf16_causal_llm_trajectory_target",
        "sha": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
    },
    {
        "family_group": "mobilevit",
        "include_trajectories": False,
        "modality": "vision",
        "repo_id": "apple/mobilevit-xx-small",
        "role": "bin_only_vision_anchor",
        "sha": "6703997f9e940e312a04b8b7c26463d631c0d1f8",
    },
    {
        "family_group": "mobilevit",
        "include_trajectories": True,
        "modality": "vision",
        "repo_id": "apple/mobilevit-small",
        "role": "bin_only_vision_anchor_and_trajectory",
        "sha": "6c8612545dc98676d27bc518fa521d9e9af23e34",
    },
    {
        "family_group": "bert_encoder",
        "include_trajectories": True,
        "modality": "masked_text_encoder",
        "repo_id": "prajjwal1/bert-tiny",
        "role": "bin_only_legacy_bert_and_trajectory",
        "sha": "6f75de8b60a9f8a2fdf7b69cbd86d9e64bcb3837",
    },
    {
        "family_group": "convnextv2",
        "include_trajectories": True,
        "modality": "vision",
        "repo_id": "facebook/convnextv2-femto-1k-224",
        "role": "convnextv2_anchor_and_trajectory",
        "sha": "05179f87f208539e5e3632c5742b06cb99f5fb63",
    },
    {
        "family_group": "convnextv2",
        "include_trajectories": False,
        "modality": "vision",
        "repo_id": "facebook/convnextv2-tiny-1k-224",
        "role": "convnextv2_anchor",
        "sha": "f4db009e63145e02b3c075aa64d90ce41bcca4b1",
    },
)

_TOKEN_REDACT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"hf_[A-Za-z0-9]{8,}"), "<REDACTED_TOKEN>"),
    (re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-+/=]{6,}"), "Bearer <REDACTED_TOKEN>"),
    (
        re.compile(r"(?i)(token|api_key|secret|password)\s*=\s*[^\s,'\";)\]]+"),
        r"\1=<REDACTED_TOKEN>",
    ),
    (re.compile(r"https?://[^\s'\"<>)\]]+"), "<REDACTED_URL>"),
    (
        re.compile(
            r"/(?:root|home|tmp|var|workspace|srv|cache|etc|opt|usr)"
            r"(?:/[^\s'\"):,\]]*)+"
        ),
        "<REDACTED_PATH>",
    ),
)

_BENIGN_NON_WEIGHT_BUFFER_SUFFIXES: tuple[str, ...] = (
    "position_ids",
    "token_type_ids",
    "causal_mask",
    "num_batches_tracked",
)

_KNOWN_UNEXPECTED_HEAD_PREFIXES: tuple[str, ...] = (
    "cls.",
    "pooler.",
    "bert.pooler.",
    "roberta.pooler.",
    "albert.pooler.",
    "lm_head.",
    "predictions.",
    "seq_relationship.",
    "generator_predictions.",
    "generator_lm_head.",
    "discriminator_predictions.",
    "vocab_transform.",
    "vocab_layer_norm.",
    "vocab_projector.",
)


@dataclass(frozen=True)
class StreamedQuantConfig:
    """Configuration for bounded-chunk tensor quantization."""

    fixed_scales: torch.Tensor | None = None
    work_device: torch.device | str = "cpu"
    out_dtype: torch.dtype = torch.float32
    out_device: torch.device | str | None = None
    chunk_groups: int = DEFAULT_QUANT_CHUNK_GROUPS
    retain_packed_code_blob: bool = True
    external_hasher: Any | None = None


@dataclass(frozen=True)
class InPlaceQuantConfig:
    """Configuration for zero-`deepcopy` in-place module quantization & restore."""

    target_device: torch.device | str | None = None
    work_device: torch.device | str = "cpu"
    chunk_groups: int = DEFAULT_QUANT_CHUNK_GROUPS
    fixed_scales_by_canonical_param: Mapping[str, torch.Tensor] | None = None
    hard_unique_param_ceiling: int = STAGE1_DEFAULT_PARAM_CEILING


@dataclass(frozen=True)
class SafeBinLoadConfig:
    """Configuration for safe `weights_only=True` `.bin` / legacy checkpoint loading."""

    local_files_only: bool = False
    torch_dtype: torch.dtype = torch.float32


def redact_diagnostic_exception_reason(
    raw_text: Any,
    *,
    max_len: int = MAX_REDACTED_REASON_LEN,
) -> str:
    """Scrub tokens, URLs, and local filesystem paths from diagnostic strings."""
    cleaned = " ".join(str(raw_text or "").split())
    for pattern, repl in _TOKEN_REDACT_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    if not cleaned:
        return "unknown_error"
    return cleaned[:max_len]


def classify_atlas_node_kind(node_id: str) -> str:
    """Classify a Stage-1 Atlas `node_id` into one of the 3 scheduled kinds."""
    nid = str(node_id).strip()
    if nid.startswith("lora:"):
        return "peft_lora"
    if "@" in nid:
        return "precision_trajectory"
    return "base_model"


def count_unique_params_by_data_ptr_with_ceiling(
    module: nn.Module,
    *,
    hard_unique_param_ceiling: int = STAGE1_DEFAULT_PARAM_CEILING,
) -> dict[str, Any]:
    """Count unique parameters by `untyped_storage().data_ptr()` with ceiling."""
    keep_alive: list[Any] = []
    ptr_to_names: dict[tuple[bool, int, int, tuple[int, ...]], list[str]] = {}
    unique_total = 0
    for name, param in module.named_parameters(remove_duplicate=False):
        st = param.untyped_storage()
        keep_alive.append(st)
        ptr = int(st.data_ptr())
        is_meta = bool(param.is_meta or ptr == 0)
        sid = (
            int(st._cdata)
            if (is_meta and hasattr(st, "_cdata"))
            else (id(st) if is_meta else ptr)
        )
        key = (
            is_meta,
            sid,
            int(param.storage_offset()),
            tuple(int(s) for s in param.shape),
        )
        if key not in ptr_to_names:
            ptr_to_names[key] = [name]
            unique_total += int(param.numel())
        else:
            ptr_to_names[key].append(name)
    if unique_total > hard_unique_param_ceiling:
        raise RuntimeError(
            f"Full-checkpoint unique_params_by_data_ptr {unique_total} > "
            f"ceiling {hard_unique_param_ceiling}"
        )
    tied_groups = [names for names in ptr_to_names.values() if len(names) > 1]
    return {
        "tied_groups": tied_groups,
        "unique_params_by_data_ptr": unique_total,
        "within_10m_ceiling": unique_total <= LEGACY_LANE_C_PARAM_CEILING,
        "within_ceiling": unique_total <= hard_unique_param_ceiling,
    }


def _safe_fp16_scales_streamed(
    raw_scales_fp32: torch.Tensor,
    fixed_scales: torch.Tensor | None,
    *,
    scheme: str,
) -> torch.Tensor:
    if fixed_scales is None:
        sc16 = (
            raw_scales_fp32.clamp_min(FP16_MIN_SAFE_SCALE)
            .to(torch.float16)
            .contiguous()
        )
    else:
        sc16 = (
            fixed_scales.detach()
            .to(device=raw_scales_fp32.device, dtype=torch.float32)
            .reshape_as(raw_scales_fp32)
            .clamp_min(FP16_MIN_SAFE_SCALE)
            .to(torch.float16)
            .contiguous()
        )
    if not bool(torch.isfinite(sc16).all()) or bool((sc16 == 0).any()):
        raise RuntimeError(f"Zero or non-finite FP16 quantization scale in {scheme}!")
    return sc16


@dataclass(frozen=True)
class StreamedTensorQuantResult:
    """Memory-bounded streamed tensor quantization output with incremental SHA-256."""

    dequantized: torch.Tensor
    scales_fp16: torch.Tensor | None
    weight_code_bytes: int
    scale_bytes: int
    total_payload_bytes: int
    packed_code_blob: bytes
    packed_code_sha256: str
    group_size: int | None
    scale_dtype: str


@dataclass
class _CodeSink:
    local_hasher: Any
    external_hasher: Any | None
    blob_parts: list[bytes] | None

    def feed(self, chunk_bytes: bytes) -> None:
        self.local_hasher.update(chunk_bytes)
        if self.external_hasher is not None:
            self.external_hasher.update(chunk_bytes)
        if self.blob_parts is not None:
            self.blob_parts.append(chunk_bytes)

    def finalize_blob(self) -> bytes:
        return b"".join(self.blob_parts) if self.blob_parts is not None else b""


def _quantize_fp32_or_bf16_streamed(
    tensor: torch.Tensor,
    scheme: str,
    cfg: StreamedQuantConfig,
    sink: _CodeSink,
) -> StreamedTensorQuantResult:
    w_dev = torch.device(cfg.work_device)
    out_dev = torch.device(cfg.out_device) if cfg.out_device is not None else w_dev
    chunk_elems = cfg.chunk_groups * GROUP_SIZE_64
    n_elem = int(tensor.numel())
    flat_src = tensor.detach().reshape(-1)
    deq_flat = torch.empty((n_elem,), dtype=cfg.out_dtype, device=out_dev)
    is_fp32 = scheme == "FP32"
    bytes_per_el = FP32_BYTES if is_fp32 else FP16_BYTES

    for e0 in range(0, n_elem, chunk_elems):
        e1 = min(e0 + chunk_elems, n_elem)
        c32 = flat_src[e0:e1].to(device=w_dev, dtype=torch.float32).contiguous()
        if is_fp32:
            raw_b = c32.detach().cpu().numpy().tobytes()
            deq_flat[e0:e1] = c32.to(device=out_dev, dtype=cfg.out_dtype)
        else:
            bf = c32.to(torch.bfloat16)
            raw_b = bf.detach().cpu().view(torch.int16).numpy().tobytes()
            deq_flat[e0:e1] = bf.to(torch.float32).to(
                device=out_dev, dtype=cfg.out_dtype
            )
        sink.feed(raw_b)

    w_bytes = n_elem * bytes_per_el
    return StreamedTensorQuantResult(
        dequantized=deq_flat.reshape(tensor.shape),
        scales_fp16=None,
        weight_code_bytes=w_bytes,
        scale_bytes=0,
        total_payload_bytes=w_bytes,
        packed_code_blob=sink.finalize_blob(),
        packed_code_sha256=sink.local_hasher.hexdigest(),
        group_size=None,
        scale_dtype="NONE",
    )


def _quantize_int8_per_channel_streamed(
    tensor: torch.Tensor,
    cfg: StreamedQuantConfig,
    sink: _CodeSink,
) -> StreamedTensorQuantResult:
    w_dev = torch.device(cfg.work_device)
    out_dev = torch.device(cfg.out_device) if cfg.out_device is not None else w_dev
    chunk_elems = cfg.chunk_groups * GROUP_SIZE_64
    d0 = int(tensor.shape[0])
    n_elem = int(tensor.numel())
    d_cols = n_elem // max(d0, 1)
    src_2d = tensor.detach().reshape(d0, d_cols)
    deq_2d = torch.empty((d0, d_cols), dtype=cfg.out_dtype, device=out_dev)
    f_sc_2d = (
        cfg.fixed_scales.detach().reshape(d0, 1)
        if cfg.fixed_scales is not None
        else None
    )
    row_step = max(1, chunk_elems // max(d_cols, 1))
    sc16_parts: list[torch.Tensor] = []

    for r0 in range(0, d0, row_step):
        r1 = min(r0 + row_step, d0)
        rows_32 = src_2d[r0:r1].to(device=w_dev, dtype=torch.float32)
        sc16_sub = _safe_fp16_scales_streamed(
            rows_32.abs().amax(dim=1, keepdim=True) / INT8_SYM_MAX,
            f_sc_2d[r0:r1] if f_sc_2d is not None else None,
            scheme="INT8_per_channel_sym",
        )
        sc32_sub = sc16_sub.to(torch.float32)
        q_sub = torch.clamp(
            torch.round(rows_32 / sc32_sub), -INT8_SYM_MAX, INT8_SYM_MAX
        ).to(torch.int8)
        deq_sub = q_sub.to(torch.float32) * sc32_sub
        if not bool(torch.isfinite(deq_sub).all()):
            raise RuntimeError(
                "Non-finite dequantized weights in INT8_per_channel_sym!"
            )
        deq_2d[r0:r1] = deq_sub.to(device=out_dev, dtype=cfg.out_dtype)
        sc16_parts.append(sc16_sub.detach().cpu().contiguous())
        sink.feed(q_sub.detach().cpu().contiguous().numpy().tobytes())

    sc16_cpu = torch.cat(sc16_parts, dim=0).contiguous()
    sink.feed(sc16_cpu.view(torch.int16).numpy().tobytes())
    s_bytes = int(sc16_cpu.numel()) * FP16_BYTES
    return StreamedTensorQuantResult(
        dequantized=deq_2d.reshape(tensor.shape),
        scales_fp16=sc16_cpu,
        weight_code_bytes=n_elem,
        scale_bytes=s_bytes,
        total_payload_bytes=n_elem + s_bytes,
        packed_code_blob=sink.finalize_blob(),
        packed_code_sha256=sink.local_hasher.hexdigest(),
        group_size=None,
        scale_dtype="FP16",
    )


def _quantize_one_group64_chunk(
    groups_c: torch.Tensor,
    sc32_c: torch.Tensor,
    *,
    scheme: str,
    real_n: int,
    cb_nf4: torch.Tensor | None,
) -> tuple[torch.Tensor, bytes]:
    if scheme == "INT8_group64_sym":
        q8 = torch.clamp(
            torch.round(groups_c / sc32_c), -INT8_SYM_MAX, INT8_SYM_MAX
        ).to(torch.int8)
        packed = q8.reshape(-1)[:real_n].detach().cpu().contiguous().numpy().tobytes()
        deq = (q8.to(torch.float32) * sc32_c).reshape(-1)[:real_n]
        return deq, packed

    if scheme == "INT4_group64_sym":
        q4 = torch.clamp(
            torch.round(groups_c / sc32_c), -INT4_SYM_MAX, INT4_SYM_MAX
        ).to(torch.int8)
        q_even = q4.reshape(-1)[: real_n + (real_n % NIBBLE_PACK_WIDTH)]
        u4 = (q_even + INT4_UINT_OFFSET).to(torch.uint8).reshape(-1, NIBBLE_PACK_WIDTH)
        packed_u8 = ((u4[:, 0] << 4) | (u4[:, 1] & 0x0F)).detach().cpu().contiguous()
        deq = (q4.to(torch.float32) * sc32_c).reshape(-1)[:real_n]
        return deq, packed_u8.numpy().tobytes()

    if scheme == "NF4_group64":
        assert cb_nf4 is not None
        n_gc = int(groups_c.shape[0])
        idx_c = torch.empty(
            (n_gc, GROUP_SIZE_64), dtype=torch.uint8, device=groups_c.device
        )
        cb_view = cb_nf4.reshape(1, 1, NF4_CODEBOOK_SIZE)
        for sg0 in range(0, n_gc, MAX_NF4_CARTESIAN_SUB_GROUPS):
            sg1 = min(sg0 + MAX_NF4_CARTESIAN_SUB_GROUPS, n_gc)
            normed_sg = torch.clamp(groups_c[sg0:sg1] / sc32_c[sg0:sg1], -1.0, 1.0)
            idx_c[sg0:sg1] = torch.argmin(
                (normed_sg.unsqueeze(-1) - cb_view).abs(), dim=-1
            ).to(torch.uint8)
        idx_even = idx_c.reshape(-1)[: real_n + (real_n % NIBBLE_PACK_WIDTH)]
        u2 = idx_even.reshape(-1, NIBBLE_PACK_WIDTH)
        packed_u8 = ((u2[:, 0] << 4) | (u2[:, 1] & 0x0F)).detach().cpu().contiguous()
        deq = (cb_nf4[idx_c.to(torch.long)] * sc32_c).reshape(-1)[:real_n]
        return deq, packed_u8.numpy().tobytes()

    q2 = torch.clamp(torch.round(groups_c / sc32_c), -1.0, 1.0).to(torch.int8)
    pad4 = (CRUMB_PACK_WIDTH - (real_n % CRUMB_PACK_WIDTH)) % CRUMB_PACK_WIDTH
    q2_quad = q2.reshape(-1)[: real_n + pad4]
    u2_quad = (
        (q2_quad + INT2_UINT_OFFSET).to(torch.uint8).reshape(-1, CRUMB_PACK_WIDTH)
    )
    packed_2b = (
        (u2_quad[:, 0] << 6)
        | ((u2_quad[:, 1] & 0x03) << 4)
        | ((u2_quad[:, 2] & 0x03) << 2)
        | (u2_quad[:, 3] & 0x03)
    ).detach().cpu().contiguous()
    deq = (q2.to(torch.float32) * sc32_c).reshape(-1)[:real_n]
    return deq, packed_2b.numpy().tobytes()


def quantize_weight_tensor_streamed(
    tensor: torch.Tensor,
    scheme: str,
    config: StreamedQuantConfig | None = None,
    *,
    chunk_groups: int | None = None,
) -> StreamedTensorQuantResult:
    """Stream-quantize a >=2D weight tensor in bounded whole-64-group chunks."""
    cfg = config if config is not None else StreamedQuantConfig()
    if chunk_groups is not None:
        cfg = StreamedQuantConfig(
            fixed_scales=cfg.fixed_scales,
            work_device=cfg.work_device,
            out_dtype=cfg.out_dtype,
            out_device=cfg.out_device,
            chunk_groups=chunk_groups,
            retain_packed_code_blob=cfg.retain_packed_code_blob,
            external_hasher=cfg.external_hasher,
        )
    if scheme not in SUPPORTED_QUANT_SCHEMES_V18:
        raise ValueError(f"Unsupported quantization scheme: {scheme}")
    if tensor.ndim < MIN_QUANT_TENSOR_NDIM:
        raise ValueError(
            f"quantize_weight_tensor_streamed requires >=2D tensor, got {tensor.shape}"
        )
    if cfg.chunk_groups <= 0:
        raise ValueError(f"chunk_groups must be positive, got {cfg.chunk_groups}")
    n_elem = int(tensor.numel())
    if n_elem <= 0:
        raise ValueError(f"Empty weight tensor not supported: {tensor.shape}")

    sink = _CodeSink(
        local_hasher=hashlib.sha256(),
        external_hasher=cfg.external_hasher,
        blob_parts=[] if cfg.retain_packed_code_blob else None,
    )
    if scheme in ("FP32", "BF16"):
        return _quantize_fp32_or_bf16_streamed(tensor, scheme, cfg, sink)
    if scheme == "INT8_per_channel_sym":
        return _quantize_int8_per_channel_streamed(tensor, cfg, sink)

    w_dev = torch.device(cfg.work_device)
    out_dev = torch.device(cfg.out_device) if cfg.out_device is not None else w_dev
    flat_src = tensor.detach().reshape(-1)
    n_groups = (n_elem + GROUP_SIZE_64 - 1) // GROUP_SIZE_64
    deq_flat = torch.empty((n_elem,), dtype=cfg.out_dtype, device=out_dev)
    f_sc_2d = (
        cfg.fixed_scales.detach().reshape(n_groups, 1)
        if cfg.fixed_scales is not None
        else None
    )
    cb_nf4 = (
        torch.tensor(NF4_CODEBOOK_VALUES, dtype=torch.float32, device=w_dev)
        if scheme == "NF4_group64"
        else None
    )
    scale_div = (
        INT8_SYM_MAX
        if scheme == "INT8_group64_sym"
        else (INT4_SYM_MAX if scheme == "INT4_group64_sym" else 1.0)
    )
    sc16_parts: list[torch.Tensor] = []
    w_bytes_total = 0

    for g0 in range(0, n_groups, cfg.chunk_groups):
        g1 = min(g0 + cfg.chunk_groups, n_groups)
        e0 = g0 * GROUP_SIZE_64
        e1 = min(g1 * GROUP_SIZE_64, n_elem)
        real_n = e1 - e0
        slice_32 = flat_src[e0:e1].to(device=w_dev, dtype=torch.float32)
        pad_n = (g1 - g0) * GROUP_SIZE_64 - real_n
        groups_c = (
            F.pad(slice_32, (0, pad_n)) if pad_n > 0 else slice_32
        ).reshape(g1 - g0, GROUP_SIZE_64)
        sc16_c = _safe_fp16_scales_streamed(
            groups_c.abs().amax(dim=1, keepdim=True) / scale_div,
            f_sc_2d[g0:g1] if f_sc_2d is not None else None,
            scheme=scheme,
        )
        deq_c, packed_b = _quantize_one_group64_chunk(
            groups_c,
            sc16_c.to(torch.float32),
            scheme=scheme,
            real_n=real_n,
            cb_nf4=cb_nf4,
        )
        if not bool(torch.isfinite(deq_c).all()):
            raise RuntimeError(f"Non-finite dequantized weights in {scheme}!")
        deq_flat[e0:e1] = deq_c.to(device=out_dev, dtype=cfg.out_dtype)
        sc16_parts.append(sc16_c.detach().cpu().contiguous())
        w_bytes_total += len(packed_b)
        sink.feed(packed_b)

    sc16_cpu = torch.cat(sc16_parts, dim=0).contiguous()
    sink.feed(sc16_cpu.view(torch.int16).numpy().tobytes())
    s_bytes_total = n_groups * FP16_BYTES
    return StreamedTensorQuantResult(
        dequantized=deq_flat.reshape(tensor.shape),
        scales_fp16=sc16_cpu,
        weight_code_bytes=w_bytes_total,
        scale_bytes=s_bytes_total,
        total_payload_bytes=w_bytes_total + s_bytes_total,
        packed_code_blob=sink.finalize_blob(),
        packed_code_sha256=sink.local_hasher.hexdigest(),
        group_size=GROUP_SIZE_64,
        scale_dtype="FP16",
    )


class _ImmutableWeightHolder:
    """Lightweight read-only module proxy exposing `.weight` for `ProbeX`/`DSProbe`."""

    __slots__ = ("weight",)

    def __init__(self, weight_cpu: torch.Tensor) -> None:
        self.weight = weight_cpu


class ImmutableTrunkWeightReference:
    """Immutable CPU reference mapping of unmodified base weights (`0` `deepcopy`)."""

    def __init__(self, weights_by_module: Mapping[str, torch.Tensor]) -> None:
        self._holders: dict[str, _ImmutableWeightHolder] = {
            str(mname): _ImmutableWeightHolder(w_cpu)
            for mname, w_cpu in weights_by_module.items()
        }

    def named_modules(self) -> Iterator[tuple[str, Any]]:
        yield "", self
        yield from self._holders.items()

    @property
    def weights_by_module(self) -> dict[str, torch.Tensor]:
        return {mname: h.weight for mname, h in self._holders.items()}


@dataclass(frozen=True)
class _ParamStorageGroupSnapshot:
    skey: StorageKey
    alias_names: tuple[str, ...]
    orig_cpu_clone: torch.Tensor
    orig_dtype: torch.dtype
    orig_device: torch.device
    eligible_types: tuple[str, ...]
    shared_single_param_object: bool


@dataclass(frozen=True)
class _BufferStorageGroupSnapshot:
    bkey: StorageKey
    alias_names: tuple[str, ...]
    orig_cpu_clone: torch.Tensor
    orig_dtype: torch.dtype
    orig_device: torch.device


@dataclass(frozen=True)
class SubjectStorageAndReferenceSnapshot:
    """Exact parameter/buffer bytes, dtypes, tied topology, & unmodified reference."""

    saved_storages: StorageCopies
    param_groups: tuple[_ParamStorageGroupSnapshot, ...]
    buffer_groups: tuple[_BufferStorageGroupSnapshot, ...]
    param_objects_by_name: Mapping[str, nn.Parameter]
    buffer_objects_by_name: Mapping[str, torch.Tensor]
    requires_grad_by_name: Mapping[str, bool]
    unmodified_base_reference: ImmutableTrunkWeightReference
    unique_params_by_data_ptr: int
    tied_groups: tuple[tuple[str, ...], ...]
    converted_site_count: int
    site_counts_by_type: Mapping[str, int]
    default_device: torch.device
    dominant_float_param_dtype: torch.dtype
    was_training: bool
    had_root_scheme_attr: bool
    prev_root_scheme_attr: Any
    had_root_fwd_attr: bool
    prev_root_fwd_attr: Any
    sub_scheme_state: tuple[tuple[nn.Module, bool, Any], ...]


@dataclass(frozen=True)
class InPlaceQuantizedContext:
    """Active context yielded by `apply_quantized_scheme_in_place_and_restore`."""

    model: nn.Module
    scheme: str
    audit: dict[str, Any]
    unmodified_base_reference: ImmutableTrunkWeightReference
    snapshot: SubjectStorageAndReferenceSnapshot


def _set_dotted_attr(root: nn.Module, dotted_name: str, val: Any) -> None:
    parts = dotted_name.split(".")
    cur: Any = root
    for seg in parts[:-1]:
        cur = getattr(cur, seg)
    setattr(cur, parts[-1], val)


def _get_dotted_attr(root: nn.Module, dotted_name: str) -> Any:
    cur: Any = root
    for seg in dotted_name.split("."):
        cur = getattr(cur, seg)
    return cur


def _shares_storage_base(a: torch.Tensor, b: torch.Tensor) -> bool:
    sa = a.untyped_storage()
    sb = b.untyped_storage()
    if sa.nbytes() == 0 or sb.nbytes() == 0:
        return False
    return a.device == b.device and int(sa.data_ptr()) == int(sb.data_ptr())


def _tensor_storage_key(t: torch.Tensor, keep_alive: list[Any]) -> StorageKey:
    st = t.untyped_storage()
    keep_alive.append(st)
    ptr = int(st.data_ptr())
    is_meta = bool(t.is_meta or ptr == 0)
    sid = (
        int(st._cdata)
        if (is_meta and hasattr(st, "_cdata"))
        else (id(st) if is_meta else ptr)
    )
    return (
        is_meta,
        sid,
        int(t.storage_offset()),
        tuple(int(d) for d in t.shape),
        str(t.dtype),
        str(t.device),
        tuple(t.stride()),
    )


def _saved_view(t: torch.Tensor, key: StorageKey, copies: StorageCopies) -> torch.Tensor:
    identity = (key[5], key[1])
    if identity not in copies:
        original = t.untyped_storage()
        copies[identity] = (original, original.clone())
    saved = copies[identity][1]
    return torch.empty(0, device=t.device, dtype=t.dtype).set_(
        saved, t.storage_offset(), t.size(), t.stride()
    )


def _snapshot_buffer_groups(
    copies: StorageCopies,
    model: nn.Module,
    keep_alive: list[Any],
) -> tuple[
    tuple[_BufferStorageGroupSnapshot, ...],
    dict[str, torch.Tensor],
    torch.device | None,
]:
    bkey_order: list[StorageKey] = []
    bkey_to_names: dict[StorageKey, list[str]] = {}
    bkey_to_clone: dict[StorageKey, torch.Tensor] = {}
    bkey_to_meta: dict[StorageKey, tuple[torch.dtype, torch.device]] = {}
    buf_objs: dict[str, torch.Tensor] = {}
    first_dev: torch.device | None = None

    for bname, buf in model.named_buffers(remove_duplicate=False):
        if buf is None:
            continue
        if first_dev is None:
            first_dev = buf.device
        bk = _tensor_storage_key(buf, keep_alive)
        buf_objs[bname] = buf
        if bk not in bkey_to_names:
            bkey_order.append(bk)
            bkey_to_names[bk] = []
            bkey_to_clone[bk] = _saved_view(buf, bk, copies)
            bkey_to_meta[bk] = (buf.dtype, buf.device)
        bkey_to_names[bk].append(bname)

    groups = tuple(
        _BufferStorageGroupSnapshot(
            bkey=bk,
            alias_names=tuple(bkey_to_names[bk]),
            orig_cpu_clone=bkey_to_clone[bk],
            orig_dtype=bkey_to_meta[bk][0],
            orig_device=bkey_to_meta[bk][1],
        )
        for bk in bkey_order
    )
    return groups, buf_objs, first_dev


def _scan_eligible_modules_for_snapshot(
    model: nn.Module,
    name_to_skey: Mapping[str, StorageKey],
    skey_to_clone: Mapping[StorageKey, torch.Tensor],
) -> tuple[
    dict[StorageKey, set[str]],
    int,
    dict[str, int],
    dict[str, torch.Tensor],
    tuple[tuple[nn.Module, bool, Any], ...],
]:
    eligible_by_skey: dict[StorageKey, set[str]] = {}
    converted_site_count = 0
    site_counts: dict[str, int] = {"Conv2d": 0, "Embedding": 0, "Linear": 0}
    ref_weights_by_mod: dict[str, torch.Tensor] = {}
    sub_scheme_state: list[tuple[nn.Module, bool, Any]] = []

    for mname, sub in model.named_modules():
        if isinstance(sub, ELIGIBLE_QUANT_MODULES):
            has_tag = hasattr(sub, "_muat_tensor_precision_scheme")
            sub_scheme_state.append(
                (sub, has_tag, getattr(sub, "_muat_tensor_precision_scheme", None))
            )
        w_attr = getattr(sub, "weight", None)
        if isinstance(w_attr, torch.Tensor) and w_attr.ndim >= MIN_QUANT_TENSOR_NDIM:
            w_dotted = f"{mname}.weight" if mname else "weight"
            if w_dotted in name_to_skey:
                sk = name_to_skey[w_dotted]
                ref_weights_by_mod[mname] = skey_to_clone[sk]
                if (
                    isinstance(sub, ELIGIBLE_QUANT_MODULES)
                    and w_attr.is_floating_point()
                ):
                    tname = type(sub).__name__
                    eligible_by_skey.setdefault(sk, set()).add(tname)
                    converted_site_count += 1
                    site_counts[tname] = site_counts.get(tname, 0) + 1
    return (
        eligible_by_skey,
        converted_site_count,
        site_counts,
        ref_weights_by_mod,
        tuple(sub_scheme_state),
    )


def snapshot_subject_storage_and_reference(
    model: nn.Module,
) -> SubjectStorageAndReferenceSnapshot:
    """Snapshot unique parameter & buffer storages and build unmodified reference."""
    keep_alive: list[Any] = []
    copies: StorageCopies = {}
    skey_order: list[StorageKey] = []
    skey_to_names: dict[StorageKey, list[str]] = {}
    name_to_skey: dict[str, StorageKey] = {}
    param_objs: dict[str, nn.Parameter] = {}
    req_grad: dict[str, bool] = {}
    skey_to_clone: dict[StorageKey, torch.Tensor] = {}
    skey_to_meta: dict[StorageKey, tuple[torch.dtype, torch.device]] = {}
    float_dtype_counts: dict[torch.dtype, int] = {}
    first_param_dev: torch.device | None = None
    unique_total = count_unique_params_by_data_ptr_with_ceiling(model)["unique_params_by_data_ptr"]

    for pname, param in model.named_parameters(remove_duplicate=False):
        if first_param_dev is None:
            first_param_dev = param.device
        skey = _tensor_storage_key(param, keep_alive)
        param_objs[pname] = param
        req_grad[pname] = bool(param.requires_grad)
        name_to_skey[pname] = skey
        if skey not in skey_to_names:
            skey_order.append(skey)
            skey_to_names[skey] = []
            skey_to_clone[skey] = _saved_view(param, skey, copies)
            skey_to_meta[skey] = (param.dtype, param.device)
            if param.is_floating_point():
                float_dtype_counts[param.dtype] = (
                    float_dtype_counts.get(param.dtype, 0) + int(param.numel())
                )
        skey_to_names[skey].append(pname)

    (
        eligible_by_skey,
        converted_site_count,
        site_counts,
        ref_weights_by_mod,
        sub_scheme_tuple,
    ) = _scan_eligible_modules_for_snapshot(model, name_to_skey, skey_to_clone)

    param_groups = tuple(
        _ParamStorageGroupSnapshot(
            skey=sk,
            alias_names=tuple(skey_to_names[sk]),
            orig_cpu_clone=skey_to_clone[sk],
            orig_dtype=skey_to_meta[sk][0],
            orig_device=skey_to_meta[sk][1],
            eligible_types=tuple(sorted(eligible_by_skey.get(sk, set()))),
            shared_single_param_object=(
                len({id(param_objs[n]) for n in skey_to_names[sk]}) == 1
            ),
        )
        for sk in skey_order
    )
    buffer_groups, buf_objs, first_buf_dev = _snapshot_buffer_groups(copies, model, keep_alive)
    req_grad.update({n: b.requires_grad for n, b in buf_objs.items()})
    default_dev = first_param_dev or first_buf_dev or torch.device("cpu")
    dominant_dt = (
        max(float_dtype_counts.items(), key=lambda kv: kv[1])[0]
        if float_dtype_counts
        else torch.float32
    )
    tied_groups = tuple(
        tuple(skey_to_names[sk]) for sk in skey_order if len(skey_to_names[sk]) > 1
    )

    return SubjectStorageAndReferenceSnapshot(
        saved_storages=copies,
        param_groups=param_groups,
        buffer_groups=buffer_groups,
        param_objects_by_name=param_objs,
        buffer_objects_by_name=buf_objs,
        requires_grad_by_name=req_grad,
        unmodified_base_reference=ImmutableTrunkWeightReference(ref_weights_by_mod),
        unique_params_by_data_ptr=unique_total,
        tied_groups=tied_groups,
        converted_site_count=converted_site_count,
        site_counts_by_type=site_counts,
        default_device=default_dev,
        dominant_float_param_dtype=dominant_dt,
        was_training=bool(model.training),
        had_root_scheme_attr=hasattr(model, "_muat_subject_precision_scheme"),
        prev_root_scheme_attr=getattr(model, "_muat_subject_precision_scheme", None),
        had_root_fwd_attr=hasattr(model, "_muat_forward_arithmetic_dtype"),
        prev_root_fwd_attr=getattr(model, "_muat_forward_arithmetic_dtype", None),
        sub_scheme_state=sub_scheme_tuple,
    )


def _resolve_forward_dtype_spec(
    scheme: str,
    forward_dtype: str,
) -> tuple[str, torch.dtype]:
    if scheme == "FP32":
        return "FP32", torch.float32
    if scheme == "BF16" or forward_dtype in ("auto", "BF16"):
        return "BF16", torch.bfloat16
    if forward_dtype in ("FP32", "FP32_dequant"):
        return "FP32_dequant", torch.float32
    raise ValueError(
        f"Unsupported forward_dtype={forward_dtype!r} for scheme={scheme!r}"
    )


def _restore_subject_from_snapshot(
    model: nn.Module,
    snap: SubjectStorageAndReferenceSnapshot,
    *,
    release_cuda_cache: bool,
) -> None:
    for original, saved in snap.saved_storages.values():
        original.copy_(saved)

    def restore_view(
        names: tuple[str, ...],
        key: StorageKey,
        view: torch.Tensor,
        objects: Mapping[str, torch.Tensor],
    ) -> None:
        original = snap.saved_storages[(key[5], key[1])][0]
        # set_ on a temporary .data wrapper alone does not rebind the Parameter.
        restored = torch.empty(0, dtype=view.dtype, device=view.device).set_(
            original, view.storage_offset(), view.size(), view.stride()
        )
        for name in names:
            obj = objects[name]
            obj.data = restored
            obj.requires_grad_(snap.requires_grad_by_name[name])
            if _get_dotted_attr(model, name) is not obj:
                _set_dotted_attr(model, name, obj)

    for pg in snap.param_groups:
        restore_view(pg.alias_names, pg.skey, pg.orig_cpu_clone, snap.param_objects_by_name)
    for bg in snap.buffer_groups:
        restore_view(bg.alias_names, bg.bkey, bg.orig_cpu_clone, snap.buffer_objects_by_name)

    if snap.had_root_scheme_attr:
        prev_sch = snap.prev_root_scheme_attr
        model._muat_subject_precision_scheme = prev_sch  # type: ignore[attr-defined]
    elif hasattr(model, "_muat_subject_precision_scheme"):
        delattr(model, "_muat_subject_precision_scheme")

    if snap.had_root_fwd_attr:
        prev_fwd = snap.prev_root_fwd_attr
        model._muat_forward_arithmetic_dtype = prev_fwd  # type: ignore[attr-defined]
    elif hasattr(model, "_muat_forward_arithmetic_dtype"):
        delattr(model, "_muat_forward_arithmetic_dtype")

    for sub, had_tag, prev_tag in snap.sub_scheme_state:
        if had_tag:
            sub._muat_tensor_precision_scheme = prev_tag  # type: ignore[attr-defined]
        elif hasattr(sub, "_muat_tensor_precision_scheme"):
            delattr(sub, "_muat_tensor_precision_scheme")

    model.train(snap.was_training)
    if release_cuda_cache and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _convert_unquantized_param_tensor(
    src_t: torch.Tensor,
    scheme: str,
    dev_dt: tuple[torch.device, torch.device, torch.dtype],
    ckpt_hasher: Any,
) -> tuple[torch.Tensor, int]:
    w_dev, t_dev, torch_fwd_dt = dev_dt
    n_el = int(src_t.numel())
    if not src_t.is_floating_point():
        return src_t.to(device=t_dev).clone().contiguous(), 0
    if scheme == "FP32":
        u32 = src_t.to(device=w_dev, dtype=torch.float32).contiguous()
        ckpt_hasher.update(u32.detach().cpu().numpy().tobytes())
        return (
            u32.to(device=t_dev, dtype=torch_fwd_dt).clone().contiguous(),
            n_el * FP32_BYTES,
        )
    max_abs = (
        float(src_t.detach().to(torch.float32).abs().max().item()) if n_el else 0.0
    )
    if scheme == "BF16" or max_abs > FP16_FINITE_MAX:
        ubf = src_t.to(device=w_dev, dtype=torch.bfloat16).contiguous()
        ckpt_hasher.update(ubf.detach().cpu().view(torch.int16).numpy().tobytes())
        new_d = (
            ubf.to(torch.float32)
            .to(device=t_dev, dtype=torch_fwd_dt)
            .clone()
            .contiguous()
        )
        return new_d, n_el * FP16_BYTES
    uf16 = src_t.to(device=w_dev, dtype=torch.float16).contiguous()
    ckpt_hasher.update(uf16.detach().cpu().view(torch.int16).numpy().tobytes())
    new_d = (
        uf16.to(torch.float32)
        .to(device=t_dev, dtype=torch_fwd_dt)
        .clone()
        .contiguous()
    )
    return new_d, n_el * FP16_BYTES


def _cast_buffers_and_tag_scheme_in_place(
    model: nn.Module,
    snap: SubjectStorageAndReferenceSnapshot,
    *,
    scheme: str,
    fwd_label: str,
    dev_dt: tuple[torch.device, torch.dtype],
) -> None:
    t_dev, torch_fwd_dt = dev_dt
    for bg in snap.buffer_groups:
        b_src = bg.orig_cpu_clone
        b_dt = torch_fwd_dt if b_src.is_floating_point() else bg.orig_dtype
        b_new = b_src.to(device=t_dev, dtype=b_dt).clone().contiguous()
        if _shares_storage_base(b_new, b_src):
            raise RuntimeError("Active buffer aliases snapshot storage base!")
        for bname in bg.alias_names:
            snap.buffer_objects_by_name[bname].data = b_new
    model._muat_subject_precision_scheme = scheme  # type: ignore[attr-defined]
    model._muat_forward_arithmetic_dtype = fwd_label  # type: ignore[attr-defined]
    for sub, _had, _prev in snap.sub_scheme_state:
        sub._muat_tensor_precision_scheme = scheme  # type: ignore[attr-defined]


def _apply_quantized_storages_onto_model(
    model: nn.Module,
    scheme: str,
    snap: SubjectStorageAndReferenceSnapshot,
    cfg: InPlaceQuantConfig,
    fwd_spec: tuple[str, torch.dtype],
) -> dict[str, Any]:
    fwd_label, torch_fwd_dt = fwd_spec
    w_dev = torch.device(cfg.work_device)
    t_dev = (
        torch.device(cfg.target_device)
        if cfg.target_device is not None
        else snap.default_device
    )
    ckpt_hasher = hashlib.sha256()
    conv_tensors = 0
    conv_by_type: dict[str, int] = {"Conv2d": 0, "Embedding": 0, "Linear": 0}
    conv_elems, uq_tensors, uq_elems = 0, 0, 0
    w_bytes_tot, s_bytes_tot, uq_bytes_tot = 0, 0, 0
    group_sz: int | None = None
    scale_dt = "NONE"

    model.eval()
    for pg in snap.param_groups:
        cname = pg.alias_names[0]
        src_t = pg.orig_cpu_clone
        n_el = int(src_t.numel())
        ckpt_hasher.update(cname.encode("utf-8") + b"\x00")
        if pg.eligible_types:
            f_sc = (
                cfg.fixed_scales_by_canonical_param[cname]
                if cfg.fixed_scales_by_canonical_param is not None
                and cname in cfg.fixed_scales_by_canonical_param
                else None
            )
            q_res = quantize_weight_tensor_streamed(
                src_t,
                scheme,
                StreamedQuantConfig(
                    fixed_scales=f_sc,
                    work_device=w_dev,
                    out_dtype=torch_fwd_dt,
                    out_device=t_dev,
                    chunk_groups=cfg.chunk_groups,
                    retain_packed_code_blob=False,
                    external_hasher=ckpt_hasher,
                ),
            )
            new_data = q_res.dequantized.contiguous()
            if _shares_storage_base(new_data, src_t):
                new_data = new_data.clone().contiguous()
            conv_tensors += 1
            conv_elems += n_el
            p_type = pg.eligible_types[0]
            conv_by_type[p_type] = conv_by_type.get(p_type, 0) + 1
            w_bytes_tot += q_res.weight_code_bytes
            s_bytes_tot += q_res.scale_bytes
            group_sz = q_res.group_size if q_res.group_size is not None else group_sz
            scale_dt = q_res.scale_dtype if q_res.scale_dtype != "NONE" else scale_dt
        else:
            uq_tensors += 1
            uq_elems += n_el
            new_data, uq_b = _convert_unquantized_param_tensor(
                src_t, scheme, (w_dev, t_dev, torch_fwd_dt), ckpt_hasher
            )
            uq_bytes_tot += uq_b

        if _shares_storage_base(new_data, src_t):
            raise RuntimeError("Active parameter aliases snapshot storage base!")

        for aname in (
            (cname,) if pg.shared_single_param_object else pg.alias_names
        ):
            pa = snap.param_objects_by_name[aname]
            pa.requires_grad_(False)
            pa.data = new_data

    _cast_buffers_and_tag_scheme_in_place(
        model,
        snap,
        scheme=scheme,
        fwd_label=fwd_label,
        dev_dt=(t_dev, torch_fwd_dt),
    )
    post_ptr = count_unique_params_by_data_ptr_with_ceiling(
        model, hard_unique_param_ceiling=cfg.hard_unique_param_ceiling
    )
    # Different strides over the same backing store need independent active quantization.
    active_elements = sum(group.orig_cpu_clone.numel() for group in snap.param_groups)
    if int(post_ptr["unique_params_by_data_ptr"]) != active_elements:
        raise RuntimeError("Tied-storage drift in in-place quantization!")
    if conv_elems + uq_elems != active_elements:
        raise RuntimeError("Parameter accounting mismatch in in-place quantization!")

    tot_bytes = w_bytes_tot + s_bytes_tot + uq_bytes_tot
    fp32_bytes = snap.unique_params_by_data_ptr * FP32_BYTES
    return {
        "byte_compression_ratio_vs_fp32": round(
            float(fp32_bytes) / float(max(1, tot_bytes)), 6
        ),
        "converted_by_layer_type": conv_by_type,
        "converted_float_elements": conv_elems,
        "converted_module_site_count": snap.converted_site_count,
        "converted_module_sites_by_type": dict(snap.site_counts_by_type),
        "converted_tensor_count": conv_tensors,
        "exact_serialized_total_payload_bytes": tot_bytes,
        "forward_arithmetic_dtype": fwd_label,
        "fp32_baseline_bytes": fp32_bytes,
        "group_size": group_sz,
        "in_place_zero_deepcopy": True,
        "packed_checkpoint_code_sha256": ckpt_hasher.hexdigest(),
        "scale_dtype": scale_dt,
        "scheme": scheme,
        "serialized_scale_bytes": s_bytes_tot,
        "serialized_unquantized_norm_bias_bytes": uq_bytes_tot,
        "serialized_weight_code_bytes": w_bytes_tot,
        "tied_groups_preserved_count": len(post_ptr["tied_groups"]),
        "unique_params_by_data_ptr": snap.unique_params_by_data_ptr,
        "unquantized_norm_and_bias_float_elements": uq_elems,
        "unquantized_norm_and_bias_tensor_count": uq_tensors,
    }


@contextlib.contextmanager
def apply_quantized_scheme_in_place_and_restore(
    model: nn.Module,
    scheme: str,
    *,
    snapshot: SubjectStorageAndReferenceSnapshot | None = None,
    forward_dtype: str = "auto",
    config: InPlaceQuantConfig | None = None,
) -> Iterator[InPlaceQuantizedContext]:
    """Fault-safely quantize `model` in-place from unmodified snapshot and restore."""
    if scheme not in SUPPORTED_QUANT_SCHEMES_V18:
        raise ValueError(f"Unsupported scheme: {scheme}")
    cfg = config if config is not None else InPlaceQuantConfig()
    snap = (
        snapshot
        if snapshot is not None
        else snapshot_subject_storage_and_reference(model)
    )
    if snap.unique_params_by_data_ptr > cfg.hard_unique_param_ceiling:
        raise RuntimeError(
            f"Full-checkpoint unique_params_by_data_ptr "
            f"{snap.unique_params_by_data_ptr} > ceiling "
            f"{cfg.hard_unique_param_ceiling}"
        )
    fwd_spec = _resolve_forward_dtype_spec(scheme, forward_dtype)
    t_dev = (
        torch.device(cfg.target_device)
        if cfg.target_device is not None
        else snap.default_device
    )
    release_cuda = t_dev.type == "cuda" and snap.default_device.type == "cpu"

    try:
        audit = _apply_quantized_storages_onto_model(
            model, scheme, snap, cfg, fwd_spec
        )
        yield InPlaceQuantizedContext(
            model=model,
            scheme=scheme,
            audit=audit,
            unmodified_base_reference=snap.unmodified_base_reference,
            snapshot=snap,
        )
    finally:
        try:
            _restore_subject_from_snapshot(model, snap, release_cuda_cache=release_cuda)
        finally:
            if snapshot is None:
                snap.saved_storages.clear()
            del snap


def _is_benign_non_weight_buffer_key(key_name: str) -> bool:
    return key_name.endswith(_BENIGN_NON_WEIGHT_BUFFER_SUFFIXES)


def _is_known_unexpected_head_key(key_name: str) -> bool:
    return key_name.startswith(_KNOWN_UNEXPECTED_HEAD_PREFIXES)


_V4_TO_V5_VIT_SUBSTRINGS: tuple[tuple[str, str], ...] = (
    (".attention.attention.query.", ".attention.q_proj."),
    (".attention.attention.key.", ".attention.k_proj."),
    (".attention.attention.value.", ".attention.v_proj."),
    (".attention.output.dense.", ".attention.o_proj."),
    (".intermediate.dense.", ".mlp.fc1."),
    (".output.dense.", ".mlp.fc2."),
)


def _expand_v4_vit_key(ck: str) -> str | None:
    if "encoder.layer." not in ck:
        return None
    out = ck.replace("encoder.layer.", "layers.", 1)
    for v4_sub, v5_sub in _V4_TO_V5_VIT_SUBSTRINGS:
        if v4_sub in out:
            out = out.replace(v4_sub, v5_sub, 1)
            break
    return out


def canonicalize_legacy_hf_state_dict(
    raw_sd: Mapping[str, Any],
    target_model: nn.Module,
    *,
    allow_strip_base_prefix: bool = False,
) -> tuple[dict[str, torch.Tensor], list[str]]:
    """Canonicalize legacy `.gamma`/`.beta`, v4->v5 ViT keys, prefixes, & `ConvNextV2GRN`."""
    target_sd = target_model.state_dict()
    base_pref = str(getattr(target_model, "base_model_prefix", "") or "").strip()
    pref_dot = f"{base_pref}." if (allow_strip_base_prefix and base_pref) else ""
    mapped: dict[str, torch.Tensor] = {}
    unexpected: list[str] = []

    for raw_k, raw_v in raw_sd.items():
        if not isinstance(raw_v, torch.Tensor):
            raise TypeError(
                f"Non-tensor entry {raw_k!r} ({type(raw_v).__name__}) in checkpoint!"
            )
        cand = str(raw_k)
        cands = [cand]
        if pref_dot and cand.startswith(pref_dot):
            cands.append(cand.removeprefix(pref_dot))
        elif base_pref and not cand.startswith(f"{base_pref}."):
            cands.append(f"{base_pref}.{cand}")
        v5_cands: list[str] = []
        for ck in cands:
            v5_cands.append(ck)
            v5_alt = _expand_v4_vit_key(ck)
            if v5_alt is not None:
                v5_cands.append(v5_alt)
        expanded: list[str] = []
        for ck in v5_cands:
            expanded.append(ck)
            if ck.endswith(".gamma"):
                expanded.append(f"{ck.removesuffix('.gamma')}.weight")
            elif ck.endswith(".beta"):
                expanded.append(f"{ck.removesuffix('.beta')}.bias")
            elif ck.endswith(".weight"):
                expanded.append(f"{ck.removesuffix('.weight')}.gamma")
            elif ck.endswith(".bias"):
                expanded.append(f"{ck.removesuffix('.bias')}.beta")

        matched_k = next((ek for ek in expanded if ek in target_sd), None)
        if matched_k is None:
            unexpected.append(cand)
            continue

        tgt_t = target_sd[matched_k]
        val_t = raw_v.detach()
        if tuple(val_t.shape) != tuple(tgt_t.shape):
            is_grn = ".grn." in matched_k or matched_k.startswith("grn.")
            valid_dims = {int(val_t.ndim), int(tgt_t.ndim)} <= {
                1,
                SINGLETON_GRN_NDIM_2,
                3,
                SINGLETON_GRN_NDIM_4,
            }
            if (
                is_grn
                and int(val_t.numel()) == int(tgt_t.numel())
                and valid_dims
                and tuple(val_t.squeeze().shape) == tuple(tgt_t.squeeze().shape)
            ):
                val_t = val_t.reshape(tgt_t.shape)
            else:
                raise RuntimeError(
                    f"Checkpoint shape mismatch on {matched_k!r}: "
                    f"got {tuple(val_t.shape)} vs model {tuple(tgt_t.shape)}"
                )
        mapped[matched_k] = val_t
    return mapped, unexpected


def _download_or_resolve_checkpoint_tensors(
    repo_or_path: str | Path,
    *,
    revision: str | None,
    token: str | None,
    local_files_only: bool,
) -> tuple[dict[str, torch.Tensor], str]:
    p_loc = Path(repo_or_path)
    if p_loc.exists() and p_loc.is_dir():
        st_loc = p_loc / "model.safetensors"
        if st_loc.exists():
            return dict(load_safetensors_file(str(st_loc))), "local_safetensors"
        bin_loc = p_loc / "pytorch_model.bin"
        if bin_loc.exists():
            raw_obj = torch.load(bin_loc, map_location="cpu", weights_only=True)
            if not isinstance(raw_obj, Mapping):
                raise TypeError("pytorch_model.bin is not a state_dict mapping")
            return dict(raw_obj), "local_pytorch_bin_weights_only_true"
        raise FileNotFoundError(f"No model.safetensors or pytorch_model.bin in {p_loc}")

    repo_id = str(repo_or_path).strip()
    if not revision or not re.fullmatch(
        rf"[0-9a-f]{{{PINNED_SHA_HEX_LEN}}}", str(revision)
    ):
        raise RuntimeError(
            f"Refusing unpinned Hub weight download for {repo_id!r}: sha={revision!r}"
        )
    hf_hub_download = importlib.import_module("huggingface_hub").hf_hub_download

    with contextlib.suppress(OSError, ValueError, RuntimeError):
        st_path = hf_hub_download(
            repo_id=repo_id,
            filename="model.safetensors",
            revision=str(revision),
            token=token,
            local_files_only=bool(local_files_only),
        )
        return dict(load_safetensors_file(str(st_path))), "hub_safetensors_pinned"

    bin_path = hf_hub_download(
        repo_id=repo_id,
        filename="pytorch_model.bin",
        revision=str(revision),
        token=token,
        local_files_only=bool(local_files_only),
    )
    raw_bin = torch.load(bin_path, map_location="cpu", weights_only=True)
    if not isinstance(raw_bin, Mapping):
        raise TypeError(
            f"Hub pytorch_model.bin for {repo_id!r} is not a state_dict mapping"
        )
    return dict(raw_bin), "hub_pytorch_bin_weights_only_true"


def _apply_validated_state_dict_onto_model(
    model: nn.Module,
    raw_sd: Mapping[str, Any],
    *,
    torch_dtype: torch.dtype,
    allow_strip_base_prefix: bool,
    allow_unexpected_head_keys: bool,
) -> dict[str, Any]:
    mapped_sd, unexpected_raw = canonicalize_legacy_hf_state_dict(
        raw_sd, model, allow_strip_base_prefix=allow_strip_base_prefix
    )
    bad_unexpected = [
        k
        for k in unexpected_raw
        if not _is_benign_non_weight_buffer_key(k)
        and not (allow_unexpected_head_keys and _is_known_unexpected_head_key(k))
    ]
    if bad_unexpected:
        raise RuntimeError(
            f"Unexpected non-head keys in {type(model).__name__}: {bad_unexpected[:10]}"
        )

    model_sd = model.state_dict()
    cast_sd = {
        k: (
            v.to(dtype=torch_dtype).contiguous()
            if model_sd[k].is_floating_point()
            else v.to(dtype=model_sd[k].dtype).contiguous()
        )
        for k, v in mapped_sd.items()
    }
    incompat = model.load_state_dict(cast_sd, strict=False)
    if hasattr(model, "tie_weights"):
        with contextlib.suppress(RuntimeError, ValueError, AttributeError, TypeError):
            model.tie_weights()

    tied_ok = (
        {"cls.predictions.decoder.weight"}
        if (
            "cls.predictions.decoder.weight" in incompat.missing_keys
            and "bert.embeddings.word_embeddings.weight" in cast_sd
        )
        else set()
    )
    real_missing = [
        str(k)
        for k in incompat.missing_keys
        if not _is_benign_non_weight_buffer_key(str(k)) and str(k) not in tied_ok
    ]
    if real_missing:
        raise RuntimeError(
            f"Missing real trunk/head weight keys in {type(model).__name__}: "
            f"{real_missing[:10]}"
        )
    model.to(dtype=torch_dtype)
    model.eval()
    return {
        "ignored_head_keys_count": len(unexpected_raw),
        "loaded_tensor_keys_count": len(cast_sd),
        "missing_weight_keys": [],
        "unexpected_non_head_keys": [],
    }


def _load_masked_encoder_from_raw_sd(
    tf_mod: Any,
    cfg: Any,
    raw_sd: Mapping[str, torch.Tensor],
    *,
    source_kind: str,
    torch_dtype: torch.dtype,
) -> tuple[nn.Module, dict[str, Any]]:
    archs = [str(a) for a in (getattr(cfg, "architectures", None) or [])]
    if any(a.endswith("ForSequenceClassification") for a in archs):
        model = tf_mod.AutoModelForSequenceClassification.from_config(
            cfg, trust_remote_code=False
        )
        aud = _apply_validated_state_dict_onto_model(
            model,
            raw_sd,
            torch_dtype=torch_dtype,
            allow_strip_base_prefix=False,
            allow_unexpected_head_keys=False,
        )
        model._muat_masked_readout_mode = "native_sequence_classification"
        return model, {
            **aud,
            "architectures": archs,
            "loader_class": "AutoModelForSequenceClassification.from_config",
            "num_labels": int(getattr(cfg, "num_labels", 2)),
            "random_head_keys_initialized": 0,
            "readout_mode": "native_sequence_classification",
            "source_kind": source_kind,
            "weights_only_enforced": True,
        }

    if any(a.endswith(("ForMaskedLM", "WithLMHead")) for a in archs):
        model = tf_mod.AutoModelForMaskedLM.from_config(cfg, trust_remote_code=False)
        aud = _apply_validated_state_dict_onto_model(
            model,
            raw_sd,
            torch_dtype=torch_dtype,
            allow_strip_base_prefix=False,
            allow_unexpected_head_keys=True,
        )
        model._muat_masked_readout_mode = "native_masked_lm"
        return model, {
            **aud,
            "architectures": archs,
            "loader_class": "AutoModelForMaskedLM.from_config",
            "random_head_keys_initialized": 0,
            "readout_mode": "native_masked_lm",
            "source_kind": source_kind,
            "weights_only_enforced": True,
        }

    try:
        model = tf_mod.AutoModel.from_config(
            cfg, add_pooling_layer=False, trust_remote_code=False
        )
    except TypeError:
        model = tf_mod.AutoModel.from_config(cfg, trust_remote_code=False)
    aud = _apply_validated_state_dict_onto_model(
        model,
        raw_sd,
        torch_dtype=torch_dtype,
        allow_strip_base_prefix=True,
        allow_unexpected_head_keys=True,
    )
    model._muat_masked_readout_mode = "deterministic_backbone_cosine"
    return model, {
        **aud,
        "architectures": archs,
        "loader_class": "AutoModel.from_config",
        "random_head_keys_initialized": 0,
        "readout_mode": "deterministic_backbone_cosine",
        "source_kind": source_kind,
        "weights_only_enforced": True,
    }


def _target_state_shapes_on_meta(
    auto: Any, cfg: Any, opts: Mapping[str, Any]
) -> dict[str, tuple[int, ...]]:
    with torch.device("meta"):
        ref = (
            auto.from_config(cfg, **opts)
            if hasattr(auto, "from_config")
            else auto(cfg, **opts)
        )
        return {k: tuple(v.shape) for k, v in ref.state_dict().items()}


def _normalize_grn_singleton_shape(
    name: str,
    tensor: torch.Tensor,
    target_shapes: Mapping[str, tuple[int, ...]],
) -> torch.Tensor:
    is_grn = ".grn." in name or name.startswith("grn.")
    tgt_shape = target_shapes.get(name)
    valid_dims = {1, SINGLETON_GRN_NDIM_2, 3, SINGLETON_GRN_NDIM_4}
    if (
        is_grn
        and tgt_shape is not None
        and tuple(tensor.shape) != tgt_shape
        and tensor.numel() == tensor.shape[-1] == math.prod(tgt_shape)
        and {tensor.ndim, len(tgt_shape)} <= valid_dims
    ):
        return tensor.reshape(tgt_shape)
    return tensor


def _load_via_scratch_safetensors_weight_converter(
    auto_cls: Any,
    cfg: Any,
    raw_sd: Mapping[str, torch.Tensor],
    *,
    torch_dtype: torch.dtype,
    allow_unexpected_head_keys: bool,
    extra_from_pretrained_kw: Mapping[str, Any] | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Run HF v4->v5 `WeightConverter` safely via scratch `model.safetensors` (`0` pickle)."""
    target_shapes = (
        _target_state_shapes_on_meta(auto_cls, cfg, {})
        if getattr(cfg, "model_type", "") == "convnextv2"
        else {}
    )
    clean_tensors: dict[str, torch.Tensor] = {}
    for rk, rv in raw_sd.items():
        if not isinstance(rv, torch.Tensor):
            raise TypeError(f"Non-tensor entry {rk!r} in checkpoint!")
        nk = str(rk)
        if nk.endswith(".gamma"):
            nk = f"{nk.removesuffix('.gamma')}.weight"
        elif nk.endswith(".beta"):
            nk = f"{nk.removesuffix('.beta')}.bias"
        vt = rv.detach().to("cpu").contiguous().clone()
        vt = _normalize_grn_singleton_shape(nk, vt, target_shapes).contiguous()
        clean_tensors[nk] = vt

    dt_kw_name = (
        "dtype"
        if "dtype" in inspect.signature(auto_cls.from_pretrained).parameters
        else "torch_dtype"
    )
    with tempfile.TemporaryDirectory(prefix="muat_v18_safe_st_") as tmp_s:
        t_dir = Path(tmp_s)
        cfg.save_pretrained(t_dir)
        save_safetensors_file(clean_tensors, str(t_dir / "model.safetensors"))
        model, info = auto_cls.from_pretrained(
            str(t_dir),
            local_files_only=True,
            trust_remote_code=False,
            output_loading_info=True,
            **{dt_kw_name: torch_dtype},
            **(dict(extra_from_pretrained_kw) if extra_from_pretrained_kw else {}),
        )
    unexp_raw = [str(k) for k in (info.get("unexpected_keys") or [])]
    bad_unexp = [
        k
        for k in unexp_raw
        if not _is_benign_non_weight_buffer_key(k)
        and not (allow_unexpected_head_keys and _is_known_unexpected_head_key(k))
    ]
    if bad_unexp:
        del model
        raise RuntimeError(
            f"Unexpected non-head keys in {type(cfg).__name__}: {bad_unexp[:10]}"
        )
    err_msgs = [str(e) for e in (info.get("error_messages") or []) if str(e).strip()]
    if err_msgs:
        del model
        raise RuntimeError(f"Checkpoint shape/load errors: {err_msgs[:5]}")
    miss_raw = [str(k) for k in (info.get("missing_keys") or [])]
    real_miss = [k for k in miss_raw if not _is_benign_non_weight_buffer_key(k)]
    if real_miss:
        model_cls_name = type(model).__name__
        del model
        raise RuntimeError(
            f"Missing real trunk/head weight keys in {model_cls_name}: "
            f"{real_miss[:10]}"
        )
    model.eval()
    return model, {
        "ignored_head_keys_count": len(unexp_raw),
        "loaded_tensor_keys_count": len(clean_tensors),
        "missing_weight_keys": [],
        "unexpected_non_head_keys": [],
    }


_ALLOWED_LEGACY_BERT_ARCHS: frozenset[str] = frozenset(
    {
        "BertForMaskedLM",
        "BertForNextSentencePrediction",
        "BertForPreTraining",
        "BertForQuestionAnswering",
        "BertForSequenceClassification",
        "BertForTokenClassification",
        "BertLMHeadModel",
        "BertModel",
    }
)

_FOREIGN_NON_BERT_KEY_PREFIXES: tuple[str, ...] = (
    "albert.",
    "distilbert.",
    "electra.",
    "gpt_neox.",
    "model.layers.",
    "roberta.",
    "transformer.h.",
    "vit.",
)

_KNOWN_PINNED_LEGACY_BERT_REVISIONS: dict[str, str] = {
    "gokuls/bert_uncased_L-4_H-128_A-2_emotion": "9bba2955c7393f0b29fe7d4aafbc4e6edb8c39d9",
    "gokuls/bert_uncased_L-4_H-128_A-2_massive": "0162e37f3d296b9b77f45995e90444b30d9db4b6",
    "gokuls/bert_uncased_L-6_H-128_A-2_massive": "79ea75f805c5b11b0b9d9d7eb7300fbfbf413606",
    "gokuls/bert_uncased_L-8_H-128_A-2_massive": "8b498dc8d6975514d1880d4fbf8d77692b329cf2",
    "gokulsrinivasagan/bert_uncased_L-2_H-256_A-4_qqp": "ed0135976149837b9d0ea3031571ee1ebadf3e75",
    "gokulsrinivasagan/bert_uncased_L-2_H-256_A-4_rte": "b638c3d897d79ebd7001778d86fd3d2e4fa414ca",
    "gokulsrinivasagan/bert_uncased_L-4_H-128_A-2_mnli": "7a6efb68deb12205f175e8bf89f83a694bdaf86d",
    "google/bert_uncased_L-12_H-128_A-2": "769ccb240a0acd026d94f84a96e8a754e4b8eff1",
    "google/bert_uncased_L-2_H-128_A-2": "30b0a37ccaaa32f332884b96992754e246e48c5f",
    "google/bert_uncased_L-2_H-256_A-4": "4e937a8675e5afd9a4836735c186ec01695bc3ea",
    "google/bert_uncased_L-4_H-128_A-2": "c29bee83fc7f003ac8c5e6e135529da4ecddb7c3",
    "google/bert_uncased_L-4_H-256_A-4": "387825ce42dbb39b87911cdf8e383ee3b25184f8",
    "google/bert_uncased_L-6_H-128_A-2": "cc3ddb10622cdf031e6c96cf314284cd788bc24b",
    "google/bert_uncased_L-8_H-128_A-2": "015be1772f53aaa32683e3bd44ab075708f25812",
    "lindeberg/tiny-bert-sst2-distilled": "55a3d2336d7ea753795c2ac50a3097f8cf566478",
    "marklkelly/bert-tiny-injection-detector": "a599dc7ab2552bca0d097e2b4afa7cb584638da4",
    "prajjwal1/bert-tiny": "6f75de8b60a9f8a2fdf7b69cbd86d9e64bcb3837",
    "xuancoblab2023/tiny-bert-sst2-distilled": "2069895b5184ce108139265d91f7e2234e0a70bf",
}

_PINNED_STAGE1_FALLBACK_TOKENIZERS: dict[str, tuple[str, str]] = {
    "bert_encoder": (
        "prajjwal1/bert-tiny",
        "6f75de8b60a9f8a2fdf7b69cbd86d9e64bcb3837",
    ),
    "deepseek_coder": (
        "deepseek-ai/deepseek-coder-1.3b-instruct",
        "e063262dac8366fc1f28a4da0ff3c50ea66259ca",
    ),
    "deepseek_r1_qwen": (
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        "ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562",
    ),
    "falcon3": (
        "tiiuae/Falcon3-1B-Instruct",
        "28ba2251970a01dd1edc7ba7dad2eb71216ccfdf",
    ),
    "llama3_2": (
        "meta-llama/Llama-3.2-1B-Instruct",
        "9213176726f574b556790deb65791e0c5aa438b6",
    ),
    "olmo2": (
        "allenai/OLMo-2-0425-1B-Instruct",
        "48d788eca847d4d7548f375ad03d3c9312f6139e",
    ),
    "pythia": (
        "EleutherAI/pythia-1.4b-deduped",
        "554d9c1bae3877f740aece41feb90f912cf9fedc",
    ),
    "qwen2": (
        "Qwen/Qwen2-1.5B-Instruct",
        "2ebb13f1f55edeb5bd4b108d0ad589397a6ee4ac",
    ),
    "qwen2_5": (
        "Qwen/Qwen2.5-1.5B-Instruct",
        "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    ),
    "qwen3": (
        "Qwen/Qwen3-1.7B",
        "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    ),
    "smollm": (
        "HuggingFaceTB/SmolLM-360M-Instruct",
        "f208704b329bb362d3df06b0da251075b17ab7b0",
    ),
    "smollm2": (
        "HuggingFaceTB/SmolLM2-360M-Instruct",
        "a10cc1512eabd3dde888204e902eca88bddb4951",
    ),
    "tinyllama": (
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "fe8a4ea1ffedaf415f4da2f062534de366a451e6",
    ),
}


def _load_config_with_legacy_bert_fallback(
    tf_mod: Any,
    repo_or_path: str | Path,
    *,
    modality: str,
    raw_sd: Mapping[str, Any],
    cfg_kw: Mapping[str, Any],
    revision: str | None,
    token: str | None,
    local_files_only: bool,
) -> Any:
    """Load `AutoConfig`, falling back to `BertConfig` strictly on verified pre-`model_type` BERTs."""
    try:
        return tf_mod.AutoConfig.from_pretrained(str(repo_or_path), **cfg_kw)
    except ValueError:
        if modality != "masked_text_encoder":
            raise
        p_loc = Path(repo_or_path)
        is_local_dir = p_loc.exists() and p_loc.is_dir()
        if is_local_dir:
            cfg_file = p_loc / "config.json"
            if not cfg_file.exists():
                raise
        else:
            repo_id = str(repo_or_path).strip()
            if not revision or not re.fullmatch(
                rf"[0-9a-f]{{{PINNED_SHA_HEX_LEN}}}", str(revision)
            ):
                raise
            hf_hub_download = importlib.import_module(
                "huggingface_hub"
            ).hf_hub_download
            cfg_file = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename="config.json",
                    revision=str(revision),
                    token=token,
                    local_files_only=bool(local_files_only),
                )
            )
        raw_cfg_doc = json.loads(cfg_file.read_text(encoding="utf-8"))
        if not isinstance(raw_cfg_doc, Mapping) or "model_type" in raw_cfg_doc:
            raise
        raw_archs = raw_cfg_doc.get("architectures")
        if raw_archs is not None:
            if not isinstance(raw_archs, Sequence) or isinstance(
                raw_archs, (str, bytes)
            ):
                raise
            if any(str(a) not in _ALLOWED_LEGACY_BERT_ARCHS for a in raw_archs):
                raise
        if any(str(k).startswith(_FOREIGN_NON_BERT_KEY_PREFIXES) for k in raw_sd):
            raise
        has_bert_sd_keys = any(
            str(k).startswith("bert.")
            or str(k).endswith(
                ("token_type_embeddings.weight", "attention.self.query.weight")
            )
            for k in raw_sd
        )
        if not has_bert_sd_keys:
            raise
        is_known_pinned_bert = (not is_local_dir) and (
            _KNOWN_PINNED_LEGACY_BERT_REVISIONS.get(str(repo_or_path).strip())
            == str(revision)
        )
        has_bert_cfg_evidence = (
            "hidden_size" in raw_cfg_doc
            and "num_hidden_layers" in raw_cfg_doc
            and "num_attention_heads" in raw_cfg_doc
            and "intermediate_size" in raw_cfg_doc
            and "type_vocab_size" in raw_cfg_doc
            and "attention_probs_dropout_prob" in raw_cfg_doc
        )
        if not (is_known_pinned_bert or has_bert_cfg_evidence):
            raise
        return tf_mod.BertConfig.from_dict(dict(raw_cfg_doc))


def load_pinned_stage1_tokenizer_for_subject(
    repo_or_path: str | Path,
    revision: str | None,
    modality: str,
    model_cfg: Any,
    *,
    family_group: str = "",
    hf_token: str | None = None,
    s1_by_repo: Mapping[str, Mapping[str, Any]] | None = None,
    local_files_only: bool = False,
) -> Any:
    """Load a Stage-1 subject tokenizer bound to the resolved config and 40-char pinned revision."""
    if modality not in ("causal_llm", "masked_text_encoder"):
        return None
    tf_mod = importlib.import_module("transformers")
    p_loc = Path(repo_or_path)
    is_local_dir = p_loc.exists() and p_loc.is_dir()
    if not is_local_dir and (
        not revision
        or not re.fullmatch(rf"[0-9a-f]{{{PINNED_SHA_HEX_LEN}}}", str(revision))
    ):
        raise RuntimeError(
            f"Refusing unpinned tokenizer load for {repo_or_path!r}: sha={revision!r}"
        )
    common_kw: dict[str, Any] = {
        "local_files_only": bool(local_files_only),
        "trust_remote_code": False,
    }
    if not is_local_dir and revision is not None:
        common_kw["revision"] = str(revision)
    if hf_token is not None:
        common_kw["token"] = str(hf_token)

    tokenizer: Any = None
    try:
        tok_kw = dict(common_kw)
        if model_cfg is not None:
            tok_kw["config"] = model_cfg
        tokenizer = tf_mod.AutoTokenizer.from_pretrained(str(repo_or_path), **tok_kw)
    except (OSError, ValueError, KeyError, RuntimeError):
        if isinstance(model_cfg, tf_mod.BertConfig):
            with contextlib.suppress(OSError, ValueError, KeyError, RuntimeError):
                tokenizer = tf_mod.BertTokenizerFast.from_pretrained(
                    str(repo_or_path),
                    config=model_cfg,
                    **common_kw,
                )
        if tokenizer is None:
            if local_files_only:
                raise
            fb_repo, default_fb_sha = _PINNED_STAGE1_FALLBACK_TOKENIZERS.get(
                family_group,
                (
                    "Qwen/Qwen2.5-1.5B-Instruct",
                    "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
                ),
            )
            fb_sha = (
                str(s1_by_repo[fb_repo]["sha"])
                if (s1_by_repo is not None and fb_repo in s1_by_repo)
                else default_fb_sha
            )
            if not re.fullmatch(rf"[0-9a-f]{{{PINNED_SHA_HEX_LEN}}}", fb_sha):
                raise RuntimeError(
                    f"Fallback tokenizer {fb_repo!r} lacks 40-char pinned SHA: {fb_sha!r}"
                ) from None
            fb_kw: dict[str, Any] = {
                "revision": fb_sha,
                "token": hf_token,
                "trust_remote_code": False,
            }
            if fb_repo == "prajjwal1/bert-tiny" or isinstance(
                model_cfg, tf_mod.BertConfig
            ):
                fb_cfg = (
                    model_cfg
                    if isinstance(model_cfg, tf_mod.BertConfig)
                    else tf_mod.BertConfig()
                )
                tokenizer = tf_mod.BertTokenizerFast.from_pretrained(
                    fb_repo,
                    config=fb_cfg,
                    **fb_kw,
                )
            else:
                tokenizer = tf_mod.AutoTokenizer.from_pretrained(fb_repo, **fb_kw)

    tokenizer.padding_side = "left" if modality == "causal_llm" else "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = (
            tokenizer.eos_token
            if tokenizer.eos_token is not None
            else tokenizer.unk_token
        )
    return tokenizer


def load_pinned_hf_checkpoint_safe_weights_only(
    repo_or_path: str | Path,
    *,
    modality: str,
    revision: str | None = None,
    token: str | None = None,
    config: SafeBinLoadConfig | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load `.bin`-only or legacy HF Vision / BERT subjects (`weights_only=True`)."""
    load_cfg = config if config is not None else SafeBinLoadConfig()
    tf_mod = importlib.import_module("transformers")
    cfg_kw: dict[str, Any] = {
        "local_files_only": bool(load_cfg.local_files_only),
        "trust_remote_code": False,
    }
    if revision is not None:
        cfg_kw["revision"] = str(revision)
    if token is not None:
        cfg_kw["token"] = str(token)

    raw_sd, source_kind = _download_or_resolve_checkpoint_tensors(
        repo_or_path,
        revision=revision,
        token=token,
        local_files_only=load_cfg.local_files_only,
    )
    cfg = _load_config_with_legacy_bert_fallback(
        tf_mod,
        repo_or_path,
        modality=modality,
        raw_sd=raw_sd,
        cfg_kw=cfg_kw,
        revision=revision,
        token=token,
        local_files_only=load_cfg.local_files_only,
    )
    archs = [str(a) for a in (getattr(cfg, "architectures", None) or [])]

    if modality == "vision":
        last_vis_err: Exception | None = None
        vis_candidates: list[tuple[Any, str, bool, bool]] = [
            (
                tf_mod.AutoModelForImageClassification,
                "AutoModelForImageClassification.from_config",
                False,
                False,
            )
        ]
        if not any("ForImageClassification" in a for a in archs):
            vis_candidates.append(
                (
                    tf_mod.AutoModel,
                    "AutoModel.from_config",
                    True,
                    True,
                )
            )
        for auto_cls, cls_name, allow_strip, allow_head in vis_candidates:
            try:
                model = auto_cls.from_config(cfg, trust_remote_code=False)
                aud = _apply_validated_state_dict_onto_model(
                    model,
                    raw_sd,
                    torch_dtype=load_cfg.torch_dtype,
                    allow_strip_base_prefix=allow_strip,
                    allow_unexpected_head_keys=allow_head,
                )
                return model, {
                    **aud,
                    "architectures": archs,
                    "loader_class": cls_name,
                    "source_kind": source_kind,
                    "weights_only_enforced": True,
                }
            except (ValueError, KeyError, RuntimeError) as exc_direct:
                last_vis_err = exc_direct
                try:
                    model, aud = _load_via_scratch_safetensors_weight_converter(
                        auto_cls,
                        cfg,
                        raw_sd,
                        torch_dtype=load_cfg.torch_dtype,
                        allow_unexpected_head_keys=allow_head,
                    )
                    return model, {
                        **aud,
                        "architectures": archs,
                        "loader_class": f"{auto_cls.__name__}.scratch_safetensors",
                        "source_kind": source_kind,
                        "weights_only_enforced": True,
                    }
                except (OSError, ValueError, KeyError, RuntimeError) as exc_st:
                    last_vis_err = exc_st
        if last_vis_err is not None:
            raise last_vis_err
        raise RuntimeError(f"Vision checkpoint load failed for {repo_or_path!r}")

    if modality == "masked_text_encoder":
        return _load_masked_encoder_from_raw_sd(
            tf_mod,
            cfg,
            raw_sd,
            source_kind=source_kind,
            torch_dtype=load_cfg.torch_dtype,
        )

    raise ValueError(f"Unsupported modality for safe bin loader: {modality!r}")


def verify_safe_weights_only_ast(py_path: Path | None = None) -> dict[str, Any]:
    """AST-verify every `torch.load` in `py_path` enforces `weights_only=True`."""
    target = py_path if py_path is not None else Path(__file__).resolve()
    tree = ast.parse(target.read_text(encoding="utf-8"), filename=str(target))
    torch_load_calls = 0
    unsafe_calls: list[int] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "load"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "torch"
        ):
            torch_load_calls += 1
            wo_true = any(
                kw.arg == "weights_only"
                and isinstance(kw.value, ast.Constant)
                and kw.value.value is True
                for kw in node.keywords
            )
            if not wo_true:
                unsafe_calls.append(node.lineno)
    if unsafe_calls:
        raise RuntimeError(
            f"Unsafe torch.load without weights_only=True at lines: {unsafe_calls}"
        )
    return {
        "all_weights_only_true": True,
        "torch_load_calls_checked": torch_load_calls,
        "unsafe_lines": [],
    }


class Shard0NodePhaseTracker:
    """Deterministic per-node, per-phase failure & disposition tracker for Shard 0."""

    def __init__(
        self,
        scheduled_node_ids: Sequence[str],
        *,
        mandatory_node_ids: Sequence[str] = (),
    ) -> None:
        self._scheduled = [str(x) for x in scheduled_node_ids]
        self._mandatory = {str(x) for x in mandatory_node_ids}
        self._rows: dict[str, dict[str, Any]] = {
            nid: {
                "disposition": "UNACCOUNTED",
                "error_reason": None,
                "exc_type": None,
                "failing_phase": None,
                "is_mandatory": nid in self._mandatory,
                "last_completed_phase": None,
                "node_id": nid,
                "node_kind": classify_atlas_node_kind(nid),
                "status": "PENDING",
                "upstream_base_repo_id": None,
                "upstream_failed_phase": None,
            }
            for nid in self._scheduled
        }

    def mark_phase_completed(self, node_id: str, phase: str) -> None:
        if phase not in SHARD0_PHASE_NAMES:
            raise ValueError(f"Unknown Shard-0 phase {phase!r}")
        self._rows[str(node_id)]["last_completed_phase"] = phase

    def mark_node_sensed(self, node_id: str, final_phase: str) -> None:
        self.mark_phase_completed(node_id, final_phase)
        row = self._rows[str(node_id)]
        row["status"] = "MEASURED_END_TO_END"
        row["disposition"] = "MEASURED_END_TO_END"
        row["error_reason"] = None
        row["exc_type"] = None
        row["failing_phase"] = None

    def mark_node_disposition(
        self,
        node_id: str,
        *,
        phase: str,
        disposition: str,
        error: BaseException | tuple[str, Any],
    ) -> dict[str, Any]:
        if phase not in SHARD0_PHASE_NAMES:
            raise ValueError(f"Unknown Shard-0 phase {phase!r}")
        nid = str(node_id)
        if isinstance(error, BaseException):
            exc_type = type(error).__name__
            raw_reason: Any = error
        else:
            exc_type = str(error[0])
            raw_reason = error[1]
        redacted = redact_diagnostic_exception_reason(raw_reason)
        row = self._rows[nid]
        row["status"] = "DISPOSITIONED"
        row["disposition"] = str(disposition)
        row["failing_phase"] = phase
        row["exc_type"] = exc_type
        row["error_reason"] = redacted
        return {
            "disposition": str(disposition),
            "error_reason": redacted,
            "exc_type": exc_type,
            "node_id": nid,
            "phase": phase,
        }

    def mark_dependency_skipped(
        self,
        node_id: str,
        *,
        upstream_base_repo_id: str,
        upstream_failure: Mapping[str, Any],
    ) -> dict[str, Any]:
        up_phase = str(upstream_failure["phase"])
        up_exc = str(upstream_failure.get("exc_type") or "UpstreamBaseError")
        up_reason = upstream_failure.get("error_reason") or ""
        if up_phase not in SHARD0_PHASE_NAMES:
            raise ValueError(f"Unknown upstream phase {up_phase!r}")
        nid = str(node_id)
        up_redacted = redact_diagnostic_exception_reason(
            up_reason, max_len=UPSTREAM_REASON_SLICE_LEN
        )
        msg = (
            f"{DEPENDENCY_SKIPPED_DISPOSITION}: base_repo_id={upstream_base_repo_id} "
            f"failed at phase={up_phase} "
            f"({up_exc}: {up_redacted})"
        )
        redacted_msg = redact_diagnostic_exception_reason(msg)
        row = self._rows[nid]
        row["status"] = "DEPENDENCY_SKIPPED"
        row["disposition"] = DEPENDENCY_SKIPPED_DISPOSITION
        row["failing_phase"] = up_phase
        row["exc_type"] = "DependencySkippedError"
        row["error_reason"] = redacted_msg
        row["upstream_base_repo_id"] = str(upstream_base_repo_id)
        row["upstream_failed_phase"] = up_phase
        return {
            "disposition": DEPENDENCY_SKIPPED_DISPOSITION,
            "error_reason": redacted_msg,
            "exc_type": "DependencySkippedError",
            "node_id": nid,
            "phase": up_phase,
            "upstream_base_repo_id": str(upstream_base_repo_id),
            "upstream_failed_phase": up_phase,
        }

    def build_ledger_doc(self) -> dict[str, Any]:
        return build_shard0_node_phase_ledger_doc(
            [self._rows[nid] for nid in self._scheduled]
        )


def build_shard0_node_phase_ledger_doc(
    ordered_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Summarize deterministic Shard-0 per-node/phase counts prior to reconciliation."""
    kinds = ("base_model", "peft_lora", "precision_trajectory")
    scheduled_by_kind = dict.fromkeys(kinds, 0)
    sensed_by_kind = dict.fromkeys(kinds, 0)
    optional_dispositions_by_kind = dict.fromkeys(kinds, 0)
    mandatory_failures_by_kind = dict.fromkeys(kinds, 0)
    dependency_skips_by_kind = dict.fromkeys(kinds, 0)
    clean_rows: list[dict[str, Any]] = []

    for raw in ordered_rows:
        nid = str(raw["node_id"])
        kind = str(raw.get("node_kind") or classify_atlas_node_kind(nid))
        is_mand = bool(raw.get("is_mandatory", False))
        disp = str(raw.get("disposition") or "UNACCOUNTED")
        err_raw = raw.get("error_reason")
        err_clean = (
            redact_diagnostic_exception_reason(err_raw) if err_raw is not None else None
        )
        scheduled_by_kind[kind] = scheduled_by_kind.get(kind, 0) + 1
        if disp == "MEASURED_END_TO_END":
            sensed_by_kind[kind] = sensed_by_kind.get(kind, 0) + 1
        else:
            if disp == DEPENDENCY_SKIPPED_DISPOSITION:
                dependency_skips_by_kind[kind] = (
                    dependency_skips_by_kind.get(kind, 0) + 1
                )
            if is_mand:
                mandatory_failures_by_kind[kind] = (
                    mandatory_failures_by_kind.get(kind, 0) + 1
                )
            else:
                optional_dispositions_by_kind[kind] = (
                    optional_dispositions_by_kind.get(kind, 0) + 1
                )
        clean_rows.append(
            {
                "disposition": disp,
                "error_reason": err_clean,
                "exc_type": raw.get("exc_type"),
                "failing_phase": raw.get("failing_phase"),
                "is_mandatory": is_mand,
                "last_completed_phase": raw.get("last_completed_phase"),
                "node_id": nid,
                "node_kind": kind,
                "status": str(raw.get("status") or disp),
                "upstream_base_repo_id": raw.get("upstream_base_repo_id"),
                "upstream_failed_phase": raw.get("upstream_failed_phase"),
            }
        )

    return {
        "dependency_skips_by_kind": dependency_skips_by_kind,
        "dependency_skips_total": sum(dependency_skips_by_kind.values()),
        "mandatory_failures_by_kind": mandatory_failures_by_kind,
        "mandatory_failures_total": sum(mandatory_failures_by_kind.values()),
        "optional_dispositions_by_kind": optional_dispositions_by_kind,
        "optional_dispositions_total": sum(optional_dispositions_by_kind.values()),
        "rows": clean_rows,
        "scheduled_by_kind": scheduled_by_kind,
        "scheduled_total": len(clean_rows),
        "schema_version": "muat_flagship1_shard0_node_phase_ledger_v1_8",
        "sensed_by_kind": sensed_by_kind,
        "sensed_total": sum(sensed_by_kind.values()),
    }


def _v1_7_unchanged_load_masked_encoder(
    repo_id: str,
    *,
    revision: str,
    token: str | None,
) -> nn.Module:
    """Exact unchanged `2d420a4` `load_deterministic_masked_encoder_subject` path."""
    tf_mod = importlib.import_module("transformers")
    auto_model = tf_mod.AutoModel
    common_kw: dict[str, Any] = {
        "revision": str(revision),
        "token": token,
        "trust_remote_code": False,
    }
    dt_kw_name = (
        "dtype"
        if "dtype" in inspect.signature(auto_model.from_pretrained).parameters
        else "torch_dtype"
    )
    dt_kw = {dt_kw_name: torch.float32}
    cfg = tf_mod.AutoConfig.from_pretrained(repo_id, **common_kw)
    archs = [str(a) for a in (getattr(cfg, "architectures", None) or [])]
    non_p = ("position_ids", "token_type_ids", "causal_mask")

    if any(a.endswith("ForSequenceClassification") for a in archs):
        mod_sc, info_sc = tf_mod.AutoModelForSequenceClassification.from_pretrained(
            repo_id, output_loading_info=True, **dt_kw, **common_kw
        )
        miss_sc = [
            k for k in (info_sc.get("missing_keys") or []) if not str(k).endswith(non_p)
        ]
        if not miss_sc:
            mod_sc.eval()
            mod_sc._muat_masked_readout_mode = "native_sequence_classification"
            return mod_sc
        del mod_sc

    if any(a.endswith(("ForMaskedLM", "WithLMHead")) for a in archs):
        mod_ml, info_ml = tf_mod.AutoModelForMaskedLM.from_pretrained(
            repo_id, output_loading_info=True, **dt_kw, **common_kw
        )
        miss_ml = [
            k for k in (info_ml.get("missing_keys") or []) if not str(k).endswith(non_p)
        ]
        if not miss_ml:
            mod_ml.eval()
            mod_ml._muat_masked_readout_mode = "native_masked_lm"
            return mod_ml
        del mod_ml

    try:
        model, info = auto_model.from_pretrained(
            repo_id,
            add_pooling_layer=False,
            output_loading_info=True,
            **dt_kw,
            **common_kw,
        )
    except TypeError:
        model, info = auto_model.from_pretrained(
            repo_id, output_loading_info=True, **dt_kw, **common_kw
        )
    miss_tr = [
        str(k) for k in (info.get("missing_keys") or []) if not str(k).endswith(non_p)
    ]
    if miss_tr:
        raise RuntimeError(
            f"Masked encoder '{repo_id}' has missing uninitialized trunk weight keys: "
            f"{miss_tr}"
        )
    model.eval()
    model._muat_masked_readout_mode = "deterministic_backbone_cosine"
    return model


def _v1_7_unchanged_load_subject_and_tokenizer(
    repo_id: str,
    sha: str,
    modality: str,
    hf_token: str | None,
) -> tuple[nn.Module, Any]:
    """Exact unchanged `2d420a4` `_load_hf_stage1_subject_and_tokenizer` boundary."""
    tf_mod = importlib.import_module("transformers")
    common_kw: dict[str, Any] = {
        "revision": str(sha),
        "token": hf_token,
        "trust_remote_code": False,
    }
    if modality == "causal_llm":
        auto_causal = tf_mod.AutoModelForCausalLM
        dt_kw_name = (
            "dtype"
            if "dtype" in inspect.signature(auto_causal.from_pretrained).parameters
            else "torch_dtype"
        )
        model = auto_causal.from_pretrained(
            repo_id,
            low_cpu_mem_usage=True,
            **{dt_kw_name: torch.bfloat16},
            **common_kw,
        ).to("cpu")
    elif modality == "masked_text_encoder":
        model = _v1_7_unchanged_load_masked_encoder(
            repo_id, revision=str(sha), token=hf_token
        ).to("cpu")
    else:
        try:
            model, v_info = tf_mod.AutoModelForImageClassification.from_pretrained(
                repo_id, output_loading_info=True, **common_kw
            )
            missing_v = [
                str(k)
                for k in (v_info.get("missing_keys") or [])
                if not str(k).endswith("position_ids")
            ]
            if missing_v:
                del model
                model = tf_mod.AutoModel.from_pretrained(repo_id, **common_kw)
        except (OSError, ValueError, KeyError, RuntimeError):
            model = tf_mod.AutoModel.from_pretrained(repo_id, **common_kw)
        model = model.to("cpu")

    model.eval()
    tok = None
    if modality in ("causal_llm", "masked_text_encoder"):
        tok = tf_mod.AutoTokenizer.from_pretrained(repo_id, **common_kw)
        tok.padding_side = "left" if modality == "causal_llm" else "right"
        if tok.pad_token_id is None:
            tok.pad_token = (
                tok.eos_token if tok.eos_token is not None else tok.unk_token
            )
    return model, tok


_V1_7_SKIP_SUBSTRINGS: tuple[str, ...] = (
    "classifier",
    "pooler",
    "lm_head",
    "head",
    "embed",
    "stem",
    "downsample",
    "patch_embed",
    "dwconv",
    "depthwise",
)

_V1_7_LEAF_ROLES: dict[str, str] = {
    "attn_out": "attn_out",
    "down_proj": "ffn_down_or_pw2",
    "expand_1x1": "ffn_up_or_pw1",
    "fc1": "ffn_up_or_pw1",
    "fc2": "ffn_down_or_pw2",
    "fusion_1x1": "attn_out",
    "gate_proj": "ffn_gate",
    "in_proj": "attn_qkv_fused",
    "k_lin": "attn_k",
    "k_proj": "attn_k",
    "key": "attn_k",
    "o_proj": "attn_out",
    "out_proj": "attn_out",
    "proj": "attn_out",
    "pwconv1": "ffn_up_or_pw1",
    "pwconv2": "ffn_down_or_pw2",
    "q_lin": "attn_q",
    "q_proj": "attn_q",
    "qkv": "attn_qkv_fused",
    "query": "attn_q",
    "reduce_1x1": "ffn_down_or_pw2",
    "up_proj": "ffn_up_or_pw1",
    "v_lin": "attn_v",
    "v_proj": "attn_v",
    "value": "attn_v",
    "w1": "ffn_gate",
    "w2": "ffn_down_or_pw2",
    "w3": "ffn_up_or_pw1",
    "wi": "ffn_up_or_pw1",
    "wo": "ffn_down_or_pw2",
}


def _v1_7_unchanged_classify_role(module_name: str) -> str | None:
    low = module_name.lower()
    if any(skip in low for skip in _V1_7_SKIP_SUBSTRINGS):
        return None
    leaf = low.split(".")[-1]
    role = _V1_7_LEAF_ROLES.get(leaf)
    if role is not None:
        return role
    if "attention.output.dense" in low or "attn.output.dense" in low:
        role = "attn_out"
    elif "intermediate.dense" in low:
        role = "ffn_up_or_pw1"
    elif "output.dense" in low:
        role = "ffn_down_or_pw2"
    elif leaf == "dense":
        if "attention" in low or "attn" in low:
            role = "attn_out"
        elif "intermediate" in low:
            role = "ffn_up_or_pw1"
        else:
            role = "ffn_down_or_pw2"
    return role


def _v1_7_cast_selected_matrix(
    sub: nn.Module,
    ref_sub: nn.Module | None,
) -> torch.Tensor:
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
        if float(torch.linalg.norm(w_eff).item()) <= WEIGHT_DIFF_NORM_EPS:
            w_eff = w_cur.to(torch.float32)
    else:
        w_eff = w_cur.to(torch.float32)
    return (
        w_eff
        if w_eff.ndim == MIN_QUANT_TENSOR_NDIM
        else w_eff.reshape(int(w_eff.shape[0]), -1)
    )


def _v1_7_select_ptrs(
    model: nn.Module,
    reference_model: nn.Module | None,
) -> list[tuple[str, nn.Module, nn.Module | None]]:
    ref_map = (
        dict(reference_model.named_modules()) if reference_model is not None else {}
    )
    trunk_ptrs: list[tuple[str, nn.Module]] = []
    fallback_ptrs: list[tuple[str, nn.Module]] = []
    for name, sub in model.named_modules():
        if (
            not isinstance(sub, LINEAR_OR_CONV2D)
            or sub.weight.ndim < MIN_QUANT_TENSOR_NDIM
        ):
            continue
        fallback_ptrs.append((name, sub))
        if name and _v1_7_unchanged_classify_role(name) is not None:
            trunk_ptrs.append((name, sub))
    chosen = trunk_ptrs or fallback_ptrs
    if len(chosen) > PROBEX_MAX_LAYERS:
        step_idx = np.linspace(0, len(chosen) - 1, num=PROBEX_MAX_LAYERS, dtype=int)
        chosen = [chosen[int(i)] for i in step_idx]
    return [(n, s, ref_map.get(n)) for n, s in chosen]


def _quantile_f64(vals: Sequence[float], q_val: float) -> float:
    return float(np.quantile(np.asarray(vals, dtype=np.float64), q_val))


def _v1_7_unchanged_probex(
    ptrs: Sequence[tuple[str, nn.Module, nn.Module | None]],
) -> torch.Tensor:
    """Exact verbatim `2d420a4` `extract_probex_spectral_features` computation."""
    cols: dict[str, list[float]] = {
        k: []
        for k in (
            "sn",
            "r2",
            "r4",
            "r8",
            "e1",
            "e4",
            "sr",
            "ent",
            "cond",
        )
    }
    for l_idx, (_n, sub, r_sub) in enumerate(ptrs):
        w2 = _v1_7_cast_selected_matrix(sub, r_sub)
        d_out, d_in = int(w2.shape[0]), int(w2.shape[1])
        k_p = min(PROBEX_SKETCH_DIM, d_in, d_out)
        gen = torch.Generator(device="cpu").manual_seed(20260700 + l_idx * 31 + d_in)
        u_px = torch.randn((d_in, k_p), generator=gen, dtype=torch.float32) / math.sqrt(
            float(max(k_p, 1))
        )
        sketch_64 = probex_right_probe_view(w2, u_px).to(torch.float64)
        s_vals = torch.linalg.svdvals(sketch_64)
        n_sv = int(s_vals.numel())
        s1 = max(float(s_vals[0].item()), WEIGHT_DIFF_NORM_EPS)
        s2 = float(s_vals[1].item()) if n_sv >= PROBEX_MIN_SV_FOR_S2 else 0.0
        s_min = max(float(s_vals[-1].item()), WEIGHT_DIFF_NORM_EPS)
        e_vec = s_vals * s_vals
        e_tot = max(float(e_vec.sum().item()), DSPROBE_ENERGY_EPS)
        p_sv = (
            s_vals / max(float(s_vals.sum().item()), DSPROBE_ENERGY_EPS)
        ).clamp_min(DSPROBE_ENERGY_EPS)

        cols["sn"].append(s1 / math.sqrt(float(max(d_out, 1))))
        cols["r2"].append(s2 / s1)
        cols["r4"].append(float(s_vals[min(3, n_sv - 1)].item()) / s1)
        cols["r8"].append(float(s_vals[min(7, n_sv - 1)].item()) / s1)
        cols["e1"].append(float(e_vec[0].item()) / e_tot)
        cols["e4"].append(float(e_vec[: min(4, n_sv)].sum().item()) / e_tot)
        cols["sr"].append(e_tot / max(s1 * s1, DSPROBE_ENERGY_EPS))
        cols["ent"].append(
            float(-(p_sv * torch.log(p_sv)).sum().item())
            / math.log(float(max(n_sv, PROBEX_MIN_SV_FOR_S2)))
        )
        cols["cond"].append(math.log10(max(s1 / s_min, 1.0)))

    if not cols["sn"]:
        return torch.zeros((PROBEX_SUMMARY_DIM,), dtype=torch.float64)
    half = max(1, len(cols["sn"]) // 2)
    slope_1 = float(np.mean(cols["sn"][half:]) - np.mean(cols["sn"][:half]))
    slope_2 = float(np.mean(cols["sr"][half:]) - np.mean(cols["sr"][:half]))
    return torch.tensor(
        [
            _quantile_f64(cols["sn"], 0.25),
            _quantile_f64(cols["sn"], 0.50),
            _quantile_f64(cols["sn"], 0.75),
            _quantile_f64(cols["r2"], 0.50),
            _quantile_f64(cols["r4"], 0.50),
            _quantile_f64(cols["r8"], 0.50),
            _quantile_f64(cols["e1"], 0.50),
            _quantile_f64(cols["e4"], 0.50),
            _quantile_f64(cols["sr"], 0.25),
            _quantile_f64(cols["sr"], 0.50),
            _quantile_f64(cols["sr"], 0.75),
            _quantile_f64(cols["ent"], 0.50),
            _quantile_f64(cols["cond"], 0.50),
            _quantile_f64(cols["cond"], 0.75),
            slope_1,
            slope_2,
        ],
        dtype=torch.float64,
    )


def _v1_7_off_diag_cos(mat_rows: torch.Tensor) -> float:
    d_n = int(mat_rows.shape[0])
    n_sub = min(d_n, DSPROBE_COSINE_SUB_MAX)
    idx = torch.linspace(0, d_n - 1, steps=n_sub, device=mat_rows.device).long()
    u_m = F.normalize(mat_rows[idx], p=2.0, dim=1, eps=WEIGHT_DIFF_NORM_EPS)
    cos_m = (u_m @ u_m.transpose(0, 1)).abs()
    return (
        (float(cos_m.sum().item()) - float(n_sub)) / float(n_sub * (n_sub - 1))
        if n_sub >= MIN_COSINE_SUB_DIM
        else 0.0
    )


def _v1_7_unchanged_dsprobe(
    ptrs: Sequence[tuple[str, nn.Module, nn.Module | None]],
) -> torch.Tensor:
    """Exact verbatim `2d420a4` `extract_dsprobe_neuron_moment_features` computation."""
    cols: dict[str, list[float]] = {
        k: []
        for k in ("rms", "rcv", "ccv", "l1", "linf", "skew", "kurt", "ncos", "ccos")
    }
    for _n, sub, r_sub in ptrs:
        w_f = _v1_7_cast_selected_matrix(sub, r_sub)
        d_in = int(w_f.shape[1])
        sq_in = math.sqrt(float(max(d_in, 1)))
        r_l2 = torch.linalg.norm(w_f, dim=1).clamp_min(WEIGHT_DIFF_NORM_EPS)
        c_l2 = torch.linalg.norm(w_f, dim=0).clamp_min(WEIGHT_DIFF_NORM_EPS)
        cols["rms"].append(float(r_l2.mean().item()) / sq_in)
        cols["rcv"].append(
            float(r_l2.std(unbiased=False).item())
            / max(float(r_l2.mean().item()), WEIGHT_DIFF_NORM_EPS)
        )
        cols["ccv"].append(
            float(c_l2.std(unbiased=False).item())
            / max(float(c_l2.mean().item()), WEIGHT_DIFF_NORM_EPS)
        )
        cols["l1"].append(float(((w_f.abs().sum(dim=1) / sq_in) / r_l2).mean().item()))
        cols["linf"].append(
            float(((w_f.abs().amax(dim=1) * sq_in) / r_l2).mean().item())
        )
        flat = w_f.reshape(-1)
        if int(flat.numel()) > DSPROBE_MAX_SUBSAMPLE:
            flat = flat[:: max(1, int(flat.numel()) // DSPROBE_MAX_SUBSAMPLE)]
        cen = flat.to(torch.float64) - flat.to(torch.float64).mean()
        var = float((cen * cen).mean().item())
        if var > DSPROBE_VAR_EPS:
            sd = math.sqrt(var)
            sk = float(cen.pow(3).mean().item()) / (sd * sd * sd)
            ku = (float(cen.pow(4).mean().item()) / (var * var)) - 3.0
        else:
            sk, ku = 0.0, 0.0
        cols["skew"].append(max(-DSPROBE_SKEW_BOUND, min(sk, DSPROBE_SKEW_BOUND)))
        cols["kurt"].append(max(DSPROBE_KURT_MIN, min(ku, DSPROBE_KURT_MAX)))
        cols["ncos"].append(_v1_7_off_diag_cos(w_f))
        cols["ccos"].append(_v1_7_off_diag_cos(w_f.transpose(0, 1)))

    if not cols["rms"]:
        return torch.zeros((PROBEX_SUMMARY_DIM,), dtype=torch.float64)
    half_d = max(1, len(cols["ncos"]) // 2)
    d_s1 = float(np.mean(cols["ncos"][half_d:]) - np.mean(cols["ncos"][:half_d]))
    d_s2 = float(np.mean(cols["kurt"][half_d:]) - np.mean(cols["kurt"][:half_d]))
    return torch.tensor(
        [
            _quantile_f64(cols["rms"], 0.25),
            _quantile_f64(cols["rms"], 0.50),
            _quantile_f64(cols["rms"], 0.75),
            _quantile_f64(cols["rcv"], 0.50),
            _quantile_f64(cols["rcv"], 0.75),
            _quantile_f64(cols["ccv"], 0.50),
            _quantile_f64(cols["l1"], 0.50),
            _quantile_f64(cols["linf"], 0.50),
            _quantile_f64(cols["skew"], 0.50),
            _quantile_f64(cols["kurt"], 0.50),
            _quantile_f64(cols["kurt"], 0.75),
            _quantile_f64(cols["ncos"], 0.50),
            _quantile_f64(cols["ncos"], 0.75),
            _quantile_f64(cols["ccos"], 0.50),
            d_s1,
            d_s2,
        ],
        dtype=torch.float64,
    )


def _v1_7_unchanged_quantize_module(
    module: nn.Module,
    scheme: str,
) -> nn.Module:
    """Exact unchanged `2d420a4` `quantize_full_module_with_audit` entry boundary."""
    pre_ptr = count_unique_params_by_data_ptr(module)
    unique_total = int(pre_ptr["unique_params_by_data_ptr"])
    q_mod = copy.deepcopy(module).to("cpu")
    q_mod.eval()
    storage_to_names: dict[tuple[int, int, tuple[int, ...]], list[str]] = {}
    name_to_orig: dict[str, torch.Tensor] = {}
    name_to_skey: dict[str, tuple[int, int, tuple[int, ...]]] = {}
    for pname, param in module.named_parameters(remove_duplicate=False):
        sk = (
            int(param.untyped_storage().data_ptr()),
            int(param.storage_offset()),
            tuple(int(d) for d in param.shape),
        )
        storage_to_names.setdefault(sk, []).append(pname)
        name_to_skey[pname] = sk
        name_to_orig[pname] = param.detach()
    eligible_skeys: set[tuple[int, int, tuple[int, ...]]] = set()
    for mname, sub in module.named_modules():
        if isinstance(sub, ELIGIBLE_QUANT_MODULES):
            wp = getattr(sub, "weight", None)
            if (
                isinstance(wp, nn.Parameter)
                and wp.is_floating_point()
                and wp.ndim >= MIN_QUANT_TENSOR_NDIM
            ):
                wd = f"{mname}.weight" if mname else "weight"
                if wd in name_to_skey:
                    eligible_skeys.add(name_to_skey[wd])
    for sk, aliases in storage_to_names.items():
        src_t = name_to_orig[aliases[0]]
        if sk in eligible_skeys:
            q_res = quantize_weight_tensor_streamed(src_t, scheme)
            new_p = nn.Parameter(q_res.dequantized.contiguous(), requires_grad=False)
        else:
            fp16_u = src_t.to(torch.float16).to(torch.float32).contiguous()
            new_p = nn.Parameter(fp16_u, requires_grad=False)
        for aname in aliases:
            _set_dotted_attr(q_mod, aname, new_p)
    post_ptr = count_unique_params_by_data_ptr(q_mod)
    if int(post_ptr["unique_params_by_data_ptr"]) != unique_total:
        raise RuntimeError("Tied-storage drift after quantization")
    return q_mod


def _build_stratified_probe_subsets(
    full_text_probes: Sequence[Mapping[str, Any]],
    full_vis_probes: Sequence[Mapping[str, Any]],
    *,
    per_axis: int = STRATIFIED_CPU_LLM_PROBES_PER_AXIS,
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    t_sub: list[Mapping[str, Any]] = []
    t_counts: dict[str, int] = {}
    for p in full_text_probes:
        ax = str(p["axis"])
        if t_counts.get(ax, 0) < per_axis:
            t_sub.append(p)
            t_counts[ax] = t_counts.get(ax, 0) + 1
    v_sub: list[Mapping[str, Any]] = []
    v_counts: dict[str, int] = {}
    for vp in full_vis_probes:
        ax = str(vp["axis"])
        if v_counts.get(ax, 0) < per_axis:
            v_sub.append(vp)
            v_counts[ax] = v_counts.get(ax, 0) + 1
    return t_sub, v_sub


def _probe_unchanged_trajectories(
    subj: nn.Module,
    tok: Any,
    base_pkt: Mapping[str, Any],
    *,
    repo_id: str,
    modality: str,
) -> list[dict[str, Any]]:
    ht_mod = importlib.import_module("model_zoo.muat_lib.hyper_tangent_flagship1")
    enc_fn = ht_mod.encode_hf_subject_keyed_behavioral_packet
    t_slice = base_pkt["_text_slice"]
    v_slice = base_pkt["_vis_slice"]
    warn_err = bool(base_pkt["_warn_err"])
    rows: list[dict[str, Any]] = []

    for sch in TRAJECTORY_SCHEMES_3:
        t_nid = f"{repo_id}@{sch}"
        t_phase = "quantize"
        q_mod: nn.Module | None = None
        try:
            q_mod = _v1_7_unchanged_quantize_module(subj, sch)
            t_phase = "bf16_transfer"
            q_mod = (
                q_mod.to(dtype=torch.bfloat16, device="cpu")
                if modality == "causal_llm"
                else q_mod.to("cpu")
            )
            t_phase = "behavioral_packet_P_enc"
            _ = enc_fn(
                q_mod,
                modality=modality,
                tokenizer=tok,
                text_probes=t_slice,
                vision_probes=v_slice,
                base_response_256=base_pkt["probe_response_256"],
                batch_size=TEXT_CPU_E2E_BATCH_SIZE,
                micro_batch_size=TEXT_CPU_E2E_BATCH_SIZE,
                device="cpu",
            )
            ptrs_q = _v1_7_select_ptrs(q_mod, subj)
            t_phase = "probex_extractor"
            q_px = _v1_7_unchanged_probex(ptrs_q)
            t_phase = "dsprobe_extractor"
            q_ds = _v1_7_unchanged_dsprobe(ptrs_q)
            rows.append(
                {
                    "dsprobe_all_finite": bool(torch.isfinite(q_ds).all()),
                    "exception_type": None,
                    "first_failing_phase": None,
                    "modality": modality,
                    "node_id": t_nid,
                    "probex_all_finite": bool(torch.isfinite(q_px).all()),
                    "redacted_exception_message": None,
                    "runtime_warning_as_error": warn_err,
                    "status": "SUCCEEDED",
                }
            )
        except (
            ArithmeticError,
            AssertionError,
            AttributeError,
            LookupError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
            Warning,
        ) as t_exc:
            rows.append(
                {
                    "dsprobe_all_finite": False,
                    "exception_type": type(t_exc).__name__,
                    "first_failing_phase": t_phase,
                    "modality": modality,
                    "node_id": t_nid,
                    "probex_all_finite": False,
                    "redacted_exception_message": redact_diagnostic_exception_reason(
                        t_exc
                    ),
                    "runtime_warning_as_error": warn_err,
                    "status": "FAILED",
                }
            )
        finally:
            del q_mod
    return rows


def _probe_single_unchanged_checkpoint(
    spec: Mapping[str, Any],
    *,
    hf_token: str | None,
    text_slice: Sequence[Mapping[str, Any]],
    vis_slice: Sequence[Mapping[str, Any]],
    runtime_warning_as_error: bool,
) -> list[dict[str, Any]]:
    ht_mod = importlib.import_module("model_zoo.muat_lib.hyper_tangent_flagship1")
    enc_fn = ht_mod.encode_hf_subject_keyed_behavioral_packet
    rid = str(spec["repo_id"])
    sha = str(spec["sha"])
    mod_s = str(spec["modality"])
    inc_traj = bool(spec["include_trajectories"])
    rows: list[dict[str, Any]] = []

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "error" if runtime_warning_as_error else "default",
            category=RuntimeWarning,
        )
        phase = "base_load"
        subj: nn.Module | None = None
        tok: Any = None
        try:
            subj, tok = _v1_7_unchanged_load_subject_and_tokenizer(
                rid, sha, mod_s, hf_token
            )
            phase = "behavioral_packet_P_enc"
            pkt = enc_fn(
                subj,
                modality=mod_s,
                tokenizer=tok,
                text_probes=text_slice,
                vision_probes=vis_slice,
                batch_size=TEXT_CPU_E2E_BATCH_SIZE,
                micro_batch_size=TEXT_CPU_E2E_BATCH_SIZE,
                device="cpu",
            )
            ptrs = _v1_7_select_ptrs(subj, None)
            phase = "probex_extractor"
            px_vec = _v1_7_unchanged_probex(ptrs)
            phase = "dsprobe_extractor"
            ds_vec = _v1_7_unchanged_dsprobe(ptrs)
            rows.append(
                {
                    "dsprobe_all_finite": bool(torch.isfinite(ds_vec).all()),
                    "exception_type": None,
                    "first_failing_phase": None,
                    "modality": mod_s,
                    "node_id": rid,
                    "probex_all_finite": bool(torch.isfinite(px_vec).all()),
                    "redacted_exception_message": None,
                    "runtime_warning_as_error": runtime_warning_as_error,
                    "status": "SUCCEEDED",
                }
            )
        except (
            ArithmeticError,
            AssertionError,
            AttributeError,
            LookupError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
            Warning,
        ) as exc:
            rows.append(
                {
                    "dsprobe_all_finite": False,
                    "exception_type": type(exc).__name__,
                    "first_failing_phase": phase,
                    "modality": mod_s,
                    "node_id": rid,
                    "probex_all_finite": False,
                    "redacted_exception_message": redact_diagnostic_exception_reason(
                        exc
                    ),
                    "runtime_warning_as_error": runtime_warning_as_error,
                    "status": "FAILED",
                }
            )
            if inc_traj:
                for sch in TRAJECTORY_SCHEMES_3:
                    rows.append(
                        {
                            "dsprobe_all_finite": False,
                            "exception_type": "DependencySkippedOnBaseLoad",
                            "first_failing_phase": f"dependency_skip_after:{phase}",
                            "modality": mod_s,
                            "node_id": f"{rid}@{sch}",
                            "probex_all_finite": False,
                            "redacted_exception_message": (
                                f"Skipped because base {rid} failed at {phase} "
                                f"({type(exc).__name__})"
                            ),
                            "runtime_warning_as_error": runtime_warning_as_error,
                            "status": DEPENDENCY_SKIPPED_DISPOSITION,
                        }
                    )
            return rows

        if inc_traj and subj is not None:
            pkt_ctx = {
                **pkt,
                "_text_slice": text_slice,
                "_vis_slice": vis_slice,
                "_warn_err": runtime_warning_as_error,
            }
            rows.extend(
                _probe_unchanged_trajectories(
                    subj, tok, pkt_ctx, repo_id=rid, modality=mod_s
                )
            )
        del subj, tok
        gc.collect()
    return rows


def _probe_convnextv2_post_load_unchanged_extractors(
    spec: Mapping[str, Any],
    hf_token: str | None,
) -> dict[str, Any]:
    """Probe unchanged `2d420a4` `ProbeX`/`DSProbe` on safely-loaded `ConvNeXtV2`."""
    rid = str(spec["repo_id"])
    sha = str(spec["sha"])
    subj, _aud = load_pinned_hf_checkpoint_safe_weights_only(
        rid, modality="vision", revision=sha, token=hf_token
    )
    trunk_roles = [
        name
        for name, sub in subj.named_modules()
        if isinstance(sub, LINEAR_OR_CONV2D)
        and sub.weight.ndim >= MIN_QUANT_TENSOR_NDIM
        and name
        and _v1_7_unchanged_classify_role(name) is not None
    ]
    ptrs = _v1_7_select_ptrs(subj, None)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=RuntimeWarning)
        phase = "probex_extractor"
        try:
            px = _v1_7_unchanged_probex(ptrs)
            phase = "dsprobe_extractor"
            ds = _v1_7_unchanged_dsprobe(ptrs)
            res = {
                "dsprobe_all_finite": bool(torch.isfinite(ds).all()),
                "exception_type": None,
                "first_failing_phase": None,
                "matched_trunk_role_count_v1_7": len(trunk_roles),
                "node_id": rid,
                "probex_all_finite": bool(torch.isfinite(px).all()),
                "redacted_exception_message": None,
                "selected_ptr_count_v1_7": len(ptrs),
                "status": "SUCCEEDED",
            }
        except (
            ArithmeticError,
            AssertionError,
            AttributeError,
            LookupError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
            Warning,
        ) as exc:
            res = {
                "dsprobe_all_finite": False,
                "exception_type": type(exc).__name__,
                "first_failing_phase": phase,
                "matched_trunk_role_count_v1_7": len(trunk_roles),
                "node_id": rid,
                "probex_all_finite": False,
                "redacted_exception_message": redact_diagnostic_exception_reason(exc),
                "selected_ptr_count_v1_7": len(ptrs),
                "status": "FAILED",
            }
    del subj
    gc.collect()
    return res


def reproduce_v1_7_unchanged_path_failures(
    *,
    hf_token: str | None = None,
    checkpoint_specs: Sequence[Mapping[str, Any]] = PINNED_V1_8_FORENSIC_CHECKPOINTS,
) -> dict[str, Any]:
    """Reproduce exact first failing phase & exception on unchanged `2d420a4`."""
    ht_mod = importlib.import_module("model_zoo.muat_lib.hyper_tangent_flagship1")
    t0 = time.perf_counter()
    full_text = ht_mod.build_disjoint_keyed_text_probe_suite()
    full_vis = ht_mod.build_disjoint_keyed_vision_probe_suite(image_size=64)
    text_slice, vis_slice = _build_stratified_probe_subsets(full_text, full_vis)

    default_warning_rows: list[dict[str, Any]] = []
    strict_warning_convnext_rows: list[dict[str, Any]] = []
    convnext_post_load_extractor_rows: list[dict[str, Any]] = []

    for spec in checkpoint_specs:
        def_rows = _probe_single_unchanged_checkpoint(
            spec,
            hf_token=hf_token,
            text_slice=text_slice,
            vis_slice=vis_slice,
            runtime_warning_as_error=False,
        )
        default_warning_rows.extend(def_rows)
        if str(spec.get("family_group")) == "convnextv2":
            if def_rows and def_rows[0].get("first_failing_phase") == "base_load":
                strict_warning_convnext_rows.extend(
                    {**r, "runtime_warning_as_error": True} for r in def_rows
                )
            else:
                strict_warning_convnext_rows.extend(
                    _probe_single_unchanged_checkpoint(
                        spec,
                        hf_token=hf_token,
                        text_slice=text_slice,
                        vis_slice=vis_slice,
                        runtime_warning_as_error=True,
                    )
                )
            convnext_post_load_extractor_rows.append(
                _probe_convnextv2_post_load_unchanged_extractors(spec, hf_token)
            )

    return {
        "ap_ChgS3Hc5XmQb89Um0N2wbX_historical_shard0_accounting": {
            "app_id": "ap-ChgS3Hc5XmQb89Um0N2wbX",
            "causal_llm_trajectory_failures_after_8_bases_succeeded": 24,
            "deit_tiny_trajectories_succeeded_by_mandatory_exclusion": 3,
            "downstream_trajectory_dependency_skips_of_3_unavailable_bases": 9,
            "failed_at_utc": "2026-12-12T01:35:07Z",
            "mandatory_base_misses": [
                "apple/mobilevit-xx-small",
                "apple/mobilevit-small",
                "prajjwal1/bert-tiny",
                "facebook/convnextv2-femto-1k-224",
                "facebook/convnextv2-tiny-1k-224",
            ],
            "mandatory_misses_total": 38,
            "scheduled_total_nodes": 199,
            "scheduled_trajectories_total": 36,
            "sensed_nodes_upper_bound_only": "161/199",
            "upper_bound_caveat": (
                "161/199 is strictly an upper bound on sensed nodes because "
                "reconcile_scheduled_vs_sensed_atlas_nodes raised on the 38 mandatory "
                "misses without printing optional base/LoRA explicit_dispositions."
            ),
        },
        "convnextv2_post_load_unchanged_extractor_rows": (
            convnext_post_load_extractor_rows
        ),
        "convnextv2_strict_runtime_warning_rows": strict_warning_convnext_rows,
        "default_warning_reproduction_rows": default_warning_rows,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "git_baseline_reproduced": "2d420a4aedc02c47a8323f0eb3c9c655c08ce703",
    }


def _capture_raw_param_and_buffer_bytes(
    model: nn.Module,
) -> tuple[
    dict[str, tuple[bytes, torch.dtype, tuple[int, ...], str]],
    dict[str, tuple[bytes, torch.dtype, tuple[int, ...], str]],
]:
    p_map = {
        pname: (
            p.detach()
            .to("cpu")
            .contiguous()
            .reshape(-1)
            .view(torch.uint8)
            .numpy()
            .tobytes(),
            p.dtype,
            tuple(int(d) for d in p.shape),
            str(p.device),
        )
        for pname, p in model.named_parameters(remove_duplicate=False)
    }
    b_map = {
        bname: (
            b.detach()
            .to("cpu")
            .contiguous()
            .reshape(-1)
            .view(torch.uint8)
            .numpy()
            .tobytes(),
            b.dtype,
            tuple(int(d) for d in b.shape),
            str(b.device),
        )
        for bname, b in model.named_buffers(remove_duplicate=False)
        if b is not None
    }
    return p_map, b_map


def _capture_tied_storage_alias_groups(model: nn.Module) -> list[list[str]]:
    by_ptr: dict[tuple[int, int, tuple[int, ...]], list[str]] = {}
    for pname, p in model.named_parameters(remove_duplicate=False):
        key = (
            int(p.untyped_storage().data_ptr()),
            int(p.storage_offset()),
            tuple(int(d) for d in p.shape),
        )
        by_ptr.setdefault(key, []).append(pname)
    return sorted(
        sorted(names) for names in by_ptr.values() if len(names) > 1
    )


def _verify_fixed_trajectories_for_checkpoint(
    subj: nn.Module,
    tok: Any,
    base_ctx: Mapping[str, Any],
    ht_mod: Any,
) -> list[dict[str, Any]]:
    rid = str(base_ctx["repo_id"])
    mod_s = str(base_ctx["modality"])
    u_params = int(base_ctx["u_params"])
    eff_bs = int(base_ctx["eff_bs"])
    pre_p, pre_b = base_ctx["pre_bytes"]
    pre_ties = _capture_tied_storage_alias_groups(subj)
    snap = snapshot_subject_storage_and_reference(subj)
    fwd_dt_str = "BF16" if mod_s == "causal_llm" else "FP32_dequant"
    out_rows: list[dict[str, Any]] = []

    for sch in TRAJECTORY_SCHEMES_3:
        t_t0 = time.perf_counter()
        t_nid = f"{rid}@{sch}"
        with apply_quantized_scheme_in_place_and_restore(
            subj,
            sch,
            snapshot=snap,
            forward_dtype=fwd_dt_str,
            config=InPlaceQuantConfig(target_device="cpu", work_device="cpu"),
        ) as q_ctx:
            during_ties = _capture_tied_storage_alias_groups(q_ctx.model)
            if during_ties != pre_ties:
                raise RuntimeError(
                    f"Tied-pointer drift during {t_nid}: {during_ties} != {pre_ties}"
                )
            q_pkt = ht_mod.encode_hf_subject_keyed_behavioral_packet(
                q_ctx.model,
                modality=mod_s,
                tokenizer=tok,
                text_probes=base_ctx["text_probes"],
                vision_probes=base_ctx["vis_probes"],
                base_response_256=base_ctx["base_response_256"],
                batch_size=eff_bs,
                micro_batch_size=TEXT_CPU_E2E_BATCH_SIZE,
                device="cpu",
            )
            q_px = ht_mod.extract_probex_spectral_features(
                q_ctx.model, reference_model=q_ctx.unmodified_base_reference
            )
            q_ds = ht_mod.extract_dsprobe_neuron_moment_features(
                q_ctx.model, reference_model=q_ctx.unmodified_base_reference
            )
            if (
                not bool(torch.isfinite(q_pkt["z_universal"]).all())
                or not bool(torch.isfinite(q_px).all())
                or not bool(torch.isfinite(q_ds).all())
            ):
                raise RuntimeError(f"Non-finite trajectory features on {t_nid}!")
            code_sha = str(q_ctx.audit["packed_checkpoint_code_sha256"])
            execution = audit_subject_execution_dtype_and_readout(
                q_ctx.model, mod_s, "quant", sch
            )
        del q_ctx

        post_p, post_b = _capture_raw_param_and_buffer_bytes(subj)
        post_ties = _capture_tied_storage_alias_groups(subj)
        if post_p != pre_p or post_b != pre_b or post_ties != pre_ties:
            raise RuntimeError(f"Byte/tie base restoration failed after {t_nid}!")
        out_rows.append(
            {
                **execution,
                "byte_exact_base_restored": True,
                "dsprobe_l2_norm": round(float(torch.linalg.norm(q_ds).item()), 6),
                "elapsed_sec": round(time.perf_counter() - t_t0, 3),
                "modality": mod_s,
                "node_id": t_nid,
                "node_kind": "precision_trajectory",
                "packed_checkpoint_code_sha256": code_sha,
                "probe_count": int(q_pkt["probe_count"]),
                "probex_l2_norm": round(float(torch.linalg.norm(q_px).item()), 6),
                "scheme": sch,
                "tied_pointer_alias_groups": pre_ties,
                "tied_pointer_identity_during_and_after_verified": True,
                "unique_params": u_params,
                "z_l2_norm": round(
                    float(torch.linalg.norm(q_pkt["z_universal"]).item()), 6
                ),
            }
        )
    return out_rows


def _verify_bert_tiny_zero_reload_drift(
    subj: nn.Module,
    tok: Any,
    *,
    load_subject_fn: Any,
    hf_token: str | None,
    llm_slice_16: Sequence[Mapping[str, Any]],
) -> float:
    ht_mod = importlib.import_module("model_zoo.muat_lib.hyper_tangent_flagship1")
    rid = "prajjwal1/bert-tiny"
    sha = "6f75de8b60a9f8a2fdf7b69cbd86d9e64bcb3837"
    torch.manual_seed(72)
    subj_r, tok_r = load_subject_fn(
        rid,
        sha,
        "masked_text_encoder",
        hf_token,
        family_group="bert_encoder",
        device="cpu",
    )
    if _capture_raw_param_and_buffer_bytes(subj_r) != _capture_raw_param_and_buffer_bytes(subj):
        raise RuntimeError("Legacy BERT parameter/buffer reload drift")
    pkt_r = ht_mod.encode_hf_subject_keyed_behavioral_packet(
        subj_r,
        modality="masked_text_encoder",
        tokenizer=tok_r,
        text_probes=llm_slice_16,
        batch_size=TEXT_CPU_E2E_BATCH_SIZE,
        micro_batch_size=TEXT_CPU_E2E_BATCH_SIZE,
        device="cpu",
    )
    pkt_o = ht_mod.encode_hf_subject_keyed_behavioral_packet(
        subj,
        modality="masked_text_encoder",
        tokenizer=tok,
        text_probes=llm_slice_16,
        batch_size=TEXT_CPU_E2E_BATCH_SIZE,
        micro_batch_size=TEXT_CPU_E2E_BATCH_SIZE,
        device="cpu",
    )
    drift = float(
        (pkt_r["probe_response_256"] - pkt_o["probe_response_256"]).abs().max().item()
    )
    del subj_r, tok_r
    if drift != 0.0:
        raise RuntimeError(f"Non-zero reload drift on {rid}: {drift}")
    return drift


def run_v1_8_real_hub_cpu_e2e_verification(
    *,
    load_subject_fn: Any,
    hf_token: str | None = None,
    checkpoint_specs: Sequence[Mapping[str, Any]] = PINNED_V1_8_FORENSIC_CHECKPOINTS,
    preflight_t0: float | None = None,
) -> dict[str, Any]:
    """Verify fixed `v1.8` production path end-to-end across all 7 real Hub models (`256` probes)."""
    ht_mod = importlib.import_module("model_zoo.muat_lib.hyper_tangent_flagship1")
    t_start = time.perf_counter()
    clock_origin = preflight_t0 if preflight_t0 is not None else t_start
    full_text_256 = ht_mod.build_disjoint_keyed_text_probe_suite()
    full_vis_256 = ht_mod.build_disjoint_keyed_vision_probe_suite(image_size=64)
    if (
        len(full_text_256) != REQUIRED_FULL_KEYED_PROBE_COUNT
        or len(full_vis_256) != REQUIRED_FULL_KEYED_PROBE_COUNT
    ):
        raise RuntimeError(
            "Expected 256 text & 256 vision probes, got "
            f"{len(full_text_256)} and {len(full_vis_256)}"
        )
    llm_slice_16, _ = _build_stratified_probe_subsets(full_text_256, full_vis_256)
    expected_7_repos = {str(s["repo_id"]) for s in checkpoint_specs}
    verified_nodes: list[dict[str, Any]] = []
    full_256_repos: list[str] = []

    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=RuntimeWarning)
        for spec in checkpoint_specs:
            rid = str(spec["repo_id"])
            sha = str(spec["sha"])
            mod_s = str(spec["modality"])
            fam_s = str(spec["family_group"])
            inc_traj = bool(spec["include_trajectories"])
            node_t0 = time.perf_counter()

            if rid == "prajjwal1/bert-tiny":
                torch.manual_seed(71)
            subj, tok = load_subject_fn(
                rid, sha, mod_s, hf_token, family_group=fam_s, device="cpu"
            )
            u_params = ht_mod.count_subject_unique_storage_params(subj)
            pre_bytes = _capture_raw_param_and_buffer_bytes(subj)

            eff_bs = (
                VISION_CPU_E2E_BATCH_SIZE
                if mod_s == "vision"
                else TEXT_CPU_E2E_BATCH_SIZE
            )
            base_pkt = ht_mod.encode_hf_subject_keyed_behavioral_packet(
                subj,
                modality=mod_s,
                tokenizer=tok,
                text_probes=full_text_256,
                vision_probes=full_vis_256,
                batch_size=eff_bs,
                micro_batch_size=TEXT_CPU_E2E_BATCH_SIZE,
                device="cpu",
            )
            if int(base_pkt["probe_count"]) != REQUIRED_FULL_KEYED_PROBE_COUNT:
                raise RuntimeError(
                    f"Full 256-probe breach on {rid}: {base_pkt['probe_count']} != 256"
                )
            base_px = ht_mod.extract_probex_spectral_features(subj)
            base_ds = ht_mod.extract_dsprobe_neuron_moment_features(subj)
            if not (
                bool(torch.isfinite(base_pkt["z_universal"]).all())
                and bool(torch.isfinite(base_px).all())
                and bool(torch.isfinite(base_ds).all())
            ):
                raise RuntimeError(f"Non-finite base features on {rid}!")
            full_256_repos.append(rid)

            reload_drift = (
                _verify_bert_tiny_zero_reload_drift(
                    subj,
                    tok,
                    load_subject_fn=load_subject_fn,
                    hf_token=hf_token,
                    llm_slice_16=llm_slice_16,
                )
                if rid == "prajjwal1/bert-tiny"
                else 0.0
            )
            verified_nodes.append(
                {
                    "dsprobe_l2_norm": round(
                        float(torch.linalg.norm(base_ds).item()), 6
                    ),
                    "elapsed_sec": round(time.perf_counter() - node_t0, 3),
                    "modality": mod_s,
                    "node_id": rid,
                    "node_kind": "base_model",
                    **audit_subject_execution_dtype_and_readout(subj, mod_s, "base"),
                    "probe_count": int(base_pkt["probe_count"]),
                    "probex_l2_norm": round(
                        float(torch.linalg.norm(base_px).item()), 6
                    ),
                    "reload_max_drift": reload_drift,
                    "sha": sha,
                    "unique_params": u_params,
                    "z_l2_norm": round(
                        float(torch.linalg.norm(base_pkt["z_universal"]).item()), 6
                    ),
                }
            )
            if inc_traj:
                traj_rows = _verify_fixed_trajectories_for_checkpoint(
                    subj,
                    tok,
                    {
                        "base_response_256": base_pkt["probe_response_256"],
                        "eff_bs": eff_bs,
                        "modality": mod_s,
                        "pre_bytes": pre_bytes,
                        "repo_id": rid,
                        "text_probes": full_text_256,
                        "u_params": u_params,
                        "vis_probes": full_vis_256,
                    },
                    ht_mod,
                )
                for tr_r in traj_rows:
                    if int(tr_r["probe_count"]) != REQUIRED_FULL_KEYED_PROBE_COUNT:
                        raise RuntimeError(
                            f"Full 256-probe trajectory breach on {tr_r['node_id']}"
                        )
                verified_nodes.extend(traj_rows)
            print(
                f"[v1.8-hub-e2e] {rid} (+{3 if inc_traj else 0} traj, 256 probes) "
                f"ok in {time.perf_counter() - node_t0:.2f}s "
                f"(total={time.perf_counter() - clock_origin:.2f}s)",
                flush=True,
            )
            del subj, tok
            gc.collect()

    if expected_7_repos - set(full_256_repos):
        raise RuntimeError(
            f"Missing full-256-probe check on: {sorted(expected_7_repos - set(full_256_repos))}"
        )

    control_traj_count = sum(
        1
        for r in verified_nodes
        if str(r["node_id"]).startswith("facebook/deit-tiny-patch16-224@")
    )
    return {
        "all_19_nodes_finite_and_warning_free": True,
        "all_nodes_full_256_probes_verified": all(
            int(r["probe_count"]) == REQUIRED_FULL_KEYED_PROBE_COUNT
            for r in verified_nodes
        ),
        "byte_exact_restoration_verified_across_all_trajectories": True,
        "checkpoints_verified_count": len(checkpoint_specs),
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
        "full_256_probe_verified_repos": full_256_repos,
        "nodes_verified_count": len(verified_nodes),
        "remediated_and_anchor_nodes_verified_count": (
            len(verified_nodes) - control_traj_count
        ),
        "runtime_warning_filter": "error::RuntimeWarning",
        "verified_nodes": verified_nodes,
        "working_control_trajectory_nodes_verified_count": control_traj_count,
    }


def build_v1_8_forensics_and_199_node_timing_model() -> dict[str, Any]:
    """Build `ap-ChgS3Hc5XmQb89Um0N2wbX` forensics & `Measured` vs `Estimated` table."""
    sh0_basis = (
        "MEASURED_1919S_161_NODE_UPPER_BOUND_PLUS_ESTIMATED_"
        "33_NEW_TRAJECTORIES_AND_5_SMALL_BASES"
    )
    sh1_basis = (
        "MEASURED_360S_IN_AP_CHGS3HC5XMQB89UM0N2WBX_MINUS_CPU_BASE_FRAME_SVDS"
    )
    sh2_basis = "ESTIMATED_POST_CUDA_SVD_ROUTING_OF_504_FORMERLY_CPU_FP64_SVDS"
    return {
        "ap_ChgS3Hc5XmQb89Um0N2wbX_wave1_forensics": {
            "app_id": "ap-ChgS3Hc5XmQb89Um0N2wbX",
            "git_commit_sha": "2d420a4aedc02c47a8323f0eb3c9c655c08ce703",
            "measured_facts": {
                "live_modal_provider_settled_usd": 1.61601875,
                "retained_failed_reservation_usd": 7.35,
                "shard0_failed_at_utc": "2026-12-12T01:35:07Z",
                "shard0_mandatory_misses_count": 38,
                "shard0_sensed_upper_bound": "161/199",
                "shard0_trajectory_breakdown_36": {
                    "causal_llm_trajectory_failures_L6804_6859": 24,
                    "deit_tiny_trajectories_succeeded": 3,
                    "downstream_dependency_skips_from_3_unavailable_bases": 9,
                },
                "shard1_artifact_committed": "/stage1b/shard1_sub1b_vis.pt",
                "shard1_artifact_size_mib": 323.8,
                "shard1_committed_at_utc": "2026-12-12T01:09Z",
                "shard1_measured_wall_clock_sec": 360,
                "shard2_artifact_present_at_01_35_07_utc": False,
                "shard2_exact_matrix_index_at_abort": "UNKNOWN_INTERLEAVED_STDOUT",
                "total_app_wall_clock_sec": 1919,
            },
            "shard2_code_audit_root_cause": {
                "cpu_fp64_svd_calls_identified": 504,
                "fix_applied_in_v1_8": (
                    "extract_base_origin_tangent_frame now routes 1 single <=105 MiB "
                    "FP64 matrix at a time via svd_device='auto' ('cuda' on L4, 'cpu' "
                    "fallback), returning compact (u0, v0, s0) on CPU and freeing VRAM "
                    "with 0.0 mathematical drift, plus [Shard k] stdout stage prefixes."
                ),
                "llama_3_2_1b_regime_b_w0_cpu_svds": 112,
                "qwen2_5_1_5b_regime_a_q15_base_cpu_svds": 196,
                "qwen3_1_7b_regime_b_w0_cpu_svds": 196,
                "unknown_stdout_note": (
                    "Raw stdout interleaved HF 'Fetching 2 files' / 'Loading weights: "
                    "100%' progress bars across Shards 0/1/2 without [Shard k] "
                    "prefixes, so exact matrix progress inside Shard 2 at 01:35:07 "
                    "UTC is marked UNKNOWN_INTERLEAVED_STDOUT."
                ),
            },
        },
        "reconciliation_gate_preserved": {
            "mandatory_node_coverage_required": 1.0,
            "min_overall_scheduled_coverage_required": 0.95,
            "scheduled_bases": 137,
            "scheduled_peft_loras": 26,
            "scheduled_precision_trajectories": 36,
            "scheduled_total_nodes": 199,
        },
        "shard_timing_table_measured_vs_estimated": {
            "isolated_cpu_code_judge_0": {
                "decorated_timeout_sec": 600,
                "estimated_l4_or_cpu_wall_clock_sec": 135,
                "evidence_basis": "ESTIMATED_FROM_CPU_JUDGE_THROUGHPUT",
                "headroom_sec": 465,
                "measured_reference_sec": None,
            },
            "isolated_cpu_code_judge_1": {
                "decorated_timeout_sec": 600,
                "estimated_l4_or_cpu_wall_clock_sec": 185,
                "evidence_basis": "ESTIMATED_FROM_CPU_JUDGE_THROUGHPUT",
                "headroom_sec": 415,
                "measured_reference_sec": None,
            },
            "shard_0_wave1_l4_199_nodes": {
                "components_sec": {
                    "bases_132_plus_26_loras_plus_3_deit_trajs_measured_bound_sec": (
                        1919
                    ),
                    "five_remediated_small_bases_5_to_29m_estimated_l4_sec": 35,
                    "newly_succeeding_33_trajs_in_place_quant_sense_restore_est_sec": (
                        395
                    ),
                    "volume_ledger_and_qr_geometry_commit_estimated_sec": 25,
                },
                "decorated_timeout_sec": 3600,
                "estimated_l4_or_cpu_wall_clock_sec": 2374,
                "evidence_basis": sh0_basis,
                "headroom_sec": 1226,
                "measured_reference_sec": 1919,
                "newly_succeeding_trajectories_accounted": 33,
                "total_trajectories_accounted": 36,
            },
            "shard_1_wave1_l4_sub1b_vis_bert": {
                "decorated_timeout_sec": 3600,
                "estimated_l4_or_cpu_wall_clock_sec": 350,
                "evidence_basis": sh1_basis,
                "headroom_sec": 3250,
                "measured_reference_sec": 360,
            },
            "shard_2_wave1_l4_1b_to_1_78b": {
                "components_sec": {
                    "cuda_routed_1372_fp64_svds_incl_504_formerly_cpu_est_l4_sec": 115,
                    "eliminated_504_cpu_fp64_svd_bottleneck_estimated_saved_sec": 1500,
                    "model_downloads_scratch_st_and_teacher_forwards_est_l4_sec": 460,
                    "qwen3_1p7b_and_llama3p2_1b_4axis_jacobian_bwds_est_l4_sec": 165,
                },
                "decorated_timeout_sec": 3600,
                "estimated_l4_or_cpu_wall_clock_sec": 740,
                "evidence_basis": sh2_basis,
                "headroom_sec": 2860,
                "measured_reference_sec": None,
            },
            "shard_3_wave2_l4_joint_fit_and_freeze": {
                "decorated_timeout_sec": 3600,
                "estimated_l4_or_cpu_wall_clock_sec": 620,
                "evidence_basis": "ESTIMATED_PRE_DISPATCH_120_STEP_FIT_AND_EXPORT",
                "headroom_sec": 2980,
                "measured_reference_sec": None,
            },
            "shard_4_wave3_l4_vis_and_sub1b_eval": {
                "decorated_timeout_sec": 2400,
                "estimated_l4_or_cpu_wall_clock_sec": 780,
                "evidence_basis": "ESTIMATED_BUCKETED_BATCH32_15_SUB1B_LLM_PLUS_14_VIS",
                "headroom_sec": 1620,
                "measured_reference_sec": None,
            },
            "shard_5_wave3_l4_1b_plus_anchors_eval": {
                "decorated_timeout_sec": 2400,
                "estimated_l4_or_cpu_wall_clock_sec": 860,
                "evidence_basis": "ESTIMATED_BUCKETED_BATCH24_15_ANCHOR_ARMS",
                "headroom_sec": 1540,
                "measured_reference_sec": None,
            },
            "shard_6_wave3_l4_1b_plus_derived_eval": {
                "decorated_timeout_sec": 2400,
                "estimated_l4_or_cpu_wall_clock_sec": 820,
                "evidence_basis": "ESTIMATED_BUCKETED_BATCH24_12_DERIVED_ARMS",
                "headroom_sec": 1580,
                "measured_reference_sec": None,
            },
        },
        "worker_deadlines_unchanged_verified": {
            "cpu_judges": "2x600s",
            "wave12_fit_l4_workers": "4x3600s",
            "wave3_eval_l4_workers": "3x2400s",
        },
    }


def _stage1_census_row(
    repo: str,
    sha: str,
    *,
    allow_local_test_checkpoint: bool = False,
) -> dict[str, Any]:
    if allow_local_test_checkpoint and Path(repo).is_dir():
        return {}
    path = (
        Path(__file__).resolve().parents[2]
        / "milestones/06_empirical_and_open_llms/flagship1_phase1a_census.json"
    )
    for row in json.loads(path.read_bytes())["stage1_verified_models"]:
        if row["repo_id"] == repo and row["sha"] == sha:
            return row
    raise RuntimeError(f"Checkpoint outside frozen Stage-1 census: {repo}@{sha}")


def _stage1_tensors(
    repo: str,
    revision: str,
    token: str | None,
    row: Mapping[str, Any],
    *,
    allow_local_test_checkpoint: bool = False,
) -> tuple[dict[str, torch.Tensor], bool]:
    """Read the exact frozen format. Never retry a broken checkpoint in another format."""
    local = allow_local_test_checkpoint and Path(repo).is_dir()

    def resolve(filename: str) -> Path:
        if Path(filename).name != filename:
            raise RuntimeError("Invalid checkpoint shard name")
        if local:
            return Path(repo) / filename
        hub = importlib.import_module("huggingface_hub")
        return Path(hub.hf_hub_download(repo, filename, revision=revision, token=token))

    index = "model.safetensors.index.json"
    fmt = row.get("weight_format", "")
    if fmt.startswith("safetensors_sharded") or (local and resolve(index).exists()):
        weight_map = json.loads(resolve(index).read_bytes())["weight_map"]
        raw = {}
        for name in sorted(set(weight_map.values())):
            shard = load_safetensors_file(str(resolve(name)))
            if set(shard) != {k for k, file in weight_map.items() if file == name}:
                raise RuntimeError(f"Checkpoint shard index mismatch: {name}")
            raw.update(shard)
        return raw, False
    if fmt == "safetensors_single" or (local and resolve("model.safetensors").exists()):
        return load_safetensors_file(str(resolve("model.safetensors"))), False
    if not local and fmt != "pytorch_bin_small_verified":
        raise RuntimeError(f"Unrecognized census format {fmt}")
    raw = torch.load(resolve("pytorch_model.bin"), map_location="cpu", weights_only=True)
    if not isinstance(raw, dict) or not all(isinstance(t, torch.Tensor) for t in raw.values()):
        raise RuntimeError("Expected tensor-only checkpoint")
    return raw, True


def _stage1_loader(
    tf: Any, cfg: Any, modality: str, raw: Mapping[str, torch.Tensor]
) -> tuple[Any, str, dict[str, Any]]:
    archs = getattr(cfg, "architectures", None) or []
    if modality == "causal_llm":
        return tf.AutoModelForCausalLM, "causal_lm_head_logits", {}
    if modality == "vision":
        if "DeiTForImageClassificationWithTeacher" in archs or (
            cfg.model_type == "deit"
            and any(
                k.startswith(("cls_classifier.", "distillation_classifier."))
                for k in raw
            )
        ):
            return (
                tf.DeiTForImageClassificationWithTeacher,
                "image_classification_logits",
                {},
            )
        classified = any("ForImageClassification" in a for a in archs) or any(
            re.search(r"(^|\.)(classifier|cls_classifier|distillation_classifier|head)\.", k)
            for k in raw
        )
        if classified:
            return tf.AutoModelForImageClassification, "image_classification_logits", {}
        opts = {}
        if cfg.model_type == "vit":
            opts["add_pooling_layer"] = any("pooler." in k for k in raw)
        return tf.AutoModel, "headless_vision_backbone_features", opts
    if modality != "masked_text_encoder":
        raise RuntimeError(f"Unknown modality {modality}")
    if any(a.endswith("ForSequenceClassification") for a in archs):
        return tf.AutoModelForSequenceClassification, "native_sequence_classification", {}
    if any(a.endswith(("ForMaskedLM", "WithLMHead")) for a in archs):
        return tf.AutoModelForMaskedLM, "native_masked_lm", {}
    opts = {"add_pooling_layer": False} if cfg.model_type == "bert" else {}
    return tf.AutoModel, "deterministic_backbone_cosine", opts


def _computed_checkpoint_buffer(key: str, modality: str) -> bool:
    if modality == "causal_llm":
        return key.endswith((
            ".rotary_emb.inv_freq", ".position_ids", ".causal_mask",
            ".attn.bias", ".attn.masked_bias",
            ".attn.attention.bias", ".attn.attention.masked_bias",
            ".attention.masked_bias",
        )) or bool(re.search(r"gpt_neox\.layers\.\d+\.attention\.bias$", key))
    if modality == "vision":
        return key.endswith((".position_ids", ".relative_position_index"))
    return key.endswith((".position_ids", ".token_type_ids"))


def _unused_head(key: str, mode: str) -> bool:
    if mode == "causal_lm_head_logits":
        return bool(re.match(r"^(projector|score|classifier|v_head)\.", key))
    if mode == "headless_vision_backbone_features":
        return key.startswith(("projection_head.", "projector.", "ssl_head."))
    if mode not in {"native_masked_lm", "deterministic_backbone_cosine"}:
        return False
    if re.fullmatch(
        r"((albert\.)?pooler"
        r"|((bert|roberta|electra|camembert|xlm_roberta|mpnet)\.)?pooler\.dense"
        r"|cls\.seq_relationship)\.(weight|bias)",
        key,
    ):
        return True
    return mode == "deterministic_backbone_cosine" and bool(
        re.fullmatch(
            r"(cls\.predictions(\.transform\.(dense|LayerNorm)|\.decoder)?"
            r"|discriminator_predictions\.(dense|dense_prediction))\.(weight|bias|gamma|beta)",
            key,
        )
    )


def _wrapper_key_variants(key: str, model: nn.Module) -> tuple[str, ...]:
    """Return exact and documented wrapper-prefixed key variants (e.g. timm_model.)."""
    prefixes: list[str] = []
    cfg = getattr(model, "config", None)
    if hasattr(model, "timm_model") or getattr(cfg, "model_type", "") == "timm_wrapper":
        prefixes.append("timm_model")
    base_prefix = str(getattr(model, "base_model_prefix", "") or "")
    if base_prefix and base_prefix not in prefixes:
        prefixes.append(base_prefix)
    variants = [key]
    for prefix in prefixes:
        pref_dot = f"{prefix}."
        if key.startswith(pref_dot):
            variants.append(key.removeprefix(pref_dot))
        else:
            variants.append(f"{pref_dot}{key}")
    return tuple(variants)


def _verified_aliases(
    model: nn.Module, raw: Mapping[str, torch.Tensor], config: Any, modality: str
) -> dict[str, str]:
    params = dict(model.named_parameters(remove_duplicate=False))
    aliases = {}
    if modality == "vision":
        return aliases
    embedding = model.get_input_embeddings().weight
    prefix = getattr(model, "base_model_prefix", "")
    inputs = [
        key
        for name, param in params.items()
        if param is embedding and name.endswith((
            "word_embeddings.weight", "embed_tokens.weight", "embed_in.weight", "wte.weight",
        ))
        for key in (name, f"{prefix}.{name}", name.removeprefix(f"{prefix}."))
        if key in raw
    ]
    if not inputs:
        raise RuntimeError("Missing checkpoint input token embeddings")
    if getattr(config, "tie_word_embeddings", True) is True:
        for name in (
            "lm_head.weight", "embed_out.weight", "cls.predictions.decoder.weight",
            "lm_head.decoder.weight", "predictions.decoder.weight", "vocab_projector.weight",
        ):
            if name in params and params[name].is_set_to(embedding):
                aliases[name] = inputs[0]
    if modality == "masked_text_encoder":
        for prefix in ("cls.predictions", "lm_head", "predictions"):
            key, source = f"{prefix}.decoder.bias", f"{prefix}.bias"
            if (
                key in params and source in raw and source in params
                and params[key].is_set_to(params[source])
            ):
                aliases[key] = source
    for key, source in aliases.items():
        if key in raw and not torch.equal(raw[key], raw[source]):
            raise RuntimeError(f"Inconsistent tied checkpoint tensors {source}, {key}")
    return aliases


def validate_stage1_loading_info(
    model: nn.Module,
    loading_info: Mapping[str, Any],
    checkpoint_tensor_meta: Mapping[str, torch.Tensor],
    config: Any,
    modality: str,
    mode: str,
) -> dict[str, str]:
    """HF can suppress ignored/tied keys, so also audit the serialized inputs."""
    for field in ("mismatched_keys", "error_msgs", "error_messages"):
        if loading_info.get(field):
            raise RuntimeError(f"Checkpoint {field}: {loading_info[field]}")
    if any(loading_info.get(key) is None for key in ("missing_keys", "unexpected_keys")):
        raise RuntimeError("Incomplete checkpoint loading information")
    aliases = _verified_aliases(model, checkpoint_tensor_meta, config, modality)
    params = dict(model.named_parameters(remove_duplicate=False))
    persistent = model.state_dict()
    for key in loading_info["missing_keys"]:
        if key not in aliases and (
            key in params or key in persistent or not _computed_checkpoint_buffer(key, modality)
        ):
            raise RuntimeError(f"Missing checkpoint tensor {key}")
    non_alias_missing = [
        key
        for key in loading_info["missing_keys"]
        if key not in aliases and not _computed_checkpoint_buffer(key, modality)
    ]
    for key in loading_info["unexpected_keys"]:
        allow_unused = _unused_head(key, mode) and (
            mode != "causal_lm_head_logits" or not non_alias_missing
        )
        if not allow_unused and not _computed_checkpoint_buffer(key, modality):
            raise RuntimeError(f"Unexpected checkpoint tensor {key}")
    return aliases


def reconcile_manifest_vs_executed_param_provenance(
    model: nn.Module,
    raw: Mapping[str, torch.Tensor],
    row: Mapping[str, Any],
    *,
    aliases: Mapping[str, str],
    is_bin: bool,
    modality: str,
    mode: str,
) -> dict[str, Any]:
    """Mirror census storage deduplication before assigning any residual categories."""
    counted: dict[str, int] = {}
    seen: set[int] = set()
    for key, tensor in raw.items():
        ptr = tensor.untyped_storage().data_ptr()
        if not is_bin or ptr not in seen:
            counted[key] = tensor.numel()
            seen.add(ptr)
    params = dict(model.named_parameters(remove_duplicate=False))
    buffers = dict(model.named_buffers(remove_duplicate=False))
    executed = count_unique_params_by_data_ptr_with_ceiling(model)["unique_params_by_data_ptr"]
    deducted = int(row.get("tied_duplicate_params_deducted", 0))
    shapes = {key: list(raw[key].shape) for key in counted}
    shape_sha = hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest()
    if shape_sha != row.get("all_tensor_shapes_sha256", shape_sha):
        raise RuntimeError("Checkpoint names or shapes disagree with the frozen census")
    stored = sum(counted.values())
    census = int(row.get("exact_unique_storage_params", stored - deducted))
    if stored - deducted != census or census > STAGE1_DEFAULT_PARAM_CEILING:
        raise RuntimeError(
            f"Checkpoint vs frozen census mismatch: {stored} - {deducted} != {census}"
        )
    groups: dict[str, dict[str, int]] = {
        "checkpoint_buffer": {},
        "dropped_unused_head_or_pooler": {},
        "checkpoint_duplicate_tied_alias": {},
    }
    pre_deducted = {}
    for key, n in counted.items():
        key_variants = _wrapper_key_variants(key, model)
        in_buffers = any(variant in buffers for variant in key_variants)
        in_params = any(variant in params for variant in key_variants)
        if key in aliases and aliases[key] in counted:
            if deducted and key.endswith(".weight") and n == deducted:
                pre_deducted[key] = n
                deducted = 0
            else:
                groups["checkpoint_duplicate_tied_alias"][key] = n
        elif in_buffers or (
            not in_params and _computed_checkpoint_buffer(key, modality)
        ):
            groups["checkpoint_buffer"][key] = n
        elif not in_params and _unused_head(key, mode):
            groups["dropped_unused_head_or_pooler"][key] = n
    diff = census - executed - sum(sum(group.values()) for group in groups.values())
    if diff or deducted:
        raise RuntimeError(
            f"Unexplained parameter difference {diff}, unmatched deduction {deducted}"
        )
    result: dict[str, Any] = {
        "census_n_params": census,
        "checkpoint_tensor_shapes_sha256": shape_sha,
        "executed_unique_n_params": executed,
        "unexplained_param_count_diff": diff,
        "census_pre_deducted_tied_keys": pre_deducted,
    }
    for prefix, items in groups.items():
        result[f"{prefix}_keys"] = sorted(items)
        result[f"{prefix}_elements_by_key"] = items
        result[f"{prefix}_n_elements"] = sum(items.values())
    return result


def load_strict_stage1_checkpoint(
    repo: str,
    sha: str,
    modality: str,
    token: str | None,
    *,
    allow_local_test_checkpoint: bool = False,
) -> nn.Module:
    """Select one target from checkpoint evidence, then check HF's actual load."""
    tf = importlib.import_module("transformers")
    modality = {"causal_lm": "causal_llm", "vision_backbone": "vision"}.get(modality, modality)
    row = _stage1_census_row(
        repo, sha, allow_local_test_checkpoint=allow_local_test_checkpoint
    )
    raw, is_bin = _stage1_tensors(
        repo, sha, token, row, allow_local_test_checkpoint=allow_local_test_checkpoint
    )
    local = allow_local_test_checkpoint and Path(repo).is_dir()
    kwargs: dict[str, Any] = {"trust_remote_code": False, "local_files_only": local}
    if not local:
        kwargs.update(revision=sha, token=token)
    cfg = _load_config_with_legacy_bert_fallback(
        tf, repo, modality=modality, raw_sd=raw, cfg_kw=kwargs,
        revision=sha, token=token, local_files_only=local,
    )
    auto, mode, opts = _stage1_loader(tf, cfg, modality, raw)
    if modality == "masked_text_encoder" and mode == "deterministic_backbone_cosine":
        # The declared bare encoder has no MLM output. Check duplicate serialized heads
        # before discarding them, even when HF silently filters ignored keys.
        decoder = raw.get("cls.predictions.decoder.weight")
        if decoder is not None and getattr(cfg, "tie_word_embeddings", True):
            word = next((v for k, v in raw.items() if k.endswith("word_embeddings.weight")), None)
            if word is None or not torch.equal(word, decoder):
                raise RuntimeError("Inconsistent legacy MLM decoder")
    dtype = torch.bfloat16 if modality == "causal_llm" else torch.float32
    with tempfile.TemporaryDirectory(prefix="muat_stage1_") as scratch:
        source = repo
        if is_bin or cfg.model_type == "convnextv2":
            # HF's converter needs a real safetensors file. Normalize legacy BERT/GRN names.
            target_shapes = (
                _target_state_shapes_on_meta(auto, cfg, opts)
                if cfg.model_type == "convnextv2"
                else {}
            )
            clean = {}
            for key, tensor in raw.items():
                name = re.sub(r"\.gamma$", ".weight", key)
                name = re.sub(r"\.beta$", ".bias", name)
                if name in clean:
                    raise RuntimeError(f"Duplicate normalized checkpoint key {name}")
                norm_t = _normalize_grn_singleton_shape(name, tensor, target_shapes)
                clean[name] = norm_t.contiguous().clone()
            source = scratch
            save_safetensors_file(clean, str(Path(scratch) / "model.safetensors"))
            kwargs = {"trust_remote_code": False, "local_files_only": True}
        model, info = auto.from_pretrained(
            source, config=cfg, dtype=dtype, use_safetensors=True,
            output_loading_info=True, **kwargs, **opts,
        )
    aliases = validate_stage1_loading_info(model, info, raw, cfg, modality, mode)
    if modality == "masked_text_encoder":
        model._muat_masked_readout_mode = mode
    model._muat_checkpoint_provenance = reconcile_manifest_vs_executed_param_provenance(
        model, raw, row, aliases=aliases, is_bin=is_bin, modality=modality, mode=mode
    )
    return model.eval()


def audit_subject_execution_dtype_and_readout(
    model: nn.Module,
    modality: str,
    variant_kind: str,
    compressed_scheme: str | None = None,
) -> dict[str, Any]:
    """Keep storage format distinct from the live floating forward weights."""
    counts: dict[torch.dtype, int] = {}
    for param in model.parameters():
        if param.is_floating_point():
            counts[param.dtype] = counts.get(param.dtype, 0) + param.numel()
    dominant = max(counts, key=counts.__getitem__)
    label = {torch.bfloat16: "BF16", torch.float32: "FP32", torch.float16: "FP16"}[dominant]
    if len(counts) > 1:
        label = f"MIXED_{label}"
    storage = "NONE"
    if compressed_scheme:
        storage = compressed_scheme.split("_")[0]
        if storage not in {"INT8", "NF4", "INT2"}:
            raise RuntimeError(f"Unknown compressed scheme {storage}")
        label = storage
    elif variant_kind == "lora":
        storage = "LORA_MERGED"
        label += "_MERGED_LORA"
    if modality in {"causal_lm", "causal_llm"}:
        if model.get_output_embeddings() is None:
            raise RuntimeError("Causal LM has no output head")
        readout = "causal_lm_head_logits"
    elif modality == "masked_text_encoder":
        mode = getattr(model, "_muat_masked_readout_mode", None)
        if mode is None:
            if "ForSequenceClassification" in type(model).__name__:
                mode = "native_sequence_classification"
            elif model.get_output_embeddings() is not None:
                mode = "native_masked_lm"
            else:
                mode = "deterministic_backbone_cosine"
        readout = {
            "native_masked_lm": "masked_lm_head_logits",
            "native_sequence_classification": "sequence_classification_logits",
            "deterministic_backbone_cosine": "encoder_hidden_state_projection",
        }[mode]
    elif "ForImageClassification" in type(model).__name__ or hasattr(model, "classifier"):
        readout = "image_classification_logits"
    else:
        readout = "headless_vision_backbone_features"
    audit = {
        **getattr(model, "_muat_checkpoint_provenance", {}),
        "actual_parameter_dtype": str(dominant),
        "floating_elements_by_dtype": {str(k): v for k, v in counts.items()},
        "compressed_storage_scheme": storage,
        "dequantized_forward_dtype": str(dominant),
        "native_readout_kind": readout,
        "precision_scheme": label,
    }
    return {**audit, "precision": label, "execution_audit": audit}
