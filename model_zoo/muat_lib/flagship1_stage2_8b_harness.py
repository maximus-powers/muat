"""Flagship 1 Stage-2 (MUAT-8B) 3B-8B Harness, Streaming, VRAM, & Eval Prep (v1.8).

Provides deterministic, fail-closed Stage-2 preparation primitives strictly
orthogonal to Stage-1 modules:
  1. 3B-8B Full-Weight Checkpoint Census Schema, Explicit `head_dim` & Actual
     Per-Key `(d_out, d_in)` Shape Verification, `.safetensors` Header vs
     `metadata.total_size` Padding Audit, & Latent Out-of-Roster Parent
     Union-Find Transitive Closure (`0` Cross-Fold Leakage Proof).
  2. Multi-Shard `model.safetensors.index.json` Per-Shard `weight_map` &
     Mandatory Byte-Digest (`expected_index_sha256` / `expected_shard_sha256`)
     Validator, `SharedShardWriterMemoryBudget` (`4 x 0.50 = 2.00 GiB`),
     1-Model-at-a-Time Streaming FP64 Balanced SVD (`svd_device="auto"`), &
     Sequentialized `<= 6` FP64-Matrix 4-Arm Merge Sinks.
  3. All-59-Model Deterministic `A100-80GB` & `L40S-48GB` VRAM, Exact 3-Phase
     Live Host-RAM (`< 18.0 GiB` with `<= 64 MiB` Chunked Reload Overhead),
     `24 GiB` (`24576 MiB`, `$0.380448/hr <= $0.40/hr`) CPU Judge/Export Worker,
     Refreshed `$49.249281` Ledger Baseline (`$14.4836 + $13.0008 = $27.4844`),
     & Preserved FP32 Rotary Buffers (`inv_freq` / cos-sin caches) on BF16 Reload.
  4. Canonical Row Serialization/Digests Binding `option_domain`, `num_choices`,
     `prefix_code`, `prompt_rendering_policy`, `test_payload`, & `gold_target`,
     Stage-1 (`2d420a4`) 640-Row Schema Adapter, Explicit `test_code` +
     `prefix_code` Parser, & Per-Item Isolated Subprocess Execution.
  5. Two-Phase Cryptographically Chained Freeze (`Freeze-2A` -> `Gate-2A` ->
     `Freeze-2B` -> `Gate-2B`) with Mandatory Real Tensor/Safetensors Weight
     Materialization, External transactional study and panel custody,
     Strict Zero-`gold_target`-Touch Pre-Validation, Internal Frozen Binary
     `{0, 1}` Grader Bundle, & Exact Stage-1 (`langdetect==1.0.9`) `IFEval` Parity.
"""
from __future__ import annotations

import ast
import concurrent.futures
import contextlib
import fcntl
import fractions
import gc
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar, Protocol, Self

import numpy as np
import torch
from langdetect import DetectorFactory, detect
from langdetect.lang_detect_exception import LangDetectException
from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors_file
from tokenizers import AddedToken, Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedTokenizerFast,
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from model_zoo.muat_lib.harness.billing_guard import BatchReservationSpec

PHASE1A_CENSUS_REF_SHA256 = (
    "c4726c2b56df1bb4b0350a17f89b4b7568795de3e35ff0f60bcf88cb91cd92b4"
)
PINNED_HISTORICAL_MANIFEST_V1_SHA256 = (
    "396aedc7aba8ccd02e5852ef679fbf3caa639e7908e5641ecb5589e4d5411f21"
)
PINNED_HISTORICAL_CPU_RECEIPT_V1_SHA256 = (
    "8cc3d2d2e2cdee805c969963e0793c7d9768fe5289b015f93014fe3ef77e5824"
)
PINNED_HISTORICAL_MANIFEST_V1_1_SHA256 = (
    "8854eda15786bbf1f7d4e8d12e161f4a5c9a8fe3b54e11894f805511d8d0a269"
)
PINNED_HISTORICAL_CPU_RECEIPT_V1_1_SHA256 = (
    "62bf6f86ccf79d09d5ea2ba907f557d157b7d4b63ef2a9a83a14d92d817e2127"
)
PINNED_HISTORICAL_MANIFEST_V1_2_SHA256 = (
    "da4b2634488d320fb90d6ad203782e1b75616f6f3893931e3eae32336ee91a1f"
)
PINNED_HISTORICAL_CPU_RECEIPT_V1_2_SHA256 = (
    "8790cc313ccbc8d97ffa468457cbb70efd87041f27bc25b2c18e0e2fc0958e3b"
)
PINNED_HISTORICAL_MANIFEST_V1_3_SHA256 = (
    "fd8c69644fbdd4670730f9b68ab427b334756a30c1b8a13516e38de2ee810091"
)
PINNED_HISTORICAL_CPU_RECEIPT_V1_3_SHA256 = (
    "bd2ebcc57fcb1ac4f51acbea39c1fad0cb30cccdf31497216f84f504ccaf337d"
)
ACCEPTED_V1_1_CENSUS_TRUNK_DIGEST_SHA256 = (
    "81f5ff537eb7bf453e402c8be8e1839ef5fa9b2cd4fdda7d82c32ae90ead1e0d"
)
STAGE1B_REFERENCE_COMMIT_SHA = "2d420a4aedc02c47a8323f0eb3c9c655c08ce703"

STAGE2_MIN_UNIQUE_PARAMS = 2_000_000_001
STAGE2_MAX_UNIQUE_PARAMS = 9_000_000_000
STAGE2_MIN_FULL_WEIGHT_SUBJECTS = 45

MATRIX_NDIM = 2
MIN_MULTI_SHARD_COUNT = 2
SHA1_HEX_LEN = 40
SHA256_HEX_LEN = 64
INT8_MAX_Q = 127
SVD_NORM_EPS = 1e-12
FP64_ENVELOPE_TOL = 1e-6
VRAM_BOUND_EPS = 1e-9
RELOAD_LOGIT_ABS_TOL = 1e-5
MIN_EDITED_LOGIT_SHIFT = 1e-3
F5_CLAMP_ERR_MULTIPLIER = 5.0
F5_REL_ERR_FLOOR = 1e-6
HIGH_NORM_STRESS_THRESHOLD = 0.25

HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

CANONICAL_TRUNK_PROJECTIONS: tuple[str, ...] = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)

SUPPORTED_STAGE2_MODEL_TYPES: tuple[str, ...] = (
    "qwen3",
    "qwen2",
    "llama",
    "mistral",
    "olmo2",
)

SAFETENSORS_DTYPE_BYTES: dict[str, int] = {
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "F64": 8,
    "I8": 1,
    "U8": 1,
    "I16": 2,
    "I32": 4,
    "I64": 8,
    "BOOL": 1,
}

# Hyper-TANGENT 8B Matrix Descriptor Upper Envelopes (0 saturation/clipping)
STAGE2_DESCRIPTOR_MAX_D_MODEL = 4096
STAGE2_DESCRIPTOR_MAX_D_FF = 23040
STAGE2_DESCRIPTOR_MAX_LAYERS = 64

# Hard VRAM, Sequence Budget, Writer Buffer, & Host-RAM Ceilings
STAGE2_GPU_TOTAL_VRAM_GIB = 80.0
L40S_48GB_TOTAL_VRAM_GIB = 48.0
STAGE2_PEAK_VRAM_CEILING_GIB = 38.0
STAGE2_MIN_VRAM_HEADROOM_GIB = 42.0
STAGE2_LOGIT_SLAB_CEILING_GIB = 2.40
STAGE2_FP64_MAX_SINGLE_MATRIX_MIB = 592.0  # 18944 * 4096 * 8 / 1024^2
STAGE2_HOST_RAM_SINGLE_MODEL_STREAM_CEILING_GIB = 18.0
DEFAULT_SINGLE_WRITER_MAX_BUFFER_BYTES = 512 * 1024**2  # 0.50 GiB
DEFAULT_SHARED_WRITER_MAX_TOTAL_BUFFER_BYTES = 2 * 1024**3  # 2.00 GiB (4 x 0.50 GiB)
FOUR_CONCURRENT_MERGE_WRITERS = 4
PEAK_CONCURRENT_FP64_MERGE_MATRICES = 6  # w0_64 + 2 deltas + 3 active working matrices
PEAK_CONCURRENT_FULL_BF16_MODELS = 1
RELOAD_STREAM_CHUNK_ELEMS = 2_097_152  # 8 MiB FP32 per chunk (< 32 MiB temporaries)
MAX_RELOAD_EXTRA_BYTES_ABOVE_BF16_MODEL = 64 * 1024 * 1024  # 64 MiB hard ceiling
HOST_PYTHON_SAFETENSORS_OVERHEAD_GIB = 0.50
DEFAULT_EXPORT_PROBE_TOKEN_COUNT = 23
STAGE2_EVAL_PROMPT_TOKEN_BUDGET = 1024
STAGE2_EVAL_MAX_NEW_TOKENS_CAP = 1024
STAGE2_EVAL_SEQ_LEN_BUDGET = (
    STAGE2_EVAL_PROMPT_TOKEN_BUDGET + STAGE2_EVAL_MAX_NEW_TOKENS_CAP
)  # 2048

# Published Modal Pricing (https://modal.com/pricing), Decorator Specs, & $100 Cap
A100_80GB_PUBLISHED_USD_PER_SEC = 0.000747
L40S_48GB_PUBLISHED_USD_PER_SEC = 0.000553
H100_80GB_PUBLISHED_USD_PER_SEC = 0.001097
MODAL_CPU_CORE_PUBLISHED_USD_PER_SEC = 0.0000131
MODAL_MEMORY_GIB_PUBLISHED_USD_PER_SEC = 0.00000222
SECONDS_PER_HOUR = 3600.0
A100_80GB_GPU_USD_PER_HR = round(A100_80GB_PUBLISHED_USD_PER_SEC * SECONDS_PER_HOUR, 6)
L40S_48GB_GPU_USD_PER_HR = round(L40S_48GB_PUBLISHED_USD_PER_SEC * SECONDS_PER_HOUR, 6)
H100_80GB_GPU_USD_PER_HR = round(H100_80GB_PUBLISHED_USD_PER_SEC * SECONDS_PER_HOUR, 6)
GPU_HOST_CPU_RAM_OVERHEAD_USD_PER_HR = 0.25
CPU_JUDGE_4CPU_USD_PER_HR = 0.40
STAGE2_CPU_JUDGE_EXPORT_WORKER_CPU_CORES = 4.0
STAGE2_CPU_JUDGE_EXPORT_WORKER_MEMORY_MIB = 24576
STAGE2_CPU_JUDGE_EXPORT_PUBLISHED_RATE_USD_PER_HR = 0.380448
MODAL_CONTAINER_OVERHEAD_SEC = 30.0
ACTIVE_PROJECT_BILLING_GUARD_CAP_USD = 50.00
PROJECT_ABSOLUTE_CEILING_USD = 100.00
PRE_STAGE2_EFFECTIVE_OBLIGATIONS_USD = 49.249281
STAGE2_PREP_BASELINE_SPENT_SNAPSHOT_USD = 0.714440
STAGE2_PREP_STUDY_SUBCAP_SNAPSHOT_USD = 0.950000
STAGE2_PREP_REMAINING_SUBCAP_SNAPSHOT_USD = 0.235560
PRE_STAGE2_STAGE1B_V18_RESERVATION_USD = 7.35
PRE_STAGE2_REVIEWS_RESERVE_USD = 0.781111
PRE_STAGE2_TOTAL_BASELINE_USD = round(
    PRE_STAGE2_EFFECTIVE_OBLIGATIONS_USD
    + PRE_STAGE2_STAGE1B_V18_RESERVATION_USD
    + PRE_STAGE2_REVIEWS_RESERVE_USD, 6
)
GATE_2A_HARD_RESERVATION_CEILING_USD = 14.4836
GATE_2B_HARD_RESERVATION_CEILING_USD = 13.0008
STAGE2_COMBINED_HARD_RESERVATION_CEILING_USD = 27.4844
STAGE2_MAX_PERMITTED_COMBINED_RESERVATION_USD = 28.00
BUDGET_SUM_ABS_TOL = 1e-6

# Canonical out-of-roster / mirror lineage alias bridges (all lowercase)
CANONICAL_OUT_OF_ROSTER_LINEAGE_BRIDGES: tuple[tuple[str, str], ...] = (
    ("meta-llama/meta-llama-3.1-8b", "nousresearch/meta-llama-3.1-8b"),
    ("meta-llama/llama-3.1-8b", "meta-llama/meta-llama-3.1-8b"),
    ("meta-llama/llama-3.1-8b-instruct", "meta-llama/meta-llama-3.1-8b"),
    ("meta-llama/meta-llama-3.1-8b-instruct", "meta-llama/meta-llama-3.1-8b"),
    ("nousresearch/meta-llama-3.1-8b-instruct", "nousresearch/meta-llama-3.1-8b"),
    ("allenai/olmo-2-1124-7b-sft", "allenai/olmo-2-1124-7b"),
    ("allenai/olmo-2-1124-7b-dpo", "allenai/olmo-2-1124-7b"),
    ("qwen/qwen2.5-7b-instruct", "qwen/qwen2.5-7b"),
    ("qwen/qwen3-8b", "qwen/qwen3-8b-base"),
    ("qwen/qwen3-4b", "qwen/qwen3-4b-base"),
)


class SealedEvalAccessViolationError(RuntimeError):
    """Raised fail-closed on unauthorized pre-freeze or repeated sealed access."""


class Stage2ContractViolationError(ValueError):
    """Raised fail-closed on Stage-2 schema, bijection, VRAM, or AST breaches."""


def resolve_explicit_head_dim(cfg: Mapping[str, Any]) -> int:
    """Resolve explicit `head_dim` from HF config without assuming `d_model // H`."""
    raw_head_dim = cfg.get("head_dim")
    if raw_head_dim is not None and int(raw_head_dim) > 0:
        return int(raw_head_dim)
    hidden_size = int(cfg["hidden_size"])
    num_heads = int(cfg["num_attention_heads"])
    if hidden_size <= 0 or num_heads <= 0 or hidden_size % num_heads != 0:
        raise Stage2ContractViolationError(
            f"Invalid hidden_size={hidden_size}, num_attention_heads={num_heads}"
        )
    return hidden_size // num_heads


@dataclass(frozen=True)
class Stage2ArchSpec:
    """Exact architectural geometry of a 3B-8B causal LM (explicit `head_dim`)."""

    name: str
    repo_id: str
    model_type: str
    family_group: str
    unique_params: int
    num_hidden_layers: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    vocab_size: int
    tie_word_embeddings: bool
    has_native_qk_norm: bool
    explicit_head_dim: int | None = None

    @property
    def head_dim(self) -> int:
        """Exact per-head dimension (respects explicit `config['head_dim']`)."""
        if self.explicit_head_dim is not None and self.explicit_head_dim > 0:
            return self.explicit_head_dim
        return self.hidden_size // self.num_attention_heads

    @property
    def q_proj_out_dim(self) -> int:
        """Exact `q_proj` output / `o_proj` input dimension (`H_q * head_dim`)."""
        return self.num_attention_heads * self.head_dim

    @property
    def kv_proj_out_dim(self) -> int:
        """Exact `k_proj` / `v_proj` output dimension (`H_kv * head_dim`)."""
        return self.num_key_value_heads * self.head_dim

    @property
    def trunk_projection_count(self) -> int:
        """Exact count of canonical 2D linear trunk projections (`7 * L`)."""
        return self.num_hidden_layers * len(CANONICAL_TRUNK_PROJECTIONS)

    @property
    def native_qk_norm_count(self) -> int:
        """Count of native `q_norm` + `k_norm` RMSNorm weights (`2 * L` if enabled)."""
        return (2 * self.num_hidden_layers) if self.has_native_qk_norm else 0

    def expected_projection_shapes(self) -> dict[str, tuple[int, int]]:
        """Expected `(d_out, d_in)` shapes for each of the 7 canonical projections."""
        return {
            "self_attn.q_proj": (self.q_proj_out_dim, self.hidden_size),
            "self_attn.k_proj": (self.kv_proj_out_dim, self.hidden_size),
            "self_attn.v_proj": (self.kv_proj_out_dim, self.hidden_size),
            "self_attn.o_proj": (self.hidden_size, self.q_proj_out_dim),
            "mlp.gate_proj": (self.intermediate_size, self.hidden_size),
            "mlp.up_proj": (self.intermediate_size, self.hidden_size),
            "mlp.down_proj": (self.hidden_size, self.intermediate_size),
        }


def build_arch_spec_from_model_record(rec: Mapping[str, Any]) -> Stage2ArchSpec:
    """Build a `Stage2ArchSpec` from a verified Stage-2 census model record."""
    exp_hd = resolve_explicit_head_dim(rec)
    return Stage2ArchSpec(
        name=str(rec.get("name") or rec["repo_id"]),
        repo_id=str(rec["repo_id"]),
        model_type=str(rec["model_type"]),
        family_group=str(rec["family_group"]),
        unique_params=int(rec["exact_unique_storage_params"]),
        num_hidden_layers=int(rec["num_hidden_layers"]),
        hidden_size=int(rec["hidden_size"]),
        intermediate_size=int(rec["intermediate_size"]),
        num_attention_heads=int(rec["num_attention_heads"]),
        num_key_value_heads=int(rec["num_key_value_heads"]),
        vocab_size=int(rec["vocab_size"]),
        tie_word_embeddings=bool(rec["tie_word_embeddings"]),
        has_native_qk_norm=bool(rec["has_native_qk_norm"]),
        explicit_head_dim=exp_hd,
    )


FLAGSHIP_8B_ARCH_SPECS: tuple[Stage2ArchSpec, ...] = (
    Stage2ArchSpec(
        name="Qwen3-8B",
        repo_id="Qwen/Qwen3-8B",
        model_type="qwen3",
        family_group="qwen3",
        unique_params=8_190_735_360,
        num_hidden_layers=36,
        hidden_size=4096,
        intermediate_size=12288,
        num_attention_heads=32,
        num_key_value_heads=8,
        vocab_size=151936,
        tie_word_embeddings=False,
        has_native_qk_norm=True,
        explicit_head_dim=128,
    ),
    Stage2ArchSpec(
        name="Qwen3-4B",
        repo_id="Qwen/Qwen3-4B",
        model_type="qwen3",
        family_group="qwen3",
        unique_params=4_022_468_096,
        num_hidden_layers=36,
        hidden_size=2560,
        intermediate_size=9728,
        num_attention_heads=32,
        num_key_value_heads=8,
        vocab_size=151936,
        tie_word_embeddings=True,
        has_native_qk_norm=True,
        explicit_head_dim=128,
    ),
    Stage2ArchSpec(
        name="Qwen2.5-7B",
        repo_id="Qwen/Qwen2.5-7B",
        model_type="qwen2",
        family_group="qwen2_5",
        unique_params=7_615_616_512,
        num_hidden_layers=28,
        hidden_size=3584,
        intermediate_size=18944,
        num_attention_heads=28,
        num_key_value_heads=4,
        vocab_size=152064,
        tie_word_embeddings=False,
        has_native_qk_norm=False,
        explicit_head_dim=128,
    ),
    Stage2ArchSpec(
        name="Llama-3.1-8B",
        repo_id="NousResearch/Meta-Llama-3.1-8B",
        model_type="llama",
        family_group="llama3_8b",
        unique_params=8_030_261_248,
        num_hidden_layers=32,
        hidden_size=4096,
        intermediate_size=14336,
        num_attention_heads=32,
        num_key_value_heads=8,
        vocab_size=128256,
        tie_word_embeddings=False,
        has_native_qk_norm=False,
        explicit_head_dim=128,
    ),
    Stage2ArchSpec(
        name="OLMo-2-1124-7B",
        repo_id="allenai/OLMo-2-1124-7B",
        model_type="olmo2",
        family_group="olmo2",
        unique_params=7_298_617_344,
        num_hidden_layers=32,
        hidden_size=4096,
        intermediate_size=11008,
        num_attention_heads=32,
        num_key_value_heads=32,
        vocab_size=100352,
        tie_word_embeddings=False,
        has_native_qk_norm=True,
        explicit_head_dim=128,
    ),
    Stage2ArchSpec(
        name="DeepSeek-Coder-6.7B",
        repo_id="deepseek-ai/deepseek-coder-6.7b-base",
        model_type="llama",
        family_group="deepseek_coder",
        unique_params=6_740_512_768,
        num_hidden_layers=32,
        hidden_size=4096,
        intermediate_size=11008,
        num_attention_heads=32,
        num_key_value_heads=32,
        vocab_size=32256,
        tie_word_embeddings=False,
        has_native_qk_norm=False,
        explicit_head_dim=128,
    ),
    Stage2ArchSpec(
        name="Mistral-7B-v0.3",
        repo_id="mistralai/Mistral-7B-v0.3",
        model_type="mistral",
        family_group="mistral",
        unique_params=7_248_023_552,
        num_hidden_layers=32,
        hidden_size=4096,
        intermediate_size=14336,
        num_attention_heads=32,
        num_key_value_heads=8,
        vocab_size=32768,
        tie_word_embeddings=False,
        has_native_qk_norm=False,
        explicit_head_dim=128,
    ),
    Stage2ArchSpec(
        name="Falcon3-7B",
        repo_id="tiiuae/Falcon3-7B-Base",
        model_type="llama",
        family_group="falcon3",
        unique_params=7_455_550_464,
        num_hidden_layers=28,
        hidden_size=3072,
        intermediate_size=23040,
        num_attention_heads=12,
        num_key_value_heads=4,
        vocab_size=131072,
        tie_word_embeddings=False,
        has_native_qk_norm=False,
        explicit_head_dim=256,
    ),
)

# Curated candidate roster spanning 7 macro families (ungated verified live via HF API)
CURATED_STAGE2_3B_8B_CANDIDATES: tuple[dict[str, str], ...] = (
    # 1. Qwen3 4B & 8B crown family (native q_norm/k_norm; 4B has head_dim=128 != 80)
    {
        "repo_id": "Qwen/Qwen3-8B",
        "family_group": "qwen3",
        "lineage_root": "Qwen/Qwen3-8B-Base",
        "role_tag": "stage2_8b_crown_qwen3",
    },
    {
        "repo_id": "Qwen/Qwen3-8B-Base",
        "family_group": "qwen3",
        "lineage_root": "Qwen/Qwen3-8B-Base",
        "role_tag": "stage2_8b_crown_qwen3_base",
    },
    {
        "repo_id": "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
        "family_group": "qwen3",
        "lineage_root": "Qwen/Qwen3-8B-Base",
        "role_tag": "stage2_8b_qwen3_r1_distill",
    },
    {
        "repo_id": "Qwen/Qwen3-4B",
        "family_group": "qwen3",
        "lineage_root": "Qwen/Qwen3-4B-Base",
        "role_tag": "stage2_4b_qwen3",
    },
    {
        "repo_id": "Qwen/Qwen3-4B-Base",
        "family_group": "qwen3",
        "lineage_root": "Qwen/Qwen3-4B-Base",
        "role_tag": "stage2_4b_qwen3_base",
    },
    {
        "repo_id": "Qwen/Qwen3-4B-Instruct-2507",
        "family_group": "qwen3",
        "lineage_root": "Qwen/Qwen3-4B-Base",
        "role_tag": "stage2_4b_qwen3_instruct",
    },
    {
        "repo_id": "Qwen/Qwen3-4B-Thinking-2507",
        "family_group": "qwen3",
        "lineage_root": "Qwen/Qwen3-4B-Base",
        "role_tag": "stage2_4b_qwen3_thinking",
    },
    # 2. Qwen2.5-7B specialist ecosystem & 3B bridge rung
    {
        "repo_id": "Qwen/Qwen2.5-7B",
        "family_group": "qwen2_5",
        "lineage_root": "Qwen/Qwen2.5-7B",
        "role_tag": "stage2_7b_qwen2p5_base",
    },
    {
        "repo_id": "Qwen/Qwen2.5-7B-Instruct",
        "family_group": "qwen2_5",
        "lineage_root": "Qwen/Qwen2.5-7B",
        "role_tag": "stage2_7b_qwen2p5_instruct",
    },
    {
        "repo_id": "Qwen/Qwen2.5-7B-Instruct-1M",
        "family_group": "qwen2_5",
        "lineage_root": "Qwen/Qwen2.5-7B",
        "role_tag": "stage2_7b_qwen2p5_longctx",
    },
    {
        "repo_id": "Qwen/Qwen2.5-Coder-7B",
        "family_group": "qwen2_5",
        "lineage_root": "Qwen/Qwen2.5-7B",
        "role_tag": "stage2_7b_qwen2p5_coder_base",
    },
    {
        "repo_id": "Qwen/Qwen2.5-Coder-7B-Instruct",
        "family_group": "qwen2_5",
        "lineage_root": "Qwen/Qwen2.5-7B",
        "role_tag": "stage2_7b_qwen2p5_coder_instruct",
    },
    {
        "repo_id": "Qwen/Qwen2.5-Math-7B",
        "family_group": "qwen2_5",
        "lineage_root": "Qwen/Qwen2.5-7B",
        "role_tag": "stage2_7b_qwen2p5_math_base",
    },
    {
        "repo_id": "Qwen/Qwen2.5-Math-7B-Instruct",
        "family_group": "qwen2_5",
        "lineage_root": "Qwen/Qwen2.5-7B",
        "role_tag": "stage2_7b_qwen2p5_math_instruct",
    },
    {
        "repo_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        "family_group": "qwen2_5",
        "lineage_root": "Qwen/Qwen2.5-7B",
        "role_tag": "stage2_7b_qwen2p5_r1_distill",
    },
    {
        "repo_id": "open-thoughts/OpenThinker-7B",
        "family_group": "qwen2_5",
        "lineage_root": "Qwen/Qwen2.5-7B",
        "role_tag": "stage2_7b_qwen2p5_community_reasoning",
    },
    {
        "repo_id": "open-thoughts/OpenThinker2-7B",
        "family_group": "qwen2_5",
        "lineage_root": "Qwen/Qwen2.5-7B",
        "role_tag": "stage2_7b_qwen2p5_community_reasoning",
    },
    {
        "repo_id": "open-r1/OpenR1-Qwen-7B",
        "family_group": "qwen2_5",
        "lineage_root": "Qwen/Qwen2.5-7B",
        "role_tag": "stage2_7b_qwen2p5_community_reasoning",
    },
    {
        "repo_id": "nvidia/AceMath-7B-Instruct",
        "family_group": "qwen2_5",
        "lineage_root": "Qwen/Qwen2.5-7B",
        "role_tag": "stage2_7b_qwen2p5_community_math",
    },
    {
        "repo_id": "nvidia/OpenCodeReasoning-Nemotron-7B",
        "family_group": "qwen2_5",
        "lineage_root": "Qwen/Qwen2.5-7B",
        "role_tag": "stage2_7b_qwen2p5_community_code",
    },
    {
        "repo_id": "arcee-ai/Arcee-Agent",
        "family_group": "qwen2_5",
        "lineage_root": "Qwen/Qwen2.5-7B",
        "role_tag": "stage2_7b_qwen2p5_community_agent",
    },
    {
        "repo_id": "Qwen/Qwen2.5-3B",
        "family_group": "qwen2_5",
        "lineage_root": "Qwen/Qwen2.5-3B",
        "role_tag": "stage2_3b_qwen2p5_base",
    },
    {
        "repo_id": "Qwen/Qwen2.5-3B-Instruct",
        "family_group": "qwen2_5",
        "lineage_root": "Qwen/Qwen2.5-3B",
        "role_tag": "stage2_3b_qwen2p5_instruct",
    },
    {
        "repo_id": "Qwen/Qwen2.5-Coder-3B",
        "family_group": "qwen2_5",
        "lineage_root": "Qwen/Qwen2.5-3B",
        "role_tag": "stage2_3b_qwen2p5_coder_base",
    },
    {
        "repo_id": "Qwen/Qwen2.5-Coder-3B-Instruct",
        "family_group": "qwen2_5",
        "lineage_root": "Qwen/Qwen2.5-3B",
        "role_tag": "stage2_3b_qwen2p5_coder_instruct",
    },
    # 3. Llama-3.1-8B ungated frontier peer ecosystem
    {
        "repo_id": "NousResearch/Meta-Llama-3.1-8B",
        "family_group": "llama3_8b",
        "lineage_root": "NousResearch/Meta-Llama-3.1-8B",
        "role_tag": "stage2_8b_llama31_base",
    },
    {
        "repo_id": "NousResearch/Meta-Llama-3.1-8B-Instruct",
        "family_group": "llama3_8b",
        "lineage_root": "NousResearch/Meta-Llama-3.1-8B",
        "role_tag": "stage2_8b_llama31_instruct",
    },
    {
        "repo_id": "NousResearch/Hermes-3-Llama-3.1-8B",
        "family_group": "llama3_8b",
        "lineage_root": "NousResearch/Meta-Llama-3.1-8B",
        "role_tag": "stage2_8b_llama31_hermes",
    },
    {
        "repo_id": "NousResearch/DeepHermes-3-Llama-3-8B-Preview",
        "family_group": "llama3_8b",
        "lineage_root": "NousResearch/Meta-Llama-3.1-8B",
        "role_tag": "stage2_8b_llama31_deephermes",
    },
    {
        "repo_id": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        "family_group": "llama3_8b",
        "lineage_root": "NousResearch/Meta-Llama-3.1-8B",
        "role_tag": "stage2_8b_llama31_r1_distill",
    },
    {
        "repo_id": "allenai/Llama-3.1-Tulu-3-8B",
        "family_group": "llama3_8b",
        "lineage_root": "NousResearch/Meta-Llama-3.1-8B",
        "role_tag": "stage2_8b_llama31_tulu3",
    },
    {
        "repo_id": "allenai/Llama-3.1-Tulu-3-8B-SFT",
        "family_group": "llama3_8b",
        "lineage_root": "NousResearch/Meta-Llama-3.1-8B",
        "role_tag": "stage2_8b_llama31_tulu3_sft",
    },
    {
        "repo_id": "allenai/Llama-3.1-Tulu-3-8B-DPO",
        "family_group": "llama3_8b",
        "lineage_root": "NousResearch/Meta-Llama-3.1-8B",
        "role_tag": "stage2_8b_llama31_tulu3_dpo",
    },
    {
        "repo_id": "nvidia/OpenMath2-Llama3.1-8B",
        "family_group": "llama3_8b",
        "lineage_root": "NousResearch/Meta-Llama-3.1-8B",
        "role_tag": "stage2_8b_llama31_openmath2",
    },
    {
        "repo_id": "nvidia/Llama-3.1-Nemotron-Nano-8B-v1",
        "family_group": "llama3_8b",
        "lineage_root": "NousResearch/Meta-Llama-3.1-8B",
        "role_tag": "stage2_8b_llama31_nemotron",
    },
    {
        "repo_id": "akjindal53244/Llama-3.1-Storm-8B",
        "family_group": "llama3_8b",
        "lineage_root": "NousResearch/Meta-Llama-3.1-8B",
        "role_tag": "stage2_8b_llama31_storm",
    },
    {
        "repo_id": "meta-llama/Llama-3.1-8B-Instruct",
        "family_group": "llama3_8b",
        "lineage_root": "NousResearch/Meta-Llama-3.1-8B",
        "role_tag": "stage2_8b_llama31_gated_audit_probe",
    },
    # 4. OLMo-2-7B full post-training trajectory (native q_norm/k_norm, 32 KV heads)
    {
        "repo_id": "allenai/OLMo-2-1124-7B",
        "family_group": "olmo2",
        "lineage_root": "allenai/OLMo-2-1124-7B",
        "role_tag": "stage2_7b_olmo2_base",
    },
    {
        "repo_id": "allenai/OLMo-2-1124-7B-SFT",
        "family_group": "olmo2",
        "lineage_root": "allenai/OLMo-2-1124-7B",
        "role_tag": "stage2_7b_olmo2_sft",
    },
    {
        "repo_id": "allenai/OLMo-2-1124-7B-DPO",
        "family_group": "olmo2",
        "lineage_root": "allenai/OLMo-2-1124-7B",
        "role_tag": "stage2_7b_olmo2_dpo",
    },
    {
        "repo_id": "allenai/OLMo-2-1124-7B-Instruct",
        "family_group": "olmo2",
        "lineage_root": "allenai/OLMo-2-1124-7B",
        "role_tag": "stage2_7b_olmo2_instruct",
    },
    # 5. Mistral-7B ungated full-weight peer ecosystem
    {
        "repo_id": "mistralai/Mistral-7B-v0.3",
        "family_group": "mistral",
        "lineage_root": "mistralai/Mistral-7B-v0.1",
        "role_tag": "stage2_7b_mistral_v03_base",
    },
    {
        "repo_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "family_group": "mistral",
        "lineage_root": "mistralai/Mistral-7B-v0.1",
        "role_tag": "stage2_7b_mistral_v03_instruct",
    },
    {
        "repo_id": "mistralai/Mistral-7B-v0.1",
        "family_group": "mistral",
        "lineage_root": "mistralai/Mistral-7B-v0.1",
        "role_tag": "stage2_7b_mistral_v01_base",
    },
    {
        "repo_id": "mistralai/Mistral-7B-Instruct-v0.2",
        "family_group": "mistral",
        "lineage_root": "mistralai/Mistral-7B-v0.1",
        "role_tag": "stage2_7b_mistral_v02_instruct",
    },
    {
        "repo_id": "HuggingFaceH4/zephyr-7b-beta",
        "family_group": "mistral",
        "lineage_root": "mistralai/Mistral-7B-v0.1",
        "role_tag": "stage2_7b_mistral_zephyr_beta",
    },
    {
        "repo_id": "HuggingFaceH4/zephyr-7b-alpha",
        "family_group": "mistral",
        "lineage_root": "mistralai/Mistral-7B-v0.1",
        "role_tag": "stage2_7b_mistral_zephyr_alpha",
    },
    {
        "repo_id": "teknium/OpenHermes-2.5-Mistral-7B",
        "family_group": "mistral",
        "lineage_root": "mistralai/Mistral-7B-v0.1",
        "role_tag": "stage2_7b_mistral_openhermes25",
    },
    {
        "repo_id": "openchat/openchat-3.5-0106",
        "family_group": "mistral",
        "lineage_root": "mistralai/Mistral-7B-v0.1",
        "role_tag": "stage2_7b_mistral_openchat35_0106",
    },
    {
        "repo_id": "openchat/openchat-3.5-1210",
        "family_group": "mistral",
        "lineage_root": "mistralai/Mistral-7B-v0.1",
        "role_tag": "stage2_7b_mistral_openchat35_1210",
    },
    {
        "repo_id": "Nexusflow/Starling-LM-7B-beta",
        "family_group": "mistral",
        "lineage_root": "mistralai/Mistral-7B-v0.1",
        "role_tag": "stage2_7b_mistral_starling_beta",
    },
    {
        "repo_id": "NousResearch/Hermes-2-Pro-Mistral-7B",
        "family_group": "mistral",
        "lineage_root": "mistralai/Mistral-7B-v0.1",
        "role_tag": "stage2_7b_mistral_hermes2pro",
    },
    {
        "repo_id": "NousResearch/Nous-Hermes-2-Mistral-7B-DPO",
        "family_group": "mistral",
        "lineage_root": "mistralai/Mistral-7B-v0.1",
        "role_tag": "stage2_7b_mistral_hermes2dpo",
    },
    {
        "repo_id": "cognitivecomputations/dolphin-2.8-mistral-7b-v02",
        "family_group": "mistral",
        "lineage_root": "mistralai/Mistral-7B-v0.1",
        "role_tag": "stage2_7b_mistral_dolphin28",
    },
    # 6. DeepSeek-Coder-6.7B specialist ecosystem
    {
        "repo_id": "deepseek-ai/deepseek-coder-6.7b-base",
        "family_group": "deepseek_coder",
        "lineage_root": "deepseek-ai/deepseek-coder-6.7b-base",
        "role_tag": "stage2_6p7b_deepseek_coder_base",
    },
    {
        "repo_id": "deepseek-ai/deepseek-coder-6.7b-instruct",
        "family_group": "deepseek_coder",
        "lineage_root": "deepseek-ai/deepseek-coder-6.7b-base",
        "role_tag": "stage2_6p7b_deepseek_coder_instruct",
    },
    {
        "repo_id": "ise-uiuc/Magicoder-S-DS-6.7B",
        "family_group": "deepseek_coder",
        "lineage_root": "deepseek-ai/deepseek-coder-6.7b-base",
        "role_tag": "stage2_6p7b_deepseek_coder_magicoder_s",
    },
    {
        "repo_id": "ise-uiuc/Magicoder-DS-6.7B",
        "family_group": "deepseek_coder",
        "lineage_root": "deepseek-ai/deepseek-coder-6.7b-base",
        "role_tag": "stage2_6p7b_deepseek_coder_magicoder",
    },
    # 7. Falcon3 3B & 7B ecosystem (d_ff=23040 envelope test!)
    {
        "repo_id": "tiiuae/Falcon3-3B-Base",
        "family_group": "falcon3",
        "lineage_root": "tiiuae/Falcon3-3B-Base",
        "role_tag": "stage2_3b_falcon3_base",
    },
    {
        "repo_id": "tiiuae/Falcon3-3B-Instruct",
        "family_group": "falcon3",
        "lineage_root": "tiiuae/Falcon3-3B-Base",
        "role_tag": "stage2_3b_falcon3_instruct",
    },
    {
        "repo_id": "tiiuae/Falcon3-7B-Base",
        "family_group": "falcon3",
        "lineage_root": "tiiuae/Falcon3-7B-Base",
        "role_tag": "stage2_7b_falcon3_base",
    },
    {
        "repo_id": "tiiuae/Falcon3-7B-Instruct",
        "family_group": "falcon3",
        "lineage_root": "tiiuae/Falcon3-7B-Base",
        "role_tag": "stage2_7b_falcon3_instruct",
    },
)


# ---------------------------------------------------------------------------
# 1. Safetensors Header Metrology & Latent Out-of-Roster Parent Union-Find
# ---------------------------------------------------------------------------


def parse_safetensors_header_json(
    header_doc: Mapping[str, Any],
) -> dict[str, Any]:
    """Parse a `.safetensors` JSON header and verify exact tensor byte spans."""
    shapes: dict[str, tuple[int, ...]] = {}
    dtypes: dict[str, str] = {}
    spans: list[tuple[int, int, str]] = []
    summed_span_bytes = 0
    raw_tensor_params = 0
    non_param_buffer_keys: list[str] = []

    for key, entry in header_doc.items():
        if key == "__metadata__":
            continue
        if not isinstance(entry, Mapping):
            raise Stage2ContractViolationError(
                f"Malformed safetensors header entry for '{key}'"
            )
        dtype_str = str(entry.get("dtype", ""))
        if dtype_str not in SAFETENSORS_DTYPE_BYTES:
            raise Stage2ContractViolationError(
                f"Unsupported safetensors dtype '{dtype_str}' on '{key}'"
            )
        shape = tuple(int(dim) for dim in entry.get("shape", ()))
        offsets = entry.get("data_offsets", ())
        if len(offsets) != MATRIX_NDIM:
            raise Stage2ContractViolationError(
                f"Invalid data_offsets {offsets} on '{key}'"
            )
        begin, end = int(offsets[0]), int(offsets[1])
        numel = math.prod(shape) if shape else 1
        expected_bytes = numel * SAFETENSORS_DTYPE_BYTES[dtype_str]
        if begin < 0 or end < begin or (end - begin) != expected_bytes:
            raise Stage2ContractViolationError(
                f"Byte span mismatch on '{key}': offsets=({begin}, {end}) vs "
                f"expected_bytes={expected_bytes}"
            )
        shapes[key] = shape
        dtypes[key] = dtype_str
        spans.append((begin, end, key))
        summed_span_bytes += end - begin
        if key.endswith(".inv_freq"):
            non_param_buffer_keys.append(key)
        else:
            raw_tensor_params += numel

    spans.sort(key=lambda item: (item[0], item[1]))
    for idx in range(1, len(spans)):
        prev_end = spans[idx - 1][1]
        cur_begin = spans[idx][0]
        if cur_begin < prev_end:
            raise Stage2ContractViolationError(
                f"Overlapping safetensors byte spans: '{spans[idx - 1][2]}' "
                f"and '{spans[idx][2]}'"
            )

    return {
        "dtypes": dtypes,
        "keys": sorted(shapes.keys()),
        "non_param_buffer_keys": sorted(non_param_buffer_keys),
        "raw_param_elements": raw_tensor_params,
        "shapes": shapes,
        "summed_tensor_span_bytes": summed_span_bytes,
    }


def reconcile_model_safetensors_headers(
    shard_headers: Mapping[str, Mapping[str, Any]],
    *,
    weight_map: Mapping[str, str] | None,
    index_metadata_total_size_bytes: int | None,
    tie_word_embeddings: bool,
) -> dict[str, Any]:
    """Verify per-shard `weight_map` placement and reconcile spans vs metadata."""
    merged_shapes: dict[str, tuple[int, ...]] = {}
    merged_dtypes: dict[str, str] = {}
    non_param_buffers: list[str] = []
    verified_span_bytes = 0
    raw_param_elements = 0

    for shard_name in sorted(shard_headers.keys()):
        parsed = shard_headers[shard_name]
        shard_shapes = parsed["shapes"]
        shard_dtypes = parsed["dtypes"]
        for key, shape in shard_shapes.items():
            if key in merged_shapes:
                raise Stage2ContractViolationError(
                    f"Duplicate key '{key}' across shard headers!"
                )
            if weight_map is not None and weight_map.get(key) != shard_name:
                raise Stage2ContractViolationError(
                    f"weight_map placement mismatch for '{key}': index maps to "
                    f"'{weight_map.get(key)}' but tensor resides in '{shard_name}'"
                )
            merged_shapes[key] = tuple(int(d) for d in shape)
            merged_dtypes[key] = str(shard_dtypes[key])
        non_param_buffers.extend(parsed.get("non_param_buffer_keys", ()))
        verified_span_bytes += int(parsed["summed_tensor_span_bytes"])
        raw_param_elements += int(parsed["raw_param_elements"])

    if weight_map is not None:
        wmap_keys = set(weight_map.keys())
        header_keys = set(merged_shapes.keys())
        if wmap_keys != header_keys:
            missing = sorted(wmap_keys - header_keys)
            extra = sorted(header_keys - wmap_keys)
            raise Stage2ContractViolationError(
                f"Header vs weight_map key mismatch: missing={len(missing)}, "
                f"extra={len(extra)}"
            )

    has_dup_tied_head = (
        tie_word_embeddings
        and "model.embed_tokens.weight" in merged_shapes
        and "lm_head.weight" in merged_shapes
    )
    unique_param_elements = raw_param_elements
    if has_dup_tied_head:
        unique_param_elements -= math.prod(merged_shapes["lm_head.weight"])

    padding_delta = (
        int(index_metadata_total_size_bytes) - verified_span_bytes
        if index_metadata_total_size_bytes is not None
        else 0
    )

    return {
        "dtypes": merged_dtypes,
        "has_duplicated_tied_lm_head": has_dup_tied_head,
        "has_metadata_total_size_padding": padding_delta != 0,
        "index_metadata_minus_tensor_span_bytes": padding_delta,
        "index_metadata_total_size_bytes": index_metadata_total_size_bytes,
        "non_param_buffer_keys": sorted(non_param_buffers),
        "raw_safetensors_param_elements": raw_param_elements,
        "shapes": merged_shapes,
        "total_key_count": len(merged_shapes),
        "verified_per_shard_placement": True,
        "verified_summed_tensor_span_bytes": verified_span_bytes,
        "verified_unique_tensor_params": unique_param_elements,
    }


class UnionFind:
    """Path-compressed Union-Find structure for lineage component clustering."""

    def __init__(self, items: Sequence[str] = ()) -> None:
        self._parent: dict[str, str] = {item: item for item in items}

    @property
    def node_count(self) -> int:
        """Total first-class nodes registered in the disjoint-set forest."""
        return len(self._parent)

    def nodes(self) -> list[str]:
        """Return sorted list of all registered nodes."""
        return sorted(self._parent.keys())

    def add(self, item: str) -> None:
        """Ensure an item is registered in the disjoint-set forest."""
        if item not in self._parent:
            self._parent[item] = item

    def find(self, item: str) -> str:
        """Return canonical component root with full path compression."""
        self.add(item)
        root = item
        while self._parent[root] != root:
            root = self._parent[root]
        cur = item
        while self._parent[cur] != root:
            nxt = self._parent[cur]
            self._parent[cur] = root
            cur = nxt
        return root

    def union(self, a: str, b: str) -> None:
        """Merge the components containing `a` and `b` deterministically."""
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if ra < rb:
            self._parent[rb] = ra
        else:
            self._parent[ra] = rb


def normalize_lineage_node_id(repo_or_alias: str) -> str:
    """Normalize an HF repo ID or `base_model:...` tag to canonical lowercase."""
    cleaned = repo_or_alias.strip()
    if ":" in cleaned and cleaned.lower().startswith("base_model:"):
        cleaned = cleaned.split(":")[-1].strip()
    return cleaned.rstrip("/").lower()


def _register_lineage_node_with_aliases(
    uf: UnionFind,
    raw_node: str,
    bridge_map: Mapping[str, set[str]],
) -> str:
    """Register both raw and normalized node IDs as first-class Union-Find nodes."""
    norm_node = normalize_lineage_node_id(raw_node)
    uf.add(raw_node)
    uf.add(norm_node)
    uf.union(raw_node, norm_node)
    for target_alias in bridge_map.get(norm_node, ()):
        uf.add(target_alias)
        uf.union(norm_node, target_alias)
    return norm_node


def _build_canonical_bridge_map() -> dict[str, set[str]]:
    """Build symmetric lookup table over known canonical mirror/upstream aliases."""
    bridge_map: dict[str, set[str]] = {}
    for lhs, rhs in CANONICAL_OUT_OF_ROSTER_LINEAGE_BRIDGES:
        bridge_map.setdefault(lhs, set()).add(rhs)
        bridge_map.setdefault(rhs, set()).add(lhs)
    return bridge_map


def infer_stage2_family_group(
    repo_id: str,
    model_type: str,
    explicit_family: str | None = None,
) -> str:
    """Resolve deterministic architecture/lineage family group for LOFO folds."""
    if explicit_family:
        return explicit_family
    low = repo_id.lower()
    mtype = model_type.lower()
    family_rules: tuple[tuple[bool, str], ...] = (
        (mtype == "qwen3" or "qwen3" in low, "qwen3"),
        (mtype == "qwen2" or "qwen2" in low or "r1-distill-qwen" in low, "qwen2_5"),
        (mtype == "olmo2" or "olmo-2" in low or "olmo2" in low, "olmo2"),
        (
            mtype == "mistral"
            or any(tok in low for tok in ("mistral", "zephyr", "starling")),
            "mistral",
        ),
        ("falcon3" in low, "falcon3"),
        ("deepseek-coder" in low or "magicoder" in low, "deepseek_coder"),
        (
            mtype == "llama"
            or any(tok in low for tok in ("llama-3", "llama3", "hermes-3")),
            "llama3_8b",
        ),
    )
    for matched, label in family_rules:
        if matched:
            return label
    return f"other_{mtype or 'unknown'}"


@dataclass(frozen=True)
class _LineageGraphAccumulator:
    """Mutable state bundle for transitive Union-Find edge accumulation."""

    uf: UnionFind
    in_roster_norm: set[str]
    bridge_map: dict[str, set[str]]
    edges: list[tuple[str, str, str]]
    external_ancestors: set[str]


def _link_record_ancestors_in_uf(
    rec: Mapping[str, Any],
    acc: _LineageGraphAccumulator,
) -> None:
    """Register declared `lineage_root` and `base_model_ancestors` in `acc.uf`."""
    rid = str(rec["repo_id"])
    norm_rid = normalize_lineage_node_id(rid)
    refs: list[tuple[str, str]] = []
    root_ref = str(rec.get("lineage_root") or "").strip()
    if root_ref:
        refs.append((root_ref, "declared_lineage_root"))
    for anc in rec.get("base_model_ancestors", []) or []:
        anc_s = str(anc).strip()
        if anc_s:
            refs.append((anc_s, "hf_base_model_tag"))

    for raw_parent, reason in refs:
        norm_parent = _register_lineage_node_with_aliases(
            acc.uf, raw_parent, acc.bridge_map
        )
        if norm_parent == norm_rid:
            continue
        if norm_parent not in acc.in_roster_norm:
            acc.external_ancestors.add(norm_parent)
        acc.uf.union(norm_parent, rid)
        acc.edges.append((raw_parent, rid, reason))


def build_stage2_lineage_components_and_lofo_folds(
    models: Sequence[Mapping[str, Any]],
    *,
    include_family_anchor_edges: bool = True,
) -> dict[str, Any]:
    """Build transitive Union-Find lineage components and LOFO folds.

    Registers ALL external / out-of-roster ancestor strings and normalized
    canonical repo aliases as first-class nodes inside `UnionFind` BEFORE
    restricting connected components to the in-roster models.
    """
    repo_ids = sorted({str(m["repo_id"]) for m in models})
    if len(repo_ids) != len(models):
        raise Stage2ContractViolationError(
            "Duplicate repo_id entries detected in Stage-2 model roster."
        )
    acc = _LineageGraphAccumulator(
        uf=UnionFind(),
        in_roster_norm={normalize_lineage_node_id(r) for r in repo_ids},
        bridge_map=_build_canonical_bridge_map(),
        edges=[],
        external_ancestors=set(),
    )
    for rid in repo_ids:
        _register_lineage_node_with_aliases(acc.uf, rid, acc.bridge_map)

    family_by_repo: dict[str, str] = {}
    anchor_by_family: dict[str, str] = {}
    for rec in sorted(models, key=lambda x: str(x["repo_id"])):
        rid = str(rec["repo_id"])
        fam = infer_stage2_family_group(
            rid,
            str(rec.get("model_type", "")),
            explicit_family=str(rec.get("family_group") or "") or None,
        )
        family_by_repo[rid] = fam
        if include_family_anchor_edges:
            if fam not in anchor_by_family:
                anchor_by_family[fam] = rid
            else:
                acc.uf.union(anchor_by_family[fam], rid)
                acc.edges.append((anchor_by_family[fam], rid, f"family_tree:{fam}"))
        _link_record_ancestors_in_uf(rec, acc)

    comp_members: dict[str, list[str]] = {}
    for rid in repo_ids:
        comp_members.setdefault(acc.uf.find(rid), []).append(rid)

    component_id_map, fold_assignments, components_summary = _assign_lofo_folds(
        comp_members, family_by_repo
    )
    dedup_edges = sorted(set(acc.edges))
    leakage_audit = verify_zero_cross_fold_lineage_edges(
        repo_ids=repo_ids,
        lineage_edges=dedup_edges,
        fold_assignments=fold_assignments,
        component_assignments=component_id_map,
    )

    return {
        "component_assignments": component_id_map,
        "components": components_summary,
        "external_out_of_roster_ancestor_nodes": sorted(acc.external_ancestors),
        "fold_assignments": fold_assignments,
        "leakage_audit": leakage_audit,
        "lineage_edges": [
            {"child": c, "parent": p, "reason": r} for p, c, r in dedup_edges
        ],
        "num_components": len(components_summary),
        "num_lofo_folds": len({fold_assignments[r] for r in repo_ids}),
        "total_models": len(repo_ids),
        "total_union_find_nodes_before_roster_restriction": acc.uf.node_count,
    }


def _assign_lofo_folds(
    comp_members: Mapping[str, list[str]],
    family_by_repo: Mapping[str, str],
) -> tuple[dict[str, str], dict[str, str], list[dict[str, Any]]]:
    """Assign deterministic component IDs and LOFO fold names per component."""
    component_id_map: dict[str, str] = {}
    fold_assignments: dict[str, str] = {}
    components_summary: list[dict[str, Any]] = []
    for idx, comp_root in enumerate(sorted(comp_members.keys())):
        members = sorted(comp_members[comp_root])
        fams = sorted({family_by_repo[m] for m in members})
        suffix = "_".join(fams)
        fold_name = f"lofo_fold_{idx:02d}_{suffix}"
        comp_id = f"comp_{idx:02d}_{suffix}"
        for member in members:
            component_id_map[member] = comp_id
            fold_assignments[member] = fold_name
        components_summary.append(
            {
                "component_id": comp_id,
                "family_groups": fams,
                "lofo_fold": fold_name,
                "member_count": len(members),
                "members": members,
            }
        )
    return component_id_map, fold_assignments, components_summary


def verify_zero_cross_fold_lineage_edges(
    repo_ids: Sequence[str],
    lineage_edges: Sequence[tuple[str, str, str]],
    fold_assignments: Mapping[str, str],
    component_assignments: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Fail-closed verifier proving zero direct or latent-parent cross-fold leakage."""
    missing = [r for r in repo_ids if r not in fold_assignments]
    if missing:
        raise Stage2ContractViolationError(
            f"Models missing LOFO fold assignment: {missing[:5]}"
        )

    bridge_map = _build_canonical_bridge_map()
    uf = UnionFind()
    for rid in repo_ids:
        _register_lineage_node_with_aliases(uf, rid, bridge_map)

    cross_fold_edges: list[dict[str, str]] = []
    for parent, child, reason in lineage_edges:
        norm_p = _register_lineage_node_with_aliases(uf, parent, bridge_map)
        norm_c = _register_lineage_node_with_aliases(uf, child, bridge_map)
        uf.union(norm_p, norm_c)
        if (
            parent in fold_assignments
            and child in fold_assignments
            and fold_assignments[parent] != fold_assignments[child]
        ):
            cross_fold_edges.append(
                {
                    "child": child,
                    "child_fold": fold_assignments[child],
                    "parent": parent,
                    "parent_fold": fold_assignments[parent],
                    "reason": reason,
                }
            )

    # Transitive latent out-of-roster parent closure check across all in-roster nodes
    transitive_folds_by_root: dict[str, set[str]] = {}
    for rid in repo_ids:
        root = uf.find(rid)
        transitive_folds_by_root.setdefault(root, set()).add(fold_assignments[rid])
    latent_parent_splits = {
        root: sorted(fset)
        for root, fset in transitive_folds_by_root.items()
        if len(fset) > 1
    }

    split_components: dict[str, list[str]] = {}
    if component_assignments is not None:
        comp_folds: dict[str, set[str]] = {}
        for rid in repo_ids:
            cid = component_assignments[rid]
            comp_folds.setdefault(cid, set()).add(fold_assignments[rid])
        split_components = {
            cid: sorted(fset) for cid, fset in comp_folds.items() if len(fset) > 1
        }

    if cross_fold_edges or latent_parent_splits or split_components:
        raise Stage2ContractViolationError(
            f"Cross-fold lineage leakage detected: "
            f"direct_edges={len(cross_fold_edges)}, "
            f"latent_parent_splits={len(latent_parent_splits)}, "
            f"split_components={len(split_components)}."
        )

    return {
        "checked_edge_count": len(lineage_edges),
        "checked_model_count": len(repo_ids),
        "cross_fold_edge_count": 0,
        "latent_out_of_roster_split_count": 0,
        "split_component_count": 0,
        "zero_cross_fold_leakage_verified": True,
    }


# ---------------------------------------------------------------------------
# 2. Multi-Shard Per-Shard Placement Validator & Single-Model Streamed Sinks
# ---------------------------------------------------------------------------


def expected_canonical_trunk_keys(num_hidden_layers: int) -> list[str]:
    """Return ordered canonical 2D linear trunk weight keys for `L` layers."""
    return [
        f"model.layers.{layer_idx}.{proj}.weight"
        for layer_idx in range(num_hidden_layers)
        for proj in CANONICAL_TRUNK_PROJECTIONS
    ]


def compute_chunked_file_sha256(
    path: Path,
    *,
    chunk_bytes: int = 64 * 1024 * 1024,
) -> str:
    """Compute streaming SHA-256 digest in `chunk_bytes` (default 64 MiB) chunks."""
    if chunk_bytes <= 0:
        raise Stage2ContractViolationError("chunk_bytes must be positive.")
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while buf := fh.read(chunk_bytes):
            digest.update(buf)
    return digest.hexdigest()


@dataclass(frozen=True)
class IndexValidationSpec:
    """Canonical key, shape, dtype, and mandatory byte-digest expectations."""

    expected_keys: Sequence[str] | None = None
    expected_shapes: Mapping[str, tuple[int, ...]] | None = None
    expected_dtypes: Mapping[str, str] | None = None
    expected_index_sha256: str | None = None
    expected_shard_sha256_by_filename: Mapping[str, str] | None = None
    require_2d: bool = False
    chunk_bytes: int = 64 * 1024 * 1024


def _verify_index_and_shard_byte_digests(
    actual_index_sha256: str,
    actual_shard_sha256s: Mapping[str, str],
    expected_index_sha256: str | None,
    expected_shard_sha256_by_filename: Mapping[str, str] | None,
) -> None:
    """Enforce mandatory 64-hex byte-digest equality on index.json & every shard."""
    if expected_index_sha256 is None or expected_shard_sha256_by_filename is None:
        raise Stage2ContractViolationError(
            "expected_index_sha256 and expected_shard_sha256_by_filename are "
            "mandatory for fail-closed safetensors byte-digest verification!"
        )
    if not HEX64_RE.fullmatch(expected_index_sha256):
        raise Stage2ContractViolationError(
            f"Invalid 64-hex expected_index_sha256: {expected_index_sha256!r}"
        )
    if actual_index_sha256 != expected_index_sha256:
        raise Stage2ContractViolationError(
            f"Sharded index.json SHA-256 tamper/drift: actual={actual_index_sha256} "
            f"!= expected={expected_index_sha256}"
        )
    exp_map = {str(k): str(v) for k, v in expected_shard_sha256_by_filename.items()}
    if set(exp_map.keys()) != set(actual_shard_sha256s.keys()):
        raise Stage2ContractViolationError(
            f"Expected shard filename set {sorted(exp_map.keys())} != "
            f"actual shards {sorted(actual_shard_sha256s.keys())}"
        )
    for sf, act_sha in sorted(actual_shard_sha256s.items()):
        exp_sha = exp_map[sf]
        if not HEX64_RE.fullmatch(exp_sha):
            raise Stage2ContractViolationError(
                f"Invalid 64-hex expected shard SHA-256 on '{sf}': {exp_sha!r}"
            )
        if act_sha != exp_sha:
            raise Stage2ContractViolationError(
                f"Safetensors shard byte-digest tamper detected on '{sf}': "
                f"actual={act_sha} != expected={exp_sha}"
            )


def _scan_single_safetensors_shard(
    spath: Path,
    shard_name: str,
    wmap: Mapping[str, str],
    require_2d: bool,
) -> tuple[dict[str, tuple[int, ...]], dict[str, str]]:
    """Verify every key inside `spath` is mapped to `shard_name` in `wmap`."""
    expected_for_sf = {k for k, mapped_sf in wmap.items() if mapped_sf == shard_name}
    shapes: dict[str, tuple[int, ...]] = {}
    dtypes: dict[str, str] = {}
    with safe_open(str(spath), framework="pt", device="cpu") as fh:
        shard_key_list = list(fh.keys())
        for key in shard_key_list:
            if wmap.get(key) != shard_name:
                raise Stage2ContractViolationError(
                    f"Swapped/misplaced weight_map entry for '{key}': index maps "
                    f"to '{wmap.get(key)}', but key resides in '{shard_name}'"
                )
            slc = fh.get_slice(key)
            shape = tuple(int(d) for d in slc.get_shape())
            if require_2d and len(shape) != MATRIX_NDIM:
                raise Stage2ContractViolationError(
                    f"Non-2D tensor '{key}' with shape {shape}"
                )
            shapes[key] = shape
            dtypes[key] = str(slc.get_dtype())
        if set(shard_key_list) != expected_for_sf:
            missing_in_sf = sorted(expected_for_sf - set(shard_key_list))
            raise Stage2ContractViolationError(
                f"Shard '{shard_name}' missing mapped keys: {missing_in_sf[:3]}"
            )
    return shapes, dtypes


def validate_sharded_safetensors_index(
    checkpoint_dir: Path,
    spec: IndexValidationSpec | None = None,
    *,
    expected_index_sha256: str | None = None,
    expected_shard_sha256_by_filename: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Fail-closed per-shard `weight_map`, shape, dtype, & mandatory SHA-256 check."""
    cfg = spec or IndexValidationSpec()
    index_path = checkpoint_dir / "model.safetensors.index.json"
    if not index_path.exists():
        raise Stage2ContractViolationError(
            f"Missing sharded index file: {index_path}"
        )
    actual_index_sha256 = compute_chunked_file_sha256(
        index_path, chunk_bytes=cfg.chunk_bytes
    )
    doc = json.loads(index_path.read_text(encoding="utf-8"))
    wmap_raw = doc.get("weight_map")
    if not isinstance(wmap_raw, Mapping) or not wmap_raw:
        raise Stage2ContractViolationError("Empty or invalid weight_map in index.json")
    wmap = {str(k): str(v) for k, v in wmap_raw.items()}

    if cfg.expected_keys is not None:
        exp_set = set(cfg.expected_keys)
        act_set = set(wmap.keys())
        if exp_set != act_set:
            raise Stage2ContractViolationError(
                f"Sharded trunk weight_map bijection breach: "
                f"missing={len(exp_set - act_set)}, extra={len(act_set - exp_set)}"
            )

    referenced_shards = sorted(set(wmap.values()))
    on_disk_shards = sorted(p.name for p in checkpoint_dir.glob("*.safetensors"))
    if on_disk_shards != referenced_shards:
        raise Stage2ContractViolationError(
            f"On-disk shards {on_disk_shards} != weight_map shards {referenced_shards}"
        )

    actual_shapes: dict[str, tuple[int, ...]] = {}
    actual_dtypes: dict[str, str] = {}
    shard_sha256s: dict[str, str] = {}
    for sf in referenced_shards:
        spath = checkpoint_dir / sf
        shard_sha256s[sf] = compute_chunked_file_sha256(
            spath, chunk_bytes=cfg.chunk_bytes
        )
        sf_shapes, sf_dtypes = _scan_single_safetensors_shard(
            spath, sf, wmap, cfg.require_2d
        )
        for key, shape in sf_shapes.items():
            if key in actual_shapes:
                raise Stage2ContractViolationError(
                    f"Duplicate tensor key '{key}' across shard files!"
                )
            actual_shapes[key] = shape
            actual_dtypes[key] = sf_dtypes[key]

    if set(actual_shapes.keys()) != set(wmap.keys()):
        raise Stage2ContractViolationError(
            "Union of shard keys does not equal weight_map keys!"
        )
    _check_expected_shapes_and_dtypes(actual_shapes, actual_dtypes, cfg)

    eff_idx_sha = (
        expected_index_sha256
        if expected_index_sha256 is not None
        else cfg.expected_index_sha256
    )
    eff_shard_shas = (
        expected_shard_sha256_by_filename
        if expected_shard_sha256_by_filename is not None
        else cfg.expected_shard_sha256_by_filename
    )
    _verify_index_and_shard_byte_digests(
        actual_index_sha256,
        shard_sha256s,
        eff_idx_sha,
        eff_shard_shas,
    )

    return {
        "actual_dtypes": actual_dtypes,
        "actual_shapes": actual_shapes,
        "index_sha256": actual_index_sha256,
        "key_count": len(actual_shapes),
        "shard_count": len(referenced_shards),
        "shard_sha256s": shard_sha256s,
        "verified_1to1_bijection": True,
        "verified_byte_digests": True,
        "verified_per_shard_key_placement": True,
    }


def _check_expected_shapes_and_dtypes(
    actual_shapes: Mapping[str, tuple[int, ...]],
    actual_dtypes: Mapping[str, str],
    cfg: IndexValidationSpec,
) -> None:
    """Verify per-key shapes and dtypes against expected descriptor specs."""
    if cfg.expected_shapes is not None:
        for key, exp_shape in cfg.expected_shapes.items():
            act_shape = actual_shapes.get(key)
            if act_shape != tuple(exp_shape):
                raise Stage2ContractViolationError(
                    f"Shape drift on '{key}': expected {tuple(exp_shape)}, "
                    f"got {act_shape}"
                )
    if cfg.expected_dtypes is not None:
        for key, exp_dtype in cfg.expected_dtypes.items():
            act_dtype = actual_dtypes.get(key)
            if act_dtype != exp_dtype:
                raise Stage2ContractViolationError(
                    f"Dtype drift on '{key}': expected {exp_dtype}, got {act_dtype}"
                )


class SharedShardWriterMemoryBudget:
    """Hard shared host-RAM cap across concurrent `StreamedSafetensorsShardWriter`s."""

    def __init__(
        self,
        max_total_buffer_bytes: int = DEFAULT_SHARED_WRITER_MAX_TOTAL_BUFFER_BYTES,
    ) -> None:
        if max_total_buffer_bytes <= 0:
            raise Stage2ContractViolationError(
                "max_total_buffer_bytes must be positive."
            )
        self.max_total_buffer_bytes = max_total_buffer_bytes
        self._writers: list[StreamedSafetensorsShardWriter] = []
        self._current_total_bytes: int = 0
        self._peak_total_bytes: int = 0

    @property
    def current_total_buffer_bytes(self) -> int:
        """Current combined live buffered bytes across all attached writers."""
        return self._current_total_bytes

    @property
    def peak_total_buffer_bytes(self) -> int:
        """Peak combined live buffered bytes ever held across attached writers."""
        return self._peak_total_bytes

    def register_writer(self, writer: StreamedSafetensorsShardWriter) -> None:
        """Attach a writer and reject configured allocations exceeding shared cap."""
        projected_max = sum(w.max_shard_buffer_bytes for w in self._writers) + (
            writer.max_shard_buffer_bytes
        )
        if projected_max > self.max_total_buffer_bytes:
            raise Stage2ContractViolationError(
                f"Configured writer buffers ({projected_max} B) exceed shared "
                f"writer cap ({self.max_total_buffer_bytes} B)!"
            )
        self._writers.append(writer)

    def reserve_bytes(
        self,
        writer: StreamedSafetensorsShardWriter,
        nbytes: int,
    ) -> None:
        """Flush buffered writers if needed and fail closed if cap would be breached."""
        if nbytes > self.max_total_buffer_bytes:
            raise Stage2ContractViolationError(
                f"Single tensor ({nbytes} B) exceeds shared writer cap "
                f"({self.max_total_buffer_bytes} B)!"
            )
        if self._current_total_bytes + nbytes > self.max_total_buffer_bytes:
            for other in list(self._writers):
                if other is not writer and other.current_buffer_bytes > 0:
                    other.flush_pending_shard()
                if self._current_total_bytes + nbytes <= self.max_total_buffer_bytes:
                    break
        if self._current_total_bytes + nbytes > self.max_total_buffer_bytes:
            raise Stage2ContractViolationError(
                f"Shared writer buffer cap exceeded: "
                f"{self._current_total_bytes + nbytes} > {self.max_total_buffer_bytes}"
            )
        self._current_total_bytes += nbytes
        self._peak_total_bytes = max(self._peak_total_bytes, self._current_total_bytes)

    def release_bytes(self, nbytes: int) -> None:
        """Release flushed shard bytes from the live shared counter."""
        self._current_total_bytes = max(0, self._current_total_bytes - nbytes)

    def unregister_writer(self, writer: StreamedSafetensorsShardWriter) -> None:
        """Detach a finalized writer from the shared pool."""
        if writer in self._writers:
            self._writers.remove(writer)


class StreamedSafetensorsShardWriter:
    """Incremental 1-shard-at-a-time `.safetensors` sink (`0.50 GiB` default cap)."""

    def __init__(
        self,
        output_dir: Path,
        *,
        max_shard_bytes: int = DEFAULT_SINGLE_WRITER_MAX_BUFFER_BYTES,
        scope_label: str = "streamed_sink",
        shared_budget: SharedShardWriterMemoryBudget | None = None,
    ) -> None:
        if max_shard_bytes <= 0:
            raise Stage2ContractViolationError("max_shard_bytes must be positive.")
        self.output_dir = Path(output_dir)
        self.max_shard_bytes = max_shard_bytes
        self.scope_label = scope_label
        self._shared_budget = shared_budget
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._cur_shard: dict[str, torch.Tensor] = {}
        self._cur_bytes: int = 0
        self._peak_buffer_bytes: int = 0
        self._total_bytes: int = 0
        self._temp_shards: list[tuple[Path, list[str]]] = []
        self.shapes_map: dict[str, tuple[int, ...]] = {}
        self.dtypes_map: dict[str, str] = {}
        self._seen_keys: set[str] = set()
        self._finalized = False
        if self._shared_budget is not None:
            self._shared_budget.register_writer(self)

    @property
    def max_shard_buffer_bytes(self) -> int:
        """Hard per-writer live buffer cap in bytes (default `512 MiB` = `0.50 GiB`)."""
        return self.max_shard_bytes

    @property
    def current_buffer_bytes(self) -> int:
        """Current live buffered shard bytes awaiting disk flush."""
        return self._cur_bytes

    @property
    def peak_buffer_bytes(self) -> int:
        """Peak live shard buffer bytes ever held in RAM by this writer."""
        return self._peak_buffer_bytes

    def flush_pending_shard(self) -> None:
        """Public flush trigger for `SharedShardWriterMemoryBudget` pressure relief."""
        self._flush_current_shard()

    def add_tensor(self, key: str, tensor: torch.Tensor) -> None:
        """Stage one tensor, flushing or failing closed on per-writer/shared cap."""
        if self._finalized:
            raise Stage2ContractViolationError("Cannot add_tensor after finalize().")
        if key in self._seen_keys:
            raise Stage2ContractViolationError(f"Duplicate key '{key}' in writer!")
        cpu_t = tensor.detach().to(device="cpu").contiguous()
        if cpu_t.is_floating_point() and not bool(torch.isfinite(cpu_t).all().item()):
            raise Stage2ContractViolationError(
                f"Non-finite (NaN/Inf) value rejected in streamed tensor '{key}'"
            )
        t_bytes = cpu_t.numel() * cpu_t.element_size()
        if t_bytes > self.max_shard_bytes:
            raise Stage2ContractViolationError(
                f"Single tensor '{key}' ({t_bytes} B) exceeds writer "
                f"max_shard_buffer_bytes ({self.max_shard_bytes} B)!"
            )
        if self._cur_shard and (self._cur_bytes + t_bytes > self.max_shard_bytes):
            self._flush_current_shard()
        if self._shared_budget is not None:
            self._shared_budget.reserve_bytes(self, t_bytes)
        self._cur_shard[key] = cpu_t
        self._seen_keys.add(key)
        self._cur_bytes += t_bytes
        self._total_bytes += t_bytes
        self._peak_buffer_bytes = max(self._peak_buffer_bytes, self._cur_bytes)
        self.shapes_map[key] = tuple(int(d) for d in cpu_t.shape)

    def _flush_current_shard(self) -> None:
        if not self._cur_shard:
            return
        flushed_bytes = self._cur_bytes
        part_idx = len(self._temp_shards) + 1
        tmp_path = self.output_dir / f".part-{part_idx:05d}.safetensors"
        keys = list(self._cur_shard.keys())
        save_safetensors_file(self._cur_shard, str(tmp_path))
        self._cur_shard.clear()
        self._cur_bytes = 0
        if self._shared_budget is not None:
            self._shared_budget.release_bytes(flushed_bytes)
        self._temp_shards.append((tmp_path, keys))

    def finalize(
        self,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Flush final shard, write `index.json`, and verify byte-digests."""
        if self._finalized:
            raise Stage2ContractViolationError("Writer already finalized.")
        self._flush_current_shard()
        if self._shared_budget is not None:
            self._shared_budget.unregister_writer(self)
        if not self._temp_shards:
            raise Stage2ContractViolationError("Streamed writer received 0 tensors!")

        n_shards = len(self._temp_shards)
        weight_map: dict[str, str] = {}
        shard_paths: list[Path] = []
        expected_shard_shas: dict[str, str] = {}
        for idx, (tmp_path, keys) in enumerate(self._temp_shards, start=1):
            fname = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
            final_path = self.output_dir / fname
            tmp_path.replace(final_path)
            shard_paths.append(final_path)
            expected_shard_shas[fname] = compute_chunked_file_sha256(final_path)
            for key in keys:
                weight_map[key] = fname

        meta: dict[str, Any] = {
            "scope_label": self.scope_label,
            "tensor_count": len(weight_map),
            "total_size": self._total_bytes,
        }
        if extra_metadata:
            meta.update(dict(extra_metadata))

        index_path = self.output_dir / "model.safetensors.index.json"
        index_path.write_text(
            json.dumps(
                {"metadata": meta, "weight_map": weight_map},
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        expected_index_sha = compute_chunked_file_sha256(index_path)
        self._finalized = True
        val = validate_sharded_safetensors_index(
            self.output_dir,
            IndexValidationSpec(
                expected_keys=list(weight_map.keys()),
                expected_shapes=self.shapes_map,
            ),
            expected_index_sha256=expected_index_sha,
            expected_shard_sha256_by_filename=expected_shard_shas,
        )
        self.dtypes_map = dict(val["actual_dtypes"])
        return {
            "dtypes_map": self.dtypes_map,
            "index_path": index_path,
            "index_sha256": val["index_sha256"],
            "peak_shard_buffer_bytes": self._peak_buffer_bytes,
            "shard_count": n_shards,
            "shard_paths": shard_paths,
            "shard_sha256s": val["shard_sha256s"],
            "total_bytes": self._total_bytes,
            "weight_map": weight_map,
        }


@dataclass(frozen=True)
class ScratchScopeConfig:
    """Configuration for `ShardedConvertedTrunkScratchScope`."""

    max_shard_bytes: int = DEFAULT_SINGLE_WRITER_MAX_BUFFER_BYTES
    max_active_scopes: int = 3
    scope_label: str = "subject"


def measure_live_cpu_tensor_storage_bytes() -> int:
    """Measure deduplicated bytes of reachable CPU `torch.Tensor` storages."""
    gc.collect()
    seen_ptrs: set[int] = set()
    total_bytes = 0
    for obj in gc.get_objects():
        if (
            type(obj).__name__ in {"Parameter", "Tensor"}
            and isinstance(obj, torch.Tensor)
            and not obj.is_meta
            and obj.device.type == "cpu"
        ):
            storage = obj.untyped_storage()
            ptr = int(storage.data_ptr())
            if ptr != 0 and ptr not in seen_ptrs:
                seen_ptrs.add(ptr)
                total_bytes += int(storage.nbytes())
    return total_bytes


class ShardedConvertedTrunkScratchScope:
    """Post-`from_pretrained` 1-shard-at-a-time converted-trunk scratch streamer.

    Accepts either an instantiated `nn.Module` or a zero-arg `Callable[[], nn.Module]`
    lazy builder so multiple source models can be converted **1 model at a time**
    (releasing each in-memory `nn.Module` immediately upon shard flush) with
    `0` multi-shard RAM buffering and guaranteed `__exit__` cleanup.
    """

    _active_specialist_scopes: ClassVar[int] = 0

    def __init__(
        self,
        model_or_factory: nn.Module | Callable[[], nn.Module],
        scratch_dir: Path,
        *,
        num_hidden_layers: int,
        config: ScratchScopeConfig | None = None,
    ) -> None:
        cfg = config or ScratchScopeConfig()
        self._model_or_factory: nn.Module | Callable[[], nn.Module] | None = (
            model_or_factory
        )
        self.scratch_dir = Path(scratch_dir)
        self.num_hidden_layers = num_hidden_layers
        self.max_shard_bytes = cfg.max_shard_bytes
        self.max_active_scopes = cfg.max_active_scopes
        self.scope_label = cfg.scope_label
        self.index_path = self.scratch_dir / "model.safetensors.index.json"
        self.index_sha256: str = ""
        self.shard_paths: list[Path] = []
        self.weight_map: dict[str, str] = {}
        self.shapes_map: dict[str, tuple[int, int]] = {}
        self.dtypes_map: dict[str, str] = {}
        self.shard_sha256s: dict[str, str] = {}
        self.total_trunk_bytes: int = 0
        self.peak_shard_buffer_bytes: int = 0
        self._entered = False

    def __enter__(self) -> Self:
        if self._model_or_factory is None:
            raise Stage2ContractViolationError(
                "ShardedConvertedTrunkScratchScope cannot be re-entered after exit."
            )
        if self.__class__._active_specialist_scopes >= self.max_active_scopes:
            raise Stage2ContractViolationError(
                f"Active scratch scope limit exceeded "
                f"({self.__class__._active_specialist_scopes} >= "
                f"{self.max_active_scopes})."
            )
        self.scratch_dir.mkdir(parents=True, exist_ok=True)
        self.__class__._active_specialist_scopes += 1
        self._entered = True
        try:
            src = self._model_or_factory
            self._model_or_factory = None
            model = src() if callable(src) and not isinstance(src, nn.Module) else src
            if not isinstance(model, nn.Module):
                raise Stage2ContractViolationError(
                    "model_or_factory did not yield an nn.Module"
                )
            self._write_converted_sharded_trunk_streaming(model)
            del model
            del src
        except Exception:
            self.cleanup()
            raise
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: object,
    ) -> None:
        self.cleanup()

    def cleanup(self) -> None:
        """Delete all scratch shards and index JSON idempotently."""
        if self._entered:
            self.__class__._active_specialist_scopes = max(
                0, self.__class__._active_specialist_scopes - 1
            )
            self._entered = False
        if self.scratch_dir.exists():
            shutil.rmtree(self.scratch_dir, ignore_errors=False)
        self.shard_paths.clear()

    def _write_converted_sharded_trunk_streaming(self, model: nn.Module) -> None:
        """Write one shard at a time via `StreamedSafetensorsShardWriter`."""
        sd = model.state_dict()
        expected_keys = expected_canonical_trunk_keys(self.num_hidden_layers)
        missing = [k for k in expected_keys if k not in sd]
        if missing:
            raise Stage2ContractViolationError(
                f"Converted model missing {len(missing)} canonical trunk keys "
                f"(0 raw-key fallback allowed): first={missing[0]}"
            )

        writer = StreamedSafetensorsShardWriter(
            self.scratch_dir,
            max_shard_bytes=self.max_shard_bytes,
            scope_label=self.scope_label,
        )
        for key in expected_keys:
            tensor = sd[key]
            if tensor.ndim != MATRIX_NDIM:
                raise Stage2ContractViolationError(
                    f"Canonical trunk key '{key}' must be 2D, "
                    f"got shape {tuple(tensor.shape)}"
                )
            writer.add_tensor(key, tensor)
            self.shapes_map[key] = (int(tensor.shape[0]), int(tensor.shape[1]))
        del sd

        fin = writer.finalize(
            extra_metadata={
                "canonical_trunk_count": len(expected_keys),
                "num_hidden_layers": self.num_hidden_layers,
            }
        )
        self.weight_map = dict(fin["weight_map"])
        self.dtypes_map = dict(fin["dtypes_map"])
        self.index_sha256 = str(fin["index_sha256"])
        self.shard_paths = list(fin["shard_paths"])
        self.shard_sha256s = dict(fin["shard_sha256s"])
        self.total_trunk_bytes = int(fin["total_bytes"])
        self.peak_shard_buffer_bytes = int(fin["peak_shard_buffer_bytes"])

    def validate_weight_map(
        self,
        expected_shapes: Mapping[str, tuple[int, int]] | None = None,
        *,
        expected_dtypes: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """Fail-closed per-shard `key -> shard_filename`, shape, dtype & SHA256."""
        expected_keys = expected_canonical_trunk_keys(self.num_hidden_layers)
        val = validate_sharded_safetensors_index(
            self.scratch_dir,
            IndexValidationSpec(
                expected_keys=expected_keys,
                expected_shapes=expected_shapes or self.shapes_map,
                expected_dtypes=expected_dtypes or (self.dtypes_map or None),
                require_2d=True,
            ),
            expected_index_sha256=self.index_sha256,
            expected_shard_sha256_by_filename=self.shard_sha256s,
        )
        return {
            "actual_dtypes": val["actual_dtypes"],
            "actual_shapes": val["actual_shapes"],
            "canonical_trunk_count": len(expected_keys),
            "index_sha256": val["index_sha256"],
            "shard_count": val["shard_count"],
            "shard_sha256s": val["shard_sha256s"],
            "total_trunk_bytes": self.total_trunk_bytes,
            "verified_1to1_bijection": True,
            "verified_byte_digests": True,
            "verified_per_shard_key_placement": True,
        }

    def get_tensor(
        self,
        canonical_key: str,
        *,
        verify_shard_sha256: bool = True,
    ) -> torch.Tensor:
        """Read a single `[d_out, d_in]` tensor from its digest-verified shard."""
        if canonical_key not in self.weight_map:
            raise Stage2ContractViolationError(
                f"Unknown canonical trunk key '{canonical_key}' in scratch index."
            )
        sf = self.weight_map[canonical_key]
        spath = self.scratch_dir / sf
        if verify_shard_sha256:
            exp_sha = self.shard_sha256s.get(sf)
            act_sha = compute_chunked_file_sha256(spath)
            if exp_sha is None or act_sha != exp_sha:
                raise Stage2ContractViolationError(
                    f"Scratch shard byte-digest tamper detected on '{sf}': "
                    f"actual={act_sha} != expected={exp_sha}"
                )
        with safe_open(str(spath), framework="pt", device="cpu") as fh:
            return fh.get_tensor(canonical_key)

    def stream_trunk_matrices(self) -> Iterator[tuple[str, torch.Tensor]]:
        """Verify all shard digests and yield `(canonical_key, weight_2d)`."""
        self.validate_weight_map()
        for key in expected_canonical_trunk_keys(self.num_hidden_layers):
            yield key, self.get_tensor(key, verify_shard_sha256=False)


def _resolve_svd_device(svd_device: str = "auto") -> torch.device:
    """Resolve 1-matrix-at-a-time SVD execution device (`auto` -> CUDA else CPU)."""
    norm = svd_device.strip().lower()
    if norm == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if norm == "cpu":
        return torch.device("cpu")
    if norm == "cuda" or norm.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise Stage2ContractViolationError(
                f"Requested svd_device={svd_device!r} when CUDA is unavailable!"
            )
        return torch.device(norm)
    raise Stage2ContractViolationError(f"Unsupported svd_device={svd_device!r}")


def _single_matrix_fp64_balanced_factors(
    delta_cpu_f64: torch.Tensor,
    *,
    rank: int,
    svd_device: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Compute truncated `(B_f64, A_f64)` 1 matrix at a time on `svd_device`."""
    dev = _resolve_svd_device(svd_device)
    eff_r = min(rank, int(delta_cpu_f64.shape[0]), int(delta_cpu_f64.shape[1]))
    work = delta_cpu_f64 if dev.type == "cpu" else delta_cpu_f64.to(device=dev)
    u_mat, s_vals, vh_mat = torch.linalg.svd(work, full_matrices=False)
    sqrt_s = torch.sqrt(s_vals[:eff_r].clamp(min=0.0))
    b_f64 = (u_mat[:, :eff_r] * sqrt_s[None, :]).to(device="cpu", dtype=torch.float64)
    a_f64 = (sqrt_s[:, None] * vh_mat[:eff_r, :]).to(device="cpu", dtype=torch.float64)
    del u_mat, s_vals, vh_mat, sqrt_s, work
    return b_f64, a_f64, dev.type


@dataclass(frozen=True)
class BalancedSvdStreamConfig:
    """Options for 1-matrix-at-a-time `stream_fp64_balanced_svd_factors`."""

    rank: int = 8
    output_dir: Path | None = None
    max_shard_bytes: int = DEFAULT_SINGLE_WRITER_MAX_BUFFER_BYTES
    svd_device: str = "auto"


def stream_fp64_balanced_svd_factors(
    base_scope: ShardedConvertedTrunkScratchScope,
    specialist_scope: ShardedConvertedTrunkScratchScope,
    *,
    rank: int = 8,
    output_dir: Path | None = None,
    config: BalancedSvdStreamConfig | None = None,
) -> dict[str, Any]:
    """Stream 1 `[d_out, d_in]` delta matrix at a time for exact FP64 balanced SVD."""
    cfg = config or BalancedSvdStreamConfig(rank=rank, output_dir=output_dir)
    eff_rank_cfg = cfg.rank
    eff_out_dir = cfg.output_dir if config is not None else output_dir
    resolved_dev = _resolve_svd_device(cfg.svd_device)

    base_scope.validate_weight_map()
    specialist_scope.validate_weight_map(expected_shapes=base_scope.shapes_map)

    writer = (
        StreamedSafetensorsShardWriter(
            eff_out_dir,
            max_shard_bytes=cfg.max_shard_bytes,
            scope_label="svd_balanced_factors",
        )
        if eff_out_dir is not None
        else None
    )
    factors: dict[str, dict[str, torch.Tensor]] = {}
    matrices_processed = 0
    max_fp64_matrix_bytes = 0
    max_rel_recon_err = 0.0

    for key, w_base in base_scope.stream_trunk_matrices():
        w_spec = specialist_scope.get_tensor(key, verify_shard_sha256=False)
        delta_fp64 = (w_spec.to(torch.float64) - w_base.to(torch.float64)).contiguous()
        del w_base, w_spec
        mat_bytes = delta_fp64.numel() * delta_fp64.element_size()
        max_fp64_matrix_bytes = max(max_fp64_matrix_bytes, mat_bytes)

        b_f64, a_f64, _ = _single_matrix_fp64_balanced_factors(
            delta_fp64, rank=eff_rank_cfg, svd_device=cfg.svd_device
        )
        b_bal = b_f64.to(torch.bfloat16)
        a_bal = a_f64.to(torch.bfloat16)
        del b_f64, a_f64

        recon = b_bal.to(torch.float64) @ a_bal.to(torch.float64)
        denom = float(torch.linalg.norm(delta_fp64).item())
        if denom > SVD_NORM_EPS:
            rel_err = float(torch.linalg.norm(delta_fp64 - recon).item()) / denom
            max_rel_recon_err = max(max_rel_recon_err, rel_err)
        del recon, delta_fp64

        if writer is not None:
            writer.add_tensor(f"{key}.B_bal", b_bal)
            writer.add_tensor(f"{key}.A_bal", a_bal)
        else:
            factors[key] = {"A_bal": a_bal, "B_bal": b_bal}
        matrices_processed += 1

    disk_sink_meta = writer.finalize() if writer is not None else None
    return {
        "actual_svd_execution_device": resolved_dev.type,
        "disk_sink": disk_sink_meta,
        "factors": factors,
        "matrices_processed": matrices_processed,
        "max_fp64_matrix_bytes": max_fp64_matrix_bytes,
        "max_rel_recon_err": max_rel_recon_err,
        "rank": eff_rank_cfg,
        "streamed_to_disk": writer is not None,
        "svd_device_requested": cfg.svd_device,
    }


def _elect_and_average_trimmed_inplace(trimmed: list[torch.Tensor]) -> torch.Tensor:
    """Disjoint sign-elected mean over `trimmed` in-place without `torch.stack`."""
    acc = trimmed[0].clone()
    for t_mat in trimmed[1:]:
        acc.add_(t_mat)
    elected_pos = acc > 0.0
    elected_neg = acc < 0.0
    acc.zero_()
    counts = torch.zeros(acc.shape, dtype=torch.int16)
    for t_mat in trimmed:
        agree = ((t_mat > 0.0) & elected_pos) | ((t_mat < 0.0) & elected_neg)
        t_mat.masked_fill_(~agree, 0.0)
        acc.add_(t_mat)
        counts.add_(agree.to(torch.int16))
        del agree
    del elected_pos, elected_neg
    counts.clamp_(min=1)
    acc.div_(counts)
    del counts
    return acc


def _trim_single_fp64_matrix_copy(
    delta: torch.Tensor,
    *,
    density: float,
) -> torch.Tensor:
    """Return a magnitude-trimmed FP64 copy without allocating `zeros_like`."""
    total_n = delta.numel()
    k_keep = max(1, math.ceil(density * total_n))
    if k_keep >= total_n:
        return delta.clone()
    abs_flat = delta.abs().reshape(-1)
    thresh = float(torch.kthvalue(abs_flat, total_n - k_keep + 1).values.item())
    del abs_flat
    out = delta.clone()
    out.masked_fill_(out.abs() < thresh, 0.0)
    return out


def _ties_merge_deltas(
    deltas: Sequence[torch.Tensor],
    *,
    density: float,
) -> torch.Tensor:
    """Trim, Elect Sign, and Disjoint Mean within `<= 3` working FP64 matrices."""
    trimmed = [_trim_single_fp64_matrix_copy(d, density=density) for d in deltas]
    merged = _elect_and_average_trimmed_inplace(trimmed)
    trimmed.clear()
    return merged


def _dare_ties_merge_deltas(
    deltas: Sequence[torch.Tensor],
    *,
    drop_rate: float,
    ties_density: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """DARE + TIES sign election using bool masks & in-place trim (`<= 3` working)."""
    keep_prob = 1.0 - drop_rate
    if keep_prob <= 0.0:
        raise Stage2ContractViolationError("DARE drop_rate must be strictly < 1.0")
    inv_keep = 1.0 / keep_prob
    trimmed: list[torch.Tensor] = []
    for delta in deltas:
        rnd = torch.rand(delta.shape, generator=generator, dtype=torch.float64)
        keep_mask = rnd < keep_prob
        del rnd
        t_mat = torch.where(keep_mask, delta * inv_keep, 0.0)
        del keep_mask
        total_n = t_mat.numel()
        k_keep = max(1, math.ceil(ties_density * total_n))
        if k_keep < total_n:
            abs_flat = t_mat.abs().reshape(-1)
            thresh = float(
                torch.kthvalue(abs_flat, total_n - k_keep + 1).values.item()
            )
            del abs_flat
            t_mat.masked_fill_(t_mat.abs() < thresh, 0.0)
        trimmed.append(t_mat)
    merged = _elect_and_average_trimmed_inplace(trimmed)
    trimmed.clear()
    return merged


@dataclass(frozen=True)
class FourArmMergeConfig:
    """Hyperparameters & shared `2.00 GiB` buffer cap for 4-arm baseline merges."""

    rank: int = 8
    task_arith_scale: float = 0.5
    ties_density: float = 0.5
    dare_drop_rate: float = 0.25
    seed: int = 20261212
    max_shard_bytes: int = DEFAULT_SINGLE_WRITER_MAX_BUFFER_BYTES
    max_total_writer_buffer_bytes: int = DEFAULT_SHARED_WRITER_MAX_TOTAL_BUFFER_BYTES
    svd_device: str = "auto"


FOUR_MERGE_ARM_NAMES: tuple[str, ...] = (
    "task_arithmetic",
    "ties",
    "dare_ties",
    "naive_factor_avg",
)


def _emit_single_key_four_arms_sequential(
    w_base_f64: torch.Tensor,
    deltas: Sequence[torch.Tensor],
    cfg: FourArmMergeConfig,
    gen: torch.Generator,
    emit_fn: Callable[[str, torch.Tensor], None],
) -> None:
    """Execute 4 sequential sub-blocks (`<= 6` concurrent FP64 matrices peak!)."""
    # Sub-block 1: Task Arithmetic -> emit BF16 -> free
    ta_acc = deltas[0].clone()
    for d_mat in deltas[1:]:
        ta_acc.add_(d_mat)
    ta_acc.mul_(cfg.task_arith_scale).add_(w_base_f64)
    emit_fn("task_arithmetic", ta_acc.to(torch.bfloat16))
    del ta_acc

    # Sub-block 2: TIES -> emit BF16 -> free
    ties_acc = _ties_merge_deltas(deltas, density=cfg.ties_density)
    ties_acc.add_(w_base_f64)
    emit_fn("ties", ties_acc.to(torch.bfloat16))
    del ties_acc

    # Sub-block 3: DARE-TIES -> emit BF16 -> free
    dare_acc = _dare_ties_merge_deltas(
        deltas,
        drop_rate=cfg.dare_drop_rate,
        ties_density=cfg.ties_density,
        generator=gen,
    )
    dare_acc.add_(w_base_f64)
    emit_fn("dare_ties", dare_acc.to(torch.bfloat16))
    del dare_acc

    # Sub-block 4: Naive Factor Avg (1-specialist-at-a-time SVD) -> emit BF16 -> free
    d_out, d_in = int(w_base_f64.shape[0]), int(w_base_f64.shape[1])
    eff_r = min(cfg.rank, d_out, d_in)
    b_avg = torch.zeros((d_out, eff_r), dtype=torch.float64)
    a_avg = torch.zeros((eff_r, d_in), dtype=torch.float64)
    for d_mat in deltas:
        b_i, a_i, _ = _single_matrix_fp64_balanced_factors(
            d_mat, rank=eff_r, svd_device=cfg.svd_device
        )
        b_avg.add_(b_i)
        a_avg.add_(a_i)
        del b_i, a_i
    b_avg.div_(float(len(deltas)))
    a_avg.div_(float(len(deltas)))
    nfa_merged = torch.addmm(w_base_f64, b_avg, a_avg)
    del b_avg, a_avg
    emit_fn("naive_factor_avg", nfa_merged.to(torch.bfloat16))
    del nfa_merged


def stream_four_arm_merges_to_disk(
    base_scope: ShardedConvertedTrunkScratchScope,
    specialist_scopes: Sequence[ShardedConvertedTrunkScratchScope],
    output_root: Path,
    *,
    config: FourArmMergeConfig | None = None,
) -> dict[str, Any]:
    """Stream all 4 merge arms sequentially under `SharedShardWriterMemoryBudget`."""
    if not specialist_scopes:
        raise Stage2ContractViolationError(
            "At least one specialist scope is required for 4-arm merging."
        )
    cfg = config or FourArmMergeConfig()
    resolved_dev = _resolve_svd_device(cfg.svd_device)
    base_scope.validate_weight_map()
    for sc in specialist_scopes:
        sc.validate_weight_map(expected_shapes=base_scope.shapes_map)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(cfg.seed)

    shared_budget = SharedShardWriterMemoryBudget(
        max_total_buffer_bytes=cfg.max_total_writer_buffer_bytes
    )
    writers = {
        arm: StreamedSafetensorsShardWriter(
            Path(output_root) / arm,
            max_shard_bytes=cfg.max_shard_bytes,
            scope_label=f"merge_{arm}",
            shared_budget=shared_budget,
        )
        for arm in FOUR_MERGE_ARM_NAMES
    }
    matrices_streamed = 0
    peak_per_key_working_bytes = 0
    peak_fp64_matrix_equiv = 1 + len(specialist_scopes) + 3

    for key, w_base in base_scope.stream_trunk_matrices():
        w_base_f64 = w_base.to(torch.float64)
        del w_base
        deltas = [
            sc.get_tensor(key, verify_shard_sha256=False).to(torch.float64)
            - w_base_f64
            for sc in specialist_scopes
        ]
        single_mat_bytes = w_base_f64.numel() * w_base_f64.element_size()
        peak_per_key_working_bytes = max(
            peak_per_key_working_bytes,
            peak_fp64_matrix_equiv * single_mat_bytes,
        )

        def _write_arm(
            arm_name: str,
            mat_bf16: torch.Tensor,
            cur_key: str = key,
        ) -> None:
            writers[arm_name].add_tensor(cur_key, mat_bf16)

        _emit_single_key_four_arms_sequential(
            w_base_f64, deltas, cfg, gen, _write_arm
        )
        matrices_streamed += 1
        del w_base_f64, deltas

    arm_sinks: dict[str, Any] = {}
    for arm, writer in writers.items():
        fin = writer.finalize(
            extra_metadata={
                "arm_name": arm,
                "canonical_trunk_count": matrices_streamed,
                "num_hidden_layers": base_scope.num_hidden_layers,
            }
        )
        arm_sinks[arm] = {
            "index_path": str(fin["index_path"]),
            "index_sha256": fin["index_sha256"],
            "peak_shard_buffer_bytes": fin["peak_shard_buffer_bytes"],
            "shard_count": fin["shard_count"],
            "shard_sha256s": fin["shard_sha256s"],
            "total_bytes": fin["total_bytes"],
        }

    return {
        "actual_svd_execution_device": resolved_dev.type,
        "arm_sinks": arm_sinks,
        "arms_verified": sorted(arm_sinks.keys()),
        "matrices_streamed": matrices_streamed,
        "max_concurrent_fp64_matrix_equivalents": peak_fp64_matrix_equiv,
        "peak_combined_writer_buffer_bytes": shared_budget.peak_total_buffer_bytes,
        "peak_per_key_fp64_working_bytes": peak_per_key_working_bytes,
        "retained_full_trunks_in_ram": 0,
        "shared_writer_max_total_buffer_bytes": shared_budget.max_total_buffer_bytes,
    }


def stream_four_arm_merges(
    base_scope: ShardedConvertedTrunkScratchScope,
    specialist_scopes: Sequence[ShardedConvertedTrunkScratchScope],
    *,
    config: FourArmMergeConfig | None = None,
    output_root: Path | None = None,
) -> dict[str, Any]:
    """Stream 4-arm merges to disk (preferred) or return compact sequential tensors."""
    cfg = config or FourArmMergeConfig()
    if output_root is not None:
        return stream_four_arm_merges_to_disk(
            base_scope,
            specialist_scopes,
            output_root,
            config=cfg,
        )
    if not specialist_scopes:
        raise Stage2ContractViolationError(
            "At least one specialist scope is required for 4-arm merging."
        )
    base_scope.validate_weight_map()
    for sc in specialist_scopes:
        sc.validate_weight_map(expected_shapes=base_scope.shapes_map)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(cfg.seed)
    merged: dict[str, dict[str, torch.Tensor]] = {
        arm: {} for arm in FOUR_MERGE_ARM_NAMES
    }
    for key, w_base in base_scope.stream_trunk_matrices():
        w_base_f64 = w_base.to(torch.float64)
        del w_base
        deltas = [
            sc.get_tensor(key, verify_shard_sha256=False).to(torch.float64)
            - w_base_f64
            for sc in specialist_scopes
        ]

        def _store_arm(
            arm_name: str,
            mat_bf16: torch.Tensor,
            cur_key: str = key,
        ) -> None:
            merged[arm_name][cur_key] = mat_bf16

        _emit_single_key_four_arms_sequential(
            w_base_f64, deltas, cfg, gen, _store_arm
        )
        del w_base_f64, deltas
    return merged


# ---------------------------------------------------------------------------
# 3. All-59-Model Deterministic A100-80GB / H100 VRAM, Host-RAM, & Budget Plan
# ---------------------------------------------------------------------------


def compute_single_matrix_fp64_mib(d_out: int, d_in: int) -> float:
    """Exact MiB required for a single `[d_out, d_in]` FP64 matrix."""
    return round(float(d_out * d_in * 8) / float(1024**2), 4)


@dataclass(frozen=True)
class VramPlannerConfig:
    """Configuration for `compute_stage2_8b_vram_and_throughput_plan`."""

    sensing_micro_batch_size: int = 4
    sensing_seq_len: int = 512
    eval_batch_size: int = 16
    eval_seq_len: int = STAGE2_EVAL_SEQ_LEN_BUDGET
    hyper_tangent_rank: int = 32
    hyper_tangent_meta_params: int = 180_000_000
    n_stage2_subjects: int = 59
    n_lofo_folds: int = 7
    n_eval_arms: int = 20
    single_writer_buffer_bytes: int = DEFAULT_SINGLE_WRITER_MAX_BUFFER_BYTES
    shared_four_writer_buffer_bytes: int = DEFAULT_SHARED_WRITER_MAX_TOTAL_BUFFER_BYTES
    peak_concurrent_fp64_merge_matrices: int = PEAK_CONCURRENT_FP64_MERGE_MATRICES


def _compute_three_phase_host_ram_gib(
    sp: Stage2ArchSpec,
    cfg: VramPlannerConfig,
    bf16_weights_gib: float,
    max_mat_elems: int,
) -> dict[str, float]:
    """Compute exact 3-phase peak host RAM from actual runtime writer/FP64 constants."""
    gib = float(1024**3)
    if (
        FOUR_CONCURRENT_MERGE_WRITERS * cfg.single_writer_buffer_bytes
        > cfg.shared_four_writer_buffer_bytes
    ):
        raise Stage2ContractViolationError(
            "4 x single_writer_buffer_bytes exceeds shared_four_writer_buffer_bytes!"
        )
    single_writer_gib = float(cfg.single_writer_buffer_bytes) / gib
    shared_four_writer_gib = float(cfg.shared_four_writer_buffer_bytes) / gib
    max_mat_bf16_gib = float(max_mat_elems * 2) / gib
    max_mat_fp64_gib = float(max_mat_elems * 8) / gib
    reload_chunk_temp_gib = float(MAX_RELOAD_EXTRA_BYTES_ABOVE_BF16_MODEL) / gib
    probe_logits_cpu_gib = (
        float(DEFAULT_EXPORT_PROBE_TOKEN_COUNT * sp.vocab_size * 4) / gib
    )

    phase1_gib = (
        bf16_weights_gib
        + single_writer_gib
        + max_mat_bf16_gib
        + HOST_PYTHON_SAFETENSORS_OVERHEAD_GIB
    )
    phase2_gib = (
        shared_four_writer_gib
        + (float(cfg.peak_concurrent_fp64_merge_matrices) * max_mat_fp64_gib)
        + (3.0 * max_mat_bf16_gib)
        + HOST_PYTHON_SAFETENSORS_OVERHEAD_GIB
    )
    phase3_gib = (
        (float(PEAK_CONCURRENT_FULL_BF16_MODELS) * bf16_weights_gib)
        + reload_chunk_temp_gib
        + (2.0 * probe_logits_cpu_gib)
        + HOST_PYTHON_SAFETENSORS_OVERHEAD_GIB
    )
    peak_host_gib = max(phase1_gib, phase2_gib, phase3_gib)
    if (
        peak_host_gib
        > STAGE2_HOST_RAM_SINGLE_MODEL_STREAM_CEILING_GIB + VRAM_BOUND_EPS
    ):
        raise Stage2ContractViolationError(
            f"{sp.name}: 3-phase peak host RAM {peak_host_gib:.4f} GiB exceeds "
            f"{STAGE2_HOST_RAM_SINGLE_MODEL_STREAM_CEILING_GIB:.1f} GiB ceiling!"
        )
    return {
        "peak_streamed_host_ram_gib": round(peak_host_gib, 4),
        "phase1_single_trunk_conversion_gib": round(phase1_gib, 4),
        "phase2_four_writer_streamed_merge_and_svd_gib": round(phase2_gib, 4),
        "reload_only_verification_ram_gib": round(phase3_gib, 4),
    }


def _compute_single_spec_vram_plan(
    sp: Stage2ArchSpec,
    cfg: VramPlannerConfig,
) -> dict[str, Any]:
    """Compute exact VRAM (`seq_len=2048`) and 3-phase live host RAM (`<18.0 GiB`)."""
    gib = float(1024**3)
    mib = float(1024**2)

    embed_head_params = (
        sp.vocab_size * sp.hidden_size * (1 if sp.tie_word_embeddings else 2)
    )
    trunk_params = max(0, sp.unique_params - embed_head_params)
    bf16_weights_gib = (sp.unique_params * 2) / gib

    proj_shapes = sp.expected_projection_shapes()
    scale_count = sp.num_hidden_layers * sum(
        d_out for d_out, _ in proj_shapes.values()
    )
    int8_weights_gib = (
        trunk_params * 1 + scale_count * 4 + embed_head_params * 2
    ) / gib

    single_logit_slab_gib = (
        cfg.sensing_micro_batch_size * cfg.sensing_seq_len * sp.vocab_size * 4
    ) / gib
    dual_kl_logit_slab_gib = 2.0 * single_logit_slab_gib
    if dual_kl_logit_slab_gib > STAGE2_LOGIT_SLAB_CEILING_GIB + VRAM_BOUND_EPS:
        raise Stage2ContractViolationError(
            f"{sp.name}: dual FP32 KL logit slab {dual_kl_logit_slab_gib:.4f} GiB "
            f"exceeds {STAGE2_LOGIT_SLAB_CEILING_GIB:.2f} GiB ceiling!"
        )

    kv_cache_eval_gib = (
        2
        * sp.num_hidden_layers
        * cfg.eval_batch_size
        * cfg.eval_seq_len
        * sp.kv_proj_out_dim
        * 2
    ) / gib
    sdpa_eval_act_gib = (
        cfg.eval_batch_size
        * cfg.eval_seq_len
        * (2 * sp.hidden_size + 2 * sp.q_proj_out_dim + 2 * sp.intermediate_size)
        * 2
    ) / gib
    sensing_act_gib = (
        cfg.sensing_micro_batch_size
        * cfg.sensing_seq_len
        * (4 * sp.hidden_size + 2 * sp.q_proj_out_dim + 3 * sp.intermediate_size)
        * 2
    ) / gib

    adapter_params = sp.num_hidden_layers * sum(
        cfg.hyper_tangent_rank * (d_out + d_in)
        for d_out, d_in in proj_shapes.values()
    )
    adapter_bf16_plus_grad_gib = (adapter_params * 4) / gib
    hyper_meta_state_gib = (cfg.hyper_tangent_meta_params * 16) / gib
    cuda_runtime_and_frag_gib = 3.5

    peak_sensing_vram_gib = (
        bf16_weights_gib
        + dual_kl_logit_slab_gib
        + sensing_act_gib
        + cuda_runtime_and_frag_gib
    )
    peak_int8_kl_train_vram_gib = (
        int8_weights_gib
        + adapter_bf16_plus_grad_gib
        + hyper_meta_state_gib
        + dual_kl_logit_slab_gib
        + (2.0 * sensing_act_gib)
        + cuda_runtime_and_frag_gib
    )
    peak_eval_vram_gib = (
        bf16_weights_gib
        + kv_cache_eval_gib
        + sdpa_eval_act_gib
        + cuda_runtime_and_frag_gib
    )

    model_peak_gib = max(
        peak_sensing_vram_gib,
        peak_int8_kl_train_vram_gib,
        peak_eval_vram_gib,
    )
    headroom_gib = STAGE2_GPU_TOTAL_VRAM_GIB - model_peak_gib
    headroom_l40s_gib = L40S_48GB_TOTAL_VRAM_GIB - model_peak_gib
    if model_peak_gib > STAGE2_PEAK_VRAM_CEILING_GIB + VRAM_BOUND_EPS:
        raise Stage2ContractViolationError(
            f"{sp.name}: peak VRAM {model_peak_gib:.3f} GiB exceeds "
            f"{STAGE2_PEAK_VRAM_CEILING_GIB:.1f} GiB ceiling!"
        )
    if headroom_gib < STAGE2_MIN_VRAM_HEADROOM_GIB - VRAM_BOUND_EPS:
        raise Stage2ContractViolationError(
            f"{sp.name}: VRAM headroom {headroom_gib:.3f} GiB < "
            f"{STAGE2_MIN_VRAM_HEADROOM_GIB:.1f} GiB minimum!"
        )

    max_mat_shape = max(proj_shapes.values(), key=lambda pair: pair[0] * pair[1])
    max_mat_elems = max_mat_shape[0] * max_mat_shape[1]
    max_mat_fp64_mib = (max_mat_elems * 8) / mib
    host_phases = _compute_three_phase_host_ram_gib(
        sp, cfg, bf16_weights_gib, max_mat_elems
    )

    return {
        "bf16_weights_gb_decimal": round((sp.unique_params * 2) / 1e9, 4),
        "bf16_weights_gib": round(bf16_weights_gib, 4),
        "dual_kl_fp32_logit_slab_gib": round(dual_kl_logit_slab_gib, 4),
        "eval_kv_cache_gib": round(kv_cache_eval_gib, 4),
        "eval_sdpa_activations_gib": round(sdpa_eval_act_gib, 4),
        "family_group": sp.family_group,
        "head_dim": sp.head_dim,
        "headroom_on_48gib_l40s_gib": round(headroom_l40s_gib, 4),
        "headroom_on_80gib_gib": round(headroom_gib, 4),
        "hidden_size": sp.hidden_size,
        "int8_weights_gib": round(int8_weights_gib, 4),
        "intermediate_size": sp.intermediate_size,
        "kv_proj_out_dim": sp.kv_proj_out_dim,
        "largest_matrix_shape": [max_mat_shape[0], max_mat_shape[1]],
        "max_single_matrix_fp64_mib": round(max_mat_fp64_mib, 4),
        "model_type": sp.model_type,
        "name": sp.name,
        "native_qk_norm_count": sp.native_qk_norm_count,
        "num_attention_heads": sp.num_attention_heads,
        "num_hidden_layers": sp.num_hidden_layers,
        "num_key_value_heads": sp.num_key_value_heads,
        "peak_eval_vram_gib": round(peak_eval_vram_gib, 4),
        "peak_int8_kl_train_vram_gib": round(peak_int8_kl_train_vram_gib, 4),
        "peak_sensing_vram_gib": round(peak_sensing_vram_gib, 4),
        **host_phases,
        "q_proj_out_dim": sp.q_proj_out_dim,
        "repo_id": sp.repo_id,
        "single_fp32_logit_slab_gib": round(single_logit_slab_gib, 4),
        "trunk_projection_count": sp.trunk_projection_count,
        "unique_params": sp.unique_params,
        "vocab_size": sp.vocab_size,
        "worst_case_peak_vram_gib": round(model_peak_gib, 4),
    }


@dataclass(frozen=True)
class Stage2WorkerDecoratorSpec:
    """Frozen Modal worker decorator spec for programmatic reservation bounds."""

    gate_id: str
    wave_id: str
    worker_role: str
    gpu_type: str | None
    n_workers: int
    cpu_cores: float
    memory_mib: int
    decorated_timeout_sec: int
    container_overhead_sec: float = MODAL_CONTAINER_OVERHEAD_SEC
    projected_hours: float = 0.0
    description: str = ""

    @property
    def published_gpu_rate_usd_per_sec(self) -> float:
        """Exact published Modal per-second GPU rate (`https://modal.com/pricing`)."""
        if self.gpu_type is None:
            return 0.0
        if self.gpu_type == "A100-80GB":
            return A100_80GB_PUBLISHED_USD_PER_SEC
        if self.gpu_type in {"L40S", "L40S-48GB"}:
            return L40S_48GB_PUBLISHED_USD_PER_SEC
        if self.gpu_type == "H100-80GB":
            return H100_80GB_PUBLISHED_USD_PER_SEC
        raise Stage2ContractViolationError(
            f"Unsupported Modal gpu_type={self.gpu_type!r} in {self.wave_id}"
        )

    @property
    def published_host_cpu_ram_rate_usd_per_hr(self) -> float:
        """Exact published Modal CPU + RAM hourly rate for `(cpu_cores, memory_mib)`."""
        mem_gib = float(self.memory_mib) / 1024.0
        per_sec = (
            float(self.cpu_cores) * MODAL_CPU_CORE_PUBLISHED_USD_PER_SEC
            + mem_gib * MODAL_MEMORY_GIB_PUBLISHED_USD_PER_SEC
        )
        return round(per_sec * SECONDS_PER_HOUR, 6)

    @property
    def rate_usd_per_hr(self) -> float:
        """All-in hourly reservation rate verified >= published GPU + CPU + RAM rate."""
        host_hr = self.published_host_cpu_ram_rate_usd_per_hr
        if self.gpu_type is None:
            if host_hr > CPU_JUDGE_4CPU_USD_PER_HR + VRAM_BOUND_EPS:
                raise Stage2ContractViolationError(
                    f"CPU worker {self.wave_id} published CPU+RAM rate "
                    f"${host_hr:.6f}/hr > ${CPU_JUDGE_4CPU_USD_PER_HR:.4f}/hr!"
                )
            return CPU_JUDGE_4CPU_USD_PER_HR
        if host_hr > GPU_HOST_CPU_RAM_OVERHEAD_USD_PER_HR + VRAM_BOUND_EPS:
            raise Stage2ContractViolationError(
                f"GPU worker {self.wave_id} published CPU+RAM rate "
                f"${host_hr:.6f}/hr > ${GPU_HOST_CPU_RAM_OVERHEAD_USD_PER_HR:.4f}/hr!"
            )
        gpu_hr = round(self.published_gpu_rate_usd_per_sec * SECONDS_PER_HOUR, 6)
        return round(gpu_hr + GPU_HOST_CPU_RAM_OVERHEAD_USD_PER_HR, 6)

    def to_batch_reservation_spec(
        self,
        *,
        study_id: str = "flagship1_stage2_8b",
    ) -> BatchReservationSpec:
        """Convert this worker decorator spec into a `BatchReservationSpec`."""
        return BatchReservationSpec(
            study_id=study_id,
            stage=self.wave_id,
            decorated_timeout_sec=self.decorated_timeout_sec,
            n_workers=self.n_workers,
            rate_usd_per_hr=self.rate_usd_per_hr,
            container_overhead_sec=self.container_overhead_sec,
        )

    @property
    def upper_bound_usd(self) -> float:
        """Exact programmatic `BatchReservationSpec.upper_bound_usd` for this wave."""
        return self.to_batch_reservation_spec().upper_bound_usd


def build_stage2_frozen_worker_decorator_specs(
    cfg: VramPlannerConfig | None = None,
) -> tuple[Stage2WorkerDecoratorSpec, ...]:
    """Return frozen 7-wave worker decorator table across Gate 2A & Gate 2B."""
    eff = cfg or VramPlannerConfig()
    return (
        Stage2WorkerDecoratorSpec(
            gate_id="gate_2a_core_atlas_and_repeated_panel",
            wave_id="gate2a_wave1_atlas_59_sensing_and_svd",
            worker_role="atlas_59_sensing_and_balanced_svd_worker",
            gpu_type="A100-80GB",
            n_workers=4,
            cpu_cores=2.0,
            memory_mib=19456,
            decorated_timeout_sec=1770,
            container_overhead_sec=MODAL_CONTAINER_OVERHEAD_SEC,
            projected_hours=1.64,
            description=(
                f"Core {eff.n_stage2_subjects}-node MUAT-Atlas sensing + "
                f"prospective CUDA FP64 balanced SVD"
            ),
        ),
        Stage2WorkerDecoratorSpec(
            gate_id="gate_2a_core_atlas_and_repeated_panel",
            wave_id="gate2a_wave2_regime_a_fit_ta_merge_and_regime_b_transfer",
            worker_role="regime_a_fit_ta_merge_and_20arm_master_freeze_worker",
            gpu_type="A100-80GB",
            n_workers=2,
            cpu_cores=2.0,
            memory_mib=19456,
            decorated_timeout_sec=2670,
            container_overhead_sec=MODAL_CONTAINER_OVERHEAD_SEC,
            projected_hours=1.00,
            description=(
                "Qwen2.5-7B Regime-A INT8-KL Fit + streamed Task Arithmetic merge "
                "+ Qwen3-8B / Llama-3.1-8B Regime-B transfer + 20-arm master freeze"
            ),
        ),
        Stage2WorkerDecoratorSpec(
            gate_id="gate_2a_core_atlas_and_repeated_panel",
            wave_id="gate2a_wave3_stage1_exact_repeated_panel_640_gen",
            worker_role="gate2a_6arm_repeated_panel_640_gen_worker",
            gpu_type="L40S-48GB",
            n_workers=3,
            cpu_cores=2.0,
            memory_mib=19456,
            decorated_timeout_sec=2070,
            container_overhead_sec=MODAL_CONTAINER_OVERHEAD_SEC,
            projected_hours=0.91,
            description=(
                "6 Gate-2A decision arms (incl. rega_qwen25_7b:task_arithmetic) on "
                "exact Stage-1B repeated panel (stage1_exact_repeated_panel_640)"
            ),
        ),
        Stage2WorkerDecoratorSpec(
            gate_id="gate_2a_core_atlas_and_repeated_panel",
            wave_id="gate2a_wave4_cpu_judge_and_gate_decision",
            worker_role="gate2a_isolated_cpu_judge_worker",
            gpu_type=None,
            n_workers=1,
            cpu_cores=STAGE2_CPU_JUDGE_EXPORT_WORKER_CPU_CORES,
            memory_mib=STAGE2_CPU_JUDGE_EXPORT_WORKER_MEMORY_MIB,
            decorated_timeout_sec=2445,
            container_overhead_sec=MODAL_CONTAINER_OVERHEAD_SEC,
            projected_hours=0.35,
            description=(
                "24 GiB isolated CPU coding/math/IFEval judge + Gate-2A STOP/PROCEED "
                "(vs anchor:qwen25_7b_origin, rega_qwen25_7b:task_arithmetic, & Qwen3)"
            ),
        ),
        Stage2WorkerDecoratorSpec(
            gate_id="gate_2b_conditional_remaining14_and_extended_suite",
            wave_id="gate2b_wave1_remaining_lofo_ablations_and_merges",
            worker_role="gate2b_remaining_lofo_and_3merge_worker",
            gpu_type="A100-80GB",
            n_workers=4,
            cpu_cores=2.0,
            memory_mib=19456,
            decorated_timeout_sec=1770,
            container_overhead_sec=MODAL_CONTAINER_OVERHEAD_SEC,
            projected_hours=1.38,
            description=(
                f"Conditional remaining {eff.n_lofo_folds}-fold LOFO ablations 1-3 "
                f"+ TIES/DARE-TIES/NFA merges (iff Gate 2A PROCEED_TO_GATE_2B)"
            ),
        ),
        Stage2WorkerDecoratorSpec(
            gate_id="gate_2b_conditional_remaining14_and_extended_suite",
            wave_id="gate2b_wave2_remaining14_and_within8b_extended_gen",
            worker_role="gate2b_remaining14_and_extended_gen_worker",
            gpu_type="L40S-48GB",
            n_workers=4,
            cpu_cores=2.0,
            memory_mib=19456,
            decorated_timeout_sec=2670,
            container_overhead_sec=MODAL_CONTAINER_OVERHEAD_SEC,
            projected_hours=2.09,
            description=(
                f"Remaining 14 disjoint pre-frozen arms (completing {eff.n_eval_arms} "
                f"arms at <=1 sealed look/arm) + optional within-8B extended suite"
            ),
        ),
        Stage2WorkerDecoratorSpec(
            gate_id="gate_2b_conditional_remaining14_and_extended_suite",
            wave_id="gate2b_wave3_cpu_judge_and_sharded_export",
            worker_role="gate2b_isolated_cpu_judge_and_export_worker",
            gpu_type=None,
            n_workers=2,
            cpu_cores=STAGE2_CPU_JUDGE_EXPORT_WORKER_CPU_CORES,
            memory_mib=STAGE2_CPU_JUDGE_EXPORT_WORKER_MEMORY_MIB,
            decorated_timeout_sec=1770,
            container_overhead_sec=MODAL_CONTAINER_OVERHEAD_SEC,
            projected_hours=0.52,
            description=(
                "24 GiB remaining 14-arm isolated CPU judge + combined 20-arm "
                "conditional table + zero-dual-model chunked sharded BF16 export"
            ),
        ),
    )


STAGE2_FROZEN_WORKER_DECORATOR_SPECS: tuple[Stage2WorkerDecoratorSpec, ...] = (
    build_stage2_frozen_worker_decorator_specs()
)


def _serialize_worker_spec_wave(spec: Stage2WorkerDecoratorSpec) -> dict[str, Any]:
    """Serialize one `Stage2WorkerDecoratorSpec` with programmatic reservation bound."""
    batch_spec = spec.to_batch_reservation_spec()
    tier = spec.gpu_type if spec.gpu_type is not None else "CPU-4vCPU"
    return {
        "all_in_rate_usd_per_hr": spec.rate_usd_per_hr,
        "compute_tier": tier,
        "container_overhead_sec": spec.container_overhead_sec,
        "cpu_cores": spec.cpu_cores,
        "decorator_timeout_sec": spec.decorated_timeout_sec,
        "description": spec.description,
        "gate_id": spec.gate_id,
        "gpu_type": spec.gpu_type,
        "hard_decorator_reservation_bound_usd": batch_spec.upper_bound_usd,
        "memory_mib": spec.memory_mib,
        "n_shards": spec.n_workers,
        "n_workers": spec.n_workers,
        "projected_hours": spec.projected_hours,
        "projected_metered_cost_usd": round(
            spec.projected_hours * spec.rate_usd_per_hr, 6
        ),
        "published_gpu_rate_usd_per_sec": spec.published_gpu_rate_usd_per_sec,
        "published_host_cpu_ram_rate_usd_per_hr": (
            spec.published_host_cpu_ram_rate_usd_per_hr
        ),
        "upper_bound_usd": batch_spec.upper_bound_usd,
        "wave_id": spec.wave_id,
        "worker_role": spec.worker_role,
    }


def _build_stage2_wave_budget_table(cfg: VramPlannerConfig) -> dict[str, Any]:
    """Derive 2-Gate Stage-2 budget programmatically from published Modal rates."""
    worker_specs = build_stage2_frozen_worker_decorator_specs(cfg)
    a100_all_in = round(
        A100_80GB_GPU_USD_PER_HR + GPU_HOST_CPU_RAM_OVERHEAD_USD_PER_HR, 6
    )
    l40s_all_in = round(
        L40S_48GB_GPU_USD_PER_HR + GPU_HOST_CPU_RAM_OVERHEAD_USD_PER_HR, 6
    )

    gate_2a_specs = [
        s for s in worker_specs if s.gate_id == "gate_2a_core_atlas_and_repeated_panel"
    ]
    gate_2b_specs = [
        s
        for s in worker_specs
        if s.gate_id == "gate_2b_conditional_remaining14_and_extended_suite"
    ]
    gate_2a_waves = [_serialize_worker_spec_wave(s) for s in gate_2a_specs]
    gate_2b_waves = [_serialize_worker_spec_wave(s) for s in gate_2b_specs]

    gate_2a_hard = round(sum(s.upper_bound_usd for s in gate_2a_specs), 6)
    gate_2a_proj = round(
        sum(w["projected_metered_cost_usd"] for w in gate_2a_waves), 4
    )
    gate_2b_hard = round(sum(s.upper_bound_usd for s in gate_2b_specs), 6)
    gate_2b_proj = round(
        sum(w["projected_metered_cost_usd"] for w in gate_2b_waves), 4
    )
    combined_hard = round(gate_2a_hard + gate_2b_hard, 6)
    combined_proj = round(gate_2a_proj + gate_2b_proj, 4)
    cumulative_worst_case_usd = round(
        PRE_STAGE2_TOTAL_BASELINE_USD + combined_hard, 6
    )
    remaining_project_buffer_usd = round(
        PROJECT_ABSOLUTE_CEILING_USD - cumulative_worst_case_usd, 6
    )
    if (
        abs(sum(s.upper_bound_usd for s in gate_2a_specs) - gate_2a_hard)
        > BUDGET_SUM_ABS_TOL
        or abs(sum(s.upper_bound_usd for s in gate_2b_specs) - gate_2b_hard)
        > BUDGET_SUM_ABS_TOL
        or abs(sum(s.upper_bound_usd for s in worker_specs) - combined_hard)
        > BUDGET_SUM_ABS_TOL
    ):
        raise Stage2ContractViolationError(
            "Programmatic worker_spec.upper_bound_usd sum drift > 1e-6!"
        )
    if (
        gate_2a_hard > GATE_2A_HARD_RESERVATION_CEILING_USD + BUDGET_SUM_ABS_TOL
        or gate_2b_hard > GATE_2B_HARD_RESERVATION_CEILING_USD + BUDGET_SUM_ABS_TOL
        or combined_hard
        > STAGE2_MAX_PERMITTED_COMBINED_RESERVATION_USD + BUDGET_SUM_ABS_TOL
        or cumulative_worst_case_usd > PROJECT_ABSOLUTE_CEILING_USD + BUDGET_SUM_ABS_TOL
    ):
        raise Stage2ContractViolationError(
            f"Stage-2 2-gate budget exceeds funded $100 cap: "
            f"2A={gate_2a_hard}, 2B={gate_2b_hard}, cum={cumulative_worst_case_usd}"
        )

    for cpu_spec in (s for s in worker_specs if s.gpu_type is None):
        if cpu_spec.memory_mib < STAGE2_CPU_JUDGE_EXPORT_WORKER_MEMORY_MIB:
            raise Stage2ContractViolationError(
                f"Stage-2 CPU judge/export worker '{cpu_spec.wave_id}' memory_mib="
                f"{cpu_spec.memory_mib} < {STAGE2_CPU_JUDGE_EXPORT_WORKER_MEMORY_MIB} "
                "(24 GiB required for >8 GiB Phase-3 reload headroom)!"
            )

    all_waves = [*gate_2a_waves, *gate_2b_waves]
    return {
        "a100_80gb_all_in_rate_usd_per_hr": a100_all_in,
        "a100_80gb_gpu_rate_usd_per_hr": A100_80GB_GPU_USD_PER_HR,
        "a100_80gb_published_rate_usd_per_sec": A100_80GB_PUBLISHED_USD_PER_SEC,
        "a100_80gb_hard_worst_case_decorator_reservation_bound_usd": combined_hard,
        "a100_80gb_projected_metered_cost_usd": combined_proj,
        "a100_80gb_projected_total_usd": combined_proj,
        "active_project_billing_guard_cap_usd": ACTIVE_PROJECT_BILLING_GUARD_CAP_USD,
        "combined_gate_2a_plus_2b_hard_reservation_ceiling_usd": combined_hard,
        "combined_gate_2a_plus_2b_projected_metered_usd": combined_proj,
        "container_overhead_sec": MODAL_CONTAINER_OVERHEAD_SEC,
        "cpu_judge_export_published_rate_usd_per_hr": (
            STAGE2_CPU_JUDGE_EXPORT_PUBLISHED_RATE_USD_PER_HR
        ),
        "cpu_judge_export_worker_cpu_cores": STAGE2_CPU_JUDGE_EXPORT_WORKER_CPU_CORES,
        "cpu_judge_export_worker_memory_mib": STAGE2_CPU_JUDGE_EXPORT_WORKER_MEMORY_MIB,
        "cpu_judge_rate_usd_per_hr": CPU_JUDGE_4CPU_USD_PER_HR,
        "cumulative_all_time_project_worst_case_usd": cumulative_worst_case_usd,
        "current_effective_obligations_usd": PRE_STAGE2_EFFECTIVE_OBLIGATIONS_USD,
        "current_stage2_gpu_authority_usd": 0.0,
        "funded_within_100_project_cap_verified": True,
        "gates": {
            "gate_2a": {
                "decision_arms": [
                    "anchor:qwen25_7b_origin",
                    "rega_qwen25_7b:task_arithmetic",
                    "rega_qwen25_7b:hyper_tangent_bf16",
                    "anchor:qwen3_8b_origin",
                    "regb_qwen3_8b:hyper_tangent_bf16",
                    "regb_qwen3_8b:hyper_tangent_int8_qlora",
                ],
                "gate_scope": (
                    "Core 59-node MUAT-Atlas sensing + Qwen2.5-7B Regime-A Fit + "
                    "streamed Task Arithmetic merge + Qwen3-8B / Llama-3.1-8B "
                    "Regime-B Transfer + Freeze-2A (20-arm recipes + 6-arm live "
                    "materialized weights) + 6-arm Gate-2A look on "
                    "stage1_exact_repeated_panel_640"
                ),
                "hard_decorator_reservation_bound_usd": gate_2a_hard,
                "projected_metered_cost_usd": gate_2a_proj,
                "unlock_prerequisite": (
                    "Stage-1B completion + explicit Max & Astra Gate-2A GPU release"
                ),
                "waves": gate_2a_waves,
            },
            "gate_2b": {
                "conditional_unlock_rule": (
                    "Unlocked ONLY if Gate 2A persists PROCEED_TO_GATE_2B on disk "
                    "(rega_qwen25_7b:hyper_tangent_bf16 > max(origin, task_arithmetic) "
                    "AND regb_qwen3_8b:hyper_tangent_bf16 > anchor:qwen3_8b_origin)"
                ),
                "gate_scope": (
                    "Conditional Freeze-2B (chained to Freeze-2A + Gate-2A receipt & "
                    "claim SHA-256 + 14-arm live materialized weights under identical "
                    "Freeze-2A recipes) + 14 disjoint Gate-2B arms & 24 GiB BF16 export"
                ),
                "hard_decorator_reservation_bound_usd": gate_2b_hard,
                "projected_metered_cost_usd": gate_2b_proj,
                "waves": gate_2b_waves,
            },
        },
        "gpu_host_cpu_ram_overhead_usd_per_hr": GPU_HOST_CPU_RAM_OVERHEAD_USD_PER_HR,
        "l40s_48gb_all_in_rate_usd_per_hr": l40s_all_in,
        "l40s_48gb_gpu_rate_usd_per_hr": L40S_48GB_GPU_USD_PER_HR,
        "l40s_48gb_published_rate_usd_per_sec": L40S_48GB_PUBLISHED_USD_PER_SEC,
        "modal_cpu_core_published_rate_usd_per_sec": (
            MODAL_CPU_CORE_PUBLISHED_USD_PER_SEC
        ),
        "modal_memory_gib_published_rate_usd_per_sec": (
            MODAL_MEMORY_GIB_PUBLISHED_USD_PER_SEC
        ),
        "pre_stage2_baseline_breakdown_usd": {
            "active_project_billing_guard_cap_usd": (
                ACTIVE_PROJECT_BILLING_GUARD_CAP_USD
            ),
            "current_effective_obligations_usd": PRE_STAGE2_EFFECTIVE_OBLIGATIONS_USD,
            "flagship1_stage2_8b_prep_remaining_usd": (
                STAGE2_PREP_REMAINING_SUBCAP_SNAPSHOT_USD
            ),
            "flagship1_stage2_8b_prep_spent_usd": (
                STAGE2_PREP_BASELINE_SPENT_SNAPSHOT_USD
            ),
            "flagship1_stage2_8b_prep_subcap_usd": (
                STAGE2_PREP_STUDY_SUBCAP_SNAPSHOT_USD
            ),
            "independent_reviews_reserve_usd": PRE_STAGE2_REVIEWS_RESERVE_USD,
            "max_approved_stage2_project_ceiling_usd": PROJECT_ABSOLUTE_CEILING_USD,
            "pre_stage2_headroom_inside_100_cap_usd": round(
                PROJECT_ABSOLUTE_CEILING_USD - PRE_STAGE2_TOTAL_BASELINE_USD, 6
            ),
            "pre_stage2_total_baseline_usd": PRE_STAGE2_TOTAL_BASELINE_USD,
            "stage1b_v1_8_reservation_usd": PRE_STAGE2_STAGE1B_V18_RESERVATION_USD,
            "stage2_ceiling_authorization_note": (
                "Active ProjectBillingGuard enforces $50.00 during pre-Stage-2 prep; "
                "Max approved $100.00 project ceiling authorization for Stage-2 once "
                "Stage-1B completes and Max + Astra approve Stage-2 GPU release."
            ),
        },
        "pricing_source": "https://modal.com/pricing",
        "programmatically_derived_from_worker_specs": True,
        "project_absolute_ceiling_usd": PROJECT_ABSOLUTE_CEILING_USD,
        "recommended_tier": "A100-80GB + L40S-48GB (2-Gate Staged)",
        "remaining_project_buffer_after_gate_2a_2b_usd": remaining_project_buffer_usd,
        "reservation_formula": (
            "sum(BatchReservationSpec(n_workers, decorated_timeout_sec, "
            "published_rate_usd_per_hr, container_overhead_sec=30.0).upper_bound_usd)"
        ),
        "waves": all_waves,
    }


def compute_stage2_8b_vram_and_throughput_plan(
    specs: Sequence[Stage2ArchSpec] = FLAGSHIP_8B_ARCH_SPECS,
    *,
    config: VramPlannerConfig | None = None,
) -> dict[str, Any]:
    """Analytically compute and fail-closed verify A100/L40S VRAM, 3-phase RAM & cap."""
    cfg = config or VramPlannerConfig()
    if cfg.eval_seq_len != STAGE2_EVAL_SEQ_LEN_BUDGET:
        raise Stage2ContractViolationError(
            f"eval_seq_len={cfg.eval_seq_len} must match Stage-2 "
            f"{STAGE2_EVAL_SEQ_LEN_BUDGET} budget (1024 prompt + 1024 gen cap)!"
        )

    per_model_plans = [_compute_single_spec_vram_plan(sp, cfg) for sp in specs]
    if not per_model_plans:
        raise Stage2ContractViolationError("At least one Stage2ArchSpec is required.")

    worst_peak_vram_gib = max(p["worst_case_peak_vram_gib"] for p in per_model_plans)
    worst_logit_slab_gib = max(
        p["dual_kl_fp32_logit_slab_gib"] for p in per_model_plans
    )
    worst_single_fp64_mib = max(
        p["max_single_matrix_fp64_mib"] for p in per_model_plans
    )
    worst_phase1_ram_gib = max(
        p["phase1_single_trunk_conversion_gib"] for p in per_model_plans
    )
    worst_phase2_ram_gib = max(
        p["phase2_four_writer_streamed_merge_and_svd_gib"] for p in per_model_plans
    )
    worst_phase3_ram_gib = max(
        p["reload_only_verification_ram_gib"] for p in per_model_plans
    )
    worst_host_ram_gib = max(p["peak_streamed_host_ram_gib"] for p in per_model_plans)
    worst_model_rec = max(
        per_model_plans, key=lambda p: float(p["worst_case_peak_vram_gib"])
    )

    per_family_peak_vram_gib: dict[str, dict[str, Any]] = {}
    for p in per_model_plans:
        fam = str(p["family_group"])
        cur = per_family_peak_vram_gib.get(fam)
        if cur is None or p["worst_case_peak_vram_gib"] > cur["peak_vram_gib"]:
            per_family_peak_vram_gib[fam] = {
                "eval_kv_cache_gib": p["eval_kv_cache_gib"],
                "headroom_on_48gib_l40s_gib": p["headroom_on_48gib_l40s_gib"],
                "headroom_on_80gib_gib": p["headroom_on_80gib_gib"],
                "peak_vram_gib": p["worst_case_peak_vram_gib"],
                "worst_case_repo_id": p["repo_id"],
            }

    envelope_fp64_mib = compute_single_matrix_fp64_mib(18944, 4096)
    if abs(envelope_fp64_mib - STAGE2_FP64_MAX_SINGLE_MATRIX_MIB) > FP64_ENVELOPE_TOL:
        raise Stage2ContractViolationError(
            f"FP64 envelope mismatch: {envelope_fp64_mib} != "
            f"{STAGE2_FP64_MAX_SINGLE_MATRIX_MIB}"
        )

    gib = float(1024**3)
    budget_table = _build_stage2_wave_budget_table(cfg)
    return {
        "approval_gate_status": "HELD_PENDING_STAGE1B_AND_MAX_BUDGET_APPROVAL",
        "budget_proposal_for_max_gate": budget_table,
        "config": {
            "eval_batch_size": cfg.eval_batch_size,
            "eval_max_new_tokens_cap": STAGE2_EVAL_MAX_NEW_TOKENS_CAP,
            "eval_prompt_token_budget": STAGE2_EVAL_PROMPT_TOKEN_BUDGET,
            "eval_seq_len": cfg.eval_seq_len,
            "four_concurrent_merge_writers": FOUR_CONCURRENT_MERGE_WRITERS,
            "host_shard_buffer_gib": round(
                float(cfg.shared_four_writer_buffer_bytes) / gib, 4
            ),
            "hyper_tangent_meta_params": cfg.hyper_tangent_meta_params,
            "hyper_tangent_rank": cfg.hyper_tangent_rank,
            "n_eval_arms": cfg.n_eval_arms,
            "n_lofo_folds": cfg.n_lofo_folds,
            "n_stage2_subjects": cfg.n_stage2_subjects,
            "peak_concurrent_fp64_merge_matrices": (
                cfg.peak_concurrent_fp64_merge_matrices
            ),
            "peak_concurrent_full_bf16_models": PEAK_CONCURRENT_FULL_BF16_MODELS,
            "sensing_micro_batch_size": cfg.sensing_micro_batch_size,
            "sensing_seq_len": cfg.sensing_seq_len,
            "shared_four_writer_buffer_bytes": cfg.shared_four_writer_buffer_bytes,
            "single_writer_buffer_bytes": cfg.single_writer_buffer_bytes,
        },
        "envelope_18944x4096_fp64_mib": envelope_fp64_mib,
        "gpu_total_vram_gib": STAGE2_GPU_TOTAL_VRAM_GIB,
        "host_ram_phase_peaks_across_all_models_gib": {
            "ceiling_gib": STAGE2_HOST_RAM_SINGLE_MODEL_STREAM_CEILING_GIB,
            "peak_concurrent_fp64_merge_matrices": (
                cfg.peak_concurrent_fp64_merge_matrices
            ),
            "peak_concurrent_full_bf16_models": PEAK_CONCURRENT_FULL_BF16_MODELS,
            "phase1_single_trunk_conversion_max_gib": round(worst_phase1_ram_gib, 4),
            "phase2_four_writer_streamed_merge_and_svd_max_gib": round(
                worst_phase2_ram_gib, 4
            ),
            "reload_only_verification_ram_gib": round(worst_phase3_ram_gib, 4),
            "shared_four_writer_buffer_cap_gib": round(
                float(cfg.shared_four_writer_buffer_bytes) / gib, 4
            ),
            "single_writer_buffer_cap_gib": round(
                float(cfg.single_writer_buffer_bytes) / gib, 4
            ),
            "worst_case_streamed_host_ram_gib": round(worst_host_ram_gib, 4),
        },
        "host_ram_single_model_stream_ceiling_gib": (
            STAGE2_HOST_RAM_SINGLE_MODEL_STREAM_CEILING_GIB
        ),
        "l40s_48gb_total_vram_gib": L40S_48GB_TOTAL_VRAM_GIB,
        "logit_slab_ceiling_gib": STAGE2_LOGIT_SLAB_CEILING_GIB,
        "max_single_matrix_fp64_mib_across_specs": round(worst_single_fp64_mib, 4),
        "models_evaluated_count": len(per_model_plans),
        "peak_vram_ceiling_gib": STAGE2_PEAK_VRAM_CEILING_GIB,
        "per_family_peak_vram_gib": dict(sorted(per_family_peak_vram_gib.items())),
        "per_model_plans": per_model_plans,
        "svd_and_disk_io_accounting": {
            "cpu_4vcpu_lapack_svd_252_matrices_est_sec": 540.0,
            "cuda_a100_fp64_svd_252_matrices_prospective_est_sec": 48.0,
            "cuda_h100_fp64_svd_252_matrices_prospective_est_sec": 19.0,
            "cuda_svd_timing_status": (
                "prospective_estimate_pending_stage2_gpu_gate"
            ),
            "currently_verified_execution_device": "cpu",
            "ephemeral_nvme_sequential_read_write_gbps": 2.0,
            "per_8b_ckpt_shard_io_est_sec": 16.0,
            "routed_svd_backend": (
                "auto_single_matrix_stream_cuda_if_available_else_cpu"
            ),
            "single_matrix_18944x4096_fp64_input_mib": envelope_fp64_mib,
            "single_matrix_18944x4096_fp64_svd_workspace_gib": 2.3125,
            "svd_device_default": "auto",
            "worst_case_streamed_host_ram_gib": round(worst_host_ram_gib, 4),
        },
        "worst_case_headroom_gib": round(
            STAGE2_GPU_TOTAL_VRAM_GIB - worst_peak_vram_gib, 4
        ),
        "worst_case_headroom_on_l40s_48gib_gib": round(
            L40S_48GB_TOTAL_VRAM_GIB - worst_peak_vram_gib, 4
        ),
        "worst_case_logit_slab_gib": round(worst_logit_slab_gib, 4),
        "worst_case_model_repo_id": worst_model_rec["repo_id"],
        "worst_case_peak_vram_gib": round(worst_peak_vram_gib, 4),
        "worst_case_streamed_host_ram_gib": round(worst_host_ram_gib, 4),
        "worker_decorator_specs": _index_worker_specs_by_role_and_wave(
            budget_table["waves"]
        ),
    }


def _index_worker_specs_by_role_and_wave(
    waves: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Index serialized worker specs by `wave_id` + CPU judge/export aliases."""
    indexed = {str(w["wave_id"]): dict(w) for w in waves}
    if "gate2a_wave4_cpu_judge_and_gate_decision" in indexed:
        indexed["gate_2a_cpu_judge_export"] = dict(
            indexed["gate2a_wave4_cpu_judge_and_gate_decision"]
        )
    if "gate2b_wave3_cpu_judge_and_sharded_export" in indexed:
        indexed["gate_2b_cpu_judge_export"] = dict(
            indexed["gate2b_wave3_cpu_judge_and_sharded_export"]
        )
    return dict(sorted(indexed.items()))


# ---------------------------------------------------------------------------
# 4. Per-Channel INT8 Controls, All-59 Descriptor Parity, & Finite BF16 Export
# ---------------------------------------------------------------------------


def quantize_per_channel_symmetric_int8(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-channel INT8 quantization: `clamp(round(W/s), -127, 127)`."""
    if weight.ndim != MATRIX_NDIM:
        raise Stage2ContractViolationError(
            f"Expected 2D weight tensor, got shape {tuple(weight.shape)}"
        )
    w_f32 = weight.detach().to(torch.float32)
    scales = w_f32.abs().amax(dim=1).clamp(min=1e-8) / float(INT8_MAX_Q)
    w_q = torch.clamp(
        torch.round(w_f32 / scales[:, None]), -INT8_MAX_Q, INT8_MAX_Q
    ).to(torch.int8)
    return w_q, scales


def dequantize_per_channel_symmetric_int8(
    w_q: torch.Tensor,
    scales: torch.Tensor,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize symmetric per-channel INT8 weights to target dtype (default BF16)."""
    return (w_q.to(torch.float32) * scales[:, None]).to(dtype)


def count_post_round_int8_clamps(
    w_merged_f32: torch.Tensor,
    scales_f32: torch.Tensor,
) -> tuple[int, float]:
    """Count exact post-round saturation events (`abs(round(W / s)) > 127`)."""
    rounded_abs = torch.round(w_merged_f32 / scales_f32[:, None]).abs()
    clamped_mask = rounded_abs > INT8_MAX_Q
    clamp_count = int(clamped_mask.sum().item())
    clamped_fraction = float(clamp_count) / float(max(1, w_merged_f32.numel()))
    return clamp_count, clamped_fraction


def compare_int8_unmerged_adapter_vs_fixed_scale_merged(
    w_base: torch.Tensor,
    b_bal: torch.Tensor,
    a_bal: torch.Tensor,
    x_probe: torch.Tensor,
) -> dict[str, Any]:
    """Evaluate all 4 INT8 arms with exact post-round clamp counting."""
    w_base_f32 = w_base.detach().to(torch.float32)
    b_f32 = b_bal.detach().to(torch.float32)
    a_f32 = a_bal.detach().to(torch.float32)
    x_f32 = x_probe.detach().to(torch.float32)

    delta_f32 = b_f32 @ a_f32
    base_norm = float(torch.linalg.norm(w_base_f32).item())
    delta_norm = float(torch.linalg.norm(delta_f32).item())
    rel_delta_ratio = delta_norm / max(base_norm, 1e-12)
    regime_label = (
        "zero_delta_control"
        if delta_norm == 0.0
        else (
            "high_norm_saturation_stress_test"
            if rel_delta_ratio > HIGH_NORM_STRESS_THRESHOLD
            else "realistic_finetune_regime"
        )
    )

    y_ref = x_f32 @ (w_base_f32 + delta_f32).T
    y_base_ref = x_f32 @ w_base_f32.T
    ref_norm = max(float(torch.linalg.norm(y_ref).item()), 1e-12)
    base_ref_norm = max(float(torch.linalg.norm(y_base_ref).item()), 1e-12)

    # Frozen base quantization + exact Delta=0 control
    w_q_base, base_scales = quantize_per_channel_symmetric_int8(w_base_f32)
    zero_clamp_cnt, zero_clamp_frac = count_post_round_int8_clamps(
        w_base_f32, base_scales
    )
    w_deq_base_bf16 = dequantize_per_channel_symmetric_int8(
        w_q_base, base_scales, dtype=torch.bfloat16
    )
    x_bf16 = x_f32.to(torch.bfloat16)
    y_zero_ctrl = (x_bf16 @ w_deq_base_bf16.T).to(torch.float32)
    zero_ctrl_rel_err = (
        float(torch.linalg.norm(y_base_ref - y_zero_ctrl).item()) / base_ref_norm
    )

    # Arm 1: Unmerged INT8 base + BF16 low-rank (B_bal, A_bal) (QLoRA-stable)
    b_bf16 = b_f32.to(torch.bfloat16)
    a_bf16 = a_f32.to(torch.bfloat16)
    y_unmerged = (x_bf16 @ w_deq_base_bf16.T + (x_bf16 @ a_bf16.T) @ b_bf16.T).to(
        torch.float32
    )
    unmerged_rel_err = float(torch.linalg.norm(y_ref - y_unmerged).item()) / ref_norm

    # Arm 2: Merged fixed stale-scale INT8
    w_merged_f32 = w_base_f32 + delta_f32
    fixed_clamp_cnt, fixed_clamp_frac = count_post_round_int8_clamps(
        w_merged_f32, base_scales
    )
    w_q_fixed = torch.clamp(
        torch.round(w_merged_f32 / base_scales[:, None]), -INT8_MAX_Q, INT8_MAX_Q
    ).to(torch.int8)
    w_deq_fixed_bf16 = dequantize_per_channel_symmetric_int8(
        w_q_fixed, base_scales, dtype=torch.bfloat16
    )
    y_fixed = (x_bf16 @ w_deq_fixed_bf16.T).to(torch.float32)
    fixed_rel_err = float(torch.linalg.norm(y_ref - y_fixed).item()) / ref_norm

    # Arm 3: Post-merge recalibrated per-output-channel scale INT8
    w_q_recal, recal_scales = quantize_per_channel_symmetric_int8(w_merged_f32)
    recal_clamp_cnt, recal_clamp_frac = count_post_round_int8_clamps(
        w_merged_f32, recal_scales
    )
    w_deq_recal_bf16 = dequantize_per_channel_symmetric_int8(
        w_q_recal, recal_scales, dtype=torch.bfloat16
    )
    y_recal = (x_bf16 @ w_deq_recal_bf16.T).to(torch.float32)
    recal_rel_err = float(torch.linalg.norm(y_ref - y_recal).item()) / ref_norm

    return {
        "clipped_count_in_fixed_scale_merge": fixed_clamp_cnt,
        "clipped_fraction_in_fixed_scale_merge": round(fixed_clamp_frac, 6),
        "delta_to_base_frobenius_ratio": round(rel_delta_ratio, 6),
        "fixed_scale_merged_rel_err": round(fixed_rel_err, 6),
        "post_merge_recalibrated_clamp_count": recal_clamp_cnt,
        "post_merge_recalibrated_clamp_fraction": round(recal_clamp_frac, 6),
        "post_merge_recalibrated_rel_err": round(recal_rel_err, 6),
        "regime_label": regime_label,
        "unmerged_beats_fixed_scale_merged": unmerged_rel_err < fixed_rel_err,
        "unmerged_int8_bf16_adapter_clamp_count": zero_clamp_cnt,
        "unmerged_int8_bf16_adapter_rel_err": round(unmerged_rel_err, 6),
        "w_q_dtype": str(w_q_base.dtype),
        "w_q_max_abs": int(w_q_base.abs().max().item()),
        "zero_delta_control_clamp_count": zero_clamp_cnt,
        "zero_delta_control_clamp_fraction": round(zero_clamp_frac, 6),
        "zero_delta_control_rel_err": round(zero_ctrl_rel_err, 6),
    }


def benchmark_int8_four_arms_across_delta_regimes(
    *,
    d_out: int = 128,
    d_in: int = 128,
    rank: int = 8,
    seed: int = 20261212,
) -> dict[str, Any]:
    """Benchmark all 4 INT8 arms across `||Delta||/||W|| in {0.0, 0.01, 0.05, 1.0}`."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    w_base = torch.randn((d_out, d_in), generator=gen, dtype=torch.float32) * 0.05
    b_raw = torch.randn((d_out, rank), generator=gen, dtype=torch.float32)
    a_raw = torch.randn((rank, d_in), generator=gen, dtype=torch.float32)
    x_probe = torch.randn((24, d_in), generator=gen, dtype=torch.float32)

    base_norm = float(torch.linalg.norm(w_base).item())
    raw_delta_norm = float(torch.linalg.norm(b_raw @ a_raw).item())

    regimes: tuple[tuple[str, float], ...] = (
        ("rel_delta_0p00_zero_shift_control", 0.0),
        ("rel_delta_0p01_realistic_sft", 0.01),
        ("rel_delta_0p05_realistic_specialist", 0.05),
        ("high_norm_saturation_stress_test", 1.0),
    )

    cells: dict[str, dict[str, Any]] = {}
    for regime_id, target_ratio in regimes:
        if target_ratio == 0.0:
            b_scaled = torch.zeros_like(b_raw)
            a_scaled = torch.zeros_like(a_raw)
        else:
            factor_scale = math.sqrt((target_ratio * base_norm) / raw_delta_norm)
            b_scaled = b_raw * factor_scale
            a_scaled = a_raw * factor_scale
        res = compare_int8_unmerged_adapter_vs_fixed_scale_merged(
            w_base, b_scaled, a_scaled, x_probe
        )
        cells[regime_id] = {
            "actual_delta_to_base_ratio": res["delta_to_base_frobenius_ratio"],
            "arms": {
                "merged_fixed_stale_scale_int8": {
                    "clamp_count": res["clipped_count_in_fixed_scale_merge"],
                    "clamp_fraction": res["clipped_fraction_in_fixed_scale_merge"],
                    "rel_output_err": res["fixed_scale_merged_rel_err"],
                },
                "merged_recalibrated_per_channel_scale_int8": {
                    "clamp_count": res["post_merge_recalibrated_clamp_count"],
                    "clamp_fraction": res["post_merge_recalibrated_clamp_fraction"],
                    "rel_output_err": res["post_merge_recalibrated_rel_err"],
                },
                "unmerged_int8_plus_bf16_lowrank_qlora_stable": {
                    "clamp_count": res["unmerged_int8_bf16_adapter_clamp_count"],
                    "clamp_fraction": 0.0,
                    "rel_output_err": res["unmerged_int8_bf16_adapter_rel_err"],
                },
                "zero_delta_control": {
                    "clamp_count": res["zero_delta_control_clamp_count"],
                    "clamp_fraction": res["zero_delta_control_clamp_fraction"],
                    "rel_output_err": res["zero_delta_control_rel_err"],
                },
            },
            "regime_label": (
                "high_norm_saturation_stress_test"
                if regime_id == "high_norm_saturation_stress_test"
                else res["regime_label"]
            ),
            "target_delta_to_base_ratio": target_ratio,
        }

    zero_cell = cells["rel_delta_0p00_zero_shift_control"]["arms"]
    if zero_cell["merged_fixed_stale_scale_int8"]["clamp_count"] != 0:
        raise Stage2ContractViolationError(
            "Delta=0 fixed-scale INT8 logged non-zero post-round clamps!"
        )

    return {
        "matrix_shape": [d_out, d_in],
        "rank": rank,
        "regimes": cells,
        "zero_delta_exact_zero_clamps_verified": True,
    }


def encode_stage2_8b_matrix_descriptors(
    spec: Stage2ArchSpec,
    *,
    actual_per_key_shapes: Mapping[str, Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Encode normalized Hyper-TANGENT descriptors from explicit/verified shapes."""
    if spec.hidden_size > STAGE2_DESCRIPTOR_MAX_D_MODEL:
        raise Stage2ContractViolationError(
            f"{spec.name}: hidden_size={spec.hidden_size} > "
            f"{STAGE2_DESCRIPTOR_MAX_D_MODEL}"
        )
    if spec.intermediate_size > STAGE2_DESCRIPTOR_MAX_D_FF:
        raise Stage2ContractViolationError(
            f"{spec.name}: intermediate_size={spec.intermediate_size} > "
            f"{STAGE2_DESCRIPTOR_MAX_D_FF}"
        )
    if spec.num_hidden_layers > STAGE2_DESCRIPTOR_MAX_LAYERS:
        raise Stage2ContractViolationError(
            f"{spec.name}: num_hidden_layers={spec.num_hidden_layers} > "
            f"{STAGE2_DESCRIPTOR_MAX_LAYERS}"
        )

    expected_proj_dims = spec.expected_projection_shapes()
    max_dim = max(STAGE2_DESCRIPTOR_MAX_D_MODEL, STAGE2_DESCRIPTOR_MAX_D_FF)
    descriptors: list[dict[str, Any]] = []
    saturated_count = 0

    for layer_idx in range(spec.num_hidden_layers):
        layer_frac = float(layer_idx + 1) / float(STAGE2_DESCRIPTOR_MAX_LAYERS)
        for role_idx, proj in enumerate(CANONICAL_TRUNK_PROJECTIONS):
            full_key = f"model.layers.{layer_idx}.{proj}.weight"
            exp_shape = expected_proj_dims[proj]
            if actual_per_key_shapes is not None:
                if full_key not in actual_per_key_shapes:
                    raise Stage2ContractViolationError(
                        f"{spec.name}: missing verified key '{full_key}'"
                    )
                raw_shape = tuple(int(d) for d in actual_per_key_shapes[full_key])
                if raw_shape != exp_shape:
                    raise Stage2ContractViolationError(
                        f"{spec.name}: actual key shape {raw_shape} != expected "
                        f"{exp_shape} on '{full_key}' (head_dim={spec.head_dim})"
                    )
                d_out, d_in = raw_shape
            else:
                d_out, d_in = exp_shape

            d_out_norm = float(d_out) / float(max_dim)
            d_in_norm = float(d_in) / float(max_dim)
            if not (
                0.0 < layer_frac <= 1.0
                and 0.0 < d_out_norm <= 1.0
                and 0.0 < d_in_norm <= 1.0
            ):
                saturated_count += 1
            descriptors.append(
                {
                    "d_in": d_in,
                    "d_in_norm": round(d_in_norm, 6),
                    "d_out": d_out,
                    "d_out_norm": round(d_out_norm, 6),
                    "has_native_qk_norm": spec.has_native_qk_norm,
                    "head_dim": spec.head_dim,
                    "key": full_key,
                    "layer_frac": round(layer_frac, 6),
                    "layer_idx": layer_idx,
                    "role_idx": role_idx,
                }
            )

    if saturated_count > 0:
        raise Stage2ContractViolationError(
            f"{spec.name}: {saturated_count} descriptors saturated/clipped!"
        )

    return {
        "actual_per_key_shapes_verified": actual_per_key_shapes is not None,
        "descriptor_count": len(descriptors),
        "expected_trunk_count": spec.trunk_projection_count,
        "has_native_qk_norm": spec.has_native_qk_norm,
        "head_dim": spec.head_dim,
        "kv_proj_out_dim": spec.kv_proj_out_dim,
        "max_d_in_norm": max(d["d_in_norm"] for d in descriptors),
        "max_d_out_norm": max(d["d_out_norm"] for d in descriptors),
        "max_layer_frac": max(d["layer_frac"] for d in descriptors),
        "model_name": spec.name,
        "q_proj_out_dim": spec.q_proj_out_dim,
        "saturated_count": 0,
        "zero_saturation_verified": True,
    }


@lru_cache(maxsize=16)
def _build_cached_offline_synthetic_fast_tokenizer(
    vocab_size: int,
    added_substrings: tuple[str, ...],
) -> PreTrainedTokenizerFast:
    """Memoized deterministic offline BPE `PreTrainedTokenizerFast` builder."""
    effective_base_cap = max(4, vocab_size - len(added_substrings))
    vocab: dict[str, int] = {"<unk>": 0, "<bos>": 1, "<eos>": 2, "<pad>": 3}
    ascii_chars = [chr(code) for code in range(33, 127)]
    for ch in ascii_chars:
        if len(vocab) < effective_base_cap and ch not in vocab:
            vocab[ch] = len(vocab)
    extra_idx = 0
    while len(vocab) < effective_base_cap:
        cand = f"extra_{extra_idx}"
        if cand not in vocab:
            vocab[cand] = len(vocab)
        extra_idx += 1
    tok_obj = Tokenizer(BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    tok_obj.pre_tokenizer = Whitespace()
    if added_substrings:
        tok_obj.add_tokens(
            [
                AddedToken(
                    sub,
                    single_word=False,
                    lstrip=False,
                    rstrip=False,
                    normalized=False,
                )
                for sub in added_substrings
            ]
        )
    return PreTrainedTokenizerFast(
        tokenizer_object=tok_obj,
        unk_token="<unk>",
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
    )


def build_offline_synthetic_fast_tokenizer(
    vocab_size: int = 128,
    *,
    unnormalized_added_substrings: Sequence[str] = (),
) -> PreTrainedTokenizerFast:
    """Build a deterministic offline BPE `PreTrainedTokenizerFast` (0 network calls)."""
    return _build_cached_offline_synthetic_fast_tokenizer(
        int(vocab_size),
        tuple(str(s) for s in unnormalized_added_substrings),
    )


def apply_balanced_lowrank_edit_with_lm_head(
    model: nn.Module,
    *,
    rank: int = 4,
    scale: float = 0.35,
    seed: int = 20261212,
) -> dict[str, Any]:
    """Apply `W_0 + B_bal @ A_bal` edits across trunk projections and `lm_head`."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    edited_keys: list[str] = []
    peak_slab_bytes = 0
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.ndim == MATRIX_NDIM and (
                name.endswith("lm_head.weight")
                or any(p in name for p in CANONICAL_TRUNK_PROJECTIONS)
            ):
                d_out, d_in = int(param.shape[0]), int(param.shape[1])
                eff_r = min(rank, d_out, d_in)
                b_bal = (
                    torch.randn((d_out, eff_r), generator=gen, dtype=torch.float32)
                    * scale
                ).to(torch.bfloat16)
                a_bal = (
                    torch.randn((eff_r, d_in), generator=gen, dtype=torch.float32)
                    * scale
                ).to(torch.bfloat16)
                slab_peak = _edit_weight_in_slabs(param, b_bal, a_bal)
                peak_slab_bytes = max(peak_slab_bytes, slab_peak)
                edited_keys.append(name)
    if not any(k.endswith("lm_head.weight") for k in edited_keys):
        raise Stage2ContractViolationError("Expected lm_head.weight to be edited!")
    return {
        "peak_slab_bytes": peak_slab_bytes,
        "edited_parameter_count": len(edited_keys),
        "lm_head_edited": True,
    }


HEAD_EDIT_SLAB_ROWS = 2048


@torch.no_grad()
def _edit_weight_in_slabs(
    weight: torch.Tensor, left: torch.Tensor, right: torch.Tensor
) -> int:
    """Preserve BF16 rounding before addition and bound workspace by row count."""
    right_fp32 = right.float()
    peak = 0
    for start in range(0, weight.shape[0], HEAD_EDIT_SLAB_ROWS):
        rows = slice(start, start + HEAD_EDIT_SLAB_ROWS)
        slab = weight[rows]
        left_fp32 = left[rows].float()
        delta = (left_fp32 @ right_fp32).bfloat16()
        slab.copy_(slab.bfloat16() + delta)
        # Upper bound for FP32 product, BF16 delta/base/sum and FP32 factors.
        peak = max(
            peak,
            slab.numel() * 10 + (left_fp32.numel() + right_fp32.numel()) * 4,
        )
        del delta, left_fp32, slab
    return peak


def _collect_cpu_storage_bytes_from_tree(
    obj: Any,
    seen_ptrs: set[int],
) -> int:
    """Sum deduplicated CPU storage bytes across nested tensor args/outputs."""
    if isinstance(obj, torch.Tensor):
        if not obj.is_meta and obj.device.type == "cpu":
            storage = obj.untyped_storage()
            ptr = int(storage.data_ptr())
            if ptr != 0 and ptr not in seen_ptrs:
                seen_ptrs.add(ptr)
                return int(storage.nbytes())
        return 0
    if isinstance(obj, (list, tuple)):
        return sum(
            _collect_cpu_storage_bytes_from_tree(item, seen_ptrs) for item in obj
        )
    if isinstance(obj, Mapping):
        return sum(
            _collect_cpu_storage_bytes_from_tree(val, seen_ptrs)
            for val in obj.values()
        )
    return 0


class _LiveCpuTensorPeakDispatchTracker(TorchDispatchMode):
    """Track transient CPU tensor storage bytes allocated above a resident model."""

    def __init__(self, resident_ptrs: frozenset[int]) -> None:
        super().__init__()
        self.resident_ptrs = resident_ptrs
        self.peak_extra_op_bytes = 0

    def __torch_dispatch__(
        self,
        func: Any,
        types: Sequence[Any],
        args: tuple[Any, ...] = (),
        kwargs: Mapping[str, Any] | None = None,
    ) -> Any:
        eff_kwargs = dict(kwargs) if kwargs is not None else {}
        out = func(*args, **eff_kwargs)
        seen = set(self.resident_ptrs)
        extra = (
            _collect_cpu_storage_bytes_from_tree(args, seen)
            + _collect_cpu_storage_bytes_from_tree(eff_kwargs, seen)
            + _collect_cpu_storage_bytes_from_tree(out, seen)
        )
        self.peak_extra_op_bytes = max(self.peak_extra_op_bytes, extra)
        return out


def _collect_module_cpu_storage_ptrs_and_bytes(
    model: nn.Module,
) -> tuple[frozenset[int], int]:
    """Collect unique CPU `untyped_storage().data_ptr()` addresses & byte sum."""
    ptrs: set[int] = set()
    total_bytes = 0
    for tensor in model.state_dict().values():
        if not tensor.is_meta and tensor.device.type == "cpu":
            storage = tensor.untyped_storage()
            ptr = int(storage.data_ptr())
            if ptr != 0 and ptr not in ptrs:
                ptrs.add(ptr)
                total_bytes += int(storage.nbytes())
    return frozenset(ptrs), total_bytes


def _iter_safetensors_slice_chunks(
    slc: Any,
    shape: tuple[int, ...],
    chunk_elems: int,
) -> Iterator[torch.Tensor]:
    """Stream `<= chunk_elems` flat chunks from a `safetensors` slice (0 full load!)."""
    ndim = len(shape)
    if ndim == 0:
        yield slc[:].reshape(-1)
        return
    if ndim == 1:
        total = shape[0]
        for start in range(0, max(1, total), chunk_elems):
            yield slc[start : min(total, start + chunk_elems)].reshape(-1)
        return
    if ndim == MATRIX_NDIM:
        rows, cols = shape[0], shape[1]
        if rows == 0 or cols == 0:
            yield torch.empty(0)
            return
        if cols <= chunk_elems:
            rows_per_chunk = max(1, chunk_elems // cols)
            for r_start in range(0, rows, rows_per_chunk):
                r_end = min(rows, r_start + rows_per_chunk)
                yield slc[r_start:r_end, :].reshape(-1)
        else:
            for row_idx in range(rows):
                for c_start in range(0, cols, chunk_elems):
                    c_end = min(cols, c_start + chunk_elems)
                    yield slc[row_idx : row_idx + 1, c_start:c_end].reshape(-1)
        return
    for outer_idx in range(shape[0]):
        sub_flat = slc[outer_idx].reshape(-1)
        sub_total = int(sub_flat.numel())
        for start in range(0, max(1, sub_total), chunk_elems):
            yield sub_flat[start : min(sub_total, start + chunk_elems)]


@dataclass(frozen=True)
class ChunkedTensorVerifyOptions:
    """Options for `_chunked_tensor_finiteness_sha256_and_max_abs_diff`."""

    reference_source: Any = None
    chunk_elems: int = RELOAD_STREAM_CHUNK_ELEMS
    label: str = "tensor"
    midpoint_live_sample_fn: Callable[[], None] | None = None


def _iter_aligned_chunk_pairs(
    rel_flat: torch.Tensor,
    shape: tuple[int, ...],
    opts: ChunkedTensorVerifyOptions,
) -> Iterator[tuple[torch.Tensor, torch.Tensor | None]]:
    """Yield `(rel_chunk, ref_chunk)` pairs of `<= chunk_elems` elements."""
    total_elems = int(rel_flat.numel())
    if opts.reference_source is None:
        if total_elems == 0:
            yield rel_flat, None
            return
        for start in range(0, total_elems, opts.chunk_elems):
            end = min(total_elems, start + opts.chunk_elems)
            yield rel_flat[start:end], None
        return

    if isinstance(opts.reference_source, torch.Tensor):
        ref_flat = opts.reference_source.detach().reshape(-1)
        if int(ref_flat.numel()) != total_elems:
            raise Stage2ContractViolationError(
                f"Reference numel {int(ref_flat.numel())} != {total_elems} "
                f"on {opts.label}"
            )
        if total_elems == 0:
            yield rel_flat, ref_flat
            return
        for start in range(0, total_elems, opts.chunk_elems):
            end = min(total_elems, start + opts.chunk_elems)
            yield rel_flat[start:end], ref_flat[start:end]
        return

    offset = 0
    for ref_chunk in _iter_safetensors_slice_chunks(
        opts.reference_source, shape, opts.chunk_elems
    ):
        c_len = int(ref_chunk.numel())
        if offset + c_len > total_elems:
            raise Stage2ContractViolationError(
                f"Safetensors slice numel overflow on {opts.label}!"
            )
        yield rel_flat[offset : offset + c_len], ref_chunk
        offset += c_len
    if offset != total_elems:
        raise Stage2ContractViolationError(
            f"Safetensors slice numel {offset} != {total_elems} on {opts.label}!"
        )


def _compare_chunk_against_reference(
    lhs_f32: torch.Tensor,
    ref_chunk: torch.Tensor,
    label: str,
    sample_fn: Callable[[], None] | None,
) -> float:
    """Compare one `<= 2,097,152`-elem FP32 chunk vs `ref_chunk` and free temps."""
    ref_chunk_f32 = ref_chunk.to(device="cpu", dtype=torch.float32)
    if ref_chunk.is_floating_point() and not bool(
        torch.isfinite(ref_chunk_f32).all().item()
    ):
        raise Stage2ContractViolationError(
            f"Non-finite reference chunk in {label}!"
        )
    diff_chunk = (lhs_f32 - ref_chunk_f32).abs()
    if sample_fn is not None:
        sample_fn()
    chunk_max = float(diff_chunk.max().item())
    if not math.isfinite(chunk_max):
        raise Stage2ContractViolationError(
            f"Non-finite chunk diff on {label}: {chunk_max}"
        )
    del diff_chunk, ref_chunk_f32
    return chunk_max


def _chunked_tensor_finiteness_sha256_and_max_abs_diff(
    tensor: torch.Tensor,
    options: ChunkedTensorVerifyOptions | None = None,
) -> tuple[str, float]:
    """Stream `2,097,152`-elem (`8 MiB` FP32) slices for finiteness, SHA256, & diff."""
    opts = options or ChunkedTensorVerifyOptions()
    if opts.chunk_elems <= 0:
        raise Stage2ContractViolationError("chunk_elems must be positive!")

    shape = tuple(int(d) for d in tensor.shape)
    rel_flat = tensor.detach().reshape(-1)
    est_chunks = max(1, math.ceil(int(rel_flat.numel()) / float(opts.chunk_elems)))
    mid_chunk_idx = est_chunks // 2
    sampled_midpoint = False

    hasher = hashlib.sha256()
    max_diff = 0.0
    is_float = tensor.is_floating_point()

    for chunk_idx, (rel_chunk, ref_chunk) in enumerate(
        _iter_aligned_chunk_pairs(rel_flat, shape, opts)
    ):
        cpu_chunk = (
            rel_chunk.contiguous()
            if rel_chunk.device.type == "cpu"
            else rel_chunk.to(device="cpu").contiguous()
        )
        if cpu_chunk.numel() > 0:
            hasher.update(memoryview(cpu_chunk.view(torch.uint8).numpy()))

        should_sample = (
            opts.midpoint_live_sample_fn is not None
            and not sampled_midpoint
            and chunk_idx >= mid_chunk_idx
        )
        rel_chunk_f32: torch.Tensor | None = None
        if is_float and cpu_chunk.numel() > 0:
            rel_chunk_f32 = cpu_chunk.to(torch.float32)
            if not bool(torch.isfinite(rel_chunk_f32).all().item()):
                raise Stage2ContractViolationError(
                    f"Non-finite (NaN/Inf) value detected in {opts.label}!"
                )

        if ref_chunk is not None and cpu_chunk.numel() > 0:
            lhs_f32 = (
                rel_chunk_f32
                if rel_chunk_f32 is not None
                else cpu_chunk.to(torch.float32)
            )
            chunk_max = _compare_chunk_against_reference(
                lhs_f32,
                ref_chunk,
                opts.label,
                opts.midpoint_live_sample_fn if should_sample else None,
            )
            sampled_midpoint = sampled_midpoint or should_sample
            max_diff = max(max_diff, chunk_max)
            del lhs_f32
        elif should_sample and opts.midpoint_live_sample_fn is not None:
            opts.midpoint_live_sample_fn()
            sampled_midpoint = True

        del rel_chunk_f32, cpu_chunk, rel_chunk, ref_chunk

    if opts.midpoint_live_sample_fn is not None and not sampled_midpoint:
        opts.midpoint_live_sample_fn()

    return hasher.hexdigest(), max_diff


def _assert_all_state_tensors_finite(
    state_map: Mapping[str, torch.Tensor],
    *,
    label: str,
) -> None:
    """Assert `torch.isfinite` in `2,097,152`-element chunks (`0` full FP32 casts!)."""
    for key, tensor in state_map.items():
        _chunked_tensor_finiteness_sha256_and_max_abs_diff(
            tensor,
            ChunkedTensorVerifyOptions(label=f"{label} tensor '{key}'"),
        )


@dataclass(frozen=True)
class ShardedExportConfig:
    """Options for zero-dual-model sharded BF16 export & streamed reload verify."""

    max_shard_size: str = "4GB"
    chunk_bytes: int = 64 * 1024 * 1024
    reload_chunk_elems: int = RELOAD_STREAM_CHUNK_ELEMS
    max_reload_extra_bytes: int = MAX_RELOAD_EXTRA_BYTES_ABOVE_BF16_MODEL
    require_multi_shard: bool = True
    logit_abs_tol: float = RELOAD_LOGIT_ABS_TOL
    probe_text: str = "tok4 tok7 tok11 tok19 tok23"
    expected_probe_len: int | None = DEFAULT_EXPORT_PROBE_TOKEN_COUNT


@dataclass(frozen=True)
class CapturedSourceExportReference:
    """Pre-deletion source model reference digests, probe IDs, & CPU logits."""

    src_ids: torch.Tensor
    source_logits: torch.Tensor
    tensor_digests: dict[str, tuple[tuple[int, ...], str, str]]
    expected_index_sha256: str | None
    expected_shard_sha256_by_filename: dict[str, str]


def _tensor_raw_bytes_sha256(tensor: torch.Tensor) -> str:
    """Compute canonical raw-byte SHA-256 of any CPU tensor via chunked streaming."""
    digest, _ = _chunked_tensor_finiteness_sha256_and_max_abs_diff(tensor)
    return digest


def _capture_source_tensor_digests(
    model_bf16: nn.Module,
) -> dict[str, tuple[tuple[int, ...], str, str]]:
    """Capture `(shape, dtype_str, raw_sha256)` via chunked streaming (`0` copies)."""
    digests: dict[str, tuple[tuple[int, ...], str, str]] = {}
    sd = model_bf16.state_dict()
    for key in sorted(sd.keys()):
        tensor = sd[key]
        shape = tuple(int(d) for d in tensor.shape)
        sha, _ = _chunked_tensor_finiteness_sha256_and_max_abs_diff(
            tensor,
            ChunkedTensorVerifyOptions(label=f"exported-bf16 tensor '{key}'"),
        )
        digests[key] = (shape, str(tensor.dtype), sha)
    del sd
    return digests


def _release_module_storages_in_place(model: nn.Module) -> None:
    """Release parameter and buffer storages so 0 full models remain in RAM."""
    for mod in model.modules():
        for pname, param in list(mod._parameters.items()):
            if param is not None:
                mod._parameters[pname] = nn.Parameter(
                    torch.empty(0, dtype=param.dtype), requires_grad=False
                )
        for bname, buf in list(mod._buffers.items()):
            if buf is not None:
                mod._buffers[bname] = torch.empty(0, dtype=buf.dtype)


ROTARY_FP32_BUFFER_NAMES: frozenset[str] = frozenset(
    {
        "inv_freq",
        "original_inv_freq",
        "cos_cached",
        "sin_cached",
        "_cos_cached",
        "_sin_cached",
    }
)


def _is_rotary_fp32_buffer(mod_name: str, mod: nn.Module, bname: str) -> bool:
    """Return True iff `(mod_name, mod, bname)` is a rotary embedding FP32 buffer."""
    if bname in ROTARY_FP32_BUFFER_NAMES or "inv_freq" in bname:
        return True
    cls_low = type(mod).__name__.lower()
    return "rotary" in mod_name.lower() or "rotary" in cls_low


def verify_rotary_buffers_preserved_fp32(
    model: nn.Module,
    *,
    label: str = "model",
) -> dict[str, Any]:
    """Fail-closed check that rotary buffers (`inv_freq` / cos-sin) stay `float32`."""
    checked_buffers: list[str] = []
    downcast_violations: list[str] = []
    for mod_name, mod in model.named_modules():
        for bname, buf in mod._buffers.items():
            if buf is None or buf.numel() == 0 or not buf.is_floating_point():
                continue
            if _is_rotary_fp32_buffer(mod_name, mod, bname):
                full_name = f"{mod_name}.{bname}" if mod_name else bname
                checked_buffers.append(full_name)
                if buf.dtype != torch.float32:
                    downcast_violations.append(f"{full_name}:{buf.dtype}")
    if downcast_violations:
        raise Stage2ContractViolationError(
            f"Rotary FP32 buffer downcast detected in {label} "
            f"(whole-model .to(bfloat16) forbidden): {downcast_violations}"
        )
    return {
        "fp32_rotary_buffer_count": len(checked_buffers),
        "fp32_rotary_buffers_verified": True,
        "rotary_buffer_count": len(checked_buffers),
        "rotary_buffers": sorted(checked_buffers),
    }


def _prepare_source_model_bf16(
    model_or_factory: nn.Module | Callable[[], nn.Module],
) -> nn.Module:
    """Instantiate `source_model`, verify FP32 rotary & finite state, cast BF16."""
    source_model = (
        model_or_factory()
        if callable(model_or_factory) and not isinstance(model_or_factory, nn.Module)
        else model_or_factory
    )
    if not isinstance(source_model, nn.Module):
        raise Stage2ContractViolationError(
            "model_or_factory must provide an nn.Module!"
        )
    source_model = source_model.eval()
    _assert_all_state_tensors_finite(source_model.state_dict(), label="pre-export")
    verify_rotary_buffers_preserved_fp32(source_model, label="pre-export")
    for param in source_model.parameters():
        param.data = param.data.to(dtype=torch.bfloat16)
    for mod_name, mod in source_model.named_modules():
        for bname, buf in list(mod._buffers.items()):
            if (
                buf is not None
                and buf.is_floating_point()
                and not _is_rotary_fp32_buffer(mod_name, mod, bname)
            ):
                mod._buffers[bname] = buf.to(dtype=torch.bfloat16)
    verify_rotary_buffers_preserved_fp32(source_model, label="exported-bf16")
    _assert_all_state_tensors_finite(source_model.state_dict(), label="exported-bf16")
    return source_model


def export_and_verify_standalone_sharded_bf16_checkpoint(
    model_or_factory: nn.Module | Callable[[], nn.Module],
    export_dir: Path,
    *,
    test_input_ids: torch.Tensor | None = None,
    tokenizer: PreTrainedTokenizerFast | None = None,
    config: ShardedExportConfig | None = None,
) -> dict[str, Any]:
    """Export standalone BF16 shards with `peak_concurrent_full_models == 1`."""
    cfg = config or ShardedExportConfig()
    export_dir.mkdir(parents=True, exist_ok=True)
    baseline_bytes = measure_live_cpu_tensor_storage_bytes()
    source_model = _prepare_source_model_bf16(model_or_factory)

    _, single_model_bytes = _collect_module_cpu_storage_ptrs_and_bytes(source_model)
    single_model_bytes = max(
        1,
        single_model_bytes,
        measure_live_cpu_tensor_storage_bytes() - baseline_bytes,
    )
    src_ids = _resolve_nonempty_export_probe_ids(test_input_ids, tokenizer, cfg)
    with torch.no_grad():
        source_logits = (
            source_model(input_ids=src_ids)
            .logits.detach()
            .to(device="cpu", dtype=torch.float32)
            .clone()
        )
    if source_logits.numel() <= 0 or not bool(
        torch.isfinite(source_logits).all().item()
    ):
        raise Stage2ContractViolationError(
            "Non-finite or empty source_logits during BF16 export!"
        )

    tensor_digests = _capture_source_tensor_digests(source_model)
    source_model.save_pretrained(
        export_dir,
        safe_serialization=True,
        max_shard_size=cfg.max_shard_size,
    )
    if tokenizer is not None:
        tokenizer.save_pretrained(export_dir)

    # Free source_model completely BEFORE loading reloaded_model (peak models == 1!)
    _release_module_storages_in_place(source_model)
    del source_model, model_or_factory
    gc.collect()
    between_models_delta = max(
        0, measure_live_cpu_tensor_storage_bytes() - baseline_bytes
    )

    shard_files = sorted(export_dir.glob("*.safetensors"))
    index_file = export_dir / "model.safetensors.index.json"
    if not shard_files:
        raise Stage2ContractViolationError("Export produced 0 safetensors files!")
    if cfg.require_multi_shard and (
        len(shard_files) < MIN_MULTI_SHARD_COUNT or not index_file.exists()
    ):
        raise Stage2ContractViolationError(
            f"Expected multi-shard export with model.safetensors.index.json, "
            f"got {len(shard_files)} shard(s) and index_exists={index_file.exists()}."
        )

    file_hashes = {
        fpath.name: compute_chunked_file_sha256(fpath, chunk_bytes=cfg.chunk_bytes)
        for fpath in sorted(export_dir.iterdir())
        if fpath.is_file()
    }
    shard_hashes = {sf.name: file_hashes[sf.name] for sf in shard_files}
    idx_sha = file_hashes.get("model.safetensors.index.json")

    ref = CapturedSourceExportReference(
        src_ids=src_ids,
        source_logits=source_logits,
        tensor_digests=tensor_digests,
        expected_index_sha256=idx_sha,
        expected_shard_sha256_by_filename=shard_hashes,
    )
    reload_audit = verify_exported_sharded_bf16_reload(
        export_dir,
        ref,
        expect_tokenizer=tokenizer is not None,
        config=cfg,
        baseline_live_bytes=baseline_bytes,
    )
    post_cleanup_delta = max(
        0, measure_live_cpu_tensor_storage_bytes() - baseline_bytes
    )

    descriptor = None
    if idx_sha is not None:
        content = _hash_materialized_safetensors_path(
            export_dir, arm_id="export", expected_index_sha256=idx_sha,
            expected_shards=shard_hashes,
        )
        descriptor = IndexedCheckpointDescriptor(
            export_dir, idx_sha, shard_hashes, content["live_weight_sha256"]
        )
    return {
        "indexed_checkpoint": descriptor,
        "between_models_live_tensor_bytes": between_models_delta,
        "chunk_bytes": cfg.chunk_bytes,
        "file_sha256s": file_hashes,
        "finite_weights_and_logits_verified": True,
        "fp32_rotary_buffer_count": reload_audit["fp32_rotary_buffer_count"],
        "fp32_rotary_buffers_verified": reload_audit["fp32_rotary_buffers_verified"],
        "has_sharded_index": index_file.exists(),
        "max_logit_abs_diff": reload_audit["max_logit_abs_diff"],
        "max_weight_abs_diff": reload_audit["max_weight_abs_diff"],
        "offline_tokenizer_reload_verified": reload_audit[
            "offline_tokenizer_reload_verified"
        ],
        "peak_concurrent_full_models": PEAK_CONCURRENT_FULL_BF16_MODELS,
        "peak_reload_extra_bytes_above_bf16_model": reload_audit[
            "peak_reload_extra_bytes_above_bf16_model"
        ],
        "peak_reload_live_tensor_bytes": reload_audit["peak_reload_live_tensor_bytes"],
        "post_reload_cleanup_live_tensor_bytes": post_cleanup_delta,
        "probe_token_count": int(src_ids.shape[-1]),
        "reload_chunk_elems": cfg.reload_chunk_elems,
        "reload_parity_verified": True,
        "reloaded_model_resident_tensor_bytes": reload_audit[
            "reloaded_model_resident_tensor_bytes"
        ],
        "shard_count": len(shard_files),
        "single_model_tensor_bytes": single_model_bytes,
    }


def _resolve_nonempty_export_probe_ids(
    test_input_ids: torch.Tensor | None,
    tokenizer: PreTrainedTokenizerFast | None,
    cfg: ShardedExportConfig,
) -> torch.Tensor:
    """Resolve probe `src_ids` and enforce `expected_probe_len` (default 23)."""
    if test_input_ids is not None:
        if test_input_ids.numel() <= 0:
            raise Stage2ContractViolationError(
                "test_input_ids must be non-empty for reload_parity_verified!"
            )
        return test_input_ids
    if tokenizer is not None:
        enc = tokenizer(cfg.probe_text, return_tensors="pt")
        ids = enc["input_ids"]
        if ids.ndim != MATRIX_NDIM or ids.numel() <= 0:
            raise Stage2ContractViolationError("Tokenizer produced empty probe_ids!")
        if (
            cfg.expected_probe_len is not None
            and int(ids.shape[-1]) != cfg.expected_probe_len
        ):
            raise Stage2ContractViolationError(
                f"Source tokenizer probe length {int(ids.shape[-1])} != "
                f"expected_probe_len={cfg.expected_probe_len}!"
            )
        return ids
    raise Stage2ContractViolationError(
        "Non-empty test_input_ids or tokenizer probe required for reload parity!"
    )


def _assert_reloaded_matches_captured_digest(
    key: str,
    rel_t: torch.Tensor,
    act_sha: str,
    ref: CapturedSourceExportReference,
) -> None:
    """Verify reloaded tensor `(shape, dtype, sha256)` vs pre-export digest."""
    if key not in ref.tensor_digests:
        return
    exp_shape, exp_dtype, exp_sha = ref.tensor_digests[key]
    act_shape = tuple(int(d) for d in rel_t.shape)
    act_dtype = str(rel_t.dtype)
    if act_shape != exp_shape or act_dtype != exp_dtype or act_sha != exp_sha:
        raise Stage2ContractViolationError(
            f"Reloaded tensor drift vs pre-export digest on '{key}': "
            f"shape={act_shape}/{exp_shape}, dtype={act_dtype}/{exp_dtype}"
        )


def _stream_verify_reloaded_against_shards_and_digests(
    export_dir: Path,
    reloaded: nn.Module,
    ref: CapturedSourceExportReference,
    cfg: ShardedExportConfig,
    live_baseline_and_pre_loop: tuple[int, int],
) -> tuple[float, int, int, int]:
    """Chunk-stream reloaded weights vs digests & disk slices while model is live."""
    baseline_bytes, pre_loop_live_bytes = live_baseline_and_pre_loop
    rel_sd = reloaded.state_dict()
    if ref.tensor_digests and set(rel_sd.keys()) != set(ref.tensor_digests.keys()):
        raise Stage2ContractViolationError(
            "Reloaded checkpoint state_dict keys differ from exported model!"
        )

    largest_key = max((int(t.numel()), k) for k, t in rel_sd.items())[1]
    resident_ptrs, resident_model_bytes = _collect_module_cpu_storage_ptrs_and_bytes(
        reloaded
    )
    base_live_delta = max(resident_model_bytes, pre_loop_live_bytes - baseline_bytes)
    midpoint_sampled = {"extra_bytes": 0, "live_delta_bytes": base_live_delta}

    def _sample_at_largest_midpoint() -> None:
        live_now = measure_live_cpu_tensor_storage_bytes()
        extra_now = max(0, live_now - pre_loop_live_bytes)
        live_delta = max(resident_model_bytes + extra_now, live_now - baseline_bytes)
        midpoint_sampled["live_delta_bytes"] = max(
            midpoint_sampled["live_delta_bytes"], live_delta
        )
        midpoint_sampled["extra_bytes"] = max(
            midpoint_sampled["extra_bytes"], extra_now
        )

    max_weight_diff = 0.0
    verified_keys: set[str] = set()

    with _LiveCpuTensorPeakDispatchTracker(resident_ptrs) as tracker:
        for sf in sorted(ref.expected_shard_sha256_by_filename.keys()):
            spath = export_dir / sf
            with safe_open(str(spath), framework="pt", device="cpu") as fh:
                for key in list(fh.keys()):
                    if key not in rel_sd:
                        raise Stage2ContractViolationError(
                            f"Exported shard key '{key}' missing from reloaded model!"
                        )
                    rel_t = rel_sd[key]
                    disk_slice = fh.get_slice(key)
                    act_sha, diff = _chunked_tensor_finiteness_sha256_and_max_abs_diff(
                        rel_t,
                        ChunkedTensorVerifyOptions(
                            reference_source=disk_slice,
                            chunk_elems=cfg.reload_chunk_elems,
                            label=f"reloaded-bf16 tensor '{key}'",
                            midpoint_live_sample_fn=(
                                _sample_at_largest_midpoint
                                if key == largest_key
                                else None
                            ),
                        ),
                    )
                    _assert_reloaded_matches_captured_digest(key, rel_t, act_sha, ref)
                    max_weight_diff = max(max_weight_diff, diff)
                    verified_keys.add(key)
                    del disk_slice

        for key in sorted(set(rel_sd.keys()) - verified_keys):
            rel_t = rel_sd[key]
            act_sha, _ = _chunked_tensor_finiteness_sha256_and_max_abs_diff(
                rel_t,
                ChunkedTensorVerifyOptions(
                    chunk_elems=cfg.reload_chunk_elems,
                    label=f"reloaded-bf16 buffer '{key}'",
                ),
            )
            _assert_reloaded_matches_captured_digest(key, rel_t, act_sha, ref)

    peak_extra_bytes = max(
        midpoint_sampled["extra_bytes"],
        tracker.peak_extra_op_bytes,
    )
    peak_live_delta_bytes = max(
        midpoint_sampled["live_delta_bytes"],
        resident_model_bytes + peak_extra_bytes,
    )
    if peak_extra_bytes > cfg.max_reload_extra_bytes:
        raise Stage2ContractViolationError(
            f"Reload chunked comparison exceeded temporary memory budget: "
            f"{peak_extra_bytes} B > {cfg.max_reload_extra_bytes} B!"
        )
    return (
        max_weight_diff,
        peak_extra_bytes,
        peak_live_delta_bytes,
        resident_model_bytes,
    )


def verify_exported_sharded_bf16_reload(
    export_dir: Path,
    ref: CapturedSourceExportReference,
    *,
    expect_tokenizer: bool,
    config: ShardedExportConfig | None = None,
    baseline_live_bytes: int | None = None,
) -> dict[str, Any]:
    """Verify byte-digests, <=64 MiB chunked reload, & 23-token parity."""
    cfg = config or ShardedExportConfig()
    eff_baseline = (
        baseline_live_bytes
        if baseline_live_bytes is not None
        else measure_live_cpu_tensor_storage_bytes()
    )
    index_file = export_dir / "model.safetensors.index.json"
    if index_file.exists():
        validate_sharded_safetensors_index(
            export_dir,
            IndexValidationSpec(chunk_bytes=cfg.chunk_bytes),
            expected_index_sha256=ref.expected_index_sha256,
            expected_shard_sha256_by_filename=ref.expected_shard_sha256_by_filename,
        )
    else:
        for sf, exp_sha in ref.expected_shard_sha256_by_filename.items():
            act_sha = compute_chunked_file_sha256(
                export_dir / sf, chunk_bytes=cfg.chunk_bytes
            )
            if act_sha != exp_sha:
                raise Stage2ContractViolationError(
                    f"Single-shard byte-digest tamper on '{sf}': "
                    f"{act_sha} != {exp_sha}"
                )

    tokenizer_verified = False
    eval_ids = ref.src_ids
    if expect_tokenizer:
        rel_tok = AutoTokenizer.from_pretrained(
            export_dir,
            local_files_only=True,
            trust_remote_code=False,
        )
        rel_ids = rel_tok(cfg.probe_text, return_tensors="pt")["input_ids"]
        if rel_ids.shape != ref.src_ids.shape or not torch.equal(rel_ids, ref.src_ids):
            raise Stage2ContractViolationError(
                f"Reloaded offline tokenizer ID/shape mismatch vs source tokenizer: "
                f"src_shape={tuple(ref.src_ids.shape)}, "
                f"rel_shape={tuple(rel_ids.shape)}"
            )
        eval_ids = rel_ids
        tokenizer_verified = True

    try:
        reloaded = AutoModelForCausalLM.from_pretrained(
            export_dir,
            dtype=torch.bfloat16,
            local_files_only=True,
            trust_remote_code=False,
        ).eval()
    except TypeError:
        reloaded = AutoModelForCausalLM.from_pretrained(
            export_dir,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
            trust_remote_code=False,
        ).eval()

    rotary_audit = verify_rotary_buffers_preserved_fp32(
        reloaded, label="reloaded-bf16"
    )
    gc.collect()
    pre_loop_live_bytes = measure_live_cpu_tensor_storage_bytes()
    (
        max_weight_diff,
        peak_reload_extra_bytes,
        peak_chunk_live_bytes,
        resident_model_bytes,
    ) = _stream_verify_reloaded_against_shards_and_digests(
        export_dir,
        reloaded,
        ref,
        cfg,
        (eff_baseline, pre_loop_live_bytes),
    )
    with torch.no_grad():
        rel_logits = reloaded(input_ids=eval_ids).logits.to(torch.float32)
    forward_live_delta = max(
        0, measure_live_cpu_tensor_storage_bytes() - eff_baseline
    )
    peak_reload_live_bytes = max(peak_chunk_live_bytes, forward_live_delta)

    _release_module_storages_in_place(reloaded)
    del reloaded
    gc.collect()

    if rel_logits.shape != ref.source_logits.shape or rel_logits.numel() <= 0:
        raise Stage2ContractViolationError(
            f"Reloaded logits shape {tuple(rel_logits.shape)} != "
            f"source logits shape {tuple(ref.source_logits.shape)}"
        )
    if not bool(torch.isfinite(rel_logits).all().item()):
        raise Stage2ContractViolationError("Non-finite reloaded logits in parity!")

    max_logit_diff = float((ref.source_logits - rel_logits).abs().max().item())
    if (
        not math.isfinite(max_weight_diff)
        or not math.isfinite(max_logit_diff)
        or max_weight_diff > 0.0
        or max_logit_diff > cfg.logit_abs_tol
    ):
        raise Stage2ContractViolationError(
            f"Sharded BF16 reload parity failed: "
            f"max_weight_diff={max_weight_diff}, max_logit_diff={max_logit_diff}"
        )
    return {
        "fp32_rotary_buffer_count": rotary_audit["rotary_buffer_count"],
        "fp32_rotary_buffers_verified": rotary_audit["fp32_rotary_buffers_verified"],
        "max_logit_abs_diff": max_logit_diff,
        "max_weight_abs_diff": max_weight_diff,
        "offline_tokenizer_reload_verified": tokenizer_verified,
        "peak_reload_extra_bytes_above_bf16_model": peak_reload_extra_bytes,
        "peak_reload_live_tensor_bytes": peak_reload_live_bytes,
        "reloaded_model_resident_tensor_bytes": resident_model_bytes,
    }


# ---------------------------------------------------------------------------
# 5. Exact Stage-1 (2d420a4) Repeated Panel, Strict Gold Isolation, Cross-Shard
#    Arm-Weight Binding, Immutable Consume-Once Guard, & AST Security Gate
# ---------------------------------------------------------------------------

PROMPT_ONLY_WHITELIST_KEYS: tuple[str, ...] = (
    "input_ids",
    "public_prompt_sha256",
    "tokenizer_sha256",
    "rendered_input_ids_sha256",
    "item_id",
    "sub_benchmark",
    "prompt",
    "prompt_sha256",
    "max_new_tokens",
)
VALID_WAVE3_SHARD_ROLES: frozenset[str] = frozenset(
    {"wave3_eval_generation_shard"}
)
CODING_SUB_BENCHMARK_IDS: frozenset[str] = frozenset(
    {
        "LiveCodeBench-PublicIO-64",
        "HumanEval-OfficialCheck-64",
        "MBPP-TestList-64",
    }
)
CODING_SUB_BENCHMARK_PREFIXES: tuple[str, ...] = (
    "LiveCodeBench",
    "HumanEval",
    "MBPP",
)


@dataclass(frozen=True)
class Stage2EvalBenchmarkSpec:
    """Locked specification for one benchmark inside the 4-Pillar AA-Mirror Index."""

    benchmark_id: str
    pillar: str
    pillar_weight: float
    n_items: int
    max_new_tokens: int
    hf_dataset_id: str
    hf_config: str | tuple[str, ...] | None
    hf_split: str
    pinned_revision_sha: str
    split_selection_rule: str = "first 64 rows of split"
    prompt_builder_template: str = "{prompt}"
    grader_rule: str = "deterministic_exact_or_exec_grader"


# 100% mirror of Stage-1B (`2d420a4:milestones/scripts/modal_flagship1_hyper_decoder.py`
# L5126-5523, L5816-5863): exact 10 repos, 40-char SHAs, split rules, prompt builders,
# grader rules, and exact 10 `max_new_tokens` caps for cross-scale (0.5B/1.5B -> 8B)!
STAGE1_EXACT_REPEATED_PANEL_BENCHMARKS: tuple[Stage2EvalBenchmarkSpec, ...] = (
    Stage2EvalBenchmarkSpec(
        benchmark_id="LiveCodeBench-PublicIO-64",
        pillar="Coding",
        pillar_weight=0.25,
        n_items=64,
        max_new_tokens=192,
        hf_dataset_id="livecodebench/code_generation_lite",
        hf_config=None,
        hf_split="test",
        pinned_revision_sha="0fe84c3912ea0c4d4a78037083943e8f0c4dd505",
        split_selection_rule=(
            "stream first 160 test rows; select first 64 with >=1 non-empty "
            "public_test_cases I/O pair"
        ),
        prompt_builder_template=(
            "Write a complete Python 3 program reading from stdin and printing the "
            "answer to stdout.\n\nProblem:\n{q_txt[:1400]}\n\n```python\n"
        ),
        grader_rule="isolated_subprocess_python3_stdin_stdout_all_public_io_cases",
    ),
    Stage2EvalBenchmarkSpec(
        benchmark_id="HumanEval-OfficialCheck-64",
        pillar="Coding",
        pillar_weight=0.25,
        n_items=64,
        max_new_tokens=192,
        hf_dataset_id="evalplus/humanevalplus",
        hf_config=None,
        hf_split="test",
        pinned_revision_sha="d32357cf319e50e9c8d8dab5ea876c72b0fd321b",
        split_selection_rule="first 64 rows of test split",
        prompt_builder_template=(
            "Complete the following Python function:\n```python\n{prompt}"
        ),
        grader_rule="isolated_subprocess_python3_evalplus_test_plus_check_entry_point",
    ),
    Stage2EvalBenchmarkSpec(
        benchmark_id="MBPP-TestList-64",
        pillar="Coding",
        pillar_weight=0.25,
        n_items=64,
        max_new_tokens=192,
        hf_dataset_id="evalplus/mbppplus",
        hf_config=None,
        hf_split="test",
        pinned_revision_sha="b2d74c91837c3f2a20c1299ae98133cbe7cfa077",
        split_selection_rule="first 64 rows of test split",
        prompt_builder_template=(
            "{prompt_or_text}\nSatisfy these assertions:\n{first_test}\n```python\n"
        ),
        grader_rule=(
            "isolated_subprocess_python3_test_imports_plus_test_list_and_challenge"
        ),
    ),
    Stage2EvalBenchmarkSpec(
        benchmark_id="TheoremQA-64",
        pillar="Science & Math Reasoning",
        pillar_weight=0.25,
        n_items=64,
        max_new_tokens=160,
        hf_dataset_id="TIGER-Lab/TheoremQA",
        hf_config=None,
        hf_split="test",
        pinned_revision_sha="a340b1782960a712843aae3ed25f1e013cc008a5",
        split_selection_rule="first 64 rows of test split",
        prompt_builder_template=(
            "Solve concisely and put the final value inside \\boxed{}.\n\n"
            "{Question}\nAnswer:"
        ),
        grader_rule="grade_science_math_response(resp, str(Answer))",
    ),
    Stage2EvalBenchmarkSpec(
        benchmark_id="MATH-500-64",
        pillar="Science & Math Reasoning",
        pillar_weight=0.25,
        n_items=64,
        max_new_tokens=192,
        hf_dataset_id="HuggingFaceH4/MATH-500",
        hf_config=None,
        hf_split="test",
        pinned_revision_sha="6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
        split_selection_rule="first 64 rows of test split",
        prompt_builder_template=(
            "Solve step by step concisely and put the final answer in \\boxed{}.\n\n"
            "{problem}\nAnswer:"
        ),
        grader_rule="grade_science_math_response(resp, str(answer))",
    ),
    Stage2EvalBenchmarkSpec(
        benchmark_id="GSM8K-64",
        pillar="Science & Math Reasoning",
        pillar_weight=0.25,
        n_items=64,
        max_new_tokens=160,
        hf_dataset_id="openai/gsm8k",
        hf_config="main",
        hf_split="test",
        pinned_revision_sha="740312add88f781978c0658806c59bc2815b9866",
        split_selection_rule="first 64 rows of main/test split",
        prompt_builder_template=(
            "Solve this math problem and end with #### <number>.\n\n"
            "{question}\nAnswer:"
        ),
        grader_rule="grade_science_math_response(resp, answer.split('####')[-1])",
    ),
    Stage2EvalBenchmarkSpec(
        benchmark_id="MMLU-Pro-64",
        pillar="General Knowledge",
        pillar_weight=0.25,
        n_items=64,
        max_new_tokens=48,
        hf_dataset_id="TIGER-Lab/MMLU-Pro",
        hf_config=None,
        hf_split="test",
        pinned_revision_sha="b189ec765aa7ed75c8acfea42df31fdae71f97be",
        split_selection_rule="first 64 rows of test split",
        prompt_builder_template=(
            "Choose the single best option (A..J) and end with \\boxed{LETTER}.\n\n"
            "{question}\n{opt_lines}\nAnswer:"
        ),
        grader_rule="grade_multiple_choice_response(resp, correct_letter, num_choices)",
    ),
    Stage2EvalBenchmarkSpec(
        benchmark_id="ARC-Challenge-64",
        pillar="General Knowledge",
        pillar_weight=0.25,
        n_items=64,
        max_new_tokens=48,
        hf_dataset_id="allenai/ai2_arc",
        hf_config="ARC-Challenge",
        hf_split="test",
        pinned_revision_sha="210d026faf9955653af8916fad021475a3f00453",
        split_selection_rule="first 64 rows of ARC-Challenge/test split",
        prompt_builder_template=(
            "Select the correct option (A, B, C, or D) and state \\boxed{LETTER}.\n\n"
            "{question}\n{opt_lines}\nAnswer:"
        ),
        grader_rule="grade_multiple_choice_response(resp, correct_letter, 4)",
    ),
    Stage2EvalBenchmarkSpec(
        benchmark_id="IFEval-64",
        pillar="Knowledge Work & IF",
        pillar_weight=0.25,
        n_items=64,
        max_new_tokens=192,
        hf_dataset_id="google/IFEval",
        hf_config=None,
        hf_split="train",
        pinned_revision_sha="966cd89545d6b6acfd7638bc708b98261ca58e84",
        split_selection_rule=(
            "stream first 200 train rows; filter strictly to "
            "is_ifeval_item_fully_supported(instruction_id_list); take first 64"
        ),
        prompt_builder_template="{prompt}",
        grader_rule=(
            "evaluate_ifeval_constraints(resp, instruction_id_list, kwargs_list)"
            "['prompt_level_strict_passed']"
        ),
    ),
    Stage2EvalBenchmarkSpec(
        benchmark_id="BBH-64",
        pillar="Knowledge Work & IF",
        pillar_weight=0.25,
        n_items=64,
        max_new_tokens=64,
        hf_dataset_id="SaylorTwift/bbh",
        hf_config=("boolean_expressions", "logical_deduction_three_objects"),
        hf_split="test",
        pinned_revision_sha="b5306be6f827cfafbb545ff5a51f96916029b0fd",
        split_selection_rule=(
            "32 test rows of boolean_expressions + 32 test rows of "
            "logical_deduction_three_objects (exact 2d420a4 L5494-5508)"
        ),
        prompt_builder_template=(
            "Answer concisely and put the final answer after 'Answer:'.\n\n"
            "{input}\nAnswer:"
        ),
        grader_rule="grade_bbh_response(resp, str(target))",
    ),
)

# Primary cross-scale Stage-2 benchmark schedule MUST be the exact Stage-1B panel!
STAGE2_AA_MIRROR_BENCHMARKS: tuple[Stage2EvalBenchmarkSpec, ...] = (
    STAGE1_EXACT_REPEATED_PANEL_BENCHMARKS
)

_WITHIN_8B_EXTENDED_CAPS_BY_BENCH: dict[str, int] = {
    "ARC-Challenge-64": 256,
    "BBH-64": 512,
    "GSM8K-64": 512,
    "HumanEval-OfficialCheck-64": 512,
    "IFEval-64": 768,
    "LiveCodeBench-PublicIO-64": 768,
    "MATH-500-64": 1024,
    "MBPP-TestList-64": 512,
    "MMLU-Pro-64": 256,
    "TheoremQA-64": 1024,
}

STAGE2_WITHIN_8B_EXTENDED_CAP_BENCHMARKS: tuple[Stage2EvalBenchmarkSpec, ...] = tuple(
    Stage2EvalBenchmarkSpec(
        benchmark_id=b.benchmark_id,
        pillar=b.pillar,
        pillar_weight=b.pillar_weight,
        n_items=b.n_items,
        max_new_tokens=_WITHIN_8B_EXTENDED_CAPS_BY_BENCH[b.benchmark_id],
        hf_dataset_id=b.hf_dataset_id,
        hf_config=b.hf_config,
        hf_split=b.hf_split,
        pinned_revision_sha=b.pinned_revision_sha,
        split_selection_rule=b.split_selection_rule,
        prompt_builder_template=b.prompt_builder_template,
        grader_rule=b.grader_rule,
    )
    for b in STAGE1_EXACT_REPEATED_PANEL_BENCHMARKS
)


def _serialize_benchmark_spec(b: Stage2EvalBenchmarkSpec) -> dict[str, Any]:
    doc = asdict(b)
    if isinstance(doc["hf_config"], tuple):
        doc["hf_config"] = list(doc["hf_config"])
    return doc


STAGE1_PROMPT_AND_TOKENIZATION_POLICY_ID = (
    "stage1_2d420a4_raw_prompt_1024_exact_cap_bucketing_v1"
)
STAGE2_EXTENDED_PROMPT_AND_TOKENIZATION_POLICY_ID = (
    "stage2_within_8b_extended_cap_2048_v1"
)
BBH_SUBTASK_HALF_ITEMS = 32
EXPECTED_ITEMS_PER_SUBBENCHMARK = 64
EXPECTED_REPEATED_PANEL_BENCHMARK_COUNT = 10

STAGE1_EXACT_REPEATED_PANEL_SPEC: dict[str, Any] = {
    "bbh_subtask_split_counts": {
        "boolean_expressions": BBH_SUBTASK_HALF_ITEMS,
        "logical_deduction_three_objects": BBH_SUBTASK_HALF_ITEMS,
    },
    "benchmarks": [
        _serialize_benchmark_spec(b) for b in STAGE1_EXACT_REPEATED_PANEL_BENCHMARKS
    ],
    "cross_scale_comparison_permitted": False,
    "structural_fixture_only": True,
    "direct_scaling_rungs": ["0.5B", "1.5B", "4B", "8B"],
    "distinct_max_new_tokens_caps": sorted(
        {b.max_new_tokens for b in STAGE1_EXACT_REPEATED_PANEL_BENCHMARKS}
    ),
    "ordered_max_new_tokens_by_subbenchmark": [
        b.max_new_tokens for b in STAGE1_EXACT_REPEATED_PANEL_BENCHMARKS
    ],
    "panel_id": "stage1_exact_repeated_panel_640",
    "prompt_token_budget": STAGE2_EVAL_PROMPT_TOKEN_BUDGET,
    "stage1_prompt_and_tokenization_policy_id": (
        STAGE1_PROMPT_AND_TOKENIZATION_POLICY_ID
    ),
    "stage1_reference_commit": STAGE1B_REFERENCE_COMMIT_SHA,
    "total_items": sum(b.n_items for b in STAGE1_EXACT_REPEATED_PANEL_BENCHMARKS),
}

STAGE2_WITHIN_8B_EXTENDED_CAP_SPEC: dict[str, Any] = {
    "bbh_subtask_split_counts": {
        "boolean_expressions": BBH_SUBTASK_HALF_ITEMS,
        "logical_deduction_three_objects": BBH_SUBTASK_HALF_ITEMS,
    },
    "benchmarks": [
        _serialize_benchmark_spec(b)
        for b in STAGE2_WITHIN_8B_EXTENDED_CAP_BENCHMARKS
    ],
    "cross_scale_comparison_permitted": False,
    "distinct_max_new_tokens_caps": sorted(
        {b.max_new_tokens for b in STAGE2_WITHIN_8B_EXTENDED_CAP_BENCHMARKS}
    ),
    "ordered_max_new_tokens_by_subbenchmark": [
        b.max_new_tokens for b in STAGE2_WITHIN_8B_EXTENDED_CAP_BENCHMARKS
    ],
    "panel_id": "stage2_within_8b_extended_cap_panel_640",
    "permitted_scope": "within_8b_gate_2b_optional_extended_suite_only",
    "prompt_token_budget": STAGE2_EVAL_PROMPT_TOKEN_BUDGET,
    "seq_len_budget": STAGE2_EVAL_SEQ_LEN_BUDGET,
    "stage1_prompt_and_tokenization_policy_id": (
        STAGE2_EXTENDED_PROMPT_AND_TOKENIZATION_POLICY_ID
    ),
    "total_items": sum(b.n_items for b in STAGE2_WITHIN_8B_EXTENDED_CAP_BENCHMARKS),
}


def default_repeated_panel_source_metadata(
    benchmarks: Sequence[Stage2EvalBenchmarkSpec] = (
        STAGE1_EXACT_REPEATED_PANEL_BENCHMARKS
    ),
    *,
    policy_id: str | None = None,
) -> dict[str, Any]:
    """Build canonical source provenance metadata for a 640-row panel schedule."""
    exact_caps = [b.max_new_tokens for b in STAGE1_EXACT_REPEATED_PANEL_BENCHMARKS]
    cur_caps = [b.max_new_tokens for b in benchmarks]
    eff_policy = policy_id or (
        STAGE1_PROMPT_AND_TOKENIZATION_POLICY_ID
        if cur_caps == exact_caps
        else STAGE2_EXTENDED_PROMPT_AND_TOKENIZATION_POLICY_ID
    )
    eff_panel_id = (
        "stage1_exact_repeated_panel_640"
        if cur_caps == exact_caps
        else "stage2_within_8b_extended_cap_panel_640"
    )
    return {
        "bbh_subtask_split_counts": {
            "boolean_expressions": BBH_SUBTASK_HALF_ITEMS,
            "logical_deduction_three_objects": BBH_SUBTASK_HALF_ITEMS,
        },
        "benchmarks": [_serialize_benchmark_spec(b) for b in benchmarks],
        "panel_id": eff_panel_id,
        "stage1_prompt_and_tokenization_policy_id": eff_policy,
        "stage1_reference_commit": STAGE1B_REFERENCE_COMMIT_SHA,
    }


def _normalize_dataset_config_value(raw_cfg: Any) -> str | list[str] | None:
    if raw_cfg is None:
        return None
    if isinstance(raw_cfg, (list, tuple)):
        return [str(x) for x in raw_cfg]
    return str(raw_cfg)


def _verify_repeated_panel_source_metadata_doc(
    source_metadata: Mapping[str, Any],
) -> None:
    """Verify `source_metadata` directly against `STAGE1_EXACT_REPEATED_PANEL_SPEC`."""
    if not isinstance(source_metadata, Mapping):
        raise Stage2ContractViolationError("source_metadata must be a Mapping!")
    ref_commit = str(
        source_metadata.get("stage1_reference_commit", STAGE1B_REFERENCE_COMMIT_SHA)
    )
    if ref_commit != STAGE1B_REFERENCE_COMMIT_SHA:
        raise Stage2ContractViolationError(
            f"Repeated-panel stage1_reference_commit mismatch: "
            f"{ref_commit!r} != {STAGE1B_REFERENCE_COMMIT_SHA!r}"
        )
    policy_id = str(
        source_metadata.get("stage1_prompt_and_tokenization_policy_id", "")
    )
    if policy_id != STAGE1_PROMPT_AND_TOKENIZATION_POLICY_ID:
        raise Stage2ContractViolationError(
            f"Repeated-panel stage1_prompt_and_tokenization_policy_id mismatch: "
            f"{policy_id!r} != {STAGE1_PROMPT_AND_TOKENIZATION_POLICY_ID!r}"
        )
    bbh_counts = source_metadata.get("bbh_subtask_split_counts")
    exp_bbh = {
        "boolean_expressions": BBH_SUBTASK_HALF_ITEMS,
        "logical_deduction_three_objects": BBH_SUBTASK_HALF_ITEMS,
    }
    if bbh_counts != exp_bbh:
        raise Stage2ContractViolationError(
            f"Repeated-panel BBH split counts mismatch: {bbh_counts!r} != {exp_bbh!r}"
        )

    bench_list = source_metadata.get("benchmarks")
    if (
        not isinstance(bench_list, Sequence)
        or len(bench_list) != EXPECTED_REPEATED_PANEL_BENCHMARK_COUNT
    ):
        raise Stage2ContractViolationError(
            "source_metadata['benchmarks'] must contain all 10 Stage-1 benchmarks!"
        )
    for idx, (b_doc, exp_b) in enumerate(
        zip(bench_list, STAGE1_EXACT_REPEATED_PANEL_BENCHMARKS, strict=True)
    ):
        if not isinstance(b_doc, Mapping):
            raise Stage2ContractViolationError(f"Benchmark[{idx}] must be Mapping!")
        repo_id = str(b_doc.get("hf_dataset_id", b_doc.get("repo_id", "")))
        rev_sha = str(b_doc.get("pinned_revision_sha", b_doc.get("revision_sha", "")))
        ds_split = str(b_doc.get("hf_split", b_doc.get("dataset_split", "")))
        ds_cfg = _normalize_dataset_config_value(
            b_doc["hf_config"]
            if "hf_config" in b_doc
            else b_doc.get("dataset_config")
        )
        exp_cfg = _normalize_dataset_config_value(exp_b.hf_config)
        if (
            str(b_doc.get("benchmark_id", "")) != exp_b.benchmark_id
            or repo_id != exp_b.hf_dataset_id
            or rev_sha != exp_b.pinned_revision_sha
            or ds_split != exp_b.hf_split
            or ds_cfg != exp_cfg
            or int(b_doc.get("n_items", -1)) != exp_b.n_items
            or int(b_doc.get("max_new_tokens", -1)) != exp_b.max_new_tokens
        ):
            raise Stage2ContractViolationError(
                f"Repeated-panel benchmark metadata drift at slot {idx} "
                f"('{exp_b.benchmark_id}'): cross-scale comparison forbidden!"
            )


def _verify_single_repeated_panel_row(
    row: Mapping[str, Any],
    exp_b: Stage2EvalBenchmarkSpec,
    within_bench_idx: int,
) -> str:
    """Verify 1 row's sub-benchmark, cap, repo, 40-hex SHA, split, config, & BBH tag."""
    meta = _canonicalize_and_verify_frozen_eval_row(row)
    iid = meta["item_id"]
    if meta["sub_benchmark"] != exp_b.benchmark_id:
        raise Stage2ContractViolationError(
            f"Repeated-panel row order/count drift on '{iid}': expected "
            f"'{exp_b.benchmark_id}', got '{meta['sub_benchmark']}'!"
        )
    if meta["max_new_tokens"] != exp_b.max_new_tokens:
        raise Stage2ContractViolationError(
            f"Repeated-panel max_new_tokens drift on '{iid}': "
            f"{meta['max_new_tokens']} != {exp_b.max_new_tokens}!"
        )

    repo_id = str(row.get("hf_dataset_id", row.get("repo_id", "")))
    rev_sha = str(row.get("pinned_revision_sha", row.get("revision_sha", "")))
    ds_split = str(row.get("hf_split", row.get("dataset_split", "")))
    policy_id = str(row.get("stage1_prompt_and_tokenization_policy_id", ""))
    if (
        repo_id != exp_b.hf_dataset_id
        or not HEX40_RE.fullmatch(rev_sha)
        or rev_sha != exp_b.pinned_revision_sha
        or ds_split != exp_b.hf_split
        or policy_id != STAGE1_PROMPT_AND_TOKENIZATION_POLICY_ID
    ):
        raise Stage2ContractViolationError(
            f"Repeated-panel row provenance drift on '{iid}': "
            f"repo={repo_id!r}, rev={rev_sha!r}, split={ds_split!r}, "
            f"policy={policy_id!r}"
        )

    raw_cfg = row["hf_config"] if "hf_config" in row else row.get("dataset_config")
    ds_cfg = _normalize_dataset_config_value(raw_cfg)
    if exp_b.benchmark_id != "BBH-64":
        exp_cfg = _normalize_dataset_config_value(exp_b.hf_config)
        if ds_cfg != exp_cfg:
            raise Stage2ContractViolationError(
                f"Repeated-panel dataset_config drift on '{iid}': "
                f"{ds_cfg!r} != {exp_cfg!r}"
            )
        return iid

    exp_subset = (
        "boolean_expressions"
        if within_bench_idx < BBH_SUBTASK_HALF_ITEMS
        else "logical_deduction_three_objects"
    )
    act_subset = str(row.get("task_subset", ""))
    valid_prefixes = (
        f"BBH-64::{exp_subset}::",
        f"BBH-64:{exp_subset}:",
    )
    is_stage1_literal_bbh_id = iid == f"BBH-64:{within_bench_idx}"
    if (
        act_subset != exp_subset
        or (not iid.startswith(valid_prefixes) and not is_stage1_literal_bbh_id)
        or ds_cfg != exp_subset
    ):
        raise Stage2ContractViolationError(
            f"Repeated-panel BBH subtask breakdown breach at BBH[{within_bench_idx}] "
            f"('{iid}'): expected subset={exp_subset!r}, got subset={act_subset!r}, "
            f"config={ds_cfg!r}"
        )
    return iid


def _verify_pinned_panel_digests_in_metadata(
    source_metadata: Mapping[str, Any],
    ordered_ids_sha: str,
    public_panel_sha: str,
    panel_sched_sha: str,
) -> None:
    """Verify optional pinned ordered-ID, public-panel, & schedule digests."""
    for id_key in (
        "expected_ordered_640_item_ids_sha256",
        "ordered_640_item_ids_sha256",
    ):
        if id_key in source_metadata and source_metadata[id_key] is not None:
            exp_id_sha = assert_strict_hex64(
                str(source_metadata[id_key]), field_name=id_key
            )
            if ordered_ids_sha != exp_id_sha:
                raise Stage2ContractViolationError(
                    f"Ordered 640-ID list digest mismatch ({id_key}): "
                    f"{ordered_ids_sha} != {exp_id_sha}"
                )
    for pub_key in (
        "expected_eval_bank_sha256",
        "expected_panel_public_sha256",
        "sealed_panel_public_sha256",
        "eval_bank_sha256",
    ):
        if pub_key in source_metadata and source_metadata[pub_key] is not None:
            exp_pub_sha = assert_strict_hex64(
                str(source_metadata[pub_key]), field_name=pub_key
            )
            if public_panel_sha != exp_pub_sha:
                raise Stage2ContractViolationError(
                    f"Ordered 640-row public panel digest mismatch ({pub_key}): "
                    f"{public_panel_sha} != {exp_pub_sha}"
                )
    for sched_key in ("expected_panel_schedule_sha256", "panel_schedule_sha256"):
        if sched_key in source_metadata and source_metadata[sched_key] is not None:
            exp_sched_sha = assert_strict_hex64(
                str(source_metadata[sched_key]), field_name=sched_key
            )
            if panel_sched_sha != exp_sched_sha:
                raise Stage2ContractViolationError(
                    f"Ordered 640-row panel_schedule_sha256 mismatch ({sched_key}): "
                    f"{panel_sched_sha} != {exp_sched_sha}"
                )


def verify_repeated_panel_cross_scale_eligibility(
    eval_bank_rows: Sequence[Mapping[str, Any]],
    source_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify all 640 rows & provenance against `2d420a4` (ignores boolean flags!)."""
    eff_meta = (
        source_metadata
        if source_metadata is not None
        else default_repeated_panel_source_metadata()
    )
    _verify_repeated_panel_source_metadata_doc(eff_meta)

    if len(eval_bank_rows) != STAGE2_TOTAL_EVAL_ITEMS:
        raise Stage2ContractViolationError(
            f"Repeated panel requires exactly {STAGE2_TOTAL_EVAL_ITEMS} rows, "
            f"got {len(eval_bank_rows)}!"
        )

    seen_ids: set[str] = set()
    counts_by_bench: dict[str, int] = {}
    bbh_subset_counts = {
        "boolean_expressions": 0,
        "logical_deduction_three_objects": 0,
    }

    for b_idx, exp_b in enumerate(STAGE1_EXACT_REPEATED_PANEL_BENCHMARKS):
        offset = b_idx * EXPECTED_ITEMS_PER_SUBBENCHMARK
        for within_idx in range(EXPECTED_ITEMS_PER_SUBBENCHMARK):
            row = eval_bank_rows[offset + within_idx]
            iid = _verify_single_repeated_panel_row(row, exp_b, within_idx)
            if iid in seen_ids:
                raise Stage2ContractViolationError(
                    f"Duplicate item_id '{iid}' in repeated panel!"
                )
            seen_ids.add(iid)
            counts_by_bench[exp_b.benchmark_id] = (
                counts_by_bench.get(exp_b.benchmark_id, 0) + 1
            )
            if exp_b.benchmark_id == "BBH-64":
                subset_key = str(row["task_subset"])
                bbh_subset_counts[subset_key] += 1

    ordered_ids_sha = compute_ordered_640_item_ids_sha256(eval_bank_rows)
    public_panel_sha = compute_eval_bank_sha256(eval_bank_rows)
    panel_sched_sha = compute_panel_schedule_sha256(eval_bank_rows)
    _verify_pinned_panel_digests_in_metadata(
        eff_meta, ordered_ids_sha, public_panel_sha, panel_sched_sha
    )

    pins = {
        "expected_stage1_ordered_item_ids_sha256": ordered_ids_sha,
        "expected_stage1_public_rows_sha256": public_panel_sha,
        "expected_stage1_token_cap_schedule_sha256": panel_sched_sha,
    }
    for key, actual in pins.items():
        if eff_meta.get(key) is not None and eff_meta[key] != actual:
            raise Stage2ContractViolationError(f"External Stage-1 pin mismatch: {key}")
    fixture = (
        bool(eff_meta.get("structural_fixture_only"))
        or any(row.get("structural_fixture_only") for row in eval_bank_rows)
        or not all(eff_meta.get(key) for key in pins)
    )
    if not fixture or eff_meta.get("structural_fixture_only") is False:
        _stage1_pins(eff_meta)
    return {
        "bbh_subtask_counts_verified": bbh_subset_counts,
        "counts_by_subbenchmark": counts_by_bench,
        "structural_fixture_only": fixture,
        "cross_scale_comparison_permitted": False,
        "ordered_640_item_ids_sha256": ordered_ids_sha,
        "panel_id": "stage1_exact_repeated_panel_640",
        "panel_schedule_sha256": panel_sched_sha,
        "rows_verified": len(seen_ids),
        "sealed_panel_public_sha256": public_panel_sha,
        "stage1_prompt_and_tokenization_policy_id": (
            STAGE1_PROMPT_AND_TOKENIZATION_POLICY_ID
        ),
        "stage1_reference_commit": STAGE1B_REFERENCE_COMMIT_SHA,
    }


def verify_panel_cross_scale_eligibility(
    panel_spec: Mapping[str, Any],
    *,
    for_cross_scale_comparison: bool,
    eval_bank_rows: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute cross-scale eligibility from pinned specs/rows (never trust boolean!)."""
    if not isinstance(panel_spec, Mapping):
        raise Stage2ContractViolationError("panel_spec must be a Mapping!")
    panel_id = str(panel_spec.get("panel_id", "unknown_panel"))
    claimed_permitted = bool(panel_spec.get("cross_scale_comparison_permitted", False))
    # Public checks never authorize a comparison before sealed scoring.
    fixture = True
    rejection_reason = "requires post-admission verification"
    try:
        if eval_bank_rows is not None:
            audit = verify_repeated_panel_cross_scale_eligibility(
                eval_bank_rows, panel_spec
            )
            fixture = audit["structural_fixture_only"]
        else:
            _verify_repeated_panel_source_metadata_doc(panel_spec)
    except Stage2ContractViolationError as exc:
        rejection_reason = str(exc)

    if for_cross_scale_comparison or claimed_permitted:
        raise Stage2ContractViolationError(
            f"Panel '{panel_id}' failed Stage-1 (2d420a4) repeated-panel "
            f"cross-scale eligibility check ({rejection_reason}); "
            f"cross_scale_comparison_permitted=False!"
        )
    return {
        "cross_scale_comparison_permitted": False,
        "structural_fixture_only": fixture,
        "for_cross_scale_comparison": for_cross_scale_comparison,
        "panel_id": panel_id,
    }


STAGE2_TOTAL_EVAL_ITEMS = sum(b.n_items for b in STAGE2_AA_MIRROR_BENCHMARKS)  # 640
STAGE2_FOUR_ROLES: tuple[str, ...] = (
    "P_enc",
    "D_kl_train",
    "D_kl_val",
    "D_eval_sealed",
)

AA_MIRROR_PILLARS: tuple[str, ...] = (
    "coding",
    "science_math",
    "general_knowledge",
    "knowledge_work_if",
)

AA_MIRROR_SUBBENCHMARKS_BY_PILLAR: dict[str, tuple[str, ...]] = {
    "coding": (
        "LiveCodeBench-PublicIO-64",
        "HumanEval-OfficialCheck-64",
        "MBPP-TestList-64",
    ),
    "science_math": (
        "TheoremQA-64",
        "MATH-500-64",
        "GSM8K-64",
    ),
    "general_knowledge": (
        "MMLU-Pro-64",
        "ARC-Challenge-64",
    ),
    "knowledge_work_if": (
        "IFEval-64",
        "BBH-64",
    ),
}

_SUBBENCHMARK_CANONICAL_ALIASES: dict[str, str] = {
    "arc-challenge": "ARC-Challenge-64",
    "arc-challenge-64": "ARC-Challenge-64",
    "arc_challenge": "ARC-Challenge-64",
    "bbh": "BBH-64",
    "bbh-64": "BBH-64",
    "gpqa-diamond": "TheoremQA-64",
    "gpqa-diamond-64": "TheoremQA-64",
    "gpqa_diamond": "TheoremQA-64",
    "gsm8k": "GSM8K-64",
    "gsm8k-64": "GSM8K-64",
    "humaneval": "HumanEval-OfficialCheck-64",
    "humaneval+": "HumanEval-OfficialCheck-64",
    "humaneval-officialcheck-64": "HumanEval-OfficialCheck-64",
    "ifeval": "IFEval-64",
    "ifeval-64": "IFEval-64",
    "livecodebench": "LiveCodeBench-PublicIO-64",
    "livecodebench-publicio-64": "LiveCodeBench-PublicIO-64",
    "math-500": "MATH-500-64",
    "math-500-64": "MATH-500-64",
    "math500": "MATH-500-64",
    "math_500": "MATH-500-64",
    "mbpp": "MBPP-TestList-64",
    "mbpp+": "MBPP-TestList-64",
    "mbpp-testlist-64": "MBPP-TestList-64",
    "mmlu-pro": "MMLU-Pro-64",
    "mmlu-pro-64": "MMLU-Pro-64",
    "mmlu_pro": "MMLU-Pro-64",
    "theoremqa": "TheoremQA-64",
    "theoremqa-64": "TheoremQA-64",
    "theoremqa_64": "TheoremQA-64",
}


def canonicalize_aa_mirror_subbenchmark_name(name: str) -> str:
    """Resolve an AA-Mirror sub-benchmark identifier or alias to canonical form."""
    clean = name.strip()
    for subs in AA_MIRROR_SUBBENCHMARKS_BY_PILLAR.values():
        if clean in subs:
            return clean
    low = clean.lower()
    if low in _SUBBENCHMARK_CANONICAL_ALIASES:
        return _SUBBENCHMARK_CANONICAL_ALIASES[low]
    raise Stage2ContractViolationError(
        f"Unknown AA-Mirror sub-benchmark name: {name!r}"
    )


# Unified consistent 20-arm Stage-2 roster (15 Qwen2.5-7B Regime A + 5 8B Regime B)
STAGE2_REGIME_A_QWEN25_7B_ARMS: tuple[str, ...] = (
    "anchor:qwen25_7b_origin",
    "anchor:qwen25_7b_instruct",
    "anchor:qwen25_7b_coder",
    "anchor:qwen25_7b_math",
    "rega_qwen25_7b:hyper_tangent_bf16",
    "rega_qwen25_7b:hyper_tangent_int8_qlora",
    "rega_qwen25_7b:hyper_tangent_int8_fixed_merged",
    "rega_qwen25_7b:hyper_tangent_int8_recalibrated",
    "rega_qwen25_7b:task_arithmetic",
    "rega_qwen25_7b:ties_merging",
    "rega_qwen25_7b:dare_ties",
    "rega_qwen25_7b:naive_factor_avg",
    "rega_qwen25_7b:ablation1_raw_mse",
    "rega_qwen25_7b:ablation2_m2_mse",
    "rega_qwen25_7b:ablation3_single_scale",
)

STAGE2_REGIME_B_UNSEEN_8B_ARMS: tuple[str, ...] = (
    "anchor:qwen3_8b_origin",
    "regb_qwen3_8b:hyper_tangent_bf16",
    "regb_qwen3_8b:hyper_tangent_int8_qlora",
    "anchor:llama31_8b_origin",
    "regb_llama31_8b:hyper_tangent_bf16",
)

STAGE2_WAVE3_NAMED_ARM_ROSTER: tuple[str, ...] = (
    *STAGE2_REGIME_A_QWEN25_7B_ARMS,
    *STAGE2_REGIME_B_UNSEEN_8B_ARMS,
)

STAGE2_GATE_2A_DECISION_ARMS: tuple[str, ...] = (
    "anchor:qwen25_7b_origin",
    "rega_qwen25_7b:task_arithmetic",
    "rega_qwen25_7b:hyper_tangent_bf16",
    "anchor:qwen3_8b_origin",
    "regb_qwen3_8b:hyper_tangent_bf16",
    "regb_qwen3_8b:hyper_tangent_int8_qlora",
)

STAGE2_GATE_2B_REMAINING_ARMS: tuple[str, ...] = tuple(
    arm
    for arm in STAGE2_WAVE3_NAMED_ARM_ROSTER
    if arm not in STAGE2_GATE_2A_DECISION_ARMS
)

STAGE2_WAVE3_PAIRED_REFERENCE_BY_ARM: dict[str, tuple[str, ...]] = {
    "anchor:llama31_8b_origin": (),
    "anchor:qwen25_7b_coder": ("anchor:qwen25_7b_origin",),
    "anchor:qwen25_7b_instruct": ("anchor:qwen25_7b_origin",),
    "anchor:qwen25_7b_math": ("anchor:qwen25_7b_origin",),
    "anchor:qwen25_7b_origin": (),
    "anchor:qwen3_8b_origin": (),
    "rega_qwen25_7b:ablation1_raw_mse": (
        "anchor:qwen25_7b_origin",
        "rega_qwen25_7b:hyper_tangent_bf16",
    ),
    "rega_qwen25_7b:ablation2_m2_mse": (
        "anchor:qwen25_7b_origin",
        "rega_qwen25_7b:hyper_tangent_bf16",
    ),
    "rega_qwen25_7b:ablation3_single_scale": (
        "anchor:qwen25_7b_origin",
        "rega_qwen25_7b:hyper_tangent_bf16",
    ),
    "rega_qwen25_7b:dare_ties": (
        "anchor:qwen25_7b_origin",
        "rega_qwen25_7b:task_arithmetic",
    ),
    "rega_qwen25_7b:hyper_tangent_bf16": (
        "anchor:qwen25_7b_origin",
        "rega_qwen25_7b:task_arithmetic",
    ),
    "rega_qwen25_7b:hyper_tangent_int8_fixed_merged": (
        "anchor:qwen25_7b_origin",
        "rega_qwen25_7b:hyper_tangent_bf16",
    ),
    "rega_qwen25_7b:hyper_tangent_int8_qlora": (
        "anchor:qwen25_7b_origin",
        "rega_qwen25_7b:hyper_tangent_bf16",
    ),
    "rega_qwen25_7b:hyper_tangent_int8_recalibrated": (
        "anchor:qwen25_7b_origin",
        "rega_qwen25_7b:hyper_tangent_bf16",
    ),
    "rega_qwen25_7b:naive_factor_avg": (
        "anchor:qwen25_7b_origin",
        "rega_qwen25_7b:task_arithmetic",
    ),
    "rega_qwen25_7b:task_arithmetic": ("anchor:qwen25_7b_origin",),
    "rega_qwen25_7b:ties_merging": (
        "anchor:qwen25_7b_origin",
        "rega_qwen25_7b:task_arithmetic",
    ),
    "regb_llama31_8b:hyper_tangent_bf16": ("anchor:llama31_8b_origin",),
    "regb_qwen3_8b:hyper_tangent_bf16": ("anchor:qwen3_8b_origin",),
    "regb_qwen3_8b:hyper_tangent_int8_qlora": ("regb_qwen3_8b:hyper_tangent_bf16",),
}

VALID_STAGE2_GATE_IDS: frozenset[str] = frozenset(
    {
        "full_20_arm_single_look",
        "gate_2a_decision_6",
        "gate_2b_remaining_14",
    }
)


def compute_roster_contract_sha256(
    paired_reference_by_arm: Mapping[str, Sequence[str]] | None = None,
) -> str:
    """Compute canonical 64-hex SHA-256 over the Stage-2 20-arm & 2-gate roster."""
    eff_paired = (
        {str(k): [str(x) for x in v] for k, v in paired_reference_by_arm.items()}
        if paired_reference_by_arm is not None
        else {k: list(v) for k, v in STAGE2_WAVE3_PAIRED_REFERENCE_BY_ARM.items()}
    )
    doc = {
        "gate_2a_decision_arms": list(STAGE2_GATE_2A_DECISION_ARMS),
        "gate_2b_remaining_arms": list(STAGE2_GATE_2B_REMAINING_ARMS),
        "named_20_arm_roster": list(STAGE2_WAVE3_NAMED_ARM_ROSTER),
        "paired_reference_by_arm": dict(sorted(eff_paired.items())),
    }
    raw = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


STAGE2_ROSTER_CONTRACT_SHA256 = compute_roster_contract_sha256()

EXPECTED_GATE_2A_PAIR_COUNT = 5
EXPECTED_FULL_20_PAIR_COUNT = 27
EXPECTED_CI_BOUNDS_LEN = 2

STAGE2_GATE_2A_EXPECTED_PAIRED_COMPARISONS: tuple[tuple[str, str], ...] = tuple(
    (arm_id, ref_id)
    for arm_id in sorted(STAGE2_GATE_2A_DECISION_ARMS)
    for ref_id in STAGE2_WAVE3_PAIRED_REFERENCE_BY_ARM[arm_id]
)
STAGE2_FULL_20_EXPECTED_PAIRED_COMPARISONS: tuple[tuple[str, str], ...] = tuple(
    (arm_id, ref_id)
    for arm_id in sorted(STAGE2_WAVE3_NAMED_ARM_ROSTER)
    for ref_id in STAGE2_WAVE3_PAIRED_REFERENCE_BY_ARM[arm_id]
)


def _normalize_paired_reference_map(
    paired_reference_by_arm: Mapping[str, Sequence[str]],
) -> dict[str, tuple[str, ...]]:
    """Normalize a caller-supplied paired reference mapping fail-closed."""
    if not isinstance(paired_reference_by_arm, Mapping):
        raise Stage2ContractViolationError(
            "paired_reference_by_arm must be a Mapping!"
        )
    normalized: dict[str, tuple[str, ...]] = {}
    for arm_key, refs in paired_reference_by_arm.items():
        if not isinstance(arm_key, str) or not _is_non_string_sequence(refs):
            raise Stage2ContractViolationError(
                f"Invalid paired_reference_by_arm entry for {arm_key!r}!"
            )
        normalized[arm_key] = tuple(str(r) for r in refs)
    return normalized


def _validate_canonical_or_fixture_paired_references(
    paired_reference_by_arm: Mapping[str, Sequence[str]] | None,
    *,
    is_fixture: bool,
) -> dict[str, tuple[str, ...]]:
    """Require exact canonical paired-reference map on non-fixtures."""
    canonical = {
        k: tuple(v) for k, v in STAGE2_WAVE3_PAIRED_REFERENCE_BY_ARM.items()
    }
    if paired_reference_by_arm is None:
        return canonical
    normalized = _normalize_paired_reference_map(paired_reference_by_arm)
    if not is_fixture and (
        normalized != canonical
        or compute_roster_contract_sha256(normalized)
        != STAGE2_ROSTER_CONTRACT_SHA256
    ):
        raise Stage2ContractViolationError(
            "Non-fixture Stage-2 contract MUST use canonical "
            "STAGE2_WAVE3_PAIRED_REFERENCE_BY_ARM "
            f"(roster_contract_sha256={STAGE2_ROSTER_CONTRACT_SHA256})!"
        )
    return normalized


def _assert_finite_number(value: Any, *, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise Stage2ContractViolationError(
            f"Expected finite numeric value for {context}, got {value!r}!"
        )
    num = float(value)
    if not math.isfinite(num):
        raise Stage2ContractViolationError(
            f"Expected finite numeric value for {context}, got {value!r}!"
        )
    return num


def _assert_finite_ci_pair(ci_val: Any, *, context: str) -> None:
    if (
        not _is_non_string_sequence(ci_val)
        or len(ci_val) != EXPECTED_CI_BOUNDS_LEN
    ):
        raise Stage2ContractViolationError(
            f"Expected 2-element 95% CI for {context}, got {ci_val!r}!"
        )
    low = _assert_finite_number(ci_val[0], context=f"{context}.ci95_low")
    high = _assert_finite_number(ci_val[1], context=f"{context}.ci95_high")
    if low > high:
        raise Stage2ContractViolationError(
            f"Inverted 95% CI bounds for {context}: [{low}, {high}]!"
        )


def _validate_single_paired_delta_entry(
    delta_rec: Any,
    *,
    context: str,
) -> None:
    if not isinstance(delta_rec, Mapping):
        raise Stage2ContractViolationError(
            f"Missing paired delta record for {context}!"
        )
    _assert_finite_number(
        delta_rec.get("composite_delta_point"),
        context=f"{context}.composite_delta_point",
    )
    _assert_finite_ci_pair(
        delta_rec.get("composite_delta_95ci"),
        context=f"{context}.composite_delta_95ci",
    )
    pillar_deltas = delta_rec.get("pillar_deltas")
    if not isinstance(pillar_deltas, Mapping) or set(pillar_deltas.keys()) != set(
        AA_MIRROR_PILLARS
    ):
        raise Stage2ContractViolationError(
            f"Incomplete pillar_deltas for {context}!"
        )
    for pillar in AA_MIRROR_PILLARS:
        p_rec = pillar_deltas[pillar]
        if not isinstance(p_rec, Mapping):
            raise Stage2ContractViolationError(
                f"Invalid pillar delta mapping for {context}.{pillar}!"
            )
        _assert_finite_number(
            p_rec.get("delta_point"), context=f"{context}.{pillar}.delta_point"
        )
        _assert_finite_ci_pair(
            p_rec.get("delta_95ci"), context=f"{context}.{pillar}.delta_95ci"
        )


def _verify_canonical_paired_delta_completeness(
    arms_scores: Mapping[str, Mapping[str, Any]],
    *,
    gate_phase: str,
) -> None:
    """Verify exact 5 (Gate 2A) or 27 (Gate 2B) canonical paired deltas exist."""
    if gate_phase == "gate_2a":
        expected_arms = set(STAGE2_GATE_2A_DECISION_ARMS)
        expected_pairs = STAGE2_GATE_2A_EXPECTED_PAIRED_COMPARISONS
        expected_count = EXPECTED_GATE_2A_PAIR_COUNT
    else:
        expected_arms = set(STAGE2_WAVE3_NAMED_ARM_ROSTER)
        expected_pairs = STAGE2_FULL_20_EXPECTED_PAIRED_COMPARISONS
        expected_count = EXPECTED_FULL_20_PAIR_COUNT
    if len(expected_pairs) != expected_count or set(arms_scores.keys()) != (
        expected_arms
    ):
        raise Stage2ContractViolationError(
            f"Canonical paired-delta roster mismatch for {gate_phase}!"
        )
    expected_by_arm: dict[str, set[str]] = {arm: set() for arm in expected_arms}
    for arm_id, ref_id in expected_pairs:
        expected_by_arm[arm_id].add(ref_id)
    verified_pairs = 0
    for arm_id in sorted(expected_arms):
        rec = arms_scores[arm_id]
        p_items = rec.get("paired_item_scores")
        if (
            rec.get("item_count") != STAGE2_TOTAL_EVAL_ITEMS
            or not _is_non_string_sequence(p_items)
            or len(p_items) != STAGE2_TOTAL_EVAL_ITEMS
        ):
            raise Stage2ContractViolationError(
                f"Arm '{arm_id}' missing {STAGE2_TOTAL_EVAL_ITEMS} paired items!"
            )
        p_deltas = rec.get("paired_deltas_vs_references")
        if not isinstance(p_deltas, Mapping) or set(p_deltas.keys()) != (
            expected_by_arm[arm_id]
        ):
            raise Stage2ContractViolationError(
                f"Incomplete paired_deltas_vs_references for '{arm_id}'!"
            )
        for ref_id in sorted(expected_by_arm[arm_id]):
            _validate_single_paired_delta_entry(
                p_deltas[ref_id], context=f"{gate_phase}:{arm_id}_vs_{ref_id}"
            )
            verified_pairs += 1
    if verified_pairs != expected_count:
        raise Stage2ContractViolationError(
            f"Expected {expected_count} paired deltas for {gate_phase}, "
            f"verified {verified_pairs}!"
        )


@dataclass(frozen=True, slots=True)
class PromptOnlyEvalRequest(Mapping[str, Any]):
    """Immutable whitelisted generation request (`0` gold/test/constraint fields!)."""

    item_id: str
    sub_benchmark: str
    prompt: str
    prompt_sha256: str
    public_prompt_sha256: str
    input_ids: tuple[int, ...]
    tokenizer_sha256: str
    rendered_input_ids_sha256: str
    max_new_tokens: int

    def __getitem__(self, key: str) -> Any:
        if key not in PROMPT_ONLY_WHITELIST_KEYS:
            raise KeyError(key)
        return getattr(self, key)

    def __iter__(self) -> Iterator[str]:
        return iter(PROMPT_ONLY_WHITELIST_KEYS)

    def __len__(self) -> int:
        return len(PROMPT_ONLY_WHITELIST_KEYS)


def assert_strict_hex64(digest: str, *, field_name: str) -> str:
    """Enforce strict 64-character lowercase SHA-256 hex digest (`^[0-9a-f]{64}$`)."""
    if not isinstance(digest, str) or not HEX64_RE.fullmatch(digest):
        raise Stage2ContractViolationError(
            f"Invalid 64-hex SHA-256 for '{field_name}': {digest!r}"
        )
    return digest


def compute_prompt_sha256(prompt: str) -> str:
    """Compute canonical UTF-8 SHA-256 digest of a single prompt string."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def _is_coding_sub_benchmark(sub_benchmark: str) -> bool:
    return sub_benchmark in CODING_SUB_BENCHMARK_IDS or sub_benchmark.startswith(
        CODING_SUB_BENCHMARK_PREFIXES
    )


def _verify_frozen_cap_and_prompt(
    row: Mapping[str, Any],
    iid: str,
) -> tuple[int, str, str]:
    """Verify `max_new_tokens` (`declared_cap` alias parity) & recomputed prompt SHA."""
    if "max_new_tokens" not in row:
        raise Stage2ContractViolationError(f"Row '{iid}' missing max_new_tokens!")
    raw_max_toks = row["max_new_tokens"]
    if (
        isinstance(raw_max_toks, bool)
        or not isinstance(raw_max_toks, int)
        or raw_max_toks <= 0
        or raw_max_toks > STAGE2_EVAL_MAX_NEW_TOKENS_CAP
    ):
        raise Stage2ContractViolationError(
            f"Row '{iid}' invalid max_new_tokens={raw_max_toks!r}"
        )
    if "declared_cap" in row:
        raw_dec = row["declared_cap"]
        if (
            isinstance(raw_dec, bool)
            or not isinstance(raw_dec, int)
            or raw_dec != raw_max_toks
        ):
            raise Stage2ContractViolationError(
                f"Row '{iid}' declared_cap alias ({raw_dec!r}) != "
                f"max_new_tokens ({raw_max_toks})!"
            )

    prompt = row.get("prompt")
    if not isinstance(prompt, str) or not prompt:
        raise Stage2ContractViolationError(f"Row '{iid}' missing non-empty prompt!")
    recomputed_sha = compute_prompt_sha256(prompt)
    if "prompt_sha256" in row:
        given_sha = assert_strict_hex64(
            str(row["prompt_sha256"]), field_name=f"frozen:{iid}:prompt_sha256"
        )
        if given_sha != recomputed_sha:
            raise Stage2ContractViolationError(
                f"Spoofed/mismatched frozen prompt_sha256 on '{iid}': "
                f"{given_sha} != recomputed {recomputed_sha}"
            )
    return raw_max_toks, prompt, recomputed_sha


STAGE1_CHAT_TEMPLATE_RENDERING_POLICY = (
    "stage1_2d420a4_raw_base_or_chat_template_user_gen_prompt_nothink_v1"
)
MIN_MMLU_PRO_RENDERED_CHOICES = 4
MAX_MMLU_PRO_RENDERED_CHOICES = 10
GPQA_DIAMOND_RENDERED_CHOICES = 4
MIN_ARC_RENDERED_CHOICES = 3
MAX_ARC_RENDERED_CHOICES = 5
_RENDERED_PAREN_CHOICE_RE = re.compile(r"^\s*\(([A-Z])\)\s+\S")
_RENDERED_DOT_CHOICE_RE = re.compile(r"^\s*([A-Z])[.)]\s+\S")
_CANONICAL_PILLAR_BY_SUBBENCHMARK: dict[str, str] = {
    sb: pillar
    for pillar, subs in AA_MIRROR_SUBBENCHMARKS_BY_PILLAR.items()
    for sb in subs
}


def render_stage1_compatible_prompt(
    raw_prompt: str,
    tokenizer: Any = None,
) -> tuple[str, str]:
    """Render prompt under Stage-1 (`2d420a4` L5749-5770) base vs chat policy."""
    if tokenizer is not None and getattr(tokenizer, "chat_template", None):
        try:
            rendered = str(
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": raw_prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
        except TypeError:
            rendered = str(
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": raw_prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        return rendered, f"{STAGE1_CHAT_TEMPLATE_RENDERING_POLICY}:instruct_chat"
    return raw_prompt, f"{STAGE1_CHAT_TEMPLATE_RENDERING_POLICY}:raw_base"


def _parse_rendered_choice_markers_from_prompt(prompt: str) -> tuple[str, ...]:
    """Extract ordered rendered `(A) ...` or `A. ...` option markers from `prompt`."""
    lines = prompt.rstrip().splitlines()
    if lines and lines[-1].strip().lower() == "answer:":
        lines.pop()
    markers: list[str] = []
    for line in reversed(lines):
        hit = _RENDERED_PAREN_CHOICE_RE.match(line) or (
            _RENDERED_DOT_CHOICE_RE.match(line)
        )
        if not hit:
            break
        markers.append(hit.group(1))
    return tuple(reversed(markers))


def _verify_benchmark_allowed_choice_count(
    raw_sub_bench: str,
    canon_sub_bench: str,
    choice_count: int,
    iid: str,
) -> None:
    """Enforce benchmark-specific allowed option counts (`MMLU-Pro`, `GPQA`, `ARC`)."""
    if raw_sub_bench.lower().startswith("gpqa"):
        if choice_count != GPQA_DIAMOND_RENDERED_CHOICES:
            raise Stage2ContractViolationError(
                f"GPQA-Diamond row '{iid}' requires {GPQA_DIAMOND_RENDERED_CHOICES} "
                f"rendered choices, got {choice_count}!"
            )
        return
    if canon_sub_bench == "ARC-Challenge-64":
        if not (
            MIN_ARC_RENDERED_CHOICES <= choice_count <= MAX_ARC_RENDERED_CHOICES
        ):
            raise Stage2ContractViolationError(
                f"ARC-Challenge-64 row '{iid}' requires "
                f"{MIN_ARC_RENDERED_CHOICES}..{MAX_ARC_RENDERED_CHOICES} rendered "
                f"choices, got {choice_count}!"
            )
        return
    if not (
        MIN_MMLU_PRO_RENDERED_CHOICES
        <= choice_count
        <= MAX_MMLU_PRO_RENDERED_CHOICES
    ):
        raise Stage2ContractViolationError(
            f"MMLU-Pro-64 row '{iid}' requires "
            f"{MIN_MMLU_PRO_RENDERED_CHOICES}..{MAX_MMLU_PRO_RENDERED_CHOICES} "
            f"rendered choices, got {choice_count}!"
        )


def _verify_row_options_and_choice_fields(
    row: Mapping[str, Any],
    expected_domain: tuple[str, ...],
    iid: str,
) -> None:
    """Fail closed on mismatch across `options`/`choices`/`num_choices`/domain."""
    exp_len = len(expected_domain)
    if "options" in row and row["options"] is not None:
        raw_opts = row["options"]
        if not _is_non_string_sequence(raw_opts) or len(raw_opts) != exp_len:
            raise Stage2ContractViolationError(
                f"Option layout mismatch on '{iid}': len(options) != "
                f"rendered choice count {exp_len}!"
            )
    if "choices" in row and row["choices"] is not None:
        raw_ch = row["choices"]
        ch_seq = (
            raw_ch.get("text")
            if isinstance(raw_ch, Mapping)
            else raw_ch
        )
        if not _is_non_string_sequence(ch_seq) or len(ch_seq) != exp_len:
            raise Stage2ContractViolationError(
                f"Option layout mismatch on '{iid}': len(choices) != "
                f"rendered choice count {exp_len}!"
            )
    if "num_choices" in row and row["num_choices"] is not None:
        raw_nc = row["num_choices"]
        if isinstance(raw_nc, bool) or not isinstance(raw_nc, int) or raw_nc != exp_len:
            raise Stage2ContractViolationError(
                f"Option layout mismatch on '{iid}': num_choices={raw_nc!r} != "
                f"rendered choice count {exp_len}!"
            )
    if "option_domain" in row and row["option_domain"] is not None:
        raw_dom = row["option_domain"]
        if not _is_non_string_sequence(raw_dom) or tuple(
            str(x) for x in raw_dom
        ) != expected_domain:
            raise Stage2ContractViolationError(
                f"Option layout mismatch on '{iid}': option_domain={raw_dom!r} != "
                f"rendered domain {expected_domain!r}!"
            )


def resolve_and_verify_canonical_option_layout(
    row: Mapping[str, Any],
    *,
    iid: str,
    raw_sub_bench: str,
    canon_sub_bench: str,
    prompt: str,
) -> tuple[tuple[str, ...], int]:
    """Resolve `(option_domain, num_choices)` from public fields (`0` gold reads!)."""
    is_mc = canon_sub_bench in {
        "MMLU-Pro-64",
        "ARC-Challenge-64",
    } or raw_sub_bench.lower().startswith("gpqa")
    if not is_mc:
        raw_dom = row.get("option_domain")
        raw_nc = row.get("num_choices")
        if (raw_dom is not None and len(raw_dom) != 0) or (
            raw_nc is not None
            and (isinstance(raw_nc, bool) or not isinstance(raw_nc, int) or raw_nc != 0)
        ):
            raise Stage2ContractViolationError(
                f"Non-multiple-choice row '{iid}' ({canon_sub_bench}) cannot carry "
                f"option_domain={raw_dom!r} / num_choices={raw_nc!r}!"
            )
        return (), 0

    rendered_markers = _parse_rendered_choice_markers_from_prompt(prompt)
    if not rendered_markers:
        raise Stage2ContractViolationError(
            f"Multiple-choice row '{iid}' ({raw_sub_bench}) missing rendered "
            "choice markers (A), (B), ... in prompt!"
        )
    expected_domain = tuple(
        chr(ord("A") + i) for i in range(len(rendered_markers))
    )
    if rendered_markers != expected_domain:
        raise Stage2ContractViolationError(
            f"Non-contiguous or out-of-order rendered choice markers on '{iid}': "
            f"{rendered_markers!r} != {expected_domain!r}!"
        )
    _verify_benchmark_allowed_choice_count(
        raw_sub_bench, canon_sub_bench, len(expected_domain), iid
    )
    _verify_row_options_and_choice_fields(row, expected_domain, iid)
    return expected_domain, len(expected_domain)


def _count_ast_assertions_in_script(test_script: str, *, context: str) -> int:
    """Parse `test_script` AST and return count of `ast.Assert` nodes."""
    if not test_script or not test_script.strip():
        return 0
    try:
        tree = ast.parse(test_script)
    except SyntaxError as exc:
        raise Stage2ContractViolationError(
            f"Syntax error in coding test harness ({context}): {exc}"
        ) from exc
    return sum(1 for node in ast.walk(tree) if isinstance(node, ast.Assert))


def _validate_coding_io_cases_list(
    raw_cases: Any,
    *,
    context: str,
) -> dict[str, Any]:
    """Validate non-empty `stdin`/`stdout` I/O test cases fail-closed."""
    if not _is_non_string_sequence(raw_cases) or len(raw_cases) == 0:
        raise Stage2ContractViolationError(
            f"Empty or malformed I/O test cases on '{context}'!"
        )
    valid_cases: list[dict[str, str]] = []
    allowed_keys = {"input", "output"}
    for idx, case in enumerate(raw_cases):
        if not isinstance(case, Mapping) or "output" not in case:
            raise Stage2ContractViolationError(
                f"Malformed I/O case[{idx}] on '{context}' (missing 'output')!"
            )
        extra_keys = set(case.keys()) - allowed_keys
        if extra_keys:
            raise Stage2ContractViolationError(
                f"Unknown keys {sorted(extra_keys)} in I/O case[{idx}] on '{context}'!"
            )
        inp_val = case.get("input", "")
        out_val = case["output"]
        if not isinstance(inp_val, str) or not isinstance(out_val, str):
            raise Stage2ContractViolationError(
                f"Non-string stdin/stdout in I/O case[{idx}] on '{context}'!"
            )
        if not out_val.strip():
            raise Stage2ContractViolationError(
                f"Empty expected stdout in I/O case[{idx}] on '{context}'!"
            )
        valid_cases.append({"input": inp_val, "output": out_val})
    return {
        "cases": valid_cases,
        "harness_mode": "stdin_stdout_cases",
        "real_test_count": len(valid_cases),
    }


def _validate_coding_test_code_str(
    test_code: Any,
    *,
    context: str,
) -> dict[str, Any]:
    """Validate Stage-1 `test_code` (`check(...)` or `assert ...`) fail-closed."""
    if not isinstance(test_code, str) or not test_code.strip():
        raise Stage2ContractViolationError(
            f"Empty or non-string coding test_code on '{context}'!"
        )
    assert_cnt = _count_ast_assertions_in_script(test_code, context=context)
    if assert_cnt < 1:
        raise Stage2ContractViolationError(
            f"Empty coding test_code on '{context}': 0 executable assertions!"
        )
    if "def check(" in test_code and "check(" not in test_code.split(
        "def check(", maxsplit=1
    )[1]:
        raise Stage2ContractViolationError(
            f"Invalid coding test_code on '{context}': def check(...) without call!"
        )
    return {
        "harness_mode": "test_code",
        "real_test_count": assert_cnt,
        "test_code": test_code,
    }


def _validate_coding_assertions_list(
    raw_assertions: Any,
    *,
    setup_code: str = "",
    context: str,
) -> dict[str, Any]:
    """Validate non-empty `assertions` statement list fail-closed."""
    if not _is_non_string_sequence(raw_assertions) or len(raw_assertions) == 0:
        raise Stage2ContractViolationError(
            f"Empty or non-list coding assertions on '{context}'!"
        )
    clean_stmts: list[str] = []
    for idx, stmt in enumerate(raw_assertions):
        if not isinstance(stmt, str) or not stmt.strip():
            raise Stage2ContractViolationError(
                f"Non-string or blank assertion[{idx}] on '{context}'!"
            )
        clean_stmts.append(stmt)
    joined = (
        f"{setup_code}\n" + "\n".join(clean_stmts)
        if setup_code.strip()
        else "\n".join(clean_stmts)
    )
    validated = _validate_coding_test_code_str(joined, context=context)
    return {
        "assertions": clean_stmts,
        "harness_mode": "assertions",
        "real_test_count": validated["real_test_count"],
        "setup_code": setup_code,
    }


def _revalidate_canonical_coding_payload_dict(
    raw_tests: Mapping[str, Any],
    *,
    context: str,
) -> dict[str, Any] | None:
    """Re-validate an already-canonicalized coding payload dict if present."""
    if "harness_mode" not in raw_tests:
        return None
    mode = raw_tests.get("harness_mode")
    keys = set(raw_tests.keys())
    if mode == "stdin_stdout_cases" and keys == {
        "cases",
        "harness_mode",
        "real_test_count",
    }:
        return _validate_coding_io_cases_list(raw_tests["cases"], context=context)
    if mode == "test_code" and keys == {
        "harness_mode",
        "real_test_count",
        "test_code",
    }:
        return _validate_coding_test_code_str(raw_tests["test_code"], context=context)
    if mode == "assertions" and keys == {
        "assertions",
        "harness_mode",
        "real_test_count",
        "setup_code",
    }:
        return _validate_coding_assertions_list(
            raw_tests["assertions"],
            setup_code=str(raw_tests.get("setup_code", "")),
            context=context,
        )
    raise Stage2ContractViolationError(
        f"Malformed canonical coding payload on '{context}': "
        f"mode={mode!r}, keys={sorted(keys)}"
    )


def parse_and_validate_canonical_coding_test_payload(
    raw_tests: Any,
    *,
    sub_benchmark: str = "",
    item_id: str = "",
) -> dict[str, Any]:
    """Parse `test_code`, `assertions`, or `stdin_stdout_cases` fail-closed."""
    ctx = f"{sub_benchmark}:{item_id}" if item_id else (sub_benchmark or "coding")
    if isinstance(raw_tests, Mapping):
        revalidated = _revalidate_canonical_coding_payload_dict(
            raw_tests, context=ctx
        )
        if revalidated is not None:
            return revalidated
        keys = set(raw_tests.keys()) - {"sub_benchmark"}
        if keys in ({"io_cases"}, {"stdin_stdout_cases"}):
            case_key = "io_cases" if "io_cases" in raw_tests else "stdin_stdout_cases"
            return _validate_coding_io_cases_list(raw_tests[case_key], context=ctx)
        if keys in ({"test_code"}, {"test_code", "entry_point"}):
            return _validate_coding_test_code_str(raw_tests["test_code"], context=ctx)
        if keys in ({"assertions"}, {"assertions", "setup_code"}):
            return _validate_coding_assertions_list(
                raw_tests["assertions"],
                setup_code=str(raw_tests.get("setup_code", "")),
                context=ctx,
            )
        raise Stage2ContractViolationError(
            f"Unknown or empty coding_harness mapping schema on '{ctx}': "
            f"keys={sorted(raw_tests.keys())}"
        )
    if _is_non_string_sequence(raw_tests) and len(raw_tests) > 0:
        if isinstance(raw_tests[0], Mapping):
            return _validate_coding_io_cases_list(raw_tests, context=ctx)
        if isinstance(raw_tests[0], str):
            return _validate_coding_assertions_list(raw_tests, context=ctx)
    raise Stage2ContractViolationError(
        f"Empty or unsupported coding test payload on '{ctx}': "
        f"{type(raw_tests).__name__}"
    )


def _canonicalize_and_verify_frozen_eval_row(
    row: Mapping[str, Any],
    *,
    canonical_index: int = 0,
) -> dict[str, Any]:
    """Validate public canonical row fields (`0` `gold_target`/`test_code` reads!)."""
    if not isinstance(row, Mapping):
        raise Stage2ContractViolationError("Eval row must be a Mapping!")
    iid = str(row.get("item_id", "")).strip()
    if not iid:
        raise Stage2ContractViolationError("Eval row missing non-empty item_id!")

    has_sb = "sub_benchmark" in row
    has_bid = "benchmark_id" in row
    if not has_sb and not has_bid:
        raise Stage2ContractViolationError(f"Row '{iid}' missing sub_benchmark!")
    if has_sb and has_bid and str(row["sub_benchmark"]) != str(row["benchmark_id"]):
        raise Stage2ContractViolationError(
            f"Row '{iid}' sub_benchmark != benchmark_id: "
            f"{row['sub_benchmark']!r} != {row['benchmark_id']!r}"
        )
    raw_sub_bench = str(
        row["sub_benchmark"] if has_sb else row["benchmark_id"]
    ).strip()
    if not raw_sub_bench:
        raise Stage2ContractViolationError(f"Row '{iid}' has empty sub_benchmark!")
    canon_sub_bench = canonicalize_aa_mirror_subbenchmark_name(raw_sub_bench)

    raw_max_toks, prompt, recomputed_sha = _verify_frozen_cap_and_prompt(row, iid)
    option_domain, num_choices = resolve_and_verify_canonical_option_layout(
        row,
        iid=iid,
        raw_sub_bench=raw_sub_bench,
        canon_sub_bench=canon_sub_bench,
        prompt=prompt,
    )
    prefix_code = str(row.get("prefix_code", "") or "")
    if (
        canon_sub_bench == "HumanEval-OfficialCheck-64"
        and prefix_code
        and prefix_code not in prompt
    ):
        raise Stage2ContractViolationError(
            f"HumanEval row '{iid}' prefix_code is absent from prompt!"
        )
    raw_cfg = row["hf_config"] if "hf_config" in row else row.get("dataset_config")
    canon_pillar = _CANONICAL_PILLAR_BY_SUBBENCHMARK[canon_sub_bench]
    public_core = {
        "canonical_index": int(canonical_index),
        "structural_fixture_only": bool(row.get("structural_fixture_only", False)),
        "hf_config": _normalize_dataset_config_value(raw_cfg),
        "hf_dataset_id": str(row.get("hf_dataset_id", row.get("repo_id", ""))),
        "hf_split": str(row.get("hf_split", row.get("dataset_split", ""))),
        "item_id": iid,
        "max_new_tokens": raw_max_toks,
        "num_choices": num_choices,
        "option_domain": list(option_domain),
        "pillar": canon_pillar,
        "pinned_revision_sha": str(
            row.get("pinned_revision_sha", row.get("revision_sha", ""))
        ),
        "prefix_code": prefix_code,
        "prompt": prompt,
        "prompt_sha256": recomputed_sha,
        "raw_sub_benchmark": raw_sub_bench,
        "public_prompt_sha256": recomputed_sha,
        "stage1_prompt_and_tokenization_policy_id": str(
            row.get("stage1_prompt_and_tokenization_policy_id", "")
        ),
        "sub_benchmark": canon_sub_bench,
        "task_subset": str(row.get("task_subset", "")),
    }
    pub_bytes = json.dumps(public_core, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return {
        **public_core,
        "public_row_sha256": hashlib.sha256(pub_bytes).hexdigest(),
    }


def _resolve_row_gold_target_string(row: Mapping[str, Any]) -> str:
    """Resolve `gold_target` or Stage-1 (`ground_truth`/`correct_letter`/`target`)."""
    for gold_key in ("gold_target", "ground_truth", "correct_letter", "target"):
        if gold_key in row and row[gold_key] is not None:
            return str(row[gold_key])
    return ""


def canonicalize_stage2_eval_row(
    row: Mapping[str, Any],
    *,
    canonical_index: int = 0,
    include_sealed_grading_fields: bool = False,
) -> dict[str, Any]:
    """Serialize canonical row covering prompt-side & (when enabled) scorer inputs."""
    public_doc = _canonicalize_and_verify_frozen_eval_row(
        row, canonical_index=canonical_index
    )
    if not include_sealed_grading_fields:
        return public_doc

    iid = public_doc["item_id"]
    canon_sb = public_doc["sub_benchmark"]
    opt_dom = tuple(public_doc["option_domain"])
    num_ch = int(public_doc["num_choices"])
    gold_target = _resolve_row_gold_target_string(row)

    if _is_coding_sub_benchmark(canon_sb):
        raw_tests = (
            row["executable_tests"]
            if "executable_tests" in row
            else row.get("coding_harness")
        )
        test_payload = parse_and_validate_canonical_coding_test_payload(
            raw_tests, sub_benchmark=canon_sb, item_id=iid
        )
    elif canon_sb == "IFEval-64":
        ifeval_ids, ifeval_kw = _extract_ifeval_constraints_for_gold(row, iid)
        if not ifeval_ids or not is_ifeval_item_fully_supported(ifeval_ids):
            raise Stage2ContractViolationError(
                f"IFEval row '{iid}' missing or unsupported instruction_ids: "
                f"{ifeval_ids!r}"
            )
        test_payload = {
            "harness_mode": "ifeval_constraints",
            "ifeval_instruction_ids": ifeval_ids,
            "ifeval_kwargs": ifeval_kw,
        }
    else:
        if not gold_target.strip():
            raise Stage2ContractViolationError(
                f"Row '{iid}' ({canon_sb}) missing non-empty gold_target!"
            )
        if opt_dom and gold_target.strip().upper() not in opt_dom:
            raise Stage2ContractViolationError(
                f"Multiple-choice row '{iid}' gold_target={gold_target!r} not in "
                f"option_domain={opt_dom!r}!"
            )
        test_payload = {
            "harness_mode": (
                "multiple_choice_domain" if opt_dom else "exact_or_symbolic_match"
            ),
            "num_choices": num_ch,
            "option_domain": list(opt_dom),
        }

    sealed_core = {
        **public_doc,
        "gold_target": gold_target,
        "test_payload": test_payload,
    }
    sealed_bytes = json.dumps(
        sealed_core, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return {
        **sealed_core,
        "sealed_grader_row_sha256": hashlib.sha256(sealed_bytes).hexdigest(),
    }


def split_eval_panel_public_and_sealed_views(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split rows into pure public prompt dicts (`0` gold keys) & full sealed copies."""
    public_rows = [
        canonicalize_stage2_eval_row(
            row, canonical_index=idx, include_sealed_grading_fields=False
        )
        for idx, row in enumerate(rows)
    ]
    sealed_rows = [dict(row) for row in rows]
    return public_rows, sealed_rows


def _is_non_string_sequence(val: Any) -> bool:
    """Return True iff `val` is a `Sequence` and not `str` or `bytes`."""
    return (
        isinstance(val, Sequence)
        and not isinstance(val, str)
        and not isinstance(val, bytes)
    )


def encode_prompt_token_ids(prompt: str, tokenizer: Any) -> list[int]:
    """Encode `prompt` using an actual tokenizer or encode callable (no heuristics!)."""
    if tokenizer is None:
        raise Stage2ContractViolationError(
            "A real tokenizer or encode callable is required for prompt token checks!"
        )
    rendered, _ = render_stage1_compatible_prompt(prompt, tokenizer)
    if callable(tokenizer):
        try:
            raw_out = tokenizer(
                rendered, truncation=True, max_length=STAGE2_EVAL_PROMPT_TOKEN_BUDGET
            )
        except TypeError:
            raw_out = tokenizer(rendered)
        if isinstance(raw_out, Mapping):
            raw_out = raw_out["input_ids"]
    elif callable(getattr(tokenizer, "encode", None)):
        raw_out = tokenizer.encode(rendered)
    else:
        raise Stage2ContractViolationError("Expected a tokenizer with encode()")

    if isinstance(raw_out, torch.Tensor):
        raw_out = raw_out.reshape(-1).tolist()
    if not _is_non_string_sequence(raw_out):
        raise Stage2ContractViolationError(
            f"Tokenizer encode must return sequence of int token IDs, got "
            f"{type(raw_out).__name__}"
        )
    tok_ids: list[int] = []
    for elem in raw_out:
        if isinstance(elem, bool) or not isinstance(elem, int):
            raise Stage2ContractViolationError(
                f"Non-integer token ID {elem!r} returned by tokenizer!"
            )
        tok_ids.append(elem)
    if getattr(tokenizer, "truncation_side", "right") == "left":
        return tok_ids[-STAGE2_EVAL_PROMPT_TOKEN_BUDGET:]
    return tok_ids[:STAGE2_EVAL_PROMPT_TOKEN_BUDGET]


def _canonical_bytes(doc: Any) -> bytes:
    return json.dumps(
        doc, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def _tokenizer_digest(tokenizer: Any) -> str:
    backend = getattr(tokenizer, "backend_tokenizer", None)
    spec = {
        "class": type(tokenizer).__qualname__,
        "name": getattr(tokenizer, "name_or_path", ""),
        "template": getattr(tokenizer, "chat_template", None),
        "special_tokens": getattr(tokenizer, "special_tokens_map", {}),
        "truncation_side": getattr(tokenizer, "truncation_side", "right"),
        "backend": json.loads(backend.to_str()) if backend is not None else None,
    }
    if spec["backend"]:
        # Dynamic batch padding and truncation are not tokenizer identity.
        spec["backend"].pop("padding", None)
        spec["backend"].pop("truncation", None)
    elif hasattr(tokenizer, "get_vocab"):
        spec["vocab"] = tokenizer.get_vocab()
    return hashlib.sha256(_canonical_bytes(spec)).hexdigest()


def verify_eval_bank_tokenizer_prompt_lengths(
    rows: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    max_prompt_tokens: int = STAGE2_EVAL_PROMPT_TOKEN_BUDGET,
) -> dict[str, Any]:
    """Account for the same rendered, truncated IDs supplied to generation."""
    if max_prompt_tokens <= 0:
        raise Stage2ContractViolationError("max_prompt_tokens must be positive!")
    if not rows:
        raise Stage2ContractViolationError("rows must be non-empty!")
    max_observed = 0
    inputs: list[tuple[int, ...]] = []
    public_rows = [_canonicalize_and_verify_frozen_eval_row(row) for row in rows]
    for meta in public_rows:
        tok_ids = encode_prompt_token_ids(meta["prompt"], tokenizer)
        inputs.append(tuple(tok_ids))
        n_toks = len(tok_ids)
        if n_toks <= 0 or n_toks > max_prompt_tokens:
            raise Stage2ContractViolationError(
                f"Prompt token length breach on '{meta['item_id']}': "
                f"len(encode(prompt))={n_toks} not in [1, {max_prompt_tokens}]!"
            )
        max_observed = max(max_observed, n_toks)
    return {
        "input_ids": inputs,
        "public_rows": public_rows,
        "tokenizer_sha256": _tokenizer_digest(tokenizer),
        "max_observed_prompt_tokens": max_observed,
        "max_prompt_tokens_budget": max_prompt_tokens,
        "rows_checked": len(rows),
    }


def compute_role_bank_sha256(
    rows: Sequence[Mapping[str, Any]],
    *,
    role_name: str,
) -> str:
    """Compute strict 64-hex SHA-256 over a non-empty probe/split bank."""
    if not rows:
        raise Stage2ContractViolationError(
            f"Role bank '{role_name}' must be non-empty!"
        )
    canonical = sorted(
        (
            {
                "item_id": str(r["item_id"]),
                "prompt": str(r["prompt"]),
            }
            for r in rows
        ),
        key=lambda x: x["item_id"],
    )
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(payload).hexdigest()


IFEVAL_VARIANT_COUNT = 4
IFEVAL_VARIANT_JSON_NO_COMMA = 1
IFEVAL_VARIANT_LOWER_KEYWORDS = 2
IFEVAL_VARIANT_QUOTED = 3


def _build_skeleton_ifeval_constraints(
    idx: int,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Build deterministic multi-constraint IFEval rules (0 shortcut passes!)."""
    variant = idx % IFEVAL_VARIANT_COUNT
    if variant == 0:
        return (
            ["punctuation:no_comma", "length_constraints:number_words"],
            [{}, {"num_words": 12 + (idx % 6), "relation": "at least"}],
        )
    if variant == IFEVAL_VARIANT_JSON_NO_COMMA:
        return (
            ["punctuation:no_comma", "detectable_format:json_format"],
            [{}, {}],
        )
    if variant == IFEVAL_VARIANT_LOWER_KEYWORDS:
        return (
            [
                "punctuation:no_comma",
                "change_case:english_lowercase",
                "keywords:existence",
            ],
            [{}, {}, {"keywords": ["alpha", "omega"]}],
        )
    return (
        ["punctuation:no_comma", "startend:quotation"],
        [{}, {}],
    )


def _build_skeleton_mc_fields(
    bid: str,
    idx: int,
    n_choices: int,
    verb: str,
) -> tuple[str, str, dict[str, Any]]:
    """Build deterministic `(prompt, gold_target, extra_fields)` for MC skeleton row."""
    dom = [chr(ord("A") + i) for i in range(n_choices)]
    opts = [f"opt_{i}" for i in range(n_choices)]
    opt_lines = "\n".join(f"({dom[i]}) {opts[i]}" for i in range(n_choices))
    prompt = f"[{bid} #{idx:03d}] {verb}:\n{opt_lines}\nAnswer:"
    return (
        prompt,
        dom[idx % n_choices],
        {"num_choices": n_choices, "option_domain": dom, "options": opts},
    )


def _build_skeleton_row_for_bench(
    bench: Stage2EvalBenchmarkSpec,
    idx: int,
    policy_id: str,
) -> dict[str, Any]:
    """Build 1 deterministic skeleton row with real tests, constraints, & gold."""
    bid = bench.benchmark_id
    prompt = f"[{bid} #{idx:03d}] Solve item {idx}."
    exec_tests: Any = []
    ifeval_ids: list[str] = []
    ifeval_kw: list[dict[str, Any]] = []
    gold_target = ""
    item_id = f"{bid}::{idx:03d}"
    hf_cfg_val: str | list[str] | None = (
        list(bench.hf_config)
        if isinstance(bench.hf_config, tuple)
        else bench.hf_config
    )
    extra_fields: dict[str, Any] = {}

    if bid == "LiveCodeBench-PublicIO-64":
        exec_tests = [
            {"input": "1\n", "output": f"{idx + 1}\n"},
            {"input": "2\n", "output": f"{idx + 2}\n"},
        ]
    elif bid == "HumanEval-OfficialCheck-64":
        prefix_code = f"def solve_{idx:03d}(x):\n"
        prompt = (
            f"[{bid} #{idx:03d}] Complete the following Python function:\n"
            f"```python\n{prefix_code}"
        )
        extra_fields["prefix_code"] = prefix_code
        exec_tests = {
            "sub_benchmark": bid,
            "test_code": (
                f"assert solve_{idx:03d}(1) == {idx + 1}\n"
                f"assert solve_{idx:03d}(2) == {idx + 2}\n"
            ),
        }
    elif _is_coding_sub_benchmark(bid):
        exec_tests = [
            f"assert solve_{idx:03d}(1) == {idx + 1}",
            f"assert solve_{idx:03d}(2) == {idx + 2}",
        ]
    elif bid == "IFEval-64":
        ifeval_ids, ifeval_kw = _build_skeleton_ifeval_constraints(idx)
    elif bid in {"TheoremQA-64", "MATH-500-64"}:
        gold_target = str(2 * idx + 7)
    elif bid == "GSM8K-64":
        gold_target = str(10 * idx + 42)
    elif bid == "MMLU-Pro-64":
        prompt, gold_target, extra_fields = _build_skeleton_mc_fields(
            bid, idx, DEFAULT_MMLU_PRO_CHOICES, "Choose best option"
        )
    elif bid == "ARC-Challenge-64":
        prompt, gold_target, extra_fields = _build_skeleton_mc_fields(
            bid, idx, DEFAULT_ARC_CHOICES, "Select option"
        )
    elif bid == "BBH-64":
        if idx < BBH_SUBTASK_HALF_ITEMS:
            subset = "boolean_expressions"
            sub_idx = idx
            gold_target = "True" if idx % 2 == 0 else "False"
        else:
            subset = "logical_deduction_three_objects"
            sub_idx = idx - BBH_SUBTASK_HALF_ITEMS
            gold_target = ("(A)", "(B)", "(C)")[idx % 3]
        item_id = f"BBH-64::{subset}::{sub_idx:03d}"
        hf_cfg_val = subset
        extra_fields["task_subset"] = subset
    else:
        gold_target = str(idx + 1)

    return {
        "structural_fixture_only": True,
        "benchmark_id": bid,
        "executable_tests": exec_tests,
        "gold_target": gold_target,
        "hf_config": hf_cfg_val,
        "hf_dataset_id": bench.hf_dataset_id,
        "hf_split": bench.hf_split,
        "ifeval_instruction_ids": ifeval_ids,
        "ifeval_kwargs": ifeval_kw,
        "item_id": item_id,
        "max_new_tokens": bench.max_new_tokens,
        "pillar": bench.pillar,
        "pinned_revision_sha": bench.pinned_revision_sha,
        "prompt": prompt,
        "prompt_sha256": compute_prompt_sha256(prompt),
        "role": "D_eval_sealed",
        "stage1_prompt_and_tokenization_policy_id": policy_id,
        "sub_benchmark": bid,
        **extra_fields,
    }


def build_stage2_aa_mirror_eval_bank_skeleton(
    benchmarks: Sequence[Stage2EvalBenchmarkSpec] = STAGE2_AA_MIRROR_BENCHMARKS,
) -> list[dict[str, Any]]:
    """Build deterministic 640-item AA-Mirror bank skeleton (`max_new_tokens` only)."""
    exact_caps = [b.max_new_tokens for b in STAGE1_EXACT_REPEATED_PANEL_BENCHMARKS]
    cur_caps = [b.max_new_tokens for b in benchmarks]
    policy_id = (
        STAGE1_PROMPT_AND_TOKENIZATION_POLICY_ID
        if cur_caps == exact_caps
        else STAGE2_EXTENDED_PROMPT_AND_TOKENIZATION_POLICY_ID
    )
    return [
        _build_skeleton_row_for_bench(bench, idx, policy_id)
        for bench in benchmarks
        for idx in range(bench.n_items)
    ]


def compute_ordered_640_item_ids_sha256(rows: Sequence[Mapping[str, Any]]) -> str:
    """Compute canonical 64-hex SHA-256 over the exact ordered `item_id` sequence."""
    if not rows:
        raise Stage2ContractViolationError("Panel rows cannot be empty!")
    ordered_ids: list[str] = []
    for row in rows:
        iid = str(row.get("item_id", "")).strip()
        if not iid:
            raise Stage2ContractViolationError("Row missing non-empty item_id!")
        ordered_ids.append(iid)
    raw = json.dumps(ordered_ids, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def compute_panel_schedule_sha256(rows: Sequence[Mapping[str, Any]]) -> str:
    """Compute canonical 64-hex SHA-256 over ordered 640-row schedule & layout."""
    if not rows:
        raise Stage2ContractViolationError("Panel schedule rows cannot be empty!")
    ordered_schedule = []
    for sched_idx, row in enumerate(rows):
        meta = canonicalize_stage2_eval_row(
            row, canonical_index=sched_idx, include_sealed_grading_fields=False
        )
        ordered_schedule.append(
            {
                "hf_config": meta["hf_config"],
                "hf_dataset_id": meta["hf_dataset_id"],
                "hf_split": meta["hf_split"],
                "item_id": meta["item_id"],
                "max_new_tokens": meta["max_new_tokens"],
                "num_choices": meta["num_choices"],
                "option_domain": meta["option_domain"],
                "pillar": meta["pillar"],
                "pinned_revision_sha": meta["pinned_revision_sha"],
                "policy_id": meta["stage1_prompt_and_tokenization_policy_id"],
                "prefix_code": meta["prefix_code"],
                "prompt_sha256": meta["prompt_sha256"],
                "public_row_sha256": meta["public_row_sha256"],
                "schedule_index": sched_idx,
                "sub_benchmark": meta["sub_benchmark"],
                "task_subset": meta["task_subset"],
            }
        )
    raw = json.dumps(ordered_schedule, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(raw).hexdigest()


def compute_eval_bank_sha256(rows: Sequence[Mapping[str, Any]]) -> str:
    """Compute ordered public canonical 640-row digest (`0` `gold_target` reads!)."""
    if not rows:
        raise Stage2ContractViolationError("Eval bank must not be empty!")
    canonical = [
        canonicalize_stage2_eval_row(
            row, canonical_index=idx, include_sealed_grading_fields=False
        )
        for idx, row in enumerate(rows)
    ]
    seen = {c["item_id"] for c in canonical}
    if len(seen) != len(canonical):
        raise Stage2ContractViolationError("Duplicate item_id in eval bank rows!")
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(payload).hexdigest()


def compute_sealed_panel_public_sha256(rows: Sequence[Mapping[str, Any]]) -> str:
    """Alias returning the ordered public canonical row digest (`0` gold reads!)."""
    return compute_eval_bank_sha256(rows)


def _extract_ifeval_constraints_for_gold(
    row: Mapping[str, Any],
    iid: str,
) -> tuple[list[str], list[Any]]:
    """Extract and validate `(ifeval_instruction_ids, ifeval_kwargs)` for gold hash."""
    raw_iids = (
        row["ifeval_instruction_ids"]
        if "ifeval_instruction_ids" in row
        else row.get("instruction_id_list", [])
    )
    raw_ikw = (
        row["ifeval_kwargs"]
        if "ifeval_kwargs" in row
        else row.get("kwargs_list", [])
    )
    if not _is_non_string_sequence(raw_iids):
        raise Stage2ContractViolationError(
            f"Invalid ifeval_instruction_ids on '{iid}'"
        )
    if not _is_non_string_sequence(raw_ikw):
        raise Stage2ContractViolationError(f"Invalid ifeval_kwargs on '{iid}'")
    ifeval_ids = [str(x) for x in raw_iids]
    ifeval_kw = [dict(x) if isinstance(x, Mapping) else x for x in raw_ikw]
    if len(ifeval_ids) != len(ifeval_kw):
        raise Stage2ContractViolationError(
            f"IFEval instruction_ids/kwargs length mismatch on '{iid}'!"
        )
    return ifeval_ids, ifeval_kw


def compute_sealed_panel_sha256(rows: Sequence[Mapping[str, Any]]) -> str:
    """Bind ordered public rows + `test_payload` + `gold_target` across 640 rows."""
    if len(rows) != STAGE2_TOTAL_EVAL_ITEMS:
        raise Stage2ContractViolationError(
            f"Expected {STAGE2_TOTAL_EVAL_ITEMS} eval rows for sealed panel digest, "
            f"got {len(rows)}"
        )
    canonical = [
        canonicalize_stage2_eval_row(
            row, canonical_index=idx, include_sealed_grading_fields=True
        )
        for idx, row in enumerate(rows)
    ]
    if len({c["item_id"] for c in canonical}) != STAGE2_TOTAL_EVAL_ITEMS:
        raise Stage2ContractViolationError(
            "Duplicate item_id in sealed panel rows!"
        )
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(payload).hexdigest()


def compute_gold_test_payload_sha256(rows: Sequence[Mapping[str, Any]]) -> str:
    """Canonical 640-row sealed grader digest (`public + test_payload + gold`)."""
    return compute_sealed_panel_sha256(rows)


def _adapt_single_stage1_row_to_stage2(
    raw_row: Mapping[str, Any],
    exp_b: Stage2EvalBenchmarkSpec,
    canonical_index: int,
    within_idx: int,
    tokenizer: Any,
) -> dict[str, Any]:
    """Adapt 1 Stage-1 (`2d420a4`) `eval_items_640` dict into canonical Stage-2 row."""
    if not isinstance(raw_row, Mapping):
        raise Stage2ContractViolationError(
            f"Stage-1 row[{canonical_index}] must be a Mapping!"
        )
    raw_sb = str(raw_row.get("sub_benchmark", raw_row.get("benchmark_id", ""))).strip()
    canon_sb = canonicalize_aa_mirror_subbenchmark_name(raw_sb)
    if canon_sb != exp_b.benchmark_id:
        raise Stage2ContractViolationError(
            f"Stage-1 bundle slot {canonical_index} sub_benchmark drift: "
            f"{canon_sb!r} != {exp_b.benchmark_id!r}!"
        )
    raw_prompt = str(raw_row.get("prompt", ""))
    rendered_prompt, render_policy = render_stage1_compatible_prompt(
        raw_prompt, tokenizer=tokenizer
    )
    hf_cfg_default: str | list[str] | None = (
        list(exp_b.hf_config)
        if isinstance(exp_b.hf_config, tuple)
        else exp_b.hf_config
    )
    task_subset = str(raw_row.get("task_subset", ""))
    if canon_sb == "BBH-64":
        exp_subset = (
            "boolean_expressions"
            if within_idx < BBH_SUBTASK_HALF_ITEMS
            else "logical_deduction_three_objects"
        )
        if task_subset and task_subset != exp_subset:
            raise Stage2ContractViolationError(
                f"Stage-1 BBH[{within_idx}] task_subset mismatch: "
                f"{task_subset!r} != {exp_subset!r}!"
            )
        task_subset = exp_subset
        hf_cfg_default = exp_subset

    adapted: dict[str, Any] = {
        "benchmark_id": canon_sb,
        "structural_fixture_only": bool(raw_row.get("structural_fixture_only", False)),
        "canonical_index": canonical_index,
        "chat_template_rendering_policy": render_policy,
        "gold_target": _resolve_row_gold_target_string(raw_row),
        "hf_config": (
            raw_row["hf_config"]
            if "hf_config" in raw_row
            else raw_row.get("dataset_config", hf_cfg_default)
        ),
        "hf_dataset_id": str(
            raw_row.get("hf_dataset_id", raw_row.get("repo_id", exp_b.hf_dataset_id))
        ),
        "hf_split": str(
            raw_row.get("hf_split", raw_row.get("dataset_split", exp_b.hf_split))
        ),
        "item_id": str(raw_row.get("item_id", "")).strip(),
        "max_new_tokens": raw_row.get("max_new_tokens", exp_b.max_new_tokens),
        "pillar": _CANONICAL_PILLAR_BY_SUBBENCHMARK[canon_sb],
        "pinned_revision_sha": str(
            raw_row.get(
                "pinned_revision_sha",
                raw_row.get("revision_sha", exp_b.pinned_revision_sha),
            )
        ),
        "prefix_code": str(raw_row.get("prefix_code", "") or ""),
        "prompt": raw_prompt,
        "prompt_sha256": compute_prompt_sha256(raw_prompt),
        "rendered_prompt": rendered_prompt,
        "rendered_prompt_sha256": compute_prompt_sha256(rendered_prompt),
        "role": "D_eval_sealed",
        "stage1_prompt_and_tokenization_policy_id": str(
            raw_row.get(
                "stage1_prompt_and_tokenization_policy_id",
                STAGE1_PROMPT_AND_TOKENIZATION_POLICY_ID,
            )
        ),
        "sub_benchmark": canon_sb,
        "task_subset": task_subset,
    }
    for opt_key in ("num_choices", "option_domain", "options", "choices"):
        if opt_key in raw_row and raw_row[opt_key] is not None:
            adapted[opt_key] = raw_row[opt_key]
    if _is_coding_sub_benchmark(canon_sb):
        raw_tests = (
            raw_row["executable_tests"]
            if "executable_tests" in raw_row
            else raw_row.get("coding_harness")
        )
        adapted["coding_harness"] = raw_tests
        adapted["executable_tests"] = parse_and_validate_canonical_coding_test_payload(
            raw_tests, sub_benchmark=canon_sb, item_id=adapted["item_id"]
        )
    elif canon_sb == "IFEval-64":
        iids, ikw = _extract_ifeval_constraints_for_gold(raw_row, adapted["item_id"])
        adapted["ifeval_instruction_ids"] = iids
        adapted["ifeval_kwargs"] = ikw
    canonicalize_stage2_eval_row(
        adapted,
        canonical_index=canonical_index,
        include_sealed_grading_fields=True,
    )
    return adapted


def adapt_stage1_eval_bundle_to_stage2_panel(
    stage1_rows: Sequence[Mapping[str, Any]],
    *,
    tokenizer: Any = None,
    expected_ordered_640_ids_sha256: str | None = None,
    expected_panel_public_sha256: str | None = None,
    expected_sealed_panel_sha256: str | None = None,
) -> dict[str, Any]:
    """Adapt & verify Stage-1 (`2d420a4`) 640-row `eval_items_640` for Stage-2."""
    if len(stage1_rows) != STAGE2_TOTAL_EVAL_ITEMS:
        raise Stage2ContractViolationError(
            f"Stage-1 bundle must contain exactly {STAGE2_TOTAL_EVAL_ITEMS} ordered "
            f"rows, got {len(stage1_rows)}!"
        )
    adapted_rows: list[dict[str, Any]] = []
    for b_idx, exp_b in enumerate(STAGE1_EXACT_REPEATED_PANEL_BENCHMARKS):
        offset = b_idx * EXPECTED_ITEMS_PER_SUBBENCHMARK
        for within_idx in range(EXPECTED_ITEMS_PER_SUBBENCHMARK):
            c_idx = offset + within_idx
            adapted_rows.append(
                _adapt_single_stage1_row_to_stage2(
                    stage1_rows[c_idx],
                    exp_b,
                    c_idx,
                    within_idx,
                    tokenizer,
                )
            )
    meta_doc = default_repeated_panel_source_metadata()
    if expected_ordered_640_ids_sha256 is not None:
        meta_doc["expected_ordered_640_item_ids_sha256"] = (
            expected_ordered_640_ids_sha256
        )
    if expected_panel_public_sha256 is not None:
        meta_doc["expected_panel_public_sha256"] = expected_panel_public_sha256
    panel_audit = verify_repeated_panel_cross_scale_eligibility(adapted_rows, meta_doc)
    sealed_sha = compute_sealed_panel_sha256(adapted_rows)
    if expected_sealed_panel_sha256 is not None:
        exp_sealed = assert_strict_hex64(
            expected_sealed_panel_sha256,
            field_name="expected_sealed_panel_sha256",
        )
        if sealed_sha != exp_sealed:
            raise Stage2ContractViolationError(
                f"Stage-1 adapted sealed_panel_sha256 mismatch: "
                f"{sealed_sha} != {exp_sealed}!"
            )
    public_rows, sealed_rows = split_eval_panel_public_and_sealed_views(adapted_rows)
    return {
        "cross_scale_eligibility": panel_audit,
        "ordered_640_item_ids_sha256": panel_audit["ordered_640_item_ids_sha256"],
        "panel_audit": panel_audit,
        "panel_schedule_sha256": panel_audit["panel_schedule_sha256"],
        "public_prompt_rows": public_rows,
        "rows": sealed_rows,
        "sealed_eval_rows": sealed_rows,
        "sealed_panel_public_sha256": panel_audit["sealed_panel_public_sha256"],
        "sealed_panel_sha256": sealed_sha,
    }


class TextContaminationFirewall:
    """Enforces 0 ID, 0 normalized-text SHA-256, & 0 n-gram overlap vs sealed split."""

    MIN_NGRAM_WORDS: ClassVar[int] = 8

    @staticmethod
    def normalize_text(text: str) -> str:
        """Canonical lowercase whitespace-collapsed prompt normalization."""
        return " ".join(text.strip().lower().split())

    @classmethod
    def verify_disjoint(
        cls,
        role_banks: Mapping[str, Sequence[Mapping[str, Any]]],
    ) -> dict[str, Any]:
        """Fail-closed check across all 4 Stage-2 roles."""
        missing_roles = [r for r in STAGE2_FOUR_ROLES if r not in role_banks]
        if missing_roles:
            raise Stage2ContractViolationError(
                f"Missing required firewall roles: {missing_roles}"
            )

        id_sets: dict[str, set[str]] = {}
        text_hash_sets: dict[str, set[str]] = {}
        ngram_sets: dict[str, set[str]] = {}
        role_digests: dict[str, str] = {}

        for role in STAGE2_FOUR_ROLES:
            rows = role_banks[role]
            if not rows:
                raise Stage2ContractViolationError(
                    f"Role bank '{role}' cannot be empty!"
                )
            role_digests[role] = (
                compute_eval_bank_sha256(rows)
                if role == "D_eval_sealed"
                and ("sub_benchmark" in rows[0] or "benchmark_id" in rows[0])
                else compute_role_bank_sha256(rows, role_name=role)
            )
            ids: set[str] = set()
            thashes: set[str] = set()
            ngrams: set[str] = set()
            for row in rows:
                ids.add(str(row["item_id"]))
                norm_txt = cls.normalize_text(str(row["prompt"]))
                if not norm_txt:
                    raise Stage2ContractViolationError(
                        f"Empty prompt in role '{role}'"
                    )
                thashes.add(hashlib.sha256(norm_txt.encode("utf-8")).hexdigest())
                words = norm_txt.split()
                if len(words) >= cls.MIN_NGRAM_WORDS:
                    for i in range(len(words) - cls.MIN_NGRAM_WORDS + 1):
                        ngrams.add(" ".join(words[i : i + cls.MIN_NGRAM_WORDS]))
            id_sets[role] = ids
            text_hash_sets[role] = thashes
            ngram_sets[role] = ngrams

        overlaps = _find_pairwise_role_overlaps(id_sets, text_hash_sets, ngram_sets)
        if overlaps:
            raise Stage2ContractViolationError(
                f"TextContaminationFirewall detected overlap: {overlaps}"
            )

        return {
            "counts_by_role": {r: len(id_sets[r]) for r in STAGE2_FOUR_ROLES},
            "pairwise_overlap_count": 0,
            "role_bank_sha256s": role_digests,
            "zero_contamination_verified": True,
        }


def _find_pairwise_role_overlaps(
    id_sets: Mapping[str, set[str]],
    text_hash_sets: Mapping[str, set[str]],
    ngram_sets: Mapping[str, set[str]],
) -> list[dict[str, Any]]:
    """Collect any ID, normalized text hash, or 8-gram overlaps across roles."""
    overlaps: list[dict[str, Any]] = []
    for idx, r1 in enumerate(STAGE2_FOUR_ROLES):
        for r2 in STAGE2_FOUR_ROLES[idx + 1 :]:
            id_ov = id_sets[r1] & id_sets[r2]
            txt_ov = text_hash_sets[r1] & text_hash_sets[r2]
            ng_ov = ngram_sets[r1] & ngram_sets[r2]
            if id_ov or txt_ov or ng_ov:
                overlaps.append(
                    {
                        "id_overlap_count": len(id_ov),
                        "ngram_overlap_count": len(ng_ov),
                        "pair": [r1, r2],
                        "text_hash_overlap_count": len(txt_ov),
                    }
                )
    return overlaps


def verify_four_role_probe_firewall(
    role_banks: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Fail-closed verifier delegating to `TextContaminationFirewall`."""
    return TextContaminationFirewall.verify_disjoint(role_banks)


@dataclass(frozen=True)
class Stage2FiveHashProvenance:
    """Strict 64-hex digests for all 4 non-empty role banks + frozen model weights."""

    p_enc_bank_sha256: str
    d_kl_train_bank_sha256: str
    d_kl_val_bank_sha256: str
    d_eval_sealed_bank_sha256: str
    frozen_weights_sha256: str

    def validate(self) -> dict[str, str]:
        """Enforce strict `^[0-9a-f]{64}$` and mutual distinctness across role banks."""
        checked = {
            "d_eval_sealed_bank_sha256": assert_strict_hex64(
                self.d_eval_sealed_bank_sha256,
                field_name="d_eval_sealed_bank_sha256",
            ),
            "d_kl_train_bank_sha256": assert_strict_hex64(
                self.d_kl_train_bank_sha256,
                field_name="d_kl_train_bank_sha256",
            ),
            "d_kl_val_bank_sha256": assert_strict_hex64(
                self.d_kl_val_bank_sha256,
                field_name="d_kl_val_bank_sha256",
            ),
            "frozen_weights_sha256": assert_strict_hex64(
                self.frozen_weights_sha256,
                field_name="frozen_weights_sha256",
            ),
            "p_enc_bank_sha256": assert_strict_hex64(
                self.p_enc_bank_sha256,
                field_name="p_enc_bank_sha256",
            ),
        }
        bank_vals = [
            checked["p_enc_bank_sha256"],
            checked["d_kl_train_bank_sha256"],
            checked["d_kl_val_bank_sha256"],
            checked["d_eval_sealed_bank_sha256"],
        ]
        if len(set(bank_vals)) != len(bank_vals):
            raise Stage2ContractViolationError(
                "Distinct Stage-2 role banks cannot share identical SHA-256 digests!"
            )
        return checked

    def combined_fit_bank_sha256(self) -> str:
        """Canonical 64-hex digest binding `(P_enc, D_kl_train, D_kl_val)`."""
        checked = self.validate()
        raw = json.dumps(
            {
                "D_kl_train": checked["d_kl_train_bank_sha256"],
                "D_kl_val": checked["d_kl_val_bank_sha256"],
                "P_enc": checked["p_enc_bank_sha256"],
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


DEFAULT_STAGE2_STUDY_ID = "flagship1_stage2_8b"
DURABLE_TWO_GATE_STATE_FILENAME = "stage2_durable_two_gate_state.json"
DURABLE_TWO_GATE_FLOCK_FILENAME = ".stage2_durable_two_gate_state.flock"
GATE_2A_RECEIPT_FILENAME = "gate_2a_decision_6.receipt.json"
GATE_2A_RECEIPT_SHA_FILENAME = "gate_2a_decision_6.receipt.sha256"
GATE_2B_RECEIPT_FILENAME = "gate_2b_remaining_14.receipt.json"
GATE_2B_RECEIPT_SHA_FILENAME = "gate_2b_remaining_14.receipt.sha256"

TWO_GATE_STATE_UNINITIALIZED = "UNINITIALIZED"
TWO_GATE_STATE_2A_IN_FLIGHT = "GATE_2A_LOCKED_IN_FLIGHT"
TWO_GATE_STATE_2A_TERMINAL_STOP = "GATE_2A_TERMINAL_STOP"
TWO_GATE_STATE_2A_PROCEED = "GATE_2A_PROCEED"
TWO_GATE_STATE_2B_IN_FLIGHT = "GATE_2B_LOCKED_IN_FLIGHT"
TWO_GATE_STATE_2B_TERMINAL_COMPLETE = "GATE_2B_TERMINAL_COMPLETE"
TWO_GATE_STATE_TERMINAL_ABORT = "GATE_TERMINAL_ABORT"

VALID_TWO_GATE_STATES: frozenset[str] = frozenset(
    {
        TWO_GATE_STATE_UNINITIALIZED,
        TWO_GATE_STATE_2A_IN_FLIGHT,
        TWO_GATE_STATE_2A_TERMINAL_STOP,
        TWO_GATE_STATE_2A_PROCEED,
        TWO_GATE_STATE_2B_IN_FLIGHT,
        TWO_GATE_STATE_2B_TERMINAL_COMPLETE,
        TWO_GATE_STATE_TERMINAL_ABORT,
    }
)


def _atomic_write_json_bytes(target_path: Path, raw_bytes: bytes) -> None:
    """Atomically write `raw_bytes` via temp file + `fsync` + `os.replace`."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.{os.getpid()}.tmp")
    fd = os.open(
        str(tmp_path),
        os.O_CREAT | os.O_TRUNC | os.O_WRONLY,
        0o600,
    )
    try:
        with os.fdopen(fd, "wb", closefd=False) as stream:
            stream.write(raw_bytes)
            stream.flush()
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(str(tmp_path), str(target_path))
    directory_fd = os.open(target_path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _require_claim_dir(path: Path | None) -> Path:
    if not isinstance(path, Path):
        raise SealedEvalAccessViolationError("A durable claim_dir Path is mandatory")
    return path.resolve()


class _DurableFlockContext:
    """Exclusive `fcntl.flock` directory lock for the Two-Gate state machine."""

    def __init__(self, claim_dir: Path | None) -> None:
        self._claim_dir = _require_claim_dir(claim_dir)
        self._fd: int | None = None

    def __enter__(self) -> Self:
        if self._claim_dir is not None:
            self._claim_dir.mkdir(parents=True, exist_ok=True)
            flock_path = self._claim_dir / DURABLE_TWO_GATE_FLOCK_FILENAME
            fd = os.open(str(flock_path), os.O_CREAT | os.O_RDWR, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX)
            self._fd = fd
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _tb: object,
    ) -> None:
        if self._fd is not None:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            finally:
                os.close(self._fd)
                self._fd = None


@dataclass(frozen=True)
class SlotConsumeSpec:
    """Atomic pre-open claim & execution specification for one sealed gate slot."""

    claim_slot: str
    claim_identity_sha256: str
    claim_doc: Mapping[str, Any]
    verified_live_summary: str
    runner_fn: Callable[[], dict[str, Any]]


@contextlib.contextmanager
def _study_lock(directory: Path, fixture: bool) -> Iterator[None]:
    """Only fixtures rely on flock. Production ownership comes from CAS."""
    directory.mkdir(parents=True, exist_ok=True)
    if fixture:
        with _DurableFlockContext(directory):
            yield
    else:
        yield


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


_KV_EVICTION_ERR = (
    "Custodian store corruption or TTL key eviction detected — failing closed!"
)
_KV_RAW_MODAL_ERR = (
    "Raw modal.Dict has 7-day key expiry and is forbidden as a standalone "
    "custodian without a non-expiring SQLite/DB backing store"
)
_CUSTODIAN_RANDOM_BYTES = 32
_KV_APPEND_MAX_RETRIES = 64


def _new_hex64_nonce() -> str:
    return hashlib.sha256(os.urandom(_CUSTODIAN_RANDOM_BYTES)).hexdigest()


def _resolve_custodian_id(custodian_id: str | None) -> str:
    if custodian_id is None:
        return _new_hex64_nonce()
    return assert_strict_hex64(custodian_id, field_name="custodian_id")


def _parse_kv_json(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, bytes | bytearray | str):
        raise SealedEvalAccessViolationError(_KV_EVICTION_ERR)
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        raise SealedEvalAccessViolationError(_KV_EVICTION_ERR) from exc
    if not isinstance(parsed, dict):
        raise SealedEvalAccessViolationError(_KV_EVICTION_ERR)
    return parsed


def _reject_ttl_expiring_store(store: Any) -> None:
    store_mod = str(getattr(type(store), "__module__", ""))
    if (
        store_mod == "modal"
        or store_mod.startswith("modal.")
        or bool(getattr(store, "allows_ttl_expiry", False))
    ):
        raise SealedEvalAccessViolationError(_KV_RAW_MODAL_ERR)
    if not callable(getattr(store, "get", None)) or not callable(
        getattr(store, "put", None)
    ):
        raise SealedEvalAccessViolationError(
            "Custodian KV store must expose linearizable get() and put()"
        )


def _pop_known_kwargs(
    kwargs: dict[str, Any], allowed: frozenset[str], *, context: str
) -> dict[str, Any]:
    unexpected = sorted(set(kwargs) - allowed)
    if unexpected:
        raise TypeError(
            f"{context}() got unexpected keyword argument(s): {', '.join(unexpected)}"
        )
    return {key: kwargs[key] for key in allowed if key in kwargs}


class CustodianBackend(Protocol):
    """One operator-owned, persistent namespace shared by every worker."""

    custodian_root: Path | None
    custodian_id: str

    def reserve(self, record: dict[str, Any]) -> None: ...

    def read(self, study_id: str) -> dict[str, Any]: ...

    def read_if_exists(self, study_id: str) -> dict[str, Any] | None: ...

    def advance(self, before: dict[str, Any], after: dict[str, Any]) -> None: ...


class SQLiteTransactionalCustodianBackend:
    """Single-host registry. Use a local database, never a shared Volume."""

    def __init__(
        self, db_path: Path, *, custodian_id: str | None = None
    ) -> None:
        self.db_path = db_path.resolve()
        self.custodian_root = self.db_path.parent
        self.custodian_root.mkdir(parents=True, exist_ok=True)
        with self._transaction() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS custody (study_id TEXT PRIMARY KEY, "
                "sealed_panel_sha256 TEXT NOT NULL UNIQUE, "
                "freeze_2a_sha256 TEXT UNIQUE, record BLOB NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS custodian_meta ("
                "singleton INTEGER PRIMARY KEY CHECK (singleton = 1), "
                "custodian_id TEXT NOT NULL, created_unix INTEGER NOT NULL)"
            )
            row = db.execute(
                "SELECT custodian_id FROM custodian_meta WHERE singleton = 1"
            ).fetchone()
            if row is None:
                cid = _resolve_custodian_id(custodian_id)
                db.execute(
                    "INSERT INTO custodian_meta VALUES (1, ?, ?)",
                    (cid, int(time.time())),
                )
            else:
                cid = assert_strict_hex64(str(row[0]), field_name="custodian_id")
                if custodian_id is not None and cid != _resolve_custodian_id(
                    custodian_id
                ):
                    raise SealedEvalAccessViolationError("Custodian ID mismatch")
        self.custodian_id = cid

    @contextlib.contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        try:
            with contextlib.closing(sqlite3.connect(self.db_path)) as db, db:
                db.execute("BEGIN IMMEDIATE")
                yield db
        except sqlite3.IntegrityError as exc:
            raise SealedEvalAccessViolationError(
                "Study, panel or freeze already reserved"
            ) from exc
        except sqlite3.Error as exc:
            raise SealedEvalAccessViolationError(
                f"Custodian SQLite error: {exc}"
            ) from exc

    def reserve(self, record: dict[str, Any]) -> None:
        with self._transaction() as db:
            db.execute(
                "INSERT INTO custody VALUES (?, ?, ?, ?)",
                (
                    record["study_id"],
                    record["sealed_panel_sha256"],
                    record.get("freeze_2a_sha256"),
                    _canonical_bytes(record),
                ),
            )

    def read_if_exists(self, study_id: str) -> dict[str, Any] | None:
        with self._transaction() as db:
            row = db.execute(
                "SELECT record FROM custody WHERE study_id=?", (study_id,)
            ).fetchone()
        if not row:
            return None
        try:
            parsed = json.loads(row[0])
        except (TypeError, ValueError) as exc:
            raise SealedEvalAccessViolationError("Corrupt custodian record") from exc
        if not isinstance(parsed, dict):
            raise SealedEvalAccessViolationError("Corrupt custodian record")
        return parsed

    def read(self, study_id: str) -> dict[str, Any]:
        record = self.read_if_exists(study_id)
        if record is None:
            raise SealedEvalAccessViolationError("Unregistered study")
        return record

    def advance(self, before: dict[str, Any], after: dict[str, Any]) -> None:
        with self._transaction() as db:
            updated = db.execute(
                "UPDATE custody SET freeze_2a_sha256=?, record=? "
                "WHERE study_id=? AND record=?",
                (
                    after.get("freeze_2a_sha256"),
                    _canonical_bytes(after),
                    before["study_id"],
                    _canonical_bytes(before),
                ),
            )
            if updated.rowcount != 1:
                raise SealedEvalAccessViolationError("Custodian CAS lost")


class NonExpiringAtomicKVCustodianBackend:
    """Append-only genesis-ledger custodian for genuine non-expiring KV stores.

    Rejects raw `modal.Dict` or TTL-expiring stores. Every operation verifies
    and refreshes `custodian:genesis`, `registry_head -> reg_next:*`, and every
    registered study's `panel:*`, `freeze:*`, `study:*`, and `next:*` keys,
    failing closed immediately on any full or partial key eviction.
    """

    custodian_root: Path | None = None

    def __init__(self, kv: Any, *, custodian_id: str | None = None) -> None:
        _reject_ttl_expiring_store(kv)
        self._kv = kv
        self._state_lock = threading.RLock()
        self._initialized = False
        self._known_studies: set[str] = set()
        self._known_panels: dict[str, str] = {}
        self._known_freezes: dict[str, str] = {}
        self._known_study_chain_lens: dict[str, int] = {}
        self._known_reg_count = 0
        self._known_reg_tail_sha = ""
        self.custodian_id, self._genesis_sha = self._init_genesis(custodian_id)
        self._known_reg_tail_sha = self._init_registry_head()
        self._initialized = True
        self._verify_and_refresh_ledger()

    def _init_genesis(self, custodian_id: str | None) -> tuple[str, str]:
        raw_genesis = self._kv.get("custodian:genesis")
        if raw_genesis is None:
            cid = _resolve_custodian_id(custodian_id)
            genesis_doc = {
                "created_unix": int(time.time()),
                "custodian_id": cid,
                "schema": "stage2_non_expiring_kv_custodian_v1",
            }
            self._kv.put(
                "custodian:genesis", _canonical_bytes(genesis_doc), skip_if_exists=True
            )
            raw_genesis = self._kv.get("custodian:genesis")
        if raw_genesis is None:
            raise SealedEvalAccessViolationError(_KV_EVICTION_ERR)
        genesis = _parse_kv_json(raw_genesis)
        actual_cid = assert_strict_hex64(
            str(genesis.get("custodian_id", "")), field_name="custodian_id"
        )
        if custodian_id is not None and actual_cid != _resolve_custodian_id(
            custodian_id
        ):
            raise SealedEvalAccessViolationError("Custodian ID mismatch")
        return actual_cid, _canonical_sha256(genesis)

    def _init_registry_head(self) -> str:
        head_doc = {
            "custodian_id": self.custodian_id,
            "kind": "registry_head",
            "seq": 0,
        }
        self._kv.put("registry_head", _canonical_bytes(head_doc), skip_if_exists=True)
        raw_head = self._kv.get("registry_head")
        if raw_head is None:
            raise SealedEvalAccessViolationError(_KV_EVICTION_ERR)
        parsed = _parse_kv_json(raw_head)
        if (
            parsed.get("custodian_id") != self.custodian_id
            or parsed.get("kind") != "registry_head"
            or parsed.get("seq") != 0
        ):
            raise SealedEvalAccessViolationError(_KV_EVICTION_ERR)
        return _canonical_sha256(parsed)

    def _insert(self, key: str, value: Any) -> None:
        if self._kv.put(key, value, skip_if_exists=True) is not True:
            raise SealedEvalAccessViolationError("Custodian CAS lost or duplicate")

    def _verify_and_refresh_key(self, key: str) -> Any:
        val = self._kv.get(key)
        if val is None:
            raise SealedEvalAccessViolationError(_KV_EVICTION_ERR)
        touch = getattr(self._kv, "touch", None)
        if callable(touch):
            touch(key)
        if self._kv.put(key, val, skip_if_exists=True) is True:
            raise SealedEvalAccessViolationError(_KV_EVICTION_ERR)
        return val

    def _walk_and_refresh_study(
        self, study_id: str
    ) -> tuple[dict[str, Any], set[str], int]:
        raw = self._verify_and_refresh_key("study:" + study_id)
        seen_shas: set[str] = set()
        chain_len = 0
        while True:
            record = _parse_kv_json(raw)
            rec_sha = _canonical_sha256(record)
            if rec_sha in seen_shas:
                raise SealedEvalAccessViolationError(_KV_EVICTION_ERR)
            seen_shas.add(rec_sha)
            chain_len += 1
            next_key = "next:" + rec_sha
            nxt = self._kv.get(next_key)
            if nxt is None:
                return record, seen_shas, chain_len
            raw = self._verify_and_refresh_key(next_key)

    def _walk_and_refresh_registry(
        self,
    ) -> tuple[dict[str, dict[str, Any]], set[str], int, str]:
        raw_head = self._verify_and_refresh_key("registry_head")
        head = _parse_kv_json(raw_head)
        if (
            head.get("custodian_id") != self.custodian_id
            or head.get("kind") != "registry_head"
            or head.get("seq") != 0
        ):
            raise SealedEvalAccessViolationError(_KV_EVICTION_ERR)
        cur_sha = _canonical_sha256(head)
        seen_reg_shas = {cur_sha}
        reg_count = 0
        reg_studies: dict[str, dict[str, Any]] = {}
        while True:
            next_key = "reg_next:" + cur_sha
            if self._kv.get(next_key) is None:
                return reg_studies, seen_reg_shas, reg_count, cur_sha
            raw_entry = self._verify_and_refresh_key(next_key)
            entry = _parse_kv_json(raw_entry)
            if (
                entry.get("custodian_id") != self.custodian_id
                or entry.get("seq") != reg_count + 1
            ):
                raise SealedEvalAccessViolationError(_KV_EVICTION_ERR)
            cur_sha = _canonical_sha256(entry)
            if cur_sha in seen_reg_shas:
                raise SealedEvalAccessViolationError(_KV_EVICTION_ERR)
            seen_reg_shas.add(cur_sha)
            reg_count += 1
            self._merge_registry_entry(reg_studies, entry)

    @staticmethod
    def _merge_registry_entry(
        reg_studies: dict[str, dict[str, Any]], entry: Mapping[str, Any]
    ) -> None:
        sid = str(entry.get("study_id", ""))
        panel = str(entry.get("panel_sha256", ""))
        freeze = entry.get("freeze_2a_sha256")
        tip_sha = str(entry.get("tip_sha256", ""))
        chain_len = int(entry.get("chain_len", 0))
        if not sid or not panel or not tip_sha or chain_len <= 0:
            raise SealedEvalAccessViolationError(_KV_EVICTION_ERR)
        info = reg_studies.setdefault(
            sid,
            {
                "chain_len": 0,
                "freeze_2a_sha256": None,
                "panel_sha256": panel,
                "tip_shas": set(),
            },
        )
        if info["panel_sha256"] != panel:
            raise SealedEvalAccessViolationError(_KV_EVICTION_ERR)
        if freeze is not None:
            if info["freeze_2a_sha256"] not in {None, freeze}:
                raise SealedEvalAccessViolationError(_KV_EVICTION_ERR)
            info["freeze_2a_sha256"] = str(freeze)
        info["tip_shas"].add(tip_sha)
        info["chain_len"] = max(info["chain_len"], chain_len)

    def _verify_single_registered_study(
        self, sid: str, info: Mapping[str, Any]
    ) -> tuple[str, str | None, int]:
        panel = str(info["panel_sha256"])
        if self._verify_and_refresh_key("panel:" + panel) != sid:
            raise SealedEvalAccessViolationError(_KV_EVICTION_ERR)
        tip, chain_shas, chain_len = self._walk_and_refresh_study(sid)
        if (
            tip.get("sealed_panel_sha256") != panel
            or not info["tip_shas"].issubset(chain_shas)
            or chain_len < int(info["chain_len"])
        ):
            raise SealedEvalAccessViolationError(_KV_EVICTION_ERR)
        freeze = info.get("freeze_2a_sha256") or tip.get("freeze_2a_sha256")
        if (
            freeze is not None
            and self._verify_and_refresh_key("freeze:" + str(freeze)) != sid
        ):
            raise SealedEvalAccessViolationError(_KV_EVICTION_ERR)
        return panel, (str(freeze) if freeze is not None else None), chain_len

    def _verify_and_refresh_ledger(self) -> None:
        if not self._initialized:
            raise SealedEvalAccessViolationError(_KV_EVICTION_ERR)
        genesis = _parse_kv_json(self._verify_and_refresh_key("custodian:genesis"))
        if (
            genesis.get("custodian_id") != self.custodian_id
            or _canonical_sha256(genesis) != self._genesis_sha
        ):
            raise SealedEvalAccessViolationError(_KV_EVICTION_ERR)
        reg_studies, seen_reg_shas, reg_count, last_sha = (
            self._walk_and_refresh_registry()
        )
        with self._state_lock:
            if (
                reg_count < self._known_reg_count
                or self._known_reg_tail_sha not in seen_reg_shas
                or not self._known_studies.issubset(reg_studies)
            ):
                raise SealedEvalAccessViolationError(_KV_EVICTION_ERR)
            expected_lens = dict(self._known_study_chain_lens)
            expected_freezes = dict(self._known_freezes)
        verified_lens: dict[str, int] = {}
        verified_panels: dict[str, str] = {}
        verified_freezes: dict[str, str] = {}
        for sid, info in reg_studies.items():
            panel, freeze, chain_len = self._verify_single_registered_study(sid, info)
            if chain_len < expected_lens.get(sid, 0):
                raise SealedEvalAccessViolationError(_KV_EVICTION_ERR)
            if sid in expected_freezes and freeze != expected_freezes[sid]:
                raise SealedEvalAccessViolationError(_KV_EVICTION_ERR)
            verified_lens[sid] = chain_len
            verified_panels[sid] = panel
            if freeze is not None:
                verified_freezes[sid] = freeze
        with self._state_lock:
            if reg_count >= self._known_reg_count:
                self._known_reg_count = reg_count
                self._known_reg_tail_sha = last_sha
            self._known_studies.update(reg_studies)
            self._known_panels.update(verified_panels)
            self._known_freezes.update(verified_freezes)
            for sid, clen in verified_lens.items():
                self._known_study_chain_lens[sid] = max(
                    self._known_study_chain_lens.get(sid, 0), clen
                )

    def _append_registry_entry(
        self, record: Mapping[str, Any], *, chain_len: int
    ) -> None:
        for _ in range(_KV_APPEND_MAX_RETRIES):
            _, _, reg_count, tail_sha = self._walk_and_refresh_registry()
            entry = {
                "chain_len": chain_len,
                "custodian_id": self.custodian_id,
                "freeze_2a_sha256": record.get("freeze_2a_sha256"),
                "panel_sha256": record["sealed_panel_sha256"],
                "seq": reg_count + 1,
                "study_id": record["study_id"],
                "tip_sha256": _canonical_sha256(record),
            }
            if (
                self._kv.put(
                    "reg_next:" + tail_sha,
                    _canonical_bytes(entry),
                    skip_if_exists=True,
                )
                is True
            ):
                entry_sha = _canonical_sha256(entry)
                with self._state_lock:
                    if reg_count + 1 >= self._known_reg_count:
                        self._known_reg_count = reg_count + 1
                        self._known_reg_tail_sha = entry_sha
                    sid = str(record["study_id"])
                    self._known_studies.add(sid)
                    self._known_panels[sid] = str(record["sealed_panel_sha256"])
                    if record.get("freeze_2a_sha256"):
                        self._known_freezes[sid] = str(record["freeze_2a_sha256"])
                    self._known_study_chain_lens[sid] = max(
                        self._known_study_chain_lens.get(sid, 0), chain_len
                    )
                return
        raise SealedEvalAccessViolationError("Custodian registry append contended")

    def reserve(self, record: dict[str, Any]) -> None:
        self._verify_and_refresh_ledger()
        study = record["study_id"]
        if self._kv.get("study:" + study) is not None:
            raise SealedEvalAccessViolationError("Custodian CAS lost or duplicate")
        self._insert("panel:" + record["sealed_panel_sha256"], study)
        self._insert("study:" + study, _canonical_bytes(record))
        self._append_registry_entry(record, chain_len=1)

    def read_if_exists(self, study_id: str) -> dict[str, Any] | None:
        self._verify_and_refresh_ledger()
        if self._kv.get("study:" + study_id) is None:
            return None
        tip, _, _ = self._walk_and_refresh_study(study_id)
        return tip

    def read(self, study_id: str) -> dict[str, Any]:
        record = self.read_if_exists(study_id)
        if record is None:
            raise SealedEvalAccessViolationError("Unregistered study")
        return record

    def advance(self, before: dict[str, Any], after: dict[str, Any]) -> None:
        self._verify_and_refresh_ledger()
        study = before["study_id"]
        if self._kv.get("study:" + study) is None:
            raise SealedEvalAccessViolationError("Unregistered study")
        tip, _, chain_len = self._walk_and_refresh_study(study)
        if tip != before:
            raise SealedEvalAccessViolationError("Stale custodian record")
        new_freeze = after.get("freeze_2a_sha256")
        if new_freeze and before.get("freeze_2a_sha256") != new_freeze:
            self._insert("freeze:" + str(new_freeze), study)
        self._insert("next:" + _canonical_sha256(before), _canonical_bytes(after))
        self._append_registry_entry(after, chain_len=chain_len + 1)


AtomicKVPutIfAbsentBackend = NonExpiringAtomicKVCustodianBackend


_STAGE1_PIN_FIELDS = {
    "expected_stage1_ordered_item_ids_sha256": "ordered_640_item_ids_sha256",
    "expected_stage1_public_rows_sha256": "sealed_panel_public_sha256",
    "expected_stage1_token_cap_schedule_sha256": "panel_schedule_sha256",
    "expected_stage1_sealed_panel_sha256": "sealed_panel_sha256",
}
_FIT_ROLES = ("P_enc", "D_kl_train", "D_kl_val")
_FIT_METADATA_KEYS: frozenset[str] = frozenset(
    {"fit_run_id", "trunk_digest", "P_enc", "D_kl_train", "D_kl_val"}
)
_MIN_DIGEST_SYMBOLS = 4
_HEX64_LEN = 64
_MAX_HEX_PERIOD = 16


def _assert_non_placeholder_hex64(value: str, *, field_name: str) -> str:
    digest = assert_strict_hex64(value, field_name=field_name)
    if len(set(digest)) < _MIN_DIGEST_SYMBOLS or any(
        digest == (digest[:period] * (_HEX64_LEN // period + 1))[:_HEX64_LEN]
        for period in range(1, _MAX_HEX_PERIOD + 1)
    ):
        raise Stage2ContractViolationError(
            f"Placeholder or periodic bank digest for {field_name}"
        )
    return digest


def _validate_fit_receipt_metadata(
    metadata: Mapping[str, Any], banks: Mapping[str, str]
) -> dict[str, str]:
    if not isinstance(metadata, Mapping) or not _FIT_METADATA_KEYS.issubset(metadata):
        raise Stage2ContractViolationError(
            "Fit receipt metadata must include fit_run_id, trunk_digest, and fit banks"
        )
    fit_run_id = metadata.get("fit_run_id")
    if not isinstance(fit_run_id, str) or not fit_run_id.strip():
        raise Stage2ContractViolationError("Fit receipt fit_run_id must be non-empty")
    trunk_digest = _assert_non_placeholder_hex64(
        str(metadata.get("trunk_digest", "")), field_name="trunk_digest"
    )
    cleaned: dict[str, str] = {
        "fit_run_id": fit_run_id.strip(),
        "trunk_digest": trunk_digest,
    }
    for role in _FIT_ROLES:
        role_val = _assert_non_placeholder_hex64(
            str(metadata.get(role, "")), field_name=f"fit_receipt_metadata.{role}"
        )
        if role_val != banks[role]:
            raise Stage2ContractViolationError(
                f"Fit receipt metadata mismatch for {role}"
            )
        cleaned[role] = role_val
    return cleaned


def _stage1_pins(source: Mapping[str, Any]) -> dict[str, str]:
    return {
        key: assert_strict_hex64(source.get(key, ""), field_name=key)
        for key in _STAGE1_PIN_FIELDS
    }


class _FirewallCertificateCapability:
    """Unforgeable module-private capability proving firewall execution."""


_FIREWALL_CERT_CAPABILITY = _FirewallCertificateCapability()


@dataclass(frozen=True, slots=True)
class TrustedFitBankFirewallCertificate:
    """Firewall-minted 4-role disjointness certificate (`0` gold reads)."""

    fit_receipt_bank_sha256s: Mapping[str, str]
    role_bank_sha256s: Mapping[str, str]
    counts_by_role: Mapping[str, int]
    firewall_proof_sha256: str
    fit_receipt_sha256: str
    stage1_reference_pins: Mapping[str, str]
    fit_receipt_metadata: Mapping[str, str] | None = None
    _capability: Any = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._capability is not _FIREWALL_CERT_CAPABILITY:
            raise Stage2ContractViolationError(
                "TrustedFitBankFirewallCertificate must be minted via "
                "mint_trusted_fit_bank_firewall_certificate()!"
            )


def _validate_firewall_counts(
    counts_by_role: Mapping[str, Any] | None,
) -> dict[str, int]:
    if not isinstance(counts_by_role, Mapping) or set(counts_by_role.keys()) != set(
        STAGE2_FOUR_ROLES
    ):
        raise Stage2ContractViolationError(
            "Firewall counts_by_role must cover all four Stage-2 roles!"
        )
    cleaned: dict[str, int] = {}
    for role in STAGE2_FOUR_ROLES:
        val = counts_by_role[role]
        if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
            raise Stage2ContractViolationError(
                f"Invalid firewall item count for {role}: {val!r}"
            )
        cleaned[role] = val
    if cleaned["D_eval_sealed"] != STAGE2_TOTAL_EVAL_ITEMS:
        raise Stage2ContractViolationError(
            f"Firewall eval count != {STAGE2_TOTAL_EVAL_ITEMS}!"
        )
    return cleaned


def _compute_firewall_proof_sha256(
    roles: Mapping[str, str],
    counts_by_role: Mapping[str, int],
) -> str:
    return _canonical_sha256(
        {
            "counts_by_role": {
                str(k): int(v) for k, v in sorted(counts_by_role.items())
            },
            "pairwise_overlap_count": 0,
            "role_bank_sha256s": {
                str(k): str(v) for k, v in sorted(roles.items())
            },
            "zero_contamination_verified": True,
        }
    )


def _fit_audit(
    banks: Mapping[str, str],
    pins: Mapping[str, str],
    fit_receipt_metadata: Mapping[str, Any] | None = None,
    *,
    firewall_proof_sha256: str,
    counts_by_role: Mapping[str, Any],
) -> dict[str, Any]:
    if not isinstance(banks, Mapping) or set(banks) != set(_FIT_ROLES):
        raise Stage2ContractViolationError("Require all three fit receipt banks")
    roles = {
        **banks,
        "D_eval_public": pins["expected_stage1_public_rows_sha256"],
        "D_eval_sealed": pins["expected_stage1_sealed_panel_sha256"],
    }
    for role, value in roles.items():
        _assert_non_placeholder_hex64(value, field_name=role)
    if len(set(roles.values())) != len(roles):
        raise Stage2ContractViolationError("Overlapping role bank digests")
    cleaned_counts = _validate_firewall_counts(counts_by_role)
    checked_proof = assert_strict_hex64(
        str(firewall_proof_sha256), field_name="firewall_proof_sha256"
    )
    expected_proof = _compute_firewall_proof_sha256(roles, cleaned_counts)
    if checked_proof != expected_proof:
        raise Stage2ContractViolationError(
            "Firewall proof digest mismatch for fit bank audit!"
        )
    audit: dict[str, Any] = {
        "counts_by_role": cleaned_counts,
        "firewall_proof_sha256": checked_proof,
        "four_way_disjoint": True,
        "role_bank_sha256s": roles,
    }
    if fit_receipt_metadata is not None:
        audit["fit_receipt_metadata"] = _validate_fit_receipt_metadata(
            fit_receipt_metadata, banks
        )
    return audit


def _validate_public_eval_rows_against_pins(
    public_eval_rows: Sequence[Mapping[str, Any]],
    sealed_header: SealedDigestHeader,
    pins: Mapping[str, str],
) -> None:
    if not isinstance(sealed_header, SealedDigestHeader):
        raise Stage2ContractViolationError("Require SealedDigestHeader")
    if (
        sealed_header.public_sha256 != pins["expected_stage1_public_rows_sha256"]
        or sealed_header.sealed_sha256
        != pins["expected_stage1_sealed_panel_sha256"]
    ):
        raise Stage2ContractViolationError(
            "SealedDigestHeader mismatch vs stage1_pins!"
        )
    if (
        compute_eval_bank_sha256(public_eval_rows) != sealed_header.public_sha256
        or compute_ordered_640_item_ids_sha256(public_eval_rows)
        != pins["expected_stage1_ordered_item_ids_sha256"]
        or compute_panel_schedule_sha256(public_eval_rows)
        != pins["expected_stage1_token_cap_schedule_sha256"]
    ):
        raise Stage2ContractViolationError(
            "public_eval_rows mismatch vs Stage-1 public/ordered/schedule pins!"
        )


def mint_trusted_fit_bank_firewall_certificate(
    fit_role_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    public_eval_rows: Sequence[Mapping[str, Any]],
    *,
    sealed_header: SealedDigestHeader,
    stage1_pins: Mapping[str, str],
    fit_receipt_metadata: Mapping[str, Any] | None = None,
) -> TrustedFitBankFirewallCertificate:
    """Verify 4-role probe firewall on fit + public eval rows (`0` gold reads)."""
    if not isinstance(fit_role_rows, Mapping) or set(fit_role_rows.keys()) != set(
        _FIT_ROLES
    ):
        raise Stage2ContractViolationError(
            "fit_role_rows must contain exact keys P_enc, D_kl_train, D_kl_val!"
        )
    pins = _stage1_pins(stage1_pins)
    _validate_public_eval_rows_against_pins(
        public_eval_rows, sealed_header, pins
    )
    fw = verify_four_role_probe_firewall(
        {
            "P_enc": fit_role_rows["P_enc"],
            "D_kl_train": fit_role_rows["D_kl_train"],
            "D_kl_val": fit_role_rows["D_kl_val"],
            "D_eval_sealed": public_eval_rows,
        }
    )
    fit_banks = {role: str(fw["role_bank_sha256s"][role]) for role in _FIT_ROLES}
    roles = {
        **fit_banks,
        "D_eval_public": pins["expected_stage1_public_rows_sha256"],
        "D_eval_sealed": pins["expected_stage1_sealed_panel_sha256"],
    }
    counts = _validate_firewall_counts(fw["counts_by_role"])
    proof_sha = _compute_firewall_proof_sha256(roles, counts)
    audit = _fit_audit(
        fit_banks,
        pins,
        fit_receipt_metadata,
        firewall_proof_sha256=proof_sha,
        counts_by_role=counts,
    )
    cleaned_meta = (
        MappingProxyType(dict(audit["fit_receipt_metadata"]))
        if "fit_receipt_metadata" in audit
        else None
    )
    return TrustedFitBankFirewallCertificate(
        fit_receipt_bank_sha256s=MappingProxyType(fit_banks),
        role_bank_sha256s=MappingProxyType(roles),
        counts_by_role=MappingProxyType(counts),
        firewall_proof_sha256=proof_sha,
        fit_receipt_sha256=_canonical_sha256(audit),
        stage1_reference_pins=MappingProxyType(pins),
        fit_receipt_metadata=cleaned_meta,
        _capability=_FIREWALL_CERT_CAPABILITY,
    )


def _verify_firewall_certificate_for_custodian(
    cert: Any,
    banks: Mapping[str, str],
    pins: Mapping[str, str],
    *,
    fit_receipt_sha256: str,
    fit_receipt_metadata: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Require a genuine firewall-minted certificate (reject self-attestation)."""
    if (
        not isinstance(cert, TrustedFitBankFirewallCertificate)
        or cert._capability is not _FIREWALL_CERT_CAPABILITY
    ):
        raise Stage2ContractViolationError(
            "Non-fixture custodian requires a genuine "
            "TrustedFitBankFirewallCertificate from "
            "mint_trusted_fit_bank_firewall_certificate()!"
        )
    if (
        not isinstance(banks, Mapping)
        or dict(cert.fit_receipt_bank_sha256s) != dict(banks)
        or dict(cert.stage1_reference_pins) != dict(pins)
    ):
        raise Stage2ContractViolationError(
            "Firewall certificate bank digests or Stage-1 pins mismatch!"
        )
    audit = _fit_audit(
        banks,
        pins,
        fit_receipt_metadata,
        firewall_proof_sha256=cert.firewall_proof_sha256,
        counts_by_role=cert.counts_by_role,
    )
    expected_meta = (
        dict(audit["fit_receipt_metadata"])
        if "fit_receipt_metadata" in audit
        else None
    )
    cert_meta = (
        dict(cert.fit_receipt_metadata)
        if cert.fit_receipt_metadata is not None
        else None
    )
    if (
        cert_meta != expected_meta
        or _canonical_sha256(audit) != fit_receipt_sha256
        or cert.fit_receipt_sha256 != fit_receipt_sha256
    ):
        raise Stage2ContractViolationError("Fit receipt digest mismatch")
    return audit


def _trusted_render_table(
    rows: Sequence[Mapping[str, Any]], tokenizer: Any
) -> dict[str, Any]:
    audit = verify_eval_bank_tokenizer_prompt_lengths(rows, tokenizer)
    per_item = {
        row["item_id"]: _canonical_sha256(ids)
        for row, ids in zip(audit["public_rows"], audit["input_ids"], strict=True)
    }
    if len(per_item) != STAGE2_TOTAL_EVAL_ITEMS:
        raise Stage2ContractViolationError("Expected 640 distinct public items")
    return {
        "trusted_tokenizer_sha256": audit["tokenizer_sha256"],
        "trusted_per_item_rendered_input_ids_sha256": per_item,
        "trusted_ordered_rendered_input_ids_sha256": _canonical_sha256(
            list(per_item.values())
        ),
    }


def build_trusted_arm_render_contracts_from_public_panel(
    public_panel_rows: Sequence[Mapping[str, Any]],
    arm_renderers_or_tokenizers: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Render public prompts with operator-pinned left-truncating tokenizers."""
    if set(arm_renderers_or_tokenizers) != set(STAGE2_WAVE3_NAMED_ARM_ROSTER):
        raise Stage2ContractViolationError("Require all 20 pinned tokenizers")
    _build_expected_eval_lookup(public_panel_rows)
    tables: dict[int, dict[str, Any]] = {}
    contracts = {}
    for arm, tokenizer in arm_renderers_or_tokenizers.items():
        if getattr(tokenizer, "truncation_side", None) != "left":
            raise Stage2ContractViolationError("Require left truncation at 1024")
        if id(tokenizer) not in tables:
            tables[id(tokenizer)] = _trusted_render_table(public_panel_rows, tokenizer)
        contracts[arm] = json.loads(_canonical_bytes(tables[id(tokenizer)]))
    return contracts


def _verify_render_tables(
    tables: Mapping[str, Any], ordered_ids: list[str], ordered_sha: str
) -> None:
    if (
        not isinstance(tables, Mapping)
        or not isinstance(ordered_ids, list)
        or not all(isinstance(item, str) for item in ordered_ids)
        or len(ordered_ids) != STAGE2_TOTAL_EVAL_ITEMS
        or set(tables) != set(STAGE2_WAVE3_NAMED_ARM_ROSTER)
        or len(set(ordered_ids)) != STAGE2_TOTAL_EVAL_ITEMS
        or _canonical_sha256(ordered_ids) != ordered_sha
    ):
        raise Stage2ContractViolationError("Trusted render roster or schedule drift")
    for arm, table in tables.items():
        if not isinstance(table, Mapping):
            raise Stage2ContractViolationError(f"Invalid render table for {arm}")
        assert_strict_hex64(table.get("trusted_tokenizer_sha256", ""), field_name=arm)
        hashes = table.get("trusted_per_item_rendered_input_ids_sha256")
        if not isinstance(hashes, Mapping) or set(hashes) != set(ordered_ids):
            raise Stage2ContractViolationError(f"Missing render items for {arm}")
        ordered = [
            assert_strict_hex64(hashes[item], field_name=arm) for item in ordered_ids
        ]
        if table.get("trusted_ordered_rendered_input_ids_sha256") != _canonical_sha256(
            ordered
        ):
            raise Stage2ContractViolationError(f"Ordered render drift for {arm}")


_CUSTODIAN_TRANSITIONS = {
    "BUILDING_2A": ("REGISTERED", "BUILD_2A_ROLLED_BACK"),
    "BUILD_2A_ROLLED_BACK": ("BUILDING_2A",),
    "REGISTERED": ("CLAIM_2A_IN_FLIGHT",),
    "CLAIM_2A_IN_FLIGHT": ("DECIDED_2A_PROCEED", "DECIDED_2A_STOP", "TERMINAL_ABORT"),
    "DECIDED_2A_PROCEED": ("BUILDING_2B",),
    "BUILDING_2B": ("REGISTERED_2B", "DECIDED_2A_PROCEED"),
    "REGISTERED_2B": ("CLAIM_2B_IN_FLIGHT",),
    "CLAIM_2B_IN_FLIGHT": ("COMPLETED_2B", "TERMINAL_ABORT"),
}
_NON_MANIFEST_RESERVATION_KEYS: frozenset[str] = frozenset(
    {"authoritative_claim_dir", "build_nonce", "state", "version"}
)
_PRE_READY_BUILD_STATES: frozenset[str] = frozenset(
    {"BUILDING_2A", "BUILD_2A_ROLLED_BACK", "BUILDING_2B"}
)


class Stage2TrustedCustodian:
    """Provision once from operator-held Stage-1, fit receipt and render pins."""

    def __init__(
        self,
        backend: CustodianBackend,
        *,
        stage1_reference_pins: Mapping[str, str],
        fit_receipt_bank_sha256s: Mapping[str, str],
        fit_receipt_sha256: str,
        **kwargs: Any,
    ) -> None:
        extra = _pop_known_kwargs(
            kwargs,
            frozenset(
                {
                    "trusted_render_contracts_sha256",
                    "fit_receipt_metadata",
                    "fit_bank_firewall_certificate",
                }
            ),
            context="Stage2TrustedCustodian",
        )
        if "trusted_render_contracts_sha256" not in extra:
            raise TypeError(
                "Stage2TrustedCustodian() missing required keyword-only argument: "
                "'trusted_render_contracts_sha256'"
            )
        fit_metadata = extra.get("fit_receipt_metadata")
        self.backend = backend
        self.custodian_id = assert_strict_hex64(
            str(getattr(backend, "custodian_id", "")), field_name="custodian_id"
        )
        pins = _stage1_pins(stage1_reference_pins)
        checked_receipt_sha = _assert_non_placeholder_hex64(
            fit_receipt_sha256, field_name="fit_receipt_sha256"
        )
        audit = _verify_firewall_certificate_for_custodian(
            extra.get("fit_bank_firewall_certificate"),
            fit_receipt_bank_sha256s,
            pins,
            fit_receipt_sha256=checked_receipt_sha,
            fit_receipt_metadata=fit_metadata,
        )
        self.stage1_reference_pins = MappingProxyType(pins)
        self.expected_stage1_sealed_panel_sha256 = pins[
            "expected_stage1_sealed_panel_sha256"
        ]
        self.fit_receipt_bank_sha256s = MappingProxyType(dict(fit_receipt_bank_sha256s))
        self.fit_receipt_sha256 = checked_receipt_sha
        self.firewall_proof_sha256 = str(audit["firewall_proof_sha256"])
        self.firewall_counts_by_role: Mapping[str, int] = MappingProxyType(
            dict(audit["counts_by_role"])
        )
        self.fit_receipt_metadata: Mapping[str, str] | None = (
            MappingProxyType(dict(audit["fit_receipt_metadata"]))
            if "fit_receipt_metadata" in audit
            else None
        )
        self.trusted_render_contracts_sha256 = assert_strict_hex64(
            str(extra["trusted_render_contracts_sha256"]),
            field_name="trusted_render_contracts",
        )

    def check_directory(self, directory: Path) -> None:
        root = self.backend.custodian_root
        if root is not None and root.resolve().is_relative_to(directory.resolve()):
            raise SealedEvalAccessViolationError("Custodian inside claim_dir")

    def _identity(self, directory: Path, study_id: str) -> dict[str, Any]:
        self.check_directory(directory)
        identity: dict[str, Any] = {
            "custodian_id": self.custodian_id,
            "study_id": study_id,
            "sealed_panel_sha256": self.expected_stage1_sealed_panel_sha256,
            "authoritative_claim_dir": str(directory.resolve()),
            "stage1_reference_pins": dict(self.stage1_reference_pins),
            "fit_receipt_bank_sha256s": dict(self.fit_receipt_bank_sha256s),
            "fit_receipt_sha256": self.fit_receipt_sha256,
            "firewall_proof_sha256": self.firewall_proof_sha256,
            "trusted_render_contracts_sha256": self.trusted_render_contracts_sha256,
        }
        if self.fit_receipt_metadata is not None:
            identity["fit_receipt_metadata"] = dict(self.fit_receipt_metadata)
        return identity

    def reserve_study(self, directory: Path, study_id: str) -> dict[str, Any]:
        identity = self._identity(directory, study_id)
        build_nonce = _new_hex64_nonce()
        existing = self.backend.read_if_exists(study_id)
        if existing is None:
            record = {
                **identity,
                "build_nonce": build_nonce,
                "state": "BUILDING_2A",
                "version": 1,
            }
            self.backend.reserve(record)
            return record
        if (
            existing.get("state") == "BUILD_2A_ROLLED_BACK"
            and "freeze_2a_sha256" not in existing
            and all(existing.get(k) == v for k, v in identity.items())
        ):
            return self._transition(existing, "BUILDING_2A", build_nonce=build_nonce)
        raise SealedEvalAccessViolationError("Study, panel or freeze already reserved")

    def rollback_build_2a(
        self, reservation: dict[str, Any], build_nonce: str
    ) -> dict[str, Any]:
        checked_nonce = assert_strict_hex64(build_nonce, field_name="build_nonce")
        if (
            reservation.get("state") != "BUILDING_2A"
            or reservation.get("build_nonce") != checked_nonce
        ):
            raise SealedEvalAccessViolationError("Invalid Freeze-2A rollback nonce")
        return self._transition(
            reservation, "BUILD_2A_ROLLED_BACK", clear_keys=("build_nonce",)
        )

    def register_study_freeze_2a(
        self, reservation: dict[str, Any], manifest: Mapping[str, Any]
    ) -> None:
        verify_canonical_freeze_manifest(manifest)
        if (
            manifest["freeze_phase"] != "freeze_2a"
            or manifest["structural_fixture_only"]
        ):
            raise SealedEvalAccessViolationError("Require production Freeze-2A")
        if reservation.get("state") != "BUILDING_2A":
            raise SealedEvalAccessViolationError("Untrusted registration")
        assert_strict_hex64(
            str(reservation.get("build_nonce", "")), field_name="build_nonce"
        )
        if any(
            manifest.get(key) != value
            for key, value in reservation.items()
            if key not in _NON_MANIFEST_RESERVATION_KEYS
        ):
            raise SealedEvalAccessViolationError("Untrusted registration")
        self._transition(
            reservation,
            "REGISTERED",
            clear_keys=("build_nonce",),
            freeze_2a_sha256=manifest["freeze_2a_sha256"],
        )

    def begin_build_2b(self, record: dict[str, Any]) -> dict[str, Any]:
        if (
            record.get("state") != "DECIDED_2A_PROCEED"
            or "freeze_2b_sha256" in record
        ):
            raise SealedEvalAccessViolationError("Cannot start Freeze-2B build")
        return self._transition(record, "BUILDING_2B", build_nonce=_new_hex64_nonce())

    def finalize_build_2b(
        self,
        building: dict[str, Any],
        build_nonce: str,
        freeze_2b_sha256: str,
    ) -> dict[str, Any]:
        checked_nonce = assert_strict_hex64(build_nonce, field_name="build_nonce")
        checked_sha = assert_strict_hex64(
            freeze_2b_sha256, field_name="freeze_2b_sha256"
        )
        if (
            building.get("state") != "BUILDING_2B"
            or building.get("build_nonce") != checked_nonce
        ):
            raise SealedEvalAccessViolationError("Invalid Freeze-2B finalize nonce")
        return self._transition(
            building,
            "REGISTERED_2B",
            clear_keys=("build_nonce",),
            freeze_2b_sha256=checked_sha,
        )

    def rollback_build_2b(
        self, building: dict[str, Any], build_nonce: str
    ) -> dict[str, Any]:
        checked_nonce = assert_strict_hex64(build_nonce, field_name="build_nonce")
        if (
            building.get("state") != "BUILDING_2B"
            or building.get("build_nonce") != checked_nonce
        ):
            raise SealedEvalAccessViolationError("Invalid Freeze-2B rollback nonce")
        return self._transition(
            building, "DECIDED_2A_PROCEED", clear_keys=("build_nonce",)
        )

    def _transition(
        self,
        record: dict[str, Any],
        state: str,
        *,
        clear_keys: tuple[str, ...] = (),
        **bindings: Any,
    ) -> dict[str, Any]:
        if state not in _CUSTODIAN_TRANSITIONS.get(record["state"], ()):
            raise SealedEvalAccessViolationError("Illegal custodian transition")
        updated = {k: v for k, v in record.items() if k not in clear_keys}
        updated.update(bindings)
        updated["state"] = state
        updated["version"] = int(record.get("version", 0)) + 1
        self.backend.advance(record, updated)
        return updated

    def require_record(
        self, directory: Path, manifest: Mapping[str, Any]
    ) -> dict[str, Any]:
        identity = self._identity(directory, manifest.get("study_id", ""))
        record = self.backend.read(identity["study_id"])
        if (
            manifest.get("custodian_id") != self.custodian_id
            or any(record.get(k) != v for k, v in identity.items())
        ):
            raise SealedEvalAccessViolationError("Unregistered directory or pins")
        if record["state"] in {"CLAIM_2A_IN_FLIGHT", "CLAIM_2B_IN_FLIGHT"}:
            # Only the original claimant can publish a successor. For every
            # observer this is a terminal abort, even after a process kill.
            raise SealedEvalAccessViolationError(record["retry_state"])
        if record["state"] in {"DECIDED_2A_STOP", "TERMINAL_ABORT"}:
            raise SealedEvalAccessViolationError(record["state"])
        if record["state"] in _PRE_READY_BUILD_STATES:
            raise SealedEvalAccessViolationError(record["state"])
        phase = manifest.get("freeze_phase")
        if phase not in {"freeze_2a", "freeze_2b"}:
            raise SealedEvalAccessViolationError("Invalid registered freeze phase")
        expected = record.get(phase + "_sha256")
        if not expected or manifest.get("pre_eval_freeze_sha256") != expected:
            raise SealedEvalAccessViolationError("Unregistered freeze")
        return record


@dataclass(frozen=True)
class _FixtureCustodian:
    """Local-only fixture authority. Never eligible for cross-scale scoring."""

    structural_fixture_only: bool = True
    cross_scale_comparison_permitted: bool = False


def _require_custodian(
    value: Stage2TrustedCustodian | _FixtureCustodian | None,
) -> Stage2TrustedCustodian:
    if not isinstance(value, Stage2TrustedCustodian):
        raise SealedEvalAccessViolationError("Trusted custodian required")
    return value


class Stage2EvalSplitAccessGuard:
    """Guard bound to the registered study and its sealed header."""

    def __init__(
        self,
        eval_bank_sha256: str,
        *,
        role_bank_sha256s: Mapping[str, str] | None = None,
        claim_dir: Path | None = None,
        claim_slot: str = "sealed_eval_claim",
        **kwargs: Any,
    ) -> None:
        extra = _pop_known_kwargs(
            kwargs,
            frozenset({"structural_fixture_only", "custodian"}),
            context="Stage2EvalSplitAccessGuard",
        )
        structural_fixture_only = bool(extra.get("structural_fixture_only", False))
        custodian = extra.get("custodian")
        self.eval_bank_sha256 = assert_strict_hex64(
            eval_bank_sha256, field_name="eval_bank_sha256"
        )
        self.bound_eval_bank_sha256: str = self.eval_bank_sha256
        self.bound_study_id: str = DEFAULT_STAGE2_STUDY_ID
        self.bound_custodian_id: str | None = None
        self.bound_freeze_phase: str | None = None
        self.bound_pre_eval_freeze_sha256: str | None = None
        self.bound_freeze_2a_sha256: str | None = None
        self.bound_freeze_2b_sha256: str | None = None
        self.bound_gold_test_payload_sha256: str | None = None
        self.bound_sealed_panel_sha256: str | None = None
        self.bound_fit_bank_sha256: str | None = None
        self.bound_panel_schedule_sha256: str | None = None
        self.bound_grader_version_sha256: str | None = None
        self.bound_roster_contract_sha256: str | None = None
        self.bound_role_module_sha256s: dict[str, str] = {}
        self.bound_arm_recipes_sha256: dict[str, str] = {}
        self.bound_arm_weights_sha256: dict[str, str] = {}
        self.bound_freeze_manifest: dict[str, Any] | None = None
        self.claim_dir = _require_claim_dir(claim_dir)
        self.structural_fixture_only = structural_fixture_only
        self.custodian: Stage2TrustedCustodian | _FixtureCustodian
        self.stage1_reference_pins: Mapping[str, str] = {}
        self.sealed_header_sha256: str | None = None
        self._init_custodian_authority(
            eval_bank_sha256, role_bank_sha256s, custodian
        )
        if not claim_slot or "/" in claim_slot or "\\" in claim_slot:
            raise Stage2ContractViolationError(f"Invalid claim_slot: {claim_slot!r}")
        self.claim_slot = claim_slot
        self.frozen = False
        self.frozen_weights_sha256: str | None = None
        self.pre_freeze_sealed_attempts: int = 0
        self.authorized_sealed_looks: int = 0
        self.cached_idempotent_retries: int = 0
        self.allowed_pre_freeze_reads: dict[str, int] = {
            "D_kl_train": 0,
            "D_kl_val": 0,
            "P_enc": 0,
        }

    def _init_custodian_authority(
        self,
        eval_bank_sha256: str,
        role_bank_sha256s: Mapping[str, str] | None,
        custodian: Stage2TrustedCustodian | None,
    ) -> None:
        if self.structural_fixture_only is True:
            self.custodian = _FixtureCustodian()
        else:
            authority = _require_custodian(custodian)
            authority.check_directory(self.claim_dir)
            if role_bank_sha256s != authority.fit_receipt_bank_sha256s:
                raise Stage2ContractViolationError("Missing or incorrect fit banks")
            self.custodian = authority
            self.stage1_reference_pins = authority.stage1_reference_pins
            self.sealed_header_sha256 = authority.expected_stage1_sealed_panel_sha256
            if eval_bank_sha256 != self.stage1_reference_pins[
                "expected_stage1_public_rows_sha256"
            ]:
                raise Stage2ContractViolationError("Guard Stage-1 public pin drift")
        self.role_bank_sha256s: dict[str, str] = {}
        if role_bank_sha256s:
            for rname in ("P_enc", "D_kl_train", "D_kl_val"):
                self.role_bank_sha256s[rname] = assert_strict_hex64(
                    str(role_bank_sha256s.get(rname, "")),
                    field_name=f"{rname}_bank_sha256",
                )

    @classmethod
    def from_freeze_manifest(
        cls,
        freeze_manifest: Mapping[str, Any],
        *,
        role_bank_sha256s: Mapping[str, str] | None = None,
        claim_dir: Path | None = None,
        claim_slot: str = "sealed_eval_claim",
        **kwargs: Any,
    ) -> Self:
        """Construct and bind a `Stage2EvalSplitAccessGuard` directly to a manifest."""
        extra = _pop_known_kwargs(
            kwargs, frozenset({"custodian"}), context="from_freeze_manifest"
        )
        verified = verify_canonical_freeze_manifest(freeze_manifest)
        guard = cls(
            verified["eval_bank_sha256"],
            role_bank_sha256s=role_bank_sha256s,
            claim_dir=claim_dir,
            claim_slot=claim_slot,
            structural_fixture_only=freeze_manifest["structural_fixture_only"],
            custodian=extra.get("custodian"),
        )
        guard.freeze_from_manifest(freeze_manifest)
        return guard

    @property
    def post_freeze_sealed_reads(self) -> int:
        """Alias returning `authorized_sealed_looks`."""
        return self.authorized_sealed_looks

    def durable_state_path(self) -> Path:
        return self.claim_dir / DURABLE_TWO_GATE_STATE_FILENAME

    def freeze_stage2_weights(self, weights_sha256: str) -> None:
        """Irreversibly lock Stage-2 model weights with a strict 64-hex SHA-256."""
        valid_sha = assert_strict_hex64(
            weights_sha256, field_name="frozen_weights_sha256"
        )
        if self.frozen:
            raise SealedEvalAccessViolationError(
                "Stage-2 weights are already frozen; re-freezing is forbidden!"
            )
        if self.role_bank_sha256s:
            Stage2FiveHashProvenance(
                p_enc_bank_sha256=self.role_bank_sha256s["P_enc"],
                d_kl_train_bank_sha256=self.role_bank_sha256s["D_kl_train"],
                d_kl_val_bank_sha256=self.role_bank_sha256s["D_kl_val"],
                d_eval_sealed_bank_sha256=self.eval_bank_sha256,
                frozen_weights_sha256=valid_sha,
            ).validate()
        self.frozen = True
        self.frozen_weights_sha256 = valid_sha

    def freeze_from_manifest(
        self,
        freeze_manifest: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Recompute & bind guard irreversibly to `Freeze-2A` or `Freeze-2B`."""
        if self.frozen:
            raise SealedEvalAccessViolationError(
                "Stage-2 guard is already frozen; re-freezing is forbidden!"
            )
        verified = verify_canonical_freeze_manifest(freeze_manifest)
        if self.bound_eval_bank_sha256 != verified["eval_bank_sha256"]:
            raise Stage2ContractViolationError(
                f"Guard eval_bank_sha256 ({self.bound_eval_bank_sha256}) != "
                f"freeze_manifest.eval_bank_sha256 ({verified['eval_bank_sha256']})!"
            )
        if self.role_bank_sha256s:
            five = Stage2FiveHashProvenance(
                p_enc_bank_sha256=self.role_bank_sha256s["P_enc"],
                d_kl_train_bank_sha256=self.role_bank_sha256s["D_kl_train"],
                d_kl_val_bank_sha256=self.role_bank_sha256s["D_kl_val"],
                d_eval_sealed_bank_sha256=self.eval_bank_sha256,
                frozen_weights_sha256=verified["frozen_weights_sha256"],
            )
            if five.combined_fit_bank_sha256() != verified["fit_bank_sha256"]:
                raise Stage2ContractViolationError(
                    "Guard role_bank_sha256s fit digest != manifest fit_bank_sha256!"
                )
        self._apply_verified_manifest_bindings(freeze_manifest, verified)
        self.frozen = True
        return verified

    def bind_chained_freeze_2b_manifest(
        self,
        freeze_2b_manifest: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Transition a `Freeze-2A`-bound guard cleanly to a chained `Freeze-2B`."""
        if not self.frozen or self.bound_freeze_phase != "freeze_2a":
            raise SealedEvalAccessViolationError(
                "bind_chained_freeze_2b_manifest requires a Freeze-2A-bound guard!"
            )
        verified_2b = verify_canonical_freeze_manifest(freeze_2b_manifest)
        if verified_2b["freeze_phase"] != "freeze_2b":
            raise Stage2ContractViolationError(
                "bind_chained_freeze_2b_manifest requires freeze_phase='freeze_2b'!"
            )
        if verified_2b["parent_freeze_2a_sha256"] != self.bound_freeze_2a_sha256:
            raise SealedEvalAccessViolationError(
                "Freeze-2B parent_freeze_2a_sha256 does not match guard Freeze-2A!"
            )
        if (
            verified_2b["eval_bank_sha256"] != self.bound_eval_bank_sha256
            or verified_2b["gold_test_payload_sha256"]
            != self.bound_gold_test_payload_sha256
            or verified_2b["fit_bank_sha256"] != self.bound_fit_bank_sha256
            or verified_2b["panel_schedule_sha256"] != self.bound_panel_schedule_sha256
            or verified_2b["grader_version_sha256"] != self.bound_grader_version_sha256
            or verified_2b["roster_contract_sha256"]
            != self.bound_roster_contract_sha256
        ):
            raise SealedEvalAccessViolationError(
                "Freeze-2B panel/fit/gold/grader/roster digest drift vs Freeze-2A!"
            )
        self._apply_verified_manifest_bindings(freeze_2b_manifest, verified_2b)
        return verified_2b

    def _apply_verified_manifest_bindings(
        self,
        freeze_manifest: Mapping[str, Any],
        verified: Mapping[str, Any],
    ) -> None:
        if self.structural_fixture_only is not freeze_manifest[
            "structural_fixture_only"
        ]:
            raise SealedEvalAccessViolationError("Guard fixture mode drift")
        if not self.structural_fixture_only:
            authority = _require_custodian(self.custodian)
            authority.require_record(self.claim_dir, freeze_manifest)
            self.bound_custodian_id = authority.custodian_id
        self.bound_study_id = str(verified["study_id"])
        self.bound_freeze_phase = str(verified["freeze_phase"])
        self.bound_pre_eval_freeze_sha256 = str(verified["pre_eval_freeze_sha256"])
        if verified["freeze_phase"] == "freeze_2a":
            self.bound_freeze_2a_sha256 = str(verified["pre_eval_freeze_sha256"])
        elif verified["freeze_phase"] == "freeze_2b":
            self.bound_freeze_2a_sha256 = str(verified["parent_freeze_2a_sha256"])
            self.bound_freeze_2b_sha256 = str(verified["pre_eval_freeze_sha256"])
        self.bound_gold_test_payload_sha256 = str(verified["gold_test_payload_sha256"])
        self.bound_sealed_panel_sha256 = str(verified["sealed_panel_sha256"])
        self.bound_fit_bank_sha256 = str(verified["fit_bank_sha256"])
        self.bound_panel_schedule_sha256 = str(verified["panel_schedule_sha256"])
        self.bound_grader_version_sha256 = str(verified["grader_version_sha256"])
        self.bound_roster_contract_sha256 = str(verified["roster_contract_sha256"])
        self.bound_role_module_sha256s = dict(verified["role_module_sha256s"])
        self.bound_arm_recipes_sha256 = dict(verified["arm_recipe_shas"])
        self.bound_arm_weights_sha256 = {
            **self.bound_arm_weights_sha256,
            **dict(verified["materialized_arm_weight_shas"]),
        }
        self.frozen_weights_sha256 = str(verified["frozen_weights_sha256"])
        self.bound_freeze_manifest = dict(freeze_manifest)

    def execute_slot_consume_once(self, spec: SlotConsumeSpec) -> dict[str, Any]:
        raise SealedEvalAccessViolationError("Direct slot/split access forbidden")

    def request_split(
        self,
        role: str,
        *,
        live_weights_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Authorize development splits only. Sealed access requires a gate."""
        if role not in STAGE2_FOUR_ROLES:
            raise Stage2ContractViolationError(f"Unknown split role: '{role}'")
        if role != "D_eval_sealed":
            self.allowed_pre_freeze_reads[role] += 1
            return {"authorized": True, "frozen": self.frozen, "role": role}
        if not self.frozen:
            self.pre_freeze_sealed_attempts += 1
        raise SealedEvalAccessViolationError("Direct slot/split access forbidden")

    def execute_consume_once_with_idempotent_cache(
        self,
        live_weights_digest_fn: Callable[[], str],
        runner_fn: Callable[[], dict[str, Any]],
        *,
        claim_identity_sha256: str | None = None,
    ) -> dict[str, Any]:
        raise SealedEvalAccessViolationError("Direct slot/split access forbidden")


def run_exact_cap_bucketed_generation(
    rows: Sequence[Mapping[str, Any]],
    generate_batch_fn: Callable[
        [list[PromptOnlyEvalRequest], int], Sequence[Mapping[str, Any]]
    ],
    *,
    tokenizer: Any,
    batch_size: int = 16,
    max_prompt_tokens: int = STAGE2_EVAL_PROMPT_TOKEN_BUDGET,
) -> dict[str, Any]:
    """Bucket prompt-only items by exact `max_new_tokens` and bind provenance."""
    if batch_size <= 0:
        raise Stage2ContractViolationError("batch_size must be positive.")
    if not rows:
        raise Stage2ContractViolationError("rows must be non-empty.")

    prompt_len_audit = verify_eval_bank_tokenizer_prompt_lengths(
        rows, tokenizer, max_prompt_tokens=max_prompt_tokens
    )
    canonical_metas: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    buckets: dict[int, list[int]] = {}
    for idx, meta in enumerate(prompt_len_audit["public_rows"]):
        if meta["item_id"] in seen_ids:
            raise Stage2ContractViolationError(
                f"Duplicate item_id '{meta['item_id']}' in eval schedule!"
            )
        seen_ids.add(meta["item_id"])
        ids = prompt_len_audit["input_ids"][idx]
        meta["input_ids"] = ids
        meta["rendered_input_ids_sha256"] = hashlib.sha256(
            _canonical_bytes(ids)
        ).hexdigest()
        meta["tokenizer_sha256"] = prompt_len_audit["tokenizer_sha256"]
        canonical_metas.append(meta)
        buckets.setdefault(meta["max_new_tokens"], []).append(idx)

    scattered_outputs: list[dict[str, Any] | None] = [None] * len(canonical_metas)
    batch_audit: list[dict[str, Any]] = []

    for cap in sorted(buckets.keys()):
        bucket_indices = buckets[cap]
        for start in range(0, len(bucket_indices), batch_size):
            slice_indices = bucket_indices[start : start + batch_size]
            prompt_only_batch = [
                PromptOnlyEvalRequest(
                    input_ids=canonical_metas[i]["input_ids"],
                    public_prompt_sha256=canonical_metas[i]["public_prompt_sha256"],
                    tokenizer_sha256=canonical_metas[i]["tokenizer_sha256"],
                    rendered_input_ids_sha256=canonical_metas[i][
                        "rendered_input_ids_sha256"
                    ],
                    item_id=canonical_metas[i]["item_id"],
                    sub_benchmark=canonical_metas[i]["sub_benchmark"],
                    prompt=canonical_metas[i]["prompt"],
                    prompt_sha256=canonical_metas[i]["prompt_sha256"],
                    max_new_tokens=canonical_metas[i]["max_new_tokens"],
                )
                for i in slice_indices
            ]
            gen_results = generate_batch_fn(prompt_only_batch, cap)
            if len(gen_results) != len(prompt_only_batch):
                raise Stage2ContractViolationError(
                    f"Generator returned {len(gen_results)} rows "
                    f"for batch of {len(prompt_only_batch)}"
                )
            for sched_idx, res in zip(slice_indices, gen_results, strict=True):
                scattered_outputs[sched_idx] = _bind_and_validate_generated_row(
                    canonical_metas[sched_idx], res, cap
                )
            batch_audit.append(
                {
                    "batch_size": len(prompt_only_batch),
                    "distinct_caps_in_batch": 1,
                    "exact_cap": cap,
                }
            )

    if any(item is None for item in scattered_outputs):
        raise Stage2ContractViolationError(
            "Incomplete generation scatter across frozen schedule!"
        )
    ordered_outputs = [item for item in scattered_outputs if item is not None]

    return {
        "batch_count": len(batch_audit),
        "batch_size_configured": batch_size,
        "distinct_cap_buckets": sorted(buckets.keys()),
        "max_observed_prompt_tokens": prompt_len_audit["max_observed_prompt_tokens"],
        "overage_count": 0,
        "outputs": ordered_outputs,
        "prompt_only_whitelisted_input_enforced": True,
        "total_rows": len(ordered_outputs),
    }


def _verify_submitted_cap_and_response(
    submitted_row: Mapping[str, Any],
    item_id: str,
    cap: int,
) -> tuple[str, int]:
    """Verify `max_new_tokens`, optional `declared_cap` alias, text, & token count."""
    sub_cap = submitted_row.get("max_new_tokens")
    if isinstance(sub_cap, bool) or not isinstance(sub_cap, int) or sub_cap != cap:
        raise Stage2ContractViolationError(
            f"Missing or mismatched max_new_tokens on '{item_id}': "
            f"{sub_cap!r} != {cap}"
        )
    for alias_key in ("declared_cap", "cap_max_new_tokens"):
        if alias_key in submitted_row:
            alias_val = submitted_row[alias_key]
            if (
                isinstance(alias_val, bool)
                or not isinstance(alias_val, int)
                or alias_val != cap
            ):
                raise Stage2ContractViolationError(
                    f"Conflicting {alias_key}={alias_val!r} != "
                    f"max_new_tokens={cap} on '{item_id}'!"
                )

    raw_text = submitted_row.get("response_text")
    if not isinstance(raw_text, str):
        raise Stage2ContractViolationError(
            f"Missing or non-str response_text on '{item_id}'!"
        )
    raw_toks = submitted_row.get("actual_generated_tokens")
    if isinstance(raw_toks, bool) or not isinstance(raw_toks, int):
        raise Stage2ContractViolationError(
            f"actual_generated_tokens must be int on '{item_id}', got {raw_toks!r}"
        )
    if raw_toks < 0 or raw_toks > cap:
        raise Stage2ContractViolationError(
            f"Token bound violation on '{item_id}': token cap breach "
            f"{raw_toks} not in [0, {cap}]"
        )
    return raw_text, raw_toks


def _verify_optional_rendered_input_ids(
    submitted_row: Mapping[str, Any],
    item_id: str,
    expected_ids_sha: str,
) -> list[int] | None:
    """Verify optional `rendered_input_ids` / `input_ids` SHA-256 and `<= 1024` cap."""
    verified_ids: list[int] | None = None
    for ids_key in ("rendered_input_ids", "input_ids"):
        if ids_key not in submitted_row:
            continue
        raw_ids = submitted_row[ids_key]
        if not _is_non_string_sequence(raw_ids):
            raise Stage2ContractViolationError(
                f"{ids_key} must be a sequence of int token IDs on '{item_id}', "
                f"got {type(raw_ids).__name__}"
            )
        if not raw_ids or len(raw_ids) > STAGE2_EVAL_PROMPT_TOKEN_BUDGET:
            raise Stage2ContractViolationError(
                f"{ids_key} length {len(raw_ids)} not in "
                f"[1, {STAGE2_EVAL_PROMPT_TOKEN_BUDGET}] on '{item_id}'"
            )
        tok_ids: list[int] = []
        for elem in raw_ids:
            if isinstance(elem, bool) or not isinstance(elem, int):
                raise Stage2ContractViolationError(
                    f"Non-integer token ID {elem!r} in {ids_key} on '{item_id}'"
                )
            tok_ids.append(elem)
        actual_sha = hashlib.sha256(_canonical_bytes(tok_ids)).hexdigest()
        if actual_sha != expected_ids_sha:
            raise Stage2ContractViolationError(
                f"{ids_key} SHA-256 mismatch on '{item_id}': "
                f"{actual_sha} != {expected_ids_sha}"
            )
        verified_ids = tok_ids
    return verified_ids


def _bind_and_validate_generated_row(
    frozen_meta: Mapping[str, Any],
    submitted_row: Mapping[str, Any],
    cap: int,
) -> dict[str, Any]:
    """Require explicit `(item_id, sub_benchmark, prompt_sha256, max_new_tokens)`."""
    if not isinstance(submitted_row, Mapping):
        raise Stage2ContractViolationError(
            f"Callback output must be a Mapping, got {type(submitted_row).__name__}"
        )
    item_id = str(frozen_meta["item_id"])
    recomputed_sha = compute_prompt_sha256(str(frozen_meta["prompt"]))
    if recomputed_sha != frozen_meta["prompt_sha256"] or int(
        frozen_meta["max_new_tokens"]
    ) != cap:
        raise Stage2ContractViolationError(
            f"Frozen schedule metadata invariant breach on '{item_id}'!"
        )
    expected_bench = str(frozen_meta["sub_benchmark"])

    if "item_id" not in submitted_row or str(submitted_row["item_id"]) != item_id:
        raise Stage2ContractViolationError(
            f"Missing or mismatched item_id in callback output: "
            f"{submitted_row.get('item_id')!r} != {item_id!r}"
        )
    sub_sha = assert_strict_hex64(
        str(submitted_row.get("prompt_sha256", "")),
        field_name=f"submitted:{item_id}:prompt_sha256",
    )
    if sub_sha != recomputed_sha:
        raise Stage2ContractViolationError(
            f"prompt_sha256 mismatch on '{item_id}': "
            f"{sub_sha} != {recomputed_sha}"
        )

    if (
        "sub_benchmark" not in submitted_row
        or str(submitted_row["sub_benchmark"]) != expected_bench
    ):
        raise Stage2ContractViolationError(
            f"wrong sub_benchmark on '{item_id}': "
            f"{submitted_row.get('sub_benchmark')!r} != {expected_bench!r}"
        )
    if (
        "benchmark_id" in submitted_row
        and str(submitted_row["benchmark_id"]) != expected_bench
    ):
        raise Stage2ContractViolationError(
            f"Mismatched benchmark_id on '{item_id}'!"
        )

    raw_text, raw_toks = _verify_submitted_cap_and_response(
        submitted_row, item_id, cap
    )
    binding: dict[str, Any] = {
        key: assert_strict_hex64(frozen_meta.get(key, ""), field_name=key)
        for key in ("tokenizer_sha256", "rendered_input_ids_sha256")
    }
    verified_ids = _verify_optional_rendered_input_ids(
        submitted_row, item_id, binding["rendered_input_ids_sha256"]
    )
    for key, value in binding.items():
        if key in submitted_row and submitted_row[key] != value:
            raise Stage2ContractViolationError(f"{key} mismatch on {item_id}")
    if verified_ids is not None and "rendered_input_ids" in submitted_row:
        binding["rendered_input_ids"] = verified_ids
    return {
        **binding,
        "public_prompt_sha256": recomputed_sha,
        "actual_generated_tokens": raw_toks,
        "item_id": item_id,
        "max_new_tokens": cap,
        "pillar": str(frozen_meta["pillar"]),
        "prompt_sha256": recomputed_sha,
        "response_text": raw_text,
        "sub_benchmark": expected_bench,
    }


TWO_CHAR_MIN_QUOTE_LEN = 2
TWO_RESPONSES_PART_COUNT = 2
MIN_CHOICE_LETTERS = 2
MAX_CHOICE_LETTERS = 26
DEFAULT_MMLU_PRO_CHOICES = 10
DEFAULT_ARC_CHOICES = 4
BBH_CHOICE_FALLBACK_COUNT = 18
MIN_BOOTSTRAP_DRAWS = 10
RATIONAL_DENOM_EPS = 1e-15
CODING_ITEM_SUBPROCESS_TIMEOUT_SEC = 4.0
CODING_SANDBOX_ADDRESS_SPACE_MIB = 768
CODING_SANDBOX_MIN_ADDRESS_SPACE_MIB = 128
CODING_SANDBOX_MAX_FILE_MIB = 8
CODING_SANDBOX_MAX_NPROC = 64
CODING_SANDBOX_MIN_NPROC = 8
CODING_SANDBOX_BYTES_PER_MIB = 1024 * 1024
CODING_PARALLEL_SUBPROCESS_WORKERS = 4
PINNED_STAGE1_LANGDETECT_VERSION = "1.0.9"
_BLOCKED_NETWORK_AUDIT_EVENTS: tuple[str, ...] = (
    "socket.connect",
    "socket.bind",
    "socket.sendto",
    "socket.sendmsg",
    "socket.getaddrinfo",
    "socket.gethostbyname",
)
_SANDBOX_SANITIZED_ENV: Mapping[str, str] = MappingProxyType(
    {
        "LC_ALL": "C.UTF-8",
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONNOUSERSITE": "1",
    }
)


@dataclass(frozen=True)
class CodingSandboxConfig:
    """Bounded POSIX `setrlimit` & timeout settings matching Stage-1 `2d420a4`."""

    timeout_sec: float = CODING_ITEM_SUBPROCESS_TIMEOUT_SEC
    address_space_mb: int = CODING_SANDBOX_ADDRESS_SPACE_MIB
    max_file_mb: int = CODING_SANDBOX_MAX_FILE_MIB
    max_nproc: int = CODING_SANDBOX_MAX_NPROC


_CODING_EXEC_RESULT_CACHE: dict[str, int] = {}


def _build_rlimit_runner_bootstrap_code(
    target_script_name: str,
    *,
    cpu_seconds: int,
    sandbox: CodingSandboxConfig,
) -> str:
    """Build Stage-1-parity `_rlimit_runner.py` (POSIX rlimits + net audit hook)."""
    addr_bytes = (
        max(CODING_SANDBOX_MIN_ADDRESS_SPACE_MIB, int(sandbox.address_space_mb))
        * CODING_SANDBOX_BYTES_PER_MIB
    )
    fsize_bytes = max(1, int(sandbox.max_file_mb)) * CODING_SANDBOX_BYTES_PER_MIB
    nproc_lim = max(CODING_SANDBOX_MIN_NPROC, int(sandbox.max_nproc))
    blocked_literal = repr(_BLOCKED_NETWORK_AUDIT_EVENTS)
    return (
        "import sys as _sys\n"
        "try:\n"
        "    import resource as _res\n"
        "except ImportError:\n"
        "    _res = None\n"
        "if _res is not None:\n"
        "    def _clamp(rid, s_t, h_t):\n"
        "        try:\n"
        "            _cs, ch = _res.getrlimit(rid)\n"
        "            eh = (\n"
        "                min(h_t, ch)\n"
        "                if (ch != _res.RLIM_INFINITY and ch > 0)\n"
        "                else h_t\n"
        "            )\n"
        "            _res.setrlimit(rid, (min(s_t, eh), eh))\n"
        "        except (OSError, ValueError):\n"
        "            pass\n"
        f"    _clamp(_res.RLIMIT_CPU, {int(cpu_seconds)}, {int(cpu_seconds) + 1})\n"
        f"    _clamp(_res.RLIMIT_AS, {addr_bytes}, {addr_bytes})\n"
        f"    _clamp(_res.RLIMIT_FSIZE, {fsize_bytes}, {fsize_bytes})\n"
        "    if hasattr(_res, 'RLIMIT_NPROC'):\n"
        f"        _clamp(_res.RLIMIT_NPROC, {nproc_lim}, {nproc_lim})\n"
        f"_blocked_net = frozenset({blocked_literal})\n"
        "def _net_audit_hook(event, _args):\n"
        "    if event in _blocked_net:\n"
        "        raise PermissionError(f'Outbound network blocked: {event}')\n"
        "_sys.addaudithook(_net_audit_hook)\n"
        f"with open({target_script_name!r}, 'rb') as _f:\n"
        "    _src = _f.read()\n"
        f"_g = {{'__name__': '__main__', '__file__': {target_script_name!r}}}\n"
        f"exec(compile(_src, {target_script_name!r}, 'exec'), _g, _g)\n"
    )


def _extract_python_code_block(response_text: str) -> str:
    """Stage-1 2d420a4 first fence, including its exact whitespace rules."""
    match = re.search(
        r"```(?:python)?\s*(.*?)```", response_text, flags=re.DOTALL | re.IGNORECASE
    )
    return match.group(1) if match else response_text


def assemble_candidate_code_with_prefix(
    response_text: str,
    prefix_code: str = "",
) -> str:
    body = _extract_python_code_block(response_text)
    return prefix_code + body if "def " not in body else body


def _normalized_lines(value: str) -> list[str]:
    return [line.rstrip() for line in value.strip().splitlines()]


def _build_assertion_test_harness_code(
    canonical_payload: Mapping[str, Any],
) -> str:
    """Assemble Stage-1 assertion harness appended after candidate `solution.py`."""
    if canonical_payload["harness_mode"] == "test_code":
        return str(canonical_payload["test_code"])
    assertions_src = "\n".join(str(stmt) for stmt in canonical_payload["assertions"])
    setup_src = str(canonical_payload.get("setup_code", ""))
    return f"{setup_src}\n{assertions_src}" if setup_src.strip() else assertions_src


def execute_python_code_sandboxed(
    candidate_code: str,
    test_harness_code: str = "",
    *,
    stdin_text: str | None = None,
    expected_stdout: str | None = None,
    sandbox: CodingSandboxConfig | None = None,
) -> dict[str, Any]:
    """Run untrusted Python `solution.py` via Stage-1 `_rlimit_runner.py` parity."""
    cfg = sandbox or CodingSandboxConfig()
    full_script = (
        f"{candidate_code}\n\n{test_harness_code}\n"
        if test_harness_code
        else candidate_code
    )
    cpu_lim = max(1, math.ceil(float(cfg.timeout_sec)) + 1)
    bootstrap_src = _build_rlimit_runner_bootstrap_code(
        "solution.py", cpu_seconds=cpu_lim, sandbox=cfg
    )
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="muat_code_sbx_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        (tmp_path / "solution.py").write_text(full_script, encoding="utf-8")
        runner_path = tmp_path / "_rlimit_runner.py"
        runner_path.write_text(bootstrap_src, encoding="utf-8")
        proc = subprocess.Popen(
            [sys.executable, "-I", "-B", str(runner_path)],
            cwd=tmp_dir,
            env=dict(_SANDBOX_SANITIZED_ENV),
            stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        try:
            out_bytes, err_bytes = proc.communicate(
                input=stdin_text.encode("utf-8") if stdin_text is not None else None,
                timeout=float(cfg.timeout_sec),
            )
        except subprocess.TimeoutExpired:
            _kill_process_group_quietly(proc)
            return {
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "passed": False,
                "returncode": -9,
                "stderr_tail": "TIMEOUT_KILLED_PROCESS_GROUP",
                "timed_out": True,
            }
        finally:
            _kill_process_group_quietly(proc)
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None:
                    with contextlib.suppress(OSError):
                        pipe.close()

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if proc.returncode != 0:
            err_tail = err_bytes.decode("utf-8", errors="replace")[-400:]
            return {
                "elapsed_ms": elapsed_ms,
                "passed": False,
                "returncode": int(proc.returncode),
                "stderr_tail": err_tail,
                "timed_out": False,
            }
        if expected_stdout is not None:
            try:
                out_txt = out_bytes.decode("utf-8")
            except UnicodeDecodeError:
                return {
                    "elapsed_ms": elapsed_ms,
                    "passed": False,
                    "returncode": 0,
                    "stdout_matched": False,
                    "timed_out": False,
                }
            matched = _normalized_lines(out_txt) == _normalized_lines(expected_stdout)
            return {
                "elapsed_ms": elapsed_ms,
                "passed": matched,
                "returncode": 0,
                "stdout_matched": matched,
                "timed_out": False,
            }
        return {
            "elapsed_ms": elapsed_ms,
            "passed": True,
            "returncode": 0,
            "timed_out": False,
        }


def _prepare_coding_exec_job(
    frozen_item: Mapping[str, Any],
    submitted_row: Mapping[str, Any],
) -> tuple[str, str, dict[str, Any]] | None:
    """Validate coding harness fail-closed; return `(digest, code, payload)`."""
    iid = str(frozen_item.get("item_id", ""))
    sb = canonicalize_aa_mirror_subbenchmark_name(
        str(frozen_item.get("sub_benchmark", frozen_item.get("benchmark_id", "")))
    )
    raw_tests = (
        frozen_item["executable_tests"]
        if "executable_tests" in frozen_item
        else frozen_item.get("coding_harness")
    )
    canonical_payload = parse_and_validate_canonical_coding_test_payload(
        raw_tests, sub_benchmark=sb, item_id=iid
    )
    prefix_code = str(frozen_item.get("prefix_code", "") or "")
    code = assemble_candidate_code_with_prefix(
        str(submitted_row.get("response_text", "")),
        prefix_code=prefix_code if sb == "HumanEval-OfficialCheck-64" else "",
    )
    if not code or not code.strip():
        return None
    try:
        ast.parse(code)
    except SyntaxError:
        return None
    default_sbx = CodingSandboxConfig()
    runner_template = _build_rlimit_runner_bootstrap_code(
        "solution.py",
        cpu_seconds=max(1, math.ceil(float(default_sbx.timeout_sec)) + 1),
        sandbox=default_sbx,
    )
    digest = hashlib.sha256(
        json.dumps(
            {
                "code": code,
                "payload": canonical_payload,
                "runner_script": runner_template,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return digest, code, canonical_payload


def _execute_single_coding_item_subprocess(
    _digest: str,
    code: str,
    canonical_payload: Mapping[str, Any],
) -> int:
    """Run 1 coding item in Stage-1-parity `_rlimit_runner.py` subprocess(es)."""
    if canonical_payload["harness_mode"] == "stdin_stdout_cases":
        for case in canonical_payload["cases"]:
            res = execute_python_code_sandboxed(
                code,
                "",
                stdin_text=str(case["input"]),
                expected_stdout=str(case["output"]),
            )
            if not res["passed"]:
                return 0
        return 1
    test_harness_code = _build_assertion_test_harness_code(canonical_payload)
    res = execute_python_code_sandboxed(code, test_harness_code)
    return 1 if res["passed"] else 0


def _kill_process_group_quietly(proc: subprocess.Popen[Any]) -> None:
    """Terminate any lingering child processes in `proc`'s session group."""
    if proc.poll() is None:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=0.5)


def _execute_coding_jobs_isolated_per_item(
    jobs: Sequence[tuple[str, str, dict[str, Any]]],
) -> None:
    """Execute each uncached job in its OWN per-item `python -I` OS subprocess."""
    pending: dict[str, tuple[str, dict[str, Any]]] = {}
    for digest, code, payload in jobs:
        if digest not in _CODING_EXEC_RESULT_CACHE and digest not in pending:
            pending[digest] = (code, payload)
    if not pending:
        return
    if len(pending) == 1:
        only_digest, (only_code, only_payload) = next(iter(pending.items()))
        _CODING_EXEC_RESULT_CACHE[only_digest] = _execute_single_coding_item_subprocess(
            only_digest, only_code, only_payload
        )
        return
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=CODING_PARALLEL_SUBPROCESS_WORKERS
    ) as pool:
        fut_by_digest = {
            d: pool.submit(_execute_single_coding_item_subprocess, d, c, p)
            for d, (c, p) in pending.items()
        }
        for d, fut in fut_by_digest.items():
            _CODING_EXEC_RESULT_CACHE[d] = int(fut.result())


def grade_coding_submission_isolated_subprocess(
    frozen_item: Mapping[str, Any],
    submitted_row: Mapping[str, Any],
) -> float:
    """Execute 1 item's verified coding harness in its own isolated `python -I`."""
    job = _prepare_coding_exec_job(frozen_item, submitted_row)
    if job is None:
        return 0.0
    _execute_coding_jobs_isolated_per_item([job])
    sc_int = _CODING_EXEC_RESULT_CACHE.get(job[0], 0)
    return validate_strict_binary_item_score(sc_int, context="coding_item")


def default_deterministic_coding_grader(
    frozen_item: Mapping[str, Any],
    submitted_row: Mapping[str, Any],
) -> float:
    """Frozen builtin binary coding grader (`{0.0, 1.0}`, per-item `python -I`)."""
    return grade_coding_submission_isolated_subprocess(frozen_item, submitted_row)


def validate_strict_binary_item_score(raw: Any, *, context: str) -> float:
    """Enforce strict binary `{0, 1}` item score (`0.5`/`0.75`/`NaN`/`Inf` fail!)."""
    if isinstance(raw, bool):
        return 1.0 if raw else 0.0
    if not isinstance(raw, (int, float)):
        raise Stage2ContractViolationError(
            f"Binary item score for {context} must be bool/int/float in {{0, 1}}, "
            f"got {type(raw).__name__}"
        )
    val = float(raw)
    if not math.isfinite(val) or val not in (0.0, 1.0):
        raise Stage2ContractViolationError(
            f"Non-binary item grader score for {context} (strict {{0, 1}} required): "
            f"{raw!r}"
        )
    return 1.0 if val == 1.0 else 0.0


def _validate_finite_unit_score(raw: Any, *, context: str) -> float:
    """Convert `bool -> 1.0/0.0` and enforce finite mean score in `[0.0, 1.0]`."""
    if isinstance(raw, bool):
        return 1.0 if raw else 0.0
    if not isinstance(raw, (int, float)):
        raise Stage2ContractViolationError(
            f"Grader score for {context} must be bool/int/float, "
            f"got {type(raw).__name__}"
        )
    val = float(raw)
    if not math.isfinite(val) or val < 0.0 or val > 1.0:
        raise Stage2ContractViolationError(
            f"Non-finite or out-of-range [0.0, 1.0] grader score for {context}: "
            f"{raw!r}"
        )
    return val


def extract_boxed_or_final_answer(response_text: str) -> str:
    """Extract final `\\boxed{...}` (nested braces), `#### ...`, or `Answer:` span."""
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
        tail = response_text.rsplit("####", maxsplit=1)[-1]
        return tail.partition("\n")[0].strip()
    ans_matches = re.findall(
        r"(?:the\s+final\s+answer\s+is|the\s+answer\s+is|answer\s*:)\s*([^\n]+)",
        response_text,
        flags=re.IGNORECASE,
    )
    if ans_matches:
        return re.split(r"\.(?:\s+|$)", ans_matches[-1].strip(), maxsplit=1)[0].strip()
    nonempty_lines = [
        ln.strip() for ln in response_text.strip().splitlines() if ln.strip()
    ]
    return nonempty_lines[-1] if nonempty_lines else ""


def _normalize_symbolic_math_str(expr: str) -> str:
    s = expr.strip().strip("$").strip()
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
    s = s.replace(",", "").replace(" ", "")
    return s.removesuffix(".")


def _try_parse_rational_or_float(expr: str) -> float | None:
    clean = expr.strip().strip("()")
    if clean.endswith("%") and not clean.endswith("%%"):
        base = _try_parse_rational_or_float(clean[:-1])
        return (base / 100.0) if base is not None else None
    # Parse scientific notation before Fraction to avoid unbounded exponentiation.
    with contextlib.suppress(ValueError):
        return float(clean)
    with contextlib.suppress(ValueError, ZeroDivisionError):
        return float(fractions.Fraction(clean))
    m_div = re.fullmatch(
        r"\(?([+-]?\d+(?:\.\d+)?)\)?/\(?([+-]?\d+(?:\.\d+)?)\)?",
        expr,
    )
    if m_div:
        denom = float(m_div.group(2))
        if abs(denom) > RATIONAL_DENOM_EPS:
            return float(m_div.group(1)) / denom
    return None


def grade_science_math_response(
    response_text: str,
    ground_truth: str,
    *,
    rel_tol: float = 1e-4,
    abs_tol: float = 1e-4,
) -> bool:
    """Normalized symbolic/numeric answer grader (0 raw substring shortcuts!)."""
    gold_clean = ground_truth.strip()
    if not gold_clean or not response_text.strip():
        return False
    pred_raw = extract_boxed_or_final_answer(response_text)
    pred_norm = _normalize_symbolic_math_str(pred_raw)
    gold_norm = _normalize_symbolic_math_str(gold_clean)
    if not pred_norm or not gold_norm:
        return False
    try:
        p_val = _try_parse_rational_or_float(pred_norm)
        g_val = _try_parse_rational_or_float(gold_norm)
    except OverflowError:
        return False
    if any(v is not None and not math.isfinite(v) for v in (p_val, g_val)):
        return False
    if pred_norm.lower() == gold_norm.lower():
        return True
    return (
        p_val is not None and g_val is not None
        and math.isclose(p_val, g_val, rel_tol=rel_tol, abs_tol=abs_tol)
    )


def extract_single_multiple_choice_answer(
    response_text: str,
    valid_choices: Sequence[str] = tuple("ABCDEFGHIJ"),
    *,
    num_choices: int | None = None,
) -> str | None:
    """Extract at most ONE uppercase choice letter (0 bare prose letter matching!)."""
    eff_choices = (
        tuple(
            chr(ord("A") + i)
            for i in range(
                max(MIN_CHOICE_LETTERS, min(int(num_choices), MAX_CHOICE_LETTERS))
            )
        )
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
        r"(?i:(?:the\s+)?(?:final\s+answer|correct\s+answer|correct\s+option|"
        r"correct\s+choice)|(?:the\s+)(?:answer|option|choice)|"
        r"(?:^|[\n.;])\s*(?:answer|option|choice))"
    )
    tier1_hits: list[tuple[int, str]] = [
        (m_box.end(), m_box.group(1))
        for m_box in re.finditer(
            rf"\\boxed\{{\s*(?:\\text\{{|\\mathrm\{{|\\textbf\{{)?\s*"
            rf"\(?([{allowed}])\)?\s*\}}?\s*\}}",
            response_text,
        )
    ]
    for m_cue_paren in re.finditer(
        rf"{cue_prefix}\s*(?:(?i:is)|:|=)\s*(?:\*\*|__|\*)?\s*"
        rf"(?:\(([{allowed}])\)|\[([{allowed}])\])\s*(?:\*\*|__|\*)?",
        response_text,
    ):
        letter = m_cue_paren.group(1) or m_cue_paren.group(2)
        if letter:
            tier1_hits.append((m_cue_paren.end(), letter))
    tier1_hits.extend(
        (m_cue_bare.end(), m_cue_bare.group(1))
        for m_cue_bare in re.finditer(
            rf"{cue_prefix}\s*(?:(?i:is)|:|=)\s*(?:\*\*|__|\*)?\s*([{allowed}])"
            r"(?:\*\*|__|\*)?(?=\s*(?:$|\n|[.!?;](?:\s|$)|[-\u2014:]\s|\())",
            response_text,
        )
    )
    if tier1_hits:
        tier1_hits.sort(key=lambda pair: pair[0])
        return tier1_hits[-1][1]

    nonempty_lines = [ln for ln in response_text.strip().splitlines() if ln.strip()]
    if nonempty_lines:
        m_line = re.fullmatch(
            rf"\s*(?:\*\*|__|\*)?(?:\(([{allowed}])\)|\[([{allowed}])\]|"
            rf"([{allowed}])[.)]?)(?:\*\*|__|\*)?\s*",
            nonempty_lines[-1],
        )
        if m_line:
            return m_line.group(1) or m_line.group(2) or m_line.group(3)

    m_paren = re.findall(rf"\(([{allowed}])\)", response_text)
    return m_paren[-1] if m_paren else None


def grade_multiple_choice_response(
    response_text: str,
    correct_letter: str,
    *,
    num_choices: int = DEFAULT_MMLU_PRO_CHOICES,
    option_domain: Sequence[str] | None = None,
) -> bool:
    """Grade multiple-choice response via explicit `option_domain` parser."""
    valid_choices = (
        tuple(str(c).strip().upper() for c in option_domain)
        if option_domain is not None
        else tuple(
            chr(ord("A") + i)
            for i in range(
                max(MIN_CHOICE_LETTERS, min(int(num_choices), MAX_CHOICE_LETTERS))
            )
        )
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
    if rel in {"at least", ">=", "gte"}:
        return actual >= target
    if rel in {"less than", "<", "lt"}:
        return actual < target
    if rel in {"at most", "<=", "lte"}:
        return actual <= target
    if rel in {"more than", ">", "gt"}:
        return actual > target
    return actual == target


_LATIN_STOPWORDS_BY_ISO639_1: dict[str, frozenset[str]] = {
    "de": frozenset(
        {
            "der",
            "die",
            "das",
            "und",
            "ist",
            "nicht",
            "mit",
            "auf",
            "für",
            "ein",
            "eine",
        }
    ),
    "en": frozenset(
        {
            "the",
            "and",
            "is",
            "are",
            "with",
            "this",
            "that",
            "from",
            "have",
            "for",
            "not",
        }
    ),
    "es": frozenset(
        {
            "el",
            "la",
            "los",
            "las",
            "que",
            "con",
            "para",
            "una",
            "por",
            "como",
            "pero",
        }
    ),
    "fi": frozenset(
        {"ja", "on", "ei", "että", "kuin", "mutta", "kanssa", "tämä", "ovat"}
    ),
    "fr": frozenset(
        {
            "le",
            "la",
            "les",
            "des",
            "une",
            "est",
            "dans",
            "pour",
            "avec",
            "sur",
            "pas",
            "voici",
        }
    ),
    "id": frozenset(
        {"yang", "dan", "di", "ini", "itu", "untuk", "dengan", "tidak", "dari"}
    ),
    "it": frozenset(
        {"il", "lo", "gli", "che", "con", "per", "una", "sono", "della", "questo"}
    ),
    "nl": frozenset(
        {
            "de",
            "het",
            "een",
            "van",
            "en",
            "in",
            "is",
            "dat",
            "niet",
            "met",
            "voor",
        }
    ),
    "pl": frozenset(
        {"jest", "nie", "się", "oraz", "jak", "dla", "czy", "tego", "przez"}
    ),
    "pt": frozenset(
        {"os", "as", "que", "com", "para", "uma", "por", "não", "mais", "como"}
    ),
    "sv": frozenset(
        {"och", "att", "det", "som", "är", "för", "på", "med", "inte", "till"}
    ),
    "tr": frozenset(
        {"ve", "bir", "bu", "için", "ile", "olan", "değil", "gibi", "daha"}
    ),
    "vi": frozenset(
        {"của", "và", "các", "trong", "cho", "với", "không", "được", "này"}
    ),
}

_STAGE1_PRE_ARABIC_SCRIPT_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"[\u3040-\u30ff]", "ja"),
    (r"[\uac00-\ud7af]", "ko"),
    (r"[\u4e00-\u9fff]", "zh"),
    (r"[\u0e00-\u0e7f]", "th"),
)
_STAGE1_POST_ARABIC_PRE_LD_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"[\u0590-\u05ff]", "he"),
    (r"[\u0370-\u03ff]", "el"),
    (r"[\u0980-\u09ff]", "bn"),
)
_STAGE1_POST_LANGDETECT_SCRIPT_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"[\u0900-\u097f]", "hi"),
    (r"[\u0400-\u04ff]", "ru"),
)


def _match_stage1_pre_langdetect_script(stripped: str) -> str:
    """Match Stage-1 (`2d420a4` L11211-11228) script fast-checks (`bn`/`fa`/`ar`)."""
    for pat, code in _STAGE1_PRE_ARABIC_SCRIPT_PATTERNS:
        if re.search(pat, stripped):
            return code
    if re.search(r"[\u0600-\u06ff]", stripped):
        return "fa" if re.search(r"[پچژگ]", stripped) else "ar"
    for pat, code in _STAGE1_POST_ARABIC_PRE_LD_PATTERNS:
        if re.search(pat, stripped):
            return code
    return ""


def _run_pinned_langdetect_seed0(stripped: str) -> str:
    """Run Stage-1 (`2d420a4` L11230-11245) `langdetect==1.0.9` with `seed=0`."""
    DetectorFactory.seed = 0
    try:
        detected_code = str(detect(stripped)).strip().lower()
    except (LangDetectException, ValueError):
        return ""
    if not detected_code:
        return ""
    if detected_code.startswith("zh"):
        return "zh"
    return detected_code.split("-", maxsplit=1)[0]


def _detect_iso639_1_language_deterministic(text: str) -> str:
    """Exact Stage-1 (`2d420a4` L11205-11264) ISO-639-1 (`langdetect==1.0.9`)."""
    stripped = text.strip()
    if not stripped:
        return ""
    pre_hit = _match_stage1_pre_langdetect_script(stripped)
    if pre_hit:
        return pre_hit
    ld_hit = _run_pinned_langdetect_seed0(stripped)
    if ld_hit:
        return ld_hit
    for pat, code in _STAGE1_POST_LANGDETECT_SCRIPT_PATTERNS:
        if re.search(pat, stripped):
            return code
    toks = [t.lower() for t in re.findall(r"[^\W\d_]+", stripped, flags=re.UNICODE)]
    if not toks:
        return ""
    best_lang = ""
    best_hits = 0
    for lang_code, stop_set in sorted(_LATIN_STOPWORDS_BY_ISO639_1.items()):
        hits = sum(1 for tok in toks if tok in stop_set)
        if hits > best_hits:
            best_hits = hits
            best_lang = lang_code
    return best_lang


@dataclass(frozen=True)
class _IfevalTextContext:
    """Pre-tokenized response text views for deterministic IFEval rule handlers."""

    text: str
    words: tuple[str, ...]
    sentences: tuple[str, ...]
    paragraphs: tuple[str, ...]


def _ifeval_json_format(ctx: _IfevalTextContext, _kw: Mapping[str, Any]) -> bool:
    clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", ctx.text.strip())
    if not clean:
        return False
    try:
        json.loads(clean)
    except json.JSONDecodeError:
        return False
    return True


def _ifeval_multiple_sections(ctx: _IfevalTextContext, kw: Mapping[str, Any]) -> bool:
    splitter = str(kw.get("section_spliter", "SECTION")).strip()
    num_sec = int(kw.get("num_sections", 1))
    n_found = len(
        re.findall(
            rf"(?im)^\s*(?:#+\s*)?{re.escape(splitter)}\s*\d+\b",
            ctx.text,
        )
    )
    if n_found == 0 and splitter:
        n_found = len(
            re.findall(
                rf"\b{re.escape(splitter)}\s*\d*\b",
                ctx.text,
                flags=re.IGNORECASE,
            )
        )
    return n_found >= num_sec


def _ifeval_nth_para_first_word(
    ctx: _IfevalTextContext,
    kw: Mapping[str, Any],
) -> bool:
    num_p = int(kw.get("num_paragraphs", 1))
    nth_p = int(kw.get("nth_paragraph", 1))
    first_w = str(kw.get("first_word", "")).strip().lower()
    if len(ctx.paragraphs) != num_p or not (1 <= nth_p <= len(ctx.paragraphs)):
        return False
    p_words = re.findall(r"\b\w+\b", ctx.paragraphs[nth_p - 1])
    return bool(p_words) and p_words[0].lower() == first_w


def _ifeval_quotation_wrap(ctx: _IfevalTextContext, _kw: Mapping[str, Any]) -> bool:
    stripped = ctx.text.strip()
    return (
        len(stripped) >= TWO_CHAR_MIN_QUOTE_LEN
        and stripped.startswith('"')
        and stripped.endswith('"')
    )


def _ifeval_two_responses(ctx: _IfevalTextContext, _kw: Mapping[str, Any]) -> bool:
    parts = [p.strip() for p in ctx.text.split("******") if p.strip()]
    return len(parts) == TWO_RESPONSES_PART_COUNT and parts[0] != parts[1]


IfevalHandlerFn = Callable[[_IfevalTextContext, Mapping[str, Any]], bool]


def _build_ifeval_rule_handlers() -> dict[str, IfevalHandlerFn]:
    """Return all 25 Stage-1 (`2d420a4` L11158-11433) official IFEval rule handlers."""
    return {
        "change_case:capital_word_frequency": lambda ctx, kw: _compare_ifeval_relation(
            sum(1 for w in ctx.words if any(c.isalpha() for c in w) and w.isupper()),
            int(kw.get("capital_frequency", 1)),
            str(kw.get("capital_relation", "at least")),
        ),
        "change_case:english_capital": lambda ctx, _kw: bool(
            [c for c in ctx.text if c.isalpha()]
        )
        and all(c.isupper() for c in ctx.text if c.isalpha()),
        "change_case:english_lowercase": lambda ctx, _kw: bool(
            [c for c in ctx.text if c.isalpha()]
        )
        and all(c.islower() for c in ctx.text if c.isalpha()),
        "combination:repeat_prompt": lambda ctx, kw: bool(
            str(kw.get("prompt_to_repeat", "")).strip()
        )
        and ctx.text.strip()
        .lower()
        .startswith(str(kw.get("prompt_to_repeat", "")).strip().lower()),
        "combination:two_responses": _ifeval_two_responses,
        "detectable_content:number_placeholders": lambda ctx, kw: (
            len(re.findall(r"\[[^\[\]\n]+\]", ctx.text))
            >= int(kw.get("num_placeholders", 1))
        ),
        "detectable_content:postscript": lambda ctx, kw: (
            str(kw.get("postscript_marker", "P.S.")).lower() in ctx.text.lower()
        ),
        "detectable_format:constrained_response": lambda ctx, _kw: any(
            phrase in ctx.text.strip().lower()
            for phrase in (
                "my answer is yes.",
                "my answer is no.",
                "my answer is maybe.",
            )
        ),
        "detectable_format:json_format": _ifeval_json_format,
        "detectable_format:multiple_sections": _ifeval_multiple_sections,
        "detectable_format:number_bullet_lists": lambda ctx, kw: (
            _compare_ifeval_relation(
                len(re.findall(r"(?m)^\s*(?:\*|-)\s+\S+", ctx.text)),
                int(kw.get("num_bullets", 1)),
                str(kw.get("relation", "at least")),
            )
        ),
        "detectable_format:number_highlighted_sections": lambda ctx, kw: (
            len(re.findall(r"\*[^*\n]+\*", ctx.text))
            >= int(kw.get("num_highlights", 1))
        ),
        "detectable_format:title": lambda ctx, _kw: bool(
            re.search(r"<<[^<>]+>>", ctx.text)
        ),
        "keywords:existence": lambda ctx, kw: all(
            str(w).lower() in ctx.text.lower() for w in (kw.get("keywords") or ())
        ),
        "keywords:forbidden_words": lambda ctx, kw: all(
            str(w).lower() not in {tok.lower() for tok in ctx.words}
            and str(w).lower() not in ctx.text.lower()
            for w in (kw.get("forbidden_words") or ())
        ),
        "keywords:frequency": lambda ctx, kw: _compare_ifeval_relation(
            sum(
                1
                for w in ctx.words
                if w.lower() == str(kw.get("keyword", "")).lower()
            ),
            int(kw.get("frequency", 1)),
            str(kw.get("relation", "at least")),
        ),
        "keywords:letter_frequency": lambda ctx, kw: _compare_ifeval_relation(
            ctx.text.lower().count(
                str(kw.get("let_kv") or kw.get("letter", "a")).lower()
            ),
            int(kw.get("let_frequency", 1)),
            str(kw.get("let_relation", "at least")),
        ),
        "language:response_language": lambda ctx, kw: bool(
            str(kw.get("language", "")).strip()
        )
        and _detect_iso639_1_language_deterministic(ctx.text)
        == str(kw.get("language", "")).strip().lower().split("-", maxsplit=1)[0],
        "length_constraints:nth_paragraph_first_word": _ifeval_nth_para_first_word,
        "length_constraints:number_paragraphs": lambda ctx, kw: (
            len(ctx.paragraphs) == int(kw.get("num_paragraphs", 1))
        ),
        "length_constraints:number_sentences": lambda ctx, kw: (
            _compare_ifeval_relation(
                len(ctx.sentences),
                int(kw.get("num_sentences", 1)),
                str(kw.get("relation", "at least")),
            )
        ),
        "length_constraints:number_words": lambda ctx, kw: _compare_ifeval_relation(
            len(ctx.words),
            int(kw.get("num_words", 1)),
            str(kw.get("relation", "at least")),
        ),
        "punctuation:no_comma": lambda ctx, _kw: "," not in ctx.text,
        "startend:end_checker": lambda ctx, kw: bool(
            str(kw.get("end_phrase", "")).strip()
        )
        and ctx.text.strip().endswith(str(kw.get("end_phrase", "")).strip()),
        "startend:quotation": _ifeval_quotation_wrap,
    }


_IFEVAL_RULE_HANDLERS: dict[str, IfevalHandlerFn] = _build_ifeval_rule_handlers()

SUPPORTED_IFEVAL_INSTRUCTION_IDS: frozenset[str] = frozenset(
    _IFEVAL_RULE_HANDLERS.keys()
)


def verify_ifeval_runtime_dependency_fingerprint() -> dict[str, Any]:
    """Verify `langdetect==1.0.9` runtime pin & export canonical IFEval table digest."""
    try:
        runtime_ver = importlib.metadata.version("langdetect")
    except importlib.metadata.PackageNotFoundError as exc:
        raise Stage2ContractViolationError(
            f"Missing pinned langdetect=={PINNED_STAGE1_LANGDETECT_VERSION} runtime!"
        ) from exc
    if runtime_ver != PINNED_STAGE1_LANGDETECT_VERSION:
        raise Stage2ContractViolationError(
            f"langdetect version drift: installed {runtime_ver!r} != pinned "
            f"{PINNED_STAGE1_LANGDETECT_VERSION!r} (Stage-1 2d420a4 parity broken)!"
        )
    stopwords_doc = {
        k: sorted(v) for k, v in sorted(_LATIN_STOPWORDS_BY_ISO639_1.items())
    }
    tables_doc = {
        "detector_factory_seed": 0,
        "langdetect_pinned_version": PINNED_STAGE1_LANGDETECT_VERSION,
        "langdetect_runtime_version": runtime_ver,
        "latin_stopwords_by_iso639_1": stopwords_doc,
        "post_arabic_pre_ld_patterns": [
            list(p) for p in _STAGE1_POST_ARABIC_PRE_LD_PATTERNS
        ],
        "post_langdetect_script_patterns": [
            list(p) for p in _STAGE1_POST_LANGDETECT_SCRIPT_PATTERNS
        ],
        "pre_arabic_script_patterns": [
            list(p) for p in _STAGE1_PRE_ARABIC_SCRIPT_PATTERNS
        ],
        "supported_instruction_ids": sorted(SUPPORTED_IFEVAL_INSTRUCTION_IDS),
    }
    table_bytes = json.dumps(
        tables_doc, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return {
        "ifeval_tables_sha256": hashlib.sha256(table_bytes).hexdigest(),
        "langdetect_pinned_version": PINNED_STAGE1_LANGDETECT_VERSION,
        "langdetect_runtime_version": runtime_ver,
        "supported_rule_count": len(SUPPORTED_IFEVAL_INSTRUCTION_IDS),
    }


def is_ifeval_item_fully_supported(instruction_id_list: Sequence[str]) -> bool:
    """Return True iff every IFEval `instruction_id` matches Stage-1's 25 rules."""
    cleaned = [
        str(x).strip().lower() for x in instruction_id_list if str(x).strip()
    ]
    return bool(cleaned) and all(
        iid in SUPPORTED_IFEVAL_INSTRUCTION_IDS for iid in cleaned
    )


def evaluate_ifeval_constraints(
    response_text: str,
    instruction_id_list: Sequence[str],
    kwargs_list: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Exact Stage-1 (`2d420a4` L11272-11441) deterministic 25-rule IFEval checker."""
    if not instruction_id_list:
        raise Stage2ContractViolationError(
            "IFEval instruction_id_list must be non-empty!"
        )
    if len(instruction_id_list) != len(kwargs_list):
        raise Stage2ContractViolationError(
            "IFEval instruction_id_list and kwargs_list lengths differ!"
        )

    ctx = _IfevalTextContext(
        text=response_text,
        words=tuple(re.findall(r"\b\w+\b", response_text)),
        sentences=tuple(
            s.strip()
            for s in re.split(r"[.!?]+", response_text.strip())
            if s.strip()
        ),
        paragraphs=tuple(
            p.strip()
            for p in re.split(r"\n\s*\*\*\*\s*\n|\n\n+", response_text.strip())
            if p.strip()
        ),
    )
    per_inst: list[bool] = []
    for inst_raw, kw_raw in zip(instruction_id_list, kwargs_list, strict=True):
        iid = str(inst_raw).strip().lower()
        handler = _IFEVAL_RULE_HANDLERS.get(iid)
        if handler is None:
            raise Stage2ContractViolationError(
                f"Unsupported IFEval instruction_id {inst_raw!r} (fail-closed)!"
            )
        clean_kw = {k: v for k, v in dict(kw_raw or {}).items() if v is not None}
        per_inst.append(bool(handler(ctx, clean_kw)))

    return {
        "instruction_level_acc": (
            float(sum(per_inst)) / float(len(per_inst)) if per_inst else 0.0
        ),
        "per_instruction_passed": per_inst,
        "prompt_level_strict_passed": bool(per_inst) and all(per_inst),
        "scorable": True,
    }


def _grade_bbh_paren_choice(
    response_text: str,
    pred_raw: str,
    pred_clean: str,
    gold: str,
) -> bool:
    """Grade parenthesized BBH choice target `(A)`..`(Z)`."""
    letter = gold.strip("()").upper()
    if re.fullmatch(rf"\(?{re.escape(letter)}\)?", pred_clean.upper()):
        return True
    m_pred_paren = re.findall(r"\(([A-Z])\)", pred_raw.upper())
    if m_pred_paren:
        return m_pred_paren[-1] == letter
    return grade_multiple_choice_response(
        response_text, letter, num_choices=BBH_CHOICE_FALLBACK_COUNT
    )


def _grade_bbh_numeric(pred_clean: str, gold: str) -> bool:
    """Grade exact numeric BBH target via rational/token boundary comparison."""
    num_tokens = re.findall(
        r"(?<![A-Za-z0-9_.\-+])[+-]?\d+(?:\.\d+)?(?![A-Za-z0-9_.])",
        pred_clean,
    )
    if not num_tokens:
        return False
    try:
        return fractions.Fraction(num_tokens[-1]) == fractions.Fraction(gold)
    except ValueError:
        return num_tokens[-1] == gold


def _grade_bbh_choice_or_number(
    response_text: str,
    pred_raw: str,
    pred_clean: str,
    gold: str,
) -> bool | None:
    """Dispatch parenthesized `(A)` options or numeric BBH targets; else `None`."""
    if re.fullmatch(r"\([A-Z]\)", gold.upper()):
        return _grade_bbh_paren_choice(response_text, pred_raw, pred_clean, gold)
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", gold):
        return _grade_bbh_numeric(pred_clean, gold)
    return None


def grade_bbh_response(response_text: str, target: str) -> bool:
    """Strict token/number/option/boolean boundary grader for BBH (0 substring!)."""
    gold = target.strip()
    if not gold or not response_text.strip():
        return False
    pred_raw = extract_boxed_or_final_answer(response_text).strip()
    pred_clean = pred_raw.strip().rstrip(".!").strip()
    if pred_clean.lower() == gold.lower():
        return True

    special = _grade_bbh_choice_or_number(response_text, pred_raw, pred_clean, gold)
    if special is not None:
        return special

    if gold.lower() in {"yes", "no", "true", "false", "valid", "invalid"}:
        toks = re.findall(
            r"\b(?:yes|no|true|false|valid|invalid)\b",
            pred_clean.lower() or response_text.lower(),
        )
        return bool(toks) and toks[-1] == gold.lower()

    pattern = rf"(?<![A-Za-z0-9_-]){re.escape(gold.lower())}(?![A-Za-z0-9_-])"
    matches = re.findall(pattern, pred_clean.lower())
    return bool(
        len(matches) == 1
        and len(pred_clean.split()) <= max(len(gold.split()) + 2, 3)
    )


def grade_non_coding_eval_item(
    frozen_item: Mapping[str, Any],
    submitted_row: Mapping[str, Any],
) -> float:
    """Grade 1 non-coding item via canonical `option_domain` & frozen binary graders."""
    canon_row = canonicalize_stage2_eval_row(
        frozen_item, include_sealed_grading_fields=True
    )
    raw_sb = canon_row["raw_sub_benchmark"]
    canon_sb = canon_row["sub_benchmark"]
    resp = str(submitted_row.get("response_text", ""))
    gold = str(canon_row["gold_target"])
    opt_dom = tuple(canon_row["option_domain"])
    num_ch = int(canon_row["num_choices"])

    if opt_dom:
        passed = grade_multiple_choice_response(
            resp, gold, num_choices=num_ch, option_domain=opt_dom
        )
        return validate_strict_binary_item_score(
            passed, context=f"mc:{canon_row['item_id']}"
        )
    if canon_sb in {"TheoremQA-64", "MATH-500-64", "GSM8K-64"}:
        passed = grade_science_math_response(resp, gold)
        return validate_strict_binary_item_score(
            passed, context=f"math:{canon_row['item_id']}"
        )
    if canon_sb == "IFEval-64":
        t_pay = canon_row["test_payload"]
        res = evaluate_ifeval_constraints(
            resp,
            t_pay["ifeval_instruction_ids"],
            t_pay["ifeval_kwargs"],
        )
        return validate_strict_binary_item_score(
            res["prompt_level_strict_passed"],
            context=f"ifeval:{canon_row['item_id']}",
        )
    if canon_sb == "BBH-64":
        passed = grade_bbh_response(resp, gold)
        return validate_strict_binary_item_score(
            passed, context=f"bbh:{canon_row['item_id']}"
        )
    raise Stage2ContractViolationError(
        f"Unsupported non-coding sub_benchmark: {raw_sb!r}"
    )


def compute_aa_mirror_equal_pillar_composite(
    subbenchmark_means: Mapping[str, float],
) -> dict[str, Any]:
    """Compute Stage-1's exact `0.25 x 4` equal-pillar AA-Mirror composite index."""
    norm_means: dict[str, float] = {}
    for k_raw, sc in subbenchmark_means.items():
        c_name = canonicalize_aa_mirror_subbenchmark_name(str(k_raw))
        norm_means[c_name] = _validate_finite_unit_score(
            sc, context=f"subbenchmark:{c_name}"
        )

    pillar_scores: dict[str, float] = {}
    for pillar in AA_MIRROR_PILLARS:
        subs = AA_MIRROR_SUBBENCHMARKS_BY_PILLAR[pillar]
        missing = [s for s in subs if s not in norm_means]
        if missing:
            raise Stage2ContractViolationError(
                f"Missing sub-benchmarks {missing} for pillar '{pillar}'!"
            )
        p_mean = sum(norm_means[s] for s in subs) / float(len(subs))
        pillar_scores[pillar] = round(p_mean, 6)

    composite = 0.25 * sum(pillar_scores[p] for p in AA_MIRROR_PILLARS)
    return {
        "aa_mirror_composite_index": round(composite, 6),
        "pillar_scores": pillar_scores,
        "pillar_weights": dict.fromkeys(AA_MIRROR_PILLARS, 0.25),
        "subbenchmark_scores": {k: round(v, 6) for k, v in sorted(norm_means.items())},
    }


@dataclass(frozen=True)
class HierarchicalBootstrapConfig:
    """Options for Stage-1's `0.25 x 4` pillar-stratified paired bootstrap."""

    reference_scores_by_subbenchmark: Mapping[str, Sequence[float]] | None = None
    item_ids_by_subbenchmark: Mapping[str, Sequence[str]] | None = None
    reference_item_ids_by_subbenchmark: Mapping[str, Sequence[str]] | None = None
    n_bootstrap: int = 1000
    seed: int = 20260412


def _normalize_bootstrap_score_arrays(
    subbenchmark_scores: Mapping[str, Sequence[float] | np.ndarray],
) -> dict[str, np.ndarray]:
    norm_scores: dict[str, np.ndarray] = {}
    for k_raw, vals in subbenchmark_scores.items():
        c_name = canonicalize_aa_mirror_subbenchmark_name(str(k_raw))
        checked_vals = [
            validate_strict_binary_item_score(v, context=f"{c_name}[{idx}]")
            for idx, v in enumerate(vals)
        ]
        arr = np.asarray(checked_vals, dtype=np.float64).reshape(-1)
        if arr.size == 0:
            raise Stage2ContractViolationError(f"Sub-benchmark {c_name!r} has 0 items!")
        norm_scores[c_name] = arr
    for pillar, req_subs in AA_MIRROR_SUBBENCHMARKS_BY_PILLAR.items():
        for s_name in req_subs:
            if s_name not in norm_scores:
                raise Stage2ContractViolationError(
                    f"Missing sub-benchmark {s_name!r} for pillar {pillar!r}!"
                )
    return norm_scores


def _verify_paired_bootstrap_reference_alignment(
    norm_scores: Mapping[str, np.ndarray],
    cfg: HierarchicalBootstrapConfig,
) -> dict[str, np.ndarray] | None:
    if cfg.reference_scores_by_subbenchmark is None:
        return None
    norm_ref = _normalize_bootstrap_score_arrays(cfg.reference_scores_by_subbenchmark)
    for c_name, arr in norm_scores.items():
        if norm_ref[c_name].size != arr.size:
            raise Stage2ContractViolationError(
                f"Reference sub-benchmark {c_name!r} size mismatch!"
            )
    has_lhs_ids = cfg.item_ids_by_subbenchmark is not None
    has_rhs_ids = cfg.reference_item_ids_by_subbenchmark is not None
    if has_lhs_ids != has_rhs_ids:
        raise Stage2ContractViolationError(
            "Both primary and reference item_ids_by_subbenchmark are required!"
        )
    if (
        cfg.item_ids_by_subbenchmark is not None
        and cfg.reference_item_ids_by_subbenchmark is not None
    ):
        lhs_map = {
            canonicalize_aa_mirror_subbenchmark_name(str(k)): [str(x) for x in v]
            for k, v in cfg.item_ids_by_subbenchmark.items()
        }
        rhs_map = {
            canonicalize_aa_mirror_subbenchmark_name(str(k)): [str(x) for x in v]
            for k, v in cfg.reference_item_ids_by_subbenchmark.items()
        }
        for c_name, arr in norm_scores.items():
            lhs_ids = lhs_map.get(c_name, [])
            if len(lhs_ids) != int(arr.size) or len(set(lhs_ids)) != len(lhs_ids):
                raise Stage2ContractViolationError(
                    f"Invalid or duplicate item_ids on {c_name!r}!"
                )
            if rhs_map.get(c_name) != lhs_ids:
                raise Stage2ContractViolationError(
                    f"Paired bootstrap item_ids order mismatch on {c_name!r}!"
                )
    return norm_ref


def compute_hierarchical_aa_mirror_bootstrap(
    subbenchmark_scores: Mapping[str, Sequence[float] | np.ndarray],
    *,
    config: HierarchicalBootstrapConfig | None = None,
) -> dict[str, Any]:
    """Exact stratified sub-benchmark -> `0.25 x 4` pillar hierarchical paired CI."""
    cfg = config or HierarchicalBootstrapConfig()
    norm_scores = _normalize_bootstrap_score_arrays(subbenchmark_scores)
    norm_ref = _verify_paired_bootstrap_reference_alignment(norm_scores, cfg)

    n_boot = max(MIN_BOOTSTRAP_DRAWS, int(cfg.n_bootstrap))
    rng = np.random.default_rng(int(cfg.seed))

    sub_point: dict[str, float] = {}
    sub_ci: dict[str, list[float]] = {}
    sub_boot: dict[str, np.ndarray] = {}
    ref_sub_boot: dict[str, np.ndarray] = {}

    for pillar in AA_MIRROR_PILLARS:
        for s_name in AA_MIRROR_SUBBENCHMARKS_BY_PILLAR[pillar]:
            arr_s = norm_scores[s_name]
            idx_b = rng.integers(0, arr_s.size, size=(n_boot, arr_s.size))
            means_b = np.mean(arr_s[idx_b], axis=1)
            sub_boot[s_name] = means_b
            sub_point[s_name] = float(np.mean(arr_s))
            sub_ci[s_name] = [
                round(float(np.quantile(means_b, 0.025)), 6),
                round(float(np.quantile(means_b, 0.975)), 6),
            ]
            if norm_ref is not None:
                ref_sub_boot[s_name] = np.mean(norm_ref[s_name][idx_b], axis=1)

    pillar_point: dict[str, float] = {}
    pillar_ci: dict[str, list[float]] = {}
    pillar_boot: dict[str, np.ndarray] = {}
    ref_pillar_boot: dict[str, np.ndarray] = {}

    for pillar in AA_MIRROR_PILLARS:
        subs = AA_MIRROR_SUBBENCHMARKS_BY_PILLAR[pillar]
        pillar_point[pillar] = float(np.mean([sub_point[s] for s in subs]))
        p_b = np.mean(np.stack([sub_boot[s] for s in subs], axis=0), axis=0)
        pillar_boot[pillar] = p_b
        pillar_ci[pillar] = [
            round(float(np.quantile(p_b, 0.025)), 6),
            round(float(np.quantile(p_b, 0.975)), 6),
        ]
        if norm_ref is not None:
            ref_pillar_boot[pillar] = np.mean(
                np.stack([ref_sub_boot[s] for s in subs], axis=0), axis=0
            )

    comp_point = 0.25 * sum(pillar_point[p] for p in AA_MIRROR_PILLARS)
    comp_boot = 0.25 * sum(pillar_boot[p] for p in AA_MIRROR_PILLARS)
    comp_ci = [
        round(float(np.quantile(comp_boot, 0.025)), 6),
        round(float(np.quantile(comp_boot, 0.975)), 6),
    ]

    paired_delta_doc: dict[str, Any] | None = None
    if norm_ref is not None:
        ref_sub_pt = {s: float(np.mean(norm_ref[s])) for s in norm_scores}
        ref_pil_pt = {
            p: float(
                np.mean([ref_sub_pt[s] for s in AA_MIRROR_SUBBENCHMARKS_BY_PILLAR[p]])
            )
            for p in AA_MIRROR_PILLARS
        }
        ref_comp_pt = 0.25 * sum(ref_pil_pt[p] for p in AA_MIRROR_PILLARS)
        ref_comp_boot = 0.25 * sum(ref_pillar_boot[p] for p in AA_MIRROR_PILLARS)
        delta_boot = comp_boot - ref_comp_boot
        paired_delta_doc = {
            "composite_delta_95ci": [
                round(float(np.quantile(delta_boot, 0.025)), 6),
                round(float(np.quantile(delta_boot, 0.975)), 6),
            ],
            "composite_delta_point": round(float(comp_point - ref_comp_pt), 6),
            "pillar_deltas": {
                p: {
                    "delta_95ci": [
                        round(
                            float(
                                np.quantile(
                                    pillar_boot[p] - ref_pillar_boot[p], 0.025
                                )
                            ),
                            6,
                        ),
                        round(
                            float(
                                np.quantile(
                                    pillar_boot[p] - ref_pillar_boot[p], 0.975
                                )
                            ),
                            6,
                        ),
                    ],
                    "delta_point": round(float(pillar_point[p] - ref_pil_pt[p]), 6),
                }
                for p in AA_MIRROR_PILLARS
            },
        }

    return {
        "aa_mirror_composite_95ci": comp_ci,
        "aa_mirror_composite_index": round(comp_point, 6),
        "n_bootstrap_draws": n_boot,
        "paired_delta_vs_reference": paired_delta_doc,
        "pillar_95ci": pillar_ci,
        "pillar_scores": {p: round(pillar_point[p], 6) for p in AA_MIRROR_PILLARS},
        "pillar_weights": dict.fromkeys(AA_MIRROR_PILLARS, 0.25),
        "subbenchmark_95ci": sub_ci,
        "subbenchmark_item_counts": {
            k: int(v.size) for k, v in sorted(norm_scores.items())
        },
        "subbenchmark_scores": {k: round(sub_point[k], 6) for k in sorted(sub_point)},
    }


STAGE2_GRADER_VERSION_TAG = "muat_aa_mirror_frozen_binary_grader_bundle_v1_7"
STAGE1_SCORER_REFERENCE = "2d420a4aedc02c47a8323f0eb3c9c655c08ce703+v1.8"


def compute_production_grader_bundle_sha256() -> str:
    """Bind transitive grader helpers, adapters, IFEval tables/langdetect, & sandbox."""
    ifeval_dep_fp = verify_ifeval_runtime_dependency_fingerprint()
    frozen_constants = {
        "stage1_scorer_reference": STAGE1_SCORER_REFERENCE,
        "blocked_network_audit_events": list(_BLOCKED_NETWORK_AUDIT_EVENTS),
        "coding_sandbox_address_space_mib": CODING_SANDBOX_ADDRESS_SPACE_MIB,
        "coding_sandbox_max_file_mib": CODING_SANDBOX_MAX_FILE_MIB,
        "coding_sandbox_max_nproc": CODING_SANDBOX_MAX_NPROC,
        "coding_sandbox_sanitized_env": dict(_SANDBOX_SANITIZED_ENV),
        "aa_mirror_pillars": list(AA_MIRROR_PILLARS),
        "aa_mirror_subbenchmarks_by_pillar": {
            k: list(v) for k, v in sorted(AA_MIRROR_SUBBENCHMARKS_BY_PILLAR.items())
        },
        "bbh_choice_fallback_count": BBH_CHOICE_FALLBACK_COUNT,
        "chat_template_rendering_policy": STAGE1_CHAT_TEMPLATE_RENDERING_POLICY,
        "coding_item_subprocess_timeout_sec": CODING_ITEM_SUBPROCESS_TIMEOUT_SEC,
        "coding_parallel_subprocess_workers": CODING_PARALLEL_SUBPROCESS_WORKERS,
        "default_arc_choices": DEFAULT_ARC_CHOICES,
        "default_mmlu_pro_choices": DEFAULT_MMLU_PRO_CHOICES,
        "gpqa_diamond_rendered_choices": GPQA_DIAMOND_RENDERED_CHOICES,
        "ifeval_dependency_and_tables_fingerprint": ifeval_dep_fp,
        "max_arc_rendered_choices": MAX_ARC_RENDERED_CHOICES,
        "max_choice_letters": MAX_CHOICE_LETTERS,
        "max_mmlu_pro_rendered_choices": MAX_MMLU_PRO_RENDERED_CHOICES,
        "min_arc_rendered_choices": MIN_ARC_RENDERED_CHOICES,
        "min_bootstrap_draws": MIN_BOOTSTRAP_DRAWS,
        "min_choice_letters": MIN_CHOICE_LETTERS,
        "min_mmlu_pro_rendered_choices": MIN_MMLU_PRO_RENDERED_CHOICES,
        "rational_denom_eps": RATIONAL_DENOM_EPS,
        "stage1_policy_id": STAGE1_PROMPT_AND_TOKENIZATION_POLICY_ID,
        "stage2_extended_policy_id": STAGE2_EXTENDED_PROMPT_AND_TOKENIZATION_POLICY_ID,
        "subbenchmark_aliases": dict(sorted(_SUBBENCHMARK_CANONICAL_ALIASES.items())),
        "two_char_min_quote_len": TWO_CHAR_MIN_QUOTE_LEN,
        "two_responses_part_count": TWO_RESPONSES_PART_COUNT,
    }
    frozen_objects: tuple[Any, ...] = (
        canonicalize_aa_mirror_subbenchmark_name,
        render_stage1_compatible_prompt,
        _parse_rendered_choice_markers_from_prompt,
        _verify_benchmark_allowed_choice_count,
        _verify_row_options_and_choice_fields,
        resolve_and_verify_canonical_option_layout,
        _count_ast_assertions_in_script,
        _validate_coding_io_cases_list,
        _validate_coding_test_code_str,
        _validate_coding_assertions_list,
        _revalidate_canonical_coding_payload_dict,
        parse_and_validate_canonical_coding_test_payload,
        _canonicalize_and_verify_frozen_eval_row,
        _resolve_row_gold_target_string,
        canonicalize_stage2_eval_row,
        _adapt_single_stage1_row_to_stage2,
        adapt_stage1_eval_bundle_to_stage2_panel,
        _verify_optional_rendered_input_ids,
        _build_rlimit_runner_bootstrap_code,
        _extract_python_code_block,
        _normalized_lines,
        _build_assertion_test_harness_code,
        execute_python_code_sandboxed,
        assemble_candidate_code_with_prefix,
        _prepare_coding_exec_job,
        _execute_single_coding_item_subprocess,
        _kill_process_group_quietly,
        _execute_coding_jobs_isolated_per_item,
        grade_coding_submission_isolated_subprocess,
        validate_strict_binary_item_score,
        _validate_finite_unit_score,
        extract_boxed_or_final_answer,
        _normalize_symbolic_math_str,
        _try_parse_rational_or_float,
        grade_science_math_response,
        extract_single_multiple_choice_answer,
        grade_multiple_choice_response,
        _compare_ifeval_relation,
        _match_stage1_pre_langdetect_script,
        _run_pinned_langdetect_seed0,
        _detect_iso639_1_language_deterministic,
        _IfevalTextContext,
        _ifeval_json_format,
        _ifeval_multiple_sections,
        _ifeval_nth_para_first_word,
        _ifeval_quotation_wrap,
        _ifeval_two_responses,
        _build_ifeval_rule_handlers,
        verify_ifeval_runtime_dependency_fingerprint,
        is_ifeval_item_fully_supported,
        evaluate_ifeval_constraints,
        _grade_bbh_paren_choice,
        _grade_bbh_numeric,
        _grade_bbh_choice_or_number,
        grade_bbh_response,
        grade_non_coding_eval_item,
        compute_aa_mirror_equal_pillar_composite,
        _normalize_bootstrap_score_arrays,
        compute_hierarchical_aa_mirror_bootstrap,
    )
    hasher = hashlib.sha256()
    hasher.update(STAGE2_GRADER_VERSION_TAG.encode("utf-8"))
    hasher.update(
        json.dumps(
            frozen_constants, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    )
    default_sbx = CodingSandboxConfig()
    hasher.update(
        _build_rlimit_runner_bootstrap_code(
            "solution.py",
            cpu_seconds=max(1, math.ceil(float(default_sbx.timeout_sec)) + 1),
            sandbox=default_sbx,
        ).encode("utf-8")
    )
    for obj in frozen_objects:
        hasher.update(inspect.getsource(obj).encode("utf-8"))
    return hasher.hexdigest()


def compute_production_grader_version_sha256() -> str:
    """Alias returning `compute_production_grader_bundle_sha256()`."""
    return compute_production_grader_bundle_sha256()


STAGE2_GRADER_BUNDLE_SHA256 = compute_production_grader_bundle_sha256()
STAGE2_GRADER_VERSION_SHA256 = STAGE2_GRADER_BUNDLE_SHA256

STAGE2_REQUIRED_ROLE_MODULE_KEYS: tuple[str, ...] = (
    "muat_builder",
    "matched_baseline_challenger",
    "sealed_evaluator",
    "stage2_modal_driver",
)

DEFAULT_STAGE2_ROLE_MODULE_RELPATHS: dict[str, str] = {
    "matched_baseline_challenger": "model_zoo/muat_lib/m6_multi_edit_composition.py",
    "muat_builder": "model_zoo/muat_lib/m5_compilation_engine.py",
    "sealed_evaluator": "model_zoo/muat_lib/flagship1_stage2_8b_harness.py",
    "stage2_modal_driver": "milestones/scripts/modal_flagship1_stage2_8b_prep.py",
}

SELF_FREEZE_DIGEST_KEYS: frozenset[str] = frozenset(
    {
        "freeze_2a_sha256",
        "freeze_2b_sha256",
        "pre_eval_freeze_sha256",
    }
)


MIN_HARNESS_PARENT_DEPTH = 3


def _resolve_stage2_repo_root() -> Path:
    """Resolve repository root for verifying real on-disk role module files."""
    here = Path(__file__).resolve()
    if (
        len(here.parents) >= MIN_HARNESS_PARENT_DEPTH
        and (here.parents[2] / "model_zoo").exists()
    ):
        return here.parents[2]
    return Path("/workspace/muat")


def compute_and_verify_four_role_module_sha256s(
    role_module_paths: Mapping[str, Path | str] | None = None,
) -> dict[str, str]:
    """Compute & verify live SHA-256 over all 4 real Stage-2 role `.py` source files."""
    repo_root = _resolve_stage2_repo_root()
    if role_module_paths is not None:
        provided_keys = set(role_module_paths.keys())
        req_keys = set(STAGE2_REQUIRED_ROLE_MODULE_KEYS)
        if provided_keys != req_keys:
            raise Stage2ContractViolationError(
                f"role_module_paths keys {sorted(provided_keys)} != required "
                f"{sorted(req_keys)}!"
            )
    digests: dict[str, str] = {}
    for role_key in STAGE2_REQUIRED_ROLE_MODULE_KEYS:
        raw_path = (
            Path(role_module_paths[role_key])
            if role_module_paths is not None
            else (repo_root / DEFAULT_STAGE2_ROLE_MODULE_RELPATHS[role_key])
        )
        if not raw_path.exists() or not raw_path.is_file():
            raise Stage2ContractViolationError(
                f"Missing real role module file for '{role_key}': {raw_path}"
            )
        raw_bytes = raw_path.read_bytes()
        if not raw_bytes.strip():
            raise Stage2ContractViolationError(
                f"Empty role module file for '{role_key}': {raw_path}"
            )
        try:
            ast.parse(raw_bytes.decode("utf-8"), filename=str(raw_path))
        except (UnicodeDecodeError, SyntaxError) as exc:
            raise Stage2ContractViolationError(
                f"Invalid Python source in role module '{role_key}': {exc}"
            ) from exc
        digests[role_key] = hashlib.sha256(raw_bytes).hexdigest()
    if len(set(digests.values())) != len(STAGE2_REQUIRED_ROLE_MODULE_KEYS):
        raise Stage2ContractViolationError(
            "All 4 Stage-2 role modules must be distinct Python source files!"
        )
    return digests


@dataclass(frozen=True)
class Stage2ArmRecipeSpec:
    """Immutable deterministic pre-Gate-2A recipe specification for 1 Stage-2 arm."""

    arm_id: str
    gate_phase: str
    backbone_repo_id: str
    method_family: str
    seed: int
    revision: str
    specialist_input_sha256: Mapping[str, str]
    hyperparameters: Mapping[str, Any]

    def to_canonical_dict(self) -> dict[str, Any]:
        """Serialize recipe deterministically and attach `recipe_sha256`."""
        core = {
            "arm_id": self.arm_id,
            "backbone_repo_id": self.backbone_repo_id,
            "seed": self.seed,
            "revision": self.revision,
            "specialist_input_sha256": dict(self.specialist_input_sha256),
            "gate_phase": self.gate_phase,
            "hyperparameters": dict(sorted(self.hyperparameters.items())),
            "method_family": self.method_family,
        }
        raw = json.dumps(core, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return {
            **core,
            "recipe_sha256": hashlib.sha256(raw).hexdigest(),
        }


_ARM_METHOD_RECIPE_RULES: tuple[tuple[str, str, dict[str, Any]], ...] = (
    ("task_arithmetic", "task_arithmetic", {"rank": 32, "scaling_alpha": 0.5}),
    ("ties_merging", "ties_merging", {"density": 0.5, "rank": 32, "scale": 0.5}),
    ("dare_ties", "dare_ties", {"drop_rate": 0.5, "rank": 32, "scale": 0.5}),
    ("naive_factor_avg", "naive_factor_avg", {"rank": 32, "svd_dtype": "float64"}),
    ("int8_qlora", "hyper_tangent_int8_qlora", {"quant": "int8_sym", "rank": 32}),
    (
        "int8_fixed_merged",
        "hyper_tangent_int8_fixed_merged",
        {"quant": "int8_stale_scale", "rank": 32},
    ),
    (
        "int8_recalibrated",
        "hyper_tangent_int8_recalibrated",
        {"quant": "int8_recalibrated", "rank": 32},
    ),
)


def _infer_backbone_and_method_for_arm(
    arm_id: str,
) -> tuple[str, str, dict[str, Any]]:
    """Derive deterministic `(backbone_repo_id, method_family, hyperparameters)`."""
    if "qwen3_8b" in arm_id:
        backbone = "Qwen/Qwen3-8B"
    elif "llama31_8b" in arm_id:
        backbone = "NousResearch/Meta-Llama-3.1-8B"
    else:
        backbone = "Qwen/Qwen2.5-7B"

    suffix = arm_id.split(":", maxsplit=1)[-1]
    method_fam = "hyper_tangent_bf16"
    hparams: dict[str, Any] = {"rank": 32, "svd_dtype": "float64"}
    if arm_id.startswith("anchor:"):
        method_fam = f"frozen_checkpoint_anchor:{suffix}"
        hparams = {"rank": 0}
    elif "ablation" in suffix:
        method_fam = suffix
    else:
        for token, cand_fam, cand_hp in _ARM_METHOD_RECIPE_RULES:
            if token in suffix:
                method_fam = cand_fam
                hparams = dict(cand_hp)
                break
    return backbone, method_fam, hparams


# Immutable input identities from the accepted v1.1 census. These identify
# source revisions, separately from live tensor-content hashes at materialization.
_BASE_REVISIONS = {
    "Qwen/Qwen2.5-7B": "d149729398750b98c0af14eb82c78cfe92750796",
    "Qwen/Qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218",
    "NousResearch/Meta-Llama-3.1-8B": "1f47e50cdbe801ad8a5174156ec3a0655108fb9f",
}
_SPECIALISTS = {
    "coder": ("Qwen/Qwen2.5-Coder-7B", "0396a76181e127dfc13e5c5ec48a8cee09938b02"),
    "instruct": (
        "Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"
    ),
    "math": ("Qwen/Qwen2.5-Math-7B", "b101308fe89651ea5ce025f25317fea6fc07e96e"),
}


def _canonical_recipe(arm_id: str) -> Stage2ArmRecipeSpec:
    backbone, method, params = _infer_backbone_and_method_for_arm(arm_id)
    inputs = {
        repo: hashlib.sha256(_canonical_bytes([repo, revision])).hexdigest()
        for name, (repo, revision) in _SPECIALISTS.items()
        if not arm_id.startswith("anchor:") or arm_id.endswith("_" + name)
    }
    return Stage2ArmRecipeSpec(
        arm_id=arm_id,
        gate_phase="gate_2a" if arm_id in STAGE2_GATE_2A_DECISION_ARMS else "gate_2b",
        backbone_repo_id=backbone,
        method_family=method,
        seed=20261200 + STAGE2_WAVE3_NAMED_ARM_ROSTER.index(arm_id),
        revision=_BASE_REVISIONS[backbone],
        specialist_input_sha256=MappingProxyType(inputs),
        hyperparameters=MappingProxyType(params),
    )


def _verified_recipe(arm: str, supplied: Mapping[str, Any]) -> Stage2ArmRecipeSpec:
    # Canonical bytes distinguish bool, int and float and reject unknown fields.
    spec = _canonical_recipe(arm)
    expected = spec.to_canonical_dict()
    body = {k: v for k, v in supplied.items() if k != "recipe_sha256"}
    digest = hashlib.sha256(_canonical_bytes(body)).hexdigest()
    if digest != expected["recipe_sha256"] or digest != supplied.get("recipe_sha256"):
        raise SealedEvalAccessViolationError(f"recipe/hyperparameter drift: {arm}")
    return spec


def build_canonical_20_arm_recipes() -> dict[str, dict[str, Any]]:
    """Build deterministic locked recipe table for all 20 Stage-2 Wave-3 arms."""
    return {
        arm: _canonical_recipe(arm).to_canonical_dict()
        for arm in sorted(STAGE2_WAVE3_NAMED_ARM_ROSTER)
    }


STAGE2_CANONICAL_20_ARM_RECIPES: dict[str, dict[str, Any]] = (
    build_canonical_20_arm_recipes()
)


def compute_aggregate_20_arm_recipes_sha256(
    recipes_map: Mapping[str, Mapping[str, Any]],
) -> str:
    """Compute canonical 64-hex SHA-256 over all 20 locked arm `recipe_sha256`s."""
    if set(recipes_map.keys()) != set(STAGE2_WAVE3_NAMED_ARM_ROSTER):
        raise Stage2ContractViolationError(
            "Freeze-2A must seal recipes for all 20 Stage-2 arms!"
        )
    canon = {
        arm: _verified_recipe(arm, recipe).to_canonical_dict()["recipe_sha256"]
        for arm, recipe in recipes_map.items()
    }
    raw = json.dumps(canon, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _hash_materialized_tensor_mapping(
    tensor_map: Mapping[str, Any],
    *,
    arm_id: str,
) -> dict[str, Any]:
    """Hash actual `(key, dtype, shape, raw_bytes)` of non-empty `torch.Tensor`s."""
    if not tensor_map:
        raise SealedEvalAccessViolationError(
            f"Empty parameter tensor mapping for arm '{arm_id}'!"
        )
    entries: list[dict[str, Any]] = []
    total_bytes = 0
    for key in sorted(tensor_map.keys()):
        val = tensor_map[key]
        if not isinstance(key, str) or not key or not isinstance(val, torch.Tensor):
            raise SealedEvalAccessViolationError(
                f"Arm '{arm_id}' key {key!r} does not map to a real torch.Tensor "
                f"(got {type(val).__name__}; metadata dicts/strings forbidden)!"
            )
        cpu_t = val.detach().cpu()
        if cpu_t.numel() <= 0:
            raise SealedEvalAccessViolationError(
                f"Arm '{arm_id}' tensor '{key}' has 0 elements!"
            )
        raw_sha, _ = _chunked_tensor_finiteness_sha256_and_max_abs_diff(
            cpu_t,
            ChunkedTensorVerifyOptions(label=f"live_arm:{arm_id}:{key}"),
        )
        t_bytes = int(cpu_t.numel() * cpu_t.element_size())
        total_bytes += t_bytes
        entries.append(
            {
                "dtype": str(cpu_t.dtype),
                "key": key,
                "raw_bytes_sha256": raw_sha,
                "shape": [int(d) for d in cpu_t.shape],
            }
        )
    raw = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "live_weight_sha256": hashlib.sha256(raw).hexdigest(),
        "tensor_count": len(entries),
        "total_tensor_bytes": total_bytes,
    }


@dataclass(frozen=True)
class IndexedCheckpointDescriptor:
    checkpoint_dir: Path
    expected_index_sha256: str
    expected_shard_sha256_by_filename: Mapping[str, str]
    tensor_content_sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "expected_shard_sha256_by_filename",
            MappingProxyType(dict(self.expected_shard_sha256_by_filename)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_dir": str(self.checkpoint_dir),
            "expected_index_sha256": self.expected_index_sha256,
            "expected_shard_sha256_by_filename": dict(
                self.expected_shard_sha256_by_filename
            ),
            "tensor_content_sha256": self.tensor_content_sha256,
        }

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> Self:
        return cls(
            Path(doc["checkpoint_dir"]), doc["expected_index_sha256"],
            doc["expected_shard_sha256_by_filename"], doc["tensor_content_sha256"],
        )


def _hash_materialized_safetensors_path(
    ckpt_path: Path,
    *,
    arm_id: str,
    expected_index_sha256: str | None = None,
    expected_shards: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Hash actual `(key, dtype, shape, raw_bytes)` from `.safetensors` shard(s)."""
    if not ckpt_path.exists():
        raise SealedEvalAccessViolationError(
            f"Arm '{arm_id}' safetensors path does not exist: {ckpt_path}"
        )
    if ckpt_path.is_file():
        if ckpt_path.suffix != ".safetensors":
            raise SealedEvalAccessViolationError(
                f"Arm '{arm_id}' file must be .safetensors, got {ckpt_path.name}!"
            )
        shard_files = [ckpt_path]
    else:
        idx_p = ckpt_path / "model.safetensors.index.json"
        shard_files = sorted(ckpt_path.glob("*.safetensors"))
        if idx_p.exists() or expected_index_sha256 is not None or len(shard_files) > 1:
            validate_sharded_safetensors_index(
                ckpt_path,
                expected_index_sha256=expected_index_sha256,
                expected_shard_sha256_by_filename=expected_shards,
            )
    if not shard_files:
        raise SealedEvalAccessViolationError(
            f"Arm '{arm_id}' directory contains 0 .safetensors shards: {ckpt_path}"
        )
    entries: list[dict[str, Any]] = []
    total_bytes = 0
    seen_keys: set[str] = set()
    for sf in shard_files:
        with safe_open(str(sf), framework="pt", device="cpu") as fh:
            for key in sorted(fh.keys()):
                if key in seen_keys:
                    raise SealedEvalAccessViolationError(
                        f"Duplicate safetensors key '{key}' across shards on '{arm_id}'"
                    )
                seen_keys.add(key)
                sl = fh.get_slice(key)
                shape = [int(d) for d in sl.get_shape()]
                numel = math.prod(shape) if shape else 1
                if numel <= 0:
                    raise SealedEvalAccessViolationError(
                        f"Empty safetensors slice '{key}' on '{arm_id}'!"
                    )
                first_t = fh.get_tensor(key)
                raw_sha, _ = _chunked_tensor_finiteness_sha256_and_max_abs_diff(
                    first_t,
                    ChunkedTensorVerifyOptions(label=f"live_shard:{arm_id}:{key}"),
                )
                total_bytes += int(first_t.numel() * first_t.element_size())
                entries.append(
                    {
                        "dtype": str(first_t.dtype),
                        "key": key,
                        "raw_bytes_sha256": raw_sha,
                        "shape": shape,
                    }
                )
                del first_t, sl
    if not entries:
        raise SealedEvalAccessViolationError(
            f"0 tensors found in safetensors checkpoint for arm '{arm_id}'!"
        )
    entries.sort(key=lambda x: x["key"])
    raw = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "live_weight_sha256": hashlib.sha256(raw).hexdigest(),
        "tensor_count": len(entries),
        "total_tensor_bytes": total_bytes,
    }


def compute_real_materialized_arm_weight_sha256(
    arm_source: Any,
    *,
    arm_id: str,
) -> dict[str, Any]:
    """Compute `live_weight_sha256` from real tensors or `.safetensors` shards."""
    if isinstance(arm_source, IndexedCheckpointDescriptor):
        source = arm_source
        live = _hash_materialized_safetensors_path(
            source.checkpoint_dir, arm_id=arm_id,
            expected_index_sha256=source.expected_index_sha256,
            expected_shards=source.expected_shard_sha256_by_filename,
        )
        if live["live_weight_sha256"] != source.tensor_content_sha256:
            raise SealedEvalAccessViolationError("Indexed tensor content mismatch")
        return {**live, "indexed_checkpoint": source.to_dict()}
    if isinstance(arm_source, nn.Module):
        return _hash_materialized_tensor_mapping(
            arm_source.state_dict(), arm_id=arm_id
        )
    if isinstance(arm_source, Path):
        return _hash_materialized_safetensors_path(arm_source, arm_id=arm_id)
    if isinstance(arm_source, Mapping):
        return _hash_materialized_tensor_mapping(arm_source, arm_id=arm_id)
    raise SealedEvalAccessViolationError(
        f"Arm '{arm_id}' live weight materialization requires an nn.Module, "
        "Mapping[str, torch.Tensor], or .safetensors Path "
        f"(got {type(arm_source).__name__}; hex/metadata shortcuts forbidden)!"
    )


ArmWeightMaterializerFn = Callable[[], Mapping[str, Any]]
LiveArmWeightsFn = ArmWeightMaterializerFn


def _hash_arms_locked(
    materializer_fn: ArmWeightMaterializerFn,
    *,
    required_arms: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Invoke `materializer_fn` and hash real tensors/shards for `required_arms`."""
    if not callable(materializer_fn):
        raise SealedEvalAccessViolationError(
            "Mandatory real weight materialization callback is not callable!"
        )
    raw_sources = materializer_fn()
    if not isinstance(raw_sources, Mapping) or not raw_sources:
        raise SealedEvalAccessViolationError(
            "Weight materialization callback returned empty or non-Mapping result!"
        )
    out: dict[str, dict[str, Any]] = {}
    for arm_id in sorted(required_arms):
        if arm_id not in raw_sources:
            raise SealedEvalAccessViolationError(
                f"Missing materialized weights for required arm '{arm_id}'!"
            )
        out[arm_id] = compute_real_materialized_arm_weight_sha256(
            raw_sources[arm_id], arm_id=arm_id
        )
    return out


def compute_aggregate_arms_weights_sha256(
    arms_map: Mapping[str, Mapping[str, Any]],
) -> str:
    """Compute canonical 64-hex digest binding materialized/recipe arm commitments."""
    if not arms_map:
        raise Stage2ContractViolationError("arms_map must be non-empty!")
    canonical: dict[str, dict[str, str]] = {}
    for arm_id, entry in sorted(arms_map.items()):
        if not isinstance(entry, Mapping):
            raise Stage2ContractViolationError(f"arms.{arm_id} must be a Mapping!")
        phase = str(entry.get("phase", "materialized"))
        rec_sha = (
            assert_strict_hex64(
                str(entry["recipe_sha256"]),
                field_name=f"arms.{arm_id}.recipe_sha256",
            )
            if "recipe_sha256" in entry
            else ""
        )
        if phase == "gate_2b_deferred_recipe_locked":
            if not rec_sha:
                raise Stage2ContractViolationError(
                    f"Deferred Gate-2B arm '{arm_id}' missing recipe_sha256!"
                )
            canonical[str(arm_id)] = {
                "phase": phase,
                "recipe_sha256": rec_sha,
            }
        else:
            raw_w = entry.get("live_weight_sha256", entry.get("weights_sha256", ""))
            w_sha = assert_strict_hex64(
                str(raw_w),
                field_name=f"arms.{arm_id}.live_weight_sha256",
            )
            canonical[str(arm_id)] = {
                "live_weight_sha256": w_sha,
                "phase": phase,
                "recipe_sha256": rec_sha,
            }
    raw = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def compute_freeze_2a_commitment_weights_sha256(
    gate2a_weight_materializer_fn: ArmWeightMaterializerFn,
    *,
    claim_dir: Path,
    arm_recipes: Mapping[str, Mapping[str, Any]] | None = None,
) -> str:
    """Compute Freeze-2A `frozen_weights_sha256` (6 live arms + 14 locked recipes)."""
    eff_recipes = (
        dict(arm_recipes)
        if arm_recipes is not None
        else dict(STAGE2_CANONICAL_20_ARM_RECIPES)
    )
    compute_aggregate_20_arm_recipes_sha256(eff_recipes)
    directory = _require_claim_dir(claim_dir)
    with _DurableFlockContext(directory):
        _require_new_study_locked(directory)
        mat_2a = _hash_arms_locked(
            gate2a_weight_materializer_fn,
            required_arms=STAGE2_GATE_2A_DECISION_ARMS,
        )
        arms_doc = _build_freeze_2a_arms_section(mat_2a, eff_recipes)
        return compute_aggregate_arms_weights_sha256(arms_doc)


def _require_new_study_locked(directory: Path) -> None:
    files = (
        DURABLE_TWO_GATE_STATE_FILENAME, "freeze_2a.json", "freeze_2b.json",
        GATE_2A_RECEIPT_FILENAME, GATE_2B_RECEIPT_FILENAME,
    )
    if any((directory / name).exists() for name in files):
        raise SealedEvalAccessViolationError("Study directory already committed")


def _build_freeze_2a_arms_section(
    mat_2a: Mapping[str, Mapping[str, Any]],
    eff_recipes: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Build 20-arm Freeze-2A table: 6 materialized arms + 14 recipe-locked arms."""
    arms_doc: dict[str, dict[str, Any]] = {}
    for arm_id in sorted(STAGE2_WAVE3_NAMED_ARM_ROSTER):
        rec_sha = assert_strict_hex64(
            str(eff_recipes[arm_id]["recipe_sha256"]),
            field_name=f"recipes.{arm_id}.recipe_sha256",
        )
        if arm_id in mat_2a:
            w_sha = str(mat_2a[arm_id]["live_weight_sha256"])
            arms_doc[arm_id] = {
                "frozen_weights_sha256": w_sha,
                "live_weight_sha256": w_sha,
                "indexed_checkpoint": mat_2a[arm_id].get("indexed_checkpoint"),
                "phase": "gate_2a_materialized",
                "recipe_sha256": rec_sha,
                "tensor_count": int(mat_2a[arm_id]["tensor_count"]),
                "total_tensor_bytes": int(mat_2a[arm_id]["total_tensor_bytes"]),
                "weights_sha256": w_sha,
            }
        else:
            arms_doc[arm_id] = {
                "materialization_status": (
                    "deferred_locked_recipe_pending_gate2a_proceed"
                ),
                "phase": "gate_2b_deferred_recipe_locked",
                "recipe_sha256": rec_sha,
            }
    return arms_doc


def recompute_freeze_manifest_sha256(freeze_manifest: Mapping[str, Any]) -> str:
    """Recompute freeze SHA-256 from all canonical manifest fields except self-hash."""
    if not isinstance(freeze_manifest, Mapping):
        raise Stage2ContractViolationError("freeze_manifest must be a Mapping!")
    body = {
        str(k): v
        for k, v in freeze_manifest.items()
        if str(k) not in SELF_FREEZE_DIGEST_KEYS
    }
    if not body:
        raise Stage2ContractViolationError("freeze_manifest body cannot be empty!")
    canonical_bytes = json.dumps(body, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(canonical_bytes).hexdigest()


def _verify_freeze_role_and_recipe_sections(
    freeze_manifest: Mapping[str, Any],
) -> tuple[dict[str, str], dict[str, str]]:
    """Verify 4 real role module SHA-256s and 20-arm locked recipe SHA-256s."""
    raw_roles = freeze_manifest.get("role_module_sha256s")
    if not isinstance(raw_roles, Mapping) or set(raw_roles.keys()) != set(
        STAGE2_REQUIRED_ROLE_MODULE_KEYS
    ):
        raise Stage2ContractViolationError(
            "freeze_manifest missing 4 required role_module_sha256s!"
        )
    role_mod_shas = {
        rk: assert_strict_hex64(
            str(raw_roles[rk]), field_name=f"role_module_sha256s.{rk}"
        )
        for rk in STAGE2_REQUIRED_ROLE_MODULE_KEYS
    }
    if len(set(role_mod_shas.values())) != len(STAGE2_REQUIRED_ROLE_MODULE_KEYS):
        raise Stage2ContractViolationError(
            "freeze_manifest role_module_sha256s cannot share identical digests!"
        )

    raw_recipes = freeze_manifest.get("all_20_arm_recipes")
    if not isinstance(raw_recipes, Mapping) or set(raw_recipes.keys()) != set(
        STAGE2_WAVE3_NAMED_ARM_ROSTER
    ):
        raise Stage2ContractViolationError(
            "freeze_manifest['all_20_arm_recipes'] must cover all 20 Stage-2 arms!"
        )
    arm_recipe_shas = {
        arm: assert_strict_hex64(
            str(raw_recipes[arm].get("recipe_sha256", "")),
            field_name=f"all_20_arm_recipes.{arm}.recipe_sha256",
        )
        for arm in sorted(raw_recipes.keys())
    }
    exp_agg_rec = compute_aggregate_20_arm_recipes_sha256(raw_recipes)
    act_agg_rec = assert_strict_hex64(
        str(freeze_manifest.get("aggregate_20_arm_recipes_sha256", "")),
        field_name="freeze_manifest.aggregate_20_arm_recipes_sha256",
    )
    if act_agg_rec != exp_agg_rec:
        raise Stage2ContractViolationError(
            "aggregate_20_arm_recipes_sha256 mismatch in freeze_manifest!"
        )
    return role_mod_shas, arm_recipe_shas


def _verify_freeze_arms_for_phase(
    freeze_manifest: Mapping[str, Any],
    freeze_phase: str,
    arm_recipe_shas: Mapping[str, str],
) -> dict[str, str]:
    """Verify `arms` table for `freeze_2a` (6 live + 14 recipe) or `freeze_2b` (20)."""
    arms_raw = freeze_manifest.get("arms")
    if not isinstance(arms_raw, Mapping) or set(arms_raw.keys()) != set(
        STAGE2_WAVE3_NAMED_ARM_ROSTER
    ):
        raise Stage2ContractViolationError(
            "freeze_manifest['arms'] must cover all 20 Stage-2 arms!"
        )
    materialized_shas: dict[str, str] = {}
    g2a_set = set(STAGE2_GATE_2A_DECISION_ARMS)
    for arm_id, entry in sorted(arms_raw.items()):
        if not isinstance(entry, Mapping):
            raise Stage2ContractViolationError(
                f"freeze_manifest.arms.{arm_id} must be a Mapping!"
            )
        entry_rec_sha = assert_strict_hex64(
            str(entry.get("recipe_sha256", "")),
            field_name=f"freeze_manifest.arms.{arm_id}.recipe_sha256",
        )
        if entry_rec_sha != arm_recipe_shas[arm_id]:
            raise Stage2ContractViolationError(
                f"Arm '{arm_id}' recipe_sha256 mismatch vs all_20_arm_recipes!"
            )
        phase_tag = str(entry.get("phase", ""))
        if freeze_phase == "freeze_2a" and arm_id not in g2a_set:
            if phase_tag != "gate_2b_deferred_recipe_locked" or (
                "weights_sha256" in entry or "live_weight_sha256" in entry
            ):
                raise Stage2ContractViolationError(
                    f"Freeze-2A deferred Gate-2B arm '{arm_id}' must be recipe-locked!"
                )
            continue
        w_sha = assert_strict_hex64(
            str(entry.get("weights_sha256", "")),
            field_name=f"freeze_manifest.arms.{arm_id}.weights_sha256",
        )
        lw_sha = assert_strict_hex64(
            str(entry.get("live_weight_sha256", "")),
            field_name=f"freeze_manifest.arms.{arm_id}.live_weight_sha256",
        )
        fw_sha = assert_strict_hex64(
            str(entry.get("frozen_weights_sha256", "")),
            field_name=f"freeze_manifest.arms.{arm_id}.frozen_weights_sha256",
        )
        if len({w_sha, lw_sha, fw_sha}) != 1:
            raise Stage2ContractViolationError(
                f"Per-arm live/frozen/weights_sha256 mismatch on '{arm_id}'!"
            )
        if int(entry.get("tensor_count", 0)) <= 0 or int(
            entry.get("total_tensor_bytes", 0)
        ) <= 0:
            raise Stage2ContractViolationError(
                f"Arm '{arm_id}' missing positive materialized tensor_count/bytes!"
            )
        materialized_shas[arm_id] = w_sha
    inherited = {arm: arms_raw[arm] for arm in STAGE2_GATE_2A_DECISION_ARMS}
    if _canonical_bytes(inherited) != _canonical_bytes(
        freeze_manifest.get("gate_2a_materialized_arms")
    ):
        raise Stage2ContractViolationError("Inconsistent inherited Gate-2A arm records")
    return materialized_shas


def _verify_frozen_stage1_pins(manifest: Mapping[str, Any]) -> None:
    pins = manifest.get("stage1_reference_pins")
    if not isinstance(pins, Mapping):
        raise Stage2ContractViolationError("Missing Stage-1 reference pin table")
    if not isinstance(manifest.get("structural_fixture_only"), bool):
        raise Stage2ContractViolationError("Missing fixture mode")
    for pin, field_key in _STAGE1_PIN_FIELDS.items():
        if manifest.get("structural_fixture_only") is True and pins.get(pin) is None:
            continue
        if not pins.get(pin) or pins[pin] != manifest.get(field_key):
            raise Stage2ContractViolationError(f"Stage-1 pin mismatch: {pin}")


def verify_canonical_freeze_manifest(
    freeze_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Recompute `Freeze-2A`/`Freeze-2B` SHA-256 & verify role/recipe/arm digests."""
    if not isinstance(freeze_manifest, Mapping):
        raise Stage2ContractViolationError("freeze_manifest must be a Mapping!")
    _verify_frozen_stage1_pins(freeze_manifest)
    if not freeze_manifest["structural_fixture_only"]:
        _verify_trusted_freeze_fields(freeze_manifest)
    freeze_phase = str(freeze_manifest.get("freeze_phase", ""))
    if freeze_phase not in {"freeze_2a", "freeze_2b"}:
        raise Stage2ContractViolationError(
            f"freeze_manifest.freeze_phase must be 'freeze_2a' or 'freeze_2b', "
            f"got {freeze_phase!r}!"
        )
    study_id = str(freeze_manifest.get("study_id", "")).strip()
    if not study_id:
        raise Stage2ContractViolationError(
            "freeze_manifest missing non-empty study_id!"
        )

    declared_freeze_sha = assert_strict_hex64(
        str(freeze_manifest.get("pre_eval_freeze_sha256", "")),
        field_name="freeze_manifest.pre_eval_freeze_sha256",
    )
    phase_sha_key = (
        "freeze_2a_sha256" if freeze_phase == "freeze_2a" else "freeze_2b_sha256"
    )
    declared_phase_sha = assert_strict_hex64(
        str(freeze_manifest.get(phase_sha_key, "")),
        field_name=f"freeze_manifest.{phase_sha_key}",
    )
    recomputed_freeze_sha = recompute_freeze_manifest_sha256(freeze_manifest)
    if (
        recomputed_freeze_sha != declared_freeze_sha
        or declared_phase_sha != declared_freeze_sha
    ):
        raise Stage2ContractViolationError(
            f"pre_eval_freeze_sha256 tamper/drift: declared {declared_freeze_sha} / "
            f"{declared_phase_sha} != recomputed {recomputed_freeze_sha}!"
        )

    role_hashes: dict[str, str] = {}
    for role_key in (
        "fit_bank_sha256",
        "eval_bank_sha256",
        "sealed_panel_public_sha256",
        "ordered_640_item_ids_sha256",
        "panel_schedule_sha256",
        "gold_test_payload_sha256",
        "sealed_panel_sha256",
        "grader_bundle_sha256",
        "grader_version_sha256",
        "roster_contract_sha256",
    ):
        role_hashes[role_key] = assert_strict_hex64(
            str(freeze_manifest.get(role_key, "")),
            field_name=f"freeze_manifest.{role_key}",
        )
    if (
        role_hashes["eval_bank_sha256"] != role_hashes["sealed_panel_public_sha256"]
        or role_hashes["gold_test_payload_sha256"] != role_hashes["sealed_panel_sha256"]
        or role_hashes["grader_version_sha256"] != role_hashes["grader_bundle_sha256"]
    ):
        raise Stage2ContractViolationError(
            "freeze_manifest public/sealed panel or grader bundle digest inconsistency!"
        )

    role_mod_shas, arm_recipe_shas = _verify_freeze_role_and_recipe_sections(
        freeze_manifest
    )
    materialized_shas = _verify_freeze_arms_for_phase(
        freeze_manifest, freeze_phase, arm_recipe_shas
    )
    agg_weights_sha = compute_aggregate_arms_weights_sha256(freeze_manifest["arms"])
    top_fw_sha = assert_strict_hex64(
        str(freeze_manifest.get("frozen_weights_sha256", "")),
        field_name="freeze_manifest.frozen_weights_sha256",
    )
    if top_fw_sha != agg_weights_sha:
        raise Stage2ContractViolationError(
            f"freeze_manifest.frozen_weights_sha256 ({top_fw_sha}) != "
            f"aggregate arm commitment SHA-256 ({agg_weights_sha})!"
        )

    chain_fields: dict[str, str] = {}
    if freeze_phase == "freeze_2b":
        for ck in (
            "parent_freeze_2a_sha256",
            "gate_2a_receipt_sha256",
            "gate_2a_claim_sha256",
        ):
            chain_fields[ck] = assert_strict_hex64(
                str(freeze_manifest.get(ck, "")),
                field_name=f"freeze_manifest.{ck}",
            )

    return {
        **role_hashes,
        **chain_fields,
        "all_arm_weight_shas": materialized_shas,
        "arm_recipe_shas": arm_recipe_shas,
        "freeze_phase": freeze_phase,
        "frozen_weights_sha256": top_fw_sha,
        "materialized_arm_weight_shas": materialized_shas,
        "pre_eval_freeze_sha256": recomputed_freeze_sha,
        "role_module_sha256s": role_mod_shas,
        "study_id": study_id,
    }


@dataclass(frozen=True)
class Freeze2ABuildConfig:
    """Optional overrides for `build_freeze_2a_manifest`."""

    study_id: str = DEFAULT_STAGE2_STUDY_ID
    grader_version_sha256: str = STAGE2_GRADER_BUNDLE_SHA256
    paired_reference_by_arm: Mapping[str, Sequence[str]] | None = None
    role_module_paths: Mapping[str, Path | str] | None = None
    arm_recipes: Mapping[str, Mapping[str, Any]] | None = None
    stage1_metadata: Mapping[str, Any] | None = None
    five_hashes: Stage2FiveHashProvenance | None = None
    trusted_arm_render_contracts: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class SealedDigestHeader:
    public_sha256: str
    sealed_sha256: str


def custodian_commit_panel(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], SealedDigestHeader]:
    """Custodian boundary. Keep the original sealed rows away from workers."""
    public = [
        canonicalize_stage2_eval_row(row, canonical_index=i)
        for i, row in enumerate(rows)
    ]
    return public, SealedDigestHeader(
        compute_eval_bank_sha256(public), compute_sealed_panel_sha256(rows)
    )


def _persist_freeze_locked(directory: Path, manifest: dict[str, Any]) -> None:
    verify_canonical_freeze_manifest(manifest)
    target = directory / f"{manifest['freeze_phase']}.json"
    raw = _canonical_bytes(manifest)
    if target.exists():
        if target.read_bytes() != raw:
            raise SealedEvalAccessViolationError("Different freeze already committed")
        return
    _atomic_write_json_bytes(target, raw)


def _read_freeze_locked(
    directory: Path, phase: str, expected_sha: str
) -> dict[str, Any]:
    try:
        raw = (directory / f"{phase}.json").read_bytes()
        doc = json.loads(raw)
    except (OSError, ValueError) as exc:
        raise SealedEvalAccessViolationError("Missing or corrupt freeze") from exc
    verified = verify_canonical_freeze_manifest(doc)
    if (
        verified["freeze_phase"] != phase
        or verified["pre_eval_freeze_sha256"] != expected_sha
        or raw != _canonical_bytes(doc)
    ):
        raise SealedEvalAccessViolationError("Persisted freeze digest mismatch")
    return doc


_TRUSTED_FREEZE_KEYS = (
    "custodian_id",
    "fit_receipt_bank_sha256s",
    "fit_receipt_sha256",
    "firewall_proof_sha256",
    "fit_receipt_metadata",
    "disjointness_audit",
    "trusted_arm_render_contracts",
    "trusted_render_contracts_sha256",
    "trusted_ordered_item_ids",
)


def _verify_trusted_freeze_fields(manifest: Mapping[str, Any]) -> None:
    assert_strict_hex64(
        str(manifest.get("custodian_id", "")), field_name="custodian_id"
    )
    if manifest.get("roster_contract_sha256") != STAGE2_ROSTER_CONTRACT_SHA256:
        raise Stage2ContractViolationError(
            "Non-fixture freeze_manifest roster_contract_sha256 != canonical "
            f"{STAGE2_ROSTER_CONTRACT_SHA256}!"
        )
    pins = _stage1_pins(manifest["stage1_reference_pins"])
    banks = manifest.get("fit_receipt_bank_sha256s", {})
    fit_meta = manifest.get("fit_receipt_metadata")
    disjoint_raw = manifest.get("disjointness_audit")
    if not isinstance(disjoint_raw, Mapping):
        raise Stage2ContractViolationError("Missing disjointness_audit mapping")
    proof_sha = assert_strict_hex64(
        str(manifest.get("firewall_proof_sha256", "")),
        field_name="firewall_proof_sha256",
    )
    audit = _fit_audit(
        banks,
        pins,
        fit_meta,
        firewall_proof_sha256=proof_sha,
        counts_by_role=disjoint_raw.get("counts_by_role"),
    )
    receipt_sha = _assert_non_placeholder_hex64(
        str(manifest.get("fit_receipt_sha256", "")),
        field_name="fit_receipt_sha256",
    )
    if (
        _canonical_bytes(disjoint_raw) != _canonical_bytes(audit)
        or receipt_sha != _canonical_sha256(audit)
        or manifest.get("fit_bank_sha256") != _canonical_sha256(banks)
    ):
        raise Stage2ContractViolationError("Fit receipt or disjointness audit drift")
    tables = manifest.get("trusted_arm_render_contracts", {})
    _verify_render_tables(
        tables, manifest.get("trusted_ordered_item_ids", []),
        pins["expected_stage1_ordered_item_ids_sha256"],
    )
    if _canonical_sha256(tables) != manifest.get("trusted_render_contracts_sha256"):
        raise Stage2ContractViolationError("Trusted render contract digest drift")


def _prepare_trusted_fields(
    rows: Sequence[Mapping[str, Any]],
    header: SealedDigestHeader,
    cfg: Freeze2ABuildConfig,
    authority: Stage2TrustedCustodian,
) -> dict[str, Any]:
    pins = _stage1_pins(cfg.stage1_metadata or {})
    if (
        not isinstance(header, SealedDigestHeader)
        or pins != authority.stage1_reference_pins
        or header.sealed_sha256 != authority.expected_stage1_sealed_panel_sha256
        or header.public_sha256 != pins["expected_stage1_public_rows_sha256"]
    ):
        raise Stage2ContractViolationError("Trusted Stage-1 header mismatch")
    banks = dict(authority.fit_receipt_bank_sha256s)
    fit_meta = (
        dict(authority.fit_receipt_metadata)
        if authority.fit_receipt_metadata is not None
        else None
    )
    audit = _fit_audit(
        banks,
        pins,
        fit_meta,
        firewall_proof_sha256=authority.firewall_proof_sha256,
        counts_by_role=authority.firewall_counts_by_role,
    )
    fields: dict[str, Any] = {
        "custodian_id": authority.custodian_id,
        "fit_receipt_bank_sha256s": banks,
        "fit_receipt_sha256": authority.fit_receipt_sha256,
        "firewall_proof_sha256": authority.firewall_proof_sha256,
        "disjointness_audit": audit,
        "trusted_ordered_item_ids": [row["item_id"] for row in rows],
        "trusted_arm_render_contracts": json.loads(
            _canonical_bytes(cfg.trusted_arm_render_contracts)
        ),
        "trusted_render_contracts_sha256": authority.trusted_render_contracts_sha256,
    }
    if fit_meta is not None:
        fields["fit_receipt_metadata"] = fit_meta
    fit_sha = _canonical_sha256(banks)
    if cfg.five_hashes and cfg.five_hashes.combined_fit_bank_sha256() != fit_sha:
        raise Stage2ContractViolationError("Fit receipt differs from five_hashes")
    _verify_trusted_freeze_fields(
        {
            **fields,
            "stage1_reference_pins": pins,
            "fit_bank_sha256": fit_sha,
            "roster_contract_sha256": STAGE2_ROSTER_CONTRACT_SHA256,
        }
    )
    return fields


def build_freeze_2a_manifest(
    eval_bank: Sequence[Mapping[str, Any]],
    *,
    claim_dir: Path,
    committed_sealed_digest_header: SealedDigestHeader,
    gate2a_weight_materializer_fn: ArmWeightMaterializerFn,
    config: Freeze2ABuildConfig | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Persist the parent and primary study/panel identity before either look."""
    extra = _pop_known_kwargs(
        kwargs, frozenset({"custodian"}), context="build_freeze_2a_manifest"
    )
    custodian: Stage2TrustedCustodian | None = extra.get("custodian")
    directory = _require_claim_dir(claim_dir)
    cfg = config or Freeze2ABuildConfig()
    panel = verify_repeated_panel_cross_scale_eligibility(
        eval_bank, cfg.stage1_metadata
    )
    fixture = panel["structural_fixture_only"]
    _validate_canonical_or_fixture_paired_references(
        cfg.paired_reference_by_arm, is_fixture=bool(fixture)
    )
    if fixture and (
        custodian is not None
        or (cfg.stage1_metadata or {}).get("structural_fixture_only") is False
        or not all(row.get("structural_fixture_only") is True for row in eval_bank)
    ):
        raise Stage2ContractViolationError("Missing production Stage-1 pins")
    trusted: dict[str, Any] = {}
    if not fixture:
        custodian = _require_custodian(custodian)
        trusted = _prepare_trusted_fields(
            eval_bank, committed_sealed_digest_header, cfg, custodian
        )
    guard = Stage2EvalSplitAccessGuard(
        panel["sealed_panel_public_sha256"], claim_dir=directory,
        role_bank_sha256s=trusted.get("fit_receipt_bank_sha256s"),
        structural_fixture_only=fixture, custodian=custodian,
    )
    with _study_lock(directory, fixture):
        _require_new_study_locked(directory)
        reservation: dict[str, Any] | None = None
        registered = False
        if custodian is not None:
            reservation = custodian.reserve_study(directory, cfg.study_id)
        try:
            doc = _assemble_freeze_2a(
                eval_bank, committed_sealed_digest_header,
                gate2a_weight_materializer_fn, cfg, trusted,
            )
            if custodian is not None and reservation is not None:
                custodian.register_study_freeze_2a(reservation, doc)
                registered = True
            _persist_freeze_locked(directory, doc)
            _write_two_gate_state_locked(guard, {
                "study_id": cfg.study_id,
                "sealed_panel_public_sha256": doc["eval_bank_sha256"],
                "freeze_2a_sha256": doc["freeze_2a_sha256"],
                "state": TWO_GATE_STATE_UNINITIALIZED,
                "looks_consumed": 0,
            })
        except BaseException:
            if custodian is not None and reservation is not None and not registered:
                custodian.rollback_build_2a(reservation, reservation["build_nonce"])
            raise
        return doc


def _assemble_freeze_2a(
    eval_bank: Sequence[Mapping[str, Any]],
    header: SealedDigestHeader,
    gate2a_weight_materializer_fn: ArmWeightMaterializerFn,
    cfg: Freeze2ABuildConfig,
    trusted: Mapping[str, Any],
) -> dict[str, Any]:
    eval_sha = compute_eval_bank_sha256(eval_bank)
    ordered_ids_sha = compute_ordered_640_item_ids_sha256(eval_bank)
    panel_sched_sha = compute_panel_schedule_sha256(eval_bank)
    if not isinstance(header, SealedDigestHeader) or header.public_sha256 != eval_sha:
        raise Stage2ContractViolationError("Custodian panel commitment mismatch")
    sealed_panel_sha = assert_strict_hex64(
        header.sealed_sha256, field_name="sealed_sha256"
    )
    panel = verify_repeated_panel_cross_scale_eligibility(
        eval_bank, cfg.stage1_metadata
    )
    checked_grader = assert_strict_hex64(
        cfg.grader_version_sha256, field_name="grader_version_sha256"
    )
    validated_paired = _validate_canonical_or_fixture_paired_references(
        cfg.paired_reference_by_arm,
        is_fixture=bool(panel["structural_fixture_only"]),
    )
    roster_sha = compute_roster_contract_sha256(validated_paired)
    role_mod_shas = compute_and_verify_four_role_module_sha256s(cfg.role_module_paths)

    eff_recipes = (
        {k: dict(v) for k, v in cfg.arm_recipes.items()}
        if cfg.arm_recipes is not None
        else build_canonical_20_arm_recipes()
    )
    eff_recipes = json.loads(_canonical_bytes(eff_recipes))
    agg_recipes_sha = compute_aggregate_20_arm_recipes_sha256(eff_recipes)
    mat_2a = _hash_arms_locked(
        gate2a_weight_materializer_fn,
        required_arms=STAGE2_GATE_2A_DECISION_ARMS,
    )
    arms_doc = _build_freeze_2a_arms_section(mat_2a, eff_recipes)
    agg_weights_sha = compute_aggregate_arms_weights_sha256(arms_doc)

    if panel["structural_fixture_only"]:
        banks = {"P_enc": "1" * 64, "D_kl_train": "2" * 64, "D_kl_val": "3" * 64}
    else:
        banks = trusted["fit_receipt_bank_sha256s"]
    eff_five = cfg.five_hashes or Stage2FiveHashProvenance(
        p_enc_bank_sha256=banks["P_enc"],
        d_kl_train_bank_sha256=banks["D_kl_train"],
        d_kl_val_bank_sha256=banks["D_kl_val"],
        d_eval_sealed_bank_sha256=eval_sha,
        frozen_weights_sha256=agg_weights_sha,
    )
    checked_five = eff_five.validate()
    if checked_five["d_eval_sealed_bank_sha256"] != eval_sha:
        raise Stage2ContractViolationError(
            "five_hashes.d_eval_sealed_bank_sha256 != eval_bank_sha256!"
        )
    if checked_five["frozen_weights_sha256"] != agg_weights_sha:
        raise Stage2ContractViolationError(
            "five_hashes.frozen_weights_sha256 must match Freeze-2A commitment "
            f"weights SHA-256 ({agg_weights_sha})!"
        )
    fit_sha = eff_five.combined_fit_bank_sha256()

    freeze_core = {
        **trusted,
        "structural_fixture_only": panel["structural_fixture_only"],
        "stage1_reference_pins": {
            key: value for key, value in (cfg.stage1_metadata or {}).items()
            if key.startswith("expected_stage1_")
        },
        "aggregate_20_arm_recipes_sha256": agg_recipes_sha,
        "all_20_arm_recipes": dict(sorted(eff_recipes.items())),
        "arms": arms_doc,
        "eval_bank_sha256": eval_sha,
        "fit_bank_sha256": fit_sha,
        "freeze_phase": "freeze_2a",
        "frozen_weights_sha256": agg_weights_sha,
        "gate_2a_materialized_arms": {
            arm: dict(arms_doc[arm]) for arm in sorted(STAGE2_GATE_2A_DECISION_ARMS)
        },
        "gate_2b_deferred_arms": {
            arm: dict(arms_doc[arm]) for arm in sorted(STAGE2_GATE_2B_REMAINING_ARMS)
        },
        "gold_test_payload_sha256": sealed_panel_sha,
        "grader_bundle_sha256": checked_grader,
        "grader_version_sha256": checked_grader,
        "ordered_640_item_ids_sha256": ordered_ids_sha,
        "panel_schedule_sha256": panel_sched_sha,
        "role_module_sha256s": role_mod_shas,
        "roster_contract_sha256": roster_sha,
        "sealed_panel_public_sha256": eval_sha,
        "sealed_panel_sha256": sealed_panel_sha,
        "study_id": cfg.study_id,
    }
    freeze_2a_sha = recompute_freeze_manifest_sha256(freeze_core)
    return {
        **freeze_core,
        "freeze_2a_sha256": freeze_2a_sha,
        "pre_eval_freeze_sha256": freeze_2a_sha,
    }


@dataclass(frozen=True)
class Freeze2BBuildConfig:
    """Optional overrides for `build_freeze_2b_manifest`."""

    gate2b_arm_recipes: Mapping[str, Mapping[str, Any]] | None = None
    role_module_paths: Mapping[str, Path | str] | None = None


Gate2BMaterializer = Callable[[Mapping[str, Stage2ArmRecipeSpec]], Mapping[str, Any]]


def build_freeze_2b_manifest(
    freeze_2a_manifest: Mapping[str, Any],
    *,
    gate2a_receipt: Mapping[str, Any],
    gate2b_weight_materializer_fn: Gate2BMaterializer,
    claim_dir: Path,
    config: Freeze2BBuildConfig | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Reserve the only child build against a pinned PROCEED receipt."""
    extra = _pop_known_kwargs(
        kwargs, frozenset({"custodian"}), context="build_freeze_2b_manifest"
    )
    custodian: Stage2TrustedCustodian | None = extra.get("custodian")
    directory = _require_claim_dir(claim_dir)
    verified = verify_canonical_freeze_manifest(freeze_2a_manifest)
    fixture = freeze_2a_manifest["structural_fixture_only"]
    authority: Stage2TrustedCustodian | None = None
    record: dict[str, Any] = {}
    if not fixture:
        authority = _require_custodian(custodian)
        record = authority.require_record(directory, freeze_2a_manifest)
        if (
            record["state"] != "DECIDED_2A_PROCEED"
            or "freeze_2b_sha256" in record
            or freeze_2a_manifest.get("custodian_id") != authority.custodian_id
            or record["receipt_sha256"] != gate2a_receipt.get("receipt_sha256")
            or record["claim_sha256"] != gate2a_receipt.get("claim_identity_sha256")
        ):
            raise SealedEvalAccessViolationError("No matching PROCEED authorization")
    with _study_lock(directory, fixture):
        parent = _read_freeze_locked(
            directory, "freeze_2a", verified["pre_eval_freeze_sha256"],
        )
        if (directory / "freeze_2b.json").exists():
            raise SealedEvalAccessViolationError("Freeze-2B already committed")
        building: dict[str, Any] | None = None
        committed_2b = False
        if authority is not None:
            building = authority.begin_build_2b(record)
        try:
            child = _assemble_freeze_2b_locked(
                parent, gate2a_receipt, gate2b_weight_materializer_fn,
                directory, config or Freeze2BBuildConfig(),
            )
            if authority is not None and building is not None:
                authority.finalize_build_2b(
                    building, building["build_nonce"], child["freeze_2b_sha256"]
                )
                committed_2b = True
            _persist_freeze_locked(directory, child)
        except BaseException:
            if authority is not None and building is not None and not committed_2b:
                authority.rollback_build_2b(building, building["build_nonce"])
            raise
        return child


def _assemble_freeze_2b_locked(
    freeze_2a_manifest: Mapping[str, Any],
    gate2a_receipt: Mapping[str, Any],
    gate2b_weight_materializer_fn: Gate2BMaterializer,
    claim_dir: Path,
    cfg: Freeze2BBuildConfig,
) -> dict[str, Any]:
    v2a = verify_canonical_freeze_manifest(freeze_2a_manifest)
    if v2a["freeze_phase"] != "freeze_2a":
        raise Stage2ContractViolationError(
            "build_freeze_2b_manifest requires a verified Freeze-2A parent manifest!"
        )

    live_roles = compute_and_verify_four_role_module_sha256s(cfg.role_module_paths)
    if live_roles != v2a["role_module_sha256s"]:
        raise SealedEvalAccessViolationError(
            "Role module source SHA-256 drift between Freeze-2A and Freeze-2B!"
        )

    g2a_rec_sha, g2a_claim_sha, scores = _verify_persisted_gate2a_proceed_state(
        claim_dir=claim_dir,
        study_id=v2a["study_id"],
        panel_public_sha=v2a["sealed_panel_public_sha256"],
        expected_freeze_2a_sha=v2a["pre_eval_freeze_sha256"],
        gate2a_receipt=gate2a_receipt,
    )

    _verify_inherited_arms(freeze_2a_manifest, scores, freeze_2a_manifest)
    locked_recipes = freeze_2a_manifest["all_20_arm_recipes"]
    typed = {}
    for arm in STAGE2_GATE_2B_REMAINING_ARMS:
        typed[arm] = _verified_recipe(arm, locked_recipes[arm])
        if cfg.gate2b_arm_recipes is not None:
            _verified_recipe(arm, cfg.gate2b_arm_recipes.get(arm, {}))
    mat_2b = _hash_arms_locked(
        lambda: gate2b_weight_materializer_fn(MappingProxyType(typed)),
        required_arms=STAGE2_GATE_2B_REMAINING_ARMS,
    )
    arms_2b_all: dict[str, dict[str, Any]] = {}
    for arm_id in sorted(STAGE2_GATE_2A_DECISION_ARMS):
        arms_2b_all[arm_id] = dict(freeze_2a_manifest["arms"][arm_id])
    g2b_mat_only: dict[str, dict[str, Any]] = {}
    for arm_id in sorted(STAGE2_GATE_2B_REMAINING_ARMS):
        w_sha = str(mat_2b[arm_id]["live_weight_sha256"])
        rec_sha = v2a["arm_recipe_shas"][arm_id]
        entry = {
            "frozen_weights_sha256": w_sha,
            "live_weight_sha256": w_sha,
            "indexed_checkpoint": mat_2b[arm_id].get("indexed_checkpoint"),
            "phase": "gate_2b_materialized",
            "recipe_sha256": rec_sha,
            "tensor_count": int(mat_2b[arm_id]["tensor_count"]),
            "total_tensor_bytes": int(mat_2b[arm_id]["total_tensor_bytes"]),
            "weights_sha256": w_sha,
        }
        arms_2b_all[arm_id] = entry
        g2b_mat_only[arm_id] = dict(entry)

    agg_20_weights_sha = compute_aggregate_arms_weights_sha256(arms_2b_all)
    freeze_2b_core = {
        **{k: freeze_2a_manifest[k] for k in _TRUSTED_FREEZE_KEYS
           if k in freeze_2a_manifest},
        "structural_fixture_only": freeze_2a_manifest["structural_fixture_only"],
        "stage1_reference_pins": freeze_2a_manifest["stage1_reference_pins"],
        "aggregate_20_arm_recipes_sha256": freeze_2a_manifest[
            "aggregate_20_arm_recipes_sha256"
        ],
        "all_20_arm_recipes": dict(sorted(locked_recipes.items())),
        "arms": dict(sorted(arms_2b_all.items())),
        "eval_bank_sha256": v2a["eval_bank_sha256"],
        "fit_bank_sha256": v2a["fit_bank_sha256"],
        "freeze_phase": "freeze_2b",
        "frozen_weights_sha256": agg_20_weights_sha,
        "gate_2a_claim_sha256": g2a_claim_sha,
        "gate_2a_materialized_arms": dict(
            freeze_2a_manifest["gate_2a_materialized_arms"]
        ),
        "gate_2a_receipt_sha256": g2a_rec_sha,
        "gate_2b_materialized_arms": g2b_mat_only,
        "gold_test_payload_sha256": v2a["gold_test_payload_sha256"],
        "grader_bundle_sha256": v2a["grader_bundle_sha256"],
        "grader_version_sha256": v2a["grader_version_sha256"],
        "ordered_640_item_ids_sha256": v2a["ordered_640_item_ids_sha256"],
        "panel_schedule_sha256": v2a["panel_schedule_sha256"],
        "parent_freeze_2a_sha256": v2a["pre_eval_freeze_sha256"],
        "role_module_sha256s": live_roles,
        "roster_contract_sha256": v2a["roster_contract_sha256"],
        "sealed_panel_public_sha256": v2a["sealed_panel_public_sha256"],
        "sealed_panel_sha256": v2a["sealed_panel_sha256"],
        "study_id": v2a["study_id"],
    }
    freeze_2b_sha = recompute_freeze_manifest_sha256(freeze_2b_core)
    return {
        **freeze_2b_core,
        "freeze_2b_sha256": freeze_2b_sha,
        "pre_eval_freeze_sha256": freeze_2b_sha,
    }


build_default_wave3_freeze_manifest = build_freeze_2a_manifest


@dataclass(frozen=True)
class PreJudgeValidationContract:
    """Production Wave-3 contract (internal frozen binary grader ONLY; 0 callbacks!)."""

    five_hashes: Stage2FiveHashProvenance | None = None
    freeze_manifest: Mapping[str, Any] | None = None
    gold_test_payload_sha256: str | None = None
    grader_version_sha256: str = STAGE2_GRADER_BUNDLE_SHA256
    enforce_named_stage2_roster: bool = True
    paired_reference_by_arm: Mapping[str, Sequence[str]] | None = None
    gate_id: str = "gate_2a_decision_6"
    panel_id: str = "stage1_exact_repeated_panel_640"
    for_cross_scale_comparison: bool = False
    panel_source_metadata: Mapping[str, Any] | None = None
    role_module_paths: Mapping[str, Path | str] | None = None
    stage1_reference_pins: Mapping[str, str] | None = None


Stage2EvaluationContract = PreJudgeValidationContract


def validate_dataset_provenance_bindings(
    benchmarks: Sequence[Stage2EvalBenchmarkSpec] = STAGE2_AA_MIRROR_BENCHMARKS,
) -> dict[str, Any]:
    """Verify 40-hex dataset commit SHAs, split/config names, and 640-item total."""
    if not benchmarks:
        raise Stage2ContractViolationError("Benchmark list cannot be empty!")
    total_items = 0
    bindings: list[dict[str, Any]] = []
    for bench in benchmarks:
        if not HEX40_RE.fullmatch(bench.pinned_revision_sha):
            raise Stage2ContractViolationError(
                f"Invalid 40-hex revision SHA on {bench.benchmark_id}: "
                f"{bench.pinned_revision_sha!r}"
            )
        if not bench.hf_split or not bench.hf_dataset_id:
            raise Stage2ContractViolationError(
                f"Missing split or dataset ID on {bench.benchmark_id}"
            )
        if (
            bench.max_new_tokens <= 0
            or bench.max_new_tokens > STAGE2_EVAL_MAX_NEW_TOKENS_CAP
        ):
            raise Stage2ContractViolationError(
                f"Invalid max_new_tokens={bench.max_new_tokens} on {bench.benchmark_id}"
            )
        total_items += bench.n_items
        cfg_out: str | list[str] | None = (
            list(bench.hf_config)
            if isinstance(bench.hf_config, tuple)
            else bench.hf_config
        )
        bindings.append(
            {
                "benchmark_id": bench.benchmark_id,
                "grader_rule": bench.grader_rule,
                "hf_config": cfg_out,
                "hf_dataset_id": bench.hf_dataset_id,
                "hf_split": bench.hf_split,
                "max_new_tokens": bench.max_new_tokens,
                "n_items": bench.n_items,
                "pinned_revision_sha": bench.pinned_revision_sha,
                "split_selection_rule": bench.split_selection_rule,
            }
        )
    if total_items != STAGE2_TOTAL_EVAL_ITEMS:
        raise Stage2ContractViolationError(
            f"Expected {STAGE2_TOTAL_EVAL_ITEMS} total items, got {total_items}"
        )
    return {
        "benchmarks_verified": len(bindings),
        "bindings": bindings,
        "stage1b_repeated_panel_revision_matches": len(bindings),
        "total_items": total_items,
    }


def _validate_single_wave3_output_row(
    row: Mapping[str, Any],
    expected_by_id: Mapping[str, dict[str, Any]],
    arm_name: str,
) -> tuple[str, int]:
    """Validate `(item_id, prompt_sha256, sub_benchmark, max_new_tokens, response)`."""
    if not isinstance(row, Mapping) or "item_id" not in row:
        raise Stage2ContractViolationError(f"Arm '{arm_name}' row missing item_id!")
    iid = str(row["item_id"])
    if iid not in expected_by_id:
        raise Stage2ContractViolationError(
            f"Arm '{arm_name}' contains unknown item_id '{iid}'"
        )
    exp = expected_by_id[iid]
    _bind_and_validate_generated_row(exp, row, int(exp["max_new_tokens"]))
    if "tokenizer_sha256" not in row or "rendered_input_ids_sha256" not in row:
        raise Stage2ContractViolationError(f"Missing trusted render fields on {iid}")
    if row.get("public_prompt_sha256") != exp["prompt_sha256"]:
        raise Stage2ContractViolationError(f"Raw public prompt mismatch on {iid}")
    return iid, int(exp["schedule_index"])


def _verify_five_hashes_against_manifest(
    five_hashes: Stage2FiveHashProvenance | None,
    verified_fman: Mapping[str, Any],
    expected_bank_sha: str,
) -> None:
    """Verify `five_hashes` against `expected_bank_sha` and `verified_fman`."""
    if five_hashes is None:
        return
    checked_five = five_hashes.validate()
    if checked_five["d_eval_sealed_bank_sha256"] != expected_bank_sha:
        raise Stage2ContractViolationError(
            "five_hashes.d_eval_sealed_bank_sha256 != expected_eval_bank SHA-256!"
        )
    if checked_five["frozen_weights_sha256"] != verified_fman["frozen_weights_sha256"]:
        raise Stage2ContractViolationError(
            "five_hashes.frozen_weights_sha256 != manifest frozen_weights_sha256!"
        )
    expected_fit_sha = five_hashes.combined_fit_bank_sha256()
    if verified_fman["fit_bank_sha256"] != expected_fit_sha:
        raise Stage2ContractViolationError(
            f"freeze_manifest.fit_bank_sha256 ({verified_fman['fit_bank_sha256']}) "
            f"!= five_hashes fit digest ({expected_fit_sha})"
        )


def _verify_production_contract(
    contract: PreJudgeValidationContract, manifest: Mapping[str, Any]
) -> None:
    _validate_canonical_or_fixture_paired_references(
        contract.paired_reference_by_arm, is_fixture=False
    )
    if manifest.get("roster_contract_sha256") != STAGE2_ROSTER_CONTRACT_SHA256:
        raise Stage2ContractViolationError(
            "Production manifest roster_contract_sha256 != canonical!"
        )
    pins = _stage1_pins(
        contract.stage1_reference_pins or contract.panel_source_metadata or {}
    )
    if (
        contract.gold_test_payload_sha256 != pins["expected_stage1_sealed_panel_sha256"]
        or manifest["stage1_reference_pins"] != pins
        or (contract.panel_source_metadata or {}).get("structural_fixture_only")
    ):
        raise Stage2ContractViolationError("Contract Stage-1 gold/pins mismatch")
    for key, value in pins.items():
        if (contract.panel_source_metadata or {}).get(key, value) != value:
            raise Stage2ContractViolationError(f"Conflicting metadata pin {key}")


def _verify_contract_and_freeze_manifest_zero_gold_touch(
    expected_eval_bank: Sequence[Mapping[str, Any]],
    arm_shards: Mapping[str, Sequence[Mapping[str, Any]]],
    cfg: PreJudgeValidationContract,
    expected_bank_sha: str,
) -> dict[str, Any]:
    """Verify freeze manifest, role module SHAs, & public panel (`0` gold reads!)."""
    if cfg.gate_id not in VALID_STAGE2_GATE_IDS:
        raise Stage2ContractViolationError(f"Unsupported gate_id={cfg.gate_id!r}!")
    must_match_stage1_panel = (
        cfg.panel_id == "stage1_exact_repeated_panel_640"
        or cfg.for_cross_scale_comparison
    )
    if must_match_stage1_panel or cfg.panel_source_metadata is not None:
        verify_repeated_panel_cross_scale_eligibility(
            expected_eval_bank, cfg.panel_source_metadata
        )

    checked_grader_sha = assert_strict_hex64(
        cfg.grader_version_sha256, field_name="grader_version_sha256"
    )
    if checked_grader_sha != STAGE2_GRADER_BUNDLE_SHA256:
        raise Stage2ContractViolationError(
            f"Production grader_bundle_sha256 mismatch: {checked_grader_sha} != "
            f"frozen {STAGE2_GRADER_BUNDLE_SHA256} (0 external graders permitted)!"
        )

    if not isinstance(cfg.freeze_manifest, Mapping):
        raise Stage2ContractViolationError(
            "freeze_manifest with per-arm weights_sha256 is mandatory!"
        )
    verified_fman = verify_canonical_freeze_manifest(cfg.freeze_manifest)
    fixture = cfg.freeze_manifest["structural_fixture_only"]
    if not fixture:
        _verify_production_contract(cfg, cfg.freeze_manifest)
    if fixture and (
        cfg.for_cross_scale_comparison
        or (cfg.panel_source_metadata or {}).get("cross_scale_comparison_permitted")
    ):
        raise Stage2ContractViolationError("cross_scale_comparison_permitted=False")
    live_roles = compute_and_verify_four_role_module_sha256s(cfg.role_module_paths)
    if live_roles != verified_fman["role_module_sha256s"]:
        raise SealedEvalAccessViolationError(
            "Live on-disk role module source SHA-256 mismatch vs freeze_manifest!"
        )

    committed_gold_sha = verified_fman["gold_test_payload_sha256"]
    if cfg.gold_test_payload_sha256 is not None and (
        assert_strict_hex64(
            cfg.gold_test_payload_sha256, field_name="gold_test_payload_sha256"
        )
        != committed_gold_sha
    ):
        raise Stage2ContractViolationError(
            f"gold_test_payload_sha256 mismatch vs committed {committed_gold_sha}"
        )

    expected_panel_sched_sha = compute_panel_schedule_sha256(expected_eval_bank)
    expected_ordered_ids_sha = compute_ordered_640_item_ids_sha256(expected_eval_bank)
    validated_paired = _validate_canonical_or_fixture_paired_references(
        cfg.paired_reference_by_arm,
        is_fixture=bool(fixture) and not cfg.enforce_named_stage2_roster,
    )
    expected_roster_sha = compute_roster_contract_sha256(validated_paired)
    _verify_five_hashes_against_manifest(
        cfg.five_hashes, verified_fman, expected_bank_sha
    )

    if (
        verified_fman["eval_bank_sha256"] != expected_bank_sha
        or verified_fman["panel_schedule_sha256"] != expected_panel_sched_sha
        or verified_fman["ordered_640_item_ids_sha256"] != expected_ordered_ids_sha
        or verified_fman["grader_version_sha256"] != checked_grader_sha
        or verified_fman["roster_contract_sha256"] != expected_roster_sha
    ):
        raise Stage2ContractViolationError(
            "freeze_manifest eval/panel/ordered_ids/grader/roster digest mismatch!"
        )

    mat_arm_shas = verified_fman["materialized_arm_weight_shas"]
    missing_in_fman = [arm for arm in sorted(arm_shards) if arm not in mat_arm_shas]
    if missing_in_fman:
        raise Stage2ContractViolationError(
            f"freeze_manifest missing materialized live weights for arms: "
            f"{missing_in_fman}"
        )

    return {
        "structural_fixture_only": fixture,
        "indexed_checkpoints": {
            arm: cfg.freeze_manifest["arms"][arm].get("indexed_checkpoint")
            for arm in sorted(arm_shards)
        },
        "all_arm_weight_shas": mat_arm_shas,
        "arm_recipe_shas": verified_fman["arm_recipe_shas"],
        "arm_weight_shas": {arm: mat_arm_shas[arm] for arm in sorted(arm_shards)},
        "eval_bank_sha256": expected_bank_sha,
        "fit_bank_sha256": verified_fman["fit_bank_sha256"],
        "freeze_phase": verified_fman["freeze_phase"],
        "frozen_weights_sha256": verified_fman["frozen_weights_sha256"],
        "gate_id": cfg.gate_id,
        "gold_test_payload_sha256": committed_gold_sha,
        "grader_bundle_sha256": checked_grader_sha,
        "grader_version_sha256": checked_grader_sha,
        "ordered_640_item_ids_sha256": expected_ordered_ids_sha,
        "panel_schedule_sha256": expected_panel_sched_sha,
        "pre_eval_freeze_sha256": verified_fman["pre_eval_freeze_sha256"],
        "role_module_sha256s": live_roles,
        "roster_contract_sha256": expected_roster_sha,
        "sealed_panel_public_sha256": expected_bank_sha,
        "sealed_panel_sha256": verified_fman["sealed_panel_sha256"],
        "study_id": verified_fman["study_id"],
    }


def _verify_single_shard_envelope_and_rows(
    outer_arm_id: str,
    s_idx: int,
    shard: Mapping[str, Any],
    pinned_env: Mapping[str, Any],
    expected_by_id: Mapping[str, dict[str, Any]],
) -> tuple[str, list[tuple[int, str, Mapping[str, Any]]]]:
    """Enforce outer-arm binding, per-shard 64-hex digests, & within-shard order."""
    if str(shard.get("arm_id", "")) != outer_arm_id:
        raise Stage2ContractViolationError(
            f"Outer-arm binding mismatch on '{outer_arm_id}' shard {s_idx}: "
            f"shard['arm_id']={shard.get('arm_id')!r} != {outer_arm_id!r}"
        )
    if "arm_name" in shard and str(shard["arm_name"]) != outer_arm_id:
        raise Stage2ContractViolationError(
            f"Conflicting arm_name on '{outer_arm_id}' shard {s_idx}!"
        )

    exp_arm_w_sha = pinned_env["arm_weight_shas"][outer_arm_id]
    act_arm_w_sha = assert_strict_hex64(
        str(shard.get("arm_weights_sha256", "")),
        field_name=f"{outer_arm_id}:shard[{s_idx}]:arm_weights_sha256",
    )
    if act_arm_w_sha != exp_arm_w_sha:
        raise Stage2ContractViolationError(
            f"Arm weights SHA-256 mismatch on '{outer_arm_id}' shard {s_idx}: "
            f"{act_arm_w_sha} != {exp_arm_w_sha}"
        )

    for digest_key in (
        "pre_eval_freeze_sha256",
        "fit_bank_sha256",
        "eval_bank_sha256",
        "gold_test_payload_sha256",
        "grader_version_sha256",
    ):
        act_d = assert_strict_hex64(
            str(shard.get(digest_key, "")),
            field_name=f"{outer_arm_id}:shard[{s_idx}]:{digest_key}",
        )
        if act_d != pinned_env[digest_key]:
            raise Stage2ContractViolationError(
                f"Per-shard {digest_key} mismatch on '{outer_arm_id}' shard {s_idx}: "
                f"{act_d} != {pinned_env[digest_key]}"
            )
    if "panel_schedule_sha256" in shard:
        act_ps = assert_strict_hex64(
            str(shard["panel_schedule_sha256"]),
            field_name=f"{outer_arm_id}:shard[{s_idx}]:panel_schedule_sha256",
        )
        if act_ps != pinned_env["panel_schedule_sha256"]:
            raise Stage2ContractViolationError(
                f"Per-shard panel_schedule_sha256 mismatch on '{outer_arm_id}'!"
            )

    role_val = str(shard.get("shard_role", ""))
    if role_val not in VALID_WAVE3_SHARD_ROLES:
        raise Stage2ContractViolationError(
            f"Invalid or missing shard_role={role_val!r} on '{outer_arm_id}' "
            f"shard {s_idx}"
        )

    shard_rows = shard.get("rows")
    if not isinstance(shard_rows, Sequence) or not shard_rows:
        raise Stage2ContractViolationError(
            f"Arm '{outer_arm_id}' shard {s_idx} has empty/invalid rows!"
        )

    indexed_rows: list[tuple[int, str, Mapping[str, Any]]] = []
    prev_sched_idx = -1
    for row in shard_rows:
        iid, sched_idx = _validate_single_wave3_output_row(
            row, expected_by_id, outer_arm_id
        )
        if sched_idx <= prev_sched_idx:
            raise Stage2ContractViolationError(
                f"Non-monotonic or duplicate within-shard item order on "
                f"'{outer_arm_id}' shard {s_idx} at '{iid}'!"
            )
        prev_sched_idx = sched_idx
        indexed_rows.append((sched_idx, iid, row))
    return role_val, indexed_rows


def _submission_render_tables(
    rows: Sequence[Mapping[str, Any]],
    manifest: Mapping[str, Any] | None,
    shards: Mapping[str, Any],
) -> Mapping[str, Any]:
    if manifest is None:
        raise Stage2ContractViolationError("Missing freeze_manifest")
    if not manifest["structural_fixture_only"]:
        return manifest["trusted_arm_render_contracts"]
    if not all(row.get("structural_fixture_only") is True for row in rows):
        raise Stage2ContractViolationError("Production rows in fixture evaluation")
    fixture = _trusted_render_table(rows, build_offline_synthetic_fast_tokenizer())
    return dict.fromkeys(shards, fixture)


def _validate_pre_judge_public_and_shards_zero_gold_touch(
    expected_eval_bank: Sequence[Mapping[str, Any]],
    arm_shards: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    contract: PreJudgeValidationContract | None = None,
) -> dict[str, Any]:
    """Validate public panel, role SHAs, freeze, & shards (`0` `gold_target` reads!)."""
    cfg = contract or PreJudgeValidationContract()
    expected_bank_sha = assert_strict_hex64(
        compute_eval_bank_sha256(expected_eval_bank),
        field_name="eval_bank_sha256",
    )
    paired_map = _verify_wave3_arm_roster_and_references(arm_shards, cfg)
    pinned_env = _verify_contract_and_freeze_manifest_zero_gold_touch(
        expected_eval_bank,
        arm_shards,
        cfg,
        expected_bank_sha,
    )
    provenance = validate_dataset_provenance_bindings()
    expected_by_id = _build_expected_eval_lookup(expected_eval_bank)
    render_tables = _submission_render_tables(
        expected_eval_bank, cfg.freeze_manifest, arm_shards
    )

    global_shard_roles: set[str] = set()
    arm_summaries: dict[str, dict[str, Any]] = {}
    realigned_rows_by_arm: dict[str, list[dict[str, Any]]] = {}

    for outer_arm_id in sorted(arm_shards.keys()):
        table = render_tables[outer_arm_id]
        for iid, meta in expected_by_id.items():
            meta["tokenizer_sha256"] = table["trusted_tokenizer_sha256"]
            meta["rendered_input_ids_sha256"] = table[
                "trusted_per_item_rendered_input_ids_sha256"
            ][iid]
        shards = arm_shards[outer_arm_id]
        if not shards:
            raise Stage2ContractViolationError(
                f"Arm '{outer_arm_id}' has 0 shards!"
            )
        prev_shard_max_idx = -1
        seen_ids: list[str] = []
        by_id_for_arm: dict[str, dict[str, Any]] = {}

        for s_idx, shard in enumerate(shards):
            s_role, indexed_rows = _verify_single_shard_envelope_and_rows(
                outer_arm_id, s_idx, shard, pinned_env, expected_by_id
            )
            global_shard_roles.add(s_role)
            cur_min_idx = indexed_rows[0][0]
            cur_max_idx = indexed_rows[-1][0]
            if cur_min_idx <= prev_shard_max_idx:
                raise Stage2ContractViolationError(
                    f"Overlapping or misordered shard partition on "
                    f"'{outer_arm_id}' shard {s_idx}: "
                    f"min_idx={cur_min_idx} <= prev_max_idx={prev_shard_max_idx}"
                )
            prev_shard_max_idx = cur_max_idx
            for _, iid, row in indexed_rows:
                seen_ids.append(iid)
                by_id_for_arm[iid] = dict(row)

        if len(seen_ids) != len(set(seen_ids)) or set(seen_ids) != set(
            expected_by_id.keys()
        ):
            missing = len(set(expected_by_id.keys()) - set(seen_ids))
            extra = len(set(seen_ids) - set(expected_by_id.keys()))
            raise Stage2ContractViolationError(
                f"640-ID bijection breach for arm '{outer_arm_id}': "
                f"missing={missing}, extra={extra}"
            )
        realigned_rows_by_arm[outer_arm_id] = [
            by_id_for_arm[str(frozen_r["item_id"])]
            for frozen_r in expected_eval_bank
        ]
        tokenizers = {r["tokenizer_sha256"] for r in by_id_for_arm.values()}
        if len(tokenizers) != 1:
            raise Stage2ContractViolationError(f"Tokenizer drift within {outer_arm_id}")
        arm_summaries[outer_arm_id] = {
            "tokenizer_sha256": next(iter(tokenizers)),
            "ordered_rendered_input_ids_sha256": hashlib.sha256(
                _canonical_bytes([
                    row["rendered_input_ids_sha256"]
                    for row in realigned_rows_by_arm[outer_arm_id]
                ])
            ).hexdigest(),
            "arm_weights_sha256": pinned_env["arm_weight_shas"][outer_arm_id],
            "item_count": len(seen_ids),
            "paired_references": list(paired_map.get(outer_arm_id, ())),
            "shard_count": len(shards),
            "verified_640_payload_bijection": True,
            "verified_monotonic_shard_partitions": True,
        }

        if arm_summaries[outer_arm_id]["ordered_rendered_input_ids_sha256"] != (
            table["trusted_ordered_rendered_input_ids_sha256"]
        ):
            raise Stage2ContractViolationError("Ordered input digest mismatch")

    if len(global_shard_roles) != 1:
        raise Stage2ContractViolationError(
            f"Conflicting shard_role values across shards/arms: {global_shard_roles}"
        )

    return {
        "structural_fixture_only": pinned_env["structural_fixture_only"],
        "indexed_checkpoints": pinned_env["indexed_checkpoints"],
        "all_arm_weight_shas": pinned_env["all_arm_weight_shas"],
        "arm_count": len(arm_summaries),
        "arm_recipe_shas": pinned_env["arm_recipe_shas"],
        "arm_summaries": arm_summaries,
        "dataset_provenance": provenance,
        "eval_bank_sha256": expected_bank_sha,
        "fit_bank_sha256": pinned_env["fit_bank_sha256"],
        "freeze_phase": pinned_env["freeze_phase"],
        "frozen_weights_sha256": pinned_env["frozen_weights_sha256"],
        "gate_id": pinned_env["gate_id"],
        "gold_test_payload_sha256": pinned_env["gold_test_payload_sha256"],
        "grader_bundle_sha256": pinned_env["grader_bundle_sha256"],
        "grader_version_sha256": pinned_env["grader_version_sha256"],
        "ordered_640_item_ids_sha256": pinned_env["ordered_640_item_ids_sha256"],
        "paired_reference_by_arm": {k: list(v) for k, v in sorted(paired_map.items())},
        "panel_schedule_sha256": pinned_env["panel_schedule_sha256"],
        "pre_eval_freeze_sha256": pinned_env["pre_eval_freeze_sha256"],
        "realigned_rows_by_arm": realigned_rows_by_arm,
        "role_module_sha256s": pinned_env["role_module_sha256s"],
        "roster_contract_sha256": pinned_env["roster_contract_sha256"],
        "sealed_panel_public_sha256": expected_bank_sha,
        "sealed_panel_sha256": pinned_env["sealed_panel_sha256"],
        "shard_role": next(iter(global_shard_roles)),
        "study_id": pinned_env["study_id"],
        "total_items_verified": len(expected_by_id),
        "zero_silent_reference_omissions": True,
    }


def validate_pre_judge_eval_shards(
    expected_eval_bank: Sequence[Mapping[str, Any]],
    arm_shards: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    contract: PreJudgeValidationContract | None = None,
    guard: Stage2EvalSplitAccessGuard | None = None,
) -> dict[str, Any]:
    """Validate public inputs only. Gold verification follows durable admission."""
    manifest = contract.freeze_manifest if contract else None
    if contract and manifest and manifest.get("structural_fixture_only") is False:
        if guard is None:
            raise SealedEvalAccessViolationError("Require a custodian-bound guard")
        gate = "2A" if contract.gate_id == "gate_2a_decision_6" else "2B"
        admission = _authorize_gate(guard, gate, contract, arm_shards)
        if admission.submissions is not None:
            arm_shards = admission.submissions
    return _validate_pre_judge_public_and_shards_zero_gold_touch(
        expected_eval_bank, arm_shards, contract=contract
    )


def compute_per_arm_canonical_responses_sha256(
    realigned_rows_by_arm: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, str]:
    """Compute canonical 64-hex SHA-256 of exact submitted responses for each arm."""
    out: dict[str, str] = {}
    for arm_id in sorted(realigned_rows_by_arm.keys()):
        canon_rows = [
            {
                "rendered_input_ids_sha256": r["rendered_input_ids_sha256"],
                "tokenizer_sha256": r["tokenizer_sha256"],
                "actual_generated_tokens": int(r["actual_generated_tokens"]),
                "item_id": str(r["item_id"]),
                "max_new_tokens": int(r["max_new_tokens"]),
                "prompt_sha256": str(r["prompt_sha256"]),
                "response_text": str(r["response_text"]),
                "sub_benchmark": str(r["sub_benchmark"]),
            }
            for r in realigned_rows_by_arm[arm_id]
        ]
        raw = json.dumps(canon_rows, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        out[arm_id] = hashlib.sha256(raw).hexdigest()
    return out


def compute_sealed_claim_identity_sha256(
    verified: Mapping[str, Any],
) -> tuple[str, dict[str, Any]]:
    """Bind `claim_identity_sha256` to panel, freeze, role SHAs, & responses."""
    realigned = verified["realigned_rows_by_arm"]
    ordered_roster = sorted(realigned.keys())
    per_arm_resp_shas = compute_per_arm_canonical_responses_sha256(realigned)
    per_arm_weight_shas = {
        arm_id: str(verified["arm_summaries"][arm_id]["arm_weights_sha256"])
        for arm_id in ordered_roster
    }
    claim_doc = {
        "eval_bank_sha256": str(verified["eval_bank_sha256"]),
        "fit_bank_sha256": str(verified["fit_bank_sha256"]),
        "freeze_phase": str(verified["freeze_phase"]),
        "gate_id": str(verified["gate_id"]),
        "gold_test_payload_sha256": str(verified["gold_test_payload_sha256"]),
        "grader_bundle_sha256": str(verified["grader_bundle_sha256"]),
        "grader_version_sha256": str(verified["grader_version_sha256"]),
        "ordered_640_item_ids_sha256": str(verified["ordered_640_item_ids_sha256"]),
        "ordered_arm_roster": ordered_roster,
        "panel_schedule_sha256": str(verified["panel_schedule_sha256"]),
        "per_arm_canonical_responses_sha256": per_arm_resp_shas,
        "per_arm_weights_sha256": per_arm_weight_shas,
        "pre_eval_freeze_sha256": str(verified["pre_eval_freeze_sha256"]),
        "role_module_sha256s": dict(sorted(verified["role_module_sha256s"].items())),
        "sealed_panel_public_sha256": str(verified["sealed_panel_public_sha256"]),
        "sealed_panel_sha256": str(verified["sealed_panel_sha256"]),
        "study_id": str(verified["study_id"]),
    }
    raw = json.dumps(claim_doc, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest(), claim_doc


def _verify_guard_and_live_arm_weights_before_claim(
    guard: Stage2EvalSplitAccessGuard,
    verified: Mapping[str, Any],
    live_weights_digest_fn: ArmWeightMaterializerFn,
) -> dict[str, str]:
    """Verify guard binding & real materialized tensors/shards BEFORE look consume."""
    if not guard.frozen or guard.frozen_weights_sha256 is None:
        guard.pre_freeze_sealed_attempts += 1
        raise SealedEvalAccessViolationError(
            "Forbidden pre-freeze access to D_eval_sealed!"
        )
    if (
        guard.bound_eval_bank_sha256 != verified["eval_bank_sha256"]
        or guard.bound_pre_eval_freeze_sha256 != verified["pre_eval_freeze_sha256"]
        or guard.bound_gold_test_payload_sha256 != verified["gold_test_payload_sha256"]
        or guard.bound_fit_bank_sha256 != verified["fit_bank_sha256"]
        or guard.bound_panel_schedule_sha256 != verified["panel_schedule_sha256"]
        or guard.bound_grader_version_sha256 != verified["grader_version_sha256"]
        or guard.bound_roster_contract_sha256 != verified["roster_contract_sha256"]
        or guard.frozen_weights_sha256 != verified["frozen_weights_sha256"]
    ):
        raise SealedEvalAccessViolationError(
            "Guard is not bound to the verified canonical freeze_manifest "
            "(eval_bank / pre_eval_freeze / gold_test_payload / frozen_weights drift)!"
        )

    requested_arms = sorted(verified["realigned_rows_by_arm"].keys())
    live_hashed = _hash_arms_locked(
        live_weights_digest_fn, required_arms=requested_arms
    )
    checked_live: dict[str, str] = {}
    for arm_id in requested_arms:
        live_arm_sha = str(live_hashed[arm_id]["live_weight_sha256"])
        expected_arm_sha = str(verified["arm_summaries"][arm_id]["arm_weights_sha256"])
        if (
            live_hashed[arm_id].get("indexed_checkpoint")
            != verified["indexed_checkpoints"][arm_id]
            or live_arm_sha != expected_arm_sha
            or guard.bound_arm_weights_sha256.get(arm_id) != expected_arm_sha
        ):
            raise SealedEvalAccessViolationError(
                f"Live materialized weights SHA-256 mismatch on '{arm_id}': "
                f"{live_arm_sha} != frozen {expected_arm_sha}!"
            )
        checked_live[arm_id] = live_arm_sha
    return checked_live


def _grade_realigned_arms_with_hierarchical_bootstrap(
    expected_eval_bank: Sequence[Mapping[str, Any]],
    realigned: Mapping[str, Sequence[Mapping[str, Any]]],
    arm_weight_shas: Mapping[str, str],
    paired_refs_map: Mapping[str, Sequence[str]],
) -> dict[str, dict[str, Any]]:
    """Grade arms ONLY with internal frozen binary graders & `0.25 x 4` bootstrap."""
    warm_jobs: list[tuple[str, str, dict[str, Any]]] = []
    for arm_rows in realigned.values():
        for frozen_item, sub_row in zip(expected_eval_bank, arm_rows, strict=True):
            sb = str(
                frozen_item.get("sub_benchmark", frozen_item.get("benchmark_id", ""))
            )
            if _is_coding_sub_benchmark(sb):
                prep = _prepare_coding_exec_job(frozen_item, sub_row)
                if prep is not None:
                    warm_jobs.append(prep)
    _execute_coding_jobs_isolated_per_item(warm_jobs)

    per_arm_sub_scores: dict[str, dict[str, list[float]]] = {}
    per_arm_sub_ids: dict[str, dict[str, list[str]]] = {}
    per_arm_paired_items: dict[str, list[dict[str, Any]]] = {}

    for arm_id in sorted(realigned.keys()):
        arm_rows = realigned[arm_id]
        sb_scores: dict[str, list[float]] = {}
        sb_ids: dict[str, list[str]] = {}
        paired_items: list[dict[str, Any]] = []
        for frozen_item, sub_row in zip(expected_eval_bank, arm_rows, strict=True):
            iid = str(frozen_item["item_id"])
            sb = canonicalize_aa_mirror_subbenchmark_name(
                str(sub_row["sub_benchmark"])
            )
            if _is_coding_sub_benchmark(sb):
                raw_sc = grade_coding_submission_isolated_subprocess(
                    frozen_item, sub_row
                )
                sc = validate_strict_binary_item_score(
                    raw_sc, context=f"coding:{arm_id}:{iid}"
                )
            else:
                sc = validate_strict_binary_item_score(
                    grade_non_coding_eval_item(frozen_item, sub_row),
                    context=f"non_coding:{arm_id}:{iid}",
                )
            sb_scores.setdefault(sb, []).append(sc)
            sb_ids.setdefault(sb, []).append(iid)
            paired_items.append({"item_id": iid, "score": sc, "sub_benchmark": sb})
        per_arm_sub_scores[arm_id] = sb_scores
        per_arm_sub_ids[arm_id] = sb_ids
        per_arm_paired_items[arm_id] = paired_items

    return _build_hierarchical_arm_score_records(
        per_arm_sub_scores,
        per_arm_sub_ids,
        per_arm_paired_items,
        arm_weight_shas,
        paired_refs_map,
    )


def _build_hierarchical_arm_score_records(
    per_arm_sub_scores: Mapping[str, Mapping[str, Sequence[float]]],
    per_arm_sub_ids: Mapping[str, Mapping[str, Sequence[str]]],
    per_arm_paired_items: Mapping[str, Sequence[Mapping[str, Any]]],
    arm_weight_shas: Mapping[str, str],
    paired_refs_map: Mapping[str, Sequence[str]],
) -> dict[str, dict[str, Any]]:
    """Compute `0.25 x 4` single-arm composites & paired hierarchical bootstrap CIs."""
    arms_out: dict[str, dict[str, Any]] = {}
    for arm_id in sorted(per_arm_sub_scores.keys()):
        single_boot = compute_hierarchical_aa_mirror_bootstrap(
            per_arm_sub_scores[arm_id],
            config=HierarchicalBootstrapConfig(
                item_ids_by_subbenchmark=per_arm_sub_ids[arm_id],
            ),
        )
        paired_deltas: dict[str, Any] = {}
        for ref_arm in paired_refs_map.get(arm_id, ()):
            if ref_arm in per_arm_sub_scores:
                ref_boot = compute_hierarchical_aa_mirror_bootstrap(
                    per_arm_sub_scores[arm_id],
                    config=HierarchicalBootstrapConfig(
                        reference_scores_by_subbenchmark=per_arm_sub_scores[ref_arm],
                        item_ids_by_subbenchmark=per_arm_sub_ids[arm_id],
                        reference_item_ids_by_subbenchmark=per_arm_sub_ids[ref_arm],
                    ),
                )
                paired_deltas[ref_arm] = ref_boot["paired_delta_vs_reference"]

        paired_items_list = [dict(x) for x in per_arm_paired_items[arm_id]]
        unweighted_mean = sum(float(x["score"]) for x in paired_items_list) / float(
            len(paired_items_list)
        )
        comp_idx = single_boot["aa_mirror_composite_index"]
        arms_out[arm_id] = {
            "aa_mirror_composite_95ci": single_boot["aa_mirror_composite_95ci"],
            "aa_mirror_composite_index": comp_idx,
            "arm_weights_sha256": str(arm_weight_shas[arm_id]),
            "item_count": len(paired_items_list),
            "paired_deltas_vs_references": paired_deltas,
            "paired_item_scores": paired_items_list,
            "pillar_95ci": single_boot["pillar_95ci"],
            "pillar_scores": single_boot["pillar_scores"],
            "pillar_weights": single_boot["pillar_weights"],
            "score": comp_idx,
            "subbenchmark_95ci": single_boot["subbenchmark_95ci"],
            "subbenchmark_scores": single_boot["subbenchmark_scores"],
            "unweighted_item_mean": round(unweighted_mean, 6),
        }
    return arms_out


@dataclass(frozen=True)
class _ReceiptDirectory:
    """Read-only locator for the already admitted parent gate."""

    claim_dir: Path

    def durable_state_path(self) -> Path:
        return self.claim_dir / DURABLE_TWO_GATE_STATE_FILENAME


def _read_two_gate_state_locked(
    guard: Stage2EvalSplitAccessGuard | _ReceiptDirectory,
    *,
    study_id: str,
    panel_public_sha: str,
) -> dict[str, Any]:
    """Read the local state mirror and verify its study and public panel."""
    st_path = guard.durable_state_path()
    try:
        doc = json.loads(st_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SealedEvalAccessViolationError(
            f"State directory missing or corrupt {st_path}: {exc}"
        ) from exc

    state_val = str(doc.get("state", ""))
    if state_val not in VALID_TWO_GATE_STATES:
        raise SealedEvalAccessViolationError(
            f"Unknown durable Two-Gate state {state_val!r}!"
        )
    if (
        str(doc.get("study_id", "")) != study_id
        or str(doc.get("sealed_panel_public_sha256", "")) != panel_public_sha
    ):
        raise SealedEvalAccessViolationError(
            "State directory already locked to a different "
            f"(study_id, sealed_panel_public_sha256)=({doc.get('study_id')!r}, "
            f"{doc.get('sealed_panel_public_sha256')!r}); cross-panel reuse forbidden!"
        )
    return dict(doc)


def _write_two_gate_state_locked(
    guard: Stage2EvalSplitAccessGuard,
    state_doc: Mapping[str, Any],
) -> None:
    """Persist canonical Two-Gate state atomically (`os.replace` + `fsync`)."""
    raw = json.dumps(dict(state_doc), sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    _atomic_write_json_bytes(guard.durable_state_path(), raw)
    guard.authorized_sealed_looks = int(state_doc.get("looks_consumed", 0))


def _persist_canonical_gate_receipt_locked(
    guard: Stage2EvalSplitAccessGuard,
    *,
    gate_key: str,
    claim_identity_sha256: str,
    result_payload: Mapping[str, Any],
) -> tuple[dict[str, Any], str]:
    """Persist canonical Gate-2A or Gate-2B receipt JSON + `.sha256` atomically."""
    enriched = {
        **dict(result_payload),
        "claim_identity_sha256": claim_identity_sha256,
        "claim_slot": gate_key,
    }
    raw = json.dumps(enriched, sort_keys=True, separators=(",", ":")).encode("utf-8")
    rec_sha = hashlib.sha256(raw).hexdigest()
    rec_name = (
        GATE_2A_RECEIPT_FILENAME
        if gate_key == "gate_2a_decision_6"
        else GATE_2B_RECEIPT_FILENAME
    )
    sha_name = (
        GATE_2A_RECEIPT_SHA_FILENAME
        if gate_key == "gate_2a_decision_6"
        else GATE_2B_RECEIPT_SHA_FILENAME
    )
    _atomic_write_json_bytes(guard.claim_dir / rec_name, raw)
    _atomic_write_json_bytes(
        guard.claim_dir / sha_name, f"{rec_sha}\n".encode()
    )
    return json.loads(raw.decode("utf-8")), rec_sha


def _load_verified_canonical_gate_receipt_locked(
    guard: Stage2EvalSplitAccessGuard | _ReceiptDirectory,
    *,
    gate_key: str,
    expected_claim_sha: str,
    expected_receipt_sha: str,
) -> tuple[dict[str, Any], str]:
    """Load & verify SHA-256 + `claim_identity_sha256` of persisted gate receipt."""
    rec_name = (
        GATE_2A_RECEIPT_FILENAME
        if gate_key == "gate_2a_decision_6"
        else GATE_2B_RECEIPT_FILENAME
    )
    sha_name = (
        GATE_2A_RECEIPT_SHA_FILENAME
        if gate_key == "gate_2a_decision_6"
        else GATE_2B_RECEIPT_SHA_FILENAME
    )
    rec_p = guard.claim_dir / rec_name
    sha_p = guard.claim_dir / sha_name
    if not rec_p.exists() or not sha_p.exists():
        raise SealedEvalAccessViolationError(
            f"Missing persisted on-disk receipt for '{gate_key}' in "
            f"{guard.claim_dir}!"
        )
    try:
        raw = rec_p.read_bytes()
        disk_sha = sha_p.read_text(encoding="ascii").strip()
    except (OSError, UnicodeError) as exc:
        raise SealedEvalAccessViolationError("Unreadable persisted receipt") from exc

    recomputed = hashlib.sha256(raw).hexdigest()
    if recomputed != disk_sha or recomputed != expected_receipt_sha:
        raise SealedEvalAccessViolationError(
            f"Persisted '{gate_key}' receipt SHA-256 tamper detected: "
            f"{recomputed} != {expected_receipt_sha}!"
        )
    payload = json.loads(raw.decode("utf-8"))
    if str(payload.get("claim_identity_sha256", "")) != expected_claim_sha:
        raise SealedEvalAccessViolationError(
            f"Persisted '{gate_key}' receipt claim_identity_sha256 mismatch!"
        )
    return payload, recomputed


def _verify_persisted_gate2a_proceed_state(
    *,
    claim_dir: Path,
    study_id: str,
    panel_public_sha: str,
    expected_freeze_2a_sha: str,
    gate2a_receipt: Mapping[str, Any],
) -> tuple[str, str, dict[str, Any]]:
    """Verify the Gate-2A PROCEED receipt and claim against the local mirror."""
    supplied_rec_sha = assert_strict_hex64(
        str(gate2a_receipt.get("receipt_sha256", "")),
        field_name="gate2a_receipt.receipt_sha256",
    )
    supplied_claim_sha = assert_strict_hex64(
        str(gate2a_receipt.get("claim_identity_sha256", "")),
        field_name="gate2a_receipt.claim_identity_sha256",
    )
    temp_guard = _ReceiptDirectory(claim_dir)
    st = _read_two_gate_state_locked(
        temp_guard, study_id=study_id, panel_public_sha=panel_public_sha
    )
    cur_state = str(st.get("state", ""))
    if cur_state == TWO_GATE_STATE_2A_TERMINAL_STOP:
        raise SealedEvalAccessViolationError(
            "Gate 2B blocked: Gate 2A decision was STOP"
        )
    if cur_state != TWO_GATE_STATE_2A_PROCEED:
        raise SealedEvalAccessViolationError(
            f"Gate 2B / Freeze-2B blocked: illegal Two-Gate state {cur_state!r}"
        )
    if (
        str(st.get("gate_2a_receipt_sha256", "")) != supplied_rec_sha
        or str(st.get("gate_2a_claim_sha256", "")) != supplied_claim_sha
        or str(st.get("freeze_2a_sha256", "")) != expected_freeze_2a_sha
    ):
        raise SealedEvalAccessViolationError(
            "Supplied Gate-2A receipt/claim/freeze digest != persisted state!"
        )
    g2a_payload, _ = _load_verified_canonical_gate_receipt_locked(
        temp_guard,
        gate_key="gate_2a_decision_6",
        expected_claim_sha=supplied_claim_sha,
        expected_receipt_sha=supplied_rec_sha,
    )
    if _canonical_bytes(gate2a_receipt.get("payload")) != _canonical_bytes(g2a_payload):
        raise SealedEvalAccessViolationError("Gate-2A payload differs from disk")

    decision = str(g2a_payload.get("gate_decision", ""))
    if decision == "STOP":
        raise SealedEvalAccessViolationError(
            "Gate 2B blocked: Gate 2A decision was STOP"
        )
    if decision != "PROCEED_TO_GATE_2B":
        raise SealedEvalAccessViolationError(
            f"Gate 2B blocked: invalid Gate-2A decision {decision!r}"
        )
    g2a_arms = g2a_payload.get("arms")
    if not isinstance(g2a_arms, Mapping) or set(g2a_arms.keys()) != set(
        STAGE2_GATE_2A_DECISION_ARMS
    ):
        raise SealedEvalAccessViolationError(
            "Gate 2B blocked: Gate-2A receipt does not contain exact 6 Gate-2A arms!"
        )
    return supplied_rec_sha, supplied_claim_sha, g2a_payload


class _ReadOnceSealedRowsSnapshot(Sequence[dict[str, Any]]):
    """Capture each caller-owned eval row ONCE into a private JSON deep copy."""

    def __init__(self, source: Sequence[Mapping[str, Any]]) -> None:
        self._source = source
        self._length = len(source)
        self._captured: dict[int, dict[str, Any]] = {}

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index: int | slice) -> Any:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self._length))]
        if index < 0:
            index += self._length
        if index < 0 or index >= self._length:
            raise IndexError(index)
        if index not in self._captured:
            src_row = self._source[index]
            if not isinstance(src_row, Mapping):
                raise Stage2ContractViolationError(
                    f"Sealed eval row {index} must be a Mapping!"
                )
            plain = {str(k): src_row[k] for k in list(src_row.keys())}
            self._captured[index] = json.loads(_canonical_bytes(plain))
        return self._captured[index]

    def freeze(self) -> tuple[dict[str, Any], ...]:
        if len(self._captured) != self._length:
            raise SealedEvalAccessViolationError(
                "Incomplete private sealed eval snapshot after digest check!"
            )
        return tuple(self._captured[i] for i in range(self._length))


def _abort_two_gate_state_locked(
    guard: Stage2EvalSplitAccessGuard,
    state_doc: Mapping[str, Any],
) -> None:
    """Persist permanent `TERMINAL_ABORT` after look reservation failure."""
    _write_two_gate_state_locked(
        guard,
        {**dict(state_doc), "state": TWO_GATE_STATE_TERMINAL_ABORT},
    )


def _verify_sealed_panel_gold_after_look_reserved(
    guard: Stage2EvalSplitAccessGuard,
    expected_eval_bank: Sequence[Mapping[str, Any]],
    verified: Mapping[str, Any],
    state_doc: Mapping[str, Any],
) -> tuple[dict[str, Any], ...]:
    """Snapshot & verify ALL panel commitments ONLY AFTER look reservation."""
    try:
        capturing_view = _ReadOnceSealedRowsSnapshot(expected_eval_bank)
        actual_sealed_sha = compute_sealed_panel_sha256(capturing_view)
        snapshot_rows = capturing_view.freeze()
        actual_public_sha = compute_eval_bank_sha256(snapshot_rows)
        actual_ids_sha = compute_ordered_640_item_ids_sha256(snapshot_rows)
        actual_sched_sha = compute_panel_schedule_sha256(snapshot_rows)
    except (
        Stage2ContractViolationError,
        SealedEvalAccessViolationError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        RuntimeError,
    ) as exc:
        _abort_two_gate_state_locked(guard, state_doc)
        if not guard.structural_fixture_only:
            raise SealedEvalAccessViolationError(
                "Malformed live sealed rows"
            ) from exc
        raise
    except BaseException:
        _abort_two_gate_state_locked(guard, state_doc)
        raise

    sealed_mismatch = actual_sealed_sha != verified["sealed_panel_sha256"] or (
        not guard.structural_fixture_only
        and actual_sealed_sha != guard.sealed_header_sha256
    )
    public_mismatch = (
        actual_public_sha != verified["eval_bank_sha256"]
        or actual_public_sha != verified["sealed_panel_public_sha256"]
        or actual_ids_sha != verified["ordered_640_item_ids_sha256"]
        or actual_sched_sha != verified["panel_schedule_sha256"]
    )
    if sealed_mismatch or public_mismatch:
        _abort_two_gate_state_locked(guard, state_doc)
        raise SealedEvalAccessViolationError(
            f"Sealed panel gold/test payload tamper detected post-reservation: "
            f"{actual_sealed_sha} != {verified['sealed_panel_sha256']}!"
        )
    return snapshot_rows


def _score_gate2a_from_private_snapshot(
    guard: Stage2EvalSplitAccessGuard,
    expected_eval_bank: Sequence[Mapping[str, Any]],
    verified: Mapping[str, Any],
    in_flight_doc: Mapping[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Snapshot sealed panel once, grade 6 arms on snapshot, verify 5 pairs."""
    snapshot_rows = _verify_sealed_panel_gold_after_look_reserved(
        guard, expected_eval_bank, verified, in_flight_doc
    )
    realigned = verified["realigned_rows_by_arm"]
    arm_w_shas = {
        arm: str(verified["arm_summaries"][arm]["arm_weights_sha256"])
        for arm in sorted(realigned)
    }
    try:
        arms_scores = _grade_realigned_arms_with_hierarchical_bootstrap(
            snapshot_rows,
            realigned,
            arm_w_shas,
            verified["paired_reference_by_arm"],
        )
        if not verified["structural_fixture_only"]:
            _verify_canonical_paired_delta_completeness(
                arms_scores, gate_phase="gate_2a"
            )
    except Exception:
        _abort_two_gate_state_locked(guard, in_flight_doc)
        raise
    return arms_scores, arm_w_shas


def evaluate_sealed_wave3_arms_consume_once(
    guard: Stage2EvalSplitAccessGuard,
    expected_eval_bank: Sequence[Mapping[str, Any]],
    arm_shards: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    contract: PreJudgeValidationContract,
    live_weights_digest_fn: ArmWeightMaterializerFn,
) -> dict[str, Any]:
    """Route through Two-Gate state machine (flat 20-arm bypass refused!)."""
    if (
        contract.gate_id == "full_20_arm_single_look"
        or len(arm_shards) == len(STAGE2_WAVE3_NAMED_ARM_ROSTER)
    ):
        raise SealedEvalAccessViolationError(
            "Flat 20-arm sealed evaluation is forbidden in production; execute "
            "strictly via Freeze-2A -> Gate-2A (6 arms) -> Freeze-2B -> Gate-2B (14)!"
        )
    if contract.gate_id == "gate_2a_decision_6":
        return evaluate_gate_2a_decision_consume_once(
            guard,
            expected_eval_bank,
            arm_shards,
            contract=contract,
            live_weights_digest_fn=live_weights_digest_fn,
        )
    raise SealedEvalAccessViolationError(
        "Direct Gate-2B execution via evaluate_sealed_wave3_arms_consume_once is "
        "forbidden; use evaluate_gate_2b_conditional_remaining14_consume_once "
        "with verified Gate-2A receipt and chained Freeze-2B manifest!"
    )


_CUSTODY_TO_LOCAL_STATE = {
    "REGISTERED": TWO_GATE_STATE_UNINITIALIZED,
    "DECIDED_2A_PROCEED": TWO_GATE_STATE_2A_PROCEED,
    "REGISTERED_2B": TWO_GATE_STATE_2A_PROCEED,
    "COMPLETED_2B": TWO_GATE_STATE_2B_TERMINAL_COMPLETE,
}


@dataclass
class _GateAdmission:
    """Only a successful CAS owner can publish or abort an in-flight look."""

    gate: str
    authority: Stage2TrustedCustodian | None = None
    record: dict[str, Any] | None = None
    bundle: str = ""
    pending: dict[str, Any] | None = None
    submissions: dict[str, Any] | None = None

    def check_mirror(self, local: Mapping[str, Any]) -> None:
        if self.record is None:
            return
        record = self.record
        if (
            _CUSTODY_TO_LOCAL_STATE[record["state"]] != local["state"]
            or local.get("looks_consumed") != record.get("looks_consumed", 0)
            or local.get("freeze_2a_sha256") != record["freeze_2a_sha256"]
            or any(local.get(k) != v for k, v in record.get("mirror", {}).items())
        ):
            raise SealedEvalAccessViolationError("Local state differs from custodian")

    def claim(self, claim_sha: str) -> None:
        if self.authority is not None and self.record is not None:
            self.pending = self.authority._transition(
                self.record, f"CLAIM_{self.gate}_IN_FLIGHT",
                submission_bundle_sha256=self.bundle, claim_sha256=claim_sha,
                retry_state="TERMINAL_ABORT",
                looks_consumed=1 if self.gate == "2A" else 2,
            )

    def finish(self, decision: str, receipt: str) -> None:
        if self.authority is None or self.pending is None:
            return
        prefix = "gate_" + self.gate.lower()
        self.authority._transition(
            self.pending, decision, receipt_sha256=receipt, retry_state=decision,
            mirror={
                **self.pending.get("mirror", {}),
                prefix + "_receipt_sha256": receipt,
                prefix + "_claim_sha256": self.pending["claim_sha256"],
            },
        )
        self.pending = None


def _authorize_gate(
    guard: Stage2EvalSplitAccessGuard,
    gate: str,
    contract: PreJudgeValidationContract,
    shards: Mapping[str, Any],
) -> _GateAdmission:
    manifest = contract.freeze_manifest
    if not isinstance(manifest, Mapping):
        raise Stage2ContractViolationError("Missing freeze_manifest")
    if guard.structural_fixture_only is not manifest.get("structural_fixture_only"):
        raise SealedEvalAccessViolationError("Guard not bound to fixture mode")
    if guard.structural_fixture_only:
        if not isinstance(guard.custodian, _FixtureCustodian):
            raise SealedEvalAccessViolationError("Invalid fixture authority")
        return _GateAdmission(gate)
    authority = _require_custodian(guard.custodian)
    record = authority.require_record(guard.claim_dir, manifest)
    allowed = (
        {"REGISTERED", "DECIDED_2A_PROCEED", "REGISTERED_2B"} if gate == "2A"
        else {"REGISTERED_2B", "COMPLETED_2B"}
    )
    if record["state"] not in allowed or manifest["freeze_phase"] != (
        "freeze_" + gate.lower()
    ):
        raise SealedEvalAccessViolationError("Gate not authorized")
    if (
        guard.bound_custodian_id != authority.custodian_id
        or manifest.get("custodian_id") != authority.custodian_id
        or record.get("custodian_id") != authority.custodian_id
        or guard.bound_freeze_2a_sha256 != record["freeze_2a_sha256"]
        or guard.bound_study_id != record["study_id"]
        or guard.stage1_reference_pins != record["stage1_reference_pins"]
        or guard.role_bank_sha256s != record["fit_receipt_bank_sha256s"]
        or guard.sealed_header_sha256 != record["sealed_panel_sha256"]
        or manifest.get("sealed_panel_sha256") != guard.sealed_header_sha256
    ):
        raise SealedEvalAccessViolationError("Guard differs from registration")
    _verify_production_contract(contract, manifest)
    verify_canonical_freeze_manifest(manifest)
    # Validate a private copy of the exact bytes committed by the claim.
    raw = _canonical_bytes(shards)
    bundle = hashlib.sha256(raw).hexdigest()
    cached = (
        record["state"] in {"DECIDED_2A_PROCEED", "REGISTERED_2B"}
        if gate == "2A"
        else record["state"] == "COMPLETED_2B"
    )
    if cached and record["submission_bundle_sha256"] != bundle:
        raise SealedEvalAccessViolationError("Different submission bundle")
    return _GateAdmission(
        gate, authority, record, bundle, submissions=json.loads(raw)
    )


@contextlib.contextmanager
def _admit_gate(
    guard: Stage2EvalSplitAccessGuard,
    gate: str,
    contract: PreJudgeValidationContract,
    shards: Mapping[str, Any],
) -> Iterator[_GateAdmission]:
    # Reject races observed between preflight and local state inspection.
    admission = _authorize_gate(guard, gate, contract, shards)
    with _study_lock(guard.claim_dir, guard.structural_fixture_only):
        authority = admission.authority
        if authority and (
            authority.backend.read(guard.bound_study_id) != admission.record
        ):
            raise SealedEvalAccessViolationError("Concurrent gate attempt")
        try:
            yield admission
        finally:
            if authority and admission.pending is not None:
                authority._transition(admission.pending, "TERMINAL_ABORT")


def evaluate_gate_2a_decision_consume_once(
    guard: Stage2EvalSplitAccessGuard,
    expected_eval_bank: Sequence[Mapping[str, Any]],
    gate2a_arm_shards: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    contract: PreJudgeValidationContract,
    live_weights_digest_fn: ArmWeightMaterializerFn,
) -> dict[str, Any]:
    """Look 1 (`Gate 2A`): `(a) state -> (b) public/live -> (c) reserve -> (d) gold`."""
    with _admit_gate(
        guard, "2A", contract, gate2a_arm_shards
    ) as admission:
        if not guard.frozen or guard.frozen_weights_sha256 is None:
            guard.pre_freeze_sealed_attempts += 1
            raise SealedEvalAccessViolationError(
                "Forbidden pre-freeze access to D_eval_sealed in Gate 2A!"
            )
        st_pre = _read_two_gate_state_locked(
            guard,
            study_id=guard.bound_study_id,
            panel_public_sha=guard.bound_eval_bank_sha256,
        )
        admission.check_mirror(st_pre)
        cur_state = str(st_pre["state"])
        if cur_state == TWO_GATE_STATE_2A_TERMINAL_STOP:
            raise SealedEvalAccessViolationError(
                "Gate 2A re-grading refused: study terminated at GATE_2A_TERMINAL_STOP!"
            )
        if cur_state not in {
            TWO_GATE_STATE_UNINITIALIZED,
            TWO_GATE_STATE_2A_PROCEED,
        }:
            raise SealedEvalAccessViolationError(
                f"Gate 2A blocked by durable Two-Gate state {cur_state!r}!"
            )

        _read_freeze_locked(
            guard.claim_dir, "freeze_2a", str(st_pre["freeze_2a_sha256"])
        )
        if guard.bound_freeze_2a_sha256 != st_pre["freeze_2a_sha256"]:
            raise SealedEvalAccessViolationError("different claim_identity_sha256")
        gate2a_contract = replace(
            contract, enforce_named_stage2_roster=True, gate_id="gate_2a_decision_6"
        )
        verified = _validate_pre_judge_public_and_shards_zero_gold_touch(
            expected_eval_bank,
            gate2a_arm_shards if admission.submissions is None
            else admission.submissions,
            contract=gate2a_contract,
        )
        if verified["freeze_phase"] != "freeze_2a":
            raise Stage2ContractViolationError(
                "Gate 2A requires freeze_phase='freeze_2a'!"
            )
        if set(verified["arm_recipe_shas"].keys()) != set(
            STAGE2_WAVE3_NAMED_ARM_ROSTER
        ):
            raise Stage2ContractViolationError(
                "Freeze-2A MUST lock all 20 Stage-2 arm recipes before Look 1!"
            )
        checked_live_map = _verify_guard_and_live_arm_weights_before_claim(
            guard, verified, live_weights_digest_fn
        )
        claim_id_sha, claim_doc = compute_sealed_claim_identity_sha256(verified)
        live_summary_sha = hashlib.sha256(
            json.dumps(
                checked_live_map, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()

        if cur_state == TWO_GATE_STATE_2A_PROCEED:
            if str(st_pre.get("gate_2a_claim_sha256", "")) != claim_id_sha:
                raise SealedEvalAccessViolationError(
                    "Gate 2A already consumed with a different claim_identity_sha256; "
                    "re-grading or stale cache return forbidden!"
                )
            cached_payload, cached_sha = _load_verified_canonical_gate_receipt_locked(
                guard,
                gate_key="gate_2a_decision_6",
                expected_claim_sha=claim_id_sha,
                expected_receipt_sha=str(st_pre["gate_2a_receipt_sha256"]),
            )
            guard.cached_idempotent_retries += 1
            guard.authorized_sealed_looks = int(st_pre["looks_consumed"])
            return {
                "authorized_sealed_looks": guard.authorized_sealed_looks,
                "cached_idempotent_retries": guard.cached_idempotent_retries,
                "claim_identity_sha256": claim_id_sha,
                "claim_slot": "gate_2a_decision_6",
                "from_idempotent_cache": True,
                "live_weights_sha256_reverified": live_summary_sha,
                "payload": cached_payload,
                "receipt_sha256": cached_sha,
            }

        # (c) Persist durable look consumption & finalized response digests BEFORE gold!
        in_flight_doc = {
            "freeze_2a_sha256": verified["pre_eval_freeze_sha256"],
            "gate_2a_claim_sha256": claim_id_sha,
            "gate_2a_per_arm_responses_sha256": claim_doc[
                "per_arm_canonical_responses_sha256"
            ],
            "looks_consumed": 1,
            "sealed_panel_public_sha256": verified["sealed_panel_public_sha256"],
            "state": TWO_GATE_STATE_2A_IN_FLIGHT,
            "study_id": verified["study_id"],
        }
        admission.claim(claim_id_sha)
        _write_two_gate_state_locked(guard, in_flight_doc)

        # (d) ONLY NOW snapshot sealed panel once, verify commitments, & grade!
        arms_scores, arm_w_shas = _score_gate2a_from_private_snapshot(
            guard, expected_eval_bank, verified, in_flight_doc
        )

        decision, criteria_doc = _compute_gate_2a_decision_and_criteria(arms_scores)
        result_payload = {
            **(
                {"custodian_id": contract.freeze_manifest["custodian_id"]}
                if "custodian_id" in contract.freeze_manifest
                else {}
            ),
            "structural_fixture_only": verified["structural_fixture_only"],
            "cross_scale_comparison_permitted": not verified["structural_fixture_only"],
            "arms": arms_scores,
            "per_arm_render_bindings": verified["arm_summaries"],
            "gate_2a_materialized_arms": contract.freeze_manifest[
                "gate_2a_materialized_arms"
            ],
            "per_arm_weights_sha256": dict(arm_w_shas),
            "estimator": "equal_4_pillar_0p25x4_hierarchical_paired_bootstrap",
            "eval_bank_sha256": verified["eval_bank_sha256"],
            "fit_bank_sha256": verified["fit_bank_sha256"],
            "freeze_2a_sha256": verified["pre_eval_freeze_sha256"],
            "freeze_phase": "freeze_2a",
            "gate_2a_criteria": criteria_doc,
            "gate_decision": decision,
            "gate_id": "gate_2a_decision_6",
            "gold_test_payload_sha256": verified["gold_test_payload_sha256"],
            "grader_bundle_sha256": verified["grader_bundle_sha256"],
            "grader_version_sha256": verified["grader_version_sha256"],
            "ordered_640_item_ids_sha256": verified["ordered_640_item_ids_sha256"],
            "panel_schedule_sha256": verified["panel_schedule_sha256"],
            "per_arm_sealed_eval_counts": dict.fromkeys(sorted(arms_scores), 1),
            "pre_eval_freeze_sha256": verified["pre_eval_freeze_sha256"],
            "role_module_sha256s": verified["role_module_sha256s"],
            "roster_contract_sha256": verified["roster_contract_sha256"],
            "sealed_panel_public_sha256": verified["sealed_panel_public_sha256"],
            "sealed_panel_sha256": verified["sealed_panel_sha256"],
            "study_id": verified["study_id"],
        }
        persisted_payload, rec_sha = _persist_canonical_gate_receipt_locked(
            guard,
            gate_key="gate_2a_decision_6",
            claim_identity_sha256=claim_id_sha,
            result_payload=result_payload,
        )
        next_state = (
            TWO_GATE_STATE_2A_PROCEED
            if decision == "PROCEED_TO_GATE_2B"
            else TWO_GATE_STATE_2A_TERMINAL_STOP
        )
        _write_two_gate_state_locked(
            guard,
            {
                **in_flight_doc,
                "gate_2a_decision": decision,
                "gate_2a_receipt_sha256": rec_sha,
                "state": next_state,
            },
        )
        admission.finish(
            "DECIDED_2A_PROCEED" if next_state == TWO_GATE_STATE_2A_PROCEED
            else "DECIDED_2A_STOP",
            rec_sha,
        )
        return {
            "authorized_sealed_looks": guard.authorized_sealed_looks,
            "cached_idempotent_retries": guard.cached_idempotent_retries,
            "claim_identity_sha256": claim_id_sha,
            "claim_slot": "gate_2a_decision_6",
            "from_idempotent_cache": False,
            "live_weights_sha256_reverified": live_summary_sha,
            "payload": persisted_payload,
            "receipt_sha256": rec_sha,
        }


def _compute_gate_2a_decision_and_criteria(
    arms_scores: Mapping[str, Mapping[str, Any]],
) -> tuple[str, dict[str, Any]]:
    """Compute Gate-2A `STOP` vs `PROCEED_TO_GATE_2B` decision from 6 arm scores."""
    rega_ht = float(
        arms_scores["rega_qwen25_7b:hyper_tangent_bf16"]["aa_mirror_composite_index"]
    )
    rega_orig = float(
        arms_scores["anchor:qwen25_7b_origin"]["aa_mirror_composite_index"]
    )
    rega_ta = float(
        arms_scores["rega_qwen25_7b:task_arithmetic"]["aa_mirror_composite_index"]
    )
    regb_ht = float(
        arms_scores["regb_qwen3_8b:hyper_tangent_bf16"]["aa_mirror_composite_index"]
    )
    regb_orig = float(
        arms_scores["anchor:qwen3_8b_origin"]["aa_mirror_composite_index"]
    )
    rega_beats = rega_ht > max(rega_orig, rega_ta)
    regb_beats = regb_ht > regb_orig
    decision = "PROCEED_TO_GATE_2B" if (rega_beats and regb_beats) else "STOP"
    return decision, {
        "rega_beats_origin_and_task_arithmetic": rega_beats,
        "rega_hyper_tangent_bf16": rega_ht,
        "rega_origin": rega_orig,
        "rega_task_arithmetic": rega_ta,
        "regb_beats_qwen3_origin": regb_beats,
        "regb_qwen3_hyper_tangent_bf16": regb_ht,
        "regb_qwen3_origin": regb_orig,
    }


def _reconstruct_subbenchmark_maps_from_paired_items(
    paired_items: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, list[float]], dict[str, list[str]]]:
    sb_scores: dict[str, list[float]] = {}
    sb_ids: dict[str, list[str]] = {}
    for entry in paired_items:
        sb = canonicalize_aa_mirror_subbenchmark_name(str(entry["sub_benchmark"]))
        iid = str(entry["item_id"])
        sc = validate_strict_binary_item_score(entry["score"], context=f"gate2a:{iid}")
        sb_scores.setdefault(sb, []).append(sc)
        sb_ids.setdefault(sb, []).append(iid)
    return sb_scores, sb_ids


@dataclass(frozen=True)
class Gate2BConditionalConfig:
    """Chained `Freeze-2A -> Gate-2A -> Freeze-2B` config for Look 2 (`Gate 2B`)."""

    gate2a_receipt: Mapping[str, Any]
    contract: PreJudgeValidationContract
    live_weights_digest_fn: ArmWeightMaterializerFn
    freeze_2a_manifest: Mapping[str, Any] | None = None


def evaluate_gate_2b_conditional_remaining14_consume_once(
    guard: Stage2EvalSplitAccessGuard,
    expected_eval_bank: Sequence[Mapping[str, Any]],
    gate2b_arm_shards: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    gate2b_config: Gate2BConditionalConfig,
) -> dict[str, Any]:
    """Look 2 (`Gate 2B`): score ONLY 14 disjoint arms iff durable `GATE_2A_PROCEED`."""
    with _admit_gate(
        guard, "2B", gate2b_config.contract, gate2b_arm_shards
    ) as admission:
        if not guard.frozen or guard.frozen_weights_sha256 is None:
            guard.pre_freeze_sealed_attempts += 1
            raise SealedEvalAccessViolationError(
                "Forbidden pre-freeze access to D_eval_sealed in Gate 2B!"
            )
        st_pre = _read_two_gate_state_locked(
            guard,
            study_id=guard.bound_study_id,
            panel_public_sha=guard.bound_eval_bank_sha256,
        )
        admission.check_mirror(st_pre)
        cur_state = str(st_pre["state"])
        if cur_state == TWO_GATE_STATE_2A_TERMINAL_STOP:
            raise SealedEvalAccessViolationError(
                "Gate 2B blocked: Gate 2A decision was STOP"
            )
        if cur_state not in {
            TWO_GATE_STATE_2A_PROCEED,
            TWO_GATE_STATE_2B_TERMINAL_COMPLETE,
        }:
            raise SealedEvalAccessViolationError(
                f"Gate 2B blocked: illegal durable Two-Gate state {cur_state!r}!"
            )

        src_c = gate2b_config.contract
        f2b_doc = src_c.freeze_manifest
        if (
            not isinstance(f2b_doc, Mapping)
            or f2b_doc.get("freeze_phase") != "freeze_2b"
        ):
            raise SealedEvalAccessViolationError(
                "Gate 2B requires a verified chained Freeze-2B manifest "
                "(freeze_phase='freeze_2b')!"
            )
        g2a_payload = _verify_freeze2b_chain_and_parent_receipt_locked(
            guard=guard,
            st_pre=st_pre,
            freeze_2b_manifest=f2b_doc,
            freeze_2a_manifest=gate2b_config.freeze_2a_manifest,
            gate2a_receipt=gate2b_config.gate2a_receipt,
        )

        if guard.bound_freeze_phase == "freeze_2a":
            guard.bind_chained_freeze_2b_manifest(f2b_doc)

        gate2b_contract = replace(
            src_c, enforce_named_stage2_roster=True, gate_id="gate_2b_remaining_14"
        )
        verified = _validate_pre_judge_public_and_shards_zero_gold_touch(
            expected_eval_bank,
            gate2b_arm_shards if admission.submissions is None
            else admission.submissions,
            contract=gate2b_contract,
        )
        _verify_gate2b_invariants_vs_gate2a(verified, g2a_payload)

        checked_live_map = _verify_guard_and_live_arm_weights_before_claim(
            guard, verified, gate2b_config.live_weights_digest_fn
        )
        claim_id_sha, claim_doc = compute_sealed_claim_identity_sha256(verified)
        claim_doc["gate_2a_claim_sha256"] = str(f2b_doc["gate_2a_claim_sha256"])
        claim_doc["gate_2a_receipt_sha256"] = str(f2b_doc["gate_2a_receipt_sha256"])
        claim_doc["parent_freeze_2a_sha256"] = str(f2b_doc["parent_freeze_2a_sha256"])
        claim_id_sha = hashlib.sha256(
            json.dumps(claim_doc, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        live_summary_sha = hashlib.sha256(
            json.dumps(
                checked_live_map, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()

        if cur_state == TWO_GATE_STATE_2B_TERMINAL_COMPLETE:
            if str(st_pre.get("gate_2b_claim_sha256", "")) != claim_id_sha:
                raise SealedEvalAccessViolationError(
                    "Gate 2B already completed with a different claim_identity_sha256; "
                    "re-grading or stale cache return forbidden!"
                )
            cached_payload, cached_sha = _load_verified_canonical_gate_receipt_locked(
                guard,
                gate_key="gate_2b_remaining_14",
                expected_claim_sha=claim_id_sha,
                expected_receipt_sha=str(st_pre["gate_2b_receipt_sha256"]),
            )
            guard.cached_idempotent_retries += 1
            guard.authorized_sealed_looks = int(st_pre["looks_consumed"])
            return {
                "authorized_sealed_looks": guard.authorized_sealed_looks,
                "cached_idempotent_retries": guard.cached_idempotent_retries,
                "claim_identity_sha256": claim_id_sha,
                "claim_slot": "gate_2b_remaining_14",
                "from_idempotent_cache": True,
                "live_weights_sha256_reverified": live_summary_sha,
                "payload": cached_payload,
                "receipt_sha256": cached_sha,
            }

        # (c) Persist durable Look-2 reservation & 14-arm response digests BEFORE gold!
        in_flight_doc = {
            **dict(st_pre),
            "freeze_2b_sha256": verified["pre_eval_freeze_sha256"],
            "gate_2b_claim_sha256": claim_id_sha,
            "gate_2b_per_arm_responses_sha256": claim_doc[
                "per_arm_canonical_responses_sha256"
            ],
            "looks_consumed": 2,
            "state": TWO_GATE_STATE_2B_IN_FLIGHT,
        }
        admission.claim(claim_id_sha)
        _write_two_gate_state_locked(guard, in_flight_doc)

        # (d) ONLY NOW snapshot sealed panel once & score strictly the 14 arms!
        snapshot_rows = _verify_sealed_panel_gold_after_look_reserved(
            guard, expected_eval_bank, verified, in_flight_doc
        )
        try:
            result_payload = _score_gate2b_14_and_merge_with_gate2a(
                expected_eval_bank=snapshot_rows,
                verified=verified,
                g2a_payload=g2a_payload,
                freeze_2b_manifest=f2b_doc,
            )
        except Exception:
            _abort_two_gate_state_locked(guard, in_flight_doc)
            raise

        persisted_payload, rec_sha = _persist_canonical_gate_receipt_locked(
            guard,
            gate_key="gate_2b_remaining_14",
            claim_identity_sha256=claim_id_sha,
            result_payload=result_payload,
        )
        _write_two_gate_state_locked(
            guard,
            {
                **in_flight_doc,
                "gate_2b_receipt_sha256": rec_sha,
                "state": TWO_GATE_STATE_2B_TERMINAL_COMPLETE,
            },
        )
        admission.finish("COMPLETED_2B", rec_sha)
        return {
            "authorized_sealed_looks": guard.authorized_sealed_looks,
            "cached_idempotent_retries": guard.cached_idempotent_retries,
            "claim_identity_sha256": claim_id_sha,
            "claim_slot": "gate_2b_remaining_14",
            "from_idempotent_cache": False,
            "live_weights_sha256_reverified": live_summary_sha,
            "payload": persisted_payload,
            "receipt_sha256": rec_sha,
        }


def _verify_inherited_arms(
    parent: Mapping[str, Any], scores: Mapping[str, Any], child: Mapping[str, Any]
) -> None:
    expected = {arm: parent["arms"][arm] for arm in STAGE2_GATE_2A_DECISION_ARMS}
    weights = {arm: rec["weights_sha256"] for arm, rec in expected.items()}
    actual = {arm: rec["arm_weights_sha256"] for arm, rec in scores["arms"].items()}
    rendered_weights = {
        arm: rec["arm_weights_sha256"]
        for arm, rec in scores["per_arm_render_bindings"].items()
    }
    records = (
        scores.get("gate_2a_materialized_arms"),
        child.get("gate_2a_materialized_arms"),
        {arm: child["arms"][arm] for arm in expected},
    )
    if (
        any(_canonical_bytes(r) != _canonical_bytes(expected) for r in records)
        or scores.get("per_arm_weights_sha256") != weights
        or actual != weights
        or rendered_weights != weights
        or scores["freeze_2a_sha256"] != parent["freeze_2a_sha256"]
        or scores["study_id"] != parent["study_id"]
        or scores["sealed_panel_public_sha256"] != parent["sealed_panel_public_sha256"]
        or child["stage1_reference_pins"] != parent["stage1_reference_pins"]
        or any(child.get(k) != parent.get(k) for k in _TRUSTED_FREEZE_KEYS)
        or child["structural_fixture_only"] != parent["structural_fixture_only"]
    ):
        raise SealedEvalAccessViolationError("Inherited Gate-2A weight/score mismatch")


def _verify_freeze2b_chain_and_parent_receipt_locked(
    *,
    guard: Stage2EvalSplitAccessGuard,
    st_pre: Mapping[str, Any],
    freeze_2b_manifest: Mapping[str, Any],
    freeze_2a_manifest: Mapping[str, Any] | None,
    gate2a_receipt: Mapping[str, Any],
) -> dict[str, Any]:
    """Re-verify on-disk Gate-2A receipt/claim & Freeze-2A -> Freeze-2B recipe chain."""
    v2b = verify_canonical_freeze_manifest(freeze_2b_manifest)
    exp_rec_sha = str(st_pre.get("gate_2a_receipt_sha256", ""))
    exp_claim_sha = str(st_pre.get("gate_2a_claim_sha256", ""))
    exp_f2a_sha = str(st_pre.get("freeze_2a_sha256", ""))
    if (
        v2b["parent_freeze_2a_sha256"] != exp_f2a_sha
        or v2b["gate_2a_receipt_sha256"] != exp_rec_sha
        or v2b["gate_2a_claim_sha256"] != exp_claim_sha
        or str(gate2a_receipt.get("receipt_sha256", "")) != exp_rec_sha
        or str(gate2a_receipt.get("claim_identity_sha256", "")) != exp_claim_sha
    ):
        raise SealedEvalAccessViolationError(
            "Freeze-2B cryptographic chain mismatch vs persisted Gate-2A state!"
        )
    parent = _read_freeze_locked(guard.claim_dir, "freeze_2a", exp_f2a_sha)
    if (
        freeze_2a_manifest is not None
        and _canonical_bytes(parent) != _canonical_bytes(freeze_2a_manifest)
    ):
        raise SealedEvalAccessViolationError("Supplied Freeze-2A differs from disk")
    if parent["all_20_arm_recipes"] != freeze_2b_manifest["all_20_arm_recipes"]:
        raise SealedEvalAccessViolationError("Parent recipes differ")
    g2a_payload, _ = _load_verified_canonical_gate_receipt_locked(
        guard,
        gate_key="gate_2a_decision_6",
        expected_claim_sha=exp_claim_sha,
        expected_receipt_sha=exp_rec_sha,
    )
    if str(g2a_payload.get("gate_decision", "")) != "PROCEED_TO_GATE_2B":
        raise SealedEvalAccessViolationError(
            "Gate 2B blocked: persisted Gate-2A receipt decision != PROCEED_TO_GATE_2B!"
        )
    if _canonical_bytes(gate2a_receipt.get("payload")) != _canonical_bytes(g2a_payload):
        raise SealedEvalAccessViolationError("Supplied Gate-2A scores differ from disk")
    _verify_inherited_arms(parent, g2a_payload, freeze_2b_manifest)
    if not guard.structural_fixture_only:
        cid = _require_custodian(guard.custodian).custodian_id
        if (
            parent.get("custodian_id") != cid
            or freeze_2b_manifest.get("custodian_id") != cid
            or g2a_payload.get("custodian_id") != cid
        ):
            raise SealedEvalAccessViolationError(
                "Freeze-2A / Freeze-2B / Gate-2A custodian_id mismatch!"
            )
        if g2a_payload.get("roster_contract_sha256") != STAGE2_ROSTER_CONTRACT_SHA256:
            raise Stage2ContractViolationError(
                "Persisted Gate-2A receipt roster_contract_sha256 != canonical!"
            )
        _verify_canonical_paired_delta_completeness(
            g2a_payload["arms"], gate_phase="gate_2a"
        )
    _read_freeze_locked(guard.claim_dir, "freeze_2b", v2b["pre_eval_freeze_sha256"])
    return g2a_payload


def _verify_gate2b_invariants_vs_gate2a(
    verified: Mapping[str, Any],
    g2a_payload: Mapping[str, Any],
) -> None:
    """Verify panel, fit, gold, grader, role, & roster digests match Gate 2A."""
    for frozen_key in (
        "eval_bank_sha256",
        "fit_bank_sha256",
        "gold_test_payload_sha256",
        "grader_version_sha256",
        "ordered_640_item_ids_sha256",
        "panel_schedule_sha256",
        "roster_contract_sha256",
        "sealed_panel_public_sha256",
        "sealed_panel_sha256",
    ):
        if str(verified[frozen_key]) != str(g2a_payload.get(frozen_key, "")):
            raise Stage2ContractViolationError(
                f"Gate 2B {frozen_key} drift vs Gate 2A!"
            )
    if dict(verified["role_module_sha256s"]) != dict(
        g2a_payload.get("role_module_sha256s") or {}
    ):
        raise SealedEvalAccessViolationError(
            "Gate 2B role_module_sha256s drift vs Gate 2A!"
        )


def _score_gate2b_14_and_merge_with_gate2a(
    *,
    expected_eval_bank: Sequence[Mapping[str, Any]],
    verified: Mapping[str, Any],
    g2a_payload: Mapping[str, Any],
    freeze_2b_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Score strictly 14 disjoint Gate-2B arms & combine with immutable 6-arm 2A."""
    realigned_14 = verified["realigned_rows_by_arm"]
    if set(realigned_14.keys()) != set(STAGE2_GATE_2B_REMAINING_ARMS):
        raise SealedEvalAccessViolationError(
            "Gate 2B must score strictly the 14 disjoint Gate-2B arms!"
        )
    paired_refs = verified["paired_reference_by_arm"]
    all_w_shas = verified["all_arm_weight_shas"]

    rem14_records = _grade_realigned_arms_with_hierarchical_bootstrap(
        expected_eval_bank,
        realigned_14,
        {arm: all_w_shas[arm] for arm in sorted(realigned_14)},
        paired_refs,
    )
    combined_sub_scores: dict[str, dict[str, list[float]]] = {}
    combined_sub_ids: dict[str, dict[str, list[str]]] = {}
    combined_paired_items: dict[str, list[dict[str, Any]]] = {}

    for arm_id, g2a_rec in sorted(g2a_payload["arms"].items()):
        p_items = [dict(x) for x in g2a_rec["paired_item_scores"]]
        sb_sc, sb_id = _reconstruct_subbenchmark_maps_from_paired_items(p_items)
        combined_sub_scores[arm_id] = sb_sc
        combined_sub_ids[arm_id] = sb_id
        combined_paired_items[arm_id] = p_items

    for arm_id, g2b_rec in sorted(rem14_records.items()):
        p_items = [dict(x) for x in g2b_rec["paired_item_scores"]]
        sb_sc, sb_id = _reconstruct_subbenchmark_maps_from_paired_items(p_items)
        combined_sub_scores[arm_id] = sb_sc
        combined_sub_ids[arm_id] = sb_id
        combined_paired_items[arm_id] = p_items

    combined_20_arms = _build_hierarchical_arm_score_records(
        combined_sub_scores,
        combined_sub_ids,
        combined_paired_items,
        all_w_shas,
        paired_refs,
    )
    combined_20_arms.update(g2a_payload["arms"])
    if not verified["structural_fixture_only"]:
        _verify_canonical_paired_delta_completeness(
            combined_20_arms, gate_phase="gate_2b"
        )
    eval_counts = dict.fromkeys(sorted(combined_20_arms), 1)
    return {
        **(
            {"custodian_id": freeze_2b_manifest["custodian_id"]}
            if "custodian_id" in freeze_2b_manifest
            else {}
        ),
        "analysis_conditioning": (
            "conditional_two_gate_same_panel_post_gate2a_proceed"
        ),
        "structural_fixture_only": verified["structural_fixture_only"],
        "cross_scale_comparison_permitted": not verified["structural_fixture_only"],
        "arms": combined_20_arms,
        "per_arm_render_bindings": {
            **g2a_payload["per_arm_render_bindings"], **verified["arm_summaries"]
        },
        "combined_arm_count": len(combined_20_arms),
        "estimator": "equal_4_pillar_0p25x4_hierarchical_paired_bootstrap",
        "eval_bank_sha256": verified["eval_bank_sha256"],
        "fit_bank_sha256": verified["fit_bank_sha256"],
        "freeze_2b_sha256": verified["pre_eval_freeze_sha256"],
        "freeze_phase": "freeze_2b",
        "gate2a_claim_identity_sha256": freeze_2b_manifest["gate_2a_claim_sha256"],
        "gate2a_receipt_sha256": freeze_2b_manifest["gate_2a_receipt_sha256"],
        "gate_2a_receipt_sha256": freeze_2b_manifest["gate_2a_receipt_sha256"],
        "per_arm_weights_sha256": dict(all_w_shas),
        "gate2a_reused_arms": sorted(g2a_payload["arms"].keys()),
        "gate2b_newly_evaluated_arms": sorted(rem14_records.keys()),
        "gate_id": "gate_2b_remaining_14",
        "gold_test_payload_sha256": verified["gold_test_payload_sha256"],
        "grader_bundle_sha256": verified["grader_bundle_sha256"],
        "grader_version_sha256": verified["grader_version_sha256"],
        "max_sealed_looks_per_arm": 1,
        "ordered_640_item_ids_sha256": verified["ordered_640_item_ids_sha256"],
        "panel_schedule_sha256": verified["panel_schedule_sha256"],
        "parent_freeze_2a_sha256": freeze_2b_manifest["parent_freeze_2a_sha256"],
        "per_arm_sealed_eval_counts": eval_counts,
        "pre_eval_freeze_sha256": verified["pre_eval_freeze_sha256"],
        "role_module_sha256s": verified["role_module_sha256s"],
        "roster_contract_sha256": verified["roster_contract_sha256"],
        "sealed_panel_public_sha256": verified["sealed_panel_public_sha256"],
        "sealed_panel_sha256": verified["sealed_panel_sha256"],
        "study_id": verified["study_id"],
    }


def _build_expected_eval_lookup(
    expected_eval_bank: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Build `item_id -> canonical public metadata + schedule_index` (`0` gold!)."""
    lookup: dict[str, dict[str, Any]] = {}
    for sched_idx, row in enumerate(expected_eval_bank):
        meta = _canonicalize_and_verify_frozen_eval_row(
            row, canonical_index=sched_idx
        )
        iid = meta["item_id"]
        if iid in lookup:
            raise Stage2ContractViolationError(
                f"Duplicate item_id '{iid}' in expected_eval_bank!"
            )
        lookup[iid] = {
            **meta,
            "schedule_index": sched_idx,
        }
    if len(lookup) != STAGE2_TOTAL_EVAL_ITEMS:
        raise Stage2ContractViolationError(
            f"Expected {STAGE2_TOTAL_EVAL_ITEMS} unique eval IDs, got {len(lookup)}"
        )
    return lookup


def _expected_arms_for_gate_id(
    gate_id: str,
    raw_map: Mapping[str, tuple[str, ...]],
) -> tuple[set[str], set[str]]:
    """Return `(expected_arm_set, reference_pool_set)` for `gate_id`."""
    if gate_id == "gate_2a_decision_6":
        s_2a = set(STAGE2_GATE_2A_DECISION_ARMS)
        return s_2a, s_2a
    if gate_id == "gate_2b_remaining_14":
        return set(STAGE2_GATE_2B_REMAINING_ARMS), set(STAGE2_WAVE3_NAMED_ARM_ROSTER)
    full_set = set(raw_map.keys())
    return full_set, full_set


def _verify_wave3_arm_roster_and_references(
    arm_shards: Mapping[str, Sequence[Mapping[str, Any]]],
    cfg: PreJudgeValidationContract,
) -> dict[str, tuple[str, ...]]:
    """Enforce exact gate arm roster (20, 6, or 14) & paired reference presence."""
    if cfg.gate_id not in VALID_STAGE2_GATE_IDS:
        raise Stage2ContractViolationError(f"Unsupported gate_id={cfg.gate_id!r}!")
    manifest_is_fixture = (
        bool(cfg.freeze_manifest.get("structural_fixture_only", True))
        if isinstance(cfg.freeze_manifest, Mapping)
        else True
    )
    raw_map = _validate_canonical_or_fixture_paired_references(
        cfg.paired_reference_by_arm,
        is_fixture=manifest_is_fixture and not cfg.enforce_named_stage2_roster,
    )
    provided_arms = set(arm_shards.keys())
    expected_arms, ref_pool = _expected_arms_for_gate_id(cfg.gate_id, raw_map)
    if cfg.enforce_named_stage2_roster:
        missing_arms = sorted(expected_arms - provided_arms)
        extra_arms = sorted(provided_arms - expected_arms)
        if missing_arms or extra_arms:
            raise Stage2ContractViolationError(
                f"Stage-2 Wave-3 arm roster mismatch for {cfg.gate_id}: "
                f"missing={missing_arms}, extra={extra_arms}"
            )
    else:
        ref_pool = provided_arms

    for arm_name in sorted(provided_arms):
        refs = raw_map.get(arm_name, ())
        missing_refs = [ref for ref in refs if ref not in ref_pool]
        if missing_refs:
            raise Stage2ContractViolationError(
                f"Mandatory paired reference arm(s) omitted for '{arm_name}': "
                f"{missing_refs}"
            )
    return raw_map


def _build_synthetic_ifeval_response(idx: int) -> str:
    """Build deterministic comma-free IFEval response for variant `idx % 4`."""
    v_mod = idx % IFEVAL_VARIANT_COUNT
    if v_mod == IFEVAL_VARIANT_JSON_NO_COMMA:
        return '{"status": "ok"}'
    if v_mod == IFEVAL_VARIANT_LOWER_KEYWORDS:
        return "alpha and omega are included in this lowercase response text"
    if v_mod == IFEVAL_VARIANT_QUOTED:
        return '"this response is wrapped in double quotes without commas"'
    return (
        "one two three four five six seven eight nine ten "
        "eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen"
    )


def build_prompt_only_synthetic_response(
    req: PromptOnlyEvalRequest,
    *,
    solve_mode: str = "strong",
) -> str:
    """Build deterministic candidate text using ONLY `PromptOnlyEvalRequest` fields."""
    if solve_mode == "weak":
        return "Answer: unknown"
    tail = req.item_id.rsplit("::", maxsplit=1)[-1]
    idx = int(tail) if tail.isdigit() else 0
    sb = req.sub_benchmark
    result = f"Answer: {idx + 1}"
    if sb == "LiveCodeBench-PublicIO-64":
        result = (
            "```python\n"
            f"import sys\nval = int(sys.stdin.read().strip())\nprint(val + {idx})\n"
            "```"
        )
    elif _is_coding_sub_benchmark(sb):
        result = f"```python\ndef solve_{idx:03d}(x):\n    return x + {idx}\n```"
    elif sb in {"TheoremQA-64", "MATH-500-64"}:
        result = f"Step 1: compute value. Final result: \\boxed{{{2 * idx + 7}}}"
    elif sb == "GSM8K-64":
        result = f"Working through steps yields {10 * idx + 42}.\n#### {10 * idx + 42}"
    elif sb == "MMLU-Pro-64":
        result = f"\\boxed{{{'ABCDEFGHIJ'[idx % 10]}}}"
    elif sb == "ARC-Challenge-64":
        result = f"\\boxed{{{'ABCD'[idx % 4]}}}"
    elif sb == "IFEval-64":
        result = _build_synthetic_ifeval_response(idx)
    elif sb == "BBH-64":
        if "boolean_expressions" in req.item_id:
            ans = "True" if idx % 2 == 0 else "False"
            result = f"Answer: {ans}"
        else:
            opt = ("(A)", "(B)", "(C)")[(idx + BBH_SUBTASK_HALF_ITEMS) % 3]
            result = f"Answer: {opt}"
    return result


def build_valid_wave3_arm_shards_fixture(
    eval_bank: Sequence[Mapping[str, Any]],
    *,
    arm_names: Sequence[str] | None = None,
    freeze_manifest: Mapping[str, Any],
    tokenizer: Any | None = None,
    weak_arms: frozenset[str] = frozenset(),
) -> dict[str, list[dict[str, Any]]]:
    """Build deterministic 2-shard-per-arm Wave-3 fixture via prompt-only requests."""
    eff_tok = tokenizer or build_offline_synthetic_fast_tokenizer()
    verified_fman = verify_canonical_freeze_manifest(freeze_manifest)
    mat_shas = verified_fman["materialized_arm_weight_shas"]
    eff_arms = (
        list(arm_names)
        if arm_names is not None
        else (
            list(STAGE2_GATE_2A_DECISION_ARMS)
            if verified_fman["freeze_phase"] == "freeze_2a"
            else list(STAGE2_WAVE3_NAMED_ARM_ROSTER)
        )
    )

    strong_rows = run_exact_cap_bucketed_generation(
        eval_bank,
        lambda batch, cap: [
            {
                "actual_generated_tokens": min(32, cap),
                "item_id": r.item_id,
                "max_new_tokens": r.max_new_tokens,
                "prompt_sha256": r.prompt_sha256,
                "response_text": build_prompt_only_synthetic_response(
                    r, solve_mode="strong"
                ),
                "sub_benchmark": r.sub_benchmark,
            }
            for r in batch
        ],
        tokenizer=eff_tok,
        batch_size=16,
    )["outputs"]

    weak_rows: list[dict[str, Any]] | None = None
    if weak_arms:
        weak_rows = run_exact_cap_bucketed_generation(
            eval_bank,
            lambda batch, cap: [
                {
                    "actual_generated_tokens": min(16, cap),
                    "item_id": r.item_id,
                    "max_new_tokens": r.max_new_tokens,
                    "prompt_sha256": r.prompt_sha256,
                    "response_text": build_prompt_only_synthetic_response(
                        r, solve_mode="weak"
                    ),
                    "sub_benchmark": r.sub_benchmark,
                }
                for r in batch
            ],
            tokenizer=eff_tok,
            batch_size=16,
        )["outputs"]

    half = len(strong_rows) // 2
    out_shards: dict[str, list[dict[str, Any]]] = {}
    for arm in eff_arms:
        if arm not in mat_shas and arm not in verified_fman["arm_recipe_shas"]:
            raise Stage2ContractViolationError(
                f"Unknown arm '{arm}' not in freeze_manifest "
                f"(phase={verified_fman['freeze_phase']})!"
            )
        arm_weight_or_recipe_sha = str(
            mat_shas.get(arm) or verified_fman["arm_recipe_shas"][arm]
        )
        arm_rows = (
            weak_rows
            if (weak_rows is not None and arm in weak_arms)
            else strong_rows
        )
        common_meta = {
            "arm_id": arm,
            "arm_weights_sha256": arm_weight_or_recipe_sha,
            "eval_bank_sha256": str(freeze_manifest["eval_bank_sha256"]),
            "fit_bank_sha256": str(freeze_manifest["fit_bank_sha256"]),
            "gold_test_payload_sha256": str(
                freeze_manifest["gold_test_payload_sha256"]
            ),
            "grader_version_sha256": str(freeze_manifest["grader_version_sha256"]),
            "panel_schedule_sha256": str(freeze_manifest["panel_schedule_sha256"]),
            "pre_eval_freeze_sha256": str(freeze_manifest["pre_eval_freeze_sha256"]),
            "shard_role": "wave3_eval_generation_shard",
        }
        out_shards[arm] = [
            {**common_meta, "rows": [dict(r) for r in arm_rows[:half]]},
            {**common_meta, "rows": [dict(r) for r in arm_rows[half:]]},
        ]
    return out_shards


FORBIDDEN_HF_UPLOAD_CALLS: frozenset[str] = frozenset(
    {
        "push_to_hub",
        "upload_file",
        "upload_folder",
        "create_repo",
        "create_commit",
        "delete_file",
        "delete_repo",
    }
)


@dataclass(frozen=True)
class AstSecurityGateConfig:
    """Budget & timeout bounds for the Stage-2 prep AST zero-GPU/upload gate."""

    max_cpu_timeout_sec: int = 360
    max_cpu_reservation_usd: float = 0.40
    cpu_rate_usd_per_hr: float = 0.40
    container_overhead_sec: float = MODAL_CONTAINER_OVERHEAD_SEC


def _scan_ast_for_gpu_upload_and_volumes(
    tree: ast.AST,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Walk Python AST collecting `@app.function` names and any gate breaches."""
    app_functions: list[str] = []
    gpu_violations: list[str] = []
    volume_violations: list[str] = []
    upload_violations: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn_name = (
                node.func.attr
                if isinstance(node.func, ast.Attribute)
                else (node.func.id if isinstance(node.func, ast.Name) else "")
            )
            if fn_name in FORBIDDEN_HF_UPLOAD_CALLS:
                upload_violations.append(f"{fn_name}@line:{node.lineno}")
            if "Volume.from_name" in ast.unparse(node.func):
                volume_violations.append(f"Volume.from_name@line:{node.lineno}")
        elif isinstance(node, ast.FunctionDef):
            _inspect_function_decorators(
                node, app_functions, gpu_violations, volume_violations
            )

    return app_functions, gpu_violations, volume_violations, upload_violations


def _inspect_function_decorators(
    node: ast.FunctionDef,
    app_functions: list[str],
    gpu_violations: list[str],
    volume_violations: list[str],
) -> None:
    for dec in node.decorator_list:
        if isinstance(dec, ast.Call) and "app.function" in ast.unparse(dec.func):
            app_functions.append(node.name)
            for kw in dec.keywords:
                if kw.arg == "gpu":
                    gpu_violations.append(f"{node.name}:gpu={ast.unparse(kw.value)}")
                elif kw.arg == "volumes":
                    volume_violations.append(
                        f"{node.name}:volumes={ast.unparse(kw.value)}"
                    )


def verify_stage2_8b_prep_ast_zero_gpu_and_zero_upload(
    script_path: Path,
    *,
    config: AstSecurityGateConfig | None = None,
) -> dict[str, Any]:
    """Hard AST security & budget gate enforcing 0 GPU kwargs & 0 HF uploads."""
    cfg = config or AstSecurityGateConfig()
    src = script_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(script_path))
    app_fns, gpu_v, vol_v, up_v = _scan_ast_for_gpu_upload_and_volumes(tree)

    if gpu_v:
        raise Stage2ContractViolationError(
            f"HARD $0 GPU GATE BREACH in {script_path.name}: {gpu_v}"
        )
    if up_v:
        raise Stage2ContractViolationError(
            f"FORBIDDEN HF UPLOAD CALL in {script_path.name}: {up_v}"
        )
    if vol_v:
        raise Stage2ContractViolationError(
            f"FORBIDDEN MODAL VOLUME MOUNT in {script_path.name}: {vol_v}"
        )
    if not app_fns:
        raise Stage2ContractViolationError(
            f"No @app.function decorators found in {script_path.name}!"
        )

    worst_case_cpu_usd = round(
        (float(cfg.max_cpu_timeout_sec) + cfg.container_overhead_sec)
        * cfg.cpu_rate_usd_per_hr
        / 3600.0,
        6,
    )
    if worst_case_cpu_usd > cfg.max_cpu_reservation_usd + VRAM_BOUND_EPS:
        raise Stage2ContractViolationError(
            f"CPU worst-case reservation ${worst_case_cpu_usd:.6f} > "
            f"${cfg.max_cpu_reservation_usd:.2f}"
        )

    return {
        "app_functions_audited": sorted(app_fns),
        "gpu_kwargs_detected": 0,
        "hf_upload_calls_detected": 0,
        "modal_volume_mounts_detected": 0,
        "script_name": script_path.name,
        "worst_case_cpu_reservation_usd": worst_case_cpu_usd,
        "zero_gpu_and_zero_upload_verified": True,
    }


# ---------------------------------------------------------------------------
# 6. Compact Synthetic Multi-Shard Models & <1s Red-Team Falsifiers (F1..F8)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SyntheticCausalLMConfig:
    """Geometry for compact synthetic multi-shard Qwen3/Qwen2/Llama checkpoints."""

    num_hidden_layers: int
    hidden_size: int = 32
    intermediate_size: int = 48
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int | None = None
    vocab_size: int = 128
    seed: int = 42


def build_compact_synthetic_causal_lm(
    model_type: str,
    config: SyntheticCausalLMConfig,
) -> nn.Module:
    """Build a tiny `transformers` Qwen3/Qwen2/Llama model with exact 8B depth."""
    torch.manual_seed(config.seed)
    mtype = model_type.lower()
    eff_hd = config.head_dim or (config.hidden_size // config.num_attention_heads)
    if mtype == "qwen3":
        q3_cfg = Qwen3Config(
            vocab_size=config.vocab_size,
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            num_hidden_layers=config.num_hidden_layers,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            head_dim=eff_hd,
            tie_word_embeddings=False,
        )
        return Qwen3ForCausalLM(q3_cfg)
    if mtype == "qwen2":
        q2_cfg = Qwen2Config(
            vocab_size=config.vocab_size,
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            num_hidden_layers=config.num_hidden_layers,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            tie_word_embeddings=False,
        )
        return Qwen2ForCausalLM(q2_cfg)
    if mtype == "llama":
        ll_cfg = LlamaConfig(
            vocab_size=config.vocab_size,
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            num_hidden_layers=config.num_hidden_layers,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            head_dim=eff_hd,
            tie_word_embeddings=False,
        )
        return LlamaForCausalLM(ll_cfg)
    raise Stage2ContractViolationError(
        f"Unsupported synthetic model_type '{model_type}'"
    )


@lru_cache(maxsize=1)
def _prewarm_falsifier_runtime() -> tuple[
    list[dict[str, Any]],
    str,
    PreTrainedTokenizerFast,
    dict[str, Any],
    dict[str, list[dict[str, Any]]],
]:
    """Prewarm BPE tokenizer, skeleton bank, & 6-arm Freeze-2A outside timed F1..F8."""
    tiny_warm = SyntheticCausalLMConfig(
        num_hidden_layers=1,
        hidden_size=16,
        intermediate_size=24,
        vocab_size=32,
        seed=99,
    )
    _ = build_compact_synthetic_causal_lm("qwen2", tiny_warm)
    fast_tok = build_offline_synthetic_fast_tokenizer()
    eval_bank = build_stage2_aa_mirror_eval_bank_skeleton()
    bank_sha = compute_eval_bank_sha256(eval_bank)

    def _f8_mat() -> dict[str, dict[str, torch.Tensor]]:
        out: dict[str, dict[str, torch.Tensor]] = {}
        for idx, arm in enumerate(STAGE2_GATE_2A_DECISION_ARMS):
            gen = torch.Generator(device="cpu")
            gen.manual_seed(9100 + idx)
            out[arm] = {
                "w": torch.randn((8, 8), generator=gen, dtype=torch.bfloat16)
            }
        return out

    public, header = custodian_commit_panel(eval_bank)
    with tempfile.TemporaryDirectory() as tmp:
        fman_2a = build_freeze_2a_manifest(
            public, gate2a_weight_materializer_fn=_f8_mat, claim_dir=Path(tmp),
            committed_sealed_digest_header=header,
        )
    g2a_fixture = build_valid_wave3_arm_shards_fixture(
        eval_bank,
        arm_names=STAGE2_GATE_2A_DECISION_ARMS,
        freeze_manifest=fman_2a,
        tokenizer=fast_tok,
    )
    return eval_bank, bank_sha, fast_tok, fman_2a, g2a_fixture


def _run_falsifiers_f1_to_f4(scratch_root: Path) -> dict[str, dict[str, Any]]:
    """Run F1 (latent parent leak), F2 (swapped shard keys), F3 (cleanup), F4 (OOM)."""
    out: dict[str, dict[str, Any]] = {}

    # F1: Direct AND latent out-of-roster parent cross-fold leakage MUST fail closed
    f1_caught = False
    try:
        verify_zero_cross_fold_lineage_edges(
            repo_ids=["org-a/Synth-A-8B", "org-b/Synth-B-8B"],
            lineage_edges=[
                ("external/OutOfRoster-Base-8B", "org-a/Synth-A-8B", "hf_base_model"),
                ("External/outofroster-base-8b", "org-b/Synth-B-8B", "hf_base_model"),
            ],
            fold_assignments={
                "org-a/Synth-A-8B": "fold_00",
                "org-b/Synth-B-8B": "fold_01",
            },
        )
    except Stage2ContractViolationError:
        f1_caught = True
    out["F1_cross_fold_lineage_leakage_rejection"] = {
        "detail": "Latent out-of-roster shared-parent cross-fold split rejected.",
        "passed": f1_caught,
    }

    # F2: Swapped key -> shard_filename entries in index.json MUST fail closed
    tiny_cfg = SyntheticCausalLMConfig(
        num_hidden_layers=2,
        hidden_size=16,
        intermediate_size=24,
        vocab_size=32,
        seed=101,
    )
    f2_caught = False
    f2_dir = scratch_root / "f2_swap"
    with ShardedConvertedTrunkScratchScope(
        lambda: build_compact_synthetic_causal_lm("qwen2", tiny_cfg),
        f2_dir,
        num_hidden_layers=2,
        config=ScratchScopeConfig(max_shard_bytes=4096, scope_label="f2"),
    ) as scope:
        idx_doc = json.loads(scope.index_path.read_text(encoding="utf-8"))
        wmap = idx_doc["weight_map"]
        k_first = next(iter(wmap))
        k_other = next(k for k, sf in wmap.items() if sf != wmap[k_first])
        wmap[k_first], wmap[k_other] = wmap[k_other], wmap[k_first]
        scope.index_path.write_text(json.dumps(idx_doc), encoding="utf-8")
        try:
            scope.validate_weight_map()
        except Stage2ContractViolationError:
            f2_caught = True
    out["F2_sharded_trunk_key_swap_and_drift_rejection"] = {
        "detail": "Swapped per-shard weight_map entries rejected; scratch cleaned.",
        "passed": f2_caught and not f2_dir.exists(),
    }

    # F3: Exception inside ShardedConvertedTrunkScratchScope MUST clean all shards
    f3_dir = scratch_root / "f3_exc_cleanup"
    f3_exc_raised = False
    try:
        with ShardedConvertedTrunkScratchScope(
            lambda: build_compact_synthetic_causal_lm("qwen2", tiny_cfg),
            f3_dir,
            num_hidden_layers=2,
            config=ScratchScopeConfig(max_shard_bytes=4096, scope_label="f3"),
        ):
            raise RuntimeError("Synthetic mid-stream crash!")
    except RuntimeError:
        f3_exc_raised = True
    out["F3_exception_guaranteed_finally_cleanup"] = {
        "detail": "All shard files + index.json purged on raised exception.",
        "passed": f3_exc_raised and not f3_dir.exists(),
    }

    # F4: Vocab 152,064 FP32 logit microbatch OOM violation MUST fail closed
    f4_caught = False
    try:
        compute_stage2_8b_vram_and_throughput_plan(
            config=VramPlannerConfig(
                sensing_micro_batch_size=16,
                sensing_seq_len=1024,
            )
        )
    except Stage2ContractViolationError:
        f4_caught = True
    out["F4_vocab_152k_fp32_logit_oom_rejection"] = {
        "detail": "Excessive micro_batch_size=16, seq_len=1024 rejected (>2.4 GiB).",
        "passed": f4_caught,
    }
    return out


def _run_falsifiers_f5_to_f8(scratch_root: Path) -> dict[str, dict[str, Any]]:
    """Run F5 (INT8 clamp=0), F6 (5-hash/firewall), F7 (640 cap), F8 (AST/roster)."""
    eval_bank, bank_sha, fast_tok, fman_2a, g2a_fixture = _prewarm_falsifier_runtime()
    out: dict[str, dict[str, Any]] = {}

    # F5: Delta=0 exact 0 post-round clamps + high-norm saturation stress test
    f5_bench = benchmark_int8_four_arms_across_delta_regimes(
        d_out=32, d_in=32, rank=4, seed=505
    )
    zero_arms = f5_bench["regimes"]["rel_delta_0p00_zero_shift_control"]["arms"]
    stress_arms = f5_bench["regimes"]["high_norm_saturation_stress_test"]["arms"]
    unmerged_err = stress_arms["unmerged_int8_plus_bf16_lowrank_qlora_stable"][
        "rel_output_err"
    ]
    fixed_err = stress_arms["merged_fixed_stale_scale_int8"]["rel_output_err"]
    f5_passed = bool(
        zero_arms["merged_fixed_stale_scale_int8"]["clamp_count"] == 0
        and fixed_err > F5_CLAMP_ERR_MULTIPLIER * max(unmerged_err, F5_REL_ERR_FLOOR)
    )
    out["F5_int8_zero_delta_exact_clamp_and_stress_regimes"] = {
        "fixed_scale_stress_clamp_fraction": stress_arms[
            "merged_fixed_stale_scale_int8"
        ]["clamp_fraction"],
        "fixed_scale_stress_rel_err": fixed_err,
        "passed": f5_passed,
        "unmerged_stress_rel_err": unmerged_err,
        "zero_delta_clamp_count": zero_arms["merged_fixed_stale_scale_int8"][
            "clamp_count"
        ],
    }

    # F6: Strict 64-hex ('z'*16 rejected), pre-freeze sealed block, & firewall overlap
    guard = Stage2EvalSplitAccessGuard(
        bank_sha, claim_dir=scratch_root, structural_fixture_only=True
    )
    f6_bad_hex = False
    try:
        guard.freeze_stage2_weights("z" * 16)
    except Stage2ContractViolationError:
        f6_bad_hex = True
    f6_sealed_blocked = False
    try:
        guard.request_split("D_eval_sealed")
    except SealedEvalAccessViolationError:
        f6_sealed_blocked = True
    f6_overlap_blocked = False
    try:
        verify_four_role_probe_firewall(
            {
                "D_eval_sealed": [{"item_id": "e1", "prompt": "Shared   Prompt"}],
                "D_kl_train": [{"item_id": "t1", "prompt": "train prompt"}],
                "D_kl_val": [{"item_id": "v1", "prompt": "val prompt"}],
                "P_enc": [{"item_id": "p1", "prompt": "shared prompt"}],
            }
        )
    except Stage2ContractViolationError:
        f6_overlap_blocked = True
    out["F6_sealed_split_guard_strict_hex64_and_4role_firewall"] = {
        "detail": "'z'*16 hash, pre-freeze sealed look, & text overlap all blocked.",
        "passed": f6_bad_hex and f6_sealed_blocked and f6_overlap_blocked,
    }

    # F7: Late-answer witness & prompt-only isolation across 640 rows (b=16 & b=24)
    def _late_witness(
        batch: list[PromptOnlyEvalRequest],
        cap: int,
    ) -> list[dict[str, Any]]:
        return [
            {
                "actual_generated_tokens": min(cap, row.max_new_tokens),
                "item_id": row.item_id,
                "max_new_tokens": row.max_new_tokens,
                "prompt_sha256": row.prompt_sha256,
                "response_text": (
                    "LATE_ANSWER_LEAK"
                    if (
                        cap > row.max_new_tokens
                        or "gold_target" in row
                        or "executable_tests" in row
                    )
                    else "OK"
                ),
                "sub_benchmark": row.sub_benchmark,
            }
            for row in batch
        ]

    g16 = run_exact_cap_bucketed_generation(
        eval_bank, _late_witness, tokenizer=fast_tok, batch_size=16
    )
    g24 = run_exact_cap_bucketed_generation(
        eval_bank, _late_witness, tokenizer=fast_tok, batch_size=24
    )
    f7_ok = all(
        o["response_text"] == "OK" for o in [*g16["outputs"], *g24["outputs"]]
    )
    out["F7_exact_cap_bucketing_late_answer_witness_640"] = {
        "batches_b16": g16["batch_count"],
        "batches_b24": g24["batch_count"],
        "distinct_caps": g16["distinct_cap_buckets"],
        "passed": (
            f7_ok
            and g16["total_rows"] == STAGE2_TOTAL_EVAL_ITEMS
            and g24["total_rows"] == STAGE2_TOTAL_EVAL_ITEMS
        ),
    }

    # F8: Missing Stage-2 Wave-3 arm + AST gpu= + push_to_hub() MUST fail closed
    out["F8_prejudge_roster_omission_and_ast_gpu_upload_gate"] = _run_falsifier_f8(
        scratch_root, eval_bank, fman_2a, g2a_fixture
    )
    return out


def _run_falsifier_f8(
    scratch_root: Path,
    eval_bank: Sequence[Mapping[str, Any]],
    fman_2a: Mapping[str, Any],
    g2a_fixture: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    incomplete = {
        k: v
        for k, v in g2a_fixture.items()
        if k != "rega_qwen25_7b:task_arithmetic"
    }
    f8_ref_caught = False
    try:
        validate_pre_judge_eval_shards(
            eval_bank,
            incomplete,
            contract=PreJudgeValidationContract(
                freeze_manifest=fman_2a,
                gate_id="gate_2a_decision_6",
            ),
        )
    except Stage2ContractViolationError:
        f8_ref_caught = True

    f8_gpu_caught = _check_bad_script_rejected(
        scratch_root / "f8_bad_gpu.py",
        "@app.function(gpu='L4', timeout=60)\ndef bad():\n    return 1\n",
    )
    f8_upload_caught = _check_bad_script_rejected(
        scratch_root / "f8_bad_upload.py",
        "@app.function(cpu=4.0, timeout=60)\ndef bad():\n    api.push_to_hub('x')\n",
    )
    return {
        "detail": (
            "Wave-3 arm/reference omission, gpu= kwarg, and push_to_hub() "
            "all rejected fail-closed."
        ),
        "passed": f8_ref_caught and f8_gpu_caught and f8_upload_caught,
    }


def _check_bad_script_rejected(path: Path, code: str) -> bool:
    path.write_text(code, encoding="utf-8")
    try:
        verify_stage2_8b_prep_ast_zero_gpu_and_zero_upload(path)
    except Stage2ContractViolationError:
        return True
    finally:
        path.unlink(missing_ok=True)
    return False


def run_stage2_8b_red_team_falsifiers(
    scratch_root: Path,
) -> dict[str, Any]:
    """Execute deterministic <0.50s Red-Team Falsifiers (F1..F8)."""
    _prewarm_falsifier_runtime()
    scratch_root.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    results = {
        **_run_falsifiers_f1_to_f4(scratch_root),
        **_run_falsifiers_f5_to_f8(scratch_root),
    }

    elapsed_sec = round(time.perf_counter() - t0, 4)
    all_passed = all(v["passed"] for v in results.values())
    if not all_passed:
        failed = [k for k, v in results.items() if not v["passed"]]
        raise Stage2ContractViolationError(
            f"Red-Team Falsifier failure(s): {failed}"
        )

    return {
        "all_falsifiers_passed": all_passed,
        "elapsed_sec": elapsed_sec,
        "falsifiers": results,
        "num_falsifiers": len(results),
        "subsecond_verified": elapsed_sec < 1.0,
    }


def serialize_stage2_aa_mirror_spec() -> dict[str, Any]:
    """Export canonical JSON-serializable 4-Pillar 640-item AA-Mirror specification."""
    return {
        "benchmarks": [
            _serialize_benchmark_spec(b) for b in STAGE2_AA_MIRROR_BENCHMARKS
        ],
        "cross_scale_repeated_panel_contract": {
            "contamination_firewall_class": "TextContaminationFirewall",
            "cross_scale_must_use_panel_id": "stage1_exact_repeated_panel_640",
            "direct_scaling_rungs": ["0.5B", "1.5B", "4B", "8B"],
            "eval_prompt_token_budget": STAGE2_EVAL_PROMPT_TOKEN_BUDGET,
            "eval_total_seq_len_budget": STAGE2_EVAL_SEQ_LEN_BUDGET,
            "intentional_repeated_panel": True,
            "row_by_row_verification_required": True,
            "stage1_exact_max_new_tokens_caps": sorted(
                {b.max_new_tokens for b in STAGE1_EXACT_REPEATED_PANEL_BENCHMARKS}
            ),
            "stage1_prompt_and_tokenization_policy_id": (
                STAGE1_PROMPT_AND_TOKENIZATION_POLICY_ID
            ),
            "stage1_reference_commit": STAGE1B_REFERENCE_COMMIT_SHA,
            "stage1b_matching_dataset_revisions": len(
                STAGE1_EXACT_REPEATED_PANEL_BENCHMARKS
            ),
            "total_sub_benchmarks": len(STAGE1_EXACT_REPEATED_PANEL_BENCHMARKS),
            "within_8b_extended_panel_cross_scale_permitted": False,
        },
        "estimator": "equal_4_pillar_0p25x4_hierarchical_paired_bootstrap",
        "four_roles": list(STAGE2_FOUR_ROLES),
        "gate_2a_decision_arms": list(STAGE2_GATE_2A_DECISION_ARMS),
        "gate_2b_remaining_arms": list(STAGE2_GATE_2B_REMAINING_ARMS),
        "grader_bundle_sha256": STAGE2_GRADER_BUNDLE_SHA256,
        "grader_version_sha256": STAGE2_GRADER_VERSION_SHA256,
        "stage1_scorer_reference": STAGE1_SCORER_REFERENCE,
        "grader_version_tag": STAGE2_GRADER_VERSION_TAG,
        "ifeval_runtime_dependency_fingerprint": (
            verify_ifeval_runtime_dependency_fingerprint()
        ),
        "named_wave3_arm_count": len(STAGE2_WAVE3_NAMED_ARM_ROSTER),
        "named_wave3_arm_roster": list(STAGE2_WAVE3_NAMED_ARM_ROSTER),
        "num_benchmarks": len(STAGE2_AA_MIRROR_BENCHMARKS),
        "paired_reference_by_arm": {
            k: list(v) for k, v in sorted(STAGE2_WAVE3_PAIRED_REFERENCE_BY_ARM.items())
        },
        "pillar_subbenchmarks": {
            k: list(v) for k, v in AA_MIRROR_SUBBENCHMARKS_BY_PILLAR.items()
        },
        "pillar_weights": dict.fromkeys(AA_MIRROR_PILLARS, 0.25),
        "prompt_only_whitelisted_keys": list(PROMPT_ONLY_WHITELIST_KEYS),
        "regime_a_qwen25_7b_arms": list(STAGE2_REGIME_A_QWEN25_7B_ARMS),
        "regime_b_unseen_8b_arms": list(STAGE2_REGIME_B_UNSEEN_8B_ARMS),
        "required_four_role_modules": list(STAGE2_REQUIRED_ROLE_MODULE_KEYS),
        "roster_contract_sha256": STAGE2_ROSTER_CONTRACT_SHA256,
        "stage1_exact_repeated_panel_spec": STAGE1_EXACT_REPEATED_PANEL_SPEC,
        "stage2_within_8b_extended_cap_spec": STAGE2_WITHIN_8B_EXTENDED_CAP_SPEC,
        "total_items": STAGE2_TOTAL_EVAL_ITEMS,
        "two_phase_chained_freeze_protocol": (
            "Freeze-2A (20 recipes + 6 live arms) -> Gate-2A (6 arms) -> "
            "Freeze-2B (chained to Freeze-2A + Gate-2A receipt/claim + 14 live arms) "
            "-> Gate-2B (14 disjoint arms)"
        ),
    }
