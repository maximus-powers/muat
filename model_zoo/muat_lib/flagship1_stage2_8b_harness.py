"""Flagship 1 Stage-2 (MUAT-8B) 3B-8B Harness, Streaming, VRAM, & Eval Prep (v1.1).

Provides deterministic, fail-closed Stage-2 preparation primitives strictly
orthogonal to Stage-1 modules:
  1. 3B-8B Full-Weight Checkpoint Census Schema, Explicit `head_dim` & Actual
     Per-Key `(d_out, d_in)` Shape Verification, `.safetensors` Header vs
     `metadata.total_size` Padding Audit, & Latent Out-of-Roster Parent
     Union-Find Transitive Closure (`0` Cross-Fold Leakage Proof).
  2. Multi-Shard `model.safetensors.index.json` Per-Shard `weight_map`
     Key-to-Shard Placement Validator, Single-Shard-at-a-Time Scratch Writer,
     1-Model-at-a-Time Streaming FP64 Balanced SVD, & Per-Matrix Disk-Streamed
     4-Arm Merge Sinks (`Task Arithmetic`, `TIES`, `DARE-TIES`,
     `Naive Factor Avg` with `0` `52 GiB` multi-trunk host retention).
  3. All-59-Model Deterministic `A100-80GB` & `H100` VRAM, Host-RAM, CUDA vs CPU
     `FP64` SVD, Disk I/O, & Dual Metered vs Hard Decorator Reservation Planner
     at `seq_len = 2048` (`1024` prompt + `1024` generation cap).
  4. Per-Channel Symmetric INT8 Subject Loading Across Realistic `||Delta||/||W||`
     Regimes (`0.0`, `0.01`, `0.05` + `1.0` `high_norm_saturation_stress_test`),
     Post-Merge Recalibrated INT8, Exact Post-Round Clamp Counting, All-59-Model
     `Hyper-TANGENT` Descriptor Parity, & Finite `NaN`/`Inf`-Safe Edited
     Standalone Sharded BF16 + Offline Tokenizer Reload Parity.
  5. Locked 8B Open 4-Pillar AA-Mirror Intelligence Eval Harness (`640` items),
     Cross-Scale Repeated-Panel Contract, `TextContaminationFirewall`, Strict
     64-Hex 5-Hash Provenance & Consume-Once Idempotent `Stage2EvalSplitAccessGuard`,
     20-Arm Named Wave-3 Roster + `paired_reference_by_arm`, Full 640-Row Payload
     Validator, Hard AST Zero-GPU/Zero-Upload Gate, & `<1s` Falsifiers (`F1..F8`).
"""
from __future__ import annotations

import ast
import gc
import hashlib
import json
import math
import re
import shutil
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, ClassVar, Self

import torch
from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors_file
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from torch import nn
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

PHASE1A_CENSUS_REF_SHA256 = (
    "c4726c2b56df1bb4b0350a17f89b4b7568795de3e35ff0f60bcf88cb91cd92b4"
)
PINNED_HISTORICAL_MANIFEST_V1_SHA256 = (
    "396aedc7aba8ccd02e5852ef679fbf3caa639e7908e5641ecb5589e4d5411f21"
)
PINNED_HISTORICAL_CPU_RECEIPT_V1_SHA256 = (
    "8cc3d2d2e2cdee805c969963e0793c7d9768fe5289b015f93014fe3ef77e5824"
)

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

# Hard VRAM, Sequence Budget, & Host-RAM Ceilings for 80 GiB A100-80GB / H100
STAGE2_GPU_TOTAL_VRAM_GIB = 80.0
STAGE2_PEAK_VRAM_CEILING_GIB = 38.0
STAGE2_MIN_VRAM_HEADROOM_GIB = 42.0
STAGE2_LOGIT_SLAB_CEILING_GIB = 2.40
STAGE2_FP64_MAX_SINGLE_MATRIX_MIB = 592.0  # 18944 * 4096 * 8 / 1024^2
STAGE2_HOST_RAM_SINGLE_MODEL_STREAM_CEILING_GIB = 19.0
STAGE2_EVAL_PROMPT_TOKEN_BUDGET = 1024
STAGE2_EVAL_MAX_NEW_TOKENS_CAP = 1024
STAGE2_EVAL_SEQ_LEN_BUDGET = (
    STAGE2_EVAL_PROMPT_TOKEN_BUDGET + STAGE2_EVAL_MAX_NEW_TOKENS_CAP
)  # 2048

# Modal Cloud Reference Hourly Rates (USD/hr) & Decorator Overhead
A100_80GB_GPU_USD_PER_HR = 2.50
H100_80GB_GPU_USD_PER_HR = 3.95
GPU_HOST_CPU_RAM_OVERHEAD_USD_PER_HR = 0.25
CPU_JUDGE_4CPU_USD_PER_HR = 0.40
MODAL_CONTAINER_OVERHEAD_SEC = 30.0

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
    """Optional canonical key, shape, and dtype expectations for sharded indices."""

    expected_keys: Sequence[str] | None = None
    expected_shapes: Mapping[str, tuple[int, ...]] | None = None
    expected_dtypes: Mapping[str, str] | None = None
    require_2d: bool = False
    chunk_bytes: int = 64 * 1024 * 1024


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
) -> dict[str, Any]:
    """Fail-closed per-shard `weight_map` placement, shape, dtype, & SHA-256 check."""
    cfg = spec or IndexValidationSpec()
    index_path = checkpoint_dir / "model.safetensors.index.json"
    if not index_path.exists():
        raise Stage2ContractViolationError(
            f"Missing sharded index file: {index_path}"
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

    return {
        "actual_dtypes": actual_dtypes,
        "actual_shapes": actual_shapes,
        "key_count": len(actual_shapes),
        "shard_count": len(referenced_shards),
        "shard_sha256s": shard_sha256s,
        "verified_1to1_bijection": True,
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


class StreamedSafetensorsShardWriter:
    """Incremental 1-shard-at-a-time `.safetensors` sink (`0` full-trunk retention)."""

    def __init__(
        self,
        output_dir: Path,
        *,
        max_shard_bytes: int = 4 * 1024**3,
        scope_label: str = "streamed_sink",
    ) -> None:
        if max_shard_bytes <= 0:
            raise Stage2ContractViolationError("max_shard_bytes must be positive.")
        self.output_dir = Path(output_dir)
        self.max_shard_bytes = max_shard_bytes
        self.scope_label = scope_label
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

    @property
    def current_buffer_bytes(self) -> int:
        """Current live buffered shard bytes awaiting disk flush."""
        return self._cur_bytes

    @property
    def peak_buffer_bytes(self) -> int:
        """Peak live shard buffer bytes ever held in RAM by this writer."""
        return self._peak_buffer_bytes

    def add_tensor(self, key: str, tensor: torch.Tensor) -> None:
        """Stage one tensor and immediately flush shard if `max_shard_bytes` reached."""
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
        if self._cur_shard and (self._cur_bytes + t_bytes > self.max_shard_bytes):
            self._flush_current_shard()
        self._cur_shard[key] = cpu_t
        self._seen_keys.add(key)
        self._cur_bytes += t_bytes
        self._total_bytes += t_bytes
        self._peak_buffer_bytes = max(self._peak_buffer_bytes, self._cur_bytes)
        self.shapes_map[key] = tuple(int(d) for d in cpu_t.shape)

    def _flush_current_shard(self) -> None:
        if not self._cur_shard:
            return
        part_idx = len(self._temp_shards) + 1
        tmp_path = self.output_dir / f".part-{part_idx:05d}.safetensors"
        keys = list(self._cur_shard.keys())
        save_safetensors_file(self._cur_shard, str(tmp_path))
        self._cur_shard.clear()
        self._cur_bytes = 0
        self._temp_shards.append((tmp_path, keys))

    def finalize(
        self,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Flush final shard, rename parts, write `index.json`, and validate."""
        if self._finalized:
            raise Stage2ContractViolationError("Writer already finalized.")
        self._flush_current_shard()
        if not self._temp_shards:
            raise Stage2ContractViolationError("Streamed writer received 0 tensors!")

        n_shards = len(self._temp_shards)
        weight_map: dict[str, str] = {}
        shard_paths: list[Path] = []
        for idx, (tmp_path, keys) in enumerate(self._temp_shards, start=1):
            fname = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
            final_path = self.output_dir / fname
            tmp_path.replace(final_path)
            shard_paths.append(final_path)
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
        self._finalized = True
        val = validate_sharded_safetensors_index(
            self.output_dir,
            IndexValidationSpec(
                expected_keys=list(weight_map.keys()),
                expected_shapes=self.shapes_map,
            ),
        )
        self.dtypes_map = dict(val["actual_dtypes"])
        return {
            "dtypes_map": self.dtypes_map,
            "index_path": index_path,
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

    max_shard_bytes: int = 4 * 1024**3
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
        """Fail-closed per-shard `key -> shard_filename`, shape, & dtype check."""
        expected_keys = expected_canonical_trunk_keys(self.num_hidden_layers)
        val = validate_sharded_safetensors_index(
            self.scratch_dir,
            IndexValidationSpec(
                expected_keys=expected_keys,
                expected_shapes=expected_shapes or self.shapes_map,
                expected_dtypes=expected_dtypes or (self.dtypes_map or None),
                require_2d=True,
            ),
        )
        return {
            "actual_dtypes": val["actual_dtypes"],
            "actual_shapes": val["actual_shapes"],
            "canonical_trunk_count": len(expected_keys),
            "shard_count": val["shard_count"],
            "shard_sha256s": val["shard_sha256s"],
            "total_trunk_bytes": self.total_trunk_bytes,
            "verified_1to1_bijection": True,
            "verified_per_shard_key_placement": True,
        }

    def get_tensor(self, canonical_key: str) -> torch.Tensor:
        """Read a single `[d_out, d_in]` tensor from its verified shard on demand."""
        if canonical_key not in self.weight_map:
            raise Stage2ContractViolationError(
                f"Unknown canonical trunk key '{canonical_key}' in scratch index."
            )
        spath = self.scratch_dir / self.weight_map[canonical_key]
        with safe_open(str(spath), framework="pt", device="cpu") as fh:
            return fh.get_tensor(canonical_key)

    def stream_trunk_matrices(self) -> Iterator[tuple[str, torch.Tensor]]:
        """Yield `(canonical_key, weight_2d)` one matrix at a time."""
        for key in expected_canonical_trunk_keys(self.num_hidden_layers):
            yield key, self.get_tensor(key)


def stream_fp64_balanced_svd_factors(
    base_scope: ShardedConvertedTrunkScratchScope,
    specialist_scope: ShardedConvertedTrunkScratchScope,
    *,
    rank: int,
    output_dir: Path | None = None,
    max_shard_bytes: int = 4 * 1024**3,
) -> dict[str, Any]:
    """Stream 1 `[d_out, d_in]` delta matrix at a time for exact FP64 balanced SVD.

    When `output_dir` is supplied, streams `(B_bal, A_bal)` directly to sharded
    `.safetensors` on disk without retaining all 252 factor pairs in RAM.
    """
    base_scope.validate_weight_map()
    specialist_scope.validate_weight_map(expected_shapes=base_scope.shapes_map)

    writer = (
        StreamedSafetensorsShardWriter(
            output_dir,
            max_shard_bytes=max_shard_bytes,
            scope_label="svd_balanced_factors",
        )
        if output_dir is not None
        else None
    )
    factors: dict[str, dict[str, torch.Tensor]] = {}
    matrices_processed = 0
    max_fp64_matrix_bytes = 0
    max_rel_recon_err = 0.0

    for key, w_base in base_scope.stream_trunk_matrices():
        w_spec = specialist_scope.get_tensor(key)
        delta_fp64 = (w_spec.to(torch.float64) - w_base.to(torch.float64)).contiguous()
        mat_bytes = delta_fp64.numel() * delta_fp64.element_size()
        max_fp64_matrix_bytes = max(max_fp64_matrix_bytes, mat_bytes)

        eff_rank = min(rank, delta_fp64.shape[0], delta_fp64.shape[1])
        u_mat, s_vals, vh_mat = torch.linalg.svd(delta_fp64, full_matrices=False)
        sqrt_s = torch.sqrt(s_vals[:eff_rank].clamp(min=0.0))
        b_bal = (u_mat[:, :eff_rank] * sqrt_s[None, :]).to(torch.bfloat16)
        a_bal = (sqrt_s[:, None] * vh_mat[:eff_rank, :]).to(torch.bfloat16)

        recon = b_bal.to(torch.float64) @ a_bal.to(torch.float64)
        denom = float(torch.linalg.norm(delta_fp64).item())
        if denom > SVD_NORM_EPS:
            rel_err = float(torch.linalg.norm(delta_fp64 - recon).item()) / denom
            max_rel_recon_err = max(max_rel_recon_err, rel_err)

        if writer is not None:
            writer.add_tensor(f"{key}.B_bal", b_bal)
            writer.add_tensor(f"{key}.A_bal", a_bal)
        else:
            factors[key] = {"A_bal": a_bal, "B_bal": b_bal}
        matrices_processed += 1

    disk_sink_meta = writer.finalize() if writer is not None else None
    return {
        "disk_sink": disk_sink_meta,
        "factors": factors,
        "matrices_processed": matrices_processed,
        "max_fp64_matrix_bytes": max_fp64_matrix_bytes,
        "max_rel_recon_err": max_rel_recon_err,
        "rank": rank,
        "streamed_to_disk": writer is not None,
    }


def _ties_merge_deltas(
    deltas: Sequence[torch.Tensor],
    *,
    density: float,
) -> torch.Tensor:
    """Trim, Elect Sign, and Disjoint Mean over a list of FP64 delta matrices."""
    trimmed: list[torch.Tensor] = []
    for delta in deltas:
        flat = delta.abs().reshape(-1)
        k_keep = max(1, math.ceil(density * flat.numel()))
        if k_keep >= flat.numel():
            trimmed.append(delta)
        else:
            thresh = torch.kthvalue(flat, flat.numel() - k_keep + 1).values
            trimmed.append(
                torch.where(delta.abs() >= thresh, delta, torch.zeros_like(delta))
            )
    stacked = torch.stack(trimmed, dim=0)
    elected_sign = torch.sign(stacked.sum(dim=0))
    agree_mask = (torch.sign(stacked) == elected_sign.unsqueeze(0)) & (stacked != 0)
    denom = agree_mask.sum(dim=0).clamp(min=1).to(stacked.dtype)
    return (stacked * agree_mask.to(stacked.dtype)).sum(dim=0) / denom


def _dare_ties_merge_deltas(
    deltas: Sequence[torch.Tensor],
    *,
    drop_rate: float,
    ties_density: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """Drop-And-REscale (DARE) followed by TIES sign election."""
    keep_prob = 1.0 - drop_rate
    if keep_prob <= 0.0:
        raise Stage2ContractViolationError("DARE drop_rate must be strictly < 1.0")
    rescaled: list[torch.Tensor] = []
    for delta in deltas:
        mask = (
            torch.rand(delta.shape, generator=generator, dtype=torch.float64)
            < keep_prob
        ).to(torch.float64)
        rescaled.append((delta * mask) / keep_prob)
    return _ties_merge_deltas(rescaled, density=ties_density)


@dataclass(frozen=True)
class FourArmMergeConfig:
    """Hyperparameters & streaming sink options for 4-arm baseline merges."""

    rank: int = 8
    task_arith_scale: float = 0.5
    ties_density: float = 0.5
    dare_drop_rate: float = 0.25
    seed: int = 20261212
    max_shard_bytes: int = 4 * 1024**3


FOUR_MERGE_ARM_NAMES: tuple[str, ...] = (
    "task_arithmetic",
    "ties",
    "dare_ties",
    "naive_factor_avg",
)


def _compute_single_key_four_arm_tensors(
    w_base_f64: torch.Tensor,
    deltas: Sequence[torch.Tensor],
    cfg: FourArmMergeConfig,
    gen: torch.Generator,
) -> dict[str, torch.Tensor]:
    """Compute the 4 merged `[d_out, d_in]` BF16 tensors for one trunk key."""
    ta_delta = cfg.task_arith_scale * torch.stack(list(deltas), dim=0).sum(dim=0)
    ties_delta = _ties_merge_deltas(deltas, density=cfg.ties_density)
    dare_delta = _dare_ties_merge_deltas(
        deltas,
        drop_rate=cfg.dare_drop_rate,
        ties_density=cfg.ties_density,
        generator=gen,
    )
    b_list: list[torch.Tensor] = []
    a_list: list[torch.Tensor] = []
    eff_r = min(cfg.rank, w_base_f64.shape[0], w_base_f64.shape[1])
    for delta in deltas:
        u_m, s_v, vh_m = torch.linalg.svd(delta, full_matrices=False)
        sq = torch.sqrt(s_v[:eff_r].clamp(min=0.0))
        b_list.append(u_m[:, :eff_r] * sq[None, :])
        a_list.append(sq[:, None] * vh_m[:eff_r, :])
    b_avg = torch.stack(b_list, dim=0).mean(dim=0)
    a_avg = torch.stack(a_list, dim=0).mean(dim=0)
    return {
        "dare_ties": (w_base_f64 + dare_delta).to(torch.bfloat16),
        "naive_factor_avg": (w_base_f64 + (b_avg @ a_avg)).to(torch.bfloat16),
        "task_arithmetic": (w_base_f64 + ta_delta).to(torch.bfloat16),
        "ties": (w_base_f64 + ties_delta).to(torch.bfloat16),
    }


def stream_four_arm_merges_to_disk(
    base_scope: ShardedConvertedTrunkScratchScope,
    specialist_scopes: Sequence[ShardedConvertedTrunkScratchScope],
    output_root: Path,
    *,
    config: FourArmMergeConfig | None = None,
) -> dict[str, Any]:
    """Stream all 4 merge arms key-by-key directly to sharded `.safetensors` on disk.

    Never retains full merged trunks in host RAM (`0` `52 GiB` multi-trunk retention).
    """
    if not specialist_scopes:
        raise Stage2ContractViolationError(
            "At least one specialist scope is required for 4-arm merging."
        )
    cfg = config or FourArmMergeConfig()
    base_scope.validate_weight_map()
    for sc in specialist_scopes:
        sc.validate_weight_map(expected_shapes=base_scope.shapes_map)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(cfg.seed)

    writers = {
        arm: StreamedSafetensorsShardWriter(
            Path(output_root) / arm,
            max_shard_bytes=cfg.max_shard_bytes,
            scope_label=f"merge_{arm}",
        )
        for arm in FOUR_MERGE_ARM_NAMES
    }
    matrices_streamed = 0
    peak_combined_buffer_bytes = 0
    peak_per_key_working_bytes = 0

    for key, w_base in base_scope.stream_trunk_matrices():
        w_base_f64 = w_base.to(torch.float64)
        deltas = [
            sc.get_tensor(key).to(torch.float64) - w_base_f64
            for sc in specialist_scopes
        ]
        per_key_work = (1 + len(deltas)) * (
            w_base_f64.numel() * w_base_f64.element_size()
        )
        peak_per_key_working_bytes = max(peak_per_key_working_bytes, per_key_work)

        arm_tensors = _compute_single_key_four_arm_tensors(
            w_base_f64, deltas, cfg, gen
        )
        for arm, mat_bf16 in arm_tensors.items():
            writers[arm].add_tensor(key, mat_bf16)
        combined_buf = sum(w.current_buffer_bytes for w in writers.values())
        peak_combined_buffer_bytes = max(peak_combined_buffer_bytes, combined_buf)
        matrices_streamed += 1
        del w_base, w_base_f64, deltas, arm_tensors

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
            "peak_shard_buffer_bytes": fin["peak_shard_buffer_bytes"],
            "shard_count": fin["shard_count"],
            "shard_sha256s": fin["shard_sha256s"],
            "total_bytes": fin["total_bytes"],
        }

    return {
        "arm_sinks": arm_sinks,
        "arms_verified": sorted(arm_sinks.keys()),
        "matrices_streamed": matrices_streamed,
        "peak_combined_writer_buffer_bytes": peak_combined_buffer_bytes,
        "peak_per_key_fp64_working_bytes": peak_per_key_working_bytes,
        "retained_full_trunks_in_ram": 0,
    }


def stream_four_arm_merges(
    base_scope: ShardedConvertedTrunkScratchScope,
    specialist_scopes: Sequence[ShardedConvertedTrunkScratchScope],
    *,
    config: FourArmMergeConfig | None = None,
    output_root: Path | None = None,
) -> dict[str, Any]:
    """Stream 4-arm merges to disk (preferred) or return reloaded/compact tensors."""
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
        deltas = [
            sc.get_tensor(key).to(torch.float64) - w_base_f64
            for sc in specialist_scopes
        ]
        for arm, mat in _compute_single_key_four_arm_tensors(
            w_base_f64, deltas, cfg, gen
        ).items():
            merged[arm][key] = mat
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
    host_shard_buffer_gib: float = 2.0


def _compute_single_spec_vram_plan(
    sp: Stage2ArchSpec,
    cfg: VramPlannerConfig,
) -> dict[str, Any]:
    """Compute exact VRAM, KV-cache (`seq_len=2048`), and single-model host RAM."""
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

    max_mat_elems = max(d_out * d_in for d_out, d_in in proj_shapes.values())
    max_mat_fp64_mib = (max_mat_elems * 8) / mib
    single_model_stream_host_ram_gib = (
        bf16_weights_gib + cfg.host_shard_buffer_gib + (max_mat_fp64_mib / 1024.0)
    )
    if (
        single_model_stream_host_ram_gib
        > STAGE2_HOST_RAM_SINGLE_MODEL_STREAM_CEILING_GIB + VRAM_BOUND_EPS
    ):
        raise Stage2ContractViolationError(
            f"{sp.name}: single-model stream host RAM "
            f"{single_model_stream_host_ram_gib:.3f} GiB exceeds "
            f"{STAGE2_HOST_RAM_SINGLE_MODEL_STREAM_CEILING_GIB:.1f} GiB!"
        )

    return {
        "bf16_weights_gb_decimal": round((sp.unique_params * 2) / 1e9, 4),
        "bf16_weights_gib": round(bf16_weights_gib, 4),
        "dual_kl_fp32_logit_slab_gib": round(dual_kl_logit_slab_gib, 4),
        "eval_kv_cache_gib": round(kv_cache_eval_gib, 4),
        "eval_sdpa_activations_gib": round(sdpa_eval_act_gib, 4),
        "family_group": sp.family_group,
        "head_dim": sp.head_dim,
        "headroom_on_80gib_gib": round(headroom_gib, 4),
        "hidden_size": sp.hidden_size,
        "int8_weights_gib": round(int8_weights_gib, 4),
        "intermediate_size": sp.intermediate_size,
        "kv_proj_out_dim": sp.kv_proj_out_dim,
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
        "peak_streamed_host_ram_gib": round(single_model_stream_host_ram_gib, 4),
        "q_proj_out_dim": sp.q_proj_out_dim,
        "repo_id": sp.repo_id,
        "single_fp32_logit_slab_gib": round(single_logit_slab_gib, 4),
        "trunk_projection_count": sp.trunk_projection_count,
        "unique_params": sp.unique_params,
        "vocab_size": sp.vocab_size,
        "worst_case_peak_vram_gib": round(model_peak_gib, 4),
    }


def _build_stage2_wave_budget_table(cfg: VramPlannerConfig) -> dict[str, Any]:
    """Compute both projected metered USD and hard worst-case decorator bounds."""
    a100_rate = A100_80GB_GPU_USD_PER_HR + GPU_HOST_CPU_RAM_OVERHEAD_USD_PER_HR
    h100_rate = H100_80GB_GPU_USD_PER_HR + GPU_HOST_CPU_RAM_OVERHEAD_USD_PER_HR
    h100_speedup = 1.65

    w1_shards = 6
    w1_a100_hrs = round(cfg.n_stage2_subjects * 0.090, 3)
    w1_h100_hrs = round(w1_a100_hrs / h100_speedup, 3)
    w1_a100_timeout_sec = 4200
    w1_h100_timeout_sec = 2700

    w2_shards = cfg.n_lofo_folds
    w2_a100_hrs = round(cfg.n_lofo_folds * 0.550, 3)
    w2_h100_hrs = round(w2_a100_hrs / h100_speedup, 3)
    w2_a100_timeout_sec = 2700
    w2_h100_timeout_sec = 1800

    w3_shards = max(1, math.ceil(cfg.n_eval_arms / 2))
    w3_a100_hrs = round(cfg.n_eval_arms * 0.300, 3)
    w3_h100_hrs = round(w3_a100_hrs / h100_speedup, 3)
    w3_a100_timeout_sec = 2700
    w3_h100_timeout_sec = 1800

    w4_shards = 2
    w4_cpu_hrs = 0.600
    w4_cpu_timeout_sec = 1800

    def _res_bound(n_workers: int, timeout_sec: int, rate: float) -> float:
        return round(
            n_workers
            * (float(timeout_sec) + MODAL_CONTAINER_OVERHEAD_SEC)
            * rate
            / 3600.0,
            4,
        )

    waves = [
        {
            "a100_80gb_decorator_timeout_sec": w1_a100_timeout_sec,
            "a100_80gb_gpu_hours": w1_a100_hrs,
            "a100_80gb_hard_decorator_reservation_bound_usd": _res_bound(
                w1_shards, w1_a100_timeout_sec, a100_rate
            ),
            "a100_80gb_projected_metered_cost_usd": round(w1_a100_hrs * a100_rate, 4),
            "description": (
                f"Sharded 3B-8B P_enc sensing + CUDA-routed FP64 balanced SVD "
                f"+ streamed NVMe shard I/O ({cfg.n_stage2_subjects} checkpoints)"
            ),
            "h100_80gb_decorator_timeout_sec": w1_h100_timeout_sec,
            "h100_80gb_gpu_hours": w1_h100_hrs,
            "h100_80gb_hard_decorator_reservation_bound_usd": _res_bound(
                w1_shards, w1_h100_timeout_sec, h100_rate
            ),
            "h100_80gb_projected_metered_cost_usd": round(w1_h100_hrs * h100_rate, 4),
            "n_shards": w1_shards,
            "wave_id": "stage2_wave1_sensing_and_svd",
        },
        {
            "a100_80gb_decorator_timeout_sec": w2_a100_timeout_sec,
            "a100_80gb_gpu_hours": w2_a100_hrs,
            "a100_80gb_hard_decorator_reservation_bound_usd": _res_bound(
                w2_shards, w2_a100_timeout_sec, a100_rate
            ),
            "a100_80gb_projected_metered_cost_usd": round(w2_a100_hrs * a100_rate, 4),
            "description": (
                f"Hyper-TANGENT 8B INT8-grid KL training across "
                f"{cfg.n_lofo_folds} LOFO folds"
            ),
            "h100_80gb_decorator_timeout_sec": w2_h100_timeout_sec,
            "h100_80gb_gpu_hours": w2_h100_hrs,
            "h100_80gb_hard_decorator_reservation_bound_usd": _res_bound(
                w2_shards, w2_h100_timeout_sec, h100_rate
            ),
            "h100_80gb_projected_metered_cost_usd": round(w2_h100_hrs * h100_rate, 4),
            "n_shards": w2_shards,
            "wave_id": "stage2_wave2_hyper_tangent_int8_kl",
        },
        {
            "a100_80gb_decorator_timeout_sec": w3_a100_timeout_sec,
            "a100_80gb_gpu_hours": w3_a100_hrs,
            "a100_80gb_hard_decorator_reservation_bound_usd": _res_bound(
                w3_shards, w3_a100_timeout_sec, a100_rate
            ),
            "a100_80gb_projected_metered_cost_usd": round(w3_a100_hrs * a100_rate, 4),
            "description": (
                f"Sealed 640-item 4-Pillar AA-Mirror eval generation "
                f"({cfg.n_eval_arms} named arms, seq_len={cfg.eval_seq_len}, "
                f"batch_size={cfg.eval_batch_size})"
            ),
            "h100_80gb_decorator_timeout_sec": w3_h100_timeout_sec,
            "h100_80gb_gpu_hours": w3_h100_hrs,
            "h100_80gb_hard_decorator_reservation_bound_usd": _res_bound(
                w3_shards, w3_h100_timeout_sec, h100_rate
            ),
            "h100_80gb_projected_metered_cost_usd": round(w3_h100_hrs * h100_rate, 4),
            "n_shards": w3_shards,
            "wave_id": "stage2_wave3_aa_mirror_640_eval_gen",
        },
        {
            "a100_80gb_decorator_timeout_sec": w4_cpu_timeout_sec,
            "a100_80gb_gpu_hours": 0.0,
            "a100_80gb_hard_decorator_reservation_bound_usd": _res_bound(
                w4_shards, w4_cpu_timeout_sec, CPU_JUDGE_4CPU_USD_PER_HR
            ),
            "a100_80gb_projected_metered_cost_usd": round(
                w4_cpu_hrs * CPU_JUDGE_4CPU_USD_PER_HR, 4
            ),
            "description": (
                "CPU-only Code/Math/IFEval deterministic judge + standalone BF16 export"
            ),
            "h100_80gb_decorator_timeout_sec": w4_cpu_timeout_sec,
            "h100_80gb_gpu_hours": 0.0,
            "h100_80gb_hard_decorator_reservation_bound_usd": _res_bound(
                w4_shards, w4_cpu_timeout_sec, CPU_JUDGE_4CPU_USD_PER_HR
            ),
            "h100_80gb_projected_metered_cost_usd": round(
                w4_cpu_hrs * CPU_JUDGE_4CPU_USD_PER_HR, 4
            ),
            "n_shards": w4_shards,
            "wave_id": "stage2_wave4_cpu_judge_and_sharded_export",
        },
    ]

    proj_a100 = round(
        sum(w["a100_80gb_projected_metered_cost_usd"] for w in waves), 2
    )
    proj_h100 = round(
        sum(w["h100_80gb_projected_metered_cost_usd"] for w in waves), 2
    )
    hard_a100 = round(
        sum(w["a100_80gb_hard_decorator_reservation_bound_usd"] for w in waves), 2
    )
    hard_h100 = round(
        sum(w["h100_80gb_hard_decorator_reservation_bound_usd"] for w in waves), 2
    )

    return {
        "a100_80gb_all_in_rate_usd_per_hr": a100_rate,
        "a100_80gb_gpu_rate_usd_per_hr": A100_80GB_GPU_USD_PER_HR,
        "a100_80gb_hard_worst_case_decorator_reservation_bound_usd": hard_a100,
        "a100_80gb_projected_metered_cost_usd": proj_a100,
        "a100_80gb_projected_total_usd": proj_a100,
        "container_overhead_sec": MODAL_CONTAINER_OVERHEAD_SEC,
        "cpu_judge_rate_usd_per_hr": CPU_JUDGE_4CPU_USD_PER_HR,
        "current_stage2_gpu_authority_usd": 0.0,
        "gpu_host_cpu_ram_overhead_usd_per_hr": GPU_HOST_CPU_RAM_OVERHEAD_USD_PER_HR,
        "h100_80gb_all_in_rate_usd_per_hr": h100_rate,
        "h100_80gb_gpu_rate_usd_per_hr": H100_80GB_GPU_USD_PER_HR,
        "h100_80gb_hard_worst_case_decorator_reservation_bound_usd": hard_h100,
        "h100_80gb_projected_metered_cost_usd": proj_h100,
        "h100_80gb_projected_total_usd": proj_h100,
        "recommended_tier": "H100-80GB" if proj_h100 < proj_a100 else "A100-80GB",
        "reservation_formula": (
            "sum(n_shards * (worker_timeout_sec + 30.0) * published_rate / 3600.0)"
        ),
        "waves": waves,
    }


def compute_stage2_8b_vram_and_throughput_plan(
    specs: Sequence[Stage2ArchSpec] = FLAGSHIP_8B_ARCH_SPECS,
    *,
    config: VramPlannerConfig | None = None,
) -> dict[str, Any]:
    """Analytically compute and fail-closed verify A100-80GB / H100 VRAM & budget."""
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

    return {
        "approval_gate_status": "HELD_PENDING_STAGE1B_AND_MAX_BUDGET_APPROVAL",
        "budget_proposal_for_max_gate": _build_stage2_wave_budget_table(cfg),
        "config": {
            "eval_batch_size": cfg.eval_batch_size,
            "eval_max_new_tokens_cap": STAGE2_EVAL_MAX_NEW_TOKENS_CAP,
            "eval_prompt_token_budget": STAGE2_EVAL_PROMPT_TOKEN_BUDGET,
            "eval_seq_len": cfg.eval_seq_len,
            "host_shard_buffer_gib": cfg.host_shard_buffer_gib,
            "hyper_tangent_meta_params": cfg.hyper_tangent_meta_params,
            "hyper_tangent_rank": cfg.hyper_tangent_rank,
            "n_eval_arms": cfg.n_eval_arms,
            "n_lofo_folds": cfg.n_lofo_folds,
            "n_stage2_subjects": cfg.n_stage2_subjects,
            "sensing_micro_batch_size": cfg.sensing_micro_batch_size,
            "sensing_seq_len": cfg.sensing_seq_len,
        },
        "envelope_18944x4096_fp64_mib": envelope_fp64_mib,
        "gpu_total_vram_gib": STAGE2_GPU_TOTAL_VRAM_GIB,
        "host_ram_single_model_stream_ceiling_gib": (
            STAGE2_HOST_RAM_SINGLE_MODEL_STREAM_CEILING_GIB
        ),
        "logit_slab_ceiling_gib": STAGE2_LOGIT_SLAB_CEILING_GIB,
        "max_single_matrix_fp64_mib_across_specs": round(worst_single_fp64_mib, 4),
        "models_evaluated_count": len(per_model_plans),
        "peak_vram_ceiling_gib": STAGE2_PEAK_VRAM_CEILING_GIB,
        "per_family_peak_vram_gib": dict(sorted(per_family_peak_vram_gib.items())),
        "per_model_plans": per_model_plans,
        "svd_and_disk_io_accounting": {
            "cpu_4vcpu_lapack_svd_252_matrices_est_sec": 540.0,
            "cuda_a100_fp64_svd_252_matrices_est_sec": 48.0,
            "cuda_h100_fp64_svd_252_matrices_est_sec": 19.0,
            "ephemeral_nvme_sequential_read_write_gbps": 2.0,
            "per_8b_ckpt_shard_io_est_sec": 16.0,
            "routed_svd_backend": "cuda_fp64_single_matrix_stream",
            "single_matrix_18944x4096_fp64_input_mib": envelope_fp64_mib,
            "single_matrix_18944x4096_fp64_svd_workspace_gib": 2.3125,
            "worst_case_streamed_host_ram_gib": round(worst_host_ram_gib, 4),
        },
        "worst_case_headroom_gib": round(
            STAGE2_GPU_TOTAL_VRAM_GIB - worst_peak_vram_gib, 4
        ),
        "worst_case_logit_slab_gib": round(worst_logit_slab_gib, 4),
        "worst_case_model_repo_id": worst_model_rec["repo_id"],
        "worst_case_peak_vram_gib": round(worst_peak_vram_gib, 4),
        "worst_case_streamed_host_ram_gib": round(worst_host_ram_gib, 4),
    }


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


def build_offline_synthetic_fast_tokenizer(
    vocab_size: int = 128,
) -> PreTrainedTokenizerFast:
    """Build a deterministic offline BPE `PreTrainedTokenizerFast` (0 network calls)."""
    vocab: dict[str, int] = {"<unk>": 0, "<bos>": 1, "<eos>": 2, "<pad>": 3}
    ascii_chars = [chr(code) for code in range(33, 127)]
    for ch in ascii_chars:
        if len(vocab) < vocab_size and ch not in vocab:
            vocab[ch] = len(vocab)
    extra_idx = 0
    while len(vocab) < vocab_size:
        cand = f"extra_{extra_idx}"
        if cand not in vocab:
            vocab[cand] = len(vocab)
        extra_idx += 1
    tok_obj = Tokenizer(BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    tok_obj.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=tok_obj,
        unk_token="<unk>",
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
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
                w0_bf16 = param.data.to(torch.bfloat16)
                delta_bf16 = (b_bal.to(torch.float32) @ a_bal.to(torch.float32)).to(
                    torch.bfloat16
                )
                param.data = (w0_bf16 + delta_bf16).to(param.dtype)
                edited_keys.append(name)
    if not any(k.endswith("lm_head.weight") for k in edited_keys):
        raise Stage2ContractViolationError("Expected lm_head.weight to be edited!")
    return {
        "edited_parameter_count": len(edited_keys),
        "lm_head_edited": True,
    }


def _assert_all_state_tensors_finite(
    state_map: Mapping[str, torch.Tensor],
    *,
    label: str,
) -> None:
    """Assert `torch.isfinite(t).all()` across every weight and buffer tensor."""
    for key, tensor in state_map.items():
        check_t = (
            tensor.to(torch.float32)
            if tensor.dtype == torch.bfloat16
            else tensor
        )
        if not bool(torch.isfinite(check_t).all().item()):
            raise Stage2ContractViolationError(
                f"Non-finite (NaN/Inf) value detected in {label} tensor '{key}'!"
            )


@dataclass(frozen=True)
class ShardedExportConfig:
    """Options for `export_and_verify_standalone_sharded_bf16_checkpoint`."""

    max_shard_size: str = "4GB"
    chunk_bytes: int = 64 * 1024 * 1024
    require_multi_shard: bool = True
    logit_abs_tol: float = RELOAD_LOGIT_ABS_TOL
    probe_text: str = "tok4 tok7 tok11 tok19 tok23"


def export_and_verify_standalone_sharded_bf16_checkpoint(
    model: nn.Module,
    export_dir: Path,
    *,
    test_input_ids: torch.Tensor | None = None,
    tokenizer: PreTrainedTokenizerFast | None = None,
    config: ShardedExportConfig | None = None,
) -> dict[str, Any]:
    """Export standalone BF16 shards + optional tokenizer & verify NaN-safe parity."""
    cfg = config or ShardedExportConfig()
    export_dir.mkdir(parents=True, exist_ok=True)
    model_bf16 = model.eval()

    # Validate finiteness BEFORE casting/saving so NaN/Inf in lm_head fails immediately
    _assert_all_state_tensors_finite(model_bf16.state_dict(), label="pre-export")
    for param in model_bf16.parameters():
        param.data = param.data.to(dtype=torch.bfloat16)
    for mod in model_bf16.modules():
        for bname, buf in list(mod._buffers.items()):
            if buf is not None and bname != "inv_freq" and buf.is_floating_point():
                mod._buffers[bname] = buf.to(dtype=torch.bfloat16)
    _assert_all_state_tensors_finite(model_bf16.state_dict(), label="exported-bf16")

    probe_ids = _resolve_nonempty_export_probe_ids(test_input_ids, tokenizer, cfg)
    model_bf16.save_pretrained(
        export_dir,
        safe_serialization=True,
        max_shard_size=cfg.max_shard_size,
    )
    if tokenizer is not None:
        tokenizer.save_pretrained(export_dir)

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
    if index_file.exists():
        validate_sharded_safetensors_index(
            export_dir,
            IndexValidationSpec(chunk_bytes=cfg.chunk_bytes),
        )

    file_hashes = {
        fpath.name: compute_chunked_file_sha256(fpath, chunk_bytes=cfg.chunk_bytes)
        for fpath in sorted(export_dir.iterdir())
        if fpath.is_file()
    }
    reloaded, tokenizer_reloaded = _reload_offline_model_and_tokenizer(
        export_dir, expect_tokenizer=tokenizer is not None, probe_ids=probe_ids, cfg=cfg
    )
    max_weight_diff, max_logit_diff = _verify_finite_weight_and_logit_parity(
        model_bf16, reloaded, probe_ids, cfg.logit_abs_tol
    )

    return {
        "chunk_bytes": cfg.chunk_bytes,
        "file_sha256s": file_hashes,
        "finite_weights_and_logits_verified": True,
        "has_sharded_index": index_file.exists(),
        "max_logit_abs_diff": max_logit_diff,
        "max_weight_abs_diff": max_weight_diff,
        "offline_tokenizer_reload_verified": tokenizer_reloaded,
        "probe_token_count": int(probe_ids.numel()),
        "reload_parity_verified": True,
        "shard_count": len(shard_files),
    }


def _resolve_nonempty_export_probe_ids(
    test_input_ids: torch.Tensor | None,
    tokenizer: PreTrainedTokenizerFast | None,
    cfg: ShardedExportConfig,
) -> torch.Tensor:
    """Require an actual non-empty token probe whenever reload parity is computed."""
    if test_input_ids is not None:
        if test_input_ids.numel() <= 0:
            raise Stage2ContractViolationError(
                "test_input_ids must be non-empty for reload_parity_verified!"
            )
        return test_input_ids
    if tokenizer is not None:
        enc = tokenizer(cfg.probe_text, return_tensors="pt")
        ids = enc["input_ids"]
        if ids.numel() <= 0:
            raise Stage2ContractViolationError("Tokenizer produced empty probe_ids!")
        return ids
    raise Stage2ContractViolationError(
        "Non-empty test_input_ids or tokenizer probe required for reload parity!"
    )


def _reload_offline_model_and_tokenizer(
    export_dir: Path,
    *,
    expect_tokenizer: bool,
    probe_ids: torch.Tensor,
    cfg: ShardedExportConfig,
) -> tuple[nn.Module, bool]:
    """Reload exported model (and optional tokenizer) strictly offline."""
    tokenizer_verified = False
    if expect_tokenizer:
        rel_tok = AutoTokenizer.from_pretrained(
            export_dir,
            local_files_only=True,
            trust_remote_code=False,
        )
        rel_ids = rel_tok(cfg.probe_text, return_tensors="pt")["input_ids"]
        if rel_ids.numel() <= 0:
            raise Stage2ContractViolationError("Reloaded tokenizer returned 0 tokens!")
        if probe_ids.shape == rel_ids.shape and not torch.equal(probe_ids, rel_ids):
            raise Stage2ContractViolationError(
                "Reloaded offline tokenizer token IDs drifted from source tokenizer!"
            )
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
    return reloaded, tokenizer_verified


def _verify_finite_weight_and_logit_parity(
    model_bf16: nn.Module,
    reloaded: nn.Module,
    probe_ids: torch.Tensor,
    logit_abs_tol: float,
) -> tuple[float, float]:
    """Assert finiteness on all weights & logits BEFORE checking `<= tol`."""
    src_sd = model_bf16.state_dict()
    rel_sd = reloaded.state_dict()
    if set(src_sd.keys()) != set(rel_sd.keys()):
        raise Stage2ContractViolationError(
            "Reloaded checkpoint state_dict keys differ from exported model!"
        )
    _assert_all_state_tensors_finite(rel_sd, label="reloaded-bf16")

    max_weight_diff = 0.0
    for key, src_t in src_sd.items():
        diff = float(
            (src_t.to(torch.float32) - rel_sd[key].to(torch.float32))
            .abs()
            .max()
            .item()
        )
        if not math.isfinite(diff):
            raise Stage2ContractViolationError(
                f"Non-finite weight diff on '{key}': {diff}"
            )
        max_weight_diff = max(max_weight_diff, diff)

    with torch.no_grad():
        src_logits = model_bf16(input_ids=probe_ids).logits.to(torch.float32)
        rel_logits = reloaded(input_ids=probe_ids).logits.to(torch.float32)
    if src_logits.numel() <= 0 or rel_logits.numel() <= 0:
        raise Stage2ContractViolationError("Empty logits tensor in parity forward!")
    if not bool(torch.isfinite(src_logits).all().item()):
        raise Stage2ContractViolationError("Non-finite source logits in parity check!")
    if not bool(torch.isfinite(rel_logits).all().item()):
        raise Stage2ContractViolationError("Non-finite reloaded logits in parity!")

    max_logit_diff = float((src_logits - rel_logits).abs().max().item())
    if not math.isfinite(max_weight_diff) or not math.isfinite(max_logit_diff):
        raise Stage2ContractViolationError(
            f"Non-finite parity diff: weight={max_weight_diff}, logit={max_logit_diff}"
        )
    if max_weight_diff > 0.0 or max_logit_diff > logit_abs_tol:
        raise Stage2ContractViolationError(
            f"Sharded BF16 reload parity failed: "
            f"max_weight_diff={max_weight_diff}, max_logit_diff={max_logit_diff}"
        )
    return max_weight_diff, max_logit_diff


# ---------------------------------------------------------------------------
# 5. Locked 8B 4-Pillar AA-Mirror Wave-3 Validator, Roster, & AST Gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Stage2EvalBenchmarkSpec:
    """Locked specification for one benchmark inside the 4-Pillar AA-Mirror Index."""

    benchmark_id: str
    pillar: str
    pillar_weight: float
    n_items: int
    max_new_tokens: int
    hf_dataset_id: str
    hf_config: str | None
    hf_split: str
    pinned_revision_sha: str


STAGE2_AA_MIRROR_BENCHMARKS: tuple[Stage2EvalBenchmarkSpec, ...] = (
    Stage2EvalBenchmarkSpec(
        benchmark_id="LiveCodeBench-PublicIO-64",
        pillar="Coding",
        pillar_weight=0.25,
        n_items=64,
        max_new_tokens=768,
        hf_dataset_id="livecodebench/code_generation_lite",
        hf_config=None,
        hf_split="test",
        pinned_revision_sha="0fe84c3912ea0c4d4a78037083943e8f0c4dd505",
    ),
    Stage2EvalBenchmarkSpec(
        benchmark_id="HumanEval-OfficialCheck-64",
        pillar="Coding",
        pillar_weight=0.25,
        n_items=64,
        max_new_tokens=512,
        hf_dataset_id="openai/openai_humaneval",
        hf_config=None,
        hf_split="test",
        pinned_revision_sha="7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
    ),
    Stage2EvalBenchmarkSpec(
        benchmark_id="MBPP-TestList-64",
        pillar="Coding",
        pillar_weight=0.25,
        n_items=64,
        max_new_tokens=512,
        hf_dataset_id="google-research-datasets/mbpp",
        hf_config="sanitized",
        hf_split="test",
        pinned_revision_sha="4bb6404fdc6cacfda99d4ac4205087b89d32030c",
    ),
    Stage2EvalBenchmarkSpec(
        benchmark_id="TheoremQA-64",
        pillar="Science & Math Reasoning",
        pillar_weight=0.25,
        n_items=64,
        max_new_tokens=1024,
        hf_dataset_id="TIGER-Lab/TheoremQA",
        hf_config=None,
        hf_split="test",
        pinned_revision_sha="a340b1782960a712843aae3ed25f1e013cc008a5",
    ),
    Stage2EvalBenchmarkSpec(
        benchmark_id="MATH-500-64",
        pillar="Science & Math Reasoning",
        pillar_weight=0.25,
        n_items=64,
        max_new_tokens=1024,
        hf_dataset_id="HuggingFaceH4/MATH-500",
        hf_config=None,
        hf_split="test",
        pinned_revision_sha="6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
    ),
    Stage2EvalBenchmarkSpec(
        benchmark_id="GSM8K-64",
        pillar="Science & Math Reasoning",
        pillar_weight=0.25,
        n_items=64,
        max_new_tokens=512,
        hf_dataset_id="openai/gsm8k",
        hf_config="main",
        hf_split="test",
        pinned_revision_sha="740312add88f781978c0658806c59bc2815b9866",
    ),
    Stage2EvalBenchmarkSpec(
        benchmark_id="MMLU-Pro-64",
        pillar="General Knowledge",
        pillar_weight=0.25,
        n_items=64,
        max_new_tokens=256,
        hf_dataset_id="TIGER-Lab/MMLU-Pro",
        hf_config=None,
        hf_split="test",
        pinned_revision_sha="b189ec765aa7ed75c8acfea42df31fdae71f97be",
    ),
    Stage2EvalBenchmarkSpec(
        benchmark_id="ARC-Challenge-64",
        pillar="General Knowledge",
        pillar_weight=0.25,
        n_items=64,
        max_new_tokens=256,
        hf_dataset_id="allenai/ai2_arc",
        hf_config="ARC-Challenge",
        hf_split="test",
        pinned_revision_sha="210d026faf9955653af8916fad021475a3f00453",
    ),
    Stage2EvalBenchmarkSpec(
        benchmark_id="IFEval-64",
        pillar="Knowledge Work & IF",
        pillar_weight=0.25,
        n_items=64,
        max_new_tokens=768,
        hf_dataset_id="google/IFEval",
        hf_config=None,
        hf_split="train",
        pinned_revision_sha="966cd89545d6b6acfd7638bc708b98261ca58e84",
    ),
    Stage2EvalBenchmarkSpec(
        benchmark_id="BBH-64",
        pillar="Knowledge Work & IF",
        pillar_weight=0.25,
        n_items=64,
        max_new_tokens=512,
        hf_dataset_id="SaylorTwift/bbh",
        hf_config="boolean_expressions",
        hf_split="test",
        pinned_revision_sha="b5306be6f827cfafbb545ff5a51f96916029b0fd",
    ),
)

STAGE2_TOTAL_EVAL_ITEMS = sum(b.n_items for b in STAGE2_AA_MIRROR_BENCHMARKS)  # 640
STAGE2_FOUR_ROLES: tuple[str, ...] = (
    "P_enc",
    "D_kl_train",
    "D_kl_val",
    "D_eval_sealed",
)
STAGE2_GRADER_VERSION_TAG = "muat_aa_mirror_deterministic_grader_v1_1"
STAGE2_GRADER_VERSION_SHA256 = hashlib.sha256(
    STAGE2_GRADER_VERSION_TAG.encode("utf-8")
).hexdigest()

# Explicit 20-arm Stage-2 Wave-3 roster & paired reference graph
STAGE2_WAVE3_NAMED_ARM_ROSTER: tuple[str, ...] = (
    "anchor_qwen3_8b_base",
    "anchor_qwen3_8b_specialist",
    "anchor_qwen2_5_7b_base",
    "anchor_qwen2_5_7b_specialist",
    "anchor_qwen3_4b_base",
    "anchor_llama3_1_8b_base",
    "hyper_tangent_bf16",
    "int8_qlora_stable",
    "int8_fixed_scale",
    "int8_post_merge_recalibrated",
    "ablation_1_no_balanced_svd_gauge",
    "ablation_2_no_matrix_geometry_descriptors",
    "ablation_3_no_kl_logit_refinement",
    "baseline_task_arithmetic",
    "baseline_ties",
    "baseline_dare_ties",
    "baseline_naive_factor_avg",
    "regime_b_unseen_llama3_1_8b_hyper_tangent",
    "regime_b_unseen_qwen2_5_7b_hyper_tangent",
    "regime_b_unseen_qwen3_4b_hyper_tangent",
)

STAGE2_WAVE3_PAIRED_REFERENCE_BY_ARM: dict[str, tuple[str, ...]] = {
    "ablation_1_no_balanced_svd_gauge": (
        "anchor_qwen3_8b_base",
        "hyper_tangent_bf16",
    ),
    "ablation_2_no_matrix_geometry_descriptors": (
        "anchor_qwen3_8b_base",
        "hyper_tangent_bf16",
    ),
    "ablation_3_no_kl_logit_refinement": (
        "anchor_qwen3_8b_base",
        "hyper_tangent_bf16",
    ),
    "anchor_llama3_1_8b_base": (),
    "anchor_qwen2_5_7b_base": (),
    "anchor_qwen2_5_7b_specialist": ("anchor_qwen2_5_7b_base",),
    "anchor_qwen3_4b_base": (),
    "anchor_qwen3_8b_base": (),
    "anchor_qwen3_8b_specialist": ("anchor_qwen3_8b_base",),
    "baseline_dare_ties": (
        "anchor_qwen3_8b_base",
        "anchor_qwen3_8b_specialist",
    ),
    "baseline_naive_factor_avg": (
        "anchor_qwen3_8b_base",
        "anchor_qwen3_8b_specialist",
    ),
    "baseline_task_arithmetic": (
        "anchor_qwen3_8b_base",
        "anchor_qwen3_8b_specialist",
    ),
    "baseline_ties": (
        "anchor_qwen3_8b_base",
        "anchor_qwen3_8b_specialist",
    ),
    "hyper_tangent_bf16": (
        "anchor_qwen3_8b_base",
        "anchor_qwen3_8b_specialist",
    ),
    "int8_fixed_scale": (
        "anchor_qwen3_8b_base",
        "anchor_qwen3_8b_specialist",
    ),
    "int8_post_merge_recalibrated": (
        "anchor_qwen3_8b_base",
        "anchor_qwen3_8b_specialist",
    ),
    "int8_qlora_stable": (
        "anchor_qwen3_8b_base",
        "anchor_qwen3_8b_specialist",
    ),
    "regime_b_unseen_llama3_1_8b_hyper_tangent": ("anchor_llama3_1_8b_base",),
    "regime_b_unseen_qwen2_5_7b_hyper_tangent": (
        "anchor_qwen2_5_7b_base",
        "anchor_qwen2_5_7b_specialist",
    ),
    "regime_b_unseen_qwen3_4b_hyper_tangent": ("anchor_qwen3_4b_base",),
}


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


def build_stage2_aa_mirror_eval_bank_skeleton() -> list[dict[str, Any]]:
    """Build deterministic 640-item AA-Mirror bank skeleton with full provenance."""
    rows: list[dict[str, Any]] = []
    for bench in STAGE2_AA_MIRROR_BENCHMARKS:
        for idx in range(bench.n_items):
            prompt = f"[{bench.benchmark_id} #{idx:03d}] Solve item {idx}."
            gold_target = f"GOLD::{bench.benchmark_id}::{idx:03d}"
            rows.append(
                {
                    "benchmark_id": bench.benchmark_id,
                    "declared_cap": bench.max_new_tokens,
                    "gold_target": gold_target,
                    "hf_config": bench.hf_config,
                    "hf_dataset_id": bench.hf_dataset_id,
                    "hf_split": bench.hf_split,
                    "item_id": f"{bench.benchmark_id}::{idx:03d}",
                    "max_new_tokens": bench.max_new_tokens,
                    "pillar": bench.pillar,
                    "pinned_revision_sha": bench.pinned_revision_sha,
                    "prompt": prompt,
                    "prompt_sha256": compute_prompt_sha256(prompt),
                    "role": "D_eval_sealed",
                    "sub_benchmark": bench.benchmark_id,
                }
            )
    return rows


def compute_eval_bank_sha256(rows: Sequence[Mapping[str, Any]]) -> str:
    """Compute deterministic canonical SHA-256 over a non-empty 640-item eval bank."""
    if not rows:
        raise Stage2ContractViolationError("Eval bank must not be empty!")
    canonical = sorted(
        (
            {
                "benchmark_id": str(r["benchmark_id"]),
                "item_id": str(r["item_id"]),
                "max_new_tokens": int(r["max_new_tokens"]),
                "pillar": str(r["pillar"]),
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


def compute_gold_test_payload_sha256(rows: Sequence[Mapping[str, Any]]) -> str:
    """Compute canonical 64-hex SHA-256 over the 640-item gold/test grading payload."""
    if len(rows) != STAGE2_TOTAL_EVAL_ITEMS:
        raise Stage2ContractViolationError(
            f"Expected {STAGE2_TOTAL_EVAL_ITEMS} eval rows for gold payload digest, "
            f"got {len(rows)}"
        )
    canonical = sorted(
        (
            {
                "gold_target": str(r.get("gold_target", r["item_id"])),
                "hf_config": r.get("hf_config"),
                "hf_dataset_id": str(r["hf_dataset_id"]),
                "hf_split": str(r.get("hf_split", "test")),
                "item_id": str(r["item_id"]),
                "pinned_revision_sha": str(r["pinned_revision_sha"]),
            }
            for r in rows
        ),
        key=lambda x: x["item_id"],
    )
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(payload).hexdigest()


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
                if role == "D_eval_sealed" and "benchmark_id" in rows[0]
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


class Stage2EvalSplitAccessGuard:
    """Enforces strict 64-hex hashes, consume-once (`== 1`), & idempotent retry."""

    def __init__(
        self,
        eval_bank_sha256: str,
        *,
        role_bank_sha256s: Mapping[str, str] | None = None,
    ) -> None:
        self.eval_bank_sha256 = assert_strict_hex64(
            eval_bank_sha256, field_name="eval_bank_sha256"
        )
        self.role_bank_sha256s: dict[str, str] = {}
        if role_bank_sha256s is not None:
            for rname in ("P_enc", "D_kl_train", "D_kl_val"):
                self.role_bank_sha256s[rname] = assert_strict_hex64(
                    str(role_bank_sha256s.get(rname, "")),
                    field_name=f"{rname}_bank_sha256",
                )
        self.frozen = False
        self.frozen_weights_sha256: str | None = None
        self.pre_freeze_sealed_attempts: int = 0
        self.authorized_sealed_looks: int = 0
        self.cached_idempotent_retries: int = 0
        self._cached_sealed_result: dict[str, Any] | None = None
        self.allowed_pre_freeze_reads: dict[str, int] = {
            "D_kl_train": 0,
            "D_kl_val": 0,
            "P_enc": 0,
        }

    @property
    def post_freeze_sealed_reads(self) -> int:
        """Alias returning `authorized_sealed_looks` (`<= 1`)."""
        return self.authorized_sealed_looks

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

    def _verify_live_weights_digest(self, live_weights_sha256: str | None) -> str:
        if not self.frozen or self.frozen_weights_sha256 is None:
            self.pre_freeze_sealed_attempts += 1
            raise SealedEvalAccessViolationError(
                "Forbidden pre-freeze access to D_eval_sealed!"
            )
        checked_live = (
            assert_strict_hex64(
                live_weights_sha256, field_name="live_weights_sha256"
            )
            if live_weights_sha256 is not None
            else self.frozen_weights_sha256
        )
        if checked_live != self.frozen_weights_sha256:
            raise SealedEvalAccessViolationError(
                f"Live weight digest mismatch vs frozen Stage-2 weights: "
                f"{checked_live} != {self.frozen_weights_sha256}"
            )
        return checked_live

    def request_split(
        self,
        role: str,
        *,
        live_weights_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Authorize pre-freeze dev splits or consume-once (`== 1`) `D_eval_sealed`."""
        if role not in STAGE2_FOUR_ROLES:
            raise Stage2ContractViolationError(f"Unknown split role: '{role}'")
        if role != "D_eval_sealed":
            self.allowed_pre_freeze_reads[role] += 1
            return {"authorized": True, "frozen": self.frozen, "role": role}
        verified_live = self._verify_live_weights_digest(live_weights_sha256)
        if self.authorized_sealed_looks >= 1:
            raise SealedEvalAccessViolationError(
                "D_eval_sealed already consumed once post-freeze (1-shot lock)!"
            )
        self.authorized_sealed_looks += 1
        return {
            "authorized": True,
            "authorized_sealed_looks": self.authorized_sealed_looks,
            "eval_bank_sha256": self.eval_bank_sha256,
            "frozen_weights_sha256": verified_live,
            "post_freeze_read_index": self.authorized_sealed_looks,
            "role": role,
        }

    def execute_consume_once_with_idempotent_cache(
        self,
        live_weights_digest_fn: Callable[[], str],
        runner_fn: Callable[[], dict[str, Any]],
    ) -> dict[str, Any]:
        """Consume `D_eval_sealed` once; replay cached result on idempotent retry."""
        live_sha = self._verify_live_weights_digest(live_weights_digest_fn())
        if self._cached_sealed_result is not None:
            self.cached_idempotent_retries += 1
            return {
                "authorized_sealed_looks": self.authorized_sealed_looks,
                "cached_idempotent_retries": self.cached_idempotent_retries,
                "from_idempotent_cache": True,
                "live_weights_sha256_reverified": live_sha,
                "payload": self._cached_sealed_result,
            }
        self.request_split("D_eval_sealed", live_weights_sha256=live_sha)
        result_payload = dict(runner_fn())
        self._cached_sealed_result = result_payload
        return {
            "authorized_sealed_looks": self.authorized_sealed_looks,
            "cached_idempotent_retries": self.cached_idempotent_retries,
            "from_idempotent_cache": False,
            "live_weights_sha256_reverified": live_sha,
            "payload": result_payload,
        }


def run_exact_cap_bucketed_generation(
    rows: Sequence[Mapping[str, Any]],
    generate_batch_fn: Callable[[list[Mapping[str, Any]], int], list[dict[str, Any]]],
    *,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Bucket rows by exact `max_new_tokens` cap and bind full row provenance."""
    if batch_size <= 0:
        raise Stage2ContractViolationError("batch_size must be positive.")

    buckets: dict[int, list[Mapping[str, Any]]] = {}
    for row in rows:
        cap = int(row.get("declared_cap", row["max_new_tokens"]))
        if cap <= 0 or cap > STAGE2_EVAL_MAX_NEW_TOKENS_CAP:
            raise Stage2ContractViolationError(f"Invalid declared_cap={cap}")
        buckets.setdefault(cap, []).append(row)

    outputs: list[dict[str, Any]] = []
    batch_audit: list[dict[str, Any]] = []

    for cap in sorted(buckets.keys()):
        bucket_rows = buckets[cap]
        for start in range(0, len(bucket_rows), batch_size):
            batch = list(bucket_rows[start : start + batch_size])
            gen_results = generate_batch_fn(batch, cap)
            if len(gen_results) != len(batch):
                raise Stage2ContractViolationError(
                    f"Generator returned {len(gen_results)} rows "
                    f"for batch of {len(batch)}"
                )
            for row, res in zip(batch, gen_results, strict=True):
                outputs.append(_bind_and_validate_generated_row(row, res, cap))
            batch_audit.append(
                {
                    "batch_size": len(batch),
                    "distinct_caps_in_batch": 1,
                    "exact_cap": cap,
                }
            )

    return {
        "batch_count": len(batch_audit),
        "batch_size_configured": batch_size,
        "distinct_cap_buckets": sorted(buckets.keys()),
        "overage_count": 0,
        "outputs": outputs,
        "total_rows": len(outputs),
    }


def _bind_and_validate_generated_row(
    expected_row: Mapping[str, Any],
    gen_res: Mapping[str, Any],
    cap: int,
) -> dict[str, Any]:
    """Bind output to `(item_id, prompt_sha256, sub_benchmark, declared_cap)`."""
    item_id = str(expected_row["item_id"])
    exp_prompt_sha = str(
        expected_row.get("prompt_sha256")
        or compute_prompt_sha256(str(expected_row["prompt"]))
    )
    assert_strict_hex64(exp_prompt_sha, field_name="prompt_sha256")
    sub_bench = str(
        expected_row.get("sub_benchmark", expected_row["benchmark_id"])
    )

    if "item_id" in gen_res and str(gen_res["item_id"]) != item_id:
        raise Stage2ContractViolationError(
            f"Misattributed item_id in batch: {gen_res['item_id']} != {item_id}"
        )
    if (
        "prompt_sha256" in gen_res
        and str(gen_res["prompt_sha256"]) != exp_prompt_sha
    ):
        raise Stage2ContractViolationError(
            f"Misattributed prompt_sha256 on {item_id}!"
        )

    raw_text = gen_res.get("response_text", gen_res.get("output_text"))
    if not isinstance(raw_text, str):
        raise Stage2ContractViolationError(
            f"Missing or non-str response_text on {item_id}: {type(raw_text)}"
        )

    raw_toks = gen_res.get("actual_generated_tokens", gen_res.get("generated_tokens"))
    if isinstance(raw_toks, bool) or not isinstance(raw_toks, int):
        raise Stage2ContractViolationError(
            f"actual_generated_tokens must be int on {item_id}, got {raw_toks!r}"
        )
    if raw_toks < 0 or raw_toks > cap:
        raise Stage2ContractViolationError(
            f"Token bound violation on {item_id}: {raw_toks} not in [0, {cap}]"
        )

    return {
        "actual_generated_tokens": raw_toks,
        "benchmark_id": sub_bench,
        "cap_max_new_tokens": cap,
        "declared_cap": cap,
        "generated_tokens": raw_toks,
        "item_id": item_id,
        "output_text": raw_text,
        "pillar": str(expected_row["pillar"]),
        "prompt_sha256": exp_prompt_sha,
        "response_text": raw_text,
        "sub_benchmark": sub_bench,
    }


@dataclass(frozen=True)
class PreJudgeValidationContract:
    """Full Wave-3 pre-judge contract (5 hashes, provenance, 20-arm roster)."""

    five_hashes: Stage2FiveHashProvenance | None = None
    gold_test_payload_sha256: str | None = None
    grader_version_sha256: str = STAGE2_GRADER_VERSION_SHA256
    enforce_named_stage2_roster: bool = True
    paired_reference_by_arm: Mapping[str, Sequence[str]] | None = None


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
        bindings.append(
            {
                "benchmark_id": bench.benchmark_id,
                "hf_config": bench.hf_config,
                "hf_dataset_id": bench.hf_dataset_id,
                "hf_split": bench.hf_split,
                "max_new_tokens": bench.max_new_tokens,
                "n_items": bench.n_items,
                "pinned_revision_sha": bench.pinned_revision_sha,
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
) -> str:
    """Validate `(item_id, prompt_sha256, sub_benchmark, declared_cap, response)`."""
    if "item_id" not in row:
        raise Stage2ContractViolationError(f"Arm '{arm_name}' row missing item_id!")
    iid = str(row["item_id"])
    if iid not in expected_by_id:
        raise Stage2ContractViolationError(
            f"Arm '{arm_name}' contains unknown item_id '{iid}'"
        )
    exp = expected_by_id[iid]

    row_prompt_sha = str(row.get("prompt_sha256", ""))
    assert_strict_hex64(row_prompt_sha, field_name=f"{arm_name}:{iid}:prompt_sha256")
    if row_prompt_sha != exp["prompt_sha256"]:
        raise Stage2ContractViolationError(
            f"Arm '{arm_name}' prompt_sha256 mismatch on '{iid}': "
            f"{row_prompt_sha} != {exp['prompt_sha256']}"
        )

    row_bench = str(row.get("sub_benchmark", row.get("benchmark_id", "")))
    if row_bench != exp["sub_benchmark"]:
        raise Stage2ContractViolationError(
            f"Arm '{arm_name}' wrong sub_benchmark on '{iid}': "
            f"{row_bench!r} != {exp['sub_benchmark']!r}"
        )

    raw_cap = row.get("declared_cap", row.get("cap_max_new_tokens"))
    if isinstance(raw_cap, bool) or not isinstance(raw_cap, int):
        raise Stage2ContractViolationError(
            f"Arm '{arm_name}' missing/non-int declared_cap on '{iid}'"
        )
    if raw_cap != exp["declared_cap"]:
        raise Stage2ContractViolationError(
            f"Arm '{arm_name}' declared_cap mismatch on '{iid}': "
            f"{raw_cap} != {exp['declared_cap']}"
        )

    resp_txt = row.get("response_text")
    if not isinstance(resp_txt, str):
        raise Stage2ContractViolationError(
            f"Arm '{arm_name}' missing or non-str response_text on '{iid}'"
        )

    act_toks = row.get("actual_generated_tokens")
    if isinstance(act_toks, bool) or not isinstance(act_toks, int):
        raise Stage2ContractViolationError(
            f"Arm '{arm_name}' missing or non-int actual_generated_tokens on '{iid}'"
        )
    if act_toks < 0 or act_toks > raw_cap:
        raise Stage2ContractViolationError(
            f"Arm '{arm_name}' token cap breach on '{iid}': "
            f"actual_generated_tokens={act_toks} outside [0, {raw_cap}]"
        )
    return iid


def validate_pre_judge_eval_shards(
    expected_eval_bank: Sequence[Mapping[str, Any]],
    arm_shards: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    contract: PreJudgeValidationContract | None = None,
) -> dict[str, Any]:
    """Fail-closed Wave-3 validator: 5 hashes, 20-arm roster, & 640-row payloads."""
    cfg = contract or PreJudgeValidationContract()
    expected_bank_sha = assert_strict_hex64(
        compute_eval_bank_sha256(expected_eval_bank),
        field_name="eval_bank_sha256",
    )
    expected_gold_sha = compute_gold_test_payload_sha256(expected_eval_bank)
    if cfg.gold_test_payload_sha256 is not None:
        checked_gold = assert_strict_hex64(
            cfg.gold_test_payload_sha256, field_name="gold_test_payload_sha256"
        )
        if checked_gold != expected_gold_sha:
            raise Stage2ContractViolationError(
                f"gold_test_payload_sha256 mismatch: "
                f"{checked_gold} != {expected_gold_sha}"
            )
    checked_grader_sha = assert_strict_hex64(
        cfg.grader_version_sha256, field_name="grader_version_sha256"
    )
    if cfg.five_hashes is not None:
        checked_five = cfg.five_hashes.validate()
        if checked_five["d_eval_sealed_bank_sha256"] != expected_bank_sha:
            raise Stage2ContractViolationError(
                "five_hashes.d_eval_sealed_bank_sha256 != expected_eval_bank SHA-256!"
            )

    provenance = validate_dataset_provenance_bindings()
    expected_by_id = _build_expected_eval_lookup(expected_eval_bank)
    paired_map = _verify_wave3_arm_roster_and_references(arm_shards, cfg)

    arm_summaries: dict[str, dict[str, Any]] = {}
    for arm_name in sorted(arm_shards.keys()):
        shards = arm_shards[arm_name]
        if not shards:
            raise Stage2ContractViolationError(f"Arm '{arm_name}' has 0 shards!")
        seen_ids: list[str] = []
        for s_idx, shard in enumerate(shards):
            s_sha = assert_strict_hex64(
                str(shard.get("eval_bank_sha256", "")),
                field_name=f"{arm_name}:shard[{s_idx}]:eval_bank_sha256",
            )
            if s_sha != expected_bank_sha:
                raise Stage2ContractViolationError(
                    f"Arm '{arm_name}' shard {s_idx} eval_bank_sha256 mismatch!"
                )
            if (
                "grader_version_sha256" in shard
                and str(shard["grader_version_sha256"]) != checked_grader_sha
            ):
                raise Stage2ContractViolationError(
                    f"Arm '{arm_name}' shard {s_idx} grader_version_sha256 mismatch!"
                )
            for row in shard.get("rows", []):
                seen_ids.append(
                    _validate_single_wave3_output_row(row, expected_by_id, arm_name)
                )

        if len(seen_ids) != len(set(seen_ids)):
            raise Stage2ContractViolationError(
                f"Duplicate item_id detected across shards for arm '{arm_name}'!"
            )
        if set(seen_ids) != set(expected_by_id.keys()):
            missing = len(set(expected_by_id.keys()) - set(seen_ids))
            extra = len(set(seen_ids) - set(expected_by_id.keys()))
            raise Stage2ContractViolationError(
                f"640-ID bijection breach for arm '{arm_name}': "
                f"missing={missing}, extra={extra}"
            )
        arm_summaries[arm_name] = {
            "item_count": len(seen_ids),
            "paired_references": list(paired_map.get(arm_name, ())),
            "shard_count": len(shards),
            "verified_640_payload_bijection": True,
        }

    return {
        "arm_count": len(arm_summaries),
        "arm_summaries": arm_summaries,
        "dataset_provenance": provenance,
        "eval_bank_sha256": expected_bank_sha,
        "gold_test_payload_sha256": expected_gold_sha,
        "grader_version_sha256": checked_grader_sha,
        "paired_reference_by_arm": {k: list(v) for k, v in sorted(paired_map.items())},
        "total_items_verified": len(expected_by_id),
        "zero_silent_reference_omissions": True,
    }


def _build_expected_eval_lookup(
    expected_eval_bank: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Build `item_id -> {prompt_sha256, sub_benchmark, declared_cap}` map."""
    lookup: dict[str, dict[str, Any]] = {}
    for row in expected_eval_bank:
        iid = str(row["item_id"])
        psha = str(
            row.get("prompt_sha256") or compute_prompt_sha256(str(row["prompt"]))
        )
        assert_strict_hex64(psha, field_name=f"bank:{iid}:prompt_sha256")
        lookup[iid] = {
            "declared_cap": int(row.get("declared_cap", row["max_new_tokens"])),
            "prompt_sha256": psha,
            "sub_benchmark": str(row.get("sub_benchmark", row["benchmark_id"])),
        }
    if len(lookup) != STAGE2_TOTAL_EVAL_ITEMS:
        raise Stage2ContractViolationError(
            f"Expected {STAGE2_TOTAL_EVAL_ITEMS} unique eval IDs, got {len(lookup)}"
        )
    return lookup


def _verify_wave3_arm_roster_and_references(
    arm_shards: Mapping[str, Sequence[Mapping[str, Any]]],
    cfg: PreJudgeValidationContract,
) -> dict[str, tuple[str, ...]]:
    """Enforce exact named 20-arm roster (0 missing/extra) & reference presence."""
    raw_map = (
        {k: tuple(v) for k, v in cfg.paired_reference_by_arm.items()}
        if cfg.paired_reference_by_arm is not None
        else dict(STAGE2_WAVE3_PAIRED_REFERENCE_BY_ARM)
    )
    provided_arms = set(arm_shards.keys())
    if cfg.enforce_named_stage2_roster:
        expected_arms = set(raw_map.keys())
        missing_arms = sorted(expected_arms - provided_arms)
        extra_arms = sorted(provided_arms - expected_arms)
        if missing_arms or extra_arms:
            raise Stage2ContractViolationError(
                f"Stage-2 Wave-3 arm roster mismatch: "
                f"missing={missing_arms}, extra={extra_arms}"
            )
    for arm_name in sorted(provided_arms):
        refs = raw_map.get(arm_name, ())
        missing_refs = [ref for ref in refs if ref not in provided_arms]
        if missing_refs:
            raise Stage2ContractViolationError(
                f"Mandatory paired reference arm(s) omitted for '{arm_name}': "
                f"{missing_refs}"
            )
    return raw_map


def build_valid_wave3_arm_shards_fixture(
    eval_bank: Sequence[Mapping[str, Any]],
    *,
    arm_names: Sequence[str] = STAGE2_WAVE3_NAMED_ARM_ROSTER,
) -> dict[str, list[dict[str, Any]]]:
    """Build deterministic 2-shard-per-arm Wave-3 output fixture for testing."""
    bank_sha = compute_eval_bank_sha256(eval_bank)
    gen_out = run_exact_cap_bucketed_generation(
        eval_bank,
        lambda batch, cap: [
            {
                "actual_generated_tokens": min(32, cap),
                "item_id": str(r["item_id"]),
                "prompt_sha256": str(r["prompt_sha256"]),
                "response_text": f"verified_response::{r['item_id']}",
            }
            for r in batch
        ],
        batch_size=16,
    )["outputs"]
    half = len(gen_out) // 2
    return {
        arm: [
            {
                "arm_name": arm,
                "eval_bank_sha256": bank_sha,
                "grader_version_sha256": STAGE2_GRADER_VERSION_SHA256,
                "rows": [dict(r) for r in gen_out[:half]],
            },
            {
                "arm_name": arm,
                "eval_bank_sha256": bank_sha,
                "grader_version_sha256": STAGE2_GRADER_VERSION_SHA256,
                "rows": [dict(r) for r in gen_out[half:]],
            },
        ]
        for arm in arm_names
    }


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
        num_hidden_layers=4, hidden_size=16, intermediate_size=24, seed=101
    )
    f2_caught = False
    f2_dir = scratch_root / "f2_swap"
    with ShardedConvertedTrunkScratchScope(
        lambda: build_compact_synthetic_causal_lm("qwen2", tiny_cfg),
        f2_dir,
        num_hidden_layers=4,
        config=ScratchScopeConfig(max_shard_bytes=1024, scope_label="f2"),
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
            num_hidden_layers=4,
            config=ScratchScopeConfig(max_shard_bytes=1024, scope_label="f3"),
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
    out: dict[str, dict[str, Any]] = {}

    # F5: Delta=0 exact 0 post-round clamps + high-norm saturation stress test
    f5_bench = benchmark_int8_four_arms_across_delta_regimes(
        d_out=64, d_in=64, rank=4, seed=505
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
    eval_bank = build_stage2_aa_mirror_eval_bank_skeleton()
    bank_sha = compute_eval_bank_sha256(eval_bank)
    guard = Stage2EvalSplitAccessGuard(bank_sha)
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

    # F7: Late-answer witness across 640 rows (b=16 & b=24)
    def _late_witness(
        batch: list[Mapping[str, Any]],
        cap: int,
    ) -> list[dict[str, Any]]:
        return [
            {
                "actual_generated_tokens": min(cap, int(row["max_new_tokens"])),
                "response_text": (
                    "LATE_ANSWER_LEAK"
                    if cap > int(row["max_new_tokens"])
                    else "OK"
                ),
            }
            for row in batch
        ]

    g16 = run_exact_cap_bucketed_generation(eval_bank, _late_witness, batch_size=16)
    g24 = run_exact_cap_bucketed_generation(eval_bank, _late_witness, batch_size=24)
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
        scratch_root, eval_bank
    )
    return out


def _run_falsifier_f8(
    scratch_root: Path,
    eval_bank: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    full_fixture = build_valid_wave3_arm_shards_fixture(eval_bank)
    incomplete = {
        k: v for k, v in full_fixture.items() if k != "anchor_qwen3_8b_specialist"
    }
    f8_ref_caught = False
    try:
        validate_pre_judge_eval_shards(eval_bank, incomplete)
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
    """Execute deterministic <1s Red-Team Falsifiers (F1..F8)."""
    t0 = time.perf_counter()
    scratch_root.mkdir(parents=True, exist_ok=True)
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
        "benchmarks": [asdict(b) for b in STAGE2_AA_MIRROR_BENCHMARKS],
        "cross_scale_repeated_panel_contract": {
            "contamination_firewall_class": "TextContaminationFirewall",
            "direct_scaling_rungs": ["0.5B", "1.5B", "4B", "8B"],
            "eval_max_new_tokens_cap": STAGE2_EVAL_MAX_NEW_TOKENS_CAP,
            "eval_prompt_token_budget": STAGE2_EVAL_PROMPT_TOKEN_BUDGET,
            "eval_total_seq_len_budget": STAGE2_EVAL_SEQ_LEN_BUDGET,
            "intentional_repeated_panel": True,
            "stage1b_matching_dataset_revisions": 10,
            "total_sub_benchmarks": 10,
        },
        "four_roles": list(STAGE2_FOUR_ROLES),
        "grader_version_sha256": STAGE2_GRADER_VERSION_SHA256,
        "grader_version_tag": STAGE2_GRADER_VERSION_TAG,
        "named_wave3_arm_count": len(STAGE2_WAVE3_NAMED_ARM_ROSTER),
        "named_wave3_arm_roster": list(STAGE2_WAVE3_NAMED_ARM_ROSTER),
        "num_benchmarks": len(STAGE2_AA_MIRROR_BENCHMARKS),
        "paired_reference_by_arm": {
            k: list(v) for k, v in sorted(STAGE2_WAVE3_PAIRED_REFERENCE_BY_ARM.items())
        },
        "pillar_weights": {
            "Coding": 0.25,
            "General Knowledge": 0.25,
            "Knowledge Work & IF": 0.25,
            "Science & Math Reasoning": 0.25,
        },
        "total_items": STAGE2_TOTAL_EVAL_ITEMS,
    }
