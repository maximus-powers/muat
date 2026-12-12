"""Flagship 1 Stage-2 (MUAT-8B) 3B-8B Harness, Streaming, VRAM, & Eval Prep.

Provides deterministic, fail-closed Stage-2 preparation primitives strictly
orthogonal to Stage-1 modules:
  1. 3B-8B Full-Weight Checkpoint Census Schema, Union-Find Lineage Graph,
     LOFO Fold Assignment, & Zero Cross-Fold Leakage Proof.
  2. Multi-Shard `model.safetensors.index.json` Converted-Trunk Scratch
     Streamer (`ShardedConvertedTrunkScratchScope`), FP64 Balanced SVD
     Streaming, & 4-Arm Merge Streaming (`Task Arithmetic`, `TIES`,
     `DARE-TIES`, `Naive Factor Avg`).
  3. Deterministic `A100-80GB` & `H100` VRAM, Microbatch, & Budget Planner
     (`compute_stage2_8b_vram_and_throughput_plan`).
  4. Per-Channel Symmetric INT8 Subject Loading, Unmerged INT8+BF16 Adapter
     vs Fixed-Scale Merged Baseline, 8B Matrix Descriptor Readiness, &
     Standalone Sharded BF16 Export + Reload Parity Verification.
  5. Locked 8B Open 4-Pillar AA-Mirror Intelligence Eval Harness (640 items),
     4-Role Probe Firewall, `Stage2EvalSplitAccessGuard`, Exact Per-Cap
     Bucketed Generation, Pre-Judge Cross-Shard Bijection + Mandatory
     Paired-Reference Validator, Hard AST Zero-GPU/Zero-Upload Gate, &
     <1s Red-Team Falsifiers (`F1..F8`).
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import shutil
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors_file

PHASE1A_CENSUS_REF_SHA256 = (
    "c4726c2b56df1bb4b0350a17f89b4b7568795de3e35ff0f60bcf88cb91cd92b4"
)
STAGE2_MIN_UNIQUE_PARAMS = 2_000_000_001
STAGE2_MAX_UNIQUE_PARAMS = 9_000_000_000
STAGE2_MIN_FULL_WEIGHT_SUBJECTS = 45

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

# Hyper-TANGENT 8B Matrix Descriptor Upper Envelopes (0 saturation/clipping)
STAGE2_DESCRIPTOR_MAX_D_MODEL = 4096
STAGE2_DESCRIPTOR_MAX_D_FF = 23040
STAGE2_DESCRIPTOR_MAX_LAYERS = 64

# Hard VRAM & Logit Microbatch Ceilings for 80 GiB A100-80GB / H100
STAGE2_GPU_TOTAL_VRAM_GIB = 80.0
STAGE2_PEAK_VRAM_CEILING_GIB = 48.0
STAGE2_MIN_VRAM_HEADROOM_GIB = 30.0
STAGE2_LOGIT_SLAB_CEILING_GIB = 2.40
STAGE2_FP64_MAX_SINGLE_MATRIX_MIB = 592.0  # 18944 * 4096 * 8 / 1024^2

# Modal Cloud Reference Hourly Rates (USD/hr)
A100_80GB_GPU_USD_PER_HR = 2.50
H100_80GB_GPU_USD_PER_HR = 3.95
GPU_HOST_CPU_RAM_OVERHEAD_USD_PER_HR = 0.25
CPU_JUDGE_4CPU_USD_PER_HR = 0.40


class SealedEvalAccessViolationError(RuntimeError):
    """Raised fail-closed on unauthorized pre-freeze or repeated sealed access."""


class Stage2ContractViolationError(ValueError):
    """Raised fail-closed on Stage-2 schema, bijection, VRAM, or AST breaches."""


@dataclass(frozen=True)
class Stage2ArchSpec:
    """Exact architectural geometry of a flagship 7B-8B causal LM."""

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

    @property
    def head_dim(self) -> int:
        """Exact per-head dimension."""
        return self.hidden_size // self.num_attention_heads

    @property
    def trunk_projection_count(self) -> int:
        """Exact count of canonical 2D linear trunk projections (7 * L)."""
        return self.num_hidden_layers * len(CANONICAL_TRUNK_PROJECTIONS)

    @property
    def native_qk_norm_count(self) -> int:
        """Count of native q_norm + k_norm RMSNorm modules (2 * L if enabled)."""
        return (2 * self.num_hidden_layers) if self.has_native_qk_norm else 0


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
    ),
)

# Curated candidate roster spanning 7 macro families (ungated verified live via HF API)
CURATED_STAGE2_3B_8B_CANDIDATES: tuple[dict[str, str], ...] = (
    # 1. Qwen3 4B & 8B crown family (native q_norm/k_norm)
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
    # 4. OLMo-2-7B full post-training trajectory (native q_norm/k_norm)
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
# 1. Union-Find Lineage Components & Zero Cross-Fold Leakage Proof
# ---------------------------------------------------------------------------


class UnionFind:
    """Path-compressed Union-Find structure for lineage component clustering."""

    def __init__(self, items: Sequence[str]) -> None:
        self._parent: dict[str, str] = {item: item for item in items}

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
    if mtype == "qwen3" or "qwen3" in low:
        return "qwen3"
    if mtype == "qwen2" or "qwen2" in low or "r1-distill-qwen" in low:
        return "qwen2_5"
    if mtype == "olmo2" or "olmo-2" in low or "olmo2" in low:
        return "olmo2"
    if mtype == "mistral" or "mistral" in low or "zephyr" in low or "starling" in low:
        return "mistral"
    if "falcon3" in low:
        return "falcon3"
    if "deepseek-coder" in low or "magicoder" in low:
        return "deepseek_coder"
    if mtype == "llama" or "llama-3" in low or "llama3" in low or "hermes-3" in low:
        return "llama3_8b"
    return f"other_{mtype or 'unknown'}"


def build_stage2_lineage_components_and_lofo_folds(
    models: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build Union-Find lineage components and Leave-One-Family-Out folds.

    Links every model to:
      1. Its declared `lineage_root`,
      2. Any explicit HuggingFace `base_model_ancestors` extracted from Hub tags,
      3. Its architecture/family anchor so entire ancestor trees never split.
    Assigns each connected component to a single LOFO fold and verifies zero
    cross-fold lineage edges.
    """
    repo_ids = sorted({str(m["repo_id"]) for m in models})
    if len(repo_ids) != len(models):
        raise Stage2ContractViolationError(
            "Duplicate repo_id entries detected in Stage-2 model roster."
        )

    uf = UnionFind(repo_ids)
    edges: list[tuple[str, str, str]] = []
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
        if fam not in anchor_by_family:
            anchor_by_family[fam] = rid
        else:
            uf.union(anchor_by_family[fam], rid)
            edges.append((anchor_by_family[fam], rid, f"family_tree:{fam}"))

        root_ref = str(rec.get("lineage_root") or "").strip()
        if root_ref and root_ref != rid and root_ref in family_by_repo:
            uf.union(root_ref, rid)
            edges.append((root_ref, rid, "declared_lineage_root"))

        for anc in rec.get("base_model_ancestors", []) or []:
            anc_s = str(anc).strip()
            if anc_s and anc_s != rid and anc_s in set(repo_ids):
                uf.union(anc_s, rid)
                edges.append((anc_s, rid, "hf_base_model_tag"))

    # Second pass for declared lineage_root after all repos registered
    repo_set = set(repo_ids)
    for rec in sorted(models, key=lambda x: str(x["repo_id"])):
        rid = str(rec["repo_id"])
        root_ref = str(rec.get("lineage_root") or "").strip()
        if root_ref and root_ref != rid and root_ref in repo_set:
            uf.union(root_ref, rid)
            edge_key = (root_ref, rid, "declared_lineage_root")
            if edge_key not in edges:
                edges.append(edge_key)

    comp_members: dict[str, list[str]] = {}
    for rid in repo_ids:
        comp_root = uf.find(rid)
        comp_members.setdefault(comp_root, []).append(rid)

    sorted_roots = sorted(comp_members.keys())
    component_id_map: dict[str, str] = {}
    fold_assignments: dict[str, str] = {}
    components_summary: list[dict[str, Any]] = []

    for idx, comp_root in enumerate(sorted_roots):
        members = sorted(comp_members[comp_root])
        fams = sorted({family_by_repo[m] for m in members})
        fold_name = f"lofo_fold_{idx:02d}_{'_'.join(fams)}"
        comp_id = f"comp_{idx:02d}_{'_'.join(fams)}"
        for m in members:
            component_id_map[m] = comp_id
            fold_assignments[m] = fold_name
        components_summary.append(
            {
                "component_id": comp_id,
                "lofo_fold": fold_name,
                "family_groups": fams,
                "member_count": len(members),
                "members": members,
            }
        )

    leakage_audit = verify_zero_cross_fold_lineage_edges(
        repo_ids=repo_ids,
        lineage_edges=edges,
        fold_assignments=fold_assignments,
        component_assignments=component_id_map,
    )

    return {
        "component_assignments": component_id_map,
        "components": components_summary,
        "fold_assignments": fold_assignments,
        "leakage_audit": leakage_audit,
        "lineage_edges": [
            {"parent": p, "child": c, "reason": r} for p, c, r in sorted(set(edges))
        ],
        "num_components": len(components_summary),
        "num_lofo_folds": len({fold_assignments[r] for r in repo_ids}),
        "total_models": len(repo_ids),
    }


def verify_zero_cross_fold_lineage_edges(
    repo_ids: Sequence[str],
    lineage_edges: Sequence[tuple[str, str, str]],
    fold_assignments: Mapping[str, str],
    component_assignments: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Fail-closed verifier proving zero cross-fold lineage leakage."""
    missing = [r for r in repo_ids if r not in fold_assignments]
    if missing:
        raise Stage2ContractViolationError(
            f"Models missing LOFO fold assignment: {missing[:5]}"
        )

    cross_fold_edges: list[dict[str, str]] = []
    for parent, child, reason in lineage_edges:
        if parent not in fold_assignments or child not in fold_assignments:
            continue
        if fold_assignments[parent] != fold_assignments[child]:
            cross_fold_edges.append(
                {
                    "parent": parent,
                    "parent_fold": fold_assignments[parent],
                    "child": child,
                    "child_fold": fold_assignments[child],
                    "reason": reason,
                }
            )

    split_components: dict[str, list[str]] = {}
    if component_assignments is not None:
        comp_folds: dict[str, set[str]] = {}
        for r in repo_ids:
            cid = component_assignments[r]
            comp_folds.setdefault(cid, set()).add(fold_assignments[r])
        split_components = {
            cid: sorted(fset) for cid, fset in comp_folds.items() if len(fset) > 1
        }

    if cross_fold_edges or split_components:
        raise Stage2ContractViolationError(
            f"Cross-fold lineage leakage detected: "
            f"{len(cross_fold_edges)} cross-fold edges, "
            f"{len(split_components)} split components."
        )

    return {
        "checked_edge_count": len(lineage_edges),
        "checked_model_count": len(repo_ids),
        "cross_fold_edge_count": 0,
        "split_component_count": 0,
        "zero_cross_fold_leakage_verified": True,
    }


# ---------------------------------------------------------------------------
# 2. Multi-Shard Converted-Trunk Streamer, FP64 Balanced SVD, & 4-Arm Merges
# ---------------------------------------------------------------------------


def expected_canonical_trunk_keys(num_hidden_layers: int) -> list[str]:
    """Return ordered canonical 2D linear trunk weight keys for `L` layers."""
    keys: list[str] = []
    for layer_idx in range(num_hidden_layers):
        for proj in CANONICAL_TRUNK_PROJECTIONS:
            keys.append(f"model.layers.{layer_idx}.{proj}.weight")
    return keys


class ShardedConvertedTrunkScratchScope:
    """Post-`from_pretrained` multi-shard converted-trunk scratch streamer.

    Enforces:
      - Zero raw-key fallback: extracts canonical 2D trunk projections directly
        from an instantiated model `state_dict` and verifies exact 1-to-1
        bijection (`7 * L` projections, e.g., `196`, `224`, `252`).
      - Multi-shard `model-00001-of-0000N.safetensors` +
        `model.safetensors.index.json` layout matching 7B-8B checkpoints.
      - Single-matrix streaming via `safetensors.safe_open` (`<= 1` specialist
        CPU copy active at a time).
      - Guaranteed `finally:` / `__exit__` cleanup of all shard files and
        `model.safetensors.index.json`, even when an exception is raised.
    """

    _active_specialist_scopes: int = 0

    def __init__(
        self,
        model: nn.Module,
        scratch_dir: Path,
        *,
        num_hidden_layers: int,
        max_shard_bytes: int = 4 * 1024**3,
        max_active_scopes: int = 2,
        scope_label: str = "subject",
    ) -> None:
        self._model: nn.Module | None = model
        self.scratch_dir = Path(scratch_dir)
        self.num_hidden_layers = num_hidden_layers
        self.max_shard_bytes = max_shard_bytes
        self.max_active_scopes = max_active_scopes
        self.scope_label = scope_label
        self.index_path = self.scratch_dir / "model.safetensors.index.json"
        self.shard_paths: list[Path] = []
        self.weight_map: dict[str, str] = {}
        self.shapes_map: dict[str, tuple[int, int]] = {}
        self.total_trunk_bytes: int = 0
        self._entered = False

    def __enter__(self) -> ShardedConvertedTrunkScratchScope:
        if self._model is None:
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
            self._write_converted_sharded_trunk(self._model)
            # Release reference to full in-memory model once sharded to scratch
            self._model = None
        except Exception:
            self.cleanup()
            raise
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: Any,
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

    def _write_converted_sharded_trunk(self, model: nn.Module) -> None:
        sd = model.state_dict()
        expected_keys = expected_canonical_trunk_keys(self.num_hidden_layers)
        missing = [k for k in expected_keys if k not in sd]
        if missing:
            raise Stage2ContractViolationError(
                f"Converted model missing {len(missing)} canonical trunk keys "
                f"(0 raw-key fallback allowed): first={missing[0]}"
            )

        shards: list[dict[str, torch.Tensor]] = []
        cur_shard: dict[str, torch.Tensor] = {}
        cur_bytes = 0
        total_bytes = 0

        for key in expected_keys:
            tensor = sd[key].detach().to(device="cpu").contiguous()
            if tensor.ndim != 2:
                raise Stage2ContractViolationError(
                    f"Canonical trunk key '{key}' must be 2D, "
                    f"got shape {tuple(tensor.shape)}"
                )
            t_bytes = tensor.numel() * tensor.element_size()
            if cur_shard and cur_bytes + t_bytes > self.max_shard_bytes:
                shards.append(cur_shard)
                cur_shard = {}
                cur_bytes = 0
            cur_shard[key] = tensor
            cur_bytes += t_bytes
            total_bytes += t_bytes
            self.shapes_map[key] = (tensor.shape[0], tensor.shape[1])

        if cur_shard:
            shards.append(cur_shard)

        n_shards = len(shards)
        weight_map: dict[str, str] = {}
        shard_paths: list[Path] = []
        for idx, shard_tensors in enumerate(shards, start=1):
            fname = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
            fpath = self.scratch_dir / fname
            save_safetensors_file(shard_tensors, str(fpath))
            shard_paths.append(fpath)
            for key in shard_tensors:
                if key in weight_map:
                    raise Stage2ContractViolationError(
                        f"Duplicate key '{key}' across shards!"
                    )
                weight_map[key] = fname

        index_doc = {
            "metadata": {
                "canonical_trunk_count": len(expected_keys),
                "num_hidden_layers": self.num_hidden_layers,
                "scope_label": self.scope_label,
                "total_size": total_bytes,
            },
            "weight_map": weight_map,
        }
        self.index_path.write_text(
            json.dumps(index_doc, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        self.weight_map = weight_map
        self.shard_paths = shard_paths
        self.total_trunk_bytes = total_bytes

    def validate_weight_map(
        self,
        expected_shapes: Mapping[str, tuple[int, int]] | None = None,
    ) -> dict[str, Any]:
        """Fail-closed bijection & shape check on `model.safetensors.index.json`."""
        if not self.index_path.exists():
            raise Stage2ContractViolationError(
                f"Missing sharded index file: {self.index_path}"
            )
        doc = json.loads(self.index_path.read_text(encoding="utf-8"))
        wmap = doc.get("weight_map", {})
        expected_keys = expected_canonical_trunk_keys(self.num_hidden_layers)
        expected_set = set(expected_keys)
        actual_set = set(wmap.keys())
        missing = sorted(expected_set - actual_set)
        extra = sorted(actual_set - expected_set)
        if missing or extra:
            raise Stage2ContractViolationError(
                f"Sharded trunk weight_map bijection breach: "
                f"missing={len(missing)}, extra={len(extra)}"
            )

        # Verify every shard file exists and has no duplicate keys across shards
        seen_in_shards: set[str] = set()
        shard_files = sorted(set(wmap.values()))
        actual_shapes: dict[str, tuple[int, int]] = {}
        for sf in shard_files:
            spath = self.scratch_dir / sf
            if not spath.exists():
                raise Stage2ContractViolationError(f"Missing shard file: {spath}")
            with safe_open(str(spath), framework="pt", device="cpu") as fh:
                for k in fh.keys():  # noqa: SIM118
                    if k in seen_in_shards:
                        raise Stage2ContractViolationError(
                            f"Duplicate tensor key '{k}' across shard files!"
                        )
                    seen_in_shards.add(k)
                    slc = fh.get_slice(k)
                    shape = tuple(int(d) for d in slc.get_shape())
                    if len(shape) != 2:
                        raise Stage2ContractViolationError(
                            f"Non-2D tensor '{k}' with shape {shape}"
                        )
                    actual_shapes[k] = (shape[0], shape[1])

        if seen_in_shards != expected_set:
            raise Stage2ContractViolationError(
                "Shard file tensor keys do not match canonical weight_map!"
            )

        if expected_shapes is not None:
            for k, exp_shape in expected_shapes.items():
                act_shape = actual_shapes.get(k)
                if act_shape != tuple(exp_shape):
                    raise Stage2ContractViolationError(
                        f"Shape drift on '{k}': expected {exp_shape}, got {act_shape}"
                    )

        return {
            "canonical_trunk_count": len(expected_keys),
            "shard_count": len(shard_files),
            "total_trunk_bytes": self.total_trunk_bytes,
            "verified_1to1_bijection": True,
        }

    def get_tensor(self, canonical_key: str) -> torch.Tensor:
        """Read a single `[d_out, d_in]` tensor from its shard on demand."""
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
) -> dict[str, Any]:
    """Stream 1 `[d_out, d_in]` delta matrix at a time for exact FP64 balanced SVD."""
    base_scope.validate_weight_map()
    specialist_scope.validate_weight_map(expected_shapes=base_scope.shapes_map)

    factors: dict[str, dict[str, torch.Tensor]] = {}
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
        if denom > 1e-12:
            rel_err = float(torch.linalg.norm(delta_fp64 - recon).item()) / denom
            max_rel_recon_err = max(max_rel_recon_err, rel_err)

        factors[key] = {"B_bal": b_bal, "A_bal": a_bal}

    return {
        "factors": factors,
        "matrices_processed": len(factors),
        "max_fp64_matrix_bytes": max_fp64_matrix_bytes,
        "max_rel_recon_err": max_rel_recon_err,
        "rank": rank,
    }


def _ties_merge_deltas(
    deltas: Sequence[torch.Tensor],
    *,
    density: float,
) -> torch.Tensor:
    """Trim, Elect Sign, and Disjoint Mean over a list of FP64 delta matrices."""
    trimmed: list[torch.Tensor] = []
    for d in deltas:
        flat = d.abs().reshape(-1)
        k = max(1, math.ceil(density * flat.numel()))
        if k >= flat.numel():
            trimmed.append(d)
        else:
            thresh = torch.kthvalue(flat, flat.numel() - k + 1).values
            trimmed.append(torch.where(d.abs() >= thresh, d, torch.zeros_like(d)))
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
    for d in deltas:
        mask = (
            torch.rand(d.shape, generator=generator, dtype=torch.float64) < keep_prob
        ).to(torch.float64)
        rescaled.append((d * mask) / keep_prob)
    return _ties_merge_deltas(rescaled, density=ties_density)


def stream_four_arm_merges(
    base_scope: ShardedConvertedTrunkScratchScope,
    specialist_scopes: Sequence[ShardedConvertedTrunkScratchScope],
    *,
    rank: int = 8,
    task_arith_scale: float = 0.5,
    ties_density: float = 0.5,
    dare_drop_rate: float = 0.25,
    seed: int = 20261212,
) -> dict[str, dict[str, torch.Tensor]]:
    """Stream 1 matrix at a time to compute all 4 Stage-2 merge arms.

    Arms:
      1. `task_arithmetic`
      2. `ties`
      3. `dare_ties`
      4. `naive_factor_avg`
    """
    if not specialist_scopes:
        raise Stage2ContractViolationError(
            "At least one specialist scope is required for 4-arm merging."
        )
    base_scope.validate_weight_map()
    for sc in specialist_scopes:
        sc.validate_weight_map(expected_shapes=base_scope.shapes_map)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    merged: dict[str, dict[str, torch.Tensor]] = {
        "task_arithmetic": {},
        "ties": {},
        "dare_ties": {},
        "naive_factor_avg": {},
    }

    for key, w_base in base_scope.stream_trunk_matrices():
        w_base_f64 = w_base.to(torch.float64)
        deltas = [
            sc.get_tensor(key).to(torch.float64) - w_base_f64
            for sc in specialist_scopes
        ]

        # Arm 1: Task Arithmetic
        ta_delta = task_arith_scale * torch.stack(deltas, dim=0).sum(dim=0)
        merged["task_arithmetic"][key] = (w_base_f64 + ta_delta).to(torch.bfloat16)

        # Arm 2: TIES
        ties_delta = _ties_merge_deltas(deltas, density=ties_density)
        merged["ties"][key] = (w_base_f64 + ties_delta).to(torch.bfloat16)

        # Arm 3: DARE-TIES
        dare_delta = _dare_ties_merge_deltas(
            deltas,
            drop_rate=dare_drop_rate,
            ties_density=ties_density,
            generator=gen,
        )
        merged["dare_ties"][key] = (w_base_f64 + dare_delta).to(torch.bfloat16)

        # Arm 4: Naive Factor Avg ((mean B_bal) @ (mean A_bal))
        b_list: list[torch.Tensor] = []
        a_list: list[torch.Tensor] = []
        eff_r = min(rank, w_base_f64.shape[0], w_base_f64.shape[1])
        for d in deltas:
            u_m, s_v, vh_m = torch.linalg.svd(d, full_matrices=False)
            sq = torch.sqrt(s_v[:eff_r].clamp(min=0.0))
            b_list.append(u_m[:, :eff_r] * sq[None, :])
            a_list.append(sq[:, None] * vh_m[:eff_r, :])
        b_avg = torch.stack(b_list, dim=0).mean(dim=0)
        a_avg = torch.stack(a_list, dim=0).mean(dim=0)
        merged["naive_factor_avg"][key] = (w_base_f64 + (b_avg @ a_avg)).to(
            torch.bfloat16
        )

    return merged


# ---------------------------------------------------------------------------
# 3. Deterministic A100-80GB & H100 VRAM, Microbatch, & Budget Planner
# ---------------------------------------------------------------------------


def compute_single_matrix_fp64_mib(d_out: int, d_in: int) -> float:
    """Exact MiB required for a single `[d_out, d_in]` FP64 matrix."""
    return round(float(d_out * d_in * 8) / float(1024**2), 4)


def compute_stage2_8b_vram_and_throughput_plan(
    specs: Sequence[Stage2ArchSpec] = FLAGSHIP_8B_ARCH_SPECS,
    *,
    sensing_micro_batch_size: int = 4,
    sensing_seq_len: int = 512,
    eval_batch_size: int = 16,
    eval_seq_len: int = 1280,
    hyper_tangent_rank: int = 32,
    hyper_tangent_meta_params: int = 180_000_000,
    n_stage2_subjects: int = 48,
    n_lofo_folds: int = 6,
    n_eval_arms: int = 6,
) -> dict[str, Any]:
    """Analytically compute and fail-closed verify A100-80GB / H100 VRAM & budget."""
    gib = float(1024**3)
    mib = float(1024**2)

    if eval_seq_len > 1280:
        raise Stage2ContractViolationError(
            f"eval_seq_len={eval_seq_len} exceeds Stage-2 1280 ceiling!"
        )

    per_model_plans: list[dict[str, Any]] = []
    worst_peak_vram_gib = 0.0
    worst_logit_slab_gib = 0.0
    worst_single_fp64_mib = 0.0

    for sp in specs:
        # 1. Model weights: BF16 vs symmetric per-channel INT8 trunk + BF16 embed/head
        embed_head_params = (
            sp.vocab_size * sp.hidden_size * (1 if sp.tie_word_embeddings else 2)
        )
        trunk_params = max(0, sp.unique_params - embed_head_params)
        bf16_weights_gib = (sp.unique_params * 2) / gib

        # INT8 trunk (1B/param) + FP32 output-channel scales + BF16 embed/lm_head
        scale_count = sp.num_hidden_layers * (
            sp.hidden_size
            + sp.num_key_value_heads * sp.head_dim * 2
            + sp.hidden_size
            + sp.intermediate_size * 2
            + sp.hidden_size
        )
        int8_weights_gib = (
            trunk_params * 1 + scale_count * 4 + embed_head_params * 2
        ) / gib

        # 2. Vocab FP32 logit/CE microbatch slab (student + teacher dual slab for KL)
        single_logit_slab_gib = (
            sensing_micro_batch_size * sensing_seq_len * sp.vocab_size * 4
        ) / gib
        dual_kl_logit_slab_gib = 2.0 * single_logit_slab_gib

        if dual_kl_logit_slab_gib > STAGE2_LOGIT_SLAB_CEILING_GIB + 1e-9:
            raise Stage2ContractViolationError(
                f"{sp.name}: dual FP32 KL logit slab {dual_kl_logit_slab_gib:.4f} GiB "
                f"exceeds {STAGE2_LOGIT_SLAB_CEILING_GIB:.2f} GiB ceiling "
                f"(micro_batch_size={sensing_micro_batch_size}, "
                f"seq_len={sensing_seq_len}, vocab={sp.vocab_size})!"
            )

        # 3. Eval KV-cache + Flash/SDPA activation footprint (batch_size=16, seq<=1280)
        kv_cache_eval_gib = (
            2
            * sp.num_hidden_layers
            * eval_batch_size
            * eval_seq_len
            * sp.num_key_value_heads
            * sp.head_dim
            * 2
        ) / gib
        # FlashAttention-2 / SDPA O(S) activation footprint + residual/MLP staging
        sdpa_eval_act_gib = (
            eval_batch_size
            * eval_seq_len
            * (4 * sp.hidden_size + 2 * sp.intermediate_size)
            * 2
        ) / gib
        # Single-layer peak sensing activations with gradient checkpointing
        sensing_act_gib = (
            sensing_micro_batch_size
            * sensing_seq_len
            * (6 * sp.hidden_size + 3 * sp.intermediate_size)
            * 2
        ) / gib
        # Active BF16 low-rank (B_bal, A_bal) adapter + grad across 7*L projections
        adapter_params = sp.num_hidden_layers * hyper_tangent_rank * (
            4 * (sp.hidden_size + sp.hidden_size)
            + 3 * (sp.hidden_size + sp.intermediate_size)
        )
        adapter_bf16_plus_grad_gib = (adapter_params * 4) / gib
        # Hyper-TANGENT meta-network (FP32 master + BF16 + AdamW m,v = 16 B/param)
        hyper_meta_state_gib = (hyper_tangent_meta_params * 16) / gib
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
        if model_peak_gib > STAGE2_PEAK_VRAM_CEILING_GIB + 1e-9:
            raise Stage2ContractViolationError(
                f"{sp.name}: peak VRAM {model_peak_gib:.3f} GiB exceeds "
                f"{STAGE2_PEAK_VRAM_CEILING_GIB:.1f} GiB ceiling!"
            )
        if headroom_gib < STAGE2_MIN_VRAM_HEADROOM_GIB - 1e-9:
            raise Stage2ContractViolationError(
                f"{sp.name}: VRAM headroom {headroom_gib:.3f} GiB < "
                f"{STAGE2_MIN_VRAM_HEADROOM_GIB:.1f} GiB minimum!"
            )

        # Max single-matrix FP64 SVD buffer on this model
        max_mat_fp64_mib = (sp.intermediate_size * sp.hidden_size * 8) / mib
        worst_peak_vram_gib = max(worst_peak_vram_gib, model_peak_gib)
        worst_logit_slab_gib = max(worst_logit_slab_gib, dual_kl_logit_slab_gib)
        worst_single_fp64_mib = max(worst_single_fp64_mib, max_mat_fp64_mib)

        per_model_plans.append(
            {
                "name": sp.name,
                "repo_id": sp.repo_id,
                "model_type": sp.model_type,
                "unique_params": sp.unique_params,
                "num_hidden_layers": sp.num_hidden_layers,
                "hidden_size": sp.hidden_size,
                "intermediate_size": sp.intermediate_size,
                "vocab_size": sp.vocab_size,
                "trunk_projection_count": sp.trunk_projection_count,
                "native_qk_norm_count": sp.native_qk_norm_count,
                "bf16_weights_gib": round(bf16_weights_gib, 4),
                "bf16_weights_gb_decimal": round((sp.unique_params * 2) / 1e9, 4),
                "int8_weights_gib": round(int8_weights_gib, 4),
                "single_fp32_logit_slab_gib": round(single_logit_slab_gib, 4),
                "dual_kl_fp32_logit_slab_gib": round(dual_kl_logit_slab_gib, 4),
                "eval_kv_cache_gib": round(kv_cache_eval_gib, 4),
                "eval_sdpa_activations_gib": round(sdpa_eval_act_gib, 4),
                "peak_sensing_vram_gib": round(peak_sensing_vram_gib, 4),
                "peak_int8_kl_train_vram_gib": round(peak_int8_kl_train_vram_gib, 4),
                "peak_eval_vram_gib": round(peak_eval_vram_gib, 4),
                "worst_case_peak_vram_gib": round(model_peak_gib, 4),
                "headroom_on_80gib_gib": round(headroom_gib, 4),
                "max_single_matrix_fp64_mib": round(max_mat_fp64_mib, 4),
            }
        )

    # Upper-bound 18944 x 4096 FP64 envelope verification (exact 592.0 MiB)
    envelope_fp64_mib = compute_single_matrix_fp64_mib(18944, 4096)
    if abs(envelope_fp64_mib - STAGE2_FP64_MAX_SINGLE_MATRIX_MIB) > 1e-6:
        raise Stage2ContractViolationError(
            f"FP64 envelope mismatch: {envelope_fp64_mib} != "
            f"{STAGE2_FP64_MAX_SINGLE_MATRIX_MIB}"
        )

    # Itemized A100-80GB vs H100 Stage-2 shard schedule & projected USD budget proposal
    # Shards & conservative wall-clock hours per wave
    a100_rate = A100_80GB_GPU_USD_PER_HR + GPU_HOST_CPU_RAM_OVERHEAD_USD_PER_HR
    h100_rate = H100_80GB_GPU_USD_PER_HR + GPU_HOST_CPU_RAM_OVERHEAD_USD_PER_HR
    h100_speedup = 1.65  # conservative BF16/FP8 TensorCore + HBM3 throughput factor

    w1_shards = 6
    w1_a100_hrs = round(n_stage2_subjects * 0.085, 3)  # ~5.1 min/model sensing+SVD
    w1_h100_hrs = round(w1_a100_hrs / h100_speedup, 3)

    w2_shards = n_lofo_folds
    w2_a100_hrs = round(n_lofo_folds * 0.55, 3)  # ~33 min/fold INT8-grid KL fit
    w2_h100_hrs = round(w2_a100_hrs / h100_speedup, 3)

    w3_shards = n_eval_arms
    w3_a100_hrs = round(n_eval_arms * 0.42, 3)  # ~25 min/arm for 640-item gen b=16
    w3_h100_hrs = round(w3_a100_hrs / h100_speedup, 3)

    w4_cpu_shards = 2
    w4_cpu_hrs = 0.50  # deterministic CPU sandboxed code/math/IFEval judge + export

    schedule_waves = [
        {
            "wave_id": "stage2_wave1_sensing_and_svd",
            "description": (
                f"Sharded 3B-8B P_enc sensing + FP64 balanced SVD "
                f"({n_stage2_subjects} checkpoints)"
            ),
            "n_shards": w1_shards,
            "a100_80gb_gpu_hours": w1_a100_hrs,
            "a100_80gb_projected_usd": round(w1_a100_hrs * a100_rate, 4),
            "h100_80gb_gpu_hours": w1_h100_hrs,
            "h100_80gb_projected_usd": round(w1_h100_hrs * h100_rate, 4),
        },
        {
            "wave_id": "stage2_wave2_hyper_tangent_int8_kl",
            "description": (
                f"Hyper-TANGENT 8B INT8-grid KL training "
                f"across {n_lofo_folds} LOFO folds"
            ),
            "n_shards": w2_shards,
            "a100_80gb_gpu_hours": w2_a100_hrs,
            "a100_80gb_projected_usd": round(w2_a100_hrs * a100_rate, 4),
            "h100_80gb_gpu_hours": w2_h100_hrs,
            "h100_80gb_projected_usd": round(w2_h100_hrs * h100_rate, 4),
        },
        {
            "wave_id": "stage2_wave3_aa_mirror_640_eval_gen",
            "description": (
                f"Sealed 640-item 4-Pillar AA-Mirror eval generation "
                f"({n_eval_arms} arms, batch_size={eval_batch_size})"
            ),
            "n_shards": w3_shards,
            "a100_80gb_gpu_hours": w3_a100_hrs,
            "a100_80gb_projected_usd": round(w3_a100_hrs * a100_rate, 4),
            "h100_80gb_gpu_hours": w3_h100_hrs,
            "h100_80gb_projected_usd": round(w3_h100_hrs * h100_rate, 4),
        },
        {
            "wave_id": "stage2_wave4_cpu_judge_and_sharded_export",
            "description": (
                "CPU-only Code/Math/IFEval deterministic judge + standalone BF16 export"
            ),
            "n_shards": w4_cpu_shards,
            "a100_80gb_gpu_hours": 0.0,
            "a100_80gb_projected_usd": round(w4_cpu_hrs * CPU_JUDGE_4CPU_USD_PER_HR, 4),
            "h100_80gb_gpu_hours": 0.0,
            "h100_80gb_projected_usd": round(w4_cpu_hrs * CPU_JUDGE_4CPU_USD_PER_HR, 4),
        },
    ]

    total_a100_usd = round(sum(w["a100_80gb_projected_usd"] for w in schedule_waves), 2)
    total_h100_usd = round(sum(w["h100_80gb_projected_usd"] for w in schedule_waves), 2)
    contingency_factor = 1.25

    return {
        "approval_gate_status": "HELD_PENDING_STAGE1B_AND_MAX_BUDGET_APPROVAL",
        "budget_proposal_for_max_gate": {
            "a100_80gb_all_in_rate_usd_per_hr": a100_rate,
            "a100_80gb_gpu_rate_usd_per_hr": A100_80GB_GPU_USD_PER_HR,
            "a100_80gb_projected_total_usd": total_a100_usd,
            "a100_80gb_with_25pct_contingency_usd": round(
                total_a100_usd * contingency_factor, 2
            ),
            "cpu_judge_rate_usd_per_hr": CPU_JUDGE_4CPU_USD_PER_HR,
            "gpu_host_cpu_ram_overhead_usd_per_hr": (
                GPU_HOST_CPU_RAM_OVERHEAD_USD_PER_HR
            ),
            "h100_80gb_all_in_rate_usd_per_hr": h100_rate,
            "h100_80gb_gpu_rate_usd_per_hr": H100_80GB_GPU_USD_PER_HR,
            "h100_80gb_projected_total_usd": total_h100_usd,
            "h100_80gb_with_25pct_contingency_usd": round(
                total_h100_usd * contingency_factor, 2
            ),
            "recommended_tier": (
                "A100-80GB" if total_a100_usd <= total_h100_usd else "H100-80GB"
            ),
            "waves": schedule_waves,
        },
        "config": {
            "eval_batch_size": eval_batch_size,
            "eval_seq_len": eval_seq_len,
            "hyper_tangent_meta_params": hyper_tangent_meta_params,
            "hyper_tangent_rank": hyper_tangent_rank,
            "sensing_micro_batch_size": sensing_micro_batch_size,
            "sensing_seq_len": sensing_seq_len,
        },
        "envelope_18944x4096_fp64_mib": envelope_fp64_mib,
        "gpu_total_vram_gib": STAGE2_GPU_TOTAL_VRAM_GIB,
        "logit_slab_ceiling_gib": STAGE2_LOGIT_SLAB_CEILING_GIB,
        "max_single_matrix_fp64_mib_across_specs": round(worst_single_fp64_mib, 4),
        "peak_vram_ceiling_gib": STAGE2_PEAK_VRAM_CEILING_GIB,
        "per_model_plans": per_model_plans,
        "worst_case_headroom_gib": round(
            STAGE2_GPU_TOTAL_VRAM_GIB - worst_peak_vram_gib, 4
        ),
        "worst_case_logit_slab_gib": round(worst_logit_slab_gib, 4),
        "worst_case_peak_vram_gib": round(worst_peak_vram_gib, 4),
    }


# ---------------------------------------------------------------------------
# 4. Per-Channel INT8 Loading, 8B Descriptor Readiness, & Sharded BF16 Export
# ---------------------------------------------------------------------------


def quantize_per_channel_symmetric_int8(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-channel INT8 quantization: `clamp(round(W/s), -127, 127)`."""
    if weight.ndim != 2:
        raise Stage2ContractViolationError(
            f"Expected 2D weight tensor, got shape {tuple(weight.shape)}"
        )
    w_f32 = weight.detach().to(torch.float32)
    scales = w_f32.abs().amax(dim=1).clamp(min=1e-8) / 127.0
    w_q = torch.clamp(torch.round(w_f32 / scales[:, None]), -127, 127).to(torch.int8)
    return w_q, scales


def dequantize_per_channel_symmetric_int8(
    w_q: torch.Tensor,
    scales: torch.Tensor,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize symmetric per-channel INT8 weights to target dtype (default BF16)."""
    return (w_q.to(torch.float32) * scales[:, None]).to(dtype)


def compare_int8_unmerged_adapter_vs_fixed_scale_merged(
    w_base: torch.Tensor,
    b_bal: torch.Tensor,
    a_bal: torch.Tensor,
    x_probe: torch.Tensor,
) -> dict[str, Any]:
    """Compare unmerged INT8 base + BF16 (B_bal, A_bal) vs fixed-scale merged INT8."""
    w_base_f32 = w_base.detach().to(torch.float32)
    b_f32 = b_bal.detach().to(torch.float32)
    a_f32 = a_bal.detach().to(torch.float32)
    x_f32 = x_probe.detach().to(torch.float32)

    delta_f32 = b_f32 @ a_f32
    y_ref = x_f32 @ (w_base_f32 + delta_f32).T

    # Quantize frozen base once
    w_q_base, base_scales = quantize_per_channel_symmetric_int8(w_base_f32)
    w_deq_base_bf16 = dequantize_per_channel_symmetric_int8(
        w_q_base, base_scales, dtype=torch.bfloat16
    )

    # Path A: QLoRA-stable unmerged INT8 base + BF16 low-rank (B_bal, A_bal)
    x_bf16 = x_f32.to(torch.bfloat16)
    b_bf16 = b_f32.to(torch.bfloat16)
    a_bf16 = a_f32.to(torch.bfloat16)
    y_unmerged = (x_bf16 @ w_deq_base_bf16.T + (x_bf16 @ a_bf16.T) @ b_bf16.T).to(
        torch.float32
    )

    # Path B: Fixed-scale merged INT8 baseline (frozen base scales clip/quantize delta)
    w_merged_f32 = w_base_f32 + delta_f32
    w_q_fixed = torch.clamp(
        torch.round(w_merged_f32 / base_scales[:, None]), -127, 127
    ).to(torch.int8)
    w_deq_fixed_bf16 = dequantize_per_channel_symmetric_int8(
        w_q_fixed, base_scales, dtype=torch.bfloat16
    )
    y_fixed_merged = (x_bf16 @ w_deq_fixed_bf16.T).to(torch.float32)

    # Quantize-only base delta check
    ref_norm = float(torch.linalg.norm(y_ref).item())
    unmerged_rel_err = float(torch.linalg.norm(y_ref - y_unmerged).item()) / max(
        ref_norm, 1e-12
    )
    fixed_merged_rel_err = float(
        torch.linalg.norm(y_ref - y_fixed_merged).item()
    ) / max(ref_norm, 1e-12)
    clipped_fraction = float(
        ((w_merged_f32.abs() / base_scales[:, None]) > 127.0).float().mean().item()
    )

    return {
        "clipped_fraction_in_fixed_scale_merge": round(clipped_fraction, 6),
        "fixed_scale_merged_rel_err": round(fixed_merged_rel_err, 6),
        "unmerged_beats_fixed_scale_merged": unmerged_rel_err < fixed_merged_rel_err,
        "unmerged_int8_bf16_adapter_rel_err": round(unmerged_rel_err, 6),
        "w_q_dtype": str(w_q_base.dtype),
        "w_q_max_abs": int(w_q_base.abs().max().item()),
    }


def encode_stage2_8b_matrix_descriptors(
    spec: Stage2ArchSpec,
) -> dict[str, Any]:
    """Encode normalized Hyper-TANGENT matrix descriptors and prove 0 saturation."""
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

    kv_dim = spec.num_key_value_heads * spec.head_dim
    proj_dims: dict[str, tuple[int, int]] = {
        "self_attn.q_proj": (spec.hidden_size, spec.hidden_size),
        "self_attn.k_proj": (kv_dim, spec.hidden_size),
        "self_attn.v_proj": (kv_dim, spec.hidden_size),
        "self_attn.o_proj": (spec.hidden_size, spec.hidden_size),
        "mlp.gate_proj": (spec.intermediate_size, spec.hidden_size),
        "mlp.up_proj": (spec.intermediate_size, spec.hidden_size),
        "mlp.down_proj": (spec.hidden_size, spec.intermediate_size),
    }

    descriptors: list[dict[str, Any]] = []
    saturated_count = 0
    for layer_idx in range(spec.num_hidden_layers):
        layer_frac = float(layer_idx + 1) / float(STAGE2_DESCRIPTOR_MAX_LAYERS)
        for role_idx, proj in enumerate(CANONICAL_TRUNK_PROJECTIONS):
            d_out, d_in = proj_dims[proj]
            max_dim = max(STAGE2_DESCRIPTOR_MAX_D_MODEL, STAGE2_DESCRIPTOR_MAX_D_FF)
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
                    "key": f"model.layers.{layer_idx}.{proj}.weight",
                    "layer_idx": layer_idx,
                    "layer_frac": round(layer_frac, 6),
                    "role_idx": role_idx,
                    "d_out": d_out,
                    "d_in": d_in,
                    "d_out_norm": round(d_out_norm, 6),
                    "d_in_norm": round(d_in_norm, 6),
                    "has_native_qk_norm": spec.has_native_qk_norm,
                }
            )

    if saturated_count > 0:
        raise Stage2ContractViolationError(
            f"{spec.name}: {saturated_count} descriptors saturated/clipped!"
        )

    return {
        "descriptor_count": len(descriptors),
        "expected_trunk_count": spec.trunk_projection_count,
        "has_native_qk_norm": spec.has_native_qk_norm,
        "max_d_in_norm": max(d["d_in_norm"] for d in descriptors),
        "max_d_out_norm": max(d["d_out_norm"] for d in descriptors),
        "max_layer_frac": max(d["layer_frac"] for d in descriptors),
        "model_name": spec.name,
        "saturated_count": 0,
        "zero_saturation_verified": True,
    }


def compute_chunked_file_sha256(
    path: Path,
    *,
    chunk_bytes: int = 64 * 1024 * 1024,
) -> str:
    """Compute streaming SHA-256 digest in `chunk_bytes` (default 64 MiB) chunks."""
    if chunk_bytes <= 0:
        raise Stage2ContractViolationError("chunk_bytes must be positive.")
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while buf := fh.read(chunk_bytes):
            h.update(buf)
    return h.hexdigest()


def export_and_verify_standalone_sharded_bf16_checkpoint(
    model: nn.Module,
    export_dir: Path,
    *,
    max_shard_size: str = "4GB",
    chunk_bytes: int = 64 * 1024 * 1024,
    test_input_ids: torch.Tensor | None = None,
    require_multi_shard: bool = True,
) -> dict[str, Any]:
    """Export standalone BF16 sharded safetensors, hash in 64 MiB chunks, & reload."""
    from transformers import AutoModelForCausalLM

    export_dir.mkdir(parents=True, exist_ok=True)
    model_bf16 = model.eval()
    for param in model_bf16.parameters():
        param.data = param.data.to(dtype=torch.bfloat16)
    for mod in model_bf16.modules():
        for bname, buf in list(mod._buffers.items()):
            if buf is not None and bname != "inv_freq" and buf.is_floating_point():
                mod._buffers[bname] = buf.to(dtype=torch.bfloat16)
    model_bf16.save_pretrained(
        export_dir,
        safe_serialization=True,
        max_shard_size=max_shard_size,
    )

    shard_files = sorted(export_dir.glob("*.safetensors"))
    index_file = export_dir / "model.safetensors.index.json"
    if not shard_files:
        raise Stage2ContractViolationError("Export produced 0 safetensors files!")
    if require_multi_shard and (len(shard_files) < 2 or not index_file.exists()):
        raise Stage2ContractViolationError(
            f"Expected multi-shard export with model.safetensors.index.json, "
            f"got {len(shard_files)} shard(s) and index_exists={index_file.exists()}."
        )

    file_hashes: dict[str, str] = {}
    for fpath in sorted(export_dir.iterdir()):
        if fpath.is_file():
            file_hashes[fpath.name] = compute_chunked_file_sha256(
                fpath, chunk_bytes=chunk_bytes
            )

    try:
        reloaded = AutoModelForCausalLM.from_pretrained(
            export_dir,
            dtype=torch.bfloat16,
            trust_remote_code=False,
        ).eval()
    except TypeError:
        reloaded = AutoModelForCausalLM.from_pretrained(
            export_dir,
            torch_dtype=torch.bfloat16,
            trust_remote_code=False,
        ).eval()

    src_sd = model_bf16.state_dict()
    rel_sd = reloaded.state_dict()
    if set(src_sd.keys()) != set(rel_sd.keys()):
        raise Stage2ContractViolationError(
            "Reloaded checkpoint state_dict keys differ from exported model!"
        )
    max_weight_diff = 0.0
    for k, src_t in src_sd.items():
        diff = float(
            (src_t.to(torch.float32) - rel_sd[k].to(torch.float32))
            .abs()
            .max()
            .item()
        )
        max_weight_diff = max(max_weight_diff, diff)

    max_logit_diff = 0.0
    if test_input_ids is not None:
        with torch.no_grad():
            src_logits = model_bf16(input_ids=test_input_ids).logits.to(torch.float32)
            rel_logits = reloaded(input_ids=test_input_ids).logits.to(torch.float32)
            max_logit_diff = float((src_logits - rel_logits).abs().max().item())

    if max_weight_diff > 0.0 or max_logit_diff > 1e-5:
        raise Stage2ContractViolationError(
            f"Sharded BF16 reload parity failed: "
            f"max_weight_diff={max_weight_diff}, max_logit_diff={max_logit_diff}"
        )

    return {
        "chunk_bytes": chunk_bytes,
        "file_sha256s": file_hashes,
        "has_sharded_index": index_file.exists(),
        "max_logit_abs_diff": max_logit_diff,
        "max_weight_abs_diff": max_weight_diff,
        "reload_parity_verified": True,
        "shard_count": len(shard_files),
    }


# ---------------------------------------------------------------------------
# 5. Locked 8B Open 4-Pillar AA-Mirror Eval Harness + Firewall + AST Gate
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
    # Pillar 1: Coding (25%)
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
    # Pillar 2: Science & Math Reasoning (25%)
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
    # Pillar 3: General Knowledge (25%)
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
    # Pillar 4: Knowledge Work & IF (25%)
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


def build_stage2_aa_mirror_eval_bank_skeleton() -> list[dict[str, Any]]:
    """Build deterministic 640-item AA-Mirror bank skeleton for harness verification."""
    rows: list[dict[str, Any]] = []
    for bench in STAGE2_AA_MIRROR_BENCHMARKS:
        for idx in range(bench.n_items):
            rows.append(
                {
                    "benchmark_id": bench.benchmark_id,
                    "hf_dataset_id": bench.hf_dataset_id,
                    "item_id": f"{bench.benchmark_id}::{idx:03d}",
                    "max_new_tokens": bench.max_new_tokens,
                    "pillar": bench.pillar,
                    "prompt": f"[{bench.benchmark_id} #{idx:03d}] Solve item {idx}.",
                    "role": "D_eval_sealed",
                }
            )
    return rows


def compute_eval_bank_sha256(rows: Sequence[Mapping[str, Any]]) -> str:
    """Compute deterministic canonical SHA-256 over the 640-item eval bank."""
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


def verify_four_role_probe_firewall(
    role_banks: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Fail-closed verifier proving zero ID and zero text overlap across 4 roles."""
    missing_roles = [r for r in STAGE2_FOUR_ROLES if r not in role_banks]
    if missing_roles:
        raise Stage2ContractViolationError(
            f"Missing required firewall roles: {missing_roles}"
        )

    id_sets: dict[str, set[str]] = {}
    text_hash_sets: dict[str, set[str]] = {}
    for role in STAGE2_FOUR_ROLES:
        ids: set[str] = set()
        thashes: set[str] = set()
        for row in role_banks[role]:
            iid = str(row["item_id"])
            norm_txt = " ".join(str(row["prompt"]).strip().lower().split())
            thash = hashlib.sha256(norm_txt.encode("utf-8")).hexdigest()
            ids.add(iid)
            thashes.add(thash)
        id_sets[role] = ids
        text_hash_sets[role] = thashes

    overlaps: list[dict[str, Any]] = []
    for i, r1 in enumerate(STAGE2_FOUR_ROLES):
        for r2 in STAGE2_FOUR_ROLES[i + 1 :]:
            id_ov = id_sets[r1] & id_sets[r2]
            txt_ov = text_hash_sets[r1] & text_hash_sets[r2]
            if id_ov or txt_ov:
                overlaps.append(
                    {
                        "pair": [r1, r2],
                        "id_overlap_count": len(id_ov),
                        "text_hash_overlap_count": len(txt_ov),
                    }
                )

    if overlaps:
        raise Stage2ContractViolationError(
            f"4-Role probe firewall contamination detected: {overlaps}"
        )

    return {
        "counts_by_role": {r: len(id_sets[r]) for r in STAGE2_FOUR_ROLES},
        "pairwise_overlap_count": 0,
        "zero_contamination_verified": True,
    }


class Stage2EvalSplitAccessGuard:
    """Enforces 0 pre-freeze accesses and 1 post-freeze read of `D_eval_sealed`."""

    def __init__(self, eval_bank_sha256: str) -> None:
        self.eval_bank_sha256 = eval_bank_sha256
        self.frozen = False
        self.frozen_weights_sha256: str | None = None
        self.pre_freeze_sealed_attempts: int = 0
        self.post_freeze_sealed_reads: int = 0
        self.allowed_pre_freeze_reads: dict[str, int] = {
            "P_enc": 0,
            "D_kl_train": 0,
            "D_kl_val": 0,
        }

    def freeze_stage2_weights(self, weights_sha256: str) -> None:
        """Irreversibly lock Stage-2 model weights before single-shot sealed eval."""
        if not weights_sha256 or len(weights_sha256) < 16:
            raise Stage2ContractViolationError(
                "Valid weights_sha256 required to freeze Stage-2 weights."
            )
        if self.frozen:
            raise SealedEvalAccessViolationError(
                "Stage-2 weights are already frozen; re-freezing is forbidden!"
            )
        self.frozen = True
        self.frozen_weights_sha256 = weights_sha256

    def request_split(self, role: str) -> dict[str, Any]:
        """Authorize or fail-closed reject a split read."""
        if role not in STAGE2_FOUR_ROLES:
            raise Stage2ContractViolationError(f"Unknown split role: '{role}'")
        if role != "D_eval_sealed":
            self.allowed_pre_freeze_reads[role] += 1
            return {"authorized": True, "role": role, "frozen": self.frozen}
        if not self.frozen:
            self.pre_freeze_sealed_attempts += 1
            raise SealedEvalAccessViolationError(
                "Forbidden pre-freeze access to D_eval_sealed!"
            )
        if self.post_freeze_sealed_reads >= 1:
            raise SealedEvalAccessViolationError(
                "D_eval_sealed already consumed once post-freeze (1-shot lock)!"
            )
        self.post_freeze_sealed_reads += 1
        return {
            "authorized": True,
            "eval_bank_sha256": self.eval_bank_sha256,
            "frozen_weights_sha256": self.frozen_weights_sha256,
            "post_freeze_read_index": self.post_freeze_sealed_reads,
            "role": role,
        }


def run_exact_cap_bucketed_generation(
    rows: Sequence[Mapping[str, Any]],
    generate_batch_fn: Callable[[list[Mapping[str, Any]], int], list[dict[str, Any]]],
    *,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Bucket rows by exact `max_new_tokens` cap so 0 rows ever exceed their cap."""
    if batch_size <= 0:
        raise Stage2ContractViolationError("batch_size must be positive.")

    buckets: dict[int, list[Mapping[str, Any]]] = {}
    for row in rows:
        cap = int(row["max_new_tokens"])
        buckets.setdefault(cap, []).append(row)

    outputs: list[dict[str, Any]] = []
    batch_audit: list[dict[str, Any]] = []
    overage_count = 0

    for cap in sorted(buckets.keys()):
        bucket_rows = buckets[cap]
        for start in range(0, len(bucket_rows), batch_size):
            batch = list(bucket_rows[start : start + batch_size])
            batch_caps = {int(r["max_new_tokens"]) for r in batch}
            if batch_caps != {cap}:
                raise Stage2ContractViolationError(
                    f"Mixed max_new_tokens inside bucket batch: {batch_caps}"
                )
            gen_results = generate_batch_fn(batch, cap)
            if len(gen_results) != len(batch):
                raise Stage2ContractViolationError(
                    f"Generator returned {len(gen_results)} rows "
                    f"for batch of {len(batch)}"
                )
            for row, res in zip(batch, gen_results, strict=True):
                n_toks = int(res["generated_tokens"])
                if n_toks > cap:
                    overage_count += 1
                    raise Stage2ContractViolationError(
                        f"Per-row cap overage on {row['item_id']}: {n_toks} > {cap}"
                    )
                outputs.append(
                    {
                        "benchmark_id": str(row["benchmark_id"]),
                        "cap_max_new_tokens": cap,
                        "generated_tokens": n_toks,
                        "item_id": str(row["item_id"]),
                        "output_text": str(res["output_text"]),
                        "pillar": str(row["pillar"]),
                    }
                )
            batch_audit.append(
                {
                    "batch_size": len(batch),
                    "exact_cap": cap,
                    "distinct_caps_in_batch": 1,
                }
            )

    return {
        "batch_count": len(batch_audit),
        "batch_size_configured": batch_size,
        "distinct_cap_buckets": sorted(buckets.keys()),
        "overage_count": overage_count,
        "outputs": outputs,
        "total_rows": len(outputs),
    }


def validate_pre_judge_eval_shards(
    expected_eval_bank: Sequence[Mapping[str, Any]],
    arm_shards: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    required_reference_arms: Sequence[str] = (
        "base_reference",
        "specialist_reference",
        "candidate_arm",
    ),
) -> dict[str, Any]:
    """Fail-closed pre-judge cross-shard pairing, 640-ID bijection, & ref check."""
    expected_bank_sha = compute_eval_bank_sha256(expected_eval_bank)
    expected_ids = {str(r["item_id"]) for r in expected_eval_bank}
    if len(expected_ids) != STAGE2_TOTAL_EVAL_ITEMS:
        raise Stage2ContractViolationError(
            f"Expected {STAGE2_TOTAL_EVAL_ITEMS} unique eval IDs, "
            f"got {len(expected_ids)}"
        )

    missing_refs = [a for a in required_reference_arms if a not in arm_shards]
    if missing_refs:
        raise Stage2ContractViolationError(
            f"Mandatory paired reference arm(s) omitted: {missing_refs}"
        )

    arm_summaries: dict[str, dict[str, Any]] = {}
    for arm_name, shards in arm_shards.items():
        if not shards:
            raise Stage2ContractViolationError(f"Arm '{arm_name}' has 0 shards!")
        seen_ids: list[str] = []
        for s_idx, shard in enumerate(shards):
            s_sha = str(shard.get("eval_bank_sha256", ""))
            if s_sha != expected_bank_sha:
                raise Stage2ContractViolationError(
                    f"Arm '{arm_name}' shard {s_idx} eval_bank_sha256 mismatch: "
                    f"{s_sha} != {expected_bank_sha}"
                )
            for row in shard.get("rows", []):
                seen_ids.append(str(row["item_id"]))

        if len(seen_ids) != len(set(seen_ids)):
            raise Stage2ContractViolationError(
                f"Duplicate item_id detected across shards for arm '{arm_name}'!"
            )
        seen_set = set(seen_ids)
        missing_ids = sorted(expected_ids - seen_set)
        extra_ids = sorted(seen_set - expected_ids)
        if missing_ids or extra_ids:
            raise Stage2ContractViolationError(
                f"640-ID bijection breach for arm '{arm_name}': "
                f"missing={len(missing_ids)}, extra={len(extra_ids)}"
            )
        arm_summaries[arm_name] = {
            "item_count": len(seen_set),
            "shard_count": len(shards),
            "verified_640_bijection": True,
        }

    return {
        "arm_summaries": arm_summaries,
        "eval_bank_sha256": expected_bank_sha,
        "required_reference_arms_present": list(required_reference_arms),
        "total_items_verified": len(expected_ids),
        "zero_silent_reference_omissions": True,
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


def verify_stage2_8b_prep_ast_zero_gpu_and_zero_upload(
    script_path: Path,
    *,
    max_cpu_timeout_sec: int = 360,
    max_cpu_reservation_usd: float = 0.25,
    cpu_rate_usd_per_hr: float = 0.40,
    container_overhead_sec: float = 30.0,
) -> dict[str, Any]:
    """Hard AST security & budget gate enforcing 0 GPU kwargs & 0 HF uploads."""
    src = script_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(script_path))

    app_functions: list[str] = []
    gpu_violations: list[str] = []
    volume_violations: list[str] = []
    upload_violations: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn_name = ""
            if isinstance(node.func, ast.Attribute):
                fn_name = node.func.attr
            elif isinstance(node.func, ast.Name):
                fn_name = node.func.id
            if fn_name in FORBIDDEN_HF_UPLOAD_CALLS:
                upload_violations.append(f"{fn_name}@line:{node.lineno}")
            if "Volume.from_name" in ast.unparse(node.func):
                volume_violations.append(f"Volume.from_name@line:{node.lineno}")

        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if not isinstance(dec, ast.Call):
                    continue
                if "app.function" not in ast.unparse(dec.func):
                    continue
                app_functions.append(node.name)
                for kw in dec.keywords:
                    if kw.arg == "gpu":
                        gpu_violations.append(
                            f"{node.name}:gpu={ast.unparse(kw.value)}"
                        )
                    if kw.arg == "volumes":
                        volume_violations.append(
                            f"{node.name}:volumes={ast.unparse(kw.value)}"
                        )

    if gpu_violations:
        raise Stage2ContractViolationError(
            f"HARD $0 GPU GATE BREACH in {script_path.name}: {gpu_violations}"
        )
    if upload_violations:
        raise Stage2ContractViolationError(
            f"FORBIDDEN HF UPLOAD CALL in {script_path.name}: {upload_violations}"
        )
    if volume_violations:
        raise Stage2ContractViolationError(
            f"FORBIDDEN MODAL VOLUME MOUNT in {script_path.name}: {volume_violations}"
        )
    if not app_functions:
        raise Stage2ContractViolationError(
            f"No @app.function decorators found in {script_path.name}!"
        )

    worst_case_cpu_usd = round(
        (float(max_cpu_timeout_sec) + container_overhead_sec)
        * cpu_rate_usd_per_hr
        / 3600.0,
        6,
    )
    if worst_case_cpu_usd > max_cpu_reservation_usd + 1e-9:
        raise Stage2ContractViolationError(
            f"CPU worst-case reservation ${worst_case_cpu_usd:.6f} > "
            f"${max_cpu_reservation_usd:.2f}"
        )

    return {
        "app_functions_audited": sorted(app_functions),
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


def build_compact_synthetic_causal_lm(
    model_type: str,
    *,
    num_hidden_layers: int,
    hidden_size: int = 32,
    intermediate_size: int = 48,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    vocab_size: int = 128,
    seed: int = 42,
) -> nn.Module:
    """Build a tiny `transformers` Qwen3/Qwen2/Llama model with exact 8B depth."""
    from transformers import (
        LlamaConfig,
        LlamaForCausalLM,
        Qwen2Config,
        Qwen2ForCausalLM,
        Qwen3Config,
        Qwen3ForCausalLM,
    )

    torch.manual_seed(seed)
    mtype = model_type.lower()
    if mtype == "qwen3":
        cfg = Qwen3Config(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=hidden_size // num_attention_heads,
            tie_word_embeddings=False,
        )
        return Qwen3ForCausalLM(cfg)
    if mtype == "qwen2":
        cfg = Qwen2Config(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            tie_word_embeddings=False,
        )
        return Qwen2ForCausalLM(cfg)
    if mtype == "llama":
        cfg = LlamaConfig(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            tie_word_embeddings=False,
        )
        return LlamaForCausalLM(cfg)
    raise Stage2ContractViolationError(
        f"Unsupported synthetic model_type '{model_type}'"
    )


def run_stage2_8b_red_team_falsifiers(
    scratch_root: Path,
) -> dict[str, Any]:
    """Execute deterministic <1s Red-Team Falsifiers (F1..F8)."""
    t0 = time.perf_counter()
    results: dict[str, dict[str, Any]] = {}
    scratch_root.mkdir(parents=True, exist_ok=True)

    # F1: Cross-fold lineage leakage injection MUST fail closed
    f1_caught = False
    try:
        verify_zero_cross_fold_lineage_edges(
            repo_ids=["Qwen/Qwen2.5-7B", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"],
            lineage_edges=[
                (
                    "Qwen/Qwen2.5-7B",
                    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
                    "injected_edge",
                )
            ],
            fold_assignments={
                "Qwen/Qwen2.5-7B": "fold_00",
                "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B": "fold_01",
            },
        )
    except Stage2ContractViolationError:
        f1_caught = True
    results["F1_cross_fold_lineage_leakage_rejection"] = {
        "passed": f1_caught,
        "detail": "Injected cross-fold base->distill edge rejected fail-closed.",
    }

    # F2: Sharded trunk weight_map key drift / missing projection MUST fail closed
    tiny_m = build_compact_synthetic_causal_lm(
        "qwen2", num_hidden_layers=4, hidden_size=16, intermediate_size=24, seed=101
    )
    f2_caught = False
    f2_dir = scratch_root / "f2_drift"
    with ShardedConvertedTrunkScratchScope(
        tiny_m, f2_dir, num_hidden_layers=4, max_shard_bytes=4096, scope_label="f2"
    ) as scope:
        idx_doc = json.loads(scope.index_path.read_text(encoding="utf-8"))
        dropped_key = next(iter(idx_doc["weight_map"]))
        del idx_doc["weight_map"][dropped_key]
        scope.index_path.write_text(json.dumps(idx_doc), encoding="utf-8")
        try:
            scope.validate_weight_map()
        except Stage2ContractViolationError:
            f2_caught = True
    results["F2_sharded_trunk_key_drift_rejection"] = {
        "passed": f2_caught and not f2_dir.exists(),
        "detail": "Dropped canonical trunk key rejected; scratch directory cleaned.",
    }

    # F3: Exception inside ShardedConvertedTrunkScratchScope MUST clean all shards
    f3_dir = scratch_root / "f3_exc_cleanup"
    f3_exc_raised = False
    try:
        with ShardedConvertedTrunkScratchScope(
            tiny_m, f3_dir, num_hidden_layers=4, max_shard_bytes=4096, scope_label="f3"
        ):
            raise RuntimeError("Synthetic mid-stream crash!")
    except RuntimeError:
        f3_exc_raised = True
    results["F3_exception_guaranteed_finally_cleanup"] = {
        "passed": f3_exc_raised and not f3_dir.exists(),
        "detail": "All shard files + index.json purged on raised exception.",
    }

    # F4: Vocab 152,064 FP32 logit microbatch OOM violation MUST fail closed
    f4_caught = False
    try:
        compute_stage2_8b_vram_and_throughput_plan(
            sensing_micro_batch_size=16,
            sensing_seq_len=1024,
        )
    except Stage2ContractViolationError:
        f4_caught = True
    results["F4_vocab_152k_fp32_logit_oom_rejection"] = {
        "passed": f4_caught,
        "detail": "Excessive micro_batch_size=16, seq_len=1024 rejected (>2.4 GiB).",
    }

    # F5: Fixed-scale merged INT8 clamping vs unmerged INT8 base + BF16 adapter
    gen = torch.Generator(device="cpu")
    gen.manual_seed(505)
    w_base = torch.randn((64, 64), generator=gen) * 0.05
    b_bal = torch.randn((64, 4), generator=gen) * 0.40
    a_bal = torch.randn((4, 64), generator=gen) * 0.40
    x_probe = torch.randn((16, 64), generator=gen)
    f5_cmp = compare_int8_unmerged_adapter_vs_fixed_scale_merged(
        w_base, b_bal, a_bal, x_probe
    )
    f5_passed = bool(
        f5_cmp["unmerged_beats_fixed_scale_merged"]
        and f5_cmp["fixed_scale_merged_rel_err"]
        > 5.0 * max(f5_cmp["unmerged_int8_bf16_adapter_rel_err"], 1e-6)
    )
    results["F5_int8_unmerged_adapter_vs_fixed_scale_clamping"] = {
        "passed": f5_passed,
        "unmerged_rel_err": f5_cmp["unmerged_int8_bf16_adapter_rel_err"],
        "fixed_scale_merged_rel_err": f5_cmp["fixed_scale_merged_rel_err"],
        "clipped_fraction": f5_cmp["clipped_fraction_in_fixed_scale_merge"],
    }

    # F6: Pre-freeze D_eval_sealed access + cross-role overlap MUST fail closed
    eval_bank = build_stage2_aa_mirror_eval_bank_skeleton()
    bank_sha = compute_eval_bank_sha256(eval_bank)
    guard = Stage2EvalSplitAccessGuard(bank_sha)
    f6_sealed_blocked = False
    try:
        guard.request_split("D_eval_sealed")
    except SealedEvalAccessViolationError:
        f6_sealed_blocked = True
    f6_overlap_blocked = False
    try:
        verify_four_role_probe_firewall(
            {
                "P_enc": [{"item_id": "p1", "prompt": "shared prompt"}],
                "D_kl_train": [{"item_id": "t1", "prompt": "train prompt"}],
                "D_kl_val": [{"item_id": "v1", "prompt": "val prompt"}],
                "D_eval_sealed": [{"item_id": "e1", "prompt": "Shared   Prompt"}],
            }
        )
    except Stage2ContractViolationError:
        f6_overlap_blocked = True
    results["F6_sealed_split_guard_and_4role_firewall"] = {
        "passed": f6_sealed_blocked and f6_overlap_blocked,
        "detail": "Pre-freeze D_eval_sealed and normalized text overlap both blocked.",
    }

    # F7: Late-answer witness under exact per-cap bucketing on 640 rows (b=16 & b=24)
    def late_answer_witness_gen(
        batch: list[Mapping[str, Any]],
        cap: int,
    ) -> list[dict[str, Any]]:
        outs: list[dict[str, Any]] = []
        for row in batch:
            row_cap = int(row["max_new_tokens"])
            # Late answer appears ONLY if generation exceeds row_cap
            emitted = min(cap, row_cap)
            has_late_leak = cap > row_cap
            outs.append(
                {
                    "generated_tokens": emitted,
                    "output_text": "LATE_ANSWER_LEAK" if has_late_leak else "OK",
                }
            )
        return outs

    g16 = run_exact_cap_bucketed_generation(
        eval_bank, late_answer_witness_gen, batch_size=16
    )
    g24 = run_exact_cap_bucketed_generation(
        eval_bank, late_answer_witness_gen, batch_size=24
    )
    f7_no_leak = all(
        o["output_text"] == "OK" for o in [*g16["outputs"], *g24["outputs"]]
    )
    results["F7_exact_cap_bucketing_late_answer_witness_640"] = {
        "passed": (
            f7_no_leak
            and g16["overage_count"] == 0
            and g24["overage_count"] == 0
            and g16["total_rows"] == 640
            and g24["total_rows"] == 640
        ),
        "batches_b16": g16["batch_count"],
        "batches_b24": g24["batch_count"],
        "distinct_caps": g16["distinct_cap_buckets"],
    }

    # F8: Pre-judge reference omission, 640-ID break, & AST gpu=/push_to_hub rejection
    f8_ref_caught = False
    try:
        validate_pre_judge_eval_shards(
            eval_bank,
            {
                "base_reference": [{"eval_bank_sha256": bank_sha, "rows": eval_bank}],
                "candidate_arm": [{"eval_bank_sha256": bank_sha, "rows": eval_bank}],
            },
        )
    except Stage2ContractViolationError:
        f8_ref_caught = True

    f8_gpu_ast_caught = False
    bad_gpu_script = scratch_root / "f8_bad_gpu.py"
    bad_gpu_script.write_text(
        "@app.function(gpu='L4', timeout=60)\ndef bad():\n    return 1\n",
        encoding="utf-8",
    )
    try:
        verify_stage2_8b_prep_ast_zero_gpu_and_zero_upload(bad_gpu_script)
    except Stage2ContractViolationError:
        f8_gpu_ast_caught = True
    finally:
        bad_gpu_script.unlink(missing_ok=True)

    f8_upload_ast_caught = False
    bad_up_script = scratch_root / "f8_bad_upload.py"
    bad_up_script.write_text(
        "@app.function(cpu=4.0, timeout=60)\ndef bad():\n    api.push_to_hub('x')\n",
        encoding="utf-8",
    )
    try:
        verify_stage2_8b_prep_ast_zero_gpu_and_zero_upload(bad_up_script)
    except Stage2ContractViolationError:
        f8_upload_ast_caught = True
    finally:
        bad_up_script.unlink(missing_ok=True)

    results["F8_prejudge_ref_omission_and_ast_gpu_upload_gate"] = {
        "passed": f8_ref_caught and f8_gpu_ast_caught and f8_upload_ast_caught,
        "detail": (
            "Silent reference omission, gpu= kwarg, and push_to_hub() "
            "all rejected fail-closed."
        ),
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
        "four_roles": list(STAGE2_FOUR_ROLES),
        "num_benchmarks": len(STAGE2_AA_MIRROR_BENCHMARKS),
        "pillar_weights": {
            "Coding": 0.25,
            "Science & Math Reasoning": 0.25,
            "General Knowledge": 0.25,
            "Knowledge Work & IF": 0.25,
        },
        "total_items": STAGE2_TOTAL_EVAL_ITEMS,
        "benchmarks": [asdict(b) for b in STAGE2_AA_MIRROR_BENCHMARKS],
    }
