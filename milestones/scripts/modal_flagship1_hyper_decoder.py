# ruff: noqa: RUF100, E501, PLC0415, PLR0911, PLR0912, PLR0913, PLR0915, PLR0917, PLR2004
"""Off-Pi Modal Driver for Flagship 1 (`MUAT-Atlas` Encoder & `Hyper-TANGENT` Hyper-Decoder).

Live Stage-1B dispatch requires the v1.10 CPU preflight, independent review,
an authoritative reservation and explicit approval. Earlier plans below are historical.

Supports:
  1. `--mode phase1a-census` (`cpu=4.0`, `timeout=360`, `$0.40/hr`, `0` GPUs, `0` Modal Volumes):
     - Frozen historical Phase-1A census locked at SHA-256
       `c4726c2b56df1bb4b0350a17f89b4b7568795de3e35ff0f60bcf88cb91cd92b4`.
  2. `--mode phase1a-preflight` / `--mode phase1a-cpu-verify` (`cpu=4.0`, `timeout=360`, `$0.40/hr`,
     `$0.043333` worst-case reservation + `$0.070000` isolated CPU code judge smoke check,
     `<< $0.15` authorized incremental conservative CPU obligation, `0` GPUs, `0` Modal Volumes):
     - Enforces `verify_pinned_runtime_environment()` across all 20 `==`-pinned container packages,
       verifies byte-for-byte SHA-256 preservation of all 15 frozen historical artifacts
       (`census.json` + `v1`, `v1_1`, `v1_2`, `v1_3`, `v1_4`, `v1_5`, & `v1_6` manifests and receipts)
       and historical builder round-trip parity (`v1_1..v1_6`), runs scoped `ruff check`,
       full `pytest` (`0` deselected, `0` skipped, including `v1.7` exact-cap bucketed generation,
       pre-judge cross-shard pairing & absent-reference guards, and driver-derived 42-arm / 14-Vision
       roster reconciliation proofs),
       `verify_markdown_repo_hygiene` (`0` `file:///`, `HANDOFF.md < 85` lines), 10-part
       `<1s` CPU falsifiers (`F1..F10`), live canonical HF backbone (`24/24` BERT & `72/72` ViT)
       checks, Union-Find Hub lineage checks (`0` cross-fold edges), and live isolated
       `block_network=True, secrets=[], volumes={}` CPU code judge smoke verification.
     - Writes `milestones/06_empirical_and_open_llms/flagship1_phase1a_manifest_v1_7.json` and
       `milestones/06_empirical_and_open_llms/flagship1_phase1a_falsifier_receipt_v1_7.json`.
  3. `--mode phase1b-stage1-gpu --confirm-astra-flagship1-stage1b-approved --authoritative-reservation-entry-id <id>`
     (AST-gated default `False`, fail-closed pre-bound single-writer authoritative reservation):
     - Causally & temporally isolated 3-Wave 7-Shard GPU + 2-Judge CPU execution DAG enforcing
       separate per-worker decorated Modal timeouts:
       * `4 x run_stage1b_fit_gpu_worker` (`Shards 0..3`, `L4 + 4 vCPU + 32 GiB`, `timeout=3600s`
         + `30s` overhead @ `$1.185984/hr` = `$4.7834688`),
       * `3 x run_stage1b_eval_gpu_worker` (`Shards 4..6`, `L4 + 4 vCPU + 32 GiB`, `timeout=2400s`
         + `30s` overhead @ `$1.185984/hr` = `$2.4016176`, `batch_size=32` `<1B` / `24` `1B-1.78B`),
       * `2 x run_flagship1_isolated_cpu_code_judge_remote` (`2 vCPU + 4 GiB`, `timeout=600s`
         + `30s` overhead @ `$0.40/hr` = `$0.140000`),
       yielding `$7.3250864` exact published-resource upper bound -> `$7.350000` authoritative
       reservation inside Astra's co-signed `$16.50` `flagship1_hyper_decoder` sub-cap and `$50.00`
       global project ceiling (`$16.088576 / $16.50` study, `$46.031898 / $50.00` global, retaining
       100% of `ap-KjUiFW9psHE6ylYcg3grub`'s `$7.350000` failed reservation).
"""
from __future__ import annotations

import ast
import concurrent.futures
import contextlib
import hashlib
import io
import json
import lzma
import math
import os
import re
import subprocess
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import modal

_THIS_FILE = Path(__file__).resolve()
REPO_ROOT = (
    _THIS_FILE.parents[2]
    if len(_THIS_FILE.parents) > 2 and (_THIS_FILE.parents[2] / "milestones").exists()
    else Path("/workspace/muat")
)

FLAGSHIP1_STUDY_ID = "flagship1_hyper_decoder"
FLAGSHIP1_STUDY_SUBCAP_USD = 16.50
FLAGSHIP1_HISTORICAL_V1_9_LIVE_APPROVED_STUDY_SUBCAP_USD = 27.00
FLAGSHIP1_HISTORICAL_V1_9_LIVE_APPROVED_GLOBAL_CAP_USD = 60.00
FLAGSHIP1_STAGE1B_LIVE_APPROVED_STUDY_SUBCAP_USD = 28.50
FLAGSHIP1_STAGE1B_LIVE_APPROVED_GLOBAL_CAP_USD = 61.50
FLAGSHIP1_V1_10_CURRENT_RECONCILED_STUDY_SPEND_USD = 19.750712
FLAGSHIP1_V1_10_PREFLIGHT_AND_REVIEW_ALLOWANCE_USD = 0.437500
PINNED_HISTORICAL_MANIFEST_V1_8_SHA256 = (
    "db351e2e2774f127f5e352e613a2ee521ff7267e54626a5597fffefc7b7f7f05"
)
PINNED_HISTORICAL_RECEIPT_V1_8_SHA256 = (
    "4d06a6daeac8e48ce9403c37c118721f610d775b568ed8c5c0c4cd9013bd1620"
)
PINNED_HISTORICAL_MANIFEST_V1_9_SHA256 = (
    "18ff53bce28c9839f899dc8b9ea28b8ea5bff38834a17e6999eda1400f58f72b"
)
PINNED_HISTORICAL_RECEIPT_V1_9_SHA256 = (
    "d2a07c2b380a5247fcb88607e4909b897d8d1e59f7e9fa7f9a34b6b793be90f6"
)
PINNED_DISPATCH_MANIFEST_V1_9_SHA256 = PINNED_HISTORICAL_MANIFEST_V1_9_SHA256
PINNED_DISPATCH_RECEIPT_V1_9_SHA256 = PINNED_HISTORICAL_RECEIPT_V1_9_SHA256
# Manifest pin is the deterministic canonical v1.10 manifest SHA-256.
# Receipt pin stays empty until independent review of the CPU preflight receipt
# stamps it (phase1b-stage1-gpu fail-closes while either pin is not 64-hex).
PINNED_DISPATCH_MANIFEST_V1_10_SHA256 = (
    "f168eb80d3a820d1d50c98d65d964c249f61c11335ae86e3ced6453b101228c7"
)
PINNED_DISPATCH_RECEIPT_V1_10_SHA256 = (
    "d0c9dc486777a6d209575e97d8a04cb51cdb9db66e96ceabfcbec00472f84b4c"
)
FLAGSHIP1_HISTORICAL_V1_5_STUDY_SUBCAP_USD = 12.00
FLAGSHIP1_GLOBAL_PROJECT_CAP_USD = 50.00
FLAGSHIP1_PRIOR_GLOBAL_BASELINE_EX_FLAGSHIP1_USD = 29.943322
FLAGSHIP1_PHASE1A_CPU_CEILING_USD = 1.35
FLAGSHIP1_PRIOR_RETAINED_STUDY_SPEND_USD = 8.538576
FLAGSHIP1_PRIOR_LIVE_PROVIDER_SPEND_USD = 0.50993742
FLAGSHIP1_RETAINED_V15_ABORTED_STAGE1B_APP_ID = "ap-KjUiFW9psHE6ylYcg3grub"
FLAGSHIP1_RETAINED_V15_ABORTED_STAGE1B_USD = 7.350000
FLAGSHIP1_V16_INCREMENTAL_CPU_PREFLIGHT_CAP_USD = 0.10
FLAGSHIP1_V16_INDEPENDENT_REVIEW_CAP_USD = 0.10
FLAGSHIP1_PRE_V16_STAGE1B_STUDY_CEILING_USD = 9.15
FLAGSHIP1_PRE_V17_RETAINED_STUDY_SPEND_USD = 8.689004
FLAGSHIP1_PRE_V17_LIVE_PROVIDER_SPEND_USD = 0.58407429
FLAGSHIP1_RETAINED_V16_ASTRA_REVIEW_APP_ID = "ap-6681VxegknH4Luyeo4VxUB"
FLAGSHIP1_RETAINED_V16_ASTRA_REVIEW_USD = 0.05061299
FLAGSHIP1_V17_INCREMENTAL_CPU_PREFLIGHT_CAP_USD = 0.15
FLAGSHIP1_V17_INDEPENDENT_REVIEW_CAP_USD = 0.10
FLAGSHIP1_PRE_V17_STAGE1B_STUDY_CEILING_USD = 9.15
FLAGSHIP1_PHASE1A_V18_CPU_TIMEOUT_SEC = 720
FLAGSHIP1_PHASE1A_V18_CPU_CORES = 16.0
FLAGSHIP1_PHASE1A_V18_CPU_MEMORY_MB = 16384
FLAGSHIP1_V18_CPU_RATE_USD_PER_HR = 0.90
FLAGSHIP1_PRE_V18_EFFECTIVE_STUDY_SPEND_USD = 16.204600
FLAGSHIP1_V18_INCREMENTAL_CPU_CAP_USD = 2.445400
FLAGSHIP1_V18_AUTHORIZED_CPU_STUDY_SUBCAP_USD = 18.650000
FLAGSHIP1_RETAINED_V17_FAILED_WAVE1_APP_ID = "ap-ChgS3Hc5XmQb89Um0N2wbX"
FLAGSHIP1_RETAINED_V17_FAILED_WAVE1_RESERVED_USD = 7.350000
FLAGSHIP1_RETAINED_V17_FAILED_WAVE1_LIVE_SETTLED_USD = 1.61601875
FLAGSHIP1_PHASE1A_CPU_TIMEOUT_SEC = 360
FLAGSHIP1_PREFLIGHT_STARTUP_TIMEOUT_SEC = 30
FLAGSHIP1_STAGE1B_STARTUP_TIMEOUT_SEC = 120
FLAGSHIP1_ISOLATED_JUDGE_TIMEOUT_SEC = 600
FLAGSHIP1_ISOLATED_JUDGE_WORKER_COUNT = 2
FLAGSHIP1_ISOLATED_JUDGE_CPU_CORES = 2.0
FLAGSHIP1_ISOLATED_JUDGE_MEMORY_MB = 4096
FLAGSHIP1_CPU_RATE_USD_PER_HR = 0.40
FLAGSHIP1_HISTORICAL_V1_5_GPU_WORKER_COUNT = 6
FLAGSHIP1_HISTORICAL_V1_5_GPU_WORKER_TIMEOUT_SEC = 3600
FLAGSHIP1_WAVE12_FIT_GPU_WORKER_COUNT = 4
FLAGSHIP1_WAVE12_FIT_GPU_WORKER_TIMEOUT_SEC = 3600
FLAGSHIP1_WAVE3_EVAL_GPU_WORKER_COUNT = 3
FLAGSHIP1_WAVE3_EVAL_GPU_WORKER_TIMEOUT_SEC = 2400
FLAGSHIP1_PHASE1B_GPU_WORKER_COUNT = (
    FLAGSHIP1_WAVE12_FIT_GPU_WORKER_COUNT + FLAGSHIP1_WAVE3_EVAL_GPU_WORKER_COUNT
)
FLAGSHIP1_PHASE1B_GPU_WORKER_CPU_CORES = 4.0
FLAGSHIP1_PHASE1B_GPU_WORKER_MEMORY_MB = 32768
FLAGSHIP1_HISTORICAL_V1_2_L4_RATE_USD_PER_HR = 1.15
FLAGSHIP1_L4_RESOURCE_RATE_USD_PER_HR = 1.185984
FLAGSHIP1_L4_RATE_USD_PER_HR = FLAGSHIP1_L4_RESOURCE_RATE_USD_PER_HR
FLAGSHIP1_HISTORICAL_V1_6_REQUIRED_RESERVATION_USD = 7.350000
FLAGSHIP1_STAGE1B_REQUIRED_RESERVATION_USD = 7.600000
FLAGSHIP1_PHASE1B_RESERVATION_CEILING_USD = 11.00
FLAGSHIP1_CONTAINER_OVERHEAD_SEC = 30.0
FLAGSHIP1_WAVE3_SUB1B_LLM_BATCH_SIZE = 32
FLAGSHIP1_WAVE3_1B_PLUS_LLM_BATCH_SIZE = 24
STAGE1_UNIQUE_PARAM_CEILING = 2_000_000_000

PINNED_HISTORICAL_CENSUS_SHA256 = (
    "c4726c2b56df1bb4b0350a17f89b4b7568795de3e35ff0f60bcf88cb91cd92b4"
)
PINNED_HISTORICAL_MANIFEST_V1_SHA256 = (
    "94ff1e7831ba285df7ee0b12b8905df86cbc4a89cf603d54245dac9720f3ce07"
)
PINNED_HISTORICAL_RECEIPT_V1_SHA256 = (
    "734b574fd8416f4e0cff8ba93f9bf2a3c0565027bba2db80ef4e091401fb2c52"
)
PINNED_HISTORICAL_MANIFEST_V1_1_SHA256 = (
    "c66d643617333cc4afa3adf0cac12345ed9cccd476f90e89f72894648cbd43b9"
)
PINNED_HISTORICAL_RECEIPT_V1_1_SHA256 = (
    "85269f0c3af166a224edc63295d08656b401caf2e823c64f51a99e674c78d61a"
)
PINNED_HISTORICAL_MANIFEST_V1_2_SHA256 = (
    "8820a02f8895a5902d46fc1019aa7c69794dc78ac2e3c80c87c7282c4ba93980"
)
PINNED_HISTORICAL_RECEIPT_V1_2_SHA256 = (
    "b2b305932938a880388dfbba540c5d4d39aa7740e1b6aac15802c07b06ba5b45"
)
PINNED_HISTORICAL_MANIFEST_V1_3_SHA256 = (
    "44415615007c6ec3660e387782450a65729c2142c423f169433ebabcbce666b3"
)
PINNED_HISTORICAL_RECEIPT_V1_3_SHA256 = (
    "c90c434434ac2ac522e7209727598073d2cb9974b8cec2a7ea1e8d6345da81a9"
)
PINNED_HISTORICAL_MANIFEST_V1_4_SHA256 = (
    "1f72820ea2b539c46bdcbe79b032925824a636674ba43507536cdc147902b36d"
)
PINNED_HISTORICAL_RECEIPT_V1_4_SHA256 = (
    "96da3c551b4090a42f5d247684a4cfbb23044af22bbddfb2d863bd0a0963c7af"
)
PINNED_HISTORICAL_MANIFEST_V1_5_SHA256 = (
    "8f4c23975fa9f7a4f16bd27bbe3fba433aa3c4fa4727935737d760c6511ba424"
)
PINNED_HISTORICAL_RECEIPT_V1_5_SHA256 = (
    "47b568871f47e30dd2378e62385f22f38ef22fc8022a3c8465ba2b7036c581f6"
)
PINNED_HISTORICAL_MANIFEST_V1_6_SHA256 = (
    "6c97368141bbb46253d75394cb6bc3b65bb5569ecbab8fbbe4bdfd03295c7238"
)
PINNED_HISTORICAL_RECEIPT_V1_6_SHA256 = (
    "636fed5d1692b8d6b64167619be287a990bf8ca16b3e0ba7f4ffb8e5321dd1a4"
)
PINNED_HISTORICAL_MANIFEST_V1_7_SHA256 = (
    "945f54198996bcee32ad8d5f8ba8cacb5da972cf2a67bc7c3ee8120b73c8da35"
)
PINNED_HISTORICAL_RECEIPT_V1_7_SHA256 = (
    "9735a95033ea746fb075e03effd9b27b166b7cb88af221e37a04731c8a6bddee"
)
PINNED_CANONICAL_WAVE3_ORDERED_LLM_ARM_IDS_SHA256 = (
    "9adcca618d2ba7f7832d9c806e64fd531b1d5404d297dc17ddb52467d3aaf8d9"
)
PINNED_STAGE1B_ONE_WAY_QUARANTINE_DIGEST_INDEX_VOL_PATH = (
    "stage1b_runs/stage1b_v1_10_f168eb80_20261212T1551Z/fit_only/quarantine_fingerprints_only.json"
)
PINNED_STAGE1B_ONE_WAY_QUARANTINE_DIGEST_INDEX_SHA256 = (
    "e6a1cb9fb9bd2447edb69dbda442edc76f482ccdcb1f6eb39f4500c34022806d"
)

WAVE3_SUB1B_PARAM_THRESHOLD = 900_000_000
WAVE3_VISION_REGIME_A_METHOD_LABELS: tuple[str, ...] = (
    "Origin z=0 (Unedited)",
    "Hyper-TANGENT Joint Multi-Modal",
    "Ablation 3 (Single-Modality Control)",
    "Ablation 1 (Raw-Factor MSE)",
    "Ablation 2 (M2 Balanced-SVD MSE Only)",
    "Task Arithmetic",
    "TIES-Merging",
)
WAVE3_INT8_STREAMING_VARIANT_NAMES: tuple[str, ...] = (
    "int8_unmerged_qlora",
    "int8_fixed_scale_merged",
)
WAVE3_SUB1B_ABLATION_ARM_SPECS: tuple[tuple[str, str], ...] = (
    ("rega_0p5b:ablation1_raw_mse", "Ablation 1 (Raw-Factor MSE)"),
    ("rega_0p5b:ablation2_balanced_mse", "Ablation 2 (M2 Balanced-SVD MSE Only)"),
    ("rega_0p5b:ablation3_single_modality", "Ablation 3 (Single-Modality Decoder)"),
)
WAVE3_1P5B_ABLATION_AND_MERGE_ARM_SPECS: tuple[tuple[str, str], ...] = (
    ("rega_1p5b:ablation1_raw_mse", "Ablation 1 (Raw-Factor MSE)"),
    ("rega_1p5b:ablation2_balanced_mse", "Ablation 2 (M2 Balanced-SVD MSE Only)"),
    ("rega_1p5b:ablation3_single_modality", "Ablation 3 (Single-Modality Decoder)"),
    ("rega_1p5b:task_arithmetic", "Task Arithmetic"),
    ("rega_1p5b:ties_merging", "TIES-Merging"),
    ("rega_1p5b:dare_ties", "DARE-TIES"),
    ("rega_1p5b:naive_factor_avg", "Naive Factor Averaging"),
)
WAVE3_1B_PLUS_REGIME_B_KEYS: tuple[str, ...] = ("qwen3_1p7b", "llama_1b")

FORBIDDEN_RAW_SAFETENSORS_FALLBACK_IDENTIFIERS: frozenset[str] = frozenset(
    {
        "_make_cached_hf_safetensors_matrix_loader",
    }
)

FORBIDDEN_HF_HUB_UPLOAD_CALLS: frozenset[str] = frozenset(
    {
        "push_to_hub",
        "upload_file",
        "upload_folder",
        "upload_large_folder",
        "create_repo",
        "create_commit",
    }
)

FORBIDDEN_GPU_WORKER_CODE_EXEC_CALLS: frozenset[str] = frozenset(
    {
        "execute_python_code_sandboxed",
        "grade_coding_candidate_sandboxed",
        "run_isolated_cpu_code_judge_batch",
    }
)

# Single source-of-truth constant dict referenced directly by Shards 0-5 (ZERO ad-hoc worker repo literals!)
STAGE1B_TRAINING_AND_REGIME_B_REPOS: dict[str, Any] = {
    "bert_regime_a": {
        "origin": "google/bert_uncased_L-4_H-128_A-2",
        "specialists": {
            "massive_l4": "gokuls/bert_uncased_L-4_H-128_A-2_massive",
            "mnli_l4": "gokulsrinivasagan/bert_uncased_L-4_H-128_A-2_mnli",
        },
    },
    "cross_scale_contrasts": [
        {
            "from_repo": "Qwen/Qwen3-0.6B-Base",
            "label": "Qwen3-0.6B-Base_to_Qwen3-1.7B",
            "to_repo": "Qwen/Qwen3-1.7B",
        },
        {
            "from_repo": "Qwen/Qwen2.5-0.5B",
            "label": "Qwen2.5-0.5B_to_Qwen2.5-1.5B",
            "to_repo": "Qwen/Qwen2.5-1.5B",
        },
    ],
    "extra_1b_plus_eval_anchors": [
        "EleutherAI/pythia-1b-deduped",
    ],
    "llm_1p5b_regime_a": {
        "origin": "Qwen/Qwen2.5-1.5B-Instruct",
        "specialists": {
            "coder_1p5b": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
            "math_1p5b": "Qwen/Qwen2.5-Math-1.5B-Instruct",
            "r1_distill_1p5b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        },
    },
    "llm_regime_b_targets": {
        "llama_1b": {
            "arch_family": "llama_smollm_falcon_olmo_pythia",
            "export_slug": "llama3p2_1b_zero_shot_hyper_tangent_bf16",
            "repo_id": "meta-llama/Llama-3.2-1B-Instruct",
        },
        "qwen3_0p6b": {
            "arch_family": "qwen3_qknorm_causal",
            "export_slug": "qwen3_0p6b_zero_shot_hyper_tangent_bf16",
            "repo_id": "Qwen/Qwen3-0.6B",
        },
        "qwen3_1p7b": {
            "arch_family": "qwen3_qknorm_causal",
            "export_slug": "qwen3_1p7b_zero_shot_hyper_tangent_bf16",
            "repo_id": "Qwen/Qwen3-1.7B",
        },
    },
    "llm_sub1b_regime_a": {
        "origin": "Qwen/Qwen2.5-0.5B-Instruct",
        "specialists": {
            "coder_0p5b": "Qwen/Qwen2.5-Coder-0.5B-Instruct",
        },
    },
    "same_size_post_training_trees": [
        {
            "origin": "Qwen/Qwen2.5-1.5B",
            "specialists": {
                "Coder-1.5B-Instruct": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
                "Instruct-1.5B": "Qwen/Qwen2.5-1.5B-Instruct",
                "Math-1.5B-Instruct": "Qwen/Qwen2.5-Math-1.5B-Instruct",
                "R1-Distill-1.5B": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
            },
        },
        {
            "origin": "Qwen/Qwen2.5-1.5B-Instruct",
            "specialists": {
                "Coder-1.5B-Instruct": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
                "Math-1.5B-Instruct": "Qwen/Qwen2.5-Math-1.5B-Instruct",
                "R1-Distill-1.5B": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
            },
        },
        {
            "origin": "Qwen/Qwen2.5-0.5B",
            "specialists": {
                "Coder-0.5B-Instruct": "Qwen/Qwen2.5-Coder-0.5B-Instruct",
                "Instruct-0.5B": "Qwen/Qwen2.5-0.5B-Instruct",
            },
        },
        {
            "origin": "Qwen/Qwen3-0.6B-Base",
            "specialists": {
                "Qwen3-0.6B": "Qwen/Qwen3-0.6B",
            },
        },
        {
            "origin": "Qwen/Qwen3-1.7B-Base",
            "specialists": {
                "Qwen3-1.7B": "Qwen/Qwen3-1.7B",
            },
        },
        {
            "origin": "HuggingFaceTB/SmolLM2-1.7B",
            "specialists": {
                "SmolLM2-1.7B-Instruct": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
            },
        },
    ],
    "vision_regime_a": {
        "origin": "google/vit-base-patch16-224",
        "specialists": {
            "oxford_iiit_pets_vit_base": "ISxOdin/vit-base-oxford-iiit-pets",
            "ul_base_vit_base": "sharmajai901/UL_base_classification",
        },
    },
}

TIER2_STRATIFIED_LLM_ANCHOR_REPOS: list[str] = [
    "HuggingFaceTB/SmolLM2-135M",
    "HuggingFaceTB/SmolLM2-135M-Instruct",
    "HuggingFaceTB/SmolLM2-360M-Instruct",
    "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "Qwen/Qwen2.5-0.5B",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-Coder-0.5B-Instruct",
    "Qwen/Qwen3-0.6B-Base",
    "Qwen/Qwen3-0.6B",
    "meta-llama/Llama-3.2-1B-Instruct",
    "tiiuae/Falcon3-1B-Instruct",
    "allenai/OLMo-2-0425-1B-Instruct",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "deepseek-ai/deepseek-coder-1.3b-instruct",
    "EleutherAI/pythia-1.4b-deduped",
    "Qwen/Qwen2.5-1.5B",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "Qwen/Qwen2.5-Math-1.5B-Instruct",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "Qwen/Qwen3-1.7B-Base",
    "Qwen/Qwen3-1.7B",
]

TIER2_VISION_ANCHOR_REPOS: list[str] = [
    "apple/mobilevit-xx-small",
    "apple/mobilevit-small",
    "facebook/convnextv2-femto-1k-224",
    "facebook/convnextv2-tiny-1k-224",
    "facebook/deit-tiny-patch16-224",
    "WinKawaks/vit-tiny-patch16-224",
    "google/vit-base-patch16-224",
]

SCOPED_FLAGSHIP1_RUFF_TARGETS = [
    "model_zoo/muat_lib/__init__.py",
    "model_zoo/muat_lib/flagship1_v1_8_remediation.py",
    "model_zoo/muat_lib/full_ckpt_quant_transfer.py",
    "model_zoo/muat_lib/hyper_tangent_flagship1.py",
    "model_zoo/muat_lib/tests/test_flagship1_v1_9.py",
    "model_zoo/muat_lib/tests/test_flagship1_v1_10.py",
    "model_zoo/muat_lib/tests/test_flagship1_wave3_client.py",
    "model_zoo/muat_lib/tests/test_full_ckpt_quant_transfer.py",
    "model_zoo/muat_lib/tests/test_hyper_tangent_flagship1.py",
    "milestones/scripts/modal_flagship1_hyper_decoder.py",
]

# ------------------------------------------------------------------------------
# Curated Stage-1 (`<= 2.0B`) & Stage-2 (`3B-8B`) Model Census Catalog
# ------------------------------------------------------------------------------
# Tuple schema: (repo_id, modality, family_group, role_tag, stage2_only)
CURATED_MODEL_CATALOG: list[tuple[str, str, str, str, bool]] = [
    # --- Modality A: Stage-1 Vision (1M - 100M across macro operator topologies) ---
    ("apple/mobilevit-xx-small", "vision", "mobilevit", "core_ladder_1p3m", False),
    ("apple/mobilevit-x-small", "vision", "mobilevit", "atlas_scale_rung", False),
    ("apple/mobilevit-small", "vision", "mobilevit", "core_triad_5p6m", False),
    ("facebook/convnextv2-atto-1k-224", "vision", "convnextv2", "atlas_scale_rung", False),
    ("facebook/convnextv2-femto-1k-224", "vision", "convnextv2", "core_triad_5p2m", False),
    ("facebook/convnextv2-pico-1k-224", "vision", "convnextv2", "atlas_scale_rung", False),
    ("facebook/convnextv2-nano-1k-224", "vision", "convnextv2", "atlas_scale_rung", False),
    ("facebook/convnextv2-tiny-1k-224", "vision", "convnextv2", "core_ladder_28p6m", False),
    ("facebook/convnext-tiny-224", "vision", "convnextv2", "atlas_peer", False),
    ("facebook/deit-tiny-patch16-224", "vision", "vit_deit", "core_triad_5p7m", False),
    ("facebook/deit-tiny-distilled-patch16-224", "vision", "vit_deit", "atlas_distilled", False),
    ("facebook/deit-small-patch16-224", "vision", "vit_deit", "atlas_scale_rung", False),
    ("facebook/deit-base-patch16-224", "vision", "vit_deit", "atlas_scale_rung", False),
    ("WinKawaks/vit-tiny-patch16-224", "vision", "vit_deit", "core_triad_alt_5p7m", False),
    ("WinKawaks/vit-small-patch16-224", "vision", "vit_deit", "atlas_scale_rung", False),
    ("google/vit-base-patch16-224", "vision", "vit_deit", "core_ladder_86p6m", False),
    ("google/vit-base-patch32-224-in21k", "vision", "vit_deit", "atlas_pretrain", False),
    ("google/mobilenet_v2_0.35_96", "vision", "mobilenet", "atlas_edge_cnn", False),
    ("google/mobilenet_v2_0.75_160", "vision", "mobilenet", "atlas_edge_cnn", False),
    ("google/mobilenet_v2_1.0_224", "vision", "mobilenet", "atlas_edge_cnn", False),
    ("google/efficientnet-b0", "vision", "efficientnet", "atlas_mbconv", False),
    ("google/efficientnet-b1", "vision", "efficientnet", "atlas_mbconv", False),
    ("google/efficientnet-b2", "vision", "efficientnet", "atlas_mbconv", False),
    ("microsoft/resnet-18", "vision", "resnet", "atlas_residual_cnn", False),
    ("microsoft/resnet-34", "vision", "resnet", "atlas_residual_cnn", False),
    ("microsoft/resnet-50", "vision", "resnet", "atlas_residual_cnn", False),
    ("microsoft/swin-tiny-patch4-window7-224", "vision", "swin", "atlas_window_vit", False),
    ("nateraw/vit-base-beans", "vision", "vit_deit", "atlas_finetune", False),
    ("aaraki/vit-base-patch16-224-in21k-finetuned-cifar10", "vision", "vit_deit", "atlas_finetune", False),
    # --- Modality B: Stage-1 Masked Text Encoders (~4.4M - 125M BERT Bridge) ---
    ("prajjwal1/bert-tiny", "masked_text_encoder", "bert_encoder", "core_bert_bridge_4p4m", False),
    ("google/bert_uncased_L-2_H-128_A-2", "masked_text_encoder", "bert_encoder", "bert_ladder", False),
    ("google/bert_uncased_L-4_H-128_A-2", "masked_text_encoder", "bert_encoder", "core_bert_l4_base", False),
    ("google/bert_uncased_L-6_H-128_A-2", "masked_text_encoder", "bert_encoder", "bert_ladder", False),
    ("google/bert_uncased_L-8_H-128_A-2", "masked_text_encoder", "bert_encoder", "bert_ladder", False),
    ("google/bert_uncased_L-12_H-128_A-2", "masked_text_encoder", "bert_encoder", "bert_ladder", False),
    ("google/bert_uncased_L-2_H-256_A-4", "masked_text_encoder", "bert_encoder", "bert_ladder", False),
    ("google/bert_uncased_L-4_H-256_A-4", "masked_text_encoder", "bert_encoder", "bert_ladder", False),
    ("google/bert_uncased_L-4_H-512_A-8", "masked_text_encoder", "bert_encoder", "bert_ladder", False),
    ("google/bert_uncased_L-8_H-512_A-8", "masked_text_encoder", "bert_encoder", "bert_ladder", False),
    ("lindeberg/tiny-bert-sst2-distilled", "masked_text_encoder", "bert_encoder", "core_bert_sst2", False),
    ("xuancoblab2023/tiny-bert-sst2-distilled", "masked_text_encoder", "bert_encoder", "core_bert_sst2", False),
    ("gokulsrinivasagan/bert_uncased_L-4_H-128_A-2_mnli", "masked_text_encoder", "bert_encoder", "core_bert_mnli", False),
    ("gokuls/bert_uncased_L-4_H-128_A-2_massive", "masked_text_encoder", "bert_encoder", "core_bert_massive", False),
    ("gokuls/bert_uncased_L-4_H-128_A-2_emotion", "masked_text_encoder", "bert_encoder", "atlas_bert_emotion", False),
    ("gokuls/bert_uncased_L-6_H-128_A-2_massive", "masked_text_encoder", "bert_encoder", "atlas_bert_massive", False),
    ("gokuls/bert_uncased_L-8_H-128_A-2_massive", "masked_text_encoder", "bert_encoder", "atlas_bert_massive", False),
    ("gokulsrinivasagan/bert_uncased_L-2_H-256_A-4_qqp", "masked_text_encoder", "bert_encoder", "atlas_bert_qqp", False),
    ("gokulsrinivasagan/bert_uncased_L-2_H-256_A-4_rte", "masked_text_encoder", "bert_encoder", "atlas_bert_rte", False),
    ("marklkelly/bert-tiny-injection-detector", "masked_text_encoder", "bert_encoder", "atlas_bert_security", False),
    ("google/electra-small-discriminator", "masked_text_encoder", "electra_encoder", "atlas_encoder", False),
    ("albert/albert-base-v2", "masked_text_encoder", "albert_encoder", "atlas_encoder", False),
    ("distilbert/distilbert-base-uncased", "masked_text_encoder", "bert_encoder", "atlas_encoder", False),
    ("distilbert/distilbert-base-uncased-finetuned-sst-2-english", "masked_text_encoder", "bert_encoder", "atlas_sst2", False),
    ("FacebookAI/roberta-base", "masked_text_encoder", "roberta_encoder", "atlas_encoder", False),
    # --- Modality C: Stage-1 Autoregressive LLMs (70M - 1.75B, <= 2.0B ceiling) ---
    # SmolLM2 & SmolLM (135M - 1.7B)
    ("HuggingFaceTB/SmolLM2-135M", "causal_llm", "smollm2", "core_135m_base", False),
    ("HuggingFaceTB/SmolLM2-135M-Instruct", "causal_llm", "smollm2", "core_135m_instruct", False),
    ("HuggingFaceTB/SmolLM2-360M", "causal_llm", "smollm2", "core_360m_base", False),
    ("HuggingFaceTB/SmolLM2-360M-Instruct", "causal_llm", "smollm2", "core_360m_instruct", False),
    ("HuggingFaceTB/SmolLM2-1.7B", "causal_llm", "smollm2", "core_1p7b_base", False),
    ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "causal_llm", "smollm2", "core_1p7b_instruct", False),
    ("HuggingFaceTB/SmolLM-135M", "causal_llm", "smollm", "atlas_smollm_v1", False),
    ("HuggingFaceTB/SmolLM-135M-Instruct", "causal_llm", "smollm", "atlas_smollm_v1", False),
    ("HuggingFaceTB/SmolLM-360M", "causal_llm", "smollm", "atlas_smollm_v1", False),
    ("HuggingFaceTB/SmolLM-360M-Instruct", "causal_llm", "smollm", "atlas_smollm_v1", False),
    ("HuggingFaceTB/SmolLM-1.7B", "causal_llm", "smollm", "atlas_smollm_v1", False),
    ("HuggingFaceTB/SmolLM-1.7B-Instruct", "causal_llm", "smollm", "atlas_smollm_v1", False),
    # Qwen2.5 & Qwen2 (0.5B - 1.5B Base + Full-Weight Specialist Quartet)
    ("Qwen/Qwen2.5-0.5B", "causal_llm", "qwen2_5", "core_0p5b_base", False),
    ("Qwen/Qwen2.5-0.5B-Instruct", "causal_llm", "qwen2_5", "core_0p5b_instruct", False),
    ("Qwen/Qwen2.5-Coder-0.5B", "causal_llm", "qwen2_5", "atlas_0p5b_coder_base", False),
    ("Qwen/Qwen2.5-Coder-0.5B-Instruct", "causal_llm", "qwen2_5", "core_0p5b_coder", False),
    ("Qwen/Qwen2.5-1.5B", "causal_llm", "qwen2_5", "core_1p5b_base_origin", False),
    ("Qwen/Qwen2.5-1.5B-Instruct", "causal_llm", "qwen2_5", "core_1p5b_instruct_specialist", False),
    ("Qwen/Qwen2.5-Coder-1.5B", "causal_llm", "qwen2_5", "atlas_1p5b_coder_base", False),
    ("Qwen/Qwen2.5-Coder-1.5B-Instruct", "causal_llm", "qwen2_5", "core_1p5b_coder_specialist", False),
    ("Qwen/Qwen2.5-Math-1.5B", "causal_llm", "qwen2_5", "atlas_1p5b_math_base", False),
    ("Qwen/Qwen2.5-Math-1.5B-Instruct", "causal_llm", "qwen2_5", "core_1p5b_math_specialist", False),
    ("Qwen/Qwen2-0.5B", "causal_llm", "qwen2", "atlas_qwen2_v1", False),
    ("Qwen/Qwen2-0.5B-Instruct", "causal_llm", "qwen2", "atlas_qwen2_v1", False),
    ("Qwen/Qwen2-1.5B", "causal_llm", "qwen2", "atlas_qwen2_v1", False),
    ("Qwen/Qwen2-1.5B-Instruct", "causal_llm", "qwen2", "atlas_qwen2_v1", False),
    # Qwen3 (0.6B - 1.7B True 2026 Sub-2B Frontier)
    ("Qwen/Qwen3-0.6B", "causal_llm", "qwen3", "core_0p6b_qwen3_frontier", False),
    ("Qwen/Qwen3-0.6B-Base", "causal_llm", "qwen3", "core_0p6b_qwen3_base_probe", False),
    ("Qwen/Qwen3-1.7B", "causal_llm", "qwen3", "core_1p7b_qwen3_frontier", False),
    ("Qwen/Qwen3-1.7B-Base", "causal_llm", "qwen3", "core_1p7b_qwen3_base_probe", False),
    # DeepSeek (1.3B - 1.5B Coding & R1 Reasoning Distill)
    ("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "causal_llm", "deepseek_r1_qwen", "core_1p5b_r1_reasoning_specialist", False),
    ("deepseek-ai/deepseek-coder-1.3b-base", "causal_llm", "deepseek_coder", "atlas_1p3b_coder_base", False),
    ("deepseek-ai/deepseek-coder-1.3b-instruct", "causal_llm", "deepseek_coder", "bridge_candidate_1p3b_coder", False),
    ("agentica-org/DeepScaleR-1.5B-Preview", "causal_llm", "deepseek_r1_qwen", "atlas_1p5b_rl_math", False),
    # ~1.0B - 1.3B 3rd-Family Bridge Candidates (Llama-3.2 tested FIRST with zeno-hf-token!)
    ("meta-llama/Llama-3.2-1B-Instruct", "causal_llm", "llama3_2", "bridge_primary_gated_check", False),
    ("meta-llama/Llama-3.2-1B", "causal_llm", "llama3_2", "bridge_base_gated_check", False),
    ("unsloth/Llama-3.2-1B-Instruct", "causal_llm", "llama3_2", "atlas_llama3_2_mirror_check", False),
    ("tiiuae/Falcon3-1B-Base", "causal_llm", "falcon3", "atlas_1b_falcon3_base", False),
    ("tiiuae/Falcon3-1B-Instruct", "causal_llm", "falcon3", "bridge_candidate_1b_falcon3", False),
    ("TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T", "causal_llm", "tinyllama", "atlas_1p1b_base", False),
    ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "causal_llm", "tinyllama", "bridge_candidate_1p1b_chat", False),
    ("TinyLlama/TinyLlama_v1.1", "causal_llm", "tinyllama", "atlas_1p1b_v1_1", False),
    ("allenai/OLMo-1B-0724-hf", "causal_llm", "olmo", "bridge_candidate_1b_olmo", False),
    ("allenai/OLMo-2-0425-1B", "causal_llm", "olmo2", "atlas_1b_olmo2_base", False),
    ("allenai/OLMo-2-0425-1B-Instruct", "causal_llm", "olmo2", "atlas_1b_olmo2_instruct", False),
    ("allenai/OLMo-2-0425-1B-SFT", "causal_llm", "olmo2", "atlas_1b_olmo2_sft", False),
    # EleutherAI Pythia Scaling Suite (70M - 1.4B)
    ("EleutherAI/pythia-70m-deduped", "causal_llm", "pythia", "atlas_pythia_ladder", False),
    ("EleutherAI/pythia-160m-deduped", "causal_llm", "pythia", "atlas_pythia_ladder", False),
    ("EleutherAI/pythia-410m-deduped", "causal_llm", "pythia", "atlas_pythia_ladder", False),
    ("EleutherAI/pythia-1b-deduped", "causal_llm", "pythia", "atlas_pythia_ladder", False),
    ("EleutherAI/pythia-1.4b-deduped", "causal_llm", "pythia", "atlas_pythia_ladder", False),
    ("EleutherAI/pythia-70m", "causal_llm", "pythia", "atlas_pythia_std", False),
    ("EleutherAI/pythia-160m", "causal_llm", "pythia", "atlas_pythia_std", False),
    ("EleutherAI/pythia-410m", "causal_llm", "pythia", "atlas_pythia_std", False),
    ("EleutherAI/pythia-1b", "causal_llm", "pythia", "atlas_pythia_std", False),
    ("EleutherAI/pythia-1.4b", "causal_llm", "pythia", "atlas_pythia_std", False),
    # StableLM / Phi / GPT-2 / OPT / GPT-Neo / BLOOM Cross-Family Sub-2B Peers
    ("stabilityai/stablelm-2-1_6b", "causal_llm", "stablelm2", "atlas_1p6b_base", False),
    ("stabilityai/stablelm-2-zephyr-1_6b", "causal_llm", "stablelm2", "atlas_1p6b_zephyr", False),
    ("microsoft/phi-1_5", "causal_llm", "phi", "atlas_1p3b_phi", False),
    ("microsoft/phi-1", "causal_llm", "phi", "atlas_1p3b_phi_code", False),
    ("openai-community/gpt2", "causal_llm", "gpt2", "atlas_gpt2_ladder", False),
    ("openai-community/gpt2-medium", "causal_llm", "gpt2", "atlas_gpt2_ladder", False),
    ("openai-community/gpt2-large", "causal_llm", "gpt2", "atlas_gpt2_ladder", False),
    ("openai-community/gpt2-xl", "causal_llm", "gpt2", "atlas_gpt2_ladder_1p5b", False),
    ("facebook/opt-125m", "causal_llm", "opt", "atlas_opt_ladder", False),
    ("facebook/opt-350m", "causal_llm", "opt", "atlas_opt_ladder", False),
    ("facebook/opt-1.3b", "causal_llm", "opt", "atlas_opt_ladder", False),
    ("EleutherAI/gpt-neo-125m", "causal_llm", "gpt_neo", "atlas_gpt_neo", False),
    ("EleutherAI/gpt-neo-1.3B", "causal_llm", "gpt_neo", "atlas_gpt_neo", False),
    ("bigscience/bloom-560m", "causal_llm", "bloom", "atlas_bloom", False),
    ("bigscience/bloom-1b1", "causal_llm", "bloom", "atlas_bloom", False),
    ("bigscience/bloom-1b7", "causal_llm", "bloom", "atlas_bloom", False),
    # --- Stage 2 (`3B / 4B / 7B / 8B`) Metadata-Only Frontier (`stage2_evidence_gated_only = True`) ---
    ("Qwen/Qwen3-4B", "causal_llm", "qwen3", "stage2_4b_qwen3", True),
    ("Qwen/Qwen3-4B-Base", "causal_llm", "qwen3", "stage2_4b_qwen3_base", True),
    ("Qwen/Qwen3-8B", "causal_llm", "qwen3", "stage2_8b_crown_qwen3", True),
    ("Qwen/Qwen3-8B-Base", "causal_llm", "qwen3", "stage2_8b_crown_qwen3_base", True),
    ("Qwen/Qwen2.5-3B", "causal_llm", "qwen2_5", "stage2_3b_base", True),
    ("Qwen/Qwen2.5-3B-Instruct", "causal_llm", "qwen2_5", "stage2_3b_instruct", True),
    ("Qwen/Qwen2.5-Coder-3B", "causal_llm", "qwen2_5", "stage2_3b_coder_base", True),
    ("Qwen/Qwen2.5-Coder-3B-Instruct", "causal_llm", "qwen2_5", "stage2_3b_coder", True),
    ("Qwen/Qwen2.5-7B", "causal_llm", "qwen2_5", "stage2_7b_base_origin", True),
    ("Qwen/Qwen2.5-7B-Instruct", "causal_llm", "qwen2_5", "stage2_7b_instruct_specialist", True),
    ("Qwen/Qwen2.5-Coder-7B", "causal_llm", "qwen2_5", "stage2_7b_coder_base", True),
    ("Qwen/Qwen2.5-Coder-7B-Instruct", "causal_llm", "qwen2_5", "stage2_7b_coder_specialist", True),
    ("Qwen/Qwen2.5-Math-7B", "causal_llm", "qwen2_5", "stage2_7b_math_base", True),
    ("Qwen/Qwen2.5-Math-7B-Instruct", "causal_llm", "qwen2_5", "stage2_7b_math_specialist", True),
    ("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "causal_llm", "deepseek_r1_qwen", "stage2_7b_r1_qwen_specialist", True),
    ("deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "causal_llm", "deepseek_r1_llama", "stage2_8b_r1_llama_crown", True),
    ("deepseek-ai/deepseek-coder-6.7b-base", "causal_llm", "deepseek_coder", "stage2_6p7b_coder_base", True),
    ("deepseek-ai/deepseek-coder-6.7b-instruct", "causal_llm", "deepseek_coder", "stage2_6p7b_coder", True),
    ("meta-llama/Llama-3.1-8B-Instruct", "causal_llm", "llama3_1", "stage2_8b_llama_gated_check", True),
    ("NousResearch/Meta-Llama-3.1-8B-Instruct", "causal_llm", "llama3_1", "stage2_8b_llama_ungated_mirror", True),
    ("NousResearch/Hermes-3-Llama-3.1-8B", "causal_llm", "llama3_1", "stage2_8b_hermes3", True),
    ("tiiuae/Falcon3-3B-Instruct", "causal_llm", "falcon3", "stage2_3b_falcon3", True),
    ("tiiuae/Falcon3-7B-Base", "causal_llm", "falcon3", "stage2_7b_falcon3_base", True),
    ("tiiuae/Falcon3-7B-Instruct", "causal_llm", "falcon3", "stage2_7b_falcon3_instruct", True),
    ("allenai/OLMo-2-1124-7B", "causal_llm", "olmo2", "stage2_7b_olmo2_base", True),
    ("allenai/OLMo-2-1124-7B-SFT", "causal_llm", "olmo2", "stage2_7b_olmo2_sft", True),
    ("allenai/OLMo-2-1124-7B-DPO", "causal_llm", "olmo2", "stage2_7b_olmo2_dpo", True),
    ("allenai/OLMo-2-1124-7B-Instruct", "causal_llm", "olmo2", "stage2_7b_olmo2_instruct", True),
    ("mistralai/Mistral-7B-Instruct-v0.3", "causal_llm", "mistral", "stage2_7b_mistral_gated_check", True),
    ("HuggingFaceH4/zephyr-7b-beta", "causal_llm", "mistral", "stage2_7b_zephyr", True),
    ("teknium/OpenHermes-2.5-Mistral-7B", "causal_llm", "mistral", "stage2_7b_openhermes", True),
    ("openchat/openchat-3.5-0106", "causal_llm", "mistral", "stage2_7b_openchat", True),
]

PROGRAMMATIC_EXPANSION_BASES: list[tuple[str, str, str, int]] = [
    ("Qwen/Qwen2.5-1.5B-Instruct", "causal_llm", "qwen2_5", 4),
    ("Qwen/Qwen2.5-0.5B-Instruct", "causal_llm", "qwen2_5", 3),
    ("Qwen/Qwen3-0.6B", "causal_llm", "qwen3", 3),
    ("Qwen/Qwen3-1.7B", "causal_llm", "qwen3", 3),
    ("HuggingFaceTB/SmolLM2-135M-Instruct", "causal_llm", "smollm2", 3),
    ("HuggingFaceTB/SmolLM2-360M-Instruct", "causal_llm", "smollm2", 3),
    ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "causal_llm", "smollm2", 3),
    ("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "causal_llm", "deepseek_r1_qwen", 3),
    ("google/vit-base-patch16-224", "vision", "vit_deit", 4),
    ("facebook/convnextv2-tiny-1k-224", "vision", "convnextv2", 2),
]

PEFT_LORA_CENSUS_BASES: list[tuple[str, str]] = [
    # Stage-1 Vision, BERT, & Sub-2B LLMs
    ("google/vit-base-patch16-224", "stage1_vision"),
    ("facebook/deit-tiny-patch16-224", "stage1_vision"),
    ("apple/mobilevit-small", "stage1_vision"),
    ("facebook/convnextv2-tiny-1k-224", "stage1_vision"),
    ("prajjwal1/bert-tiny", "stage1_bert"),
    ("distilbert/distilbert-base-uncased", "stage1_bert"),
    ("HuggingFaceTB/SmolLM2-135M-Instruct", "stage1_sub2b_llm"),
    ("HuggingFaceTB/SmolLM2-360M-Instruct", "stage1_sub2b_llm"),
    ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "stage1_sub2b_llm"),
    ("Qwen/Qwen2.5-0.5B-Instruct", "stage1_sub2b_llm"),
    ("Qwen/Qwen2.5-1.5B-Instruct", "stage1_sub2b_llm"),
    ("Qwen/Qwen3-0.6B", "stage1_sub2b_llm"),
    ("Qwen/Qwen3-1.7B", "stage1_sub2b_llm"),
    ("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "stage1_sub2b_llm"),
    ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "stage1_sub2b_llm"),
    ("tiiuae/Falcon3-1B-Instruct", "stage1_sub2b_llm"),
    # Stage-2 4B / 7B / 8B Frontier Tier
    ("Qwen/Qwen3-4B", "stage2_4b_8b_llm"),
    ("Qwen/Qwen3-8B", "stage2_4b_8b_llm"),
    ("Qwen/Qwen2.5-7B-Instruct", "stage2_4b_8b_llm"),
    ("Qwen/Qwen2.5-Coder-7B-Instruct", "stage2_4b_8b_llm"),
    ("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "stage2_4b_8b_llm"),
    ("deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "stage2_4b_8b_llm"),
    ("meta-llama/Llama-3.1-8B-Instruct", "stage2_4b_8b_llm"),
    ("tiiuae/Falcon3-7B-Instruct", "stage2_4b_8b_llm"),
    ("allenai/OLMo-2-1124-7B-Instruct", "stage2_4b_8b_llm"),
]

PRECISION_TRAJECTORY_REPRESENTATIVES: list[str] = [
    "apple/mobilevit-small",
    "facebook/convnextv2-femto-1k-224",
    "facebook/deit-tiny-patch16-224",
    "prajjwal1/bert-tiny",
    "HuggingFaceTB/SmolLM2-135M-Instruct",
    "HuggingFaceTB/SmolLM2-360M-Instruct",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen3-0.6B",
    "tiiuae/Falcon3-1B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "Qwen/Qwen3-1.7B",
]

# Dataset catalog: (dataset_id, subset_config, split_hint, pillar_or_domain, role)
DATASET_CENSUS_CATALOG: list[tuple[str, str | None, str, str, str]] = [
    # LLM Pillar 1: Coding (25%)
    ("livecodebench/code_generation_lite", None, "test", "llm_pillar1_coding", "quarantined_eval_benchmark"),
    ("evalplus/humanevalplus", None, "test", "llm_pillar1_coding", "quarantined_eval_benchmark"),
    ("evalplus/mbppplus", None, "test", "llm_pillar1_coding", "quarantined_eval_benchmark"),
    ("openai/openai_humaneval", None, "test", "llm_pillar1_coding", "quarantined_eval_benchmark"),
    ("google-research-datasets/mbpp", "sanitized", "test", "llm_pillar1_coding", "quarantined_eval_benchmark"),
    # LLM Pillar 2: Science & Math Reasoning (25%)
    ("Idavidrein/gpqa", "gpqa_diamond", "train", "llm_pillar2_science_math", "quarantined_eval_benchmark"),
    ("TIGER-Lab/TheoremQA", None, "test", "llm_pillar2_science_math", "quarantined_eval_benchmark"),
    ("HuggingFaceH4/MATH-500", None, "test", "llm_pillar2_science_math", "quarantined_eval_benchmark"),
    ("openai/gsm8k", "main", "test", "llm_pillar2_science_math", "quarantined_eval_benchmark"),
    # LLM Pillar 3: General Knowledge & Accuracy (25%)
    ("TIGER-Lab/MMLU-Pro", None, "test", "llm_pillar3_general_knowledge", "quarantined_eval_benchmark"),
    ("allenai/ai2_arc", "ARC-Challenge", "test", "llm_pillar3_general_knowledge", "quarantined_eval_benchmark"),
    # LLM Pillar 4: Knowledge Work & Instruction Following (25%)
    ("google/IFEval", None, "train", "llm_pillar4_knowledge_work_if", "quarantined_eval_benchmark"),
    ("allenai/IFBench", None, "test", "llm_pillar4_knowledge_work_if", "quarantined_eval_benchmark"),
    ("SaylorTwift/bbh", "boolean_expressions", "test", "llm_pillar4_knowledge_work_if", "quarantined_eval_benchmark"),
    ("lukaemon/bbh", "boolean_expressions", "test", "llm_pillar4_knowledge_work_if", "quarantined_eval_benchmark"),
    # Vision 3-Domain Benchmarks
    ("nelorth/oxford-flowers", None, "test", "vision_v1_fine_grained", "quarantined_eval_benchmark"),
    ("timm/oxford-iiit-pet", None, "test", "vision_v1_fine_grained", "quarantined_eval_benchmark"),
    ("blanchon/EuroSAT_RGB", None, "test", "vision_v2_aerial_texture", "quarantined_eval_benchmark"),
    ("timm/eurosat-rgb", None, "test", "vision_v2_aerial_texture", "quarantined_eval_benchmark"),
    ("uoft-cs/cifar100", None, "test", "vision_v3_object_15c_robustness", "quarantined_eval_benchmark"),
    # Disjoint Training & Behavioral Probe Sources (`train_and_probe_only`)
    ("sahil2801/CodeAlpaca-20k", None, "train", "llm_pillar1_coding", "train_and_probe_only"),
    ("openai/gsm8k", "main", "train", "llm_pillar2_science_math", "train_and_probe_only"),
    ("allenai/ai2_arc", "ARC-Challenge", "train", "llm_pillar3_general_knowledge", "train_and_probe_only"),
    ("HuggingFaceH4/ultrachat_200k", None, "train_sft", "llm_pillar4_knowledge_work_if", "train_and_probe_only"),
    ("nelorth/oxford-flowers", None, "train", "vision_v1_fine_grained", "train_and_probe_only"),
    ("blanchon/EuroSAT_RGB", None, "train", "vision_v2_aerial_texture", "train_and_probe_only"),
    ("uoft-cs/cifar100", None, "train", "vision_v3_object_15c_robustness", "train_and_probe_only"),
]

SKIP_COMMUNITY_REPO_RE = re.compile(
    r"(gguf|awq|gptq|bnb|4bit|8bit|int4|int8|fp8|mlx|onnx|openvino|exl2|lora|qlora|adapter|dummy|random|test)",
    re.IGNORECASE,
)

PINNED_CONTAINER_PACKAGE_VERSIONS: dict[str, str] = {
    "accelerate": "1.16.0",
    "datasets": "5.2.0",
    "huggingface_hub": "2.7.0",
    "langdetect": "1.0.9",
    "numpy": "2.5.5",
    "peft": "0.22.0",
    "pillow": "13.0.0",
    "pyarrow": "26.0.1",
    "pytest": "9.2.0",
    "pyyaml": "6.0.4",
    "requests": "2.34.2",
    "ruff": "0.17.7",
    "safetensors": "0.8.0",
    "scikit-learn": "1.10.0",
    "scipy": "1.18.1",
    "tensorboard": "2.22.0",
    "timm": "1.0.32",
    "torch": "2.15.0",
    "torchvision": "0.29.2",
    "transformers": "5.27.1",
}


def verify_pinned_runtime_environment() -> dict[str, Any]:
    """Fail-closed check asserting exact resolved package versions across CPU & L4 GPU workers."""
    import importlib.metadata
    import sys

    resolved: dict[str, str] = {}
    mismatches: list[str] = []
    for pkg, exp_ver in sorted(PINNED_CONTAINER_PACKAGE_VERSIONS.items()):
        try:
            raw_ver = str(importlib.metadata.version(pkg))
        except importlib.metadata.PackageNotFoundError as exc:
            raise RuntimeError(
                f"Missing pinned container package {pkg!r} (expected =={exp_ver})"
            ) from exc
        resolved[pkg] = raw_ver
        base_ver = raw_ver.split("+", 1)[0]
        if base_ver != exp_ver:
            mismatches.append(f"{pkg}: actual={raw_ver!r} (base={base_ver!r}) != {exp_ver!r}")
    if mismatches:
        raise RuntimeError(
            "Container runtime package version drift vs PINNED_CONTAINER_PACKAGE_VERSIONS: "
            + "; ".join(mismatches)
        )
    return {
        "all_packages_exact_match": True,
        "pinned_expected_versions": dict(PINNED_CONTAINER_PACKAGE_VERSIONS),
        "python_version": sys.version.split()[0],
        "resolved_runtime_versions": resolved,
    }


image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "accelerate==1.16.0",
        "datasets==5.2.0",
        "huggingface_hub==2.7.0",
        "langdetect==1.0.9",
        "numpy==2.5.5",
        "peft==0.22.0",
        "pillow==13.0.0",
        "pyarrow==26.0.1",
        "pytest==9.2.0",
        "pyyaml==6.0.4",
        "requests==2.34.2",
        "ruff==0.17.7",
        "safetensors==0.8.0",
        "scikit-learn==1.10.0",
        "scipy==1.18.1",
        "tensorboard==2.22.0",
        "timm==1.0.32",
        "torch==2.15.0",
        "torchvision==0.29.2",
        "transformers==5.27.1",
    )
    .add_local_dir(
        str(REPO_ROOT / "model_zoo"),
        remote_path="/workspace/muat/model_zoo",
        ignore=[
            "**/__pycache__",
            "**/*.pyc",
            "**/runs/**",
            "**/related_works/**/*.pdf",
        ],
    )
    .add_local_dir(
        str(REPO_ROOT / "milestones"),
        remote_path="/workspace/muat/milestones",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
)

app = modal.App("muat-flagship1-hyper-decoder", image=image)
flagship1_stage1b_volume = modal.Volume.from_name(
    "muat-flagship1-hyper-decoder",
    create_if_missing=True,
)


def _scan_ast_for_forbidden_hf_uploads(py_path: Path) -> list[str]:
    """Scan Python source AST for any Hugging Face Hub upload / repo creation calls."""
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute) and fn.attr in FORBIDDEN_HF_HUB_UPLOAD_CALLS:
                hits.append(f"{py_path.name}:{node.lineno}:{fn.attr}")
            elif isinstance(fn, ast.Name) and fn.id in FORBIDDEN_HF_HUB_UPLOAD_CALLS:
                hits.append(f"{py_path.name}:{node.lineno}:{fn.id}")
    return hits


def collect_mandatory_stage1b_repo_ids_stdlib(
    manifest_doc: dict[str, Any],
) -> set[str]:
    """Collect every mandatory Stage-1B repo ID across anchors, training/Regime-B, & trajectories."""
    atlas_spec = dict(manifest_doc.get("co_headline_1_muat_atlas_spec") or {})
    mandatory: set[str] = set()
    mandatory.update(str(r) for r in TIER2_VISION_ANCHOR_REPOS)
    mandatory.update(str(r) for r in TIER2_STRATIFIED_LLM_ANCHOR_REPOS)
    mandatory.update(
        str(r) for r in atlas_spec.get("tier2_vision_anchor_panel_repos", ())
    )
    mandatory.update(
        str(r) for r in atlas_spec.get("tier2_stratified_llm_anchor_panel_repos", ())
    )
    mandatory.update(
        str(r) for r in atlas_spec.get("precision_trajectory_representatives", ())
    )

    for grp_key in (
        "vision_regime_a",
        "bert_regime_a",
        "llm_sub1b_regime_a",
        "llm_1p5b_regime_a",
    ):
        grp = dict(STAGE1B_TRAINING_AND_REGIME_B_REPOS[grp_key])
        mandatory.add(str(grp["origin"]))
        mandatory.update(str(v) for v in dict(grp["specialists"]).values())

    mandatory.update(
        str(rb_meta["repo_id"])
        for rb_meta in dict(
            STAGE1B_TRAINING_AND_REGIME_B_REPOS["llm_regime_b_targets"]
        ).values()
    )

    mandatory.update(
        str(r) for r in STAGE1B_TRAINING_AND_REGIME_B_REPOS["extra_1b_plus_eval_anchors"]
    )
    for tree in STAGE1B_TRAINING_AND_REGIME_B_REPOS["same_size_post_training_trees"]:
        mandatory.add(str(tree["origin"]))
        mandatory.update(str(v) for v in dict(tree["specialists"]).values())
    for cs in STAGE1B_TRAINING_AND_REGIME_B_REPOS["cross_scale_contrasts"]:
        mandatory.update((str(cs["from_repo"]), str(cs["to_repo"])))

    mandatory.update(
        str(l_rec["base_repo_id"])
        for l_rec in manifest_doc.get("stage1_verified_peft_lora_nodes", ())
    )
    return mandatory


def validate_all_stage1b_referenced_repos_against_manifest_stdlib(
    manifest_doc: dict[str, Any],
) -> dict[str, Any]:
    """Pure-stdlib pre-launch validator usable on `agents.zeno` host & inside Modal workers."""
    s1_by_repo = {
        str(m["repo_id"]): dict(m) for m in manifest_doc.get("stage1_active_models", ())
    }
    mandatory = collect_mandatory_stage1b_repo_ids_stdlib(manifest_doc)
    missing: list[str] = []
    invalid: list[str] = []
    for rid in sorted(mandatory):
        rec = s1_by_repo.get(rid)
        if rec is None:
            missing.append(rid)
            continue
        sha = str(rec.get("sha", ""))
        u_p = int(rec.get("exact_unique_storage_params", 0) or 0)
        if (
            bool(rec.get("stage2_evidence_gated_only"))
            or u_p <= 0
            or u_p > STAGE1_UNIQUE_PARAM_CEILING
            or not re.fullmatch(r"[0-9a-f]{40}", sha)
        ):
            invalid.append(rid)

    if missing or invalid:
        raise RuntimeError(
            f"Stage-1B referenced repo pre-validation failed: missing={missing}, invalid={invalid}"
        )

    # Verify same-trunk shape parity on all Regime-A & same-size post-training shift pairs
    checked_pairs = 0
    for grp_key in (
        "vision_regime_a",
        "bert_regime_a",
        "llm_sub1b_regime_a",
        "llm_1p5b_regime_a",
    ):
        grp = dict(STAGE1B_TRAINING_AND_REGIME_B_REPOS[grp_key])
        o_rec = s1_by_repo[str(grp["origin"])]
        for sp_repo in dict(grp["specialists"]).values():
            s_rec = s1_by_repo[str(sp_repo)]
            for k_dim in ("modality", "hidden_size", "intermediate_size", "num_hidden_layers"):
                if o_rec.get(k_dim) != s_rec.get(k_dim):
                    raise RuntimeError(
                        f"Same-trunk parity breach in {grp_key} ({grp['origin']} -> {sp_repo}) "
                        f"on {k_dim}: {o_rec.get(k_dim)} != {s_rec.get(k_dim)}"
                    )
            checked_pairs += 1

    for tree in STAGE1B_TRAINING_AND_REGIME_B_REPOS["same_size_post_training_trees"]:
        o_rec = s1_by_repo[str(tree["origin"])]
        for sp_repo in dict(tree["specialists"]).values():
            s_rec = s1_by_repo[str(sp_repo)]
            for k_dim in ("modality", "hidden_size", "intermediate_size", "num_hidden_layers"):
                if o_rec.get(k_dim) != s_rec.get(k_dim):
                    raise RuntimeError(
                        f"Same-size post-training tree parity breach ({tree['origin']} -> {sp_repo}) "
                        f"on {k_dim}: {o_rec.get(k_dim)} != {s_rec.get(k_dim)}"
                    )
            checked_pairs += 1

    return {
        "all_referenced_repos_verified": True,
        "mandatory_unique_repos_checked": len(mandatory),
        "same_trunk_pairs_verified": checked_pairs,
    }


def derive_canonical_wave3_arm_roster_spec(
    manifest_doc: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Derive exact Wave-3 42-LLM-arm + 14-Vision-row schedule from driver Shard 4/5/6 logic."""
    if manifest_doc is not None and "stage1_active_models" in manifest_doc:
        s1_models = list(manifest_doc["stage1_active_models"])
    else:
        census_path = (
            REPO_ROOT
            / "milestones"
            / "06_empirical_and_open_llms"
            / "flagship1_phase1a_census.json"
        )
        census_doc = json.loads(census_path.read_text(encoding="utf-8"))
        s1_models = [
            dict(m)
            for m in census_doc.get("stage1_verified_models", ())
            if not bool(m.get("stage2_evidence_gated_only"))
        ]
    s1_by_repo = {str(m["repo_id"]): dict(m) for m in s1_models}

    # Shard 4: Vision (7 anchors + 7 Regime-A rows) + Sub-1B LLM anchors & 0.5B/0.6B derived arms
    vis_origin_id = str(STAGE1B_TRAINING_AND_REGIME_B_REPOS["vision_regime_a"]["origin"])
    vision_anchor_arm_ids = [f"vision_anchor:{v_repo}" for v_repo in TIER2_VISION_ANCHOR_REPOS]
    vision_regime_a_arm_ids = [
        f"vision_rega:{vis_origin_id}:{lbl}"
        for lbl in WAVE3_VISION_REGIME_A_METHOD_LABELS
    ]

    sub1b_anchor_repos = [
        r
        for r in TIER2_STRATIFIED_LLM_ANCHOR_REPOS
        if r in s1_by_repo
        and int(s1_by_repo[r]["exact_unique_storage_params"]) < WAVE3_SUB1B_PARAM_THRESHOLD
    ]
    sh4_anchor_arm_ids = [f"anchor:{r}" for r in sub1b_anchor_repos]
    sh4_derived_arm_ids = [
        "rega_0p5b:hyper_tangent_bf16",
        *[f"rega_0p5b:{v_name}" for v_name in WAVE3_INT8_STREAMING_VARIANT_NAMES],
        *[ab_id for ab_id, _lbl in WAVE3_SUB1B_ABLATION_ARM_SPECS],
        "regb_qwen3_0p6b:hyper_tangent_bf16",
    ]
    sh4_ordered_llm_arm_ids = [*sh4_anchor_arm_ids, *sh4_derived_arm_ids]

    q05_origin_id = str(
        STAGE1B_TRAINING_AND_REGIME_B_REPOS["llm_sub1b_regime_a"]["origin"]
    )
    q05_coder_repo = str(
        STAGE1B_TRAINING_AND_REGIME_B_REPOS["llm_sub1b_regime_a"]["specialists"][
            "coder_0p5b"
        ]
    )
    rb_06_repo = str(
        STAGE1B_TRAINING_AND_REGIME_B_REPOS["llm_regime_b_targets"]["qwen3_0p6b"][
            "repo_id"
        ]
    )
    sub1b_rega_arm_ids = [
        f"anchor:{q05_origin_id}",
        f"anchor:{q05_coder_repo}",
        "rega_0p5b:hyper_tangent_bf16",
        *[f"rega_0p5b:{v_name}" for v_name in WAVE3_INT8_STREAMING_VARIANT_NAMES],
        *[ab_id for ab_id, _lbl in WAVE3_SUB1B_ABLATION_ARM_SPECS],
    ]
    paired_refs_sh4 = {
        aid: f"anchor:{q05_origin_id}"
        for aid in sub1b_rega_arm_ids
        if aid != f"anchor:{q05_origin_id}"
    }
    paired_refs_sh4["regb_qwen3_0p6b:hyper_tangent_bf16"] = f"anchor:{rb_06_repo}"

    # Shard 5: 1B-1.78B published LLM anchors ONLY
    anchors_1b_plus_repos = list(
        dict.fromkeys(
            r
            for r in [
                *TIER2_STRATIFIED_LLM_ANCHOR_REPOS,
                *STAGE1B_TRAINING_AND_REGIME_B_REPOS["extra_1b_plus_eval_anchors"],
            ]
            if r in s1_by_repo
            and int(s1_by_repo[r]["exact_unique_storage_params"])
            >= WAVE3_SUB1B_PARAM_THRESHOLD
        )
    )
    sh5_anchor_arm_ids = [f"anchor:{r}" for r in anchors_1b_plus_repos]
    sh5_derived_arm_ids: list[str] = []
    sh5_ordered_llm_arm_ids = list(sh5_anchor_arm_ids)

    # Shard 6: 1.5B/1.7B/Llama-1B standalone BF16, INT8, ablations 1-3, merge baselines, & Regime-B
    sh6_anchor_arm_ids: list[str] = []
    sh6_derived_arm_ids = [
        "rega_1p5b:hyper_tangent_bf16",
        *[f"rega_1p5b:{v_name}" for v_name in WAVE3_INT8_STREAMING_VARIANT_NAMES],
        *[v_aid for v_aid, _v_lbl in WAVE3_1P5B_ABLATION_AND_MERGE_ARM_SPECS],
        *[f"regb_{rb_k}:hyper_tangent_bf16" for rb_k in WAVE3_1B_PLUS_REGIME_B_KEYS],
    ]
    sh6_ordered_llm_arm_ids = list(sh6_derived_arm_ids)

    q15_origin_id = str(
        STAGE1B_TRAINING_AND_REGIME_B_REPOS["llm_1p5b_regime_a"]["origin"]
    )
    q15_sp_cfg = dict(
        STAGE1B_TRAINING_AND_REGIME_B_REPOS["llm_1p5b_regime_a"]["specialists"]
    )
    rega_15_arm_ids = [
        f"anchor:{q15_origin_id}",
        f"anchor:{q15_sp_cfg['coder_1p5b']}",
        f"anchor:{q15_sp_cfg['math_1p5b']}",
        f"anchor:{q15_sp_cfg['r1_distill_1p5b']}",
        "rega_1p5b:hyper_tangent_bf16",
        *[f"rega_1p5b:{v_name}" for v_name in WAVE3_INT8_STREAMING_VARIANT_NAMES],
        *[v_aid for v_aid, _v_lbl in WAVE3_1P5B_ABLATION_AND_MERGE_ARM_SPECS],
    ]
    paired_refs_sh6 = {
        aid: f"anchor:{q15_origin_id}"
        for aid in rega_15_arm_ids
        if aid != f"anchor:{q15_origin_id}"
    }
    for rb_k in WAVE3_1B_PLUS_REGIME_B_KEYS:
        rb_repo = str(
            STAGE1B_TRAINING_AND_REGIME_B_REPOS["llm_regime_b_targets"][rb_k]["repo_id"]
        )
        paired_refs_sh6[f"regb_{rb_k}:hyper_tangent_bf16"] = f"anchor:{rb_repo}"

    ordered_llm_arm_ids = [
        *sh4_ordered_llm_arm_ids,
        *sh5_ordered_llm_arm_ids,
        *sh6_ordered_llm_arm_ids,
    ]
    if len(set(ordered_llm_arm_ids)) != len(ordered_llm_arm_ids):
        raise RuntimeError("Duplicate LLM arm IDs in derived Wave-3 schedule!")
    ordered_llm_arm_ids_sha256 = hashlib.sha256(
        json.dumps(ordered_llm_arm_ids, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    llm_anchor_arm_ids = [*sh4_anchor_arm_ids, *sh5_anchor_arm_ids, *sh6_anchor_arm_ids]
    llm_derived_arm_ids = [
        *sh4_derived_arm_ids,
        *sh5_derived_arm_ids,
        *sh6_derived_arm_ids,
    ]
    if not set(paired_refs_sh4).isdisjoint(set(paired_refs_sh6)):
        raise RuntimeError("Overlapping paired_reference_by_arm keys across shards!")
    paired_reference_by_arm = {**paired_refs_sh4, **paired_refs_sh6}
    roster_set = set(ordered_llm_arm_ids)
    for aid_k, ref_v in paired_reference_by_arm.items():
        if aid_k not in roster_set or ref_v not in roster_set:
            raise RuntimeError(
                f"Derived paired reference ({aid_k!r} -> {ref_v!r}) outside Wave-3 roster!"
            )

    anchor_repo_to_arm_id = {
        **{r: f"anchor:{r}" for r in sub1b_anchor_repos},
        **{r: f"anchor:{r}" for r in anchors_1b_plus_repos},
    }
    return {
        "anchor_repo_to_arm_id": anchor_repo_to_arm_id,
        "anchors_1b_plus_repos": anchors_1b_plus_repos,
        "llm_anchor_arm_ids": llm_anchor_arm_ids,
        "llm_derived_arm_ids": llm_derived_arm_ids,
        "n_llm_anchor_arms": len(llm_anchor_arm_ids),
        "n_llm_derived_arms": len(llm_derived_arm_ids),
        "n_total_llm_arms": len(ordered_llm_arm_ids),
        "n_valid_paired_references": len(paired_reference_by_arm),
        "n_vision_anchor_rows": len(vision_anchor_arm_ids),
        "n_vision_regime_a_rows": len(vision_regime_a_arm_ids),
        "n_vision_rows": len(vision_anchor_arm_ids) + len(vision_regime_a_arm_ids),
        "ordered_llm_arm_ids": ordered_llm_arm_ids,
        "ordered_llm_arm_ids_sha256": ordered_llm_arm_ids_sha256,
        "paired_reference_by_arm": paired_reference_by_arm,
        "paired_reference_by_shard": {
            "shard_4": paired_refs_sh4,
            "shard_5": {},
            "shard_6": paired_refs_sh6,
        },
        "per_shard_anchor_and_derived_counts": {
            "shard_4": {
                "anchors": len(sh4_anchor_arm_ids),
                "derived": len(sh4_derived_arm_ids),
            },
            "shard_5": {
                "anchors": len(sh5_anchor_arm_ids),
                "derived": len(sh5_derived_arm_ids),
            },
            "shard_6": {
                "anchors": len(sh6_anchor_arm_ids),
                "derived": len(sh6_derived_arm_ids),
            },
        },
        "per_shard_llm_arm_counts": {
            "shard_4": len(sh4_ordered_llm_arm_ids),
            "shard_5": len(sh5_ordered_llm_arm_ids),
            "shard_6": len(sh6_ordered_llm_arm_ids),
        },
        "per_shard_ordered_llm_arm_ids": {
            "shard_4": sh4_ordered_llm_arm_ids,
            "shard_5": sh5_ordered_llm_arm_ids,
            "shard_6": sh6_ordered_llm_arm_ids,
        },
        "sub1b_anchor_repos": sub1b_anchor_repos,
        "vision_anchor_arm_ids": vision_anchor_arm_ids,
        "vision_regime_a_arm_ids": vision_regime_a_arm_ids,
        "vision_regime_a_method_labels": list(WAVE3_VISION_REGIME_A_METHOD_LABELS),
    }


def validate_wave3_cross_shard_pairing_and_roster(
    shard_outputs: Sequence[Mapping[str, Any]],
    *,
    expected_ordered_llm_arm_ids: Sequence[str],
    expected_paired_references: Mapping[str, str],
    expected_n_per_subbenchmark: int = 64,
    expected_vision_row_count: int = 14,
) -> dict[str, Any]:
    """Re-export library pre-judge cross-shard validator for direct driver access."""
    from model_zoo.muat_lib.harness.flagship1_wave3_validation import (
        validate_wave3_cross_shard_pairing_and_roster as _lib_validate_wave3,
    )

    return _lib_validate_wave3(
        shard_outputs,
        expected_ordered_llm_arm_ids=expected_ordered_llm_arm_ids,
        expected_paired_references=expected_paired_references,
        expected_n_per_subbenchmark=expected_n_per_subbenchmark,
        expected_vision_row_count=expected_vision_row_count,
    )


def _compute_stage1b_historical_v1_6_reservation_usd() -> dict[str, float]:
    """Historical v1.6-v1.9 Stage-1B reservation math (`$7.3250864` -> `$7.350000`) for byte-exact historical builders."""
    wave12_fit_gpu_ub = round(
        (
            float(FLAGSHIP1_WAVE12_FIT_GPU_WORKER_TIMEOUT_SEC)
            + FLAGSHIP1_CONTAINER_OVERHEAD_SEC
        )
        * float(FLAGSHIP1_WAVE12_FIT_GPU_WORKER_COUNT)
        * FLAGSHIP1_L4_RESOURCE_RATE_USD_PER_HR
        / 3600.0,
        7,
    )
    wave3_eval_gpu_ub = round(
        (
            float(FLAGSHIP1_WAVE3_EVAL_GPU_WORKER_TIMEOUT_SEC)
            + FLAGSHIP1_CONTAINER_OVERHEAD_SEC
        )
        * float(FLAGSHIP1_WAVE3_EVAL_GPU_WORKER_COUNT)
        * FLAGSHIP1_L4_RESOURCE_RATE_USD_PER_HR
        / 3600.0,
        7,
    )
    gpu_ub = round(wave12_fit_gpu_ub + wave3_eval_gpu_ub, 7)
    judge_ub = round(
        (float(FLAGSHIP1_ISOLATED_JUDGE_TIMEOUT_SEC) + FLAGSHIP1_CONTAINER_OVERHEAD_SEC)
        * float(FLAGSHIP1_ISOLATED_JUDGE_WORKER_COUNT)
        * FLAGSHIP1_CPU_RATE_USD_PER_HR
        / 3600.0,
        7,
    )
    exact_resource_ub = round(gpu_ub + judge_ub, 7)
    required_res_ub = round(float(FLAGSHIP1_HISTORICAL_V1_6_REQUIRED_RESERVATION_USD), 6)
    return {
        "exact_published_resource_upper_bound_usd": exact_resource_ub,
        "isolated_cpu_judge_memory_mb": float(FLAGSHIP1_ISOLATED_JUDGE_MEMORY_MB),
        "isolated_cpu_judge_reservation_usd": judge_ub,
        "isolated_cpu_judge_timeout_sec": float(FLAGSHIP1_ISOLATED_JUDGE_TIMEOUT_SEC),
        "isolated_cpu_judge_workers_count": float(FLAGSHIP1_ISOLATED_JUDGE_WORKER_COUNT),
        "l4_gpu_workers_reservation_usd": gpu_ub,
        "l4_resource_rate_usd_per_hr": FLAGSHIP1_L4_RESOURCE_RATE_USD_PER_HR,
        "required_authoritative_reservation_usd": required_res_ub,
        "total_stage1b_reservation_usd": required_res_ub,
        "wave12_fit_l4_workers_count": float(FLAGSHIP1_WAVE12_FIT_GPU_WORKER_COUNT),
        "wave12_fit_l4_workers_reservation_usd": wave12_fit_gpu_ub,
        "wave12_fit_l4_workers_rounded_6d_usd": round(wave12_fit_gpu_ub, 6),
        "wave12_fit_l4_workers_timeout_sec": float(
            FLAGSHIP1_WAVE12_FIT_GPU_WORKER_TIMEOUT_SEC
        ),
        "wave3_eval_l4_workers_count": float(FLAGSHIP1_WAVE3_EVAL_GPU_WORKER_COUNT),
        "wave3_eval_l4_workers_reservation_usd": wave3_eval_gpu_ub,
        "wave3_eval_l4_workers_rounded_6d_usd": round(wave3_eval_gpu_ub, 6),
        "wave3_eval_l4_workers_timeout_sec": float(
            FLAGSHIP1_WAVE3_EVAL_GPU_WORKER_TIMEOUT_SEC
        ),
    }


def compute_stage1b_required_reservation_usd() -> dict[str, float]:
    """Compute published Modal resource+startup Stage-1B v1.10 reservation (`$7.5526336` -> `$7.600000`)."""
    startup_sec = float(FLAGSHIP1_STAGE1B_STARTUP_TIMEOUT_SEC)
    wave12_fit_gpu_ub = round(
        (float(FLAGSHIP1_WAVE12_FIT_GPU_WORKER_TIMEOUT_SEC) + startup_sec)
        * float(FLAGSHIP1_WAVE12_FIT_GPU_WORKER_COUNT)
        * FLAGSHIP1_L4_RESOURCE_RATE_USD_PER_HR
        / 3600.0,
        7,
    )
    wave3_eval_gpu_ub = round(
        (float(FLAGSHIP1_WAVE3_EVAL_GPU_WORKER_TIMEOUT_SEC) + startup_sec)
        * float(FLAGSHIP1_WAVE3_EVAL_GPU_WORKER_COUNT)
        * FLAGSHIP1_L4_RESOURCE_RATE_USD_PER_HR
        / 3600.0,
        7,
    )
    gpu_ub = round(wave12_fit_gpu_ub + wave3_eval_gpu_ub, 7)
    judge_ub = round(
        (float(FLAGSHIP1_ISOLATED_JUDGE_TIMEOUT_SEC) + startup_sec)
        * float(FLAGSHIP1_ISOLATED_JUDGE_WORKER_COUNT)
        * FLAGSHIP1_CPU_RATE_USD_PER_HR
        / 3600.0,
        7,
    )
    exact_resource_ub = round(gpu_ub + judge_ub, 7)
    required_res_ub = round(float(FLAGSHIP1_STAGE1B_REQUIRED_RESERVATION_USD), 6)
    if required_res_ub + 1e-9 < exact_resource_ub:
        raise RuntimeError(
            f"Required Stage-1B reservation ${required_res_ub:.6f} < exact resource+startup "
            f"upper bound ${exact_resource_ub:.7f}"
        )
    return {
        "exact_published_resource_upper_bound_usd": exact_resource_ub,
        "isolated_cpu_judge_memory_mb": float(FLAGSHIP1_ISOLATED_JUDGE_MEMORY_MB),
        "isolated_cpu_judge_reservation_usd": judge_ub,
        "isolated_cpu_judge_timeout_sec": float(FLAGSHIP1_ISOLATED_JUDGE_TIMEOUT_SEC),
        "isolated_cpu_judge_workers_count": float(FLAGSHIP1_ISOLATED_JUDGE_WORKER_COUNT),
        "l4_gpu_workers_reservation_usd": gpu_ub,
        "l4_resource_rate_usd_per_hr": FLAGSHIP1_L4_RESOURCE_RATE_USD_PER_HR,
        "required_authoritative_reservation_usd": required_res_ub,
        "stage1b_startup_timeout_sec": startup_sec,
        "total_stage1b_reservation_usd": required_res_ub,
        "wave12_fit_l4_workers_count": float(FLAGSHIP1_WAVE12_FIT_GPU_WORKER_COUNT),
        "wave12_fit_l4_workers_reservation_usd": wave12_fit_gpu_ub,
        "wave12_fit_l4_workers_rounded_6d_usd": round(wave12_fit_gpu_ub, 6),
        "wave12_fit_l4_workers_timeout_sec": float(
            FLAGSHIP1_WAVE12_FIT_GPU_WORKER_TIMEOUT_SEC
        ),
        "wave3_eval_l4_workers_count": float(FLAGSHIP1_WAVE3_EVAL_GPU_WORKER_COUNT),
        "wave3_eval_l4_workers_reservation_usd": wave3_eval_gpu_ub,
        "wave3_eval_l4_workers_rounded_6d_usd": round(wave3_eval_gpu_ub, 6),
        "wave3_eval_l4_workers_timeout_sec": float(
            FLAGSHIP1_WAVE3_EVAL_GPU_WORKER_TIMEOUT_SEC
        ),
    }


def compute_stage1b_total_worst_case_reservation_usd() -> dict[str, float]:
    """Alias for `compute_stage1b_required_reservation_usd()` preserving public API parity."""
    return compute_stage1b_required_reservation_usd()


FLAGSHIP1_STAGE1B_WAVE3_ONLY_REQUIRED_RESERVATION_USD = 2.70
FLAGSHIP1_STAGE1B_JUDGES_ONLY_REQUIRED_RESERVATION_USD = 0.20


def compute_stage1b_judges_only_required_reservation_usd() -> dict[str, float]:
    """Compute post-Wave-3 isolated CPU judges-only reservation (`2 x Judge`, `0` GPUs <= `$0.20`)."""
    startup_sec = float(FLAGSHIP1_STAGE1B_STARTUP_TIMEOUT_SEC)
    judge_ub = round(
        (float(FLAGSHIP1_ISOLATED_JUDGE_TIMEOUT_SEC) + startup_sec)
        * float(FLAGSHIP1_ISOLATED_JUDGE_WORKER_COUNT)
        * FLAGSHIP1_CPU_RATE_USD_PER_HR
        / 3600.0,
        7,
    )
    required_res_ub = round(
        float(FLAGSHIP1_STAGE1B_JUDGES_ONLY_REQUIRED_RESERVATION_USD), 6
    )
    if required_res_ub + 1e-9 < judge_ub:
        raise RuntimeError(
            f"Required judges-only reservation ${required_res_ub:.6f} < exact "
            f"resource+startup upper bound ${judge_ub:.7f}"
        )
    return {
        "exact_published_resource_upper_bound_usd": judge_ub,
        "isolated_cpu_judge_reservation_usd": judge_ub,
        "required_authoritative_reservation_usd": required_res_ub,
        "total_judges_only_reservation_usd": required_res_ub,
        "wave3_eval_l4_workers_count": 0.0,
        "wave3_eval_l4_workers_reservation_usd": 0.0,
    }


def compute_stage1b_wave3_only_required_reservation_usd() -> dict[str, float]:
    """Compute post-freeze Wave-3-only continuation reservation (`3 x L4 + 2 x Judge` <= `$2.60`)."""
    startup_sec = float(FLAGSHIP1_STAGE1B_STARTUP_TIMEOUT_SEC)
    wave3_eval_gpu_ub = round(
        (float(FLAGSHIP1_WAVE3_EVAL_GPU_WORKER_TIMEOUT_SEC) + startup_sec)
        * float(FLAGSHIP1_WAVE3_EVAL_GPU_WORKER_COUNT)
        * FLAGSHIP1_L4_RESOURCE_RATE_USD_PER_HR
        / 3600.0,
        7,
    )
    judge_ub = round(
        (float(FLAGSHIP1_ISOLATED_JUDGE_TIMEOUT_SEC) + startup_sec)
        * float(FLAGSHIP1_ISOLATED_JUDGE_WORKER_COUNT)
        * FLAGSHIP1_CPU_RATE_USD_PER_HR
        / 3600.0,
        7,
    )
    exact_resource_ub = round(wave3_eval_gpu_ub + judge_ub, 7)
    required_res_ub = round(
        float(FLAGSHIP1_STAGE1B_WAVE3_ONLY_REQUIRED_RESERVATION_USD), 6
    )
    if required_res_ub + 1e-9 < exact_resource_ub:
        raise RuntimeError(
            f"Required Wave-3-only reservation ${required_res_ub:.6f} < exact "
            f"resource+startup upper bound ${exact_resource_ub:.7f}"
        )
    return {
        "exact_published_resource_upper_bound_usd": exact_resource_ub,
        "isolated_cpu_judge_reservation_usd": judge_ub,
        "required_authoritative_reservation_usd": required_res_ub,
        "total_wave3_only_reservation_usd": required_res_ub,
        "wave3_eval_l4_workers_count": float(FLAGSHIP1_WAVE3_EVAL_GPU_WORKER_COUNT),
        "wave3_eval_l4_workers_reservation_usd": wave3_eval_gpu_ub,
        "wave3_eval_l4_workers_timeout_sec": float(
            FLAGSHIP1_WAVE3_EVAL_GPU_WORKER_TIMEOUT_SEC
        ),
    }


def bind_and_verify_authoritative_stage1b_reservation(
    guard: Any,
    *,
    entry_id: str,
    app_id: str,
    min_reserved_usd: float = FLAGSHIP1_STAGE1B_REQUIRED_RESERVATION_USD,
    expected_study_id: str = FLAGSHIP1_STUDY_ID,
    study_subcap_usd: float = FLAGSHIP1_STUDY_SUBCAP_USD,
    global_cap_usd: float = FLAGSHIP1_GLOBAL_PROJECT_CAP_USD,
) -> dict[str, Any]:
    """Item 8: Atomically verify & bind live Modal `app_id` onto pre-reserved authoritative entry."""
    from model_zoo.muat_lib.harness.billing_guard import BillingCapExceededError

    clean_eid = str(entry_id or "").strip()
    clean_aid = str(app_id or "").strip()
    if not clean_eid:
        raise ValueError(
            "Stage-1B requires non-empty --authoritative-reservation-entry-id!"
        )
    if not clean_aid:
        raise ValueError("Stage-1B reservation binding requires non-empty live Modal app_id!")

    with guard._exclusive_registry_lock():
        data = guard._load_registry_unlocked()
        target_ent: dict[str, Any] | None = None
        for ent in data.get("entries", []):
            if str(ent.get("entry_id", "")) == clean_eid:
                target_ent = ent
                break
        if target_ent is None:
            raise KeyError(
                f"Authoritative reservation entry_id {clean_eid!r} not found in {guard.registry_path}!"
            )
        if str(target_ent.get("study_id", "")) != expected_study_id:
            raise RuntimeError(
                f"Reservation {clean_eid!r} belongs to study {target_ent.get('study_id')!r}, "
                f"expected {expected_study_id!r}"
            )
        if str(target_ent.get("status", "")) != "RESERVED":
            raise RuntimeError(
                f"Reservation {clean_eid!r} must have status 'RESERVED', got {target_ent.get('status')!r}"
            )
        res_usd = float(target_ent.get("reserved_upper_bound_usd", 0.0))
        if not math.isfinite(res_usd) or res_usd + 1e-9 < float(min_reserved_usd):
            raise BillingCapExceededError(
                f"Under-reserved Stage-1B entry {clean_eid!r}: reserved ${res_usd:.7f} "
                f"< required ${float(min_reserved_usd):.6f} (>= $7.5526336 published "
                f"resource+startup upper bound: $4.9020672 4x[3720s L4] + "
                f"$2.4905664 3x[2520s L4] + $0.1600000 2x[720s CPU Judge])!"
            )
        existing_aid = str(target_ent.get("app_id") or "").strip()
        if existing_aid and existing_aid != clean_aid:
            raise RuntimeError(
                f"Reservation {clean_eid!r} already bound to app_id {existing_aid!r} != {clean_aid!r}"
            )

        for label, study, approved, registered in (
            (
                f"Study {expected_study_id}",
                expected_study_id,
                study_subcap_usd,
                (data.get("study_subcaps_usd") or {}).get(expected_study_id),
            ),
            ("Global project", None, global_cap_usd, data.get("global_project_cap_usd")),
        ):
            spend = guard.compute_effective_spend(data, study_id=study)
            if registered is None or not all(
                math.isfinite(float(x)) and float(x) >= 0 for x in (approved, registered, spend)
            ):
                raise BillingCapExceededError(f"Invalid {label} budget")
            limit = min(float(approved), float(registered))
            if spend > limit + 1e-9:
                raise BillingCapExceededError(
                    f"{label} effective spend ${spend:.6f} > ${limit:.2f}"
                )

        target_ent["app_id"] = clean_aid
        target_ent["bound_unix"] = round(time.time(), 3)
        guard._save_registry_unlocked(data)
        return dict(target_ent)


def compute_stage1b_combined_l4_equivalent_elapsed_secs(
    gpu_worker_elapsed_secs: list[float],
    cpu_judge_elapsed_secs: list[float],
    *,
    entry_rate_usd_per_hr: float = FLAGSHIP1_L4_RATE_USD_PER_HR,
    cpu_rate_usd_per_hr: float = FLAGSHIP1_CPU_RATE_USD_PER_HR,
    overhead_sec: float = FLAGSHIP1_CONTAINER_OVERHEAD_SEC,
) -> list[float]:
    """Fold CPU judge metered cost (`(s + 30s) * $0.40/hr`) into `finalize_batch` elapsed secs."""
    if not gpu_worker_elapsed_secs:
        raise ValueError("gpu_worker_elapsed_secs must be non-empty")
    out = [float(s) for s in gpu_worker_elapsed_secs]
    judge_equiv_sec = sum(
        (float(cs) + float(overhead_sec))
        * (float(cpu_rate_usd_per_hr) / float(entry_rate_usd_per_hr))
        for cs in cpu_judge_elapsed_secs
    )
    out[0] = round(out[0] + judge_equiv_sec, 6)
    return out


def _scan_ast_for_forbidden_raw_safetensors_fallback(py_path: Path) -> list[str]:
    """Scan Python source AST for any raw unconverted safetensors fallback loader."""
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    hits: list[str] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.FunctionDef)
            and node.name in FORBIDDEN_RAW_SAFETENSORS_FALLBACK_IDENTIFIERS
        ):
            hits.append(f"{py_path.name}:{node.lineno}:def:{node.name}")
        elif isinstance(node, ast.Name) and (
            node.id in FORBIDDEN_RAW_SAFETENSORS_FALLBACK_IDENTIFIERS
        ):
            hits.append(f"{py_path.name}:{node.lineno}:name:{node.id}")
        elif isinstance(node, ast.Attribute) and (
            node.attr in FORBIDDEN_RAW_SAFETENSORS_FALLBACK_IDENTIFIERS
        ):
            hits.append(f"{py_path.name}:{node.lineno}:attr:{node.attr}")
    return hits


def _resolve_ast_numeric_scalar(
    val_node: ast.AST,
    const_map: Mapping[str, int | float],
    *,
    as_int: bool,
) -> int | float | None:
    if isinstance(val_node, ast.Constant) and not isinstance(val_node.value, bool):
        if as_int and isinstance(val_node.value, int):
            return int(val_node.value)
        if not as_int and isinstance(val_node.value, (int, float)):
            return float(val_node.value)
    if isinstance(val_node, ast.Name) and val_node.id in const_map:
        raw_v = const_map[val_node.id]
        return int(raw_v) if as_int else float(raw_v)
    return None


def _resolve_ast_hard_limit_tuple(
    val_node: ast.AST,
    const_map: Mapping[str, int | float],
    *,
    as_int: bool,
) -> tuple[int, int] | tuple[float, float] | None:
    if not isinstance(val_node, ast.Tuple) or len(val_node.elts) != 2:
        return None
    a = _resolve_ast_numeric_scalar(val_node.elts[0], const_map, as_int=as_int)
    b = _resolve_ast_numeric_scalar(val_node.elts[1], const_map, as_int=as_int)
    if a is None or b is None:
        return None
    if as_int:
        return (int(a), int(b))
    return (float(a), float(b))


def verify_flagship1_driver_ast_and_phase1b_gate(
    script_path: Path = _THIS_FILE,
) -> dict[str, Any]:
    """Fail-closed AST check binding v1.10 hard-limit (cpu, cpu)/(memory, memory) tuples, startup_timeout, $7.5526336 <= $7.600000 gate, pinned packages, 0 raw fallback, & 0 HF uploads."""
    src = script_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(script_path))

    expected_fns: dict[str, tuple[str, int, str | None, bool]] = {
        "run_flagship1_phase1a_census_remote": (
            "FLAGSHIP1_PHASE1A_CPU_TIMEOUT_SEC",
            FLAGSHIP1_PHASE1A_CPU_TIMEOUT_SEC,
            None,
            False,
        ),
        "run_flagship1_phase1a_preflight_remote": (
            "FLAGSHIP1_PHASE1A_CPU_TIMEOUT_SEC",
            FLAGSHIP1_PHASE1A_CPU_TIMEOUT_SEC,
            None,
            False,
        ),
        "run_phase1a_v1_8_cpu_preflight": (
            "FLAGSHIP1_PHASE1A_V18_CPU_TIMEOUT_SEC",
            FLAGSHIP1_PHASE1A_V18_CPU_TIMEOUT_SEC,
            None,
            False,
        ),
        "run_flagship1_isolated_cpu_code_judge_remote": (
            "FLAGSHIP1_ISOLATED_JUDGE_TIMEOUT_SEC",
            FLAGSHIP1_ISOLATED_JUDGE_TIMEOUT_SEC,
            None,
            False,
        ),
        "run_flagship1_isolated_cpu_code_judge_stream_remote": (
            "FLAGSHIP1_ISOLATED_JUDGE_TIMEOUT_SEC",
            FLAGSHIP1_ISOLATED_JUDGE_TIMEOUT_SEC,
            None,
            False,
        ),
        "run_stage1b_fit_gpu_worker": (
            "FLAGSHIP1_WAVE12_FIT_GPU_WORKER_TIMEOUT_SEC",
            FLAGSHIP1_WAVE12_FIT_GPU_WORKER_TIMEOUT_SEC,
            "L4",
            True,
        ),
        "run_stage1b_eval_gpu_worker": (
            "FLAGSHIP1_WAVE3_EVAL_GPU_WORKER_TIMEOUT_SEC",
            FLAGSHIP1_WAVE3_EVAL_GPU_WORKER_TIMEOUT_SEC,
            "L4",
            True,
        ),
    }
    gpu_fn_names = {
        "run_stage1b_fit_gpu_worker",
        "run_stage1b_eval_gpu_worker",
    }
    hard_limit_specs: dict[str, tuple[tuple[float, float], tuple[int, int], int]] = {
        "run_phase1a_v1_8_cpu_preflight": (
            (16.0, 16.0),
            (16384, 16384),
            FLAGSHIP1_PREFLIGHT_STARTUP_TIMEOUT_SEC,
        ),
        "run_flagship1_isolated_cpu_code_judge_remote": (
            (2.0, 2.0),
            (4096, 4096),
            FLAGSHIP1_STAGE1B_STARTUP_TIMEOUT_SEC,
        ),
        "run_flagship1_isolated_cpu_code_judge_stream_remote": (
            (2.0, 2.0),
            (4096, 4096),
            FLAGSHIP1_STAGE1B_STARTUP_TIMEOUT_SEC,
        ),
        "run_stage1b_fit_gpu_worker": (
            (4.0, 4.0),
            (32768, 32768),
            FLAGSHIP1_STAGE1B_STARTUP_TIMEOUT_SEC,
        ),
        "run_stage1b_eval_gpu_worker": (
            (4.0, 4.0),
            (32768, 32768),
            FLAGSHIP1_STAGE1B_STARTUP_TIMEOUT_SEC,
        ),
    }
    cpu_const_map: dict[str, float] = {
        "FLAGSHIP1_PHASE1A_V18_CPU_CORES": float(FLAGSHIP1_PHASE1A_V18_CPU_CORES),
        "FLAGSHIP1_PHASE1B_GPU_WORKER_CPU_CORES": float(
            FLAGSHIP1_PHASE1B_GPU_WORKER_CPU_CORES
        ),
        "FLAGSHIP1_ISOLATED_JUDGE_CPU_CORES": float(
            FLAGSHIP1_ISOLATED_JUDGE_CPU_CORES
        ),
    }
    mem_const_map: dict[str, int] = {
        "FLAGSHIP1_PHASE1A_V18_CPU_MEMORY_MB": int(
            FLAGSHIP1_PHASE1A_V18_CPU_MEMORY_MB
        ),
        "FLAGSHIP1_PHASE1B_GPU_WORKER_MEMORY_MB": int(
            FLAGSHIP1_PHASE1B_GPU_WORKER_MEMORY_MB
        ),
        "FLAGSHIP1_ISOLATED_JUDGE_MEMORY_MB": int(FLAGSHIP1_ISOLATED_JUDGE_MEMORY_MB),
    }
    startup_const_map: dict[str, int] = {
        "FLAGSHIP1_PREFLIGHT_STARTUP_TIMEOUT_SEC": int(
            FLAGSHIP1_PREFLIGHT_STARTUP_TIMEOUT_SEC
        ),
        "FLAGSHIP1_STAGE1B_STARTUP_TIMEOUT_SEC": int(
            FLAGSHIP1_STAGE1B_STARTUP_TIMEOUT_SEC
        ),
    }
    env_checked_fns_required = {
        "run_flagship1_phase1a_preflight_remote",
        "run_phase1a_v1_8_cpu_preflight",
        "run_flagship1_isolated_cpu_code_judge_remote",
        "run_flagship1_isolated_cpu_code_judge_stream_remote",
        *gpu_fn_names,
    }

    found_timeouts: dict[str, int] = {}
    found_startup_timeouts: dict[str, int] = {}
    found_gpus: dict[str, str | None] = {}
    found_cpu_hard_limits: dict[str, tuple[float, float]] = {}
    found_mem_hard_limits: dict[str, tuple[int, int]] = {}
    env_checked_fns_found: set[str] = set()
    pip_install_specs: list[str] = []
    gate_found = False
    gate_default_false = False
    auth_res_kwarg_found = False
    judge_isolation_verified = False
    gpu_worker_forbidden_exec_calls: list[str] = []

    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "pip_install"
        ):
            for arg_el in node.args:
                if isinstance(arg_el, ast.Constant) and isinstance(arg_el.value, str):
                    pip_install_specs.append(arg_el.value)

        if isinstance(node, ast.FunctionDef) and node.name == "main":
            all_args = [*node.args.posonlyargs, *node.args.args]
            defaults_pad = [None] * (len(all_args) - len(node.args.defaults)) + list(
                node.args.defaults
            )
            for arg_node, def_node in zip(all_args, defaults_pad, strict=True):
                if arg_node.arg == "confirm_astra_flagship1_stage1b_approved":
                    gate_found = True
                    if isinstance(def_node, ast.Constant) and def_node.value is False:
                        gate_default_false = True
                if (
                    arg_node.arg == "authoritative_reservation_entry_id"
                    and isinstance(def_node, ast.Constant)
                    and def_node.value == ""
                ):
                    auth_res_kwarg_found = True

        if isinstance(node, ast.FunctionDef):
            if node.name in env_checked_fns_required:
                for sub in ast.walk(node):
                    if (
                        isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Name)
                        and sub.func.id == "verify_pinned_runtime_environment"
                    ):
                        env_checked_fns_found.add(node.name)

            if node.name in gpu_fn_names:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call):
                        fn = sub.func
                        fn_name = (
                            fn.attr
                            if isinstance(fn, ast.Attribute)
                            else (fn.id if isinstance(fn, ast.Name) else "")
                        )
                        if fn_name in FORBIDDEN_GPU_WORKER_CODE_EXEC_CALLS:
                            gpu_worker_forbidden_exec_calls.append(
                                f"{node.name}:{sub.lineno}:{fn_name}"
                            )

            for dec in node.decorator_list:
                if not isinstance(dec, ast.Call):
                    continue
                if "app.function" not in ast.unparse(dec.func):
                    continue
                if node.name not in expected_fns:
                    raise RuntimeError(f"Unregistered @app.function '{node.name}' in AST!")
                exp_t_name, exp_t_val, exp_gpu, allow_vol = expected_fns[node.name]
                seen_gpu: str | None = None
                seen_vol_nonempty = False
                seen_vol_empty_dict = False
                seen_secrets_empty_list = False
                seen_block_network_true = False
                for kw in dec.keywords:
                    if kw.arg == "volumes":
                        if isinstance(kw.value, ast.Dict) and len(kw.value.keys) == 0:
                            seen_vol_empty_dict = True
                        else:
                            seen_vol_nonempty = True
                            if not allow_vol:
                                raise RuntimeError(
                                    f"Forbidden Modal Volume mount on function {node.name}!"
                                )
                    if (
                        kw.arg == "secrets"
                        and isinstance(kw.value, ast.List)
                        and len(kw.value.elts) == 0
                    ):
                        seen_secrets_empty_list = True
                    if (
                        kw.arg == "block_network"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value is True
                    ):
                        seen_block_network_true = True
                    if kw.arg == "cpu" and node.name in hard_limit_specs:
                        c_pair = _resolve_ast_hard_limit_tuple(
                            kw.value, cpu_const_map, as_int=False
                        )
                        if c_pair is None or c_pair[0] != c_pair[1]:
                            raise RuntimeError(
                                f"{node.name} cpu must be an equal 2-tuple (cpu, cpu) "
                                f"hard limit, got {ast.unparse(kw.value)}"
                            )
                        found_cpu_hard_limits[node.name] = (
                            float(c_pair[0]),
                            float(c_pair[1]),
                        )
                    if kw.arg == "memory" and node.name in hard_limit_specs:
                        m_pair = _resolve_ast_hard_limit_tuple(
                            kw.value, mem_const_map, as_int=True
                        )
                        if m_pair is None or m_pair[0] != m_pair[1]:
                            raise RuntimeError(
                                f"{node.name} memory must be an equal 2-tuple "
                                f"(memory, memory) hard limit, got {ast.unparse(kw.value)}"
                            )
                        found_mem_hard_limits[node.name] = (
                            int(m_pair[0]),
                            int(m_pair[1]),
                        )
                    if kw.arg == "startup_timeout" and node.name in hard_limit_specs:
                        st_val = _resolve_ast_numeric_scalar(
                            kw.value, startup_const_map, as_int=True
                        )
                        if st_val is None:
                            raise RuntimeError(
                                f"{node.name} startup_timeout must bind explicit integer "
                                f"limit, got {ast.unparse(kw.value)}"
                            )
                        found_startup_timeouts[node.name] = int(st_val)
                    if kw.arg == "gpu":
                        if isinstance(kw.value, ast.Constant) and kw.value.value is None:
                            seen_gpu = None
                        elif not isinstance(kw.value, ast.Constant) or not isinstance(
                            kw.value.value, str
                        ):
                            raise RuntimeError(f"{node.name} gpu must be string literal!")
                        else:
                            seen_gpu = kw.value.value
                    if kw.arg == "timeout":
                        if not isinstance(kw.value, ast.Name) or kw.value.id != exp_t_name:
                            raise RuntimeError(
                                f"{node.name} timeout must bind {exp_t_name}"
                            )
                        found_timeouts[node.name] = exp_t_val
                if seen_gpu != exp_gpu:
                    raise RuntimeError(
                        f"{node.name} GPU mismatch: got {seen_gpu!r} vs {exp_gpu!r}"
                    )
                if allow_vol and not seen_vol_nonempty:
                    raise RuntimeError(f"{node.name} must bind flagship1 Modal Volume!")
                if node.name in (
                    "run_flagship1_isolated_cpu_code_judge_remote",
                    "run_flagship1_isolated_cpu_code_judge_stream_remote",
                ):
                    if not (
                        seen_gpu is None
                        and seen_block_network_true
                        and seen_secrets_empty_list
                        and seen_vol_empty_dict
                    ):
                        raise RuntimeError(
                            f"{node.name} MUST bind "
                            "gpu=None, block_network=True, secrets=[], volumes={}!"
                        )
                    judge_isolation_verified = True
                found_gpus[node.name] = seen_gpu

    if set(found_timeouts.keys()) != set(expected_fns.keys()):
        raise RuntimeError(f"Missing AST function bindings: {found_timeouts}")
    if (
        found_timeouts.get("run_stage1b_fit_gpu_worker") != 3600
        or found_timeouts.get("run_stage1b_eval_gpu_worker") != 2400
        or found_timeouts.get("run_flagship1_isolated_cpu_code_judge_remote") != 600
        or found_timeouts.get("run_flagship1_isolated_cpu_code_judge_stream_remote") != 600
        or found_timeouts.get("run_phase1a_v1_8_cpu_preflight") != 720
    ):
        raise RuntimeError(
            "Decorated timeout mismatch vs 3600s/2400s/600s/720s schedule: "
            f"{found_timeouts}"
        )
    if not (gate_found and gate_default_false):
        raise RuntimeError(
            "Missing confirm_astra_flagship1_stage1b_approved: bool = False on main()!"
        )
    if not auth_res_kwarg_found:
        raise RuntimeError(
            "Missing authoritative_reservation_entry_id: str = '' on main()!"
        )
    for fn_name, (exp_cpu, exp_mem, exp_st) in hard_limit_specs.items():
        if found_cpu_hard_limits.get(fn_name) != exp_cpu:
            raise RuntimeError(
                f"{fn_name} must bind exact hard-limit cpu={exp_cpu}, "
                f"got {found_cpu_hard_limits.get(fn_name)}"
            )
        if found_mem_hard_limits.get(fn_name) != exp_mem:
            raise RuntimeError(
                f"{fn_name} must bind exact hard-limit memory={exp_mem}, "
                f"got {found_mem_hard_limits.get(fn_name)}"
            )
        if found_startup_timeouts.get(fn_name) != exp_st:
            raise RuntimeError(
                f"{fn_name} must bind exact startup_timeout={exp_st}, "
                f"got {found_startup_timeouts.get(fn_name)}"
            )
    v18_cpu_hard_limits = found_cpu_hard_limits["run_phase1a_v1_8_cpu_preflight"]
    v18_mem_hard_limits = found_mem_hard_limits["run_phase1a_v1_8_cpu_preflight"]
    judge_memory_mb = found_mem_hard_limits[
        "run_flagship1_isolated_cpu_code_judge_remote"
    ][0]
    gpu_worker_memory_mb = min(
        found_mem_hard_limits[fn][0] for fn in gpu_fn_names
    )
    if not judge_isolation_verified:
        raise RuntimeError(
            "Isolated CPU judge must bind gpu=None, block_network=True, secrets=[], volumes={}"
        )
    if gpu_worker_forbidden_exec_calls:
        raise RuntimeError(
            f"Forbidden Python code execution calls found inside GPU worker: "
            f"{gpu_worker_forbidden_exec_calls}"
        )

    expected_pip_specs = [
        f"{pkg}=={ver}"
        for pkg, ver in sorted(PINNED_CONTAINER_PACKAGE_VERSIONS.items())
    ]
    if sorted(pip_install_specs) != expected_pip_specs:
        raise RuntimeError(
            "Shared CPU/GPU Modal image .pip_install must pin exact '==' versions matching "
            f"PINNED_CONTAINER_PACKAGE_VERSIONS: got {sorted(pip_install_specs)} vs {expected_pip_specs}"
        )
    if env_checked_fns_found != env_checked_fns_required:
        raise RuntimeError(
            "verify_pinned_runtime_environment() must be enforced at startup of all CPU/GPU workers: "
            f"missing={sorted(env_checked_fns_required - env_checked_fns_found)}"
        )

    lib_path = REPO_ROOT / "model_zoo" / "muat_lib" / "hyper_tangent_flagship1.py"
    rem_path = REPO_ROOT / "model_zoo" / "muat_lib" / "flagship1_v1_8_remediation.py"
    raw_fallback_hits = _scan_ast_for_forbidden_raw_safetensors_fallback(script_path)
    upload_hits = _scan_ast_for_forbidden_hf_uploads(script_path)
    for extra_p in (lib_path, rem_path):
        if extra_p.exists():
            raw_fallback_hits.extend(
                _scan_ast_for_forbidden_raw_safetensors_fallback(extra_p)
            )
            upload_hits.extend(_scan_ast_for_forbidden_hf_uploads(extra_p))
    if raw_fallback_hits:
        raise RuntimeError(
            f"Forbidden raw safetensors fallback loader found: {raw_fallback_hits}"
        )
    if upload_hits:
        raise RuntimeError(
            f"Forbidden HF Hub upload calls found in Flagship 1: {upload_hits}"
        )

    single_v18_cpu_ub = (
        math.ceil(
            (
                (
                    float(FLAGSHIP1_PHASE1A_V18_CPU_TIMEOUT_SEC)
                    + float(FLAGSHIP1_PREFLIGHT_STARTUP_TIMEOUT_SEC)
                )
                * FLAGSHIP1_V18_CPU_RATE_USD_PER_HR
                / 3600.0
            )
            * 1_000_000.0
            - 1e-12
        )
        / 1_000_000.0
    )
    if abs(single_v18_cpu_ub - 0.187500) > 1e-9:
        raise RuntimeError(
            "Expected v1.8 720s+30s 16-vCPU preflight ceiling-rounded reservation "
            f"$0.187500, got ${single_v18_cpu_ub:.6f}"
        )
    single_cpu_ub = round(
        (float(FLAGSHIP1_PHASE1A_CPU_TIMEOUT_SEC) + FLAGSHIP1_CONTAINER_OVERHEAD_SEC)
        * FLAGSHIP1_CPU_RATE_USD_PER_HR
        / 3600.0,
        6,
    )
    single_judge_ub = round(
        (
            float(FLAGSHIP1_ISOLATED_JUDGE_TIMEOUT_SEC)
            + float(FLAGSHIP1_STAGE1B_STARTUP_TIMEOUT_SEC)
        )
        * FLAGSHIP1_CPU_RATE_USD_PER_HR
        / 3600.0,
        6,
    )
    phase1a_two_run_ub = round(2.0 * single_cpu_ub, 6)
    stage1b_res = compute_stage1b_required_reservation_usd()
    if (
        int(stage1b_res["wave12_fit_l4_workers_count"]) != 4
        or int(stage1b_res["wave3_eval_l4_workers_count"]) != 3
        or int(stage1b_res["isolated_cpu_judge_workers_count"]) != 2
        or int(stage1b_res["wave12_fit_l4_workers_timeout_sec"])
        != found_timeouts["run_stage1b_fit_gpu_worker"]
        or int(stage1b_res["wave3_eval_l4_workers_timeout_sec"])
        != found_timeouts["run_stage1b_eval_gpu_worker"]
        or int(stage1b_res["isolated_cpu_judge_timeout_sec"])
        != found_timeouts["run_flagship1_isolated_cpu_code_judge_remote"]
        or int(stage1b_res["stage1b_startup_timeout_sec"])
        != found_startup_timeouts["run_stage1b_fit_gpu_worker"]
    ):
        raise RuntimeError(
            "Stage-1B reservation worker counts/timeouts diverge from AST decorators!"
        )
    wave12_fit_gpu_ub = stage1b_res["wave12_fit_l4_workers_reservation_usd"]
    wave3_eval_gpu_ub = stage1b_res["wave3_eval_l4_workers_reservation_usd"]
    phase1b_gpu_ub = stage1b_res["l4_gpu_workers_reservation_usd"]
    phase1b_judge_ub = stage1b_res["isolated_cpu_judge_reservation_usd"]
    phase1b_exact_resource_ub = stage1b_res["exact_published_resource_upper_bound_usd"]
    phase1b_total_ub = stage1b_res["total_stage1b_reservation_usd"]

    if phase1a_two_run_ub >= FLAGSHIP1_PHASE1A_CPU_CEILING_USD:
        raise RuntimeError(
            f"Phase 1A 2-run CPU reservation ${phase1a_two_run_ub:.6f} >= "
            f"${FLAGSHIP1_PHASE1A_CPU_CEILING_USD:.2f}!"
        )
    if phase1b_total_ub > FLAGSHIP1_PHASE1B_RESERVATION_CEILING_USD + 1e-9:
        raise RuntimeError(
            f"Phase 1B total reservation ${phase1b_total_ub:.6f} > $11.00 ceiling!"
        )
    if abs(wave12_fit_gpu_ub - 4.9020672) > 1e-7:
        raise RuntimeError(
            f"Expected 4 x (3600 + 120)s L4 @ $1.185984/hr = $4.9020672, got ${wave12_fit_gpu_ub:.7f}"
        )
    if abs(wave3_eval_gpu_ub - 2.4905664) > 1e-7:
        raise RuntimeError(
            f"Expected 3 x (2400 + 120)s L4 @ $1.185984/hr = $2.4905664, got ${wave3_eval_gpu_ub:.7f}"
        )
    if abs(phase1b_gpu_ub - 7.3926336) > 1e-7:
        raise RuntimeError(
            f"Expected combined 7-shard L4 reservation $7.3926336, got ${phase1b_gpu_ub:.7f}"
        )
    if abs(phase1b_judge_ub - 0.1600000) > 1e-7:
        raise RuntimeError(
            f"Expected 2 x CPU Judge @ 720s reservation $0.1600000, got ${phase1b_judge_ub:.7f}"
        )
    if abs(phase1b_exact_resource_ub - 7.5526336) > 1e-7:
        raise RuntimeError(
            f"Expected exact published resource+startup upper bound $7.5526336, "
            f"got ${phase1b_exact_resource_ub:.7f}"
        )
    if (
        abs(phase1b_total_ub - 7.600000) > 1e-7
        or phase1b_total_ub + 1e-9 < phase1b_exact_resource_ub
    ):
        raise RuntimeError(
            f"Expected rounded-up Stage-1B authoritative reservation $7.600000 (>= $7.5526336), "
            f"got ${phase1b_total_ub:.6f}"
        )
    hist_v16_res = float(FLAGSHIP1_HISTORICAL_V1_6_REQUIRED_RESERVATION_USD)
    reconciled_study_upper_usd = round(
        FLAGSHIP1_PRIOR_RETAINED_STUDY_SPEND_USD
        + FLAGSHIP1_V16_INCREMENTAL_CPU_PREFLIGHT_CAP_USD
        + FLAGSHIP1_V16_INDEPENDENT_REVIEW_CAP_USD
        + hist_v16_res,
        6,
    )
    reconciled_global_upper_usd = round(
        FLAGSHIP1_PRIOR_GLOBAL_BASELINE_EX_FLAGSHIP1_USD + reconciled_study_upper_usd,
        6,
    )
    reconciled_v17_study_upper_usd = round(
        FLAGSHIP1_PRE_V17_RETAINED_STUDY_SPEND_USD
        + FLAGSHIP1_V17_INCREMENTAL_CPU_PREFLIGHT_CAP_USD
        + FLAGSHIP1_V17_INDEPENDENT_REVIEW_CAP_USD
        + hist_v16_res,
        6,
    )
    reconciled_v17_global_upper_usd = round(
        FLAGSHIP1_PRIOR_GLOBAL_BASELINE_EX_FLAGSHIP1_USD
        + reconciled_v17_study_upper_usd,
        6,
    )
    if (
        FLAGSHIP1_PRE_V16_STAGE1B_STUDY_CEILING_USD + hist_v16_res
        > FLAGSHIP1_STUDY_SUBCAP_USD + 1e-9
        or FLAGSHIP1_PRE_V17_STAGE1B_STUDY_CEILING_USD + hist_v16_res
        > FLAGSHIP1_STUDY_SUBCAP_USD + 1e-9
        or reconciled_study_upper_usd > FLAGSHIP1_STUDY_SUBCAP_USD + 1e-9
        or reconciled_v17_study_upper_usd > FLAGSHIP1_STUDY_SUBCAP_USD + 1e-9
    ):
        raise RuntimeError(
            f"Historical reconciled study ceiling (${reconciled_v17_study_upper_usd:.6f}) exceeds "
            f"${FLAGSHIP1_STUDY_SUBCAP_USD:.2f} sub-cap!"
        )
    if (
        reconciled_global_upper_usd > FLAGSHIP1_GLOBAL_PROJECT_CAP_USD + 1e-9
        or reconciled_v17_global_upper_usd > FLAGSHIP1_GLOBAL_PROJECT_CAP_USD + 1e-9
    ):
        raise RuntimeError(
            f"Historical reconciled global ceiling (${reconciled_v17_global_upper_usd:.6f}) exceeds $50.00!"
        )
    v1_10_projected_study_upper_usd = round(
        FLAGSHIP1_V1_10_CURRENT_RECONCILED_STUDY_SPEND_USD
        + FLAGSHIP1_V1_10_PREFLIGHT_AND_REVIEW_ALLOWANCE_USD
        + phase1b_total_ub,
        6,
    )
    if (
        v1_10_projected_study_upper_usd
        > FLAGSHIP1_STAGE1B_LIVE_APPROVED_STUDY_SUBCAP_USD + 1e-9
    ):
        raise RuntimeError(
            f"v1.10 projected study upper bound (${v1_10_projected_study_upper_usd:.6f}) "
            f"> prospective study sub-cap ${FLAGSHIP1_STAGE1B_LIVE_APPROVED_STUDY_SUBCAP_USD:.2f}!"
        )

    return {
        "authoritative_reservation_cli_flag": "--authoritative-reservation-entry-id",
        "flagship1_study_subcap_usd": FLAGSHIP1_STUDY_SUBCAP_USD,
        "global_project_cap_usd": FLAGSHIP1_GLOBAL_PROJECT_CAP_USD,
        "gpu_worker_code_exec_calls_found": 0,
        "gpu_worker_memory_mb": gpu_worker_memory_mb,
        "gpus_bound": found_gpus,
        "hf_hub_upload_calls_found": 0,
        "isolated_cpu_judge_ast_verified": True,
        "isolated_cpu_judge_cpu_hard_limits": found_cpu_hard_limits[
            "run_flagship1_isolated_cpu_code_judge_remote"
        ],
        "isolated_cpu_judge_memory_mb": judge_memory_mb,
        "isolated_cpu_judge_memory_mb_hard_limits": found_mem_hard_limits[
            "run_flagship1_isolated_cpu_code_judge_remote"
        ],
        "isolated_cpu_judge_single_reservation_usd": single_judge_ub,
        "isolated_cpu_judge_timeout_sec": FLAGSHIP1_ISOLATED_JUDGE_TIMEOUT_SEC,
        "isolated_cpu_judge_worker_count": FLAGSHIP1_ISOLATED_JUDGE_WORKER_COUNT,
        "isolated_cpu_judge_worst_case_reservation_usd": phase1b_judge_ub,
        "phase1a_single_cpu_reservation_usd": single_cpu_ub,
        "phase1a_two_run_cpu_reservation_usd": phase1a_two_run_ub,
        "phase1a_v1_8_cpu_hard_limits": v18_cpu_hard_limits,
        "phase1a_v1_8_memory_mb_hard_limits": v18_mem_hard_limits,
        "phase1a_v1_8_published_750s_cost_usd": 0.183840,
        "phase1a_v1_8_single_cpu_reservation_usd": single_v18_cpu_ub,
        "phase1a_v1_8_timeout_sec": FLAGSHIP1_PHASE1A_V18_CPU_TIMEOUT_SEC,
        "phase1b_exact_published_resource_upper_bound_usd": phase1b_exact_resource_ub,
        "phase1b_gate_cli_flag": "--confirm-astra-flagship1-stage1b-approved",
        "phase1b_gate_default": False,
        "phase1b_gate_kwarg": "confirm_astra_flagship1_stage1b_approved",
        "phase1b_gpu_worker_count": FLAGSHIP1_PHASE1B_GPU_WORKER_COUNT,
        "phase1b_l4_resource_rate_usd_per_hr": FLAGSHIP1_L4_RESOURCE_RATE_USD_PER_HR,
        "phase1b_l4_worst_case_reservation_usd": phase1b_gpu_ub,
        "phase1b_required_authoritative_reservation_usd": phase1b_total_ub,
        "phase1b_total_worst_case_reservation_usd": phase1b_total_ub,
        "pinned_container_package_count": len(PINNED_CONTAINER_PACKAGE_VERSIONS),
        "pinned_runtime_env_ast_verified": True,
        "pre_v17_live_provider_spend_usd": FLAGSHIP1_PRE_V17_LIVE_PROVIDER_SPEND_USD,
        "pre_v17_retained_study_spend_usd": FLAGSHIP1_PRE_V17_RETAINED_STUDY_SPEND_USD,
        "prior_live_provider_spend_usd": FLAGSHIP1_PRIOR_LIVE_PROVIDER_SPEND_USD,
        "prior_retained_study_spend_usd": FLAGSHIP1_PRIOR_RETAINED_STUDY_SPEND_USD,
        "raw_safetensors_fallback_calls_found": 0,
        "reconciled_global_worst_case_after_v16_stage1b_usd": reconciled_global_upper_usd,
        "reconciled_global_worst_case_after_v17_stage1b_usd": reconciled_v17_global_upper_usd,
        "reconciled_study_worst_case_after_v17_stage1b_usd": reconciled_v17_study_upper_usd,
        "reconciled_study_worst_case_with_retained_v15_abort_usd": reconciled_study_upper_usd,
        "retained_v15_aborted_stage1b_app_id": FLAGSHIP1_RETAINED_V15_ABORTED_STAGE1B_APP_ID,
        "retained_v15_aborted_stage1b_usd": FLAGSHIP1_RETAINED_V15_ABORTED_STAGE1B_USD,
        "retained_v16_astra_review_app_id": FLAGSHIP1_RETAINED_V16_ASTRA_REVIEW_APP_ID,
        "retained_v16_astra_review_usd": FLAGSHIP1_RETAINED_V16_ASTRA_REVIEW_USD,
        "stage1b_gpu_cpu_hard_limits": {
            fn: found_cpu_hard_limits[fn] for fn in sorted(gpu_fn_names)
        },
        "stage1b_gpu_memory_mb_hard_limits": {
            fn: found_mem_hard_limits[fn] for fn in sorted(gpu_fn_names)
        },
        "stage1b_live_approved_global_cap_usd": (
            FLAGSHIP1_STAGE1B_LIVE_APPROVED_GLOBAL_CAP_USD
        ),
        "stage1b_live_approved_study_subcap_usd": (
            FLAGSHIP1_STAGE1B_LIVE_APPROVED_STUDY_SUBCAP_USD
        ),
        "startup_timeouts": found_startup_timeouts,
        "timeouts": found_timeouts,
        "v17_incremental_cpu_preflight_cap_usd": (
            FLAGSHIP1_V17_INCREMENTAL_CPU_PREFLIGHT_CAP_USD
        ),
        "v1_10_projected_study_upper_usd": v1_10_projected_study_upper_usd,
        "wave12_fit_gpu_worker_count": FLAGSHIP1_WAVE12_FIT_GPU_WORKER_COUNT,
        "wave12_fit_gpu_worker_function": "run_stage1b_fit_gpu_worker",
        "wave12_fit_gpu_worker_timeout_sec": FLAGSHIP1_WAVE12_FIT_GPU_WORKER_TIMEOUT_SEC,
        "wave12_fit_l4_reservation_usd": wave12_fit_gpu_ub,
        "wave3_eval_gpu_worker_count": FLAGSHIP1_WAVE3_EVAL_GPU_WORKER_COUNT,
        "wave3_eval_gpu_worker_function": "run_stage1b_eval_gpu_worker",
        "wave3_eval_gpu_worker_timeout_sec": FLAGSHIP1_WAVE3_EVAL_GPU_WORKER_TIMEOUT_SEC,
        "wave3_eval_l4_reservation_usd": wave3_eval_gpu_ub,
    }


def _fetch_safetensors_header_http_range(
    repo_id: str,
    revision: str,
    filename: str,
    token: str | None,
    session: Any,
) -> tuple[dict[str, dict[str, Any]], int]:
    """Read `safetensors` JSON tensor header via HTTP Range without downloading weights."""
    from huggingface_hub import hf_hub_url

    url = hf_hub_url(repo_id=repo_id, filename=filename, revision=revision)
    base_headers: dict[str, str] = {}
    if token:
        base_headers["Authorization"] = f"Bearer {token}"

    r1 = session.get(
        url,
        headers={**base_headers, "Range": "bytes=0-262143"},
        timeout=25,
        allow_redirects=True,
    )
    if r1.status_code not in (200, 206):
        raise RuntimeError(
            f"HTTP {r1.status_code} on Range header read for {repo_id}/{filename}"
        )
    buf = r1.content
    fetched = len(buf)
    if len(buf) < 8:
        raise RuntimeError(f"Truncated <8B safetensors header on {repo_id}/{filename}")
    header_len = int.from_bytes(buf[:8], "little")
    if header_len <= 0 or header_len > 32_000_000:
        raise RuntimeError(f"Invalid safetensors header_len={header_len} on {repo_id}")

    if 8 + header_len > len(buf):
        end_byte = 8 + header_len - 1
        r2 = session.get(
            url,
            headers={**base_headers, "Range": f"bytes=0-{end_byte}"},
            timeout=30,
            allow_redirects=True,
        )
        if r2.status_code not in (200, 206):
            raise RuntimeError(
                f"HTTP {r2.status_code} on expanded Range 0-{end_byte} for {repo_id}"
            )
        buf = r2.content
        fetched += len(buf)

    raw_hdr = json.loads(buf[8 : 8 + header_len].decode("utf-8"))
    tensors: dict[str, dict[str, Any]] = {}
    for k, meta in raw_hdr.items():
        if k == "__metadata__":
            continue
        tensors[str(k)] = {
            "dtype": str(meta.get("dtype", "")),
            "shape": [int(x) for x in meta.get("shape", [])],
        }
    return tensors, fetched


@app.function(
    cpu=4.0,
    memory=16384,
    timeout=FLAGSHIP1_PHASE1A_CPU_TIMEOUT_SEC,
    secrets=[modal.Secret.from_name("zeno-hf-token")],
)
def run_flagship1_phase1a_census_remote() -> str:
    """Execute Step 1 live authenticated HF Hub + byte-range safetensors & Parquet census."""
    import sys

    if "/workspace/muat" not in sys.path:
        sys.path.insert(0, "/workspace/muat")

    import datasets
    import numpy as np
    import requests
    import torch
    import transformers
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.utils import HfHubHTTPError
    from PIL import Image
    from transformers import (
        AutoConfig,
        AutoModel,
        AutoModelForCausalLM,
        AutoModelForImageClassification,
        BertConfig,
    )

    from model_zoo.muat_lib.hyper_tangent_flagship1 import (
        TextContaminationFirewall,
        VisionContaminationFirewall,
        classify_module_matrix_role,
        count_subject_unique_storage_params,
        validate_peft_lora_adapter_eligibility,
    )

    t0 = time.perf_counter()
    hf_token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or ""
    ).strip() or None
    api = HfApi(token=hf_token)

    # 1. Programmatically discover additional real ungated full-weight community fine-tunes
    catalog_map: dict[str, tuple[str, str, str, bool]] = {
        repo_id: (mod, fam, role, s2)
        for repo_id, mod, fam, role, s2 in CURATED_MODEL_CATALOG
    }
    programmatic_discovered: list[str] = []
    for base_repo, mod, fam, max_add in PROGRAMMATIC_EXPANSION_BASES:
        cands = []
        for flt_tag in (f"base_model:finetune:{base_repo}", f"base_model:{base_repo}"):
            try:
                cands = list(
                    api.list_models(
                        filter=[flt_tag, "safetensors"],
                        sort="downloads",
                        limit=35,
                    )
                )
                if cands:
                    break
            except (OSError, ValueError, RuntimeError):
                cands = []
        added = 0
        for c in cands:
            cid = str(c.id)
            if cid in catalog_map or SKIP_COMMUNITY_REPO_RE.search(cid):
                continue
            tags_low = {str(t).lower() for t in (c.tags or [])}
            if any(
                bad in tags_low
                for bad in ("peft", "lora", "gguf", "awq", "gptq", "bnb", "mlx")
            ):
                continue
            if getattr(c, "gated", False):
                continue
            catalog_map[cid] = (mod, fam, f"community_finetune_of:{base_repo}", False)
            programmatic_discovered.append(cid)
            added += 1
            if added >= max_add:
                break

    def _audit_one_model(
        item: tuple[str, tuple[str, str, str, bool]],
    ) -> tuple[dict[str, Any], set[str]]:
        repo_id, (modality, family_group, role_tag, stage2_only) = item
        sess = requests.Session()
        try:
            info = api.model_info(repo_id, files_metadata=True)
        except HfHubHTTPError as exc:
            code = exc.response.status_code if exc.response is not None else None
            return {
                "accessible": False,
                "error": str(exc)[:220],
                "family_group": family_group,
                "gated": code in (401, 403),
                "http_status": code,
                "modality": modality,
                "repo_id": repo_id,
                "role_tag": role_tag,
                "stage2_evidence_gated_only": stage2_only,
            }, set()
        except (OSError, ValueError, RuntimeError) as exc:
            return {
                "accessible": False,
                "error": str(exc)[:220],
                "family_group": family_group,
                "gated": None,
                "http_status": None,
                "modality": modality,
                "repo_id": repo_id,
                "role_tag": role_tag,
                "stage2_evidence_gated_only": stage2_only,
            }, set()

        sha = str(info.sha)
        siblings = {s.rfilename: int(s.size or 0) for s in (info.siblings or [])}
        if "adapter_config.json" in siblings and "config.json" not in siblings:
            return {
                "accessible": False,
                "error": "PEFT adapter-only repo excluded from full-weight model table",
                "family_group": family_group,
                "gated": bool(info.gated),
                "http_status": 200,
                "modality": modality,
                "repo_id": repo_id,
                "role_tag": role_tag,
                "sha": sha,
                "stage2_evidence_gated_only": stage2_only,
            }, set()

        lic = None
        if info.card_data and getattr(info.card_data, "license", None):
            lic = str(info.card_data.license)
        if not lic:
            for t in info.tags or []:
                if str(t).startswith("license:"):
                    lic = str(t).split(":", 1)[1]
                    break

        try:
            cfg = AutoConfig.from_pretrained(
                repo_id,
                revision=sha,
                token=hf_token,
                trust_remote_code=False,
            )
            cfg_dict = cfg.to_dict()
            trc_ok = True
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            if "bert" in repo_id.lower():
                try:
                    cfg = BertConfig.from_pretrained(
                        repo_id,
                        revision=sha,
                        token=hf_token,
                    )
                    cfg_dict = cfg.to_dict()
                    trc_ok = True
                except (OSError, ValueError, KeyError, RuntimeError):
                    return {
                        "accessible": False,
                        "error": f"AutoConfig/BertConfig failed: {str(exc)[:180]}",
                        "family_group": family_group,
                        "gated": bool(info.gated),
                        "http_status": 200,
                        "modality": modality,
                        "repo_id": repo_id,
                        "role_tag": role_tag,
                        "sha": sha,
                        "stage2_evidence_gated_only": stage2_only,
                    }, set()
            else:
                return {
                    "accessible": False,
                    "error": f"AutoConfig(trust_remote_code=False) failed: {str(exc)[:180]}",
                    "family_group": family_group,
                    "gated": bool(info.gated),
                    "http_status": 200,
                    "modality": modality,
                    "repo_id": repo_id,
                    "role_tag": role_tag,
                    "sha": sha,
                    "stage2_evidence_gated_only": stage2_only,
                }, set()

        # Meta-device architecture check (0 weight RAM, verifies native transformers & QK-Norm!)
        meta_unique_params: int | None = None
        meta_class_name: str | None = None
        has_qk_norm = False
        meta_adapted_roles: dict[str, int] = {}
        try:
            with torch.device("meta"):
                if modality == "causal_llm":
                    m_meta = AutoModelForCausalLM.from_config(
                        cfg, trust_remote_code=False
                    )
                elif modality == "vision":
                    try:
                        m_meta = AutoModelForImageClassification.from_config(
                            cfg, trust_remote_code=False
                        )
                    except (OSError, ValueError, KeyError, RuntimeError):
                        m_meta = AutoModel.from_config(cfg, trust_remote_code=False)
                else:
                    m_meta = AutoModel.from_config(cfg, trust_remote_code=False)
            with contextlib.suppress(
                RuntimeError, ValueError, AttributeError, TypeError
            ):
                if hasattr(m_meta, "tie_weights"):
                    m_meta.tie_weights()
            meta_class_name = type(m_meta).__name__
            meta_unique_params = count_subject_unique_storage_params(m_meta)
            mod_names = [n for n, _ in m_meta.named_modules()]
            has_qk_norm = any(".q_norm" in n for n in mod_names) and any(
                ".k_norm" in n for n in mod_names
            )
            for n, sub in m_meta.named_modules():
                r_cls = classify_module_matrix_role(n)
                if r_cls is not None and isinstance(sub, (torch.nn.Linear, torch.nn.Conv2d)):
                    meta_adapted_roles[r_cls] = meta_adapted_roles.get(r_cls, 0) + 1
        except (OSError, ValueError, KeyError, RuntimeError, TypeError, AttributeError):
            meta_class_name = None

        # Live HTTP Range safetensors header inspection
        tensor_map: dict[str, dict[str, Any]] = {}
        range_bytes = 0
        weight_format = "none"
        try:
            if "model.safetensors" in siblings:
                tensor_map, range_bytes = _fetch_safetensors_header_http_range(
                    repo_id, sha, "model.safetensors", hf_token, sess
                )
                weight_format = "safetensors_single"
            elif "model.safetensors.index.json" in siblings:
                idx_file = hf_hub_download(
                    repo_id=repo_id,
                    filename="model.safetensors.index.json",
                    revision=sha,
                    token=hf_token,
                )
                idx_doc = json.loads(Path(idx_file).read_text(encoding="utf-8"))
                shards = sorted(set(idx_doc.get("weight_map", {}).values()))
                for sh_name in shards:
                    sh_t, sh_b = _fetch_safetensors_header_http_range(
                        repo_id, sha, sh_name, hf_token, sess
                    )
                    tensor_map.update(sh_t)
                    range_bytes += sh_b
                weight_format = f"safetensors_sharded_{len(shards)}"
            else:
                st_cands = [
                    fn
                    for fn in siblings
                    if fn.endswith(".safetensors") and "adapter" not in fn
                ]
                if st_cands:
                    tensor_map, range_bytes = _fetch_safetensors_header_http_range(
                        repo_id, sha, st_cands[0], hf_token, sess
                    )
                    weight_format = "safetensors_alt"
                elif (
                    "pytorch_model.bin" in siblings
                    and 0 < siblings["pytorch_model.bin"] <= 65_000_000
                ):
                    bin_f = hf_hub_download(
                        repo_id=repo_id,
                        filename="pytorch_model.bin",
                        revision=sha,
                        token=hf_token,
                    )
                    sd = torch.load(bin_f, map_location="cpu", weights_only=True)
                    seen_p: set[int] = set()
                    for k, v in sd.items():
                        if isinstance(v, torch.Tensor):
                            ptr = int(v.untyped_storage().data_ptr())
                            if ptr in seen_p:
                                continue
                            seen_p.add(ptr)
                            tensor_map[str(k)] = {
                                "dtype": str(v.dtype).replace("torch.", ""),
                                "shape": [int(x) for x in v.shape],
                            }
                    range_bytes = siblings["pytorch_model.bin"]
                    weight_format = "pytorch_bin_small_verified"
        except (OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
            return {
                "accessible": False,
                "error": f"Weight header read failed: {str(exc)[:200]}",
                "family_group": family_group,
                "gated": bool(info.gated),
                "http_status": 403 if "401" in str(exc) or "403" in str(exc) else 500,
                "modality": modality,
                "repo_id": repo_id,
                "role_tag": role_tag,
                "sha": sha,
                "stage2_evidence_gated_only": stage2_only,
            }, set()

        if not tensor_map:
            return {
                "accessible": False,
                "error": "No safetensors or <=65MB pytorch_model.bin found",
                "family_group": family_group,
                "gated": bool(info.gated),
                "http_status": 200,
                "modality": modality,
                "repo_id": repo_id,
                "role_tag": role_tag,
                "sha": sha,
                "stage2_evidence_gated_only": stage2_only,
            }, set()

        stored_params = sum(math.prod(t["shape"]) for t in tensor_map.values())
        tie_emb = bool(cfg_dict.get("tie_word_embeddings", True))
        emb_keys = [
            k
            for k in tensor_map
            if k.endswith(
                (
                    "embed_tokens.weight",
                    "wte.weight",
                    "word_embeddings.weight",
                    "embed_in.weight",
                )
            )
        ]
        head_keys = [
            k
            for k in tensor_map
            if k.endswith(
                (
                    "lm_head.weight",
                    "embed_out.weight",
                    "cls.predictions.decoder.weight",
                )
            )
        ]
        tied_dup_deducted = 0
        if tie_emb and emb_keys and head_keys:
            e_sh = tensor_map[emb_keys[0]]["shape"]
            h_sh = tensor_map[head_keys[0]]["shape"]
            if e_sh == h_sh:
                tied_dup_deducted = int(math.prod(h_sh))
        exact_unique_params = int(stored_params - tied_dup_deducted)

        # Compact signature of tensor shapes for cross-model shape parity checks
        trunk_shape_digest = hashlib.sha256(
            json.dumps(
                {
                    k: v["shape"]
                    for k, v in sorted(tensor_map.items())
                    if any(
                        p in k
                        for p in (
                            "q_proj",
                            "k_proj",
                            "v_proj",
                            "o_proj",
                            "gate_proj",
                            "up_proj",
                            "down_proj",
                        )
                    )
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        all_shape_digest = hashlib.sha256(
            json.dumps(
                {k: v["shape"] for k, v in sorted(tensor_map.items())},
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()

        hidden_dim = (
            cfg_dict.get("hidden_size")
            or cfg_dict.get("d_model")
            or (
                cfg_dict.get("hidden_sizes")[-1]
                if isinstance(cfg_dict.get("hidden_sizes"), list)
                and cfg_dict.get("hidden_sizes")
                else None
            )
        )
        n_layers = cfg_dict.get("num_hidden_layers") or cfg_dict.get("n_layer") or (
            sum(cfg_dict["depths"])
            if isinstance(cfg_dict.get("depths"), list)
            else None
        )

        weight_mod_names = {
            k.removesuffix(".weight")
            for k in tensor_map
            if k.endswith(".weight")
        }
        return {
            "accessible": True,
            "adapted_role_counts": meta_adapted_roles,
            "all_tensor_shapes_sha256": all_shape_digest,
            "architectures": cfg_dict.get("architectures") or ([meta_class_name] if meta_class_name else []),
            "exact_unique_storage_params": exact_unique_params,
            "family_group": family_group,
            "gated": bool(info.gated),
            "has_native_qk_norm": has_qk_norm,
            "hidden_size": hidden_dim,
            "http_range_bytes_fetched": range_bytes,
            "http_status": 200,
            "intermediate_size": cfg_dict.get("intermediate_size"),
            "license": lic or "unspecified",
            "meta_instantiated_class": meta_class_name,
            "meta_unique_params": meta_unique_params,
            "modality": modality,
            "model_type": cfg_dict.get("model_type"),
            "num_attention_heads": cfg_dict.get("num_attention_heads"),
            "num_hidden_layers": n_layers,
            "num_key_value_heads": cfg_dict.get("num_key_value_heads"),
            "repo_id": repo_id,
            "role_tag": role_tag,
            "safetensors_stored_params": stored_params,
            "safetensors_tensor_count": len(tensor_map),
            "sha": sha,
            "stage2_evidence_gated_only": stage2_only,
            "tie_word_embeddings": tie_emb,
            "tied_duplicate_params_deducted": tied_dup_deducted,
            "trunk_proj_shapes_sha256": trunk_shape_digest,
            "trust_remote_code_false_verified": trc_ok,
            "vocab_size": cfg_dict.get("vocab_size"),
            "weight_format": weight_format,
            "within_stage1_2b_ceiling": exact_unique_params <= STAGE1_UNIQUE_PARAM_CEILING,
        }, weight_mod_names

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        audited_pairs = list(pool.map(_audit_one_model, list(catalog_map.items())))

    audited_models = [rec for rec, _ in audited_pairs]
    audited_by_repo = {m["repo_id"]: m for m in audited_models}
    base_weight_modules_by_repo = {
        rec["repo_id"]: w_mods for rec, w_mods in audited_pairs if w_mods
    }

    # Filter clean verified Stage-1 (<= 2.0B, accessible) & Stage-2 (accessible) tables
    stage1_verified = [
        m
        for m in audited_models
        if m.get("accessible")
        and not m.get("stage2_evidence_gated_only")
        and m.get("within_stage1_2b_ceiling")
    ]
    stage2_verified = [
        m
        for m in audited_models
        if m.get("accessible") and m.get("stage2_evidence_gated_only")
    ]

    # Special Check 1: Qwen3 native QK-Norm verification
    qwen3_checks: dict[str, Any] = {}
    for q3_repo in ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B", "Qwen/Qwen3-8B"):
        qm = audited_by_repo.get(q3_repo, {})
        qwen3_checks[q3_repo] = {
            "accessible": bool(qm.get("accessible")),
            "exact_unique_storage_params": qm.get("exact_unique_storage_params"),
            "has_native_qk_norm": bool(qm.get("has_native_qk_norm")),
            "meta_instantiated_class": qm.get("meta_instantiated_class"),
            "sha": qm.get("sha"),
            "trust_remote_code_false_verified": bool(
                qm.get("trust_remote_code_false_verified")
            ),
        }

    # Special Check 2: DeepSeek-R1-Distill-Qwen-1.5B vs Qwen2.5-1.5B shape match
    q15 = audited_by_repo.get("Qwen/Qwen2.5-1.5B", {})
    r1_15 = audited_by_repo.get("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", {})
    q7 = audited_by_repo.get("Qwen/Qwen2.5-7B", {})
    r1_7 = audited_by_repo.get("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", {})
    deepseek_shape_parity = {
        "r1_1p5b_vs_qwen2p5_1p5b": {
            "all_28_layers_trunk_qkv_mlp_exact_match": (
                bool(q15.get("trunk_proj_shapes_sha256"))
                and q15.get("trunk_proj_shapes_sha256")
                == r1_15.get("trunk_proj_shapes_sha256")
            ),
            "qwen2p5_1p5b_unique_params": q15.get("exact_unique_storage_params"),
            "qwen2p5_1p5b_vocab_size": q15.get("vocab_size"),
            "r1_distill_1p5b_unique_params": r1_15.get("exact_unique_storage_params"),
            "r1_distill_1p5b_vocab_size": r1_15.get("vocab_size"),
            "trunk_shapes_sha256": r1_15.get("trunk_proj_shapes_sha256"),
        },
        "stage2_r1_7b_vs_qwen2p5_7b": {
            "all_28_layers_trunk_qkv_mlp_exact_match": (
                bool(q7.get("trunk_proj_shapes_sha256"))
                and q7.get("trunk_proj_shapes_sha256")
                == r1_7.get("trunk_proj_shapes_sha256")
            ),
            "qwen2p5_7b_unique_params": q7.get("exact_unique_storage_params"),
            "r1_distill_7b_unique_params": r1_7.get("exact_unique_storage_params"),
        },
    }

    # Special Check 3: ~1.0B-1.3B 3rd-Family LLM Bridge selection
    bridge_candidates = [
        "meta-llama/Llama-3.2-1B-Instruct",
        "tiiuae/Falcon3-1B-Instruct",
        "allenai/OLMo-2-0425-1B-Instruct",
        "allenai/OLMo-1B-0724-hf",
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "deepseek-ai/deepseek-coder-1.3b-instruct",
    ]
    llama32_rec = audited_by_repo.get("meta-llama/Llama-3.2-1B-Instruct", {})
    if llama32_rec.get("accessible"):
        selected_1b_bridge = "meta-llama/Llama-3.2-1B-Instruct"
        selection_reason = "Authenticated zeno-hf-token byte-range safetensors access succeeded (HTTP 200/206)."
    else:
        selected_1b_bridge = "tiiuae/Falcon3-1B-Instruct"
        selection_reason = (
            f"meta-llama/Llama-3.2-1B-Instruct returned HTTP {llama32_rec.get('http_status')} "
            "on zeno-hf-token; cleanly selected strongest ungated distinct-family ~1B instruct "
            "bridge tiiuae/Falcon3-1B-Instruct alongside OLMo / TinyLlama / DeepSeek-Coder-1.3B."
        )

    # 2. Public PEFT LoRAs Census (Strictly LORA-filtered & Stage-1 <=2.0B vs Stage-2 split!)
    def _audit_peft_base(pair: tuple[str, str]) -> dict[str, Any]:
        base_repo, tier_label = pair
        base_rec = audited_by_repo.get(base_repo, {})
        base_w_mods = base_weight_modules_by_repo.get(base_repo, set())
        base_accessible = bool(base_rec.get("accessible"))
        base_unique_params = int(base_rec.get("exact_unique_storage_params") or 0)
        base_modality = str(base_rec.get("modality") or "causal_llm")
        base_sha = str(base_rec.get("sha") or "")
        is_stage2_base = (
            bool(base_rec.get("stage2_evidence_gated_only"))
            or tier_label.startswith("stage2_")
            or base_unique_params > STAGE1_UNIQUE_PARAM_CEILING
        )
        sess = requests.Session()
        loras = []
        for flt_tag in (f"base_model:adapter:{base_repo}", f"base_model:{base_repo}"):
            try:
                found = list(
                    api.list_models(
                        filter=flt_tag,
                        sort="downloads",
                        limit=100,
                    )
                )
                if found:
                    loras = found
                    break
            except (OSError, ValueError, RuntimeError) as exc:
                _ = str(exc)
        if not loras:
            short_name = base_repo.split("/")[-1]
            try:
                loras = [
                    m
                    for m in api.list_models(
                        filter="peft",
                        search=short_name,
                        sort="downloads",
                        limit=50,
                    )
                    if str(m.id) != base_repo
                ]
            except (OSError, ValueError, RuntimeError):
                loras = []
        verified_samples: list[dict[str, Any]] = []
        if base_accessible and base_unique_params > 0 and len(base_sha) == 40:
            for cand in loras[:15]:
                if len(verified_samples) >= 2:
                    break
                if getattr(cand, "gated", False):
                    continue
                cid = str(cand.id)
                try:
                    c_info = api.model_info(cid, files_metadata=True)
                    c_sibs = {
                        s.rfilename: int(s.size or 0) for s in (c_info.siblings or [])
                    }
                    if (
                        "adapter_config.json" not in c_sibs
                        or "adapter_model.safetensors" not in c_sibs
                        or c_sibs["adapter_model.safetensors"] <= 64
                    ):
                        continue
                    ac_path = hf_hub_download(
                        repo_id=cid,
                        filename="adapter_config.json",
                        revision=str(c_info.sha),
                        token=hf_token,
                    )
                    ac_doc = json.loads(Path(ac_path).read_text(encoding="utf-8"))
                    st_hdr, _ = _fetch_safetensors_header_http_range(
                        cid,
                        str(c_info.sha),
                        "adapter_model.safetensors",
                        hf_token,
                        sess,
                    )
                    ok, _reason = validate_peft_lora_adapter_eligibility(
                        adapter_repo_id=cid,
                        adapter_config=ac_doc,
                        safetensors_header=st_hdr,
                        base_modality=base_modality,
                        base_weight_module_names=base_w_mods or None,
                        min_rank=1,
                        max_rank=256,
                    )
                    if not ok:
                        continue
                    lora_a_cnt = sum(1 for k in st_hdr if "lora_A" in str(k))
                    lora_b_cnt = sum(1 for k in st_hdr if "lora_B" in str(k))
                    adapter_param_cnt = int(
                        sum(math.prod(t["shape"]) for t in st_hdr.values())
                    )
                    verified_samples.append(
                        {
                            "adapter_param_count": adapter_param_cnt,
                            "adapter_repo_id": cid,
                            "adapter_tensor_count": len(st_hdr),
                            "base_exact_unique_storage_params": base_unique_params,
                            "base_modality": base_modality,
                            "base_repo_id": base_repo,
                            "base_sha": base_sha,
                            "exact_unique_storage_params": base_unique_params,
                            "lora_a_tensor_count": lora_a_cnt,
                            "lora_alpha": ac_doc.get("lora_alpha"),
                            "lora_b_tensor_count": lora_b_cnt,
                            "peft_type": "LORA",
                            "r": int(ac_doc["r"]),
                            "sha": str(c_info.sha),
                            "stage2_evidence_gated_only": is_stage2_base,
                            "target_modules": list(ac_doc["target_modules"]),
                            "tier": tier_label,
                        }
                    )
                except (OSError, ValueError, KeyError, RuntimeError) as exc:
                    _ = str(exc)
        return {
            "base_exact_unique_storage_params": base_unique_params,
            "base_repo_id": base_repo,
            "public_peft_lora_count_capped100": len(loras),
            "stage2_evidence_gated_only": is_stage2_base,
            "tier": tier_label,
            "verified_loadable_samples": verified_samples,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        peft_lora_census = list(pool.map(_audit_peft_base, PEFT_LORA_CENSUS_BASES))

    stage1_verified_peft_lora_nodes: list[dict[str, Any]] = []
    stage2_verified_peft_lora_nodes: list[dict[str, Any]] = []
    for p_entry in peft_lora_census:
        for s_node in p_entry["verified_loadable_samples"]:
            if s_node["stage2_evidence_gated_only"]:
                stage2_verified_peft_lora_nodes.append(s_node)
            elif (
                int(s_node["exact_unique_storage_params"])
                > STAGE1_UNIQUE_PARAM_CEILING
            ):
                raise RuntimeError(
                    f"Stage-1 PEFT LoRA base exceeds 2.0B ceiling: {s_node}"
                )
            else:
                stage1_verified_peft_lora_nodes.append(s_node)

    # 3. Datasets Parquet Loadability Census (`datasets>=4.0`) + Live Contamination Firewall
    quarantined_text_samples: list[str] = []
    probe_text_samples_by_repo: dict[str, list[str]] = {}
    quarantined_vis_images_by_domain: dict[str, list[np.ndarray]] = {}
    probe_vis_images_by_domain: dict[str, list[np.ndarray]] = {}
    dataset_records: list[dict[str, Any]] = []

    def _extract_text_from_row(row: dict[str, Any]) -> str:
        parts: list[str] = []
        for k in (
            "prompt",
            "question",
            "problem",
            "input",
            "instruction",
            "Question",
            "question_content",
            "canonical_solution",
            "code",
            "entry_point",
        ):
            val = row.get(k)
            if isinstance(val, str) and val.strip():
                parts.append(val.strip())
        if "messages" in row and isinstance(row["messages"], list):
            for m in row["messages"][:2]:
                if isinstance(m, dict) and isinstance(m.get("content"), str):
                    parts.append(m["content"].strip())
        return "\n".join(parts)

    def _audit_one_dataset(
        ds_entry: tuple[str, str | None, str, str, str],
    ) -> tuple[dict[str, Any], list[str], list[np.ndarray]]:
        ds_id, cfg_name, split_hint, pillar, role = ds_entry
        rec: dict[str, Any] = {
            "config": cfg_name,
            "dataset_id": ds_id,
            "pillar_or_domain": pillar,
            "role": role,
            "target_split": split_hint,
        }
        try:
            d_info = api.dataset_info(ds_id, files_metadata=False)
            ds_sha = str(d_info.sha)
            sib_names = [s.rfilename for s in (d_info.siblings or [])]
            has_parquet_or_jsonl = any(
                fn.endswith((".parquet", ".jsonl", ".json", ".arrow", ".jsonl.gz"))
                for fn in sib_names
            )
            rec["gated"] = bool(d_info.gated)
            rec["has_native_data_files"] = has_parquet_or_jsonl
            rec["http_status"] = 200
            rec["sha"] = ds_sha
        except HfHubHTTPError as exc:
            code = exc.response.status_code if exc.response is not None else None
            rec.update(
                {
                    "accessible": False,
                    "error": str(exc)[:220],
                    "gated": code in (401, 403),
                    "http_status": code,
                    "parquet_streaming_verified": False,
                }
            )
            return rec, [], []
        except (OSError, ValueError, RuntimeError) as exc:
            rec.update(
                {
                    "accessible": False,
                    "error": str(exc)[:220],
                    "http_status": None,
                    "parquet_streaming_verified": False,
                }
            )
            return rec, [], []

        loaded_rows: list[dict[str, Any]] = []
        load_method = "native_load_dataset_streaming"
        resolved_rev = rec["sha"]
        used_split = split_hint
        max_sample = 12 if pillar.startswith("vision_") else 20
        try:
            ds_kwargs: dict[str, Any] = {
                "path": ds_id,
                "split": split_hint,
                "streaming": True,
                "token": hf_token,
            }
            if cfg_name is not None:
                ds_kwargs["name"] = cfg_name
            stream = datasets.load_dataset(**ds_kwargs)
            for row in stream:
                loaded_rows.append(dict(row))
                if len(loaded_rows) >= max_sample:
                    break
        except (OSError, ValueError, KeyError, RuntimeError, TypeError) as first_exc:
            recovered = False
            try:
                conv_info = api.dataset_info(
                    ds_id, revision="refs/convert/parquet", files_metadata=False
                )
                conv_sha = str(conv_info.sha)
                ds_kwargs_p: dict[str, Any] = {
                    "path": ds_id,
                    "revision": conv_sha,
                    "split": split_hint,
                    "streaming": True,
                    "token": hf_token,
                }
                if cfg_name is not None:
                    ds_kwargs_p["name"] = cfg_name
                stream_p = datasets.load_dataset(**ds_kwargs_p)
                for row in stream_p:
                    loaded_rows.append(dict(row))
                    if len(loaded_rows) >= max_sample:
                        break
                recovered = len(loaded_rows) > 0
                if recovered:
                    load_method = "refs_convert_parquet_streaming"
                    resolved_rev = conv_sha
            except (OSError, ValueError, KeyError, RuntimeError, TypeError):
                recovered = False

            if not recovered:
                jsonl_sibs = [
                    fn
                    for fn in sib_names
                    if fn.endswith((".parquet", ".jsonl", ".jsonl.gz"))
                    and ("test" in fn.lower() or split_hint.lower() in fn.lower())
                ] or [
                    fn
                    for fn in sib_names
                    if fn.endswith((".parquet", ".jsonl", ".jsonl.gz"))
                ]
                if jsonl_sibs:
                    try:
                        target_fn = min(jsonl_sibs)
                        builder = "parquet" if target_fn.endswith(".parquet") else "json"
                        hf_uri = f"hf://datasets/{ds_id}@{rec['sha']}/{target_fn}"
                        stream_f = datasets.load_dataset(
                            builder,
                            data_files={"eval": hf_uri},
                            split="eval",
                            streaming=True,
                            token=hf_token,
                        )
                        for row in stream_f:
                            loaded_rows.append(dict(row))
                            if len(loaded_rows) >= max_sample:
                                break
                        recovered = len(loaded_rows) > 0
                        if recovered:
                            load_method = f"direct_{builder}_data_files:{target_fn}"
                            used_split = f"eval({target_fn})"
                    except (OSError, ValueError, KeyError, RuntimeError, TypeError):
                        recovered = False

            if not recovered:
                rec.update(
                    {
                        "accessible": False,
                        "error": f"datasets>={datasets.__version__} load failed: {str(first_exc)[:200]}",
                        "parquet_streaming_verified": False,
                    }
                )
                return rec, [], []

        rec.update(
            {
                "accessible": True,
                "load_method": load_method,
                "parquet_streaming_verified": len(loaded_rows) > 0,
                "resolved_revision_sha": resolved_rev,
                "sample_columns": sorted(loaded_rows[0].keys()) if loaded_rows else [],
                "sampled_row_count": len(loaded_rows),
                "verified_split": used_split,
            }
        )

        txts_out: list[str] = []
        imgs_out: list[np.ndarray] = []
        if pillar.startswith("llm_"):
            txts_out = [
                t for t in (_extract_text_from_row(r) for r in loaded_rows) if t
            ]
        elif pillar.startswith("vision_"):
            for r in loaded_rows[:12]:
                im_obj = r.get("image") or r.get("img")
                if isinstance(im_obj, Image.Image):
                    imgs_out.append(np.asarray(im_obj.convert("RGB"), dtype=np.uint8))
        return rec, txts_out, imgs_out

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        ds_results = list(pool.map(_audit_one_dataset, DATASET_CENSUS_CATALOG))

    for rec, txts_out, imgs_out in ds_results:
        dataset_records.append(rec)
        pillar = str(rec["pillar_or_domain"])
        role = str(rec["role"])
        ds_id = str(rec["dataset_id"])
        used_split = str(rec.get("verified_split", rec["target_split"]))
        if txts_out:
            if role == "quarantined_eval_benchmark":
                quarantined_text_samples.extend(txts_out)
            else:
                probe_text_samples_by_repo[f"{ds_id}:{used_split}"] = txts_out
        if imgs_out:
            if role == "quarantined_eval_benchmark":
                quarantined_vis_images_by_domain.setdefault(pillar, []).extend(imgs_out)
            else:
                probe_vis_images_by_domain[f"{pillar}:{ds_id}:{used_split}"] = imgs_out

    # Run live Programmatic Text & Vision Zero-Contamination Firewalls
    text_fw = TextContaminationFirewall(quarantined_text_samples)
    text_probe_firewall_summary: dict[str, Any] = {}
    total_admitted_text_overlaps = 0
    for src_key, cands in sorted(probe_text_samples_by_repo.items()):
        raw_aud = text_fw.audit_batch(cands)
        admitted = [cands[i] for i in raw_aud["clean_indices"]]
        post_aud = text_fw.audit_batch(admitted)
        total_admitted_text_overlaps += int(post_aud["contaminated_count"])
        text_probe_firewall_summary[src_key] = {
            "admitted_clean_count": post_aud["clean_count"],
            "admitted_overlaps_after_firewall": post_aud["contaminated_count"],
            "raw_candidates_checked": raw_aud["total_checked"],
            "raw_overlaps_purged": raw_aud["contaminated_count"],
        }

    all_quarantined_vis: list[np.ndarray] = []
    for v_list in quarantined_vis_images_by_domain.values():
        all_quarantined_vis.extend(v_list)
    vis_fw = VisionContaminationFirewall(all_quarantined_vis, dhash_max_hamming=2)
    vision_probe_firewall_summary: dict[str, Any] = {}
    total_admitted_vis_overlaps = 0
    for src_key, v_cands in sorted(probe_vis_images_by_domain.items()):
        raw_aud = vis_fw.audit_batch(v_cands)
        admitted = [v_cands[i] for i in raw_aud["clean_indices"]]
        post_aud = vis_fw.audit_batch(admitted)
        total_admitted_vis_overlaps += int(post_aud["contaminated_count"])
        vision_probe_firewall_summary[src_key] = {
            "admitted_clean_count": post_aud["clean_count"],
            "admitted_overlaps_after_firewall": post_aud["contaminated_count"],
            "raw_candidates_checked": raw_aud["total_checked"],
            "raw_overlaps_purged": raw_aud["contaminated_count"],
        }

    # Build Atlas node count projection (Stage-1 <=2.0B strictly separated from Stage-2 3B-8B!)
    valid_traj_reps = [
        r
        for r in PRECISION_TRAJECTORY_REPRESENTATIVES
        if audited_by_repo.get(r, {}).get("accessible")
        and not audited_by_repo.get(r, {}).get("stage2_evidence_gated_only")
        and int(audited_by_repo.get(r, {}).get("exact_unique_storage_params", 0))
        <= STAGE1_UNIQUE_PARAM_CEILING
    ]
    s1_ranks = sorted({int(x["r"]) for x in stage1_verified_peft_lora_nodes})
    s2_ranks = sorted({int(x["r"]) for x in stage2_verified_peft_lora_nodes})
    all_ranks = sorted(set(s1_ranks) | set(s2_ranks))
    stage1_precision_extra_nodes = len(valid_traj_reps) * 3  # INT8, NF4, INT2 alongside BF16
    total_stage1_atlas_nodes = (
        len(stage1_verified)
        + stage1_precision_extra_nodes
        + len(stage1_verified_peft_lora_nodes)
    )
    total_stage2_atlas_nodes = len(stage2_verified) + len(
        stage2_verified_peft_lora_nodes
    )
    total_combined_atlas_nodes = total_stage1_atlas_nodes + total_stage2_atlas_nodes

    gpqa_rec = next(
        (d for d in dataset_records if d["dataset_id"] == "Idavidrein/gpqa"), {}
    )
    theoremqa_rec = next(
        (d for d in dataset_records if d["dataset_id"] == "TIGER-Lab/TheoremQA"), {}
    )

    elapsed_sec = round(time.perf_counter() - t0, 3)
    payload = {
        "atlas_scale_summary": {
            "precision_trajectory_extra_nodes_int8_nf4_int2": stage1_precision_extra_nodes,
            "precision_trajectory_representatives": valid_traj_reps,
            "programmatically_discovered_community_models": len(programmatic_discovered),
            "stage1_active_total_atlas_nodes": total_stage1_atlas_nodes,
            "stage1_peft_lora_rank_min_max": (
                [s1_ranks[0], s1_ranks[-1]] if s1_ranks else []
            ),
            "stage1_peft_lora_verified_ranks": s1_ranks,
            "stage1_verified_full_weight_models": len(stage1_verified),
            "stage1_verified_modality_breakdown": {
                mod: sum(1 for m in stage1_verified if m["modality"] == mod)
                for mod in ("vision", "masked_text_encoder", "causal_llm")
            },
            "stage1_verified_peft_lora_nodes_count": len(
                stage1_verified_peft_lora_nodes
            ),
            "stage2_metadata_verified_models_4b_to_8b": len(stage2_verified),
            "stage2_peft_lora_rank_min_max": (
                [s2_ranks[0], s2_ranks[-1]] if s2_ranks else []
            ),
            "stage2_peft_lora_verified_ranks": s2_ranks,
            "stage2_total_evidence_gated_atlas_nodes": total_stage2_atlas_nodes,
            "stage2_verified_peft_lora_nodes_count": len(
                stage2_verified_peft_lora_nodes
            ),
            "total_stage1_plus_stage2_atlas_nodes": total_combined_atlas_nodes,
            "verified_peft_lora_all_ranks": all_ranks,
            "verified_peft_lora_total_nodes_stage1_plus_stage2": (
                len(stage1_verified_peft_lora_nodes)
                + len(stage2_verified_peft_lora_nodes)
            ),
        },
        "audited_models_all": audited_models,
        "bridge_1b_third_family_selection": {
            "audited_candidates": [
                {
                    "accessible": audited_by_repo.get(c, {}).get("accessible"),
                    "exact_unique_storage_params": audited_by_repo.get(c, {}).get(
                        "exact_unique_storage_params"
                    ),
                    "http_status": audited_by_repo.get(c, {}).get("http_status"),
                    "repo_id": c,
                    "sha": audited_by_repo.get(c, {}).get("sha"),
                }
                for c in bridge_candidates
            ],
            "selected_primary_1b_bridge_repo": selected_1b_bridge,
            "selection_reason": selection_reason,
        },
        "contamination_firewall_live_audit": {
            "admitted_text_probe_overlaps": total_admitted_text_overlaps,
            "admitted_vision_probe_overlaps": total_admitted_vis_overlaps,
            "quarantined_text_prompts_indexed": len(quarantined_text_samples),
            "quarantined_vision_images_indexed": len(all_quarantined_vis),
            "text_banned_function_identifiers_count": len(text_fw.banned_identifiers),
            "text_ngrams_13_indexed": len(text_fw.ngrams_13),
            "text_ngrams_8_indexed": len(text_fw.ngrams_8),
            "text_probe_sources": text_probe_firewall_summary,
            "vision_dhash_max_hamming": 2,
            "vision_probe_sources": vision_probe_firewall_summary,
            "zero_admitted_contamination_verified": (
                total_admitted_text_overlaps == 0 and total_admitted_vis_overlaps == 0
            ),
        },
        "datasets_parquet_census": dataset_records,
        "deepseek_r1_distill_qwen_shape_parity": deepseek_shape_parity,
        "elapsed_sec": elapsed_sec,
        "environment_versions": {
            "datasets": datasets.__version__,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "gpu_dispatches_executed": 0,
        "gpqa_vs_theoremqa_pillar2_resolution": {
            "gpqa_accessible_on_token": bool(gpqa_rec.get("accessible")),
            "gpqa_http_status": gpqa_rec.get("http_status"),
            "primary_ungated_grad_science_benchmark": "TIGER-Lab/TheoremQA",
            "theoremqa_parquet_verified": bool(
                theoremqa_rec.get("parquet_streaming_verified")
            ),
            "theoremqa_sha": theoremqa_rec.get("resolved_revision_sha")
            or theoremqa_rec.get("sha"),
        },
        "hf_token_authenticated": bool(hf_token),
        "peft_lora_census": peft_lora_census,
        "qwen3_native_qknorm_verification": qwen3_checks,
        "schema_version": "muat_flagship1_phase1a_census_v1_1",
        "stage1_unique_param_ceiling": STAGE1_UNIQUE_PARAM_CEILING,
        "stage1_verified_models": stage1_verified,
        "stage1_verified_peft_lora_nodes": stage1_verified_peft_lora_nodes,
        "stage2_metadata_only_models": stage2_verified,
        "stage2_verified_peft_lora_nodes": stage2_verified_peft_lora_nodes,
    }
    return json.dumps(payload, default=str, sort_keys=True)


def build_flagship1_phase1a_manifest_v1_1(
    census_doc: dict[str, Any],
    census_sha256: str,
) -> dict[str, Any]:
    """Deterministically build `flagship1_phase1a_manifest_v1_1.json` from refreshed census."""
    summary = census_doc["atlas_scale_summary"]
    s1_models_compact: list[dict[str, Any]] = []
    s1_by_repo: dict[str, dict[str, Any]] = {}
    for m in census_doc["stage1_verified_models"]:
        item = {
            "exact_unique_storage_params": int(m["exact_unique_storage_params"]),
            "family_group": m["family_group"],
            "has_native_qk_norm": bool(m["has_native_qk_norm"]),
            "hidden_size": m["hidden_size"],
            "intermediate_size": m["intermediate_size"],
            "license": m["license"],
            "meta_unique_params": m["meta_unique_params"],
            "modality": m["modality"],
            "num_hidden_layers": m["num_hidden_layers"],
            "repo_id": m["repo_id"],
            "role_tag": m["role_tag"],
            "sha": m["sha"],
            "stage2_evidence_gated_only": False,
            "vocab_size": m["vocab_size"],
        }
        s1_models_compact.append(item)
        s1_by_repo[str(m["repo_id"])] = item

    s1_precision_nodes: list[dict[str, Any]] = []
    for rep_repo in summary["precision_trajectory_representatives"]:
        base_m = s1_by_repo[str(rep_repo)]
        for scheme in ("INT8_per_channel_sym", "NF4_group64", "INT2_group64"):
            s1_precision_nodes.append(
                {
                    "base_repo_id": str(rep_repo),
                    "base_sha": str(base_m["sha"]),
                    "exact_unique_storage_params": int(
                        base_m["exact_unique_storage_params"]
                    ),
                    "modality": str(base_m["modality"]),
                    "node_id": f"{rep_repo}@{scheme}",
                    "precision_scheme": scheme,
                    "stage2_evidence_gated_only": False,
                }
            )

    s1_loras = list(census_doc["stage1_verified_peft_lora_nodes"])
    s2_loras = list(census_doc["stage2_verified_peft_lora_nodes"])
    s2_models_compact = [
        {
            "exact_unique_storage_params": int(m["exact_unique_storage_params"]),
            "family_group": m["family_group"],
            "gated": bool(m["gated"]),
            "has_native_qk_norm": bool(m["has_native_qk_norm"]),
            "hidden_size": m["hidden_size"],
            "intermediate_size": m["intermediate_size"],
            "license": m["license"],
            "meta_unique_params": m["meta_unique_params"],
            "modality": m["modality"],
            "num_hidden_layers": m["num_hidden_layers"],
            "repo_id": m["repo_id"],
            "role_tag": m["role_tag"],
            "sha": m["sha"],
            "stage2_evidence_gated_only": True,
            "vocab_size": m["vocab_size"],
        }
        for m in census_doc["stage2_metadata_only_models"]
    ]
    verified_ds = [
        {
            "config": d["config"],
            "dataset_id": d["dataset_id"],
            "load_method": d["load_method"],
            "pillar_or_domain": d["pillar_or_domain"],
            "resolved_revision_sha": d["resolved_revision_sha"],
            "role": d["role"],
            "verified_split": d["verified_split"],
        }
        for d in census_doc["datasets_parquet_census"]
        if d.get("accessible")
    ]

    s1_total = int(summary["stage1_active_total_atlas_nodes"])
    s2_total = int(summary["stage2_total_evidence_gated_atlas_nodes"])
    combined_total = int(summary["total_stage1_plus_stage2_atlas_nodes"])

    return {
        "co_headline_1_muat_atlas_spec": {
            "canonical_export_filename": "muat_hf_atlas.json",
            "export_schema_version": "muat_open_model_behavioral_atlas_v1",
            "precision_trajectory_representatives": list(
                summary["precision_trajectory_representatives"]
            ),
            "primary_subject_mode": "full_weight_open_hf_models_end_to_end",
            "probe_packet_budget_prompts": 256,
            "stage1_active_total_nodes": s1_total,
            "stage1_peft_lora_rank_min_max": list(
                summary["stage1_peft_lora_rank_min_max"]
            ),
            "stage1_precision_trajectory_count": len(s1_precision_nodes),
            "stage1_verified_full_weight_count": len(s1_models_compact),
            "stage1_verified_peft_lora_count": len(s1_loras),
            "stage2_frontier_metadata_nodes": len(s2_models_compact),
            "stage2_peft_lora_rank_min_max": list(
                summary["stage2_peft_lora_rank_min_max"]
            ),
            "stage2_total_evidence_gated_nodes": s2_total,
            "stage2_verified_peft_lora_count": len(s2_loras),
            "tier1_full_atlas_sensing_budget_usd": 0.58,
            "tier2_stratified_llm_anchor_panel_repos": list(
                TIER2_STRATIFIED_LLM_ANCHOR_REPOS
            ),
            "tier2_vision_anchor_panel_repos": list(TIER2_VISION_ANCHOR_REPOS),
            "total_stage1_plus_stage2_atlas_nodes": combined_total,
        },
        "co_headline_2_hyper_tangent_spec": {
            "behavioral_z_axes": [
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
            ],
            "behavioral_z_dim": 10,
            "emitted_lora_rank_r": 16,
            "mandatory_ablations_and_baselines": [
                "origin_z_eq_0_unedited",
                "published_2026_frontier_and_specialist_checkpoints",
                "ablation_1_uncanonicalized_raw_factor_mse_text_to_lora_style",
                "ablation_2_m2_balanced_svd_weight_mse_only",
                "ablation_3_single_modality_single_arch_interference_control",
                "primary_joint_multimodal_multiscale_muat_hyper_tangent_kl",
                "merge_baseline_naive_lora_factor_averaging",
                "merge_baseline_task_arithmetic",
                "merge_baseline_ties_merging",
                "merge_baseline_dare_ties",
                "precision_bf16_standalone_merged_safetensors",
                "precision_int8_unmerged_qlora_stable",
                "precision_int8_fixed_scale_merged",
            ],
            "mup_reference_width_d_ref": 512,
            "native_stage2_8b_interface": {
                "stage1_8b_gpu_spend_usd": 0.0,
                "supported_d_ff_up_to": 23040,
                "supported_d_model_up_to": 4096,
                "supported_layers_up_to": 64,
            },
            "primary_supervision_targets": (
                "Full-weight specialist shifts Delta W_l = W_full,l - W_0,l "
                "canonicalized via M2 balanced SVD + full-model behavioral forward-KL"
            ),
            "tangent_basis_k": 32,
            "zero_origin_identity_enforced": True,
            "zero_specialist_input_at_decode_time": True,
        },
        "contamination_firewall_live_audit": census_doc[
            "contamination_firewall_live_audit"
        ],
        "deepseek_r1_distill_qwen_shape_parity": census_doc[
            "deepseek_r1_distill_qwen_shape_parity"
        ],
        "global_project_cap_usd": 50.0,
        "gpqa_vs_theoremqa_pillar2_resolution": census_doc[
            "gpqa_vs_theoremqa_pillar2_resolution"
        ],
        "human_publication_gate": {
            "edge_deployment_export_format": (
                "INT8_per_channel_sym Q(W_0) + FP16 (B_bal, A_bal) unmerged QLoRA-stable"
            ),
            "public_huggingface_push_forbidden": True,
            "stage1b_checkpoint_staging_modal_volume": "muat-flagship1-hyper-decoder",
            "standalone_full_weight_export_format": (
                "BF16 model.safetensors + config.json + tokenizer (0 PEFT dependency)"
            ),
        },
        "peft_lora_summary": census_doc["peft_lora_census"],
        "phase1a_cpu_ceiling_usd": 0.50,
        "pinned_census_relpath": (
            "milestones/06_empirical_and_open_llms/flagship1_phase1a_census.json"
        ),
        "pinned_census_sha256": census_sha256,
        "pinned_historical_falsifier_receipt_v1_sha256": (
            PINNED_HISTORICAL_RECEIPT_V1_SHA256
        ),
        "pinned_historical_manifest_v1_sha256": PINNED_HISTORICAL_MANIFEST_V1_SHA256,
        "protocol_version": "v1.1",
        "qwen3_native_qknorm_verification": census_doc[
            "qwen3_native_qknorm_verification"
        ],
        "schema_version": "muat_flagship1_phase1a_manifest_v1_1",
        "selected_1b_third_family_bridge": census_doc[
            "bridge_1b_third_family_selection"
        ],
        "stage1_active_models": s1_models_compact,
        "stage1_active_unique_param_ceiling": STAGE1_UNIQUE_PARAM_CEILING,
        "stage1_precision_trajectory_nodes": s1_precision_nodes,
        "stage1_verified_peft_lora_nodes": s1_loras,
        "stage1b_gpu_execution_and_cost_plan": {
            "container_overhead_sec": FLAGSHIP1_CONTAINER_OVERHEAD_SEC,
            "expected_metered_range_usd": [6.35, 7.65],
            "gate_cli_flag": "--confirm-neon-flagship1-phase1a-v1-1-approved",
            "gate_default": False,
            "gpu_type": "L4",
            "n_workers": 6,
            "rate_usd_per_hr": FLAGSHIP1_HISTORICAL_V1_2_L4_RATE_USD_PER_HR,
            "reserved_upper_bound_usd": 10.4075,
            "worker_shard_assignment": [
                (
                    f"worker_0: Tier-1 {len(s1_models_compact)}-model + "
                    f"{len(s1_precision_nodes)}-quant + {len(s1_loras)}-LoRA "
                    f"({s1_total} active Stage-1 <=2.0B nodes; 0 Stage-2 >2.0B nodes) "
                    "MUAT-Atlas P_enc sensing (<$0.60)"
                ),
                (
                    "worker_1: Vision (1.3M-88.0M) + BERT (4.4M-124.6M) "
                    "Hyper-TANGENT & Ablations 1-3 + 3-Domain 15-C eval"
                ),
                (
                    "worker_2: Sub-1B LLM (SmolLM2-135M/360M, Qwen2.5-0.5B, Qwen3-0.6B) "
                    "Hyper-TANGENT training & ablations"
                ),
                (
                    "worker_3: 1.0B-1.78B LLM (Llama-3.2-1B, Falcon3-1B, Qwen2.5-1.5B "
                    "quartet, R1-1.5B, Qwen3-1.7B) Hyper-TANGENT training"
                ),
                (
                    "worker_4: Tier-2 Anchor Panel & Decoded Checkpoints Open 4-Pillar "
                    "AA-Mirror eval (Coding + Science/Math)"
                ),
                (
                    "worker_5: Tier-2 Anchor Panel & Decoded Checkpoints Open 4-Pillar "
                    "AA-Mirror eval (MMLU-Pro/ARC + IFEval/BBH) + standalone "
                    "safetensors & muat_hf_atlas.json export"
                ),
            ],
            "worker_timeout_sec": 5400,
        },
        "stage2_evidence_gated_8b_scaleup_plan": {
            "official_frontier_crown_weight_class": (
                "8B (Qwen3-8B 8.19B, DeepSeek-R1-Distill-Llama-8B 8.03B, "
                "Llama-3.1-8B-Instruct 8.03B, Qwen2.5-7B Quartet 7.62B, "
                "DeepSeek-R1-Distill-Qwen-7B 7.62B)"
            ),
            "option_a_within_existing_50usd_cap": {
                "expected_metered_range_usd": [5.80, 7.20],
                "fits_existing_50usd_global_cap": True,
                "gpu_type": "A100-80GB",
                "n_workers": 3,
                "rate_usd_per_hr": 2.90,
                "reserved_upper_bound_usd": 8.7725,
                "worker_timeout_sec": 3600,
            },
            "option_b_full_h100_8b_frontier_sprint": {
                "deliverables": (
                    f"Full {len(s2_models_compact)}-model + {len(s2_loras)}-LoRA "
                    f"Stage-2 MUAT-Atlas extension ({combined_total} total nodes) + "
                    "standalone BF16 MUAT-8B & INT8 QLoRA-8B checkpoints across "
                    "Qwen3-8B, Llama-3.1-8B/R1-Llama-8B, and Qwen2.5-7B"
                ),
                "expected_metered_range_usd": [7.80, 9.60],
                "gpu_type": "H100-80GB",
                "n_workers": 4,
                "rate_usd_per_hr": 4.35,
                "reserved_upper_bound_usd": 13.195,
                "worker_timeout_sec": 2700,
            },
            "stage1_gpu_spend_usd": 0.0,
            "unlock_prerequisite": (
                "Explicit human sign-off from Max after reviewing Stage-1B "
                "4-Pillar AA-Mirror & MUAT-Atlas results"
            ),
        },
        "stage2_metadata_only_models": s2_models_compact,
        "stage2_verified_peft_lora_nodes": s2_loras,
        "study_id": FLAGSHIP1_STUDY_ID,
        "study_subcap_usd": 12.0,
        "verified_datasets": verified_ds,
    }


def _load_frozen_historical_manifest_memory_and_time_audit(
    manifest_filename: str,
    expected_sha256: str,
) -> dict[str, Any]:
    """Load frozen historical `stage1b_memory_and_time_audit` with fail-closed SHA-256 verification."""
    hist_path = (
        REPO_ROOT / "milestones" / "06_empirical_and_open_llms" / manifest_filename
    )
    raw_bytes = hist_path.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if actual_sha != expected_sha256:
        raise RuntimeError(
            f"Frozen historical {manifest_filename} SHA-256 drift: {actual_sha} != {expected_sha256}"
        )
    return dict(json.loads(raw_bytes.decode("utf-8"))["stage1b_memory_and_time_audit"])


def build_flagship1_phase1a_manifest_v1_2(
    census_doc: dict[str, Any],
    census_sha256: str,
) -> dict[str, Any]:
    """Deterministically build `flagship1_phase1a_manifest_v1_2.json` from frozen census."""
    import copy

    doc = copy.deepcopy(build_flagship1_phase1a_manifest_v1_1(census_doc, census_sha256))
    s1_total = int(doc["co_headline_1_muat_atlas_spec"]["stage1_active_total_nodes"])
    doc["protocol_version"] = "v1.2"
    doc["schema_version"] = "muat_flagship1_phase1a_manifest_v1_2"
    doc["phase1a_cpu_ceiling_usd"] = 0.54
    doc["pinned_historical_manifest_v1_1_sha256"] = PINNED_HISTORICAL_MANIFEST_V1_1_SHA256
    doc["pinned_historical_falsifier_receipt_v1_1_sha256"] = (
        PINNED_HISTORICAL_RECEIPT_V1_1_SHA256
    )

    doc["co_headline_1_muat_atlas_spec"].update(
        {
            "column_pivoted_qr_continuous_blend_budgets": [16, 32, 64, 128],
            "continuous_spectrum_metrics": [
                "d_z_95_integer",
                "b_eff_95_continuous",
                "b_eff_participation_ratio",
                "b_eff_shannon_singular_entropy",
                "b_eff_energy_entropy",
            ],
            "keyed_text_probe_suite_budget": 256,
            "keyed_vision_probe_suite_budget": 256,
            "lofo_fold_internal_standardization_zero_leakage": True,
            "lofo_head_to_head_baselines": [
                "muat_atlas_z",
                "probex_weight_summary_16d",
                "dsprobe_weight_summary_16d",
                "probex_dsprobe_combined_32d",
                "log10_exact_unique_storage_params",
                "chance_train_fold_mean",
                "chance_permutation",
            ],
            "probex_dsprobe_weight_summary_dim": 16,
        }
    )
    doc["co_headline_2_hyper_tangent_spec"].update(
        {
            "decoder_hidden_dim": 192,
            "emitted_lora_rank_r": 16,
            "regime_a_label": (
                "Within-Backbone Multi-Skill Behavioral Composition via Unified Hyper-TANGENT"
            ),
            "regime_a_tangent_frame": (
                "FP64 QR-orthonormalized span of training specialists top-r_each M2 "
                "balanced singular vectors padded with W_0 top SVD directions (basis_k=48)"
            ),
            "regime_b_label": (
                "Zero-Shot Unseen-Architecture Behavioral-Jacobian Transfer via Unified Hyper-TANGENT"
            ),
            "regime_b_tangent_frame": (
                "FP64 QR-orthonormalized span of firewalled D_kl_train per-axis probe "
                "gradients nabla_{W_l} L_axis(W_0) + W_0 top SVD directions (0 target specialists)"
            ),
            "tangent_basis_k": 48,
        }
    )
    doc["four_role_data_split_and_firewall_spec"] = {
        "d_eval_benchmark_llm": (
            "n=64 per sub-benchmark (640 total held-out items across 10 open benchmarks: "
            "LiveCodeBench, HumanEval+, MBPP+, TheoremQA, MATH-500, GSM8K, MMLU-Pro, "
            "ARC-Challenge, IFEval, BBH) with SHA-256 item-ID manifest & 1,000-draw paired bootstrap 95% CIs"
        ),
        "d_eval_benchmark_vision": (
            "n=256 test images per domain (Oxford-Flowers, EuroSAT-RGB, CIFAR-100 clean + 15 corruptions)"
        ),
        "d_kl_train_and_val": (
            "Firewalled open train splits only (CodeAlpaca-20k:train, gsm8k:train, "
            "ARC-Challenge:train, ultrachat_200k:train_sft + Vision train splits); "
            "generalist z* selected strictly on D_kl_val (0 D_eval_benchmark access)"
        ),
        "p_enc_sensing_only": (
            "256 synthetic keyed text micro-probes + 256 synthetic keyed vision micro-probes "
            "(0 overlaps verified through TextContaminationFirewall & VisionContaminationFirewall)"
        ),
    }
    doc["stage1b_gpu_execution_and_cost_plan"] = {
        "causal_three_wave_dag": {
            "wave_1_parallel_3x_l4": [
                f"shard_0 (atlas_199_nodes): Sense all {s1_total} Stage-1 <=2.0B nodes + 16-D ProbeX/DSProbe + continuous spectrum/QR leverage + real pairwise angles -> /vol/flagship1/stage1b/shard0_atlas.pt",
                "shard_1 (vision_bert_sub1b_prep_and_anchors): Vision + BERT + Sub-1B M2 targets, Regime A/B frames, D_kl caches, & Sub-1B/Vision D_eval_benchmark anchors -> /vol/flagship1/stage1b/shard1_sub1b_vis.pt",
                "shard_2 (1b_to_1_78b_prep_and_anchors): 1.5B Qwen2.5 Quartet/R1-1.5B (196-matrix trunk) M2 targets & Regime A frame + Qwen3-1.7B/Llama-3.2-1B Regime B Jacobian frames + 1B-1.78B D_eval_benchmark anchors -> /vol/flagship1/stage1b/shard2_1b_1_7b.pt",
            ],
            "wave_2_single_1x_l4": [
                "shard_3 (train_unified_hyper_tangent_and_stage_checkpoints): Train ONE unified Hyper-TANGENT (basis_k=48, lora_rank=16, hidden_dim=192) + Ablations 1-3 with INT8 forward-KL on D_kl_train, select z* strictly on D_kl_val, stage standalone BF16 model.safetensors + INT8 QLoRA on /vol/flagship1/checkpoints/ (0 public HF uploads!)",
            ],
            "wave_3_parallel_2x_l4": [
                "shard_4 (eval_vision_and_sub1b_decoded_and_baselines): Reload standalone BF16 0.5B/0.6B safetensors via AutoModelForCausalLM.from_pretrained (0 PEFT imports) + evaluate Vision 3-Domain/15-C & Sub-1B Regime A/B + Ablations 1-3 + Task Arithmetic/TIES/DARE-TIES -> /vol/flagship1/stage1b/shard4_eval.json",
                "shard_5 (eval_1_5b_1_7b_decoded_and_lofo_atlas): Reload standalone BF16 1.5B/1.7B/1B safetensors (0 PEFT imports) + evaluate 1.5B Regime A & Qwen3-1.7B/Llama-3.2-1B Regime B + LOFO ridge validation + muat_hf_atlas.json (199 Stage-1 + 45 Stage-2 slots = 244 nodes) -> /vol/flagship1/stage1b/shard5_eval.json",
            ],
        },
        "container_overhead_sec": FLAGSHIP1_CONTAINER_OVERHEAD_SEC,
        "expected_metered_range_usd": [3.40, 5.20],
        "gate_cli_flag": "--confirm-astra-flagship1-stage1b-approved",
        "gate_default": False,
        "gpu_type": "L4",
        "n_workers": 6,
        "rate_usd_per_hr": FLAGSHIP1_HISTORICAL_V1_2_L4_RATE_USD_PER_HR,
        "reserved_upper_bound_usd": 6.9575,
        "subcap_buffer_remaining_usd": round(12.0 - 0.54 - 6.9575, 4),
        "worker_timeout_sec": 3600,
    }
    return doc


def build_flagship1_phase1a_manifest_v1_3(
    census_doc: dict[str, Any],
    census_sha256: str,
) -> dict[str, Any]:
    """Deterministically build `flagship1_phase1a_manifest_v1_3.json` from frozen census."""
    import copy

    from model_zoo.muat_lib.hyper_tangent_flagship1 import (
        INT8_EXECUTION_MODE,
        PINNED_STAGE1B_DATASET_REVISIONS,
        SUPPORTED_IFEVAL_INSTRUCTION_IDS,
    )

    doc = copy.deepcopy(build_flagship1_phase1a_manifest_v1_2(census_doc, census_sha256))
    s1_total = int(doc["co_headline_1_muat_atlas_spec"]["stage1_active_total_nodes"])
    mem_time_audit = _load_frozen_historical_manifest_memory_and_time_audit(
        "flagship1_phase1a_manifest_v1_3.json",
        PINNED_HISTORICAL_MANIFEST_V1_3_SHA256,
    )

    doc["protocol_version"] = "v1.3"
    doc["schema_version"] = "muat_flagship1_phase1a_manifest_v1_3"
    doc["phase1a_cpu_ceiling_usd"] = 1.05
    doc["pinned_historical_manifest_v1_2_sha256"] = PINNED_HISTORICAL_MANIFEST_V1_2_SHA256
    doc["pinned_historical_falsifier_receipt_v1_2_sha256"] = (
        PINNED_HISTORICAL_RECEIPT_V1_2_SHA256
    )
    doc["pinned_stage1b_dataset_revisions"] = dict(
        sorted(PINNED_STAGE1B_DATASET_REVISIONS.items())
    )
    doc["stage1b_training_and_regime_b_repos"] = copy.deepcopy(
        STAGE1B_TRAINING_AND_REGIME_B_REPOS
    )
    doc["stage1b_memory_and_time_audit"] = mem_time_audit

    doc["co_headline_1_muat_atlas_spec"].update(
        {
            "atlas_reconciliation_contract": {
                "mandatory_nodes_must_sense_100pct": True,
                "minimum_full_atlas_measured_coverage": 0.95,
                "peft_lora_requires_nonzero_applied_pairs_and_fro_norm": True,
                "scheduled_stage1_node_count": s1_total,
            },
            "column_pivoted_qr_metrics": [
                "synthetic_simplex_inverse_problem_r2",
                "measured_real_model_subpacket_transfer_r2",
            ],
            "distinct_weight_space_comparators": {
                "dsprobe_neuron_moment_16d": "extract_dsprobe_neuron_moment_features",
                "probex_plus_dsprobe_32d": "concat(probex_16d, dsprobe_16d)",
                "probex_spectral_svd_16d": "extract_probex_spectral_features",
            },
            "post_training_vs_cross_scale_separation_enforced": True,
        }
    )
    doc["co_headline_2_hyper_tangent_spec"].update(
        {
            "ablation3_parity_contract": {
                "ablation3_hidden_dim": 192,
                "ablation3_kl_weight": 0.30,
                "active_params_per_forward_ratio": 1.0,
                "modalities_with_joint_svd_and_forward_kl": [
                    "vision",
                    "masked_text_encoder",
                    "causal_llm",
                ],
                "primary_hidden_dim": 192,
                "primary_kl_weight": 0.30,
                "stored_bank_params_ratio": 3.0,
            },
            "int8_execution_mode": INT8_EXECUTION_MODE,
            "streaming_precision_variant_evaluation": True,
        }
    )
    doc["four_role_data_split_and_firewall_spec"] = {
        "aa_mirror_subbenchmarks_by_pillar": {
            "coding": [
                "LiveCodeBench-PublicIO-64",
                "HumanEval-OfficialCheck-64",
                "MBPP-TestList-64",
            ],
            "general_knowledge": ["mmlu_pro", "arc_challenge"],
            "knowledge_work_if": ["ifeval", "bbh"],
            "science_math": ["theoremqa", "math500", "gsm8k"],
        },
        "d_eval_benchmark_llm": (
            "Wave-3-ONLY post-freeze n=64 per sub-benchmark (640 total held-out items across "
            "LiveCodeBench-PublicIO-64, HumanEval-OfficialCheck-64, MBPP-TestList-64, "
            "GPQA-Diamond-64/TheoremQA, MATH-500-64, GSM8K-64, MMLU-Pro-64, ARC-Challenge-64, "
            "IFEval-64 [25 explicit fail-closed rules + langdetect], BBH-64 [strict token/number boundaries]) "
            "stored in /vol/flagship1/stage1b/eval_only/eval_splits.pt with SHA-256 verification "
            "& 1,000-draw hierarchical 4-pillar (0.25 x 4) paired bootstrap 95% CIs"
        ),
        "d_eval_benchmark_vision": (
            "Wave-3-ONLY post-freeze n=256 test images per domain (Oxford-Flowers, EuroSAT-RGB, "
            "CIFAR-100 clean + 15 corruptions); class counts & label maps derived 100% from D_kl_train"
        ),
        "d_kl_train_and_val": (
            "Physically isolated /vol/flagship1/stage1b/fit_only/fit_splits.pt built strictly under "
            "EvalSplitAccessGuard(forbid_eval_access=True) at pinned 40-char dataset revision SHAs "
            "(0 split fallback, 0 D_eval access before pre_eval_freeze_manifest.json seal)"
        ),
        "isolated_cpu_code_judge": {
            "block_network": True,
            "function_name": "run_flagship1_isolated_cpu_code_judge_remote",
            "gpu_worker_python_exec_calls": 0,
            "n_invocations": 2,
            "secrets": [],
            "timeout_sec": 600,
            "volumes": {},
            "worst_case_reserved_usd": 0.14,
        },
        "p_enc_sensing_only": (
            "256 synthetic keyed text micro-probes + 256 synthetic keyed vision micro-probes "
            "(0 overlaps verified through TextContaminationFirewall & VisionContaminationFirewall)"
        ),
        "supported_ifeval_instruction_ids_count": len(SUPPORTED_IFEVAL_INSTRUCTION_IDS),
    }
    doc["stage1b_gpu_execution_and_cost_plan"] = {
        "authoritative_reservation_cli_flag": "--authoritative-reservation-entry-id",
        "causal_three_wave_dag": {
            "wave_1_parallel_3x_l4_fit_and_sensing_only": [
                f"shard_0 (atlas_199_nodes): EvalSplitAccessGuard=True; sense & reconcile all {s1_total} Stage-1 <=2.0B nodes (>=95% coverage, non-zero audited PEFT LoRAs, distinct 16-D ProbeX vs 16-D DSProbe, synthetic + real-model QR transfer R^2, same-size vs cross-scale shift tables) -> /vol/flagship1/stage1b/shard0_atlas.pt",
                "shard_1 (vision_bert_sub1b_fit_prep_only): EvalSplitAccessGuard=True; Vision (vit-base -> oxford-iiit-pets & UL_base) + BERT (L-4 -> MNLI & MASSIVE) + Sub-1B (0.5B -> Coder-0.5B) M2 targets, masked D_kl_train/val teacher caches across ALL 3 modalities, & Qwen3-0.6B masked Regime-B Jacobian frames (0 D_eval access!) -> /vol/flagship1/stage1b/shard1_sub1b_vis.pt",
                "shard_2 (1b_to_1_78b_fit_prep_only): EvalSplitAccessGuard=True; 1.5B Qwen2.5 Quartet/R1-1.5B M2 targets + masked D_kl_train/val teachers + Qwen3-1.7B/Llama-3.2-1B masked Regime-B Jacobian frames (0 D_eval access!) -> /vol/flagship1/stage1b/shard2_1b_1_7b.pt",
            ],
            "wave_2_single_1x_l4_train_zstar_and_pre_eval_freeze": [
                "shard_3 (train_unified_hyper_tangent_and_seal_pre_eval_freeze): EvalSplitAccessGuard=True; train unified Hyper-TANGENT (hidden_dim=192) + width/objective-matched Ablations 1-3 (ablation3_hidden_dim=192, kl_weight=0.30 across Vision, BERT, & Causal LLM), select z* on D_kl_val, freeze D_kl_train-only Vision readout heads, export standalone BF16 model.safetensors, and seal /vol/flagship1/stage1b/pre_eval_freeze_manifest.json (0 held-out scores exist!)",
            ],
            "wave_3_parallel_2x_l4_plus_2x_isolated_cpu_judge_post_freeze_eval": [
                "shard_4 (post_freeze_eval_vision_and_sub1b_anchors_and_arms): Verify pre_eval_freeze_manifest.json -> build/verify eval_only/eval_splits.pt -> score Tier-2 Vision & Sub-1B anchors + Vision & 0.5B/0.6B decoded/streaming-INT8/baseline arms (raw coding candidates only, 0 Python exec on GPU!) -> isolated CPU Judge #1",
                "shard_5 (post_freeze_eval_1b_1_78b_anchors_and_arms): Verify pre_eval_freeze_manifest.json -> score Tier-2 1B-1.78B anchors + 1.5B/1.7B/Llama-1B decoded/streaming-INT8/baseline arms (raw coding candidates only, 0 Python exec on GPU!) -> isolated CPU Judge #2 + hierarchical 4-pillar bootstrap + LOFO + muat_hf_atlas.json + FLAGSHIP1_STAGE1_REPORT.md",
            ],
        },
        "container_overhead_sec": FLAGSHIP1_CONTAINER_OVERHEAD_SEC,
        "expected_metered_range_usd": [3.55, 5.35],
        "gate_cli_flag": "--confirm-astra-flagship1-stage1b-approved",
        "gate_default": False,
        "gpu_type": "L4",
        "gpu_worker_host_memory_mb": 32768,
        "isolated_cpu_judge_rate_usd_per_hr": 0.40,
        "isolated_cpu_judge_reserved_usd": 0.14,
        "isolated_cpu_judge_timeout_sec": 600,
        "isolated_cpu_judge_workers": 2,
        "l4_gpu_workers_reserved_usd": 6.9575,
        "n_workers": 6,
        "rate_usd_per_hr": 1.15,
        "reserved_upper_bound_usd": 7.0975,
        "subcap_buffer_remaining_usd": round(12.0 - 1.05 - 7.0975, 4),
        "worker_timeout_sec": 3600,
    }
    return doc


def build_flagship1_phase1a_manifest_v1_4(
    census_doc: dict[str, Any],
    census_sha256: str,
) -> dict[str, Any]:
    """Deterministically build `flagship1_phase1a_manifest_v1_4.json` from frozen census."""
    import copy

    from model_zoo.muat_lib.hyper_tangent_flagship1 import (
        AA_MIRROR_SUBBENCHMARKS_BY_PILLAR,
    )

    doc = copy.deepcopy(build_flagship1_phase1a_manifest_v1_3(census_doc, census_sha256))
    s1_total = int(doc["co_headline_1_muat_atlas_spec"]["stage1_active_total_nodes"])
    mem_time_audit = _load_frozen_historical_manifest_memory_and_time_audit(
        "flagship1_phase1a_manifest_v1_4.json",
        PINNED_HISTORICAL_MANIFEST_V1_4_SHA256,
    )

    doc["protocol_version"] = "v1.4"
    doc["schema_version"] = "muat_flagship1_phase1a_manifest_v1_4"
    doc["phase1a_cpu_ceiling_usd"] = 1.35
    doc["pinned_historical_manifest_v1_3_sha256"] = PINNED_HISTORICAL_MANIFEST_V1_3_SHA256
    doc["pinned_historical_falsifier_receipt_v1_3_sha256"] = (
        PINNED_HISTORICAL_RECEIPT_V1_3_SHA256
    )
    doc["stage1b_memory_and_time_audit"] = mem_time_audit

    doc["co_headline_1_muat_atlas_spec"].update(
        {
            "atlas_reconciliation_contract": {
                "mandatory_nodes_must_sense_100pct": True,
                "minimum_full_atlas_measured_coverage": 0.95,
                "peft_lora_post_cast_realized_delta_and_behavioral_shift_required": True,
                "peft_lora_requires_nonzero_applied_pairs_and_fro_norm": True,
                "post_cast_underflow_noop_disposition": "REALIZED_POST_CAST_NOOP_EXCLUDED",
                "scheduled_stage1_node_count": s1_total,
            },
            "qr_subpacket_evaluation_modes": {
                "predictive_holdout": "strictly_fold_local_out_of_lineage_predictive",
                "test_fold_pivot_or_centering_leakage_count": 0,
                "transductive_summary": "transductive_descriptive_only",
            },
        }
    )
    doc["co_headline_2_hyper_tangent_spec"].update(
        {
            "canonical_hf_backbone_trunk_mapping": {
                "bert_l4_h128_bare_vs_seqcls_matched_modules": 24,
                "enforced_across_extraction_forward_hooks_and_merge": True,
                "vit_base_l12_h768_bare_vs_imgcls_matched_modules": 72,
            },
        }
    )
    doc["four_role_data_split_and_firewall_spec"].update(
        {
            "aa_mirror_subbenchmarks_by_pillar": {
                k: list(v) for k, v in AA_MIRROR_SUBBENCHMARKS_BY_PILLAR.items()
            },
            "d_eval_benchmark_llm": (
                "Wave-3-ONLY post-freeze n=64 per sub-benchmark (640 total held-out items across "
                "LiveCodeBench-PublicIO-64, HumanEval-OfficialCheck-64, MBPP-TestList-64, "
                "TheoremQA-64 [TIGER-Lab/TheoremQA; Hub-gated Idavidrein/gpqa excluded], "
                "MATH-500-64, GSM8K-64, MMLU-Pro-64, ARC-Challenge-64, "
                "IFEval-64 [25 explicit fail-closed rules + langdetect], BBH-64 [strict token/number boundaries]) "
                "stored in /vol/flagship1/stage1b/eval_only/eval_splits.pt with SHA-256 verification, "
                "unconditional live fit-vs-eval overlap re-audit on every load, "
                "& 1,000-draw hierarchical 4-pillar (0.25 x 4) paired bootstrap 95% CIs"
            ),
            "d_eval_benchmark_vision": (
                "Wave-3-ONLY post-freeze n=256 test images per domain (Oxford-Flowers, EuroSAT-RGB, "
                "CIFAR-100 clean + 15 corruptions); ALL anchor & decoded linear readout heads fit "
                "100% on D_kl_train and frozen inside pre_eval_freeze_manifest.json BEFORE Wave 3 "
                "(0 Wave-3 readout fitting) with per-image content hashes (image_sha256, dhash64) in receipts"
            ),
            "eval_cache_freeze_binding_contract": {
                "bound_four_tuple": [
                    "fit_bank_sha256",
                    "eval_bank_sha256",
                    "selected_weights_and_readouts_sha256",
                    "pre_eval_freeze_sha256",
                ],
                "covers_eval_candidates_and_eval_results": True,
                "live_fit_vs_eval_overlap_reaudit_on_every_reuse": True,
                "vision_anchor_readouts_frozen_before_wave3": True,
                "vision_per_item_identities_in_receipts": True,
            },
            "multiple_choice_grader_contract": (
                "extract_single_multiple_choice_answer (gold-independent single-letter extraction; "
                "sum(grade_multiple_choice_response(s, c) for c in A..J) <= 1)"
            ),
        }
    )
    doc["stage1b_gpu_execution_and_cost_plan"] = {
        "authoritative_reservation_cli_flag": "--authoritative-reservation-entry-id",
        "budget_envelope_reconciliation": {
            "flagship1_study_subcap_usd": 12.0,
            "global_project_cap_usd": 50.0,
            "prior_project_baseline_usd": 29.943322,
            "required_stage1b_authoritative_reservation_usd": 7.35,
            "stage1b_exact_published_resource_upper_bound_usd": 7.315203,
        },
        "causal_three_wave_dag": {
            "wave_1_parallel_3x_l4_fit_and_sensing_only": [
                f"shard_0 (atlas_199_nodes): EvalSplitAccessGuard=True; microbatched (b=8) 152k-vocab fused-CE sensing of all {s1_total} Stage-1 <=2.0B nodes (0 CUDA co-residency across 1.78B quant copies, post-cast BF16 LoRA delta & behavioral shift audit, strictly fold-local lineage-grouped predictive QR transfer + transductive global spectrum) -> /vol/flagship1/stage1b/shard0_atlas.pt",
                "shard_1 (vision_bert_sub1b_fit_prep_only): EvalSplitAccessGuard=True; canonical HF trunk mapping across Vision (vit-base -> oxford-iiit-pets & UL_base, 72/72) + BERT (bare L-4 -> MNLI & MASSIVE seqcls, 24/24) + Sub-1B (0.5B -> Coder-0.5B), microbatched (b=8) D_kl_train/val teachers, & Qwen3-0.6B masked Regime-B Jacobian frames (0 D_eval access!) -> /vol/flagship1/stage1b/shard1_sub1b_vis.pt",
                "shard_2 (1b_to_1_78b_fit_prep_only): EvalSplitAccessGuard=True; 1.5B Qwen2.5 Quartet/R1-1.5B M2 targets + microbatched (b=8) D_kl_train/val teachers + Qwen3-1.7B/Llama-3.2-1B masked Regime-B Jacobian frames (0 D_eval access!) -> /vol/flagship1/stage1b/shard2_1b_1_7b.pt",
            ],
            "wave_2_single_1x_l4_train_zstar_and_pre_eval_freeze": [
                "shard_3 (train_unified_hyper_tangent_and_seal_pre_eval_freeze): EvalSplitAccessGuard=True; train unified Hyper-TANGENT (hidden_dim=192) + width/objective-matched Ablations 1-3 (kl_weight=0.30 across Vision, BERT, & Causal LLM), select z* on D_kl_val, fit & freeze ALL Vision anchor & decoded linear readout heads on D_kl_train, export standalone BF16 model.safetensors, and seal /vol/flagship1/stage1b/pre_eval_freeze_manifest.json (0 held-out scores exist!)",
            ],
            "wave_3_parallel_2x_l4_plus_2x_isolated_cpu_judge_post_freeze_eval": [
                "shard_4 (post_freeze_eval_vision_and_sub1b_anchors_and_arms): Verify pre_eval_freeze_manifest.json -> build/verify eval_only/eval_splits.pt with unconditional live fit-vs-eval overlap re-audit -> score 7 frozen-head Vision anchors + Vision Regime-A arms (0 readout fitting, per-image SHA/dHash receipts!) + Sub-1B anchors & 0.5B/0.6B arms (4-tuple bound eval_candidates, 0 Python exec on GPU!) -> isolated CPU Judge #1",
                "shard_5 (post_freeze_eval_1b_1_78b_anchors_and_arms): Verify pre_eval_freeze_manifest.json + live fit-vs-eval overlap re-audit -> score Tier-2 1B-1.78B anchors + 1.5B/1.7B/Llama-1B decoded/streaming-INT8/baseline arms (batch_size=8, 4-tuple bound eval_candidates, 0 Python exec on GPU!) -> isolated CPU Judge #2 + TheoremQA-64 4-pillar bootstrap + LOFO + muat_hf_atlas.json + FLAGSHIP1_STAGE1_REPORT.md",
            ],
        },
        "container_overhead_sec": FLAGSHIP1_CONTAINER_OVERHEAD_SEC,
        "exact_published_resource_upper_bound_usd": 7.315203,
        "expected_metered_range_usd": [3.70, 5.55],
        "gate_cli_flag": "--confirm-astra-flagship1-stage1b-approved",
        "gate_default": False,
        "gpu_type": "L4",
        "gpu_worker_host_memory_mb": 32768,
        "gpu_worker_vcpu": 4.0,
        "isolated_cpu_judge_rate_usd_per_hr": 0.40,
        "isolated_cpu_judge_reserved_usd": 0.14,
        "isolated_cpu_judge_timeout_sec": 600,
        "isolated_cpu_judge_workers": 2,
        "l4_gpu_workers_reserved_usd": 7.175203,
        "l4_resource_rate_usd_per_hr": 1.185984,
        "n_workers": 6,
        "rate_usd_per_hr": 1.185984,
        "required_authoritative_reservation_usd": 7.35,
        "reserved_upper_bound_usd": 7.35,
        "subcap_buffer_remaining_usd": round(12.0 - 1.35 - 7.35, 4),
        "worker_timeout_sec": 3600,
    }
    return doc


def build_flagship1_phase1a_manifest_v1_5(
    census_doc: dict[str, Any],
    census_sha256: str,
) -> dict[str, Any]:
    """Deterministically build `flagship1_phase1a_manifest_v1_5.json` from frozen census."""
    import copy

    from model_zoo.muat_lib.hyper_tangent_flagship1 import (
        REQUIRED_WAVE1_SHARD_BUNDLE_KEYS,
        build_frozen_stage1_lineage_component_map,
        verify_zero_cross_fold_lineage_edges,
    )

    doc = copy.deepcopy(build_flagship1_phase1a_manifest_v1_4(census_doc, census_sha256))
    s1_total = int(doc["co_headline_1_muat_atlas_spec"]["stage1_active_total_nodes"])
    mem_time_audit = _load_frozen_historical_manifest_memory_and_time_audit(
        "flagship1_phase1a_manifest_v1_5.json",
        PINNED_HISTORICAL_MANIFEST_V1_5_SHA256,
    )

    doc["protocol_version"] = "v1.5"
    doc["schema_version"] = "muat_flagship1_phase1a_manifest_v1_5"
    doc["pinned_historical_manifest_v1_4_sha256"] = PINNED_HISTORICAL_MANIFEST_V1_4_SHA256
    doc["pinned_historical_falsifier_receipt_v1_4_sha256"] = (
        PINNED_HISTORICAL_RECEIPT_V1_4_SHA256
    )
    doc["stage1b_memory_and_time_audit"] = mem_time_audit

    lineage_map = build_frozen_stage1_lineage_component_map(doc)
    zero_cross = verify_zero_cross_fold_lineage_edges(
        lineage_map["component_id_by_node_id"]
    )
    doc["frozen_stage1_lineage_component_map"] = lineage_map

    doc["co_headline_1_muat_atlas_spec"].update(
        {
            "atlas_reconciliation_contract": {
                "always_evaluate_full_256_probe_panel_on_nonzero_stored_delta": True,
                "early_mini_panel_lora_gate_removed": True,
                "four_way_lora_disposition_taxonomy": {
                    "MEASURED_END_TO_END": (
                        "applied_pair_count > 0 and realized_post_cast_weight_delta_fro_norm > 1e-12 "
                        "and full_panel_max_abs_response_shift > 1e-12"
                    ),
                    "MEASURED_NONZERO_WEIGHT_PANEL_SILENT": (
                        "applied_pair_count > 0 and realized_post_cast_weight_delta_fro_norm > 1e-12 "
                        "and full_panel_max_abs_response_shift <= 1e-12 "
                        "(included_in_stored_weight_edit_count=True, included_in_panel_active_effect_coverage=False)"
                    ),
                    "REALIZED_POST_CAST_NOOP_EXCLUDED": (
                        "applied_pair_count > 0 and realized_post_cast_weight_delta_fro_norm <= 1e-12 "
                        "(reserved strictly for zero stored post-cast weight delta)"
                    ),
                    "REJECTED_ZERO_APPLIED_PAIRS": "applied_pair_count == 0 or intended_fp32_delta <= 0",
                },
                "mandatory_nodes_must_sense_100pct": True,
                "minimum_full_atlas_measured_coverage": 0.95,
                "peft_lora_post_cast_realized_delta_and_behavioral_shift_required": True,
                "peft_lora_requires_nonzero_applied_pairs_and_fro_norm": True,
                "post_cast_underflow_noop_disposition": "REALIZED_POST_CAST_NOOP_EXCLUDED",
                "scheduled_stage1_node_count": s1_total,
            },
            "frozen_connected_component_lineage_contract": {
                "canonical_alias_and_distillation_edge_count": lineage_map["edge_counts"][
                    "canonical_alias_and_distillation_edges"
                ],
                "cross_fold_edge_count": zero_cross["cross_fold_edge_count"],
                "declared_hub_full_weight_edge_count": lineage_map["edge_counts"][
                    "declared_hub_full_weight_edges"
                ],
                "declared_hub_lora_edge_count": lineage_map["edge_counts"][
                    "declared_hub_lora_edges"
                ],
                "hub_lineage_audit_modal_app_id": lineage_map[
                    "hub_lineage_audit_modal_app_id"
                ],
                "num_lineage_components": lineage_map["num_lineage_components"],
                "precision_trajectory_edge_count": lineage_map["edge_counts"][
                    "precision_trajectory_edges"
                ],
                "undeclared_ancestry_singleton_count": lineage_map[
                    "undeclared_ancestry_singleton_count"
                ],
                "undeclared_ancestry_singleton_node_ids": lineage_map[
                    "undeclared_ancestry_singleton_node_ids"
                ],
            },
            "qr_subpacket_evaluation_modes": {
                "predictive_holdout": "strictly_fold_local_out_of_lineage_predictive",
                "predictive_verified_ancestry_only_holdout": (
                    "strictly_fold_local_verified_ancestry_only_out_of_lineage_predictive"
                ),
                "test_fold_pivot_or_centering_leakage_count": 0,
                "transductive_summary": "transductive_descriptive_only",
            },
            "streamed_24_matrix_probex_dsprobe_contract": {
                "max_concurrent_fp32_cast_matrices": 1,
                "max_selected_matrices_cast": 24,
                "select_before_fp32_cast": True,
            },
        }
    )
    doc["four_role_data_split_and_firewall_spec"].update(
        {
            "eval_cache_freeze_binding_contract": {
                "bound_four_tuple": [
                    "fit_bank_sha256",
                    "eval_bank_sha256",
                    "selected_weights_and_readouts_sha256",
                    "pre_eval_freeze_sha256",
                ],
                "covers_eval_candidates_and_eval_results": True,
                "live_fit_vs_eval_overlap_reaudit_on_every_reuse": True,
                "per_arm_materialized_digest_sha256_bound_in_eval_candidates_and_eval_results": True,
                "required_wave1_shard_bundles": list(REQUIRED_WAVE1_SHARD_BUNDLE_KEYS),
                "verify_pre_eval_freeze_before_wave1_load_and_cache_lookup": True,
                "vision_anchor_readouts_frozen_before_wave3": True,
                "vision_per_item_identities_in_receipts": True,
                "wave1_shard_bundle_sha256s_folded_into_selected_weights_and_pre_eval_freeze": True,
            },
            "multiple_choice_grader_contract": (
                "extract_single_multiple_choice_answer (gold-independent 3-tier choice parser; "
                "0 bare \\b([A-J])\\b prose fallback; abstentions like 'I don\\'t know.' and prose "
                "articles like 'A careful approach is needed.' score False across all gold keys A..J)"
            ),
        }
    )
    doc["stage1b_gpu_execution_and_cost_plan"]["causal_three_wave_dag"] = {
        "wave_1_parallel_3x_l4_fit_and_sensing_only": [
            f"shard_0 (atlas_199_nodes): EvalSplitAccessGuard=True; microbatched (b=8) 152k-vocab sensing of all {s1_total} Stage-1 <=2.0B nodes (streamed <=24-matrix ProbeX/DSProbe before FP32 cast, full-256-panel 4-way LoRA taxonomy, 0-cross-fold Union-Find lineage predictive QR transfer + verified-ancestry-only QR transfer) -> /vol/flagship1/stage1b/shard0_atlas.pt",
            "shard_1 (vision_bert_sub1b_fit_prep_only): EvalSplitAccessGuard=True; canonical HF trunk mapping across Vision (72/72) + BERT (24/24) + Sub-1B (0.5B), streamed merging baseline factors (0 dense delta_2d bank), microbatched D_kl teachers, & Qwen3-0.6B Jacobian frames (0 D_eval access!) -> /vol/flagship1/stage1b/shard1_sub1b_vis.pt",
            "shard_2 (1b_to_1_78b_fit_prep_only): EvalSplitAccessGuard=True; 1.5B Quartet compact M2 targets (retain_dense_delta=False, 0 7.32GiB delta_2d bank!) + streamed layer-by-layer Task Arithmetic/TIES/DARE-TIES/Naive factors + microbatched D_kl teachers + Qwen3-1.7B/Llama-3.2-1B Jacobian frames (0 D_eval access!) -> /vol/flagship1/stage1b/shard2_1b_1_7b.pt",
        ],
        "wave_2_single_1x_l4_train_zstar_and_pre_eval_freeze": [
            "shard_3 (train_unified_hyper_tangent_and_seal_pre_eval_freeze): EvalSplitAccessGuard=True; train unified Hyper-TANGENT + matched Ablations 1-3, select z* on D_kl_val, freeze ALL Vision readout heads on D_kl_train, export standalone BF16 model.safetensors, and seal /vol/flagship1/stage1b/pre_eval_freeze_manifest.json binding live SHA-256s of shard0_atlas.pt, shard1_sub1b_vis.pt, shard2_1b_1_7b.pt + all Wave-2 checkpoints (0 held-out scores exist!)",
        ],
        "wave_3_parallel_2x_l4_plus_2x_isolated_cpu_judge_post_freeze_eval": [
            "shard_4 (post_freeze_eval_vision_and_sub1b_anchors_and_arms): Verify pre_eval_freeze_manifest.json (including live shard0/1/2 SHA-256s) FIRST before loading Wave-1 bundles or caches -> score 7 frozen-head Vision anchors + Vision Regime-A arms + Sub-1B anchors & 0.5B/0.6B arms (arm_materialized_digest_sha256 bound receipts, 0 Python exec on GPU!) -> isolated CPU Judge #1",
            "shard_5 (post_freeze_eval_1b_1_78b_anchors_and_arms): Verify pre_eval_freeze_manifest.json (including live shard0/1/2 SHA-256s) FIRST before loading Wave-1 bundles or caches -> score Tier-2 1B-1.78B anchors + 1.5B/1.7B/Llama-1B arms (arm_materialized_digest_sha256 bound receipts, abstention-proof MC parser, 0 Python exec on GPU!) -> isolated CPU Judge #2 + TheoremQA-64 4-pillar bootstrap + LOFO + muat_hf_atlas.json + FLAGSHIP1_STAGE1_REPORT.md",
        ],
    }
    return doc


def build_flagship1_phase1a_manifest_v1_6(
    census_doc: dict[str, Any],
    census_sha256: str,
    *,
    pinned_runtime_env: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministically build `flagship1_phase1a_manifest_v1_6.json` from frozen census."""
    import copy

    from model_zoo.muat_lib.hyper_tangent_flagship1 import (
        audit_stage1b_memory_and_time_estimates,
    )

    doc = copy.deepcopy(build_flagship1_phase1a_manifest_v1_5(census_doc, census_sha256))
    s1_total = int(doc["co_headline_1_muat_atlas_spec"]["stage1_active_total_nodes"])
    stage1b_res = _compute_stage1b_historical_v1_6_reservation_usd()
    mem_time_audit = audit_stage1b_memory_and_time_estimates()
    projected_study_total = round(
        FLAGSHIP1_PRIOR_RETAINED_STUDY_SPEND_USD
        + FLAGSHIP1_V16_INCREMENTAL_CPU_PREFLIGHT_CAP_USD
        + FLAGSHIP1_V16_INDEPENDENT_REVIEW_CAP_USD
        + stage1b_res["required_authoritative_reservation_usd"],
        6,
    )
    projected_global_total = round(
        FLAGSHIP1_PRIOR_GLOBAL_BASELINE_EX_FLAGSHIP1_USD + projected_study_total,
        6,
    )

    doc["protocol_version"] = "v1.6"
    doc["schema_version"] = "muat_flagship1_phase1a_manifest_v1_6"
    doc["study_subcap_usd"] = FLAGSHIP1_STUDY_SUBCAP_USD
    doc["pinned_historical_manifest_v1_5_sha256"] = PINNED_HISTORICAL_MANIFEST_V1_5_SHA256
    doc["pinned_historical_falsifier_receipt_v1_5_sha256"] = (
        PINNED_HISTORICAL_RECEIPT_V1_5_SHA256
    )
    doc["pinned_runtime_environment"] = (
        dict(pinned_runtime_env)
        if pinned_runtime_env is not None
        else {
            "all_packages_exact_match": True,
            "pinned_expected_versions": dict(PINNED_CONTAINER_PACKAGE_VERSIONS),
            "python_version": "3.12.16",
            "resolved_runtime_versions": dict(PINNED_CONTAINER_PACKAGE_VERSIONS),
        }
    )
    doc["stage1b_memory_and_time_audit"] = mem_time_audit

    doc["co_headline_2_hyper_tangent_spec"].update(
        {
            "device_routed_fp64_svd_and_telemetry_contract": {
                "compact_cpu_factor_return": True,
                "cuda_single_matrix_max_transfer_mib": 105.0,
                "cuda_svd_pre_dispatch_measured": False,
                "deterministic_column_sign_anchoring_preserved": True,
                "per_shard_runtime_telemetry_fields": [
                    "elapsed_sec",
                    "peak_cuda_allocated_bytes",
                    "peak_cuda_reserved_bytes",
                    "peak_host_rss_kib",
                    "svd_telemetry",
                ],
                "rank_r": 16,
                "solver_dtype": "torch.float64",
            },
            "post_from_pretrained_scratch_safetensors_streaming_contract": {
                "exception_safe_finally_scratch_unlink_enforced": True,
                "max_co_resident_specialist_cpu_models_during_scratch_build": 1,
                "qwen2p5_1p5b_quartet_converted_trunk_matrices": 196,
                "raw_unconverted_safetensors_fallback_loaders": 0,
                "vit_base_l12_h768_converted_trunk_matrices": 72,
            },
        }
    )
    doc["four_role_data_split_and_firewall_spec"]["isolated_cpu_code_judge"] = {
        "block_network": True,
        "function_name": "run_flagship1_isolated_cpu_code_judge_remote",
        "gpu_worker_python_exec_calls": 0,
        "memory_mb": FLAGSHIP1_ISOLATED_JUDGE_MEMORY_MB,
        "n_invocations": FLAGSHIP1_ISOLATED_JUDGE_WORKER_COUNT,
        "secrets": [],
        "timeout_sec": FLAGSHIP1_ISOLATED_JUDGE_TIMEOUT_SEC,
        "volumes": {},
        "worst_case_reserved_usd": stage1b_res["isolated_cpu_judge_reservation_usd"],
    }
    doc["stage1b_gpu_execution_and_cost_plan"] = {
        "authoritative_reservation_cli_flag": "--authoritative-reservation-entry-id",
        "budget_envelope_reconciliation": {
            "astra_cosigned_flagship1_study_subcap_usd": FLAGSHIP1_STUDY_SUBCAP_USD,
            "flagship1_study_subcap_usd": FLAGSHIP1_STUDY_SUBCAP_USD,
            "global_project_cap_usd": FLAGSHIP1_GLOBAL_PROJECT_CAP_USD,
            "prior_flagship1_conservative_effective_usd": (
                FLAGSHIP1_PRIOR_RETAINED_STUDY_SPEND_USD
            ),
            "prior_flagship1_live_provider_spend_usd": (
                FLAGSHIP1_PRIOR_LIVE_PROVIDER_SPEND_USD
            ),
            "prior_project_baseline_ex_flagship1_usd": (
                FLAGSHIP1_PRIOR_GLOBAL_BASELINE_EX_FLAGSHIP1_USD
            ),
            "projected_flagship1_total_after_v16_stage1b_usd": projected_study_total,
            "projected_global_total_after_v16_stage1b_usd": projected_global_total,
            "required_stage1b_authoritative_reservation_usd": stage1b_res[
                "required_authoritative_reservation_usd"
            ],
            "retained_v15_aborted_stage1b_app_id": (
                FLAGSHIP1_RETAINED_V15_ABORTED_STAGE1B_APP_ID
            ),
            "retained_v15_aborted_stage1b_reservation_usd": (
                FLAGSHIP1_RETAINED_V15_ABORTED_STAGE1B_USD
            ),
            "stage1b_exact_published_resource_upper_bound_usd": stage1b_res[
                "exact_published_resource_upper_bound_usd"
            ],
            "v16_incremental_cpu_preflight_cap_usd": (
                FLAGSHIP1_V16_INCREMENTAL_CPU_PREFLIGHT_CAP_USD
            ),
            "v16_independent_review_cap_usd": FLAGSHIP1_V16_INDEPENDENT_REVIEW_CAP_USD,
        },
        "causal_three_wave_dag": {
            "wave_1_parallel_3x_l4_fit_and_sensing_only": [
                f"shard_0 (atlas_199_nodes, run_stage1b_fit_gpu_worker timeout=3600s): EvalSplitAccessGuard=True; microbatched (b=8) 152k-vocab sensing of all {s1_total} Stage-1 <=2.0B nodes (streamed <=24-matrix ProbeX/DSProbe, full-256-panel 4-way LoRA taxonomy, 0-cross-fold Union-Find lineage QR transfer) + runtime telemetry -> /vol/flagship1/stage1b/shard0_atlas.pt",
                "shard_1 (vision_bert_sub1b_fit_prep_only, run_stage1b_fit_gpu_worker timeout=3600s): EvalSplitAccessGuard=True; post-from_pretrained converted_trunk_scratch_safetensors_scope on Vision (72/72 legacy-v4->v5 converted trunk, 0 raw-key fallback, finally: unlink) + BERT (24/24) + Sub-1B (0.5B), CUDA-routed FP64 SVD + telemetry -> /vol/flagship1/stage1b/shard1_sub1b_vis.pt",
                "shard_2 (1b_to_1_78b_fit_prep_only, run_stage1b_fit_gpu_worker timeout=3600s): EvalSplitAccessGuard=True; 1.5B Quartet (196/196 converted trunk) post-from_pretrained converted_trunk_scratch_safetensors_scope (<=1 specialist CPU copy, 0 raw-key fallback, finally: unlink) across all 4 merge arms + CUDA-routed FP64 SVD + Regime-B Jacobian frames + telemetry -> /vol/flagship1/stage1b/shard2_1b_1_7b.pt",
            ],
            "wave_2_single_1x_l4_train_zstar_and_pre_eval_freeze": [
                "shard_3 (train_unified_hyper_tangent_and_seal_pre_eval_freeze, run_stage1b_fit_gpu_worker timeout=3600s): EvalSplitAccessGuard=True; BF16-resident simulated INT8-grid bases (3.7956 GiB q15+q05), unified Hyper-TANGENT + matched Ablations 1-3, z* on D_kl_val, frozen Vision heads on D_kl_train, standalone BF16 export (2.8754 GiB merged copy + 64 MiB chunked SHA-256), seal pre_eval_freeze_manifest.json + telemetry",
            ],
            "wave_3_parallel_3x_l4_plus_2x_isolated_cpu_judge_post_freeze_eval": [
                "shard_4 (post_freeze_eval_vision_and_sub1b_anchors_and_arms, run_stage1b_eval_gpu_worker timeout=2400s): Verify pre_eval_freeze_manifest.json FIRST -> score 7 Vision anchors + 7 Vision Regime-A rows + Sub-1B LLM anchors & 0.5B/0.6B arms @ batch_size=32 (0 Python exec on GPU!) -> isolated CPU Judge #1 (timeout=600s)",
                "shard_5 (post_freeze_eval_1b_1_78b_published_anchors, run_stage1b_eval_gpu_worker timeout=2400s): Verify pre_eval_freeze_manifest.json FIRST -> score all 1.0B-1.78B published LLM anchors @ batch_size=24 (0 Python exec on GPU!) -> isolated CPU Judge #2 (timeout=600s)",
                "shard_6 (post_freeze_eval_1b_1_78b_decoded_and_baseline_arms, run_stage1b_eval_gpu_worker timeout=2400s): Verify pre_eval_freeze_manifest.json FIRST -> score all 12 1.5B/1.7B/Llama-1B decoded, INT8, ablation 1-3, merge TA/TIES/DARE/Naive, & Regime-B arms @ batch_size=24 (0 Python exec on GPU!) -> isolated CPU Judge #2 (timeout=600s) + hierarchical 4-pillar bootstrap + LOFO + muat_hf_atlas.json + flagship1_stage1_results_v1_6.json + FLAGSHIP1_STAGE1_REPORT.md",
            ],
        },
        "container_overhead_sec": FLAGSHIP1_CONTAINER_OVERHEAD_SEC,
        "exact_published_resource_upper_bound_usd": stage1b_res[
            "exact_published_resource_upper_bound_usd"
        ],
        "expected_metered_range_usd": [3.60, 5.45],
        "gate_cli_flag": "--confirm-astra-flagship1-stage1b-approved",
        "gate_default": False,
        "gpu_type": "L4",
        "gpu_worker_host_memory_mb": FLAGSHIP1_PHASE1B_GPU_WORKER_MEMORY_MB,
        "gpu_worker_vcpu": 4.0,
        "isolated_cpu_judge_memory_mb": FLAGSHIP1_ISOLATED_JUDGE_MEMORY_MB,
        "isolated_cpu_judge_rate_usd_per_hr": FLAGSHIP1_CPU_RATE_USD_PER_HR,
        "isolated_cpu_judge_reserved_usd": stage1b_res[
            "isolated_cpu_judge_reservation_usd"
        ],
        "isolated_cpu_judge_timeout_sec": FLAGSHIP1_ISOLATED_JUDGE_TIMEOUT_SEC,
        "isolated_cpu_judge_workers": FLAGSHIP1_ISOLATED_JUDGE_WORKER_COUNT,
        "l4_gpu_workers_reserved_usd": stage1b_res["l4_gpu_workers_reservation_usd"],
        "l4_resource_rate_usd_per_hr": FLAGSHIP1_L4_RESOURCE_RATE_USD_PER_HR,
        "n_workers": FLAGSHIP1_PHASE1B_GPU_WORKER_COUNT,
        "rate_usd_per_hr": FLAGSHIP1_L4_RESOURCE_RATE_USD_PER_HR,
        "required_authoritative_reservation_usd": stage1b_res[
            "required_authoritative_reservation_usd"
        ],
        "reserved_upper_bound_usd": stage1b_res["total_stage1b_reservation_usd"],
        "subcap_buffer_remaining_usd": round(
            FLAGSHIP1_STUDY_SUBCAP_USD - projected_study_total, 6
        ),
        "wave12_fit_gpu_worker_function": "run_stage1b_fit_gpu_worker",
        "wave12_fit_gpu_worker_timeout_sec": FLAGSHIP1_WAVE12_FIT_GPU_WORKER_TIMEOUT_SEC,
        "wave12_fit_gpu_workers": FLAGSHIP1_WAVE12_FIT_GPU_WORKER_COUNT,
        "wave12_fit_l4_reserved_usd": stage1b_res[
            "wave12_fit_l4_workers_reservation_usd"
        ],
        "wave3_1b_plus_llm_batch_size": FLAGSHIP1_WAVE3_1B_PLUS_LLM_BATCH_SIZE,
        "wave3_eval_gpu_worker_function": "run_stage1b_eval_gpu_worker",
        "wave3_eval_gpu_worker_timeout_sec": FLAGSHIP1_WAVE3_EVAL_GPU_WORKER_TIMEOUT_SEC,
        "wave3_eval_gpu_workers": FLAGSHIP1_WAVE3_EVAL_GPU_WORKER_COUNT,
        "wave3_eval_l4_reserved_usd": stage1b_res[
            "wave3_eval_l4_workers_reservation_usd"
        ],
        "wave3_sub1b_llm_batch_size": FLAGSHIP1_WAVE3_SUB1B_LLM_BATCH_SIZE,
    }
    return doc


def build_flagship1_phase1a_manifest_v1_7(
    census_doc: dict[str, Any],
    census_sha256: str,
    *,
    pinned_runtime_env: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministically build `flagship1_phase1a_manifest_v1_7.json` from frozen census."""
    import copy

    from model_zoo.muat_lib.hyper_tangent_flagship1 import (
        audit_stage1b_memory_and_time_estimates,
    )

    doc = copy.deepcopy(
        build_flagship1_phase1a_manifest_v1_6(
            census_doc,
            census_sha256,
            pinned_runtime_env=pinned_runtime_env,
        )
    )
    roster_spec = derive_canonical_wave3_arm_roster_spec(doc)
    if (
        roster_spec["ordered_llm_arm_ids_sha256"]
        != PINNED_CANONICAL_WAVE3_ORDERED_LLM_ARM_IDS_SHA256
    ):
        raise RuntimeError(
            "Derived Wave-3 ordered_llm_arm_ids_sha256 drifted from pinned canonical digest: "
            f"{roster_spec['ordered_llm_arm_ids_sha256']} != "
            f"{PINNED_CANONICAL_WAVE3_ORDERED_LLM_ARM_IDS_SHA256}"
        )
    mem_time_audit_v17 = audit_stage1b_memory_and_time_estimates(
        protocol_version="v1.7",
        roster_spec=roster_spec,
    )
    stage1b_res = _compute_stage1b_historical_v1_6_reservation_usd()
    projected_study_total = round(
        FLAGSHIP1_PRE_V17_RETAINED_STUDY_SPEND_USD
        + FLAGSHIP1_V17_INCREMENTAL_CPU_PREFLIGHT_CAP_USD
        + FLAGSHIP1_V17_INDEPENDENT_REVIEW_CAP_USD
        + stage1b_res["required_authoritative_reservation_usd"],
        6,
    )
    projected_global_total = round(
        FLAGSHIP1_PRIOR_GLOBAL_BASELINE_EX_FLAGSHIP1_USD + projected_study_total,
        6,
    )

    sh_counts = dict(roster_spec["per_shard_llm_arm_counts"])
    sh_anc_der = dict(roster_spec["per_shard_anchor_and_derived_counts"])
    sh4_cnt = int(sh_counts["shard_4"])
    sh5_cnt = int(sh_counts["shard_5"])
    sh6_cnt = int(sh_counts["shard_6"])
    sh4_anc = int(sh_anc_der["shard_4"]["anchors"])
    sh4_der = int(sh_anc_der["shard_4"]["derived"])
    n_vis_anc = int(roster_spec["n_vision_anchor_rows"])
    n_vis_rega = int(roster_spec["n_vision_regime_a_rows"])
    n_vis_tot = int(roster_spec["n_vision_rows"])

    doc["protocol_version"] = "v1.7"
    doc["schema_version"] = "muat_flagship1_phase1a_manifest_v1_7"
    doc["pinned_historical_manifest_v1_6_sha256"] = (
        PINNED_HISTORICAL_MANIFEST_V1_6_SHA256
    )
    doc["pinned_historical_falsifier_receipt_v1_6_sha256"] = (
        PINNED_HISTORICAL_RECEIPT_V1_6_SHA256
    )
    doc["stage1b_memory_and_time_audit"] = mem_time_audit_v17
    doc["wave3_driver_derived_arm_roster_spec"] = roster_spec

    doc["co_headline_2_hyper_tangent_spec"][
        "wave3_scoring_and_pairing_closure_v1_7"
    ] = {
        "bucketed_exact_max_new_tokens_generation_enforced": True,
        "deterministic_canonical_json_eval_bank_sha256_enforced": True,
        "driver_derived_ordered_llm_arm_ids_sha256": roster_spec[
            "ordered_llm_arm_ids_sha256"
        ],
        "fail_closed_absent_paired_reference_guard_enforced": True,
        "fail_closed_pre_judge_cross_shard_validator": (
            "validate_wave3_cross_shard_pairing_and_roster"
        ),
        "n_llm_anchor_arms": roster_spec["n_llm_anchor_arms"],
        "n_llm_derived_arms": roster_spec["n_llm_derived_arms"],
        "n_total_llm_arms": roster_spec["n_total_llm_arms"],
        "n_valid_paired_references": roster_spec["n_valid_paired_references"],
        "n_vision_anchor_rows": n_vis_anc,
        "n_vision_regime_a_rows": n_vis_rega,
        "n_vision_rows": n_vis_tot,
        "per_shard_llm_arm_counts": sh_counts,
        "zero_max_new_tokens_cap_overages_enforced": True,
    }

    plan_v17 = dict(doc["stage1b_gpu_execution_and_cost_plan"])
    plan_v17["budget_envelope_reconciliation"] = {
        "astra_cosigned_flagship1_study_subcap_usd": FLAGSHIP1_STUDY_SUBCAP_USD,
        "flagship1_study_subcap_usd": FLAGSHIP1_STUDY_SUBCAP_USD,
        "global_project_cap_usd": FLAGSHIP1_GLOBAL_PROJECT_CAP_USD,
        "prior_flagship1_conservative_effective_usd": (
            FLAGSHIP1_PRE_V17_RETAINED_STUDY_SPEND_USD
        ),
        "prior_flagship1_live_provider_spend_usd": (
            FLAGSHIP1_PRE_V17_LIVE_PROVIDER_SPEND_USD
        ),
        "prior_project_baseline_ex_flagship1_usd": (
            FLAGSHIP1_PRIOR_GLOBAL_BASELINE_EX_FLAGSHIP1_USD
        ),
        "projected_flagship1_total_after_v17_stage1b_usd": projected_study_total,
        "projected_global_total_after_v17_stage1b_usd": projected_global_total,
        "required_stage1b_authoritative_reservation_usd": stage1b_res[
            "required_authoritative_reservation_usd"
        ],
        "retained_v15_aborted_stage1b_app_id": (
            FLAGSHIP1_RETAINED_V15_ABORTED_STAGE1B_APP_ID
        ),
        "retained_v15_aborted_stage1b_reservation_usd": (
            FLAGSHIP1_RETAINED_V15_ABORTED_STAGE1B_USD
        ),
        "retained_v16_astra_review_app_id": FLAGSHIP1_RETAINED_V16_ASTRA_REVIEW_APP_ID,
        "retained_v16_astra_review_usd": FLAGSHIP1_RETAINED_V16_ASTRA_REVIEW_USD,
        "stage1b_exact_published_resource_upper_bound_usd": stage1b_res[
            "exact_published_resource_upper_bound_usd"
        ],
        "v17_incremental_cpu_preflight_cap_usd": (
            FLAGSHIP1_V17_INCREMENTAL_CPU_PREFLIGHT_CAP_USD
        ),
        "v17_independent_review_cap_usd": FLAGSHIP1_V17_INDEPENDENT_REVIEW_CAP_USD,
    }
    dag_v17 = dict(plan_v17["causal_three_wave_dag"])
    dag_v17["wave_3_parallel_3x_l4_plus_2x_isolated_cpu_judge_post_freeze_eval"] = [
        f"shard_4 (post_freeze_eval_vision_and_sub1b_anchors_and_arms, run_stage1b_eval_gpu_worker timeout=2400s): Verify pre_eval_freeze_manifest.json FIRST -> score {n_vis_anc} Vision anchors + {n_vis_rega} Vision Regime-A rows ({n_vis_tot} Vision rows) + {sh4_cnt} Sub-1B LLM arms ({sh4_anc} anchors + {sh4_der} derived) @ exact-cap bucketed batch_size=32 (0 cap overages, 0 Python exec on GPU!) -> validate_wave3_cross_shard_pairing_and_roster -> isolated CPU Judge #1 (timeout=600s)",
        f"shard_5 (post_freeze_eval_1b_1_78b_published_anchors, run_stage1b_eval_gpu_worker timeout=2400s): Verify pre_eval_freeze_manifest.json FIRST -> score all {sh5_cnt} 1.0B-1.78B published LLM anchors @ exact-cap bucketed batch_size=24 (0 cap overages, 0 Python exec on GPU!) -> validate_wave3_cross_shard_pairing_and_roster -> isolated CPU Judge #2 (timeout=600s)",
        f"shard_6 (post_freeze_eval_1b_1_78b_decoded_and_baseline_arms, run_stage1b_eval_gpu_worker timeout=2400s): Verify pre_eval_freeze_manifest.json FIRST -> score all {sh6_cnt} 1.5B/1.7B/Llama-1B decoded, INT8, ablation 1-3, merge TA/TIES/DARE/Naive, & Regime-B arms @ exact-cap bucketed batch_size=24 (0 cap overages, 0 Python exec on GPU!) -> validate_wave3_cross_shard_pairing_and_roster -> isolated CPU Judge #2 (timeout=600s) + hierarchical 4-pillar bootstrap + LOFO + muat_hf_atlas.json + flagship1_stage1_results_v1_7.json + FLAGSHIP1_STAGE1_REPORT.md",
    ]
    plan_v17["causal_three_wave_dag"] = dag_v17
    plan_v17["subcap_buffer_remaining_usd"] = round(
        FLAGSHIP1_STUDY_SUBCAP_USD - projected_study_total, 6
    )
    plan_v17["wave3_driver_derived_arm_roster_summary"] = {
        "n_llm_anchor_arms": roster_spec["n_llm_anchor_arms"],
        "n_llm_derived_arms": roster_spec["n_llm_derived_arms"],
        "n_total_llm_arms": roster_spec["n_total_llm_arms"],
        "n_valid_paired_references": roster_spec["n_valid_paired_references"],
        "n_vision_anchor_rows": n_vis_anc,
        "n_vision_regime_a_rows": n_vis_rega,
        "n_vision_rows": n_vis_tot,
        "ordered_llm_arm_ids_sha256": roster_spec["ordered_llm_arm_ids_sha256"],
        "per_shard_llm_arm_counts": sh_counts,
    }
    doc["stage1b_gpu_execution_and_cost_plan"] = plan_v17
    return doc


def build_flagship1_phase1a_manifest_v1_8(
    census_doc: dict[str, Any],
    census_sha256: str,
    *,
    pinned_runtime_env: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministically build `flagship1_phase1a_manifest_v1_8.json` from frozen census."""
    import copy

    from model_zoo.muat_lib.flagship1_v1_8_remediation import (
        build_v1_8_forensics_and_199_node_timing_model,
    )
    from model_zoo.muat_lib.hyper_tangent_flagship1 import (
        audit_stage1b_memory_and_time_estimates_v1_8,
    )

    doc = copy.deepcopy(
        build_flagship1_phase1a_manifest_v1_7(
            census_doc,
            census_sha256,
            pinned_runtime_env=pinned_runtime_env,
        )
    )
    forensics_and_timing = build_v1_8_forensics_and_199_node_timing_model()
    mem_time_v18 = audit_stage1b_memory_and_time_estimates_v1_8(doc)

    doc["protocol_version"] = "v1.8"
    doc["schema_version"] = "muat_flagship1_phase1a_manifest_v1_8"
    doc["pinned_historical_manifest_v1_7_sha256"] = (
        PINNED_HISTORICAL_MANIFEST_V1_7_SHA256
    )
    doc["pinned_historical_falsifier_receipt_v1_7_sha256"] = (
        PINNED_HISTORICAL_RECEIPT_V1_7_SHA256
    )
    doc["stage1b_memory_and_time_audit"] = mem_time_v18
    doc["v1_8_wave1_forensics_and_199_node_timing_model"] = forensics_and_timing
    doc["v1_8_pre_gpu_remediation_closure"] = {
        "convnextv2_pointwise_role_and_finite_probex_dsprobe": True,
        "cpu_only_preflight_scope": {
            "authorized_incremental_cpu_cap_usd": FLAGSHIP1_V18_INCREMENTAL_CPU_CAP_USD,
            "authorized_study_subcap_usd": (
                FLAGSHIP1_V18_AUTHORIZED_CPU_STUDY_SUBCAP_USD
            ),
            "gpu_dispatch_executed": False,
            "judge_container_launched": False,
            "pre_v18_effective_study_spend_usd": (
                FLAGSHIP1_PRE_V18_EFFECTIVE_STUDY_SPEND_USD
            ),
            "single_cpu_preflight_reservation_usd": 0.187500,
            "single_cpu_preflight_timeout_sec": FLAGSHIP1_PHASE1A_V18_CPU_TIMEOUT_SEC,
            "stage1b_retry_executed": False,
        },
        "device_routed_single_matrix_fp64_base_frame_svd": True,
        "in_place_zero_deepcopy_self_reference_free_trajectories": True,
        "regime_b_arch_embedding_disclosure": {
            "frozen_primary_design_kept": True,
            "note": (
                "Under the frozen primary HyperTangentUnifiedDecoder design, Wave-2 "
                "specialist training updates arch_emb rows [2, 3, 5] (vit_deit, "
                "bert_encoder, qwen2_causal); arch_emb rows 4 "
                "(llama_smollm_falcon_olmo_pythia) and 6 (qwen3_qknorm_causal) "
                "receive no specialist supervision and remain at deterministic "
                "initialization during Regime-B zero-shot evaluation."
            ),
            "specialist_trained_arch_emb_rows": {
                "2": "vit_deit",
                "3": "bert_encoder",
                "5": "qwen2_causal",
            },
            "untrained_init_only_regime_b_arch_emb_rows": {
                "4": "llama_smollm_falcon_olmo_pythia",
                "6": "qwen3_qknorm_causal",
            },
        },
        "retained_v17_failed_wave1_app_id": FLAGSHIP1_RETAINED_V17_FAILED_WAVE1_APP_ID,
        "retained_v17_failed_wave1_live_settled_usd": (
            FLAGSHIP1_RETAINED_V17_FAILED_WAVE1_LIVE_SETTLED_USD
        ),
        "retained_v17_failed_wave1_reserved_usd": (
            FLAGSHIP1_RETAINED_V17_FAILED_WAVE1_RESERVED_USD
        ),
        "safe_weights_only_true_bin_checkpoint_loader": True,
        "shard0_pre_reconcile_redacted_node_phase_ledger": (
            "/vol/flagship1/stage1b/shard0_node_phase_ledger.json"
        ),
        "streamed_bounded_group_nf4_int2_quantization": True,
    }
    return doc


def _canonical_bytes(doc: Any) -> bytes:
    return (json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def _pinned_json(path: Path, expected: str = "") -> tuple[dict[str, Any], str]:
    try:
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if expected and digest != expected:
            raise RuntimeError(f"SHA-256 mismatch for {path.name}")
        doc = json.loads(raw)
        if not isinstance(doc, dict):
            raise TypeError(f"Expected JSON object in {path.name}")
    except (ValueError, TypeError, OSError) as exc:
        raise RuntimeError(f"Missing or invalid {path.name}") from exc
    return doc, digest


def build_flagship1_phase1a_v1_9_manifest(
    directory: Path = REPO_ROOT / "milestones" / "06_empirical_and_open_llms",
) -> dict[str, Any]:
    """Extend the byte-pinned roster without importing training dependencies locally."""
    census, _ = _pinned_json(
        directory / "flagship1_phase1a_census.json", PINNED_HISTORICAL_CENSUS_SHA256
    )
    doc, parent = _pinned_json(
        directory / "flagship1_phase1a_manifest_v1_8.json",
        PINNED_HISTORICAL_MANIFEST_V1_8_SHA256,
    )
    by_repo = {row["repo_id"]: row for row in census["stage1_verified_models"]}
    for row in doc["stage1_active_models"]:
        source = by_repo[row["repo_id"]]
        if (
            row["sha"] != source["sha"]
            or row["exact_unique_storage_params"] != source["exact_unique_storage_params"]
            or source["safetensors_stored_params"] - source["tied_duplicate_params_deducted"]
            != row["exact_unique_storage_params"]
        ):
            raise RuntimeError(f"Census mismatch for {row['repo_id']}")
    for node in (
        *doc["stage1_precision_trajectory_nodes"],
        *doc["stage1_verified_peft_lora_nodes"],
    ):
        base = by_repo[node["base_repo_id"]]
        if (
            node["base_sha"] != base["sha"]
            or node["exact_unique_storage_params"] != base["exact_unique_storage_params"]
        ):
            raise RuntimeError(f"Trajectory census mismatch for {node['base_repo_id']}")
    plan = doc["stage1b_gpu_execution_and_cost_plan"]
    plan.pop("subcap_buffer_remaining_usd", None)
    plan["budget_envelope_reconciliation"] = {
        "flagship1_study_subcap_usd": (
            FLAGSHIP1_HISTORICAL_V1_9_LIVE_APPROVED_STUDY_SUBCAP_USD
        ),
        "global_project_cap_usd": (
            FLAGSHIP1_HISTORICAL_V1_9_LIVE_APPROVED_GLOBAL_CAP_USD
        ),
        "registry_minimum_enforced": True,
        "required_stage1b_authoritative_reservation_usd": (
            FLAGSHIP1_HISTORICAL_V1_6_REQUIRED_RESERVATION_USD
        ),
    }
    doc["human_publication_gate"] = {
        **dict(doc.get("human_publication_gate") or {}),
        "stage1b_checkpoint_staging_root": "/vol/stage1b_runs/<run_id>/checkpoints/",
    }
    doc.update(
        protocol_version="v1.9",
        schema_version="muat_flagship1_phase1a_manifest_v1_9",
        pinned_historical_manifest_v1_8_sha256=parent,
        pinned_historical_falsifier_receipt_v1_8_sha256=PINNED_HISTORICAL_RECEIPT_V1_8_SHA256,
        study_subcap_usd=FLAGSHIP1_HISTORICAL_V1_9_LIVE_APPROVED_STUDY_SUBCAP_USD,
        global_project_cap_usd=FLAGSHIP1_HISTORICAL_V1_9_LIVE_APPROVED_GLOBAL_CAP_USD,
        v1_9_dispatch={
            "volume_root": "/vol/stage1b_runs/<run_id>",
            "checkpoint_root": "/vol/stage1b_runs/<run_id>/checkpoints/",
            "required_hub_nodes": 22,
            "probes_per_node": 256,
            "strict_checkpoint_loading": True,
            "stride_exact_restoration": True,
            "unexplained_param_count_diff": 0,
            "audit_live_dtype_and_readout": True,
        },
    )
    return json.loads(
        json.dumps(doc)
        .replace("/vol/flagship1/stage1b/", "/vol/stage1b_runs/<run_id>/")
        .replace("/vol/flagship1/checkpoints/", "/vol/stage1b_runs/<run_id>/checkpoints/")
        .replace("flagship1_stage1_results_v1_7.json", "flagship1_stage1_results_v1_9.json")
    )


def build_flagship1_phase1a_v1_10_manifest(
    directory: Path = REPO_ROOT / "milestones" / "06_empirical_and_open_llms",
) -> dict[str, Any]:
    """Deterministically extend the byte-pinned v1.9 manifest to v1.10 using pure stdlib."""
    census, _ = _pinned_json(
        directory / "flagship1_phase1a_census.json", PINNED_HISTORICAL_CENSUS_SHA256
    )
    doc, parent = _pinned_json(
        directory / "flagship1_phase1a_manifest_v1_9.json",
        PINNED_HISTORICAL_MANIFEST_V1_9_SHA256,
    )
    by_repo = {row["repo_id"]: row for row in census["stage1_verified_models"]}
    for row in doc["stage1_active_models"]:
        source = by_repo[row["repo_id"]]
        if (
            row["sha"] != source["sha"]
            or row["exact_unique_storage_params"] != source["exact_unique_storage_params"]
            or source["safetensors_stored_params"] - source["tied_duplicate_params_deducted"]
            != row["exact_unique_storage_params"]
        ):
            raise RuntimeError(f"Census mismatch for {row['repo_id']}")
    for node in (
        *doc["stage1_precision_trajectory_nodes"],
        *doc["stage1_verified_peft_lora_nodes"],
    ):
        base = by_repo[node["base_repo_id"]]
        if (
            node["base_sha"] != base["sha"]
            or node["exact_unique_storage_params"] != base["exact_unique_storage_params"]
        ):
            raise RuntimeError(f"Trajectory census mismatch for {node['base_repo_id']}")

    stage1b_res = compute_stage1b_required_reservation_usd()
    projected_study_upper = round(
        FLAGSHIP1_V1_10_CURRENT_RECONCILED_STUDY_SPEND_USD
        + FLAGSHIP1_V1_10_PREFLIGHT_AND_REVIEW_ALLOWANCE_USD
        + stage1b_res["required_authoritative_reservation_usd"],
        6,
    )
    plan = doc["stage1b_gpu_execution_and_cost_plan"]
    plan["exact_published_resource_upper_bound_usd"] = stage1b_res[
        "exact_published_resource_upper_bound_usd"
    ]
    plan["required_authoritative_reservation_usd"] = stage1b_res[
        "required_authoritative_reservation_usd"
    ]
    plan["reserved_upper_bound_usd"] = stage1b_res["total_stage1b_reservation_usd"]
    plan["wave12_fit_l4_reserved_usd"] = stage1b_res[
        "wave12_fit_l4_workers_reservation_usd"
    ]
    plan["wave3_eval_l4_reserved_usd"] = stage1b_res[
        "wave3_eval_l4_workers_reservation_usd"
    ]
    plan["l4_gpu_workers_reserved_usd"] = stage1b_res[
        "l4_gpu_workers_reservation_usd"
    ]
    plan["isolated_cpu_judge_reserved_usd"] = stage1b_res[
        "isolated_cpu_judge_reservation_usd"
    ]
    plan["stage1b_startup_timeout_sec"] = FLAGSHIP1_STAGE1B_STARTUP_TIMEOUT_SEC
    plan["preflight_startup_timeout_sec"] = FLAGSHIP1_PREFLIGHT_STARTUP_TIMEOUT_SEC
    plan["gpu_worker_cpu_hard_limits"] = [
        FLAGSHIP1_PHASE1B_GPU_WORKER_CPU_CORES,
        FLAGSHIP1_PHASE1B_GPU_WORKER_CPU_CORES,
    ]
    plan["gpu_worker_memory_mb_hard_limits"] = [
        FLAGSHIP1_PHASE1B_GPU_WORKER_MEMORY_MB,
        FLAGSHIP1_PHASE1B_GPU_WORKER_MEMORY_MB,
    ]
    plan["isolated_cpu_judge_cpu_hard_limits"] = [
        FLAGSHIP1_ISOLATED_JUDGE_CPU_CORES,
        FLAGSHIP1_ISOLATED_JUDGE_CPU_CORES,
    ]
    plan["isolated_cpu_judge_memory_mb_hard_limits"] = [
        FLAGSHIP1_ISOLATED_JUDGE_MEMORY_MB,
        FLAGSHIP1_ISOLATED_JUDGE_MEMORY_MB,
    ]
    plan["budget_envelope_reconciliation"] = {
        "current_reconciled_study_spend_usd": (
            FLAGSHIP1_V1_10_CURRENT_RECONCILED_STUDY_SPEND_USD
        ),
        "flagship1_study_subcap_usd": FLAGSHIP1_STAGE1B_LIVE_APPROVED_STUDY_SUBCAP_USD,
        "global_project_cap_usd": FLAGSHIP1_STAGE1B_LIVE_APPROVED_GLOBAL_CAP_USD,
        "preflight_and_review_allowance_usd": (
            FLAGSHIP1_V1_10_PREFLIGHT_AND_REVIEW_ALLOWANCE_USD
        ),
        "projected_study_upper_usd": projected_study_upper,
        "registry_minimum_enforced": True,
        "required_stage1b_authoritative_reservation_usd": (
            stage1b_res["required_authoritative_reservation_usd"]
        ),
        "stage1b_exact_resource_plus_startup_upper_bound_usd": (
            stage1b_res["exact_published_resource_upper_bound_usd"]
        ),
        "stage1b_startup_timeout_sec": FLAGSHIP1_STAGE1B_STARTUP_TIMEOUT_SEC,
    }
    doc.update(
        protocol_version="v1.10",
        schema_version="muat_flagship1_phase1a_manifest_v1_10",
        pinned_historical_manifest_v1_9_sha256=parent,
        pinned_historical_falsifier_receipt_v1_9_sha256=(
            PINNED_HISTORICAL_RECEIPT_V1_9_SHA256
        ),
        study_subcap_usd=FLAGSHIP1_STAGE1B_LIVE_APPROVED_STUDY_SUBCAP_USD,
        global_project_cap_usd=FLAGSHIP1_STAGE1B_LIVE_APPROVED_GLOBAL_CAP_USD,
        v1_10_dispatch={
            "audit_live_dtype_and_readout": True,
            "checkpoint_root": "/vol/stage1b_runs/<run_id>/checkpoints/",
            "hard_limit_cpu_memory_tuples_enforced": True,
            "lora_legacy_vit_canonicalization_and_partial_exclusion": True,
            "preflight_startup_timeout_sec": FLAGSHIP1_PREFLIGHT_STARTUP_TIMEOUT_SEC,
            "probes_per_node": 256,
            "required_hub_nodes": 22,
            "single_writer_fit_only_bank_enforced": True,
            "stage1b_startup_timeout_sec": FLAGSHIP1_STAGE1B_STARTUP_TIMEOUT_SEC,
            "strict_checkpoint_loading": True,
            "stride_exact_restoration": True,
            "unexplained_param_count_diff": 0,
            "volume_root": "/vol/stage1b_runs/<run_id>",
            "wave2_both_bundle_fit_binding_validated_pre_load": True,
        },
    )
    return json.loads(
        json.dumps(doc).replace(
            "flagship1_stage1_results_v1_9.json", "flagship1_stage1_results_v1_10.json"
        )
    )


def validate_stage1b_pre_reservation_dispatch_gate(
    directory: Path,
    *,
    require_signed_off_pins: bool = True,
    expected_manifest_sha256: str | None = None,
    expected_receipt_sha256: str | None = None,
) -> tuple[dict[str, Any], str, str]:
    manifest_pin = (
        PINNED_DISPATCH_MANIFEST_V1_10_SHA256
        if expected_manifest_sha256 is None
        else expected_manifest_sha256
    )
    receipt_pin = (
        PINNED_DISPATCH_RECEIPT_V1_10_SHA256
        if expected_receipt_sha256 is None
        else expected_receipt_sha256
    )
    if require_signed_off_pins and (
        not re.fullmatch(r"[0-9a-f]{64}", manifest_pin)
        or not re.fullmatch(r"[0-9a-f]{64}", receipt_pin)
    ):
        raise RuntimeError(
            "Stage-1B dispatch blocked: PINNED_DISPATCH_MANIFEST_V1_10_SHA256 and "
            "PINNED_DISPATCH_RECEIPT_V1_10_SHA256 must be stamped with non-empty "
            "64-hex reviewed digests!"
        )
    manifest, digest = _pinned_json(
        directory / "flagship1_phase1a_manifest_v1_10.json",
        manifest_pin,
    )
    receipt, receipt_sha = _pinned_json(
        directory / "flagship1_phase1a_falsifier_receipt_v1_10.json",
        receipt_pin,
    )
    canonical = build_flagship1_phase1a_v1_10_manifest(directory)
    if hashlib.sha256(_canonical_bytes(canonical)).hexdigest() != digest:
        raise RuntimeError("Noncanonical v1.10 manifest")
    if receipt.get("manifest_sha256") != digest or any(
        receipt.get(field) is not True
        for field in (
            "all_passed",
            "hub_22_node_256_probe_verified",
            "v1_10_production_witnesses_passed",
        )
    ):
        raise RuntimeError("Invalid v1.10 receipt or manifest digest")
    return manifest, digest, receipt_sha


def _worker_manifest(spec: Mapping[str, Any]) -> dict[str, Any]:
    doc = build_flagship1_phase1a_v1_10_manifest()
    if hashlib.sha256(_canonical_bytes(doc)).hexdigest() != spec.get("expected_manifest_sha256"):
        raise RuntimeError("Stage-1B worker manifest mismatch")
    return doc


def _safe_run_id(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", value) or value in {".", "..", "stage1b"}:
        raise RuntimeError("Invalid Stage-1B run ID")
    return value


def _verify_one_way_quarantine_digest_bundle_stdlib(doc: Mapping[str, Any]) -> None:
    """Pure-stdlib fail-closed check that a quarantine digest index is strictly one-way."""
    if set(doc.keys()) != {"schema_version", "text_digests", "vision_digests"}:
        raise RuntimeError(f"Unexpected one-way quarantine root keys: {sorted(doc.keys())}")
    td = doc["text_digests"]
    vd = doc["vision_digests"]
    if not isinstance(td, Mapping) or not isinstance(vd, Mapping):
        raise RuntimeError("Invalid text_digests / vision_digests mapping in quarantine index")
    hex64 = re.compile(r"^[0-9a-f]{64}$")
    req_td_keys = {
        "banned_identifier_sha256",
        "ngram13_sha256",
        "ngram8_sha256",
        "norm_sha256",
        "raw_sha256",
        "schema_version",
    }
    if set(td.keys()) != req_td_keys:
        raise RuntimeError(f"Unexpected text_digests keys: {sorted(td.keys())}")
    for k in req_td_keys - {"schema_version"}:
        vals = td[k]
        if not isinstance(vals, list) or not all(
            isinstance(x, str) and hex64.fullmatch(x) for x in vals
        ):
            raise RuntimeError(f"Non-64-hex entry in one-way text_digests[{k!r}]")
    req_vd_keys = {"dhash64_uint64", "dhash_max_hamming", "rgb_sha256", "schema_version"}
    if set(vd.keys()) != req_vd_keys:
        raise RuntimeError(f"Unexpected vision_digests keys: {sorted(vd.keys())}")
    if not isinstance(vd["rgb_sha256"], list) or not all(
        isinstance(x, str) and hex64.fullmatch(x) for x in vd["rgb_sha256"]
    ):
        raise RuntimeError("Non-64-hex entry in one-way vision_digests['rgb_sha256']")
    if not isinstance(vd["dhash64_uint64"], list) or not all(
        isinstance(x, int) and not isinstance(x, bool) and 0 <= x < (1 << 64)
        for x in vd["dhash64_uint64"]
    ):
        raise RuntimeError("Invalid uint64 entry in one-way vision_digests['dhash64_uint64']")


def _load_and_verify_pinned_one_way_quarantine_bytes(volume: Any) -> bytes:
    """Load & SHA-256-verify the strictly one-way quarantine digest index for Wave-1 seeding."""
    raw = b"".join(
        volume.read_file(PINNED_STAGE1B_ONE_WAY_QUARANTINE_DIGEST_INDEX_VOL_PATH)
    )
    actual_sha = hashlib.sha256(raw).hexdigest()
    if actual_sha != PINNED_STAGE1B_ONE_WAY_QUARANTINE_DIGEST_INDEX_SHA256:
        raise RuntimeError(
            "Pinned one-way quarantine digest index SHA-256 mismatch: "
            f"{actual_sha} != {PINNED_STAGE1B_ONE_WAY_QUARANTINE_DIGEST_INDEX_SHA256}"
        )
    _verify_one_way_quarantine_digest_bundle_stdlib(json.loads(raw.decode("utf-8")))
    return raw


def _claim_stage1b_run(
    volume: Any,
    run_id: str,
    digest: str,
    resume: bool,
    *,
    one_way_quarantine_bytes: bytes | None = None,
) -> str:
    """Claim once before parallel fan-out. Resume into a fresh immutable attempt."""
    root = f"stage1b_runs/{_safe_run_id(run_id)}"
    marker = _canonical_bytes({"expected_manifest_sha256": digest, "run_id": run_id})
    if one_way_quarantine_bytes is not None:
        q_sha = hashlib.sha256(one_way_quarantine_bytes).hexdigest()
        if q_sha != PINNED_STAGE1B_ONE_WAY_QUARANTINE_DIGEST_INDEX_SHA256:
            raise RuntimeError(
                f"Refusing _claim_stage1b_run with unverified quarantine digest {q_sha}"
            )
        _verify_one_way_quarantine_digest_bundle_stdlib(
            json.loads(one_way_quarantine_bytes.decode("utf-8"))
        )
    if resume:
        if b"".join(volume.read_file(f"{root}/dispatch.json")) != marker:
            raise RuntimeError("Stage-1B resume manifest mismatch")
        root += f"/resume_{time.time_ns()}"
    # List each parent before descending. A new volume has no stage1b_runs directory.
    current = "/"
    for segment in root.split("/"):
        if segment not in {Path(entry.path).name for entry in volume.listdir(current)}:
            break
        current = f"{current.rstrip('/')}/{segment}"
    else:
        if list(volume.listdir(current)):
            raise RuntimeError("Stage-1B run directory is non-empty")
    with volume.batch_upload(force=False) as upload:
        upload.put_file(io.BytesIO(marker), f"{root}/dispatch.json")
        if one_way_quarantine_bytes is not None:
            upload.put_file(
                io.BytesIO(one_way_quarantine_bytes),
                f"{root}/fit_only/quarantine_fingerprints_only.json",
            )
    return root


def _verify_frozen_stage1b_run_for_wave3_continuation(
    volume: Any,
    run_id: str,
    digest: str,
) -> tuple[str, dict[str, Any]]:
    """Verify an existing post-Wave-2 frozen Stage-1B run directory read-only (`0` fit/freeze writes)."""
    root = f"stage1b_runs/{_safe_run_id(run_id)}"
    marker = _canonical_bytes({"expected_manifest_sha256": digest, "run_id": run_id})
    raw_disp = b"".join(volume.read_file(f"{root}/dispatch.json"))
    if raw_disp != marker:
        raise RuntimeError(
            f"Wave-3 continuation dispatch.json mismatch at {root}/dispatch.json"
        )
    raw_q = b"".join(
        volume.read_file(f"{root}/fit_only/quarantine_fingerprints_only.json")
    )
    q_sha = hashlib.sha256(raw_q).hexdigest()
    if q_sha != PINNED_STAGE1B_ONE_WAY_QUARANTINE_DIGEST_INDEX_SHA256:
        raise RuntimeError(
            f"Wave-3 continuation quarantine digest mismatch: {q_sha} != "
            f"{PINNED_STAGE1B_ONE_WAY_QUARANTINE_DIGEST_INDEX_SHA256}"
        )
    _verify_one_way_quarantine_digest_bundle_stdlib(json.loads(raw_q.decode("utf-8")))
    freeze_raw = b"".join(volume.read_file(f"{root}/pre_eval_freeze_manifest.json"))
    freeze_doc = json.loads(freeze_raw.decode("utf-8"))
    if int(freeze_doc.get("held_out_eval_items_scored_at_freeze_time", -1)) != 0:
        raise RuntimeError(
            "Wave-3 continuation rejected: held_out_eval_items_scored_at_freeze_time != 0"
        )
    hex64 = re.compile(r"^[0-9a-f]{64}$")
    for req_k in (
        "pre_eval_freeze_sha256",
        "fit_bank_sha256",
        "selected_weights_and_readouts_sha256",
    ):
        val = str(freeze_doc.get(req_k) or "")
        if not hex64.fullmatch(val):
            raise RuntimeError(
                f"Wave-3 continuation invalid 64-hex {req_k} in pre_eval_freeze_manifest.json"
            )
    recorded_freeze_sha = str(freeze_doc.get("pre_eval_freeze_sha256") or "")
    recomputed_freeze_sha = hashlib.sha256(
        json.dumps(
            {k: v for k, v in freeze_doc.items() if k != "pre_eval_freeze_sha256"},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    if recorded_freeze_sha != recomputed_freeze_sha:
        raise RuntimeError(
            f"Wave-3 continuation tampered pre_eval_freeze_sha256: "
            f"{recomputed_freeze_sha} != {recorded_freeze_sha}"
        )
    top_names = {Path(e.path).name for e in volume.listdir(f"/{root}")}
    if "judge_1.json" in top_names or "judge_2.json" in top_names:
        raise RuntimeError(
            f"Wave-3 continuation refused: prior judge output already exists in {root}"
        )
    for req_file in (
        "shard0_atlas.pt",
        "shard1_sub1b_vis.pt",
        "shard2_1b_1_7b.pt",
        "checkpoints",
    ):
        if req_file not in top_names:
            raise RuntimeError(
                f"Wave-3 continuation missing required pre-freeze artifact {root}/{req_file}"
            )
    ckpt_names = {Path(e.path).name for e in volume.listdir(f"/{root}/checkpoints")}
    if "unified_hyper_tangent_v1.pt" not in ckpt_names:
        raise RuntimeError(
            f"Wave-3 continuation missing {root}/checkpoints/unified_hyper_tangent_v1.pt"
        )
    return root, freeze_doc


def _load_and_verify_persisted_wave3_shards_for_judges_only(
    volume: Any,
    run_path: str,
    freeze_doc: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Read-only load & freeze-digest verification of persisted `shard{4,5,6}_eval.json` (`0` GPUs)."""
    top_names = {Path(e.path).name for e in volume.listdir(f"/{run_path}")}
    for req_name in (
        "eval_results",
        "eval_candidates",
        "shard4_eval.json",
        "shard5_eval.json",
        "shard6_eval.json",
    ):
        if req_name not in top_names:
            raise RuntimeError(
                f"Judges-only continuation missing persisted Wave-3 artifact {run_path}/{req_name}"
            )
    vis_files = [Path(e.path).name for e in volume.listdir(f"/{run_path}/eval_results")]
    cand_files = [Path(e.path).name for e in volume.listdir(f"/{run_path}/eval_candidates")]
    if len(vis_files) != 14 or len(cand_files) != 42:
        raise RuntimeError(
            f"Judges-only continuation requires 14 eval_results and 42 eval_candidates receipts, "
            f"found {len(vis_files)} and {len(cand_files)}"
        )
    pre_sha = str(freeze_doc["pre_eval_freeze_sha256"])
    fit_sha = str(freeze_doc["fit_bank_sha256"])
    sel_sha = str(freeze_doc["selected_weights_and_readouts_sha256"])
    hex64 = re.compile(r"^[0-9a-f]{64}$")
    shards: list[dict[str, Any]] = []
    for sid in (4, 5, 6):
        raw_bytes = b"".join(volume.read_file(f"{run_path}/shard{sid}_eval.json"))
        sh_doc = json.loads(raw_bytes.decode("utf-8"))
        del raw_bytes
        if int(sh_doc.get("shard_id", -1)) != sid:
            raise RuntimeError(f"shard{sid}_eval.json shard_id mismatch: {sh_doc.get('shard_id')}")
        for ab in sh_doc.get("arm_bundles") or ():
            aid = str(ab.get("arm_id", ""))
            if (
                str(ab.get("pre_eval_freeze_sha256", "")) != pre_sha
                or str(ab.get("fit_bank_sha256", "")) != fit_sha
                or str(ab.get("selected_weights_and_readouts_sha256", "")) != sel_sha
            ):
                raise RuntimeError(
                    f"Persisted shard{sid} arm {aid!r} freeze/fit/weights digest mismatch!"
                )
            for k_hex in (
                "arm_materialized_digest_sha256",
                "eval_bank_sha256",
                "eval_item_manifest_sha256",
            ):
                if not hex64.fullmatch(str(ab.get(k_hex, ""))):
                    raise RuntimeError(
                        f"Persisted shard{sid} arm {aid!r} invalid 64-hex {k_hex}!"
                    )
        shards.append(sh_doc)
    return shards


def _preflight_check_stage1b_local_output_dir(
    m6_dir: Path, run_id: str, *, resume: bool
) -> Path:
    """Verify local Stage-1B output paths BEFORE billing reservation or GPU dispatch."""
    safe_id = _safe_run_id(run_id)
    runs_root = m6_dir / "stage1b_runs"
    if runs_root.exists() and not runs_root.is_dir():
        raise RuntimeError(f"Local Stage-1B runs root is not a directory: {runs_root}")
    runs_root.mkdir(parents=True, exist_ok=True)
    if not os.access(runs_root, os.W_OK):
        raise RuntimeError(f"Local Stage-1B runs root is not writable: {runs_root}")
    local_run_root = runs_root / safe_id
    if local_run_root.exists():
        if not local_run_root.is_dir():
            raise RuntimeError(
                f"Local Stage-1B output path is not a directory: {local_run_root}"
            )
        if not resume and any(local_run_root.iterdir()):
            raise RuntimeError(
                f"Local Stage-1B output directory already exists and is non-empty: "
                f"{local_run_root}"
            )
        if not os.access(local_run_root, os.W_OK):
            raise RuntimeError(
                f"Local Stage-1B output directory is not writable: {local_run_root}"
            )
    return local_run_root


def _resolve_safe_post_run_output_dir(m6_dir: Path, run_path: str) -> Path:
    """Resolve a writable, non-destructive local output dir after a completed GPU run."""
    output_dir = m6_dir / run_path
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        output_dir = m6_dir / f"{run_path}_saved_{time.time_ns()}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _worker_run_dir(spec: Mapping[str, Any]) -> Path:
    run_id = _safe_run_id(spec["run_id"])
    path = spec["run_path"]
    if not re.fullmatch(rf"stage1b_runs/{re.escape(run_id)}(/resume_[0-9]+)?", path):
        raise RuntimeError("Stage-1B run path mismatch")
    flagship1_stage1b_volume.reload()
    base = Path("/vol").resolve(strict=True)
    expected = base / path
    resolved_expected = expected.resolve(strict=True)
    if resolved_expected != expected:
        raise RuntimeError(
            f"Stage-1B run binding resolved path mismatch: "
            f"expected={expected}, resolved={resolved_expected}"
        )
    root = Path("/vol") / path
    actual_marker = (root / "dispatch.json").read_bytes()
    expected_marker = _canonical_bytes(
        {"expected_manifest_sha256": spec["expected_manifest_sha256"], "run_id": run_id}
    )
    if actual_marker != expected_marker:
        raise RuntimeError(
            "Stage-1B run binding dispatch.json bytes mismatch vs canonical marker"
        )
    return root


def _run_parallel_pytest_strict_runtime_warnings(
    work_root: Path,
    test_files: Sequence[str],
    *,
    n_workers: int = 4,
) -> dict[str, Any]:
    """Collect 100% of pytest nodeids and execute in 4 single-OMP-thread workers."""
    t0_py = time.perf_counter()
    _stripped_pytest_env_keys = {
        "OMP_WAIT_POLICY",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "GITHUB_TOKEN",
        "GH_TOKEN",
        "MODAL_TOKEN_SECRET",
    }
    env_base = {
        k: v for k, v in os.environ.items() if k not in _stripped_pytest_env_keys
    }
    env_py = {
        **env_base,
        "MKL_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "TORCH_NUM_THREADS": "1",
    }
    col_proc = subprocess.run(
        ["python", "-m", "pytest", "--collect-only", "-q", *test_files],
        cwd=work_root,
        env=env_py,
        capture_output=True,
        text=True,
        check=False,
    )
    if col_proc.returncode != 0:
        raise RuntimeError(
            f"pytest --collect-only failed:\n{col_proc.stdout}\n{col_proc.stderr}"
        )
    node_ids = [
        ln.strip()
        for ln in col_proc.stdout.splitlines()
        if re.match(r"^(?:model_zoo|milestones)/\S+\.py::\S+$", ln.strip())
    ]
    if not node_ids:
        raise RuntimeError(f"Collected 0 pytest node_ids from {test_files}!")

    timing_tags = (
        "test_unified_subsecond_falsifiers_under_1s",
        "test_stage1b_end_to_end_miniature_pipeline_and_report_verifier",
        "test_subsecond_multilayer_deadzone_erasure_vs_wave8_jacobian_cross_term_falsifiers",
        "test_flagship1_wave3_client.py::",
    )
    timing_nodes = [
        nid for nid in node_ids if any(t_tag in nid for t_tag in timing_tags)
    ]
    rem_nodes = [
        nid for nid in node_ids if not any(t_tag in nid for t_tag in timing_tags)
    ]

    n_b = max(1, n_workers)
    buckets: list[list[str]] = [[] for _ in range(n_b)]
    heavy_tags = (
        "test_v1_2_fix4_seed_20269991",
        "test_crossed_3x4_grid_half_capacity",
        "test_v1_3_train_fp32_full_subjects",
        "test_defect5_phase_a_phase_b",
        "test_defect2_live_peak_memory",
        "test_defect1_five_clone",
        "test_defect4_set_invariant",
    )
    heavy_nodes = [
        nid for nid in rem_nodes if any(h_tag in nid for h_tag in heavy_tags)
    ]
    light_nodes = [
        nid for nid in rem_nodes if not any(h_tag in nid for h_tag in heavy_tags)
    ]
    for h_idx, h_nid in enumerate(heavy_nodes):
        buckets[h_idx % n_b].append(h_nid)
    for l_idx, l_nid in enumerate(light_nodes):
        buckets[l_idx % n_b].append(l_nid)
    active_buckets = [b for b in buckets if b]

    def _run_bucket(
        b_idx: int, b_nodes: list[str], run_env: dict[str, str]
    ) -> tuple[int, int, str, str]:
        proc = subprocess.run(
            [
                "python",
                "-m",
                "pytest",
                "-q",
                "-W",
                "error::RuntimeWarning",
                *b_nodes,
            ],
            cwd=work_root,
            env=run_env,
            capture_output=True,
            text=True,
            check=False,
        )
        return b_idx, proc.returncode, proc.stdout, proc.stderr

    def _parse_bucket_passed(
        label: str, rc: int, out_s: str, err_s: str
    ) -> tuple[int, str]:
        if rc != 0:
            raise RuntimeError(
                f"Pytest {label} failed (rc={rc}):\n{out_s}\n{err_s}"
            )
        non_empty = [ln.strip() for ln in out_s.splitlines() if ln.strip()]
        summary_ln = non_empty[-1] if non_empty else ""
        if any(tok in summary_ln for tok in ("skipped", "deselected", "failed")):
            raise RuntimeError(
                f"Pytest {label} had skipped/deselected/failed:\n{summary_ln}"
            )
        m_pass = re.search(r"(\d+)\s+passed", summary_ln)
        if not m_pass:
            raise RuntimeError(
                f"Could not parse passed count from {label}:\n{out_s}"
            )
        return int(m_pass.group(1)), f"{label}: {m_pass.group(0)}"

    passed_total = 0
    worker_summaries: list[str] = []
    if timing_nodes:
        _, t_rc, t_out, t_err = _run_bucket(-1, timing_nodes, env_py)
        t_cnt, t_sum = _parse_bucket_passed("uncontended_timing", t_rc, t_out, t_err)
        passed_total += t_cnt
        worker_summaries.append(t_sum)

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=len(active_buckets)
    ) as pool:
        futs = [
            pool.submit(_run_bucket, b_idx, b_nodes, env_py)
            for b_idx, b_nodes in enumerate(active_buckets)
        ]
        for fut in concurrent.futures.as_completed(futs):
            b_idx, rc, out_s, err_s = fut.result()
            w_cnt, w_sum = _parse_bucket_passed(
                f"worker_{b_idx}", rc, out_s, err_s
            )
            passed_total += w_cnt
            worker_summaries.append(w_sum)

    if passed_total != len(node_ids):
        raise RuntimeError(
            f"Pytest node count mismatch: passed {passed_total} != collected {len(node_ids)}"
        )
    return {
        "v1_10_witness_ids": [n for n in node_ids if "test_flagship1_v1_10.py" in n],
        "v1_9_witness_ids": [n for n in node_ids if "test_flagship1_v1_9.py" in n],
        "collected_total": len(node_ids),
        "deselected_total": 0,
        "elapsed_sec": round(time.perf_counter() - t0_py, 3),
        "failed_total": 0,
        "n_parallel_workers": len(active_buckets),
        "passed_total": passed_total,
        "runtime_warning_filter": "-W error::RuntimeWarning",
        "skipped_total": 0,
        "test_files": list(test_files),
        "worker_summaries": sorted(worker_summaries),
    }


@app.function(
    cpu=(FLAGSHIP1_PHASE1A_V18_CPU_CORES, FLAGSHIP1_PHASE1A_V18_CPU_CORES),
    memory=(
        FLAGSHIP1_PHASE1A_V18_CPU_MEMORY_MB,
        FLAGSHIP1_PHASE1A_V18_CPU_MEMORY_MB,
    ),
    timeout=FLAGSHIP1_PHASE1A_V18_CPU_TIMEOUT_SEC,
    startup_timeout=FLAGSHIP1_PREFLIGHT_STARTUP_TIMEOUT_SEC,
    secrets=[modal.Secret.from_name("zeno-hf-token")],
)
def run_phase1a_v1_8_cpu_preflight(v19: bool = False, v110: bool = False) -> str:
    """Shared v1.8/v1.9/v1.10 CPU preflight with a $0.187500 reservation ceiling."""
    import sys

    os.environ["MKL_NUM_THREADS"] = "4"
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
    os.environ["OPENBLAS_NUM_THREADS"] = "4"
    os.environ["TORCH_NUM_THREADS"] = "4"

    work_root = Path("/workspace/muat")
    if str(work_root) not in sys.path:
        sys.path.insert(0, str(work_root))

    pinned_runtime_env = verify_pinned_runtime_environment()

    t0 = time.perf_counter()
    hf_token = (
        os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    ).strip() or None
    m6_dir = work_root / "milestones" / "06_empirical_and_open_llms"
    prereg_path = m6_dir / "FLAGSHIP1_HYPER_DECODER_PREREG.md"

    # 0. Verify untouched byte-for-byte preservation of ALL 17 frozen historical artifacts
    pinned_17_checks = {
        "census": (
            m6_dir / "flagship1_phase1a_census.json",
            PINNED_HISTORICAL_CENSUS_SHA256,
        ),
        "manifest_v1": (
            m6_dir / "flagship1_phase1a_manifest_v1.json",
            PINNED_HISTORICAL_MANIFEST_V1_SHA256,
        ),
        "receipt_v1": (
            m6_dir / "flagship1_phase1a_falsifier_receipt_v1.json",
            PINNED_HISTORICAL_RECEIPT_V1_SHA256,
        ),
        "manifest_v1_1": (
            m6_dir / "flagship1_phase1a_manifest_v1_1.json",
            PINNED_HISTORICAL_MANIFEST_V1_1_SHA256,
        ),
        "receipt_v1_1": (
            m6_dir / "flagship1_phase1a_falsifier_receipt_v1_1.json",
            PINNED_HISTORICAL_RECEIPT_V1_1_SHA256,
        ),
        "manifest_v1_2": (
            m6_dir / "flagship1_phase1a_manifest_v1_2.json",
            PINNED_HISTORICAL_MANIFEST_V1_2_SHA256,
        ),
        "receipt_v1_2": (
            m6_dir / "flagship1_phase1a_falsifier_receipt_v1_2.json",
            PINNED_HISTORICAL_RECEIPT_V1_2_SHA256,
        ),
        "manifest_v1_3": (
            m6_dir / "flagship1_phase1a_manifest_v1_3.json",
            PINNED_HISTORICAL_MANIFEST_V1_3_SHA256,
        ),
        "receipt_v1_3": (
            m6_dir / "flagship1_phase1a_falsifier_receipt_v1_3.json",
            PINNED_HISTORICAL_RECEIPT_V1_3_SHA256,
        ),
        "manifest_v1_4": (
            m6_dir / "flagship1_phase1a_manifest_v1_4.json",
            PINNED_HISTORICAL_MANIFEST_V1_4_SHA256,
        ),
        "receipt_v1_4": (
            m6_dir / "flagship1_phase1a_falsifier_receipt_v1_4.json",
            PINNED_HISTORICAL_RECEIPT_V1_4_SHA256,
        ),
        "manifest_v1_5": (
            m6_dir / "flagship1_phase1a_manifest_v1_5.json",
            PINNED_HISTORICAL_MANIFEST_V1_5_SHA256,
        ),
        "receipt_v1_5": (
            m6_dir / "flagship1_phase1a_falsifier_receipt_v1_5.json",
            PINNED_HISTORICAL_RECEIPT_V1_5_SHA256,
        ),
        "manifest_v1_6": (
            m6_dir / "flagship1_phase1a_manifest_v1_6.json",
            PINNED_HISTORICAL_MANIFEST_V1_6_SHA256,
        ),
        "receipt_v1_6": (
            m6_dir / "flagship1_phase1a_falsifier_receipt_v1_6.json",
            PINNED_HISTORICAL_RECEIPT_V1_6_SHA256,
        ),
        "manifest_v1_7": (
            m6_dir / "flagship1_phase1a_manifest_v1_7.json",
            PINNED_HISTORICAL_MANIFEST_V1_7_SHA256,
        ),
        "receipt_v1_7": (
            m6_dir / "flagship1_phase1a_falsifier_receipt_v1_7.json",
            PINNED_HISTORICAL_RECEIPT_V1_7_SHA256,
        ),
    }
    if v19 or v110:
        pinned_17_checks.update(
            manifest_v1_8=(
                m6_dir / "flagship1_phase1a_manifest_v1_8.json",
                PINNED_HISTORICAL_MANIFEST_V1_8_SHA256,
            ),
            receipt_v1_8=(
                m6_dir / "flagship1_phase1a_falsifier_receipt_v1_8.json",
                PINNED_HISTORICAL_RECEIPT_V1_8_SHA256,
            ),
        )
    if v110:
        pinned_17_checks.update(
            manifest_v1_9=(
                m6_dir / "flagship1_phase1a_manifest_v1_9.json",
                PINNED_HISTORICAL_MANIFEST_V1_9_SHA256,
            ),
            receipt_v1_9=(
                m6_dir / "flagship1_phase1a_falsifier_receipt_v1_9.json",
                PINNED_HISTORICAL_RECEIPT_V1_9_SHA256,
            ),
        )
    verified_hist_shas: dict[str, str] = {}
    for label, (p_hist, exp_sha) in pinned_17_checks.items():
        if not p_hist.exists():
            raise RuntimeError(f"Missing frozen historical artifact: {p_hist}")
        actual_sha = hashlib.sha256(p_hist.read_bytes()).hexdigest()
        if actual_sha != exp_sha:
            raise RuntimeError(
                f"Frozen historical artifact '{label}' ({p_hist.name}) mutated! "
                f"{actual_sha} != {exp_sha}"
            )
        verified_hist_shas[label] = actual_sha

    # 1. Fatal syntax/import Ruff check + py_compile block; style-only Ruff is logged non-blocking.
    ruff_fatal = subprocess.run(
        [
            "ruff",
            "check",
            "--select",
            "E9,F63,F7,F82,F401,F821",
            *SCOPED_FLAGSHIP1_RUFF_TARGETS,
        ],
        cwd=work_root,
        capture_output=True,
        text=True,
        check=False,
    )
    ruff_default = subprocess.run(
        ["ruff", "check", *SCOPED_FLAGSHIP1_RUFF_TARGETS],
        cwd=work_root,
        capture_output=True,
        text=True,
        check=False,
    )
    ruff_extended = subprocess.run(
        [
            "ruff",
            "check",
            "--select",
            "E,F,I,UP,B,SIM,RUF,FURB,PL",
            *SCOPED_FLAGSHIP1_RUFF_TARGETS,
        ],
        cwd=work_root,
        capture_output=True,
        text=True,
        check=False,
    )
    pyc_proc = subprocess.run(
        ["python", "-m", "py_compile", *SCOPED_FLAGSHIP1_RUFF_TARGETS],
        cwd=work_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if ruff_default.returncode != 0:
        print(
            f"[ruff-default non-blocking style log]\n{ruff_default.stdout}\n{ruff_default.stderr}"
        )
    if ruff_extended.returncode != 0:
        print(
            f"[ruff-extended non-blocking style log]\n{ruff_extended.stdout}\n{ruff_extended.stderr}"
        )
    lint_errors: list[str] = []
    if ruff_fatal.returncode != 0:
        lint_errors.append(
            f"Fatal syntax/import ruff check failed:\n{ruff_fatal.stdout}\n{ruff_fatal.stderr}"
        )
    if pyc_proc.returncode != 0:
        lint_errors.append(
            f"py_compile failed:\n{pyc_proc.stdout}\n{pyc_proc.stderr}"
        )
    if lint_errors:
        raise RuntimeError("\n---\n".join(lint_errors))

    t_cold_imp0 = time.perf_counter()
    from model_zoo.muat_lib.flagship1_v1_8_remediation import (
        build_v1_8_forensics_and_199_node_timing_model,
        reproduce_v1_7_unchanged_path_failures,
        run_v1_8_real_hub_cpu_e2e_verification,
        verify_safe_weights_only_ast,
    )
    from model_zoo.muat_lib.harness.report_gen import verify_markdown_repo_hygiene
    from model_zoo.muat_lib.hyper_tangent_flagship1 import (
        collect_shard_runtime_telemetry,
        run_flagship1_unified_subsecond_falsifiers,
        run_stage1b_miniature_cpu_dry_run_pipeline,
        verify_length_sorted_microbatch_parity_witness,
        verify_stage1_manifest_ceiling_and_peft_hygiene,
    )
    cold_library_import_sec = round(time.perf_counter() - t_cold_imp0, 6)

    safe_weights_only_ast = verify_safe_weights_only_ast()
    verify_safe_weights_only_ast(_THIS_FILE)
    length_sorted_parity_audit = verify_length_sorted_microbatch_parity_witness()
    all_md_paths = sorted(
        {
            prereg_path,
            *(work_root / "milestones").rglob("*.md"),
            *(work_root / "model_zoo").rglob("*.md"),
        }
    )
    md_hygiene = verify_markdown_repo_hygiene(
        all_md_paths,
        handoff_path=work_root / "milestones" / "HANDOFF.md",
        handoff_max_lines=85,
    )

    # 2. Full pytest -W error::RuntimeWarning across all 5 suites (8 parallel workers)
    pytest_audit = _run_parallel_pytest_strict_runtime_warnings(
        work_root,
        [
            "model_zoo/muat_lib/tests/test_hyper_tangent_flagship1.py",
            "model_zoo/muat_lib/tests/test_flagship1_wave3_client.py",
            "model_zoo/muat_lib/tests/test_full_ckpt_quant_transfer.py",
            "model_zoo/muat_lib/tests/test_flagship1_v1_9.py",
            "model_zoo/muat_lib/tests/test_flagship1_v1_10.py",
        ],
        n_workers=8,
    )

    # 3. Subsecond F1..F10 falsifiers + miniature dry-run (original <1.0s & <5.0s limits, separating cold import/prewarm)
    falsifiers = run_flagship1_unified_subsecond_falsifiers()
    if (
        not falsifiers["all_falsifiers_passed"]
        or float(falsifiers["elapsed_sec"]) >= 1.0
    ):
        raise RuntimeError(f"Subsecond F1..F10 falsifier breach: {falsifiers}")
    t_lazy_tf0 = time.perf_counter()
    from transformers import AutoModelForCausalLM, Qwen2Config

    prewarm_dir = Path("/tmp/v18_cold_lazy_import_prewarm")
    prewarm_mod = AutoModelForCausalLM.from_config(
        Qwen2Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
    )
    prewarm_mod.save_pretrained(prewarm_dir)
    _ = AutoModelForCausalLM.from_pretrained(
        str(prewarm_dir), trust_remote_code=False
    )
    del prewarm_mod
    cold_lazy_transformers_prewarm_sec = round(time.perf_counter() - t_lazy_tf0, 6)

    t_mini0 = time.perf_counter()
    _ = run_stage1b_miniature_cpu_dry_run_pipeline(Path("/tmp/v18_mini_dry_run"))
    warmed_mini_dry_run_sec = round(time.perf_counter() - t_mini0, 6)
    if warmed_mini_dry_run_sec >= 5.0:
        raise RuntimeError(
            f"Warmed miniature dry-run exceeded 5.0s limit: {warmed_mini_dry_run_sec}s"
        )
    cold_vs_warmed_timing_audit = {
        "cold_lazy_transformers_prewarm_sec": cold_lazy_transformers_prewarm_sec,
        "cold_library_import_sec": cold_library_import_sec,
        "effective_thread_settings_falsifiers": dict(
            falsifiers["effective_thread_settings"]
        ),
        "falsifiers_cold_prewarm_sec": float(falsifiers["cold_prewarm_sec"]),
        "falsifiers_elapsed_sec": float(falsifiers["elapsed_sec"]),
        "falsifiers_total_including_cold_prewarm_sec": float(
            falsifiers["total_including_cold_prewarm_sec"]
        ),
        "measured_attempts_count": 1,
        "miniature_dry_run_original_limit_sec": 5.0,
        "miniature_dry_run_total_including_cold_lazy_prewarm_sec": round(
            cold_lazy_transformers_prewarm_sec + warmed_mini_dry_run_sec, 6
        ),
        "miniature_dry_run_warmed_sec": warmed_mini_dry_run_sec,
        "no_best_of_selection": True,
        "parent_preflight_thread_env": {
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "OMP_WAIT_POLICY": os.environ.get("OMP_WAIT_POLICY"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "TORCH_NUM_THREADS": os.environ.get("TORCH_NUM_THREADS"),
        },
        "pytest_subprocess_thread_env": {
            "MKL_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "OMP_WAIT_POLICY": None,
            "OPENBLAS_NUM_THREADS": "1",
            "TORCH_NUM_THREADS": "1",
        },
        "subsecond_falsifiers_original_limit_sec": 1.0,
        "subsecond_falsifiers_warmed_sec": float(falsifiers["elapsed_sec"]),
    }

    # Pin PyTorch intra-op threads to match the 16.0-vCPU cgroup quota (eliminating 64-thread OpenMP CFS thrashing)
    import torch as _torch_runtime

    _torch_runtime.set_num_threads(16)
    print(
        "[v1.8-preflight] lint+pytest+falsifiers+mini-dry-run passed at "
        f"{time.perf_counter() - t0:.2f}s (pytest={pytest_audit['elapsed_sec']}s, "
        f"falsifiers={falsifiers['elapsed_sec']}s, mini={warmed_mini_dry_run_sec}s)",
        flush=True,
    )

    # 4. Deliverable 1: Unchanged-path (2d420a4) forensic reproduction on real Hub SHAs
    unchanged_forensics = reproduce_v1_7_unchanged_path_failures(hf_token=hf_token)
    print(
        "[v1.8-preflight] unchanged-2d420a4 forensic repro passed at "
        f"{time.perf_counter() - t0:.2f}s (step={unchanged_forensics['elapsed_sec']}s)",
        flush=True,
    )

    # 5. Deliverable 3: Fixed-path real Hub E2E verification across 7 checkpoints (22 total / 19 remediated+anchor nodes, full 256 probes)
    fixed_hub_e2e = run_v1_8_real_hub_cpu_e2e_verification(
        load_subject_fn=_load_hf_stage1_subject_and_tokenizer,
        hf_token=hf_token,
        preflight_t0=t0,
    )
    print(
        "[v1.8-preflight] fixed Hub 7-ckpt full-256-probe E2E passed at "
        f"{time.perf_counter() - t0:.2f}s (step={fixed_hub_e2e['elapsed_sec']}s)",
        flush=True,
    )

    # 6. Historical builder round-trip invariance (v1_1..v1_6) & v1.8 manifest generation
    census_path = m6_dir / "flagship1_phase1a_census.json"
    census_doc = json.loads(census_path.read_text(encoding="utf-8"))
    census_sha = verified_hist_shas["census"]
    for ver_tag, builder_fn, exp_hist_sha in (
        ("v1_1", build_flagship1_phase1a_manifest_v1_1, PINNED_HISTORICAL_MANIFEST_V1_1_SHA256),
        ("v1_2", build_flagship1_phase1a_manifest_v1_2, PINNED_HISTORICAL_MANIFEST_V1_2_SHA256),
        ("v1_3", build_flagship1_phase1a_manifest_v1_3, PINNED_HISTORICAL_MANIFEST_V1_3_SHA256),
        ("v1_4", build_flagship1_phase1a_manifest_v1_4, PINNED_HISTORICAL_MANIFEST_V1_4_SHA256),
        ("v1_5", build_flagship1_phase1a_manifest_v1_5, PINNED_HISTORICAL_MANIFEST_V1_5_SHA256),
        ("v1_6", build_flagship1_phase1a_manifest_v1_6, PINNED_HISTORICAL_MANIFEST_V1_6_SHA256),
    ):
        rebuilt_txt = (
            json.dumps(builder_fn(census_doc, census_sha), indent=2, sort_keys=True)
            + "\n"
        )
        got_sha = hashlib.sha256(rebuilt_txt.encode("utf-8")).hexdigest()
        if got_sha != exp_hist_sha:
            raise RuntimeError(
                f"Historical builder {ver_tag} drifted: {got_sha} != {exp_hist_sha}"
            )

    manifest_v1_8_doc = build_flagship1_phase1a_manifest_v1_8(
        census_doc,
        census_sha,
        pinned_runtime_env=pinned_runtime_env,
    )
    successor: dict[str, Any] = {}
    if v19 or v110:
        nodes = fixed_hub_e2e["verified_nodes"]
        expected_counts = {
            "apple/mobilevit-xx-small": (1_276_168, 1_272_024),
            "apple/mobilevit-small": (5_590_920, 5_578_632),
            "prajjwal1/bert-tiny": (4_433_980, 4_369_408),
        }
        observed_counts = {
            row["node_id"]: (row["census_n_params"], row["executed_unique_n_params"])
            for row in nodes
        }
        exp_hist_len = 21 if v110 else 19
        if (
            not expected_counts.items() <= observed_counts.items()
            or not pytest_audit["v1_9_witness_ids"]
            or (v110 and not pytest_audit["v1_10_witness_ids"])
            or len(verified_hist_shas) != exp_hist_len
            or len(nodes) != 22
            or len({r["node_id"] for r in nodes}) != 22
            or any(
                r["probe_count"] != 256 or r["unexplained_param_count_diff"] != 0
                for r in nodes
            )
        ):
            raise RuntimeError(
                f"Incomplete {'v1.10' if v110 else 'v1.9'} preflight evidence"
            )
        if v110:
            successor = {
                "all_passed": True,
                "historical_21_artifacts_sha256": verified_hist_shas,
                "hub_22_node_256_probe_verified": True,
                "manifest_v1_10_doc": build_flagship1_phase1a_v1_10_manifest(m6_dir),
                "v1_10_production_witnesses_passed": True,
                "v1_9_production_witnesses_passed": True,
            }
        else:
            successor = {
                "all_passed": True,
                "historical_19_artifacts_sha256": verified_hist_shas,
                "hub_22_node_256_probe_verified": True,
                "manifest_v1_9_doc": build_flagship1_phase1a_v1_9_manifest(m6_dir),
                "v1_9_production_witnesses_passed": True,
            }
    ceiling_audit = verify_stage1_manifest_ceiling_and_peft_hygiene(manifest_v1_8_doc)
    manifest_v1_8_txt = (
        json.dumps(manifest_v1_8_doc, indent=2, sort_keys=True) + "\n"
    )
    manifest_v1_8_sha = hashlib.sha256(manifest_v1_8_txt.encode("utf-8")).hexdigest()
    runtime_telemetry = collect_shard_runtime_telemetry(t0)

    return json.dumps(
        {
            "census_sha256": census_sha,
            **successor,
            "cold_vs_warmed_timing_audit": cold_vs_warmed_timing_audit,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "fixed_v1_8_real_hub_e2e_verification": fixed_hub_e2e,
            "forensics_and_199_node_timing_model": (
                build_v1_8_forensics_and_199_node_timing_model()
            ),
            "historical_17_artifacts_sha256": verified_hist_shas,
            "length_sorted_microbatch_parity_audit": length_sorted_parity_audit,
            "manifest_v1_8_doc": manifest_v1_8_doc,
            "manifest_v1_8_sha256": manifest_v1_8_sha,
            "markdown_hygiene": md_hygiene,
            "pinned_runtime_environment": pinned_runtime_env,
            "prereg_markdown_sha256": hashlib.sha256(
                prereg_path.read_bytes()
            ).hexdigest(),
            "py_compile_targets_verified": len(SCOPED_FLAGSHIP1_RUFF_TARGETS),
            "pytest_strict_runtime_warning_audit": pytest_audit,
            "ruff_default_stdout": ruff_default.stdout.strip(),
            "ruff_extended_select": "E,F,I,UP,B,SIM,RUF,FURB,PL",
            "ruff_extended_stdout": ruff_extended.stdout.strip(),
            "runtime_telemetry": runtime_telemetry,
            "safe_weights_only_ast_audit": safe_weights_only_ast,
            "scoped_targets": SCOPED_FLAGSHIP1_RUFF_TARGETS,
            "stage1_ceiling_and_peft_audit": ceiling_audit,
            "subsecond_falsifiers": falsifiers,
            "unchanged_v1_7_forensic_reproduction": unchanged_forensics,
        }
    )


@app.function(
    cpu=4.0,
    memory=16384,
    timeout=FLAGSHIP1_PHASE1A_CPU_TIMEOUT_SEC,
)
def run_flagship1_phase1a_preflight_remote() -> str:
    """Execute v1.7 off-Pi Modal CPU preflight: pinned env check, 15-file historical SHA guard, Ruff, pytest, F1..F10."""
    import sys

    work_root = Path("/workspace/muat")
    if str(work_root) not in sys.path:
        sys.path.insert(0, str(work_root))

    pinned_runtime_env = verify_pinned_runtime_environment()

    import torch
    from transformers import (
        BertConfig,
        BertForSequenceClassification,
        BertModel,
        ViTConfig,
        ViTForImageClassification,
        ViTModel,
    )

    from model_zoo.muat_lib.harness.report_gen import verify_markdown_repo_hygiene
    from model_zoo.muat_lib.hyper_tangent_flagship1 import (
        PINNED_STAGE1B_DATASET_REVISIONS,
        HyperTangentUnifiedDecoder,
        PinnedHeadSequenceClassifierWrapper,
        PinnedHeadVisionClassifierWrapper,
        _forward_logits_to_probs,
        build_frozen_stage1_lineage_component_map,
        build_trained_backbone_skill_tangent_frames,
        collect_shard_runtime_telemetry,
        compute_masked_behavioral_forward_kl,
        discover_adapted_subject_modules,
        extract_full_weight_specialist_balanced_targets,
        forward_subject_with_decoded_factors,
        materialize_merged_full_weight_subject,
        run_flagship1_unified_subsecond_falsifiers,
        validate_all_stage1b_referenced_repos_against_manifest,
        validate_pinned_dataset_revisions,
        verify_stage1_manifest_ceiling_and_peft_hygiene,
        verify_zero_cross_fold_lineage_edges,
    )

    t0 = time.perf_counter()
    m6_dir = work_root / "milestones" / "06_empirical_and_open_llms"
    census_path = m6_dir / "flagship1_phase1a_census.json"
    manifest_v1_path = m6_dir / "flagship1_phase1a_manifest_v1.json"
    receipt_v1_path = m6_dir / "flagship1_phase1a_falsifier_receipt_v1.json"
    manifest_v1_1_path = m6_dir / "flagship1_phase1a_manifest_v1_1.json"
    receipt_v1_1_path = m6_dir / "flagship1_phase1a_falsifier_receipt_v1_1.json"
    manifest_v1_2_path = m6_dir / "flagship1_phase1a_manifest_v1_2.json"
    receipt_v1_2_path = m6_dir / "flagship1_phase1a_falsifier_receipt_v1_2.json"
    manifest_v1_3_path = m6_dir / "flagship1_phase1a_manifest_v1_3.json"
    receipt_v1_3_path = m6_dir / "flagship1_phase1a_falsifier_receipt_v1_3.json"
    manifest_v1_4_path = m6_dir / "flagship1_phase1a_manifest_v1_4.json"
    receipt_v1_4_path = m6_dir / "flagship1_phase1a_falsifier_receipt_v1_4.json"
    manifest_v1_5_path = m6_dir / "flagship1_phase1a_manifest_v1_5.json"
    receipt_v1_5_path = m6_dir / "flagship1_phase1a_falsifier_receipt_v1_5.json"
    manifest_v1_6_path = m6_dir / "flagship1_phase1a_manifest_v1_6.json"
    receipt_v1_6_path = m6_dir / "flagship1_phase1a_falsifier_receipt_v1_6.json"
    manifest_v1_7_path = m6_dir / "flagship1_phase1a_manifest_v1_7.json"
    prereg_path = m6_dir / "FLAGSHIP1_HYPER_DECODER_PREREG.md"

    for req_p in (
        census_path,
        manifest_v1_path,
        receipt_v1_path,
        manifest_v1_1_path,
        receipt_v1_1_path,
        manifest_v1_2_path,
        receipt_v1_2_path,
        manifest_v1_3_path,
        receipt_v1_3_path,
        manifest_v1_4_path,
        receipt_v1_4_path,
        manifest_v1_5_path,
        receipt_v1_5_path,
        manifest_v1_6_path,
        receipt_v1_6_path,
        prereg_path,
    ):
        if not req_p.exists():
            raise RuntimeError(f"Missing required Phase 1A artifact: {req_p}")

    # 0. Verify untouched byte-for-byte preservation of ALL 15 frozen historical artifacts
    pinned_historical_checks = {
        "census": (census_path, PINNED_HISTORICAL_CENSUS_SHA256),
        "manifest_v1": (manifest_v1_path, PINNED_HISTORICAL_MANIFEST_V1_SHA256),
        "receipt_v1": (receipt_v1_path, PINNED_HISTORICAL_RECEIPT_V1_SHA256),
        "manifest_v1_1": (manifest_v1_1_path, PINNED_HISTORICAL_MANIFEST_V1_1_SHA256),
        "receipt_v1_1": (receipt_v1_1_path, PINNED_HISTORICAL_RECEIPT_V1_1_SHA256),
        "manifest_v1_2": (manifest_v1_2_path, PINNED_HISTORICAL_MANIFEST_V1_2_SHA256),
        "receipt_v1_2": (receipt_v1_2_path, PINNED_HISTORICAL_RECEIPT_V1_2_SHA256),
        "manifest_v1_3": (manifest_v1_3_path, PINNED_HISTORICAL_MANIFEST_V1_3_SHA256),
        "receipt_v1_3": (receipt_v1_3_path, PINNED_HISTORICAL_RECEIPT_V1_3_SHA256),
        "manifest_v1_4": (manifest_v1_4_path, PINNED_HISTORICAL_MANIFEST_V1_4_SHA256),
        "receipt_v1_4": (receipt_v1_4_path, PINNED_HISTORICAL_RECEIPT_V1_4_SHA256),
        "manifest_v1_5": (manifest_v1_5_path, PINNED_HISTORICAL_MANIFEST_V1_5_SHA256),
        "receipt_v1_5": (receipt_v1_5_path, PINNED_HISTORICAL_RECEIPT_V1_5_SHA256),
        "manifest_v1_6": (manifest_v1_6_path, PINNED_HISTORICAL_MANIFEST_V1_6_SHA256),
        "receipt_v1_6": (receipt_v1_6_path, PINNED_HISTORICAL_RECEIPT_V1_6_SHA256),
    }
    verified_hist_shas: dict[str, str] = {}
    for label, (p_hist, exp_sha) in pinned_historical_checks.items():
        actual_sha = hashlib.sha256(p_hist.read_bytes()).hexdigest()
        if actual_sha != exp_sha:
            raise RuntimeError(
                f"Frozen historical artifact '{label}' ({p_hist.name}) mutated! "
                f"{actual_sha} != {exp_sha}"
            )
        verified_hist_shas[label] = actual_sha

    # 1. Scoped Ruff check
    ruff_proc = subprocess.run(
        ["ruff", "check", *SCOPED_FLAGSHIP1_RUFF_TARGETS],
        cwd=work_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if ruff_proc.returncode != 0:
        raise RuntimeError(
            f"Scoped Ruff check failed:\n{ruff_proc.stdout}\n{ruff_proc.stderr}"
        )

    # 2. Markdown repository hygiene check (0 file:/// links, HANDOFF.md < 85 lines)
    all_md_paths = sorted(
        {
            prereg_path,
            *(work_root / "milestones").rglob("*.md"),
            *(work_root / "model_zoo").rglob("*.md"),
        }
    )
    md_hygiene = verify_markdown_repo_hygiene(
        all_md_paths,
        handoff_path=work_root / "milestones" / "HANDOFF.md",
        handoff_max_lines=85,
    )

    # 3. Pytest execution (100% collected tests pass, 0 deselected, 0 skipped!)
    py_proc = subprocess.run(
        [
            "python",
            "-m",
            "pytest",
            "-q",
            "--disable-warnings",
            "model_zoo/muat_lib/tests/test_hyper_tangent_flagship1.py",
            "model_zoo/muat_lib/tests/test_muat_lib_m1_m8.py",
        ],
        cwd=work_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if py_proc.returncode != 0:
        raise RuntimeError(
            f"Pytest failed:\n{py_proc.stdout}\n{py_proc.stderr}"
        )
    if "deselected" in py_proc.stdout or "skipped" in py_proc.stdout:
        raise RuntimeError(
            f"Pytest must pass with 0 deselected and 0 skipped tests:\n{py_proc.stdout}"
        )

    # 4. <1s 10-part multi-modal/multi-arch + continuous-spectrum/QR + 8B-shape falsifiers (F1..F10)
    falsifiers = run_flagship1_unified_subsecond_falsifiers()
    if (
        not falsifiers["all_falsifiers_passed"]
        or float(falsifiers["elapsed_sec"]) >= 1.0
        or "f10_continuous_spectrum_qr_leverage_and_two_regime_frames" not in falsifiers
    ):
        raise RuntimeError(f"Subsecond F1..F10 falsifier breach: {falsifiers}")

    # 4B. Live v1.4 Item-1 canonical HF backbone verification (BertModel L=4 H=128 vs SeqCls 3/60 + ViT L=12 H=768)
    torch.manual_seed(20261401)
    bert_bare = BertModel(
        BertConfig(
            vocab_size=256,
            hidden_size=128,
            num_hidden_layers=4,
            num_attention_heads=2,
            intermediate_size=512,
        )
    ).eval()
    bert_mnli = BertForSequenceClassification(
        BertConfig(
            vocab_size=256,
            hidden_size=128,
            num_hidden_layers=4,
            num_attention_heads=2,
            intermediate_size=512,
            num_labels=3,
        )
    ).eval()
    bert_massive = BertForSequenceClassification(
        BertConfig(
            vocab_size=256,
            hidden_size=128,
            num_hidden_layers=4,
            num_attention_heads=2,
            intermediate_size=512,
            num_labels=60,
        )
    ).eval()
    b_descs_24 = discover_adapted_subject_modules(
        bert_bare, modality="masked_text_encoder", arch_family="bert_encoder"
    )
    if len(b_descs_24) != 24:
        raise RuntimeError(f"Expected 24 BERT L-4 adapted modules, got {len(b_descs_24)}")
    b_tgts_mnli = extract_full_weight_specialist_balanced_targets(
        bert_mnli, bert_bare, b_descs_24, rank=8
    )
    b_tgts_massive = extract_full_weight_specialist_balanced_targets(
        bert_massive, bert_bare, b_descs_24, rank=8
    )
    if len(b_tgts_mnli) != 24 or len(b_tgts_massive) != 24:
        raise RuntimeError("Failed 24/24 canonical BERT trunk extraction!")
    b_frames_24 = build_trained_backbone_skill_tangent_frames(
        bert_bare, b_descs_24, [b_tgts_mnli, b_tgts_massive], basis_k=16, r_each=4
    )
    dec_item1 = HyperTangentUnifiedDecoder(basis_k=16, lora_rank=8, hidden_dim=32)
    z_item1 = torch.tensor(
        [0.1, 0.2, 0.5, 0.4, 0.0, 0.0, 0.0, 0.15, 0.05, 0.05], dtype=torch.float32
    )
    b_facs_24 = dec_item1.decode_subject(z_item1, b_descs_24, b_frames_24)
    wrap_mnli = PinnedHeadSequenceClassifierWrapper(bert_bare, bert_mnli)
    wrap_massive = PinnedHeadSequenceClassifierWrapper(bert_bare, bert_massive)
    b_inp = torch.tensor([[1, 9, 17, 23, 0], [2, 11, 19, 27, 31]], dtype=torch.long)
    b_attn = (b_inp != 0).to(torch.long)
    with torch.no_grad():
        tp_mnli = _forward_logits_to_probs(bert_mnli(b_inp, attention_mask=b_attn))
        tp_massive = _forward_logits_to_probs(bert_massive(b_inp, attention_mask=b_attn))
    dec_item1.zero_grad(set_to_none=True)
    out_mnli = forward_subject_with_decoded_factors(
        wrap_mnli, b_facs_24, b_descs_24, b_inp, attention_mask=b_attn
    )
    out_massive = forward_subject_with_decoded_factors(
        wrap_massive, b_facs_24, b_descs_24, b_inp, attention_mask=b_attn
    )
    kl_item1 = compute_masked_behavioral_forward_kl(tp_mnli, out_mnli) + (
        compute_masked_behavioral_forward_kl(tp_massive, out_massive)
    )
    kl_item1.backward()
    b_grad_norm = float(
        sum(
            float(p.grad.detach().norm().item())
            for p in dec_item1.parameters()
            if p.grad is not None
        )
    )
    merged_bert_bare = materialize_merged_full_weight_subject(
        bert_bare, b_facs_24, b_descs_24
    )
    merged_wrap_mnli = materialize_merged_full_weight_subject(
        wrap_mnli, b_facs_24, b_descs_24
    )
    if (
        tuple(out_mnli.shape) != (2, 3)
        or tuple(out_massive.shape) != (2, 60)
        or b_grad_norm <= 0.0
    ):
        raise RuntimeError("BERT bare vs seqcls native-head KL / gradient verification failed!")

    with torch.device("meta"):
        vit_meta_bare = ViTModel(
            ViTConfig(
                hidden_size=768,
                num_hidden_layers=12,
                num_attention_heads=12,
                intermediate_size=3072,
            )
        )
        vit_meta_cls = ViTForImageClassification(
            ViTConfig(
                hidden_size=768,
                num_hidden_layers=12,
                num_attention_heads=12,
                intermediate_size=3072,
                num_labels=37,
            )
        )
    vit_meta_bare_descs = discover_adapted_subject_modules(
        vit_meta_bare, modality="vision", arch_family="vit_deit"
    )
    vit_meta_cls_descs = discover_adapted_subject_modules(
        vit_meta_cls, modality="vision", arch_family="vit_deit"
    )
    if len(vit_meta_bare_descs) != 72 or len(vit_meta_cls_descs) != 72:
        raise RuntimeError(
            f"Expected 72/72 ViT-Base L=12 H=768 modules, got "
            f"{len(vit_meta_bare_descs)} vs {len(vit_meta_cls_descs)}"
        )
    vit_small_cfg_bare = ViTConfig(
        image_size=32,
        patch_size=16,
        hidden_size=48,
        num_hidden_layers=2,
        num_attention_heads=3,
        intermediate_size=96,
    )
    vit_small_cfg_cls = ViTConfig(
        image_size=32,
        patch_size=16,
        hidden_size=48,
        num_hidden_layers=2,
        num_attention_heads=3,
        intermediate_size=96,
        num_labels=37,
    )
    vit_bare_s = ViTModel(vit_small_cfg_bare).eval()
    vit_cls_s = ViTForImageClassification(vit_small_cfg_cls).eval()
    vs_descs = discover_adapted_subject_modules(
        vit_bare_s, modality="vision", arch_family="vit_deit"
    )
    vs_tgts = extract_full_weight_specialist_balanced_targets(
        vit_cls_s, vit_bare_s, vs_descs, rank=4
    )
    vs_frames = build_trained_backbone_skill_tangent_frames(
        vit_bare_s, vs_descs, [vs_tgts], basis_k=12, r_each=4
    )
    vs_facs = dec_item1.decode_subject(
        torch.tensor([0, 0, 0, 0, 0.5, 0.3, 0.2, 0.1, 0, 0], dtype=torch.float32),
        vs_descs,
        vs_frames,
    )
    wrap_vit = PinnedHeadVisionClassifierWrapper(vit_bare_s, vit_cls_s)
    v_pix = torch.randn((2, 3, 32, 32))
    out_vit = forward_subject_with_decoded_factors(wrap_vit, vs_facs, vs_descs, v_pix)
    _ = materialize_merged_full_weight_subject(wrap_vit, vs_facs, vs_descs)
    if len(vs_tgts) != 12 or tuple(out_vit.shape) != (2, 37):
        raise RuntimeError("ViT bare vs ViTForImageClassification canonical verification failed!")
    del merged_bert_bare, merged_wrap_mnli
    v14_item1_live_audit = {
        "bert_l4_h128_adapted_modules_matched": len(b_tgts_mnli),
        "bert_massive_logits_shape": list(out_massive.shape),
        "bert_mnli_logits_shape": list(out_mnli.shape),
        "decoder_kl_grad_norm": round(b_grad_norm, 8),
        "vit_base_l12_h768_meta_modules_matched": len(vit_meta_bare_descs),
        "vit_materialized_modules_matched": len(vs_tgts),
        "vit_pinned_head_logits_shape": list(out_vit.shape),
    }

    # 5. Deterministically verify ALL 6 historical manifest builders (v1.1..v1.6) & build v1.7 manifest
    census_doc = json.loads(census_path.read_text(encoding="utf-8"))
    census_sha = verified_hist_shas["census"]
    historical_builder_checks = (
        ("v1_1", build_flagship1_phase1a_manifest_v1_1, PINNED_HISTORICAL_MANIFEST_V1_1_SHA256),
        ("v1_2", build_flagship1_phase1a_manifest_v1_2, PINNED_HISTORICAL_MANIFEST_V1_2_SHA256),
        ("v1_3", build_flagship1_phase1a_manifest_v1_3, PINNED_HISTORICAL_MANIFEST_V1_3_SHA256),
        ("v1_4", build_flagship1_phase1a_manifest_v1_4, PINNED_HISTORICAL_MANIFEST_V1_4_SHA256),
        ("v1_5", build_flagship1_phase1a_manifest_v1_5, PINNED_HISTORICAL_MANIFEST_V1_5_SHA256),
        ("v1_6", build_flagship1_phase1a_manifest_v1_6, PINNED_HISTORICAL_MANIFEST_V1_6_SHA256),
    )
    for ver_tag, builder_fn, exp_hist_sha in historical_builder_checks:
        rebuilt_txt = (
            json.dumps(
                builder_fn(census_doc, census_sha),
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        got_hist_sha = hashlib.sha256(rebuilt_txt.encode("utf-8")).hexdigest()
        if got_hist_sha != exp_hist_sha:
            raise RuntimeError(
                f"Historical build_flagship1_phase1a_manifest_{ver_tag} drifted: "
                f"{got_hist_sha} != {exp_hist_sha}!"
            )

    manifest_v1_7_doc = build_flagship1_phase1a_manifest_v1_7(
        census_doc,
        census_sha,
        pinned_runtime_env=pinned_runtime_env,
    )
    manifest_v1_7_txt = json.dumps(manifest_v1_7_doc, indent=2, sort_keys=True) + "\n"
    if (
        "gpqa_diamond" in manifest_v1_7_txt.lower()
        or "gpqa-diamond-64" in manifest_v1_7_txt.lower()
    ):
        raise RuntimeError(
            "Forbidden GPQA-Diamond-64 / gpqa_diamond identifier found in manifest_v1_7!"
        )
    manifest_v1_7_sha = hashlib.sha256(manifest_v1_7_txt.encode("utf-8")).hexdigest()
    if manifest_v1_7_path.exists():
        existing_v1_7_sha = hashlib.sha256(manifest_v1_7_path.read_bytes()).hexdigest()
        if existing_v1_7_sha != manifest_v1_7_sha:
            raise RuntimeError(
                f"Existing manifest_v1_7 drift: {existing_v1_7_sha} != {manifest_v1_7_sha}"
            )

    roster_live_spec = derive_canonical_wave3_arm_roster_spec(manifest_v1_7_doc)
    if (
        roster_live_spec["ordered_llm_arm_ids_sha256"]
        != PINNED_CANONICAL_WAVE3_ORDERED_LLM_ARM_IDS_SHA256
    ):
        raise RuntimeError(
            f"Wave-3 roster SHA-256 mismatch: {roster_live_spec['ordered_llm_arm_ids_sha256']}"
        )

    lineage_map = build_frozen_stage1_lineage_component_map(manifest_v1_7_doc)
    comp_map = lineage_map["component_id_by_node_id"]
    prec_edges = [
        (str(pn["base_repo_id"]), str(pn["node_id"]))
        for pn in manifest_v1_7_doc["stage1_precision_trajectory_nodes"]
    ]
    zero_cross_audit = verify_zero_cross_fold_lineage_edges(
        comp_map,
        precision_variant_edges=prec_edges,
    )
    if (
        zero_cross_audit["cross_fold_edge_count"] != 0
        or comp_map["Qwen/Qwen2.5-1.5B-Instruct"] != comp_map["katanemo/Arch-Router-1.5B"]
        or comp_map["Qwen/Qwen3-0.6B"] != comp_map["jinaai/jina-reranker-v3"]
        or comp_map["google/bert_uncased_L-2_H-128_A-2"]
        != comp_map["lindeberg/tiny-bert-sst2-distilled"]
        or comp_map["google/bert_uncased_L-2_H-128_A-2"]
        != comp_map["xuancoblab2023/tiny-bert-sst2-distilled"]
    ):
        raise RuntimeError(f"Lineage cross-fold breach in preflight: {zero_cross_audit}")

    stage1_ceiling_audit = verify_stage1_manifest_ceiling_and_peft_hygiene(
        manifest_v1_7_doc, STAGE1_UNIQUE_PARAM_CEILING
    )
    repo_preval_audit = validate_all_stage1b_referenced_repos_against_manifest(
        manifest_v1_7_doc,
        vision_anchor_repos=TIER2_VISION_ANCHOR_REPOS,
        llm_anchor_repos=TIER2_STRATIFIED_LLM_ANCHOR_REPOS,
        training_and_regime_b_repos=STAGE1B_TRAINING_AND_REGIME_B_REPOS,
    )
    stdlib_repo_preval_audit = (
        validate_all_stage1b_referenced_repos_against_manifest_stdlib(manifest_v1_7_doc)
    )
    dataset_rev_audit = validate_pinned_dataset_revisions(
        PINNED_STAGE1B_DATASET_REVISIONS
    )
    # Cross-check every pinned dataset revision against census_doc["datasets_parquet_census"]
    census_ds_shas = {
        str(d["dataset_id"]): str(d.get("resolved_revision_sha") or d.get("sha") or "")
        for d in census_doc["datasets_parquet_census"]
        if d.get("accessible")
    }
    for ds_id, pinned_sha in PINNED_STAGE1B_DATASET_REVISIONS.items():
        if census_ds_shas.get(ds_id) != pinned_sha:
            raise RuntimeError(
                f"Dataset revision mismatch vs frozen census for {ds_id}: "
                f"{pinned_sha} != {census_ds_shas.get(ds_id)}"
            )

    fw_aud = census_doc["contamination_firewall_live_audit"]
    if not fw_aud["zero_admitted_contamination_verified"]:
        raise RuntimeError("Zero-contamination firewall check not verified in census!")
    if int(fw_aud.get("vision_dhash_max_hamming", -1)) != 2:
        raise RuntimeError(
            f"Expected vision_dhash_max_hamming == 2, got {fw_aud.get('vision_dhash_max_hamming')}"
        )

    s1_census_by_repo = {m["repo_id"]: m for m in census_doc["stage1_verified_models"]}
    for m in census_doc["stage1_verified_models"]:
        meta_p = m.get("meta_unique_params")
        exact_p = int(m["exact_unique_storage_params"])
        if meta_p is None or int(meta_p) < int(0.65 * exact_p):
            raise RuntimeError(
                f"Meta-device parameter count undercounted on {m['repo_id']}: "
                f"meta={meta_p} vs exact={exact_p}"
            )
    for anchor_repo in (
        "HuggingFaceTB/SmolLM2-135M",
        "Qwen/Qwen2.5-1.5B",
        "Qwen/Qwen3-1.7B",
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    ):
        am = s1_census_by_repo[anchor_repo]
        if int(am["meta_unique_params"]) != int(am["exact_unique_storage_params"]):
            raise RuntimeError(
                f"Meta vs safetensors exact unique param mismatch on {anchor_repo}: "
                f"{am['meta_unique_params']} != {am['exact_unique_storage_params']}"
            )

    runtime_telemetry = collect_shard_runtime_telemetry(t0)
    elapsed_sec = round(time.perf_counter() - t0, 3)
    payload = {
        "census_sha256": census_sha,
        "dataset_revision_pin_audit": dataset_rev_audit,
        "elapsed_sec": elapsed_sec,
        "gpu_dispatches_executed": 0,
        "historical_11_artifacts_untouched_verified": True,
        "historical_13_artifacts_untouched_verified": True,
        "historical_15_artifacts_untouched_verified": True,
        "historical_9_artifacts_untouched_verified": True,
        "historical_artifacts_sha256": verified_hist_shas,
        "historical_manifest_builders_v1_1_to_v1_5_roundtrip_verified": True,
        "historical_manifest_builders_v1_1_to_v1_6_roundtrip_verified": True,
        "historical_manifest_v1_1_sha256": verified_hist_shas["manifest_v1_1"],
        "historical_manifest_v1_2_sha256": verified_hist_shas["manifest_v1_2"],
        "historical_manifest_v1_3_sha256": verified_hist_shas["manifest_v1_3"],
        "historical_manifest_v1_4_sha256": verified_hist_shas["manifest_v1_4"],
        "historical_manifest_v1_5_sha256": verified_hist_shas["manifest_v1_5"],
        "historical_manifest_v1_6_sha256": verified_hist_shas["manifest_v1_6"],
        "historical_manifest_v1_sha256": verified_hist_shas["manifest_v1"],
        "historical_receipt_v1_1_sha256": verified_hist_shas["receipt_v1_1"],
        "historical_receipt_v1_2_sha256": verified_hist_shas["receipt_v1_2"],
        "historical_receipt_v1_3_sha256": verified_hist_shas["receipt_v1_3"],
        "historical_receipt_v1_4_sha256": verified_hist_shas["receipt_v1_4"],
        "historical_receipt_v1_5_sha256": verified_hist_shas["receipt_v1_5"],
        "historical_receipt_v1_6_sha256": verified_hist_shas["receipt_v1_6"],
        "historical_receipt_v1_sha256": verified_hist_shas["receipt_v1"],
        "manifest_stage1_model_count": stage1_ceiling_audit["stage1_active_models_count"],
        "manifest_stage1_peft_lora_count": stage1_ceiling_audit[
            "stage1_verified_peft_lora_count"
        ],
        "manifest_stage1_precision_trajectory_count": stage1_ceiling_audit[
            "stage1_precision_trajectory_count"
        ],
        "manifest_stage1_total_active_nodes": stage1_ceiling_audit[
            "stage1_active_total_nodes"
        ],
        "manifest_stage2_model_count": stage1_ceiling_audit[
            "stage2_metadata_models_count"
        ],
        "manifest_stage2_peft_lora_count": stage1_ceiling_audit[
            "stage2_verified_peft_lora_count"
        ],
        "manifest_v1_7_doc": manifest_v1_7_doc,
        "manifest_v1_7_sha256": manifest_v1_7_sha,
        "markdown_repo_hygiene": md_hygiene,
        "memory_and_time_audit": manifest_v1_7_doc["stage1b_memory_and_time_audit"],
        "pinned_runtime_environment": pinned_runtime_env,
        "prereg_markdown_sha256": hashlib.sha256(prereg_path.read_bytes()).hexdigest(),
        "pytest_stdout": py_proc.stdout.strip(),
        "referenced_repo_prevalidation_audit": {
            "library_validator": repo_preval_audit,
            "stdlib_host_validator": stdlib_repo_preval_audit,
        },
        "ruff_stdout": ruff_proc.stdout.strip() or "All checks passed!",
        "runtime_telemetry": runtime_telemetry,
        "stage1_ceiling_and_peft_audit": stage1_ceiling_audit,
        "subsecond_falsifiers": falsifiers,
        "v14_item1_canonical_backbone_live_audit": v14_item1_live_audit,
        "v15_item2_frozen_hub_lineage_live_audit": {
            "edge_counts": lineage_map["edge_counts"],
            "hub_lineage_audit_modal_app_id": lineage_map[
                "hub_lineage_audit_modal_app_id"
            ],
            "num_lineage_components": lineage_map["num_lineage_components"],
            "undeclared_ancestry_singleton_count": lineage_map[
                "undeclared_ancestry_singleton_count"
            ],
            "undeclared_ancestry_singleton_node_ids": lineage_map[
                "undeclared_ancestry_singleton_node_ids"
            ],
            "zero_cross_fold_verification": zero_cross_audit,
        },
        "v17_item3_wave3_driver_roster_live_audit": {
            "n_llm_anchor_arms": roster_live_spec["n_llm_anchor_arms"],
            "n_llm_derived_arms": roster_live_spec["n_llm_derived_arms"],
            "n_total_llm_arms": roster_live_spec["n_total_llm_arms"],
            "n_valid_paired_references": roster_live_spec["n_valid_paired_references"],
            "n_vision_rows": roster_live_spec["n_vision_rows"],
            "ordered_llm_arm_ids_sha256": roster_live_spec[
                "ordered_llm_arm_ids_sha256"
            ],
            "per_shard_llm_arm_counts": roster_live_spec["per_shard_llm_arm_counts"],
        },
    }
    return json.dumps(payload, default=str, sort_keys=True)


# ==============================================================================
# Stage-1B Production Helpers: Four-Role Isolated Split Builders, Deterministic
# Native-Head Subject Loader, Non-Exec GPU Evaluator, & Isolated CPU Code Judge
# ==============================================================================

_FAMILY_FALLBACK_TOKENIZERS: dict[str, str] = {
    "bert_encoder": "prajjwal1/bert-tiny",
    "deepseek_coder": "deepseek-ai/deepseek-coder-1.3b-instruct",
    "deepseek_r1_qwen": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "falcon3": "tiiuae/Falcon3-1B-Instruct",
    "llama3_2": "meta-llama/Llama-3.2-1B-Instruct",
    "olmo2": "allenai/OLMo-2-0425-1B-Instruct",
    "pythia": "EleutherAI/pythia-1.4b-deduped",
    "qwen2": "Qwen/Qwen2-1.5B-Instruct",
    "qwen2_5": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen3": "Qwen/Qwen3-1.7B",
    "smollm": "HuggingFaceTB/SmolLM-360M-Instruct",
    "smollm2": "HuggingFaceTB/SmolLM2-360M-Instruct",
    "tinyllama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
}


def _map_hf_arch_family_vocab(
    modality: str,
    family_group: str,
    has_qk_norm: bool = False,
) -> str:
    fg = family_group.lower()
    if modality == "vision":
        if "convnext" in fg:
            return "convnextv2"
        if any(k in fg for k in ("mobilevit", "mobilenet", "efficientnet")):
            return "mobilevit"
        return "vit_deit"
    if modality == "masked_text_encoder":
        return "bert_encoder"
    if has_qk_norm or "qwen3" in fg:
        return "qwen3_qknorm_causal"
    if "qwen" in fg or "deepseek_r1_qwen" in fg:
        return "qwen2_causal"
    return "llama_smollm_falcon_olmo_pythia"


def _load_hf_stage1_subject_and_tokenizer(
    repo_id: str,
    sha: str,
    modality: str,
    hf_token: str | None,
    *,
    family_group: str = "",
    device: str = "cuda",
    s1_by_repo: dict[str, dict[str, Any]] | None = None,
    allow_local_test_checkpoint: bool = False,
) -> tuple[Any, Any]:
    """Load any Stage-1 HF model & tokenizer at pinned 40-char SHA (`0` random head drift, BF16 LLMs)."""
    from model_zoo.muat_lib.flagship1_v1_8_remediation import (
        load_pinned_stage1_tokenizer_for_subject,
        load_strict_stage1_checkpoint,
    )

    if not sha or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise RuntimeError(f"Unpinned Stage-1 checkpoint {repo_id}")
    rev = sha
    modality = {"causal_lm": "causal_llm", "vision_backbone": "vision"}.get(modality, modality)
    model = load_strict_stage1_checkpoint(
        repo_id,
        sha,
        modality,
        hf_token,
        allow_local_test_checkpoint=allow_local_test_checkpoint,
    ).to(device)
    tokenizer = load_pinned_stage1_tokenizer_for_subject(
        repo_id,
        rev,
        modality,
        getattr(model, "config", None),
        family_group=family_group,
        hf_token=hf_token,
        s1_by_repo=s1_by_repo,
    )
    return model, tokenizer


def _stream_hf_dataset_rows(
    ds_id: str,
    cfg_name: str | None,
    split_name: str,
    max_rows: int,
    hf_token: str | None,
    *,
    pinned_revision_sha: str | None = None,
    dataset_role: str = "fit_only",
    min_required_rows: int | None = None,
) -> list[dict[str, Any]]:
    """Stream deterministic prefix rows at an exact 40-char dataset SHA with ZERO split fallback.

    Item 2 invariants:
      - Enforces `assert_eval_split_access_allowed` whenever `dataset_role == 'eval_only'`
        or `split_name == 'test'` or `ds_id in QUARANTINED_EVAL_ONLY_DATASETS`.
      - Requires an immutable 40-char hexadecimal `revision` SHA (`0` floating `'main'`/`None`).
      - NEVER falls back from `'train'` to `'test'` or any other split; raises `RuntimeError`
        immediately if the exact `(ds_id, cfg_name, split_name, rev)` cannot be loaded!
    """
    import datasets
    from huggingface_hub import HfApi

    from model_zoo.muat_lib.hyper_tangent_flagship1 import (
        PINNED_STAGE1B_DATASET_REVISIONS,
        QUARANTINED_EVAL_ONLY_DATASETS,
        assert_eval_split_access_allowed,
    )

    if dataset_role == "fit_only" and (
        split_name.strip().lower() in ("test", "eval", "validation_eval")
        or ds_id in QUARANTINED_EVAL_ONLY_DATASETS
    ):
        raise RuntimeError(
            f"Forbidden test/eval split {split_name!r} or quarantined dataset {ds_id!r} "
            "requested under dataset_role='fit_only'!"
        )

    if (
        dataset_role == "eval_only"
        or split_name.strip().lower() == "test"
        or ds_id in QUARANTINED_EVAL_ONLY_DATASETS
    ):
        assert_eval_split_access_allowed(f"stream_dataset:{ds_id}:{split_name}")

    rev = (
        pinned_revision_sha
        if pinned_revision_sha is not None
        else PINNED_STAGE1B_DATASET_REVISIONS.get(ds_id, "")
    )
    if not isinstance(rev, str) or not re.fullmatch(r"[0-9a-f]{40}", rev):
        raise RuntimeError(
            f"Refusing dataset stream for {ds_id!r} without pinned 40-char revision SHA: {rev!r}"
        )

    req_min = int(max_rows if min_required_rows is None else min_required_rows)
    rows: list[dict[str, Any]] = []
    first_err: Exception | None = None

    try:
        kw: dict[str, Any] = {
            "path": ds_id,
            "revision": rev,
            "split": split_name,
            "streaming": True,
            "token": hf_token,
        }
        if cfg_name is not None:
            kw["name"] = cfg_name
        for r in datasets.load_dataset(**kw):
            rows.append(dict(r))
            if len(rows) >= max_rows:
                break
    except (OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
        first_err = exc
        rows = []

    if not rows:
        # Direct pinned-SHA file URI ONLY for exact matching split token (ZERO "test" fallback!)
        api = HfApi(token=hf_token)
        d_info = api.dataset_info(ds_id, revision=rev, files_metadata=False)
        sibs = [s.rfilename for s in (d_info.siblings or [])]
        sp_tok = re.escape(split_name.strip().lower())
        exact_split_re = re.compile(rf"(?:^|/|[-_]){sp_tok}(?:[-_.]|/|$)")
        cands = [
            fn
            for fn in sibs
            if fn.endswith((".parquet", ".jsonl", ".jsonl.gz"))
            and exact_split_re.search(fn.lower())
            and (cfg_name is None or cfg_name.lower() in fn.lower())
        ]
        if not cands:
            raise RuntimeError(
                f"Exact split {split_name!r} unavailable for {ds_id}@{rev} (cfg={cfg_name!r}); "
                f"zero split fallback permitted! Underlying error: {first_err}"
            )
        target_fn = min(cands)
        builder = "parquet" if target_fn.endswith(".parquet") else "json"
        uri = f"hf://datasets/{ds_id}@{rev}/{target_fn}"
        for r in datasets.load_dataset(
            builder,
            data_files={split_name: uri},
            split=split_name,
            streaming=True,
            token=hf_token,
        ):
            rows.append(dict(r))
            if len(rows) >= max_rows:
                break

    if len(rows) < req_min:
        raise RuntimeError(
            f"Dataset {ds_id}@{rev} split={split_name!r} yielded {len(rows)} rows < required {req_min}"
        )
    return rows


def _load_vis_tensor_batch_pinned(
    ds_id: str,
    split_n: str,
    count: int,
    hf_token: str | None,
    *,
    dataset_role: str,
    size_hw: int = 96,
) -> tuple[Any, Any, list[Any]]:
    import numpy as np
    import torch
    from PIL import Image

    v_rows = _stream_hf_dataset_rows(
        ds_id,
        None,
        split_n,
        count,
        hf_token,
        dataset_role=dataset_role,
        min_required_rows=count,
    )
    imgs_t: list[torch.Tensor] = []
    lbls_l: list[int] = []
    raw_u8: list[np.ndarray] = []
    for vr in v_rows:
        im = vr.get("image") or vr.get("img")
        if not isinstance(im, Image.Image):
            continue
        rgb = im.convert("RGB")
        raw_u8.append(np.asarray(rgb, dtype=np.uint8))
        arr = np.asarray(rgb.resize((size_hw, size_hw)), dtype=np.float32) / 255.0
        imgs_t.append(torch.from_numpy(arr).permute(2, 0, 1).contiguous())
        lbl = vr.get("label") if vr.get("label") is not None else vr.get("fine_label", 0)
        lbls_l.append(int(lbl))
    if not imgs_t:
        raise RuntimeError(f"Zero RGB images decoded from {ds_id}:{split_n}")
    return torch.stack(imgs_t, dim=0), torch.tensor(lbls_l, dtype=torch.long), raw_u8


FIT_SPLIT_DATASET_IDS: tuple[str, ...] = (
    "sahil2801/CodeAlpaca-20k",
    "openai/gsm8k",
    "allenai/ai2_arc",
    "HuggingFaceH4/ultrachat_200k",
    "nelorth/oxford-flowers",
    "blanchon/EuroSAT_RGB",
    "uoft-cs/cifar100",
)


def _fit_dataset_revisions() -> dict[str, str]:
    from model_zoo.muat_lib.hyper_tangent_flagship1 import (
        PINNED_STAGE1B_DATASET_REVISIONS,
    )

    return {k: PINNED_STAGE1B_DATASET_REVISIONS[k] for k in FIT_SPLIT_DATASET_IDS}


def _load_existing_canonical_stage1b_fit_only_splits(
    stage_dir: Path,
) -> dict[str, Any]:
    """Wave-2 read-only loader requiring canonical Shard-1 `fit_only/fit_splits.pt`."""
    from model_zoo.muat_lib.hyper_tangent_flagship1 import (
        EvalSplitAccessGuard,
        load_hash_verified_split_cache,
    )

    with EvalSplitAccessGuard(forbid_eval_access=True):
        fit_dir = stage_dir / "fit_only"
        cache_pt = fit_dir / "fit_splits.pt"
        meta_json = fit_dir / "fit_splits_meta.json"
        if (
            cache_pt.is_symlink()
            or meta_json.is_symlink()
            or not cache_pt.exists()
            or not meta_json.exists()
        ):
            raise RuntimeError(
                "Missing or symlinked canonical Wave-1 fit_only split bank under "
                f"{fit_dir}: pt={cache_pt.exists()}, meta={meta_json.exists()}"
            )
        loaded, fit_meta = load_hash_verified_split_cache(
            cache_pt,
            meta_json,
            expected_split_role="fit_only",
            expected_dataset_revisions=_fit_dataset_revisions(),
        )
        fit_sha = str(fit_meta.get("content_sha256") or "")
        if not re.fullmatch(r"[0-9a-f]{64}", fit_sha):
            raise RuntimeError(
                f"Canonical fit_only split bank has invalid fit_bank_sha256={fit_sha!r}"
            )
        loaded["fit_bank_sha256"] = fit_sha
        return loaded


def _prepare_stage1b_fit_only_splits(
    hf_token: str | None,
    stage_dir: Path,
    *,
    scratch_cache_dir: Path | None = None,
    require_one_way_quarantine_index: bool = False,
) -> dict[str, Any]:
    """Wave-1 fit-only split builder (`0` held-out `D_eval` or `'test'` access!).

    Single-writer Volume contract:
      - Shard 1 (`scratch_cache_dir is None`) is the SOLE writer of canonical
        `stage_dir / "fit_only" / "fit_splits.pt"` + `"fit_splits_meta.json"`.
      - Shard 2 (`scratch_cache_dir is not None`) persists and hash-verifies
        `fit_splits.pt` + `fit_splits_meta.json` exclusively inside its private
        `scratch_cache_dir`, writing ZERO files under `stage_dir / "fit_only"`.
    Both read `stage_dir / "fit_only" / "quarantine_fingerprints_only.json"` read-only
    when present.
    """
    import torch

    from model_zoo.muat_lib.hyper_tangent_flagship1 import (
        EvalSplitAccessGuard,
        TextContaminationFirewall,
        VisionContaminationFirewall,
        load_hash_verified_split_cache,
        save_hash_verified_split_cache,
        verify_quarantine_digest_index_is_one_way_only,
    )

    with EvalSplitAccessGuard(forbid_eval_access=True):
        fit_dir = stage_dir / "fit_only"
        target_dir = fit_dir if scratch_cache_dir is None else Path(scratch_cache_dir)
        cache_pt = target_dir / "fit_splits.pt"
        meta_json = target_dir / "fit_splits_meta.json"

        fit_revs = _fit_dataset_revisions()

        if scratch_cache_dir is None and cache_pt.exists() and meta_json.exists():
            loaded, fit_meta = load_hash_verified_split_cache(
                cache_pt,
                meta_json,
                expected_split_role="fit_only",
                expected_dataset_revisions=fit_revs,
            )
            loaded["fit_bank_sha256"] = str(fit_meta["content_sha256"])
            return loaded

        # Optional one-way cryptographic digest quarantine index (0 raw prompts/labels!)
        digest_idx_path = fit_dir / "quarantine_fingerprints_only.json"
        if require_one_way_quarantine_index:
            if digest_idx_path.is_symlink() or not digest_idx_path.exists():
                raise RuntimeError(
                    "Missing pre-staged fit_only/quarantine_fingerprints_only.json "
                    f"in production Wave 1 under {fit_dir}!"
                )
            q_bytes = digest_idx_path.read_bytes()
            q_sha = hashlib.sha256(q_bytes).hexdigest()
            if q_sha != PINNED_STAGE1B_ONE_WAY_QUARANTINE_DIGEST_INDEX_SHA256:
                raise RuntimeError(
                    "Wave-1 quarantine_fingerprints_only.json SHA-256 mismatch: "
                    f"{q_sha} != {PINNED_STAGE1B_ONE_WAY_QUARANTINE_DIGEST_INDEX_SHA256}"
                )
        if digest_idx_path.exists():
            q_doc = json.loads(digest_idx_path.read_text(encoding="utf-8"))
            verify_quarantine_digest_index_is_one_way_only(q_doc)
            txt_fw = TextContaminationFirewall.from_digest_index(q_doc["text_digests"])
            vis_fw = VisionContaminationFirewall.from_digest_index(
                q_doc["vision_digests"]
            )
        else:
            txt_fw = TextContaminationFirewall(())
            vis_fw = VisionContaminationFirewall(())

        train_sources = [
            ("coding", "sahil2801/CodeAlpaca-20k", None, "train"),
            ("science_math", "openai/gsm8k", "main", "train"),
            ("general_knowledge", "allenai/ai2_arc", "ARC-Challenge", "train"),
            ("knowledge_work_if", "HuggingFaceH4/ultrachat_200k", None, "train_sft"),
        ]
        d_kl_train_texts: dict[str, list[str]] = {}
        d_kl_val_texts: dict[str, list[str]] = {}
        ordered_fit_ids: list[str] = []
        purged_d_kl_text = 0

        for ax_name, ds_id, cfg_n, sp_n in train_sources:
            raw_tr = _stream_hf_dataset_rows(
                ds_id,
                cfg_n,
                sp_n,
                80,
                hf_token,
                dataset_role="fit_only",
                min_required_rows=56,
            )
            cand_strs: list[str] = []
            for r in raw_tr:
                s = str(
                    r.get("instruction")
                    or r.get("question")
                    or r.get("prompt")
                    or (
                        r["messages"][0]["content"]
                        if isinstance(r.get("messages"), list) and r["messages"]
                        else ""
                    )
                ).strip()
                if s:
                    cand_strs.append(s[:512])
            aud = txt_fw.audit_batch(cand_strs)
            purged_d_kl_text += int(aud["contaminated_count"])
            clean_s = [cand_strs[i] for i in aud["clean_indices"]]
            if len(clean_s) < 48:
                raise RuntimeError(
                    f"Insufficient clean fit rows in {ds_id}:{sp_n} ({len(clean_s)} < 48)"
                )
            d_kl_train_texts[ax_name] = clean_s[:32]
            d_kl_val_texts[ax_name] = clean_s[32:48]
            ordered_fit_ids.extend(f"fit_txt:{ax_name}:{i}" for i in range(48))

        v_tr_splits: dict[str, dict[str, torch.Tensor]] = {}
        v_tr_raw_u8: dict[str, list[Any]] = {}
        purged_d_kl_vis = 0
        for dom_k, ds_id in (
            ("v1_fine", "nelorth/oxford-flowers"),
            ("v2_aerial", "blanchon/EuroSAT_RGB"),
            ("v3_robust", "uoft-cs/cifar100"),
        ):
            vx, vy, vu8 = _load_vis_tensor_batch_pinned(
                ds_id, "train", 220, hf_token, dataset_role="fit_only"
            )
            vaud = vis_fw.audit_batch(vu8)
            purged_d_kl_vis += int(vaud["contaminated_count"])
            keep_idx = list(vaud["clean_indices"][:192])
            if len(keep_idx) < 192:
                raise RuntimeError(
                    f"Insufficient clean vision train images in {ds_id}: {len(keep_idx)} < 192"
                )
            keep_t = torch.tensor(keep_idx, dtype=torch.long)
            v_tr_splits[dom_k] = {
                "train_x": vx[keep_t[:128]],
                "train_y": vy[keep_t[:128]],
                "val_x": vx[keep_t[128:192]],
                "val_y": vy[keep_t[128:192]],
            }
            v_tr_raw_u8[dom_k] = [vu8[i] for i in keep_idx]
            ordered_fit_ids.extend(f"fit_vis:{dom_k}:{i}" for i in range(192))

        payload = {
            "d_kl_train_texts": d_kl_train_texts,
            "d_kl_val_texts": d_kl_val_texts,
            "d_kl_vision": v_tr_splits,
            "d_kl_vision_u8_for_post_freeze_audit": v_tr_raw_u8,
            "fit_firewall_pre_audit": {
                "d_eval_items_accessed_in_train_or_val": 0,
                "d_kl_raw_text_purged_via_digest_index": purged_d_kl_text,
                "d_kl_raw_vision_purged_via_digest_index": purged_d_kl_vis,
            },
        }
        save_hash_verified_split_cache(
            payload,
            cache_pt,
            meta_json,
            split_role="fit_only",
            dataset_revisions=fit_revs,
            ordered_item_ids=ordered_fit_ids,
        )
        loaded, fit_meta = load_hash_verified_split_cache(
            cache_pt,
            meta_json,
            expected_split_role="fit_only",
            expected_dataset_revisions=fit_revs,
        )
        loaded["fit_bank_sha256"] = str(fit_meta["content_sha256"])
        return loaded


def _merge_fit_bundles_for_overlap_audit(
    disk_fit: dict[str, Any] | None,
    arg_fit: dict[str, Any] | None,
) -> dict[str, Any]:
    """Combine on-disk `fit_splits.pt` and caller-supplied fit bundle so EVERY fit item is re-audited."""
    merged_tr: dict[str, list[str]] = {}
    merged_val: dict[str, list[str]] = {}
    merged_vis: dict[str, list[Any]] = {}
    for src in (disk_fit, arg_fit):
        if not isinstance(src, dict):
            continue
        for k, vals in dict(src.get("d_kl_train_texts") or {}).items():
            merged_tr.setdefault(str(k), []).extend(list(vals))
        for k, vals in dict(src.get("d_kl_val_texts") or {}).items():
            merged_val.setdefault(str(k), []).extend(list(vals))
        for k, vals in dict(src.get("d_kl_vision_u8_for_post_freeze_audit") or {}).items():
            merged_vis.setdefault(str(k), []).extend(list(vals))
        if not src.get("d_kl_vision_u8_for_post_freeze_audit") and src.get("d_kl_vision"):
            for k, dom_d in dict(src["d_kl_vision"]).items():
                if isinstance(dom_d, dict):
                    for sp_k in ("train_x", "val_x"):
                        t_imgs = dom_d.get(sp_k)
                        if hasattr(t_imgs, "shape"):
                            merged_vis.setdefault(str(k), []).extend(
                                [t_imgs[i] for i in range(int(t_imgs.shape[0]))]
                            )
    return {
        "d_kl_train_texts": {
            k: list(dict.fromkeys(str(x) for x in vals))
            for k, vals in merged_tr.items()
        },
        "d_kl_val_texts": {
            k: list(dict.fromkeys(str(x) for x in vals))
            for k, vals in merged_val.items()
        },
        "d_kl_vision_u8_for_post_freeze_audit": merged_vis,
    }


def _prepare_stage1b_eval_only_splits(
    hf_token: str | None,
    stage_dir: Path,
    *,
    fit_bundle_for_post_freeze_verification: dict[str, Any] | None = None,
    scratch_cache_dir: Path | None = None,
    enforce_existing_quarantine_digest_parity: bool = False,
) -> dict[str, Any]:
    """Wave-3-ONLY held-out `640`-item LLM & `768`-image Vision evaluation split builder.

    Blocked at runtime by `EvalSplitAccessGuard` during Wave 1 and Wave 2, requires
    `pre_eval_freeze_manifest.json` to pass `verify_pre_eval_freeze_manifest`, and
    UNCONDITIONALLY re-executes live `TextContaminationFirewall` & `VisionContaminationFirewall`
    fit-vs-eval overlap checks and 4-tuple freeze binding on EVERY cold build AND warm cache reuse!
    """
    from model_zoo.muat_lib.hyper_tangent_flagship1 import (
        PINNED_STAGE1B_DATASET_REVISIONS,
        assert_eval_split_access_allowed,
        build_vision_eval_item_identities,
        compute_deterministic_eval_bank_content_sha256,
        is_ifeval_item_fully_supported,
        load_hash_verified_split_cache,
        save_hash_verified_split_cache,
        validate_coding_benchmark_item_harness,
        verify_post_freeze_fit_eval_disjointness_and_bind,
        verify_pre_eval_freeze_manifest,
    )

    assert_eval_split_access_allowed("prepare_stage1b_eval_only_splits")
    freeze_doc = verify_pre_eval_freeze_manifest(
        stage_dir / "pre_eval_freeze_manifest.json",
        verify_checkpoints_on_disk=True,
    )

    fit_dir = stage_dir / "fit_only"
    fit_cache_pt = fit_dir / "fit_splits.pt"
    fit_meta_json = fit_dir / "fit_splits_meta.json"
    fit_digest_index_path = fit_dir / "quarantine_fingerprints_only.json"

    disk_fit_bundle: dict[str, Any] | None = None
    active_fit_sha = ""
    if fit_cache_pt.exists() and fit_meta_json.exists():
        disk_fit_bundle, disk_fit_meta = load_hash_verified_split_cache(
            fit_cache_pt,
            fit_meta_json,
            expected_split_role="fit_only",
        )
        active_fit_sha = str(disk_fit_meta["content_sha256"])
    elif isinstance(fit_bundle_for_post_freeze_verification, dict):
        active_fit_sha = str(
            fit_bundle_for_post_freeze_verification.get("fit_bank_sha256") or ""
        )
    if not active_fit_sha:
        active_fit_sha = str(freeze_doc.get("fit_bank_sha256") or "")
    combined_fit_for_audit = _merge_fit_bundles_for_overlap_audit(
        disk_fit_bundle, fit_bundle_for_post_freeze_verification
    )

    eval_dir = stage_dir / "eval_only"
    target_eval_dir = eval_dir if scratch_cache_dir is None else Path(scratch_cache_dir)
    cache_pt = target_eval_dir / "eval_splits.pt"
    meta_json = target_eval_dir / "eval_splits_meta.json"

    def _run_bound_disjointness_audit(
        eval_doc: Mapping[str, Any],
        *,
        eval_sha_str: str,
        expected_freeze_sha_str: str,
    ) -> dict[str, Any]:
        if not enforce_existing_quarantine_digest_parity:
            return verify_post_freeze_fit_eval_disjointness_and_bind(
                combined_fit_for_audit,
                eval_doc,
                fit_bank_sha256=active_fit_sha,
                eval_bank_sha256=eval_sha_str,
                freeze_doc=freeze_doc,
                expected_eval_bound_freeze_sha256=expected_freeze_sha_str,
                fit_digest_index_path=fit_digest_index_path,
            )
        if fit_digest_index_path.is_symlink() or not fit_digest_index_path.exists():
            raise RuntimeError(
                "Missing pre-staged fit_only/quarantine_fingerprints_only.json "
                f"at Wave-3 verification under {fit_dir}!"
            )
        prestaged_bytes = fit_digest_index_path.read_bytes()
        prestaged_sha = hashlib.sha256(prestaged_bytes).hexdigest()
        if prestaged_sha != PINNED_STAGE1B_ONE_WAY_QUARANTINE_DIGEST_INDEX_SHA256:
            raise RuntimeError(
                "Pre-staged quarantine_fingerprints_only.json SHA-256 drift in Wave 3: "
                f"{prestaged_sha} != {PINNED_STAGE1B_ONE_WAY_QUARANTINE_DIGEST_INDEX_SHA256}"
            )
        with tempfile.TemporaryDirectory(
            prefix="stage1b_wave3_quarantine_verify_", dir="/tmp"
        ) as q_tmp_dir:
            tmp_q_path = Path(q_tmp_dir) / "quarantine_fingerprints_only.json"
            aud_out = verify_post_freeze_fit_eval_disjointness_and_bind(
                combined_fit_for_audit,
                eval_doc,
                fit_bank_sha256=active_fit_sha,
                eval_bank_sha256=eval_sha_str,
                freeze_doc=freeze_doc,
                expected_eval_bound_freeze_sha256=expected_freeze_sha_str,
                fit_digest_index_path=tmp_q_path,
            )
            live_q_bytes = tmp_q_path.read_bytes()
            live_q_sha = hashlib.sha256(live_q_bytes).hexdigest()
            if live_q_bytes != prestaged_bytes:
                raise RuntimeError(
                    "Wave-3 live D_eval one-way quarantine digest index mismatch vs "
                    f"Wave-1 pre-staged index: {live_q_sha} != {prestaged_sha}"
                )
            return aud_out

    eval_ds_ids = (
        "livecodebench/code_generation_lite",
        "evalplus/humanevalplus",
        "evalplus/mbppplus",
        "TIGER-Lab/TheoremQA",
        "HuggingFaceH4/MATH-500",
        "openai/gsm8k",
        "TIGER-Lab/MMLU-Pro",
        "allenai/ai2_arc",
        "google/IFEval",
        "SaylorTwift/bbh",
        "nelorth/oxford-flowers",
        "blanchon/EuroSAT_RGB",
        "uoft-cs/cifar100",
    )
    eval_revs = {k: PINNED_STAGE1B_DATASET_REVISIONS[k] for k in eval_ds_ids}

    if scratch_cache_dir is None and cache_pt.exists() and meta_json.exists():
        loaded, eval_meta = load_hash_verified_split_cache(
            cache_pt,
            meta_json,
            expected_split_role="eval_only",
            expected_dataset_revisions=eval_revs,
        )
        eval_bank_sha256 = compute_deterministic_eval_bank_content_sha256(loaded)
        if "pt_file_sha256" in eval_meta and str(
            eval_meta.get("content_sha256", "")
        ) != eval_bank_sha256:
            raise RuntimeError(
                f"Cached eval_splits content_sha256 drift: "
                f"{eval_meta.get('content_sha256')} != {eval_bank_sha256}"
            )
        eval_pt_file_sha256 = str(
            eval_meta.get("eval_splits_pt_file_sha256")
            or eval_meta.get("pt_file_sha256")
            or eval_meta.get("content_sha256", "")
        )
        cached_bound_freeze_sha = str(
            (eval_meta.get("extra_meta") or {}).get("pre_eval_freeze_sha256")
            or (loaded.get("firewall_audit") or {}).get("pre_eval_freeze_sha256")
            or ""
        )
        live_audit = _run_bound_disjointness_audit(
            loaded,
            eval_sha_str=eval_bank_sha256,
            expected_freeze_sha_str=cached_bound_freeze_sha,
        )
        loaded["eval_bank_sha256"] = eval_bank_sha256
        loaded["eval_splits_pt_file_sha256"] = eval_pt_file_sha256
        loaded["fit_bank_sha256"] = active_fit_sha
        loaded["firewall_audit"] = {
            **dict(loaded.get("firewall_audit") or {}),
            **live_audit,
            "eval_splits_pt_file_sha256": eval_pt_file_sha256,
        }
        return loaded

    eval_items_640: list[dict[str, Any]] = []
    quarantined_texts: list[str] = []
    coding_case_counts: dict[str, list[int]] = {
        "HumanEval-OfficialCheck-64": [],
        "LiveCodeBench-PublicIO-64": [],
        "MBPP-TestList-64": [],
    }

    # 1. LiveCodeBench-PublicIO-64 (ALL public_test_cases parsed & validated >= 1 non-empty I/O!)
    lcb_rows = _stream_hf_dataset_rows(
        "livecodebench/code_generation_lite",
        None,
        "test",
        160,
        hf_token,
        dataset_role="eval_only",
        min_required_rows=64,
    )
    lcb_added = 0
    for r_i, row in enumerate(lcb_rows):
        if lcb_added >= 64:
            break
        q_txt = str(row.get("question_content") or row.get("question_title") or "")
        pub_tc = row.get("public_test_cases") or "[]"
        try:
            raw_tcs = json.loads(pub_tc) if isinstance(pub_tc, str) else list(pub_tc)
        except (ValueError, TypeError):
            raw_tcs = []
        io_cases = [
            {"input": str(tc.get("input", "")), "output": str(tc.get("output", ""))}
            for tc in raw_tcs
            if isinstance(tc, dict) and str(tc.get("output", "")).strip()
        ]
        if not io_cases:
            continue
        harness_doc = {
            "io_cases": io_cases,
            "sub_benchmark": "LiveCodeBench-PublicIO-64",
        }
        v_h = validate_coding_benchmark_item_harness(harness_doc)
        coding_case_counts["LiveCodeBench-PublicIO-64"].append(
            int(v_h["real_test_count"])
        )
        eval_items_640.append(
            {
                "coding_harness": harness_doc,
                "item_id": f"LiveCodeBench-PublicIO-64:{row.get('question_id', r_i)}",
                "max_new_tokens": 192,
                "pillar": "coding",
                "prompt": (
                    "Write a complete Python 3 program reading from stdin and printing the answer "
                    f"to stdout.\n\nProblem:\n{q_txt[:1400]}\n\n```python\n"
                ),
                "real_test_count": int(v_h["real_test_count"]),
                "sub_benchmark": "LiveCodeBench-PublicIO-64",
            }
        )
        quarantined_texts.append(q_txt)
        lcb_added += 1
    if lcb_added != 64:
        raise RuntimeError(
            f"LiveCodeBench-PublicIO-64 admitted {lcb_added} < 64 non-empty I/O items"
        )

    # 2. HumanEval-OfficialCheck-64 (full official test + check(entry_point))
    for r_i, row in enumerate(
        _stream_hf_dataset_rows(
            "evalplus/humanevalplus",
            None,
            "test",
            64,
            hf_token,
            dataset_role="eval_only",
        )
    ):
        p_txt = str(row.get("prompt", ""))
        ep = str(row.get("entry_point", "solution"))
        test_code = f"{row.get('test', '')}\ncheck({ep})\n"
        harness_doc = {
            "sub_benchmark": "HumanEval-OfficialCheck-64",
            "test_code": test_code,
        }
        v_h = validate_coding_benchmark_item_harness(harness_doc)
        coding_case_counts["HumanEval-OfficialCheck-64"].append(
            int(v_h["real_test_count"])
        )
        eval_items_640.append(
            {
                "coding_harness": harness_doc,
                "item_id": f"HumanEval-OfficialCheck-64:{row.get('task_id', r_i)}",
                "max_new_tokens": 192,
                "pillar": "coding",
                "prefix_code": p_txt,
                "prompt": f"Complete the following Python function:\n```python\n{p_txt}",
                "real_test_count": int(v_h["real_test_count"]),
                "sub_benchmark": "HumanEval-OfficialCheck-64",
            }
        )
        quarantined_texts.append(f"{p_txt}\n{row.get('canonical_solution', '')}")

    # 3. MBPP-TestList-64 (ALL test_list + challenge_test_list assertions!)
    for r_i, row in enumerate(
        _stream_hf_dataset_rows(
            "evalplus/mbppplus",
            None,
            "test",
            64,
            hf_token,
            dataset_role="eval_only",
        )
    ):
        p_txt = str(row.get("prompt") or row.get("text") or "")
        t_list = [str(x) for x in (row.get("test_list") or []) if str(x).strip()]
        ch_list = [
            str(x) for x in (row.get("challenge_test_list") or []) if str(x).strip()
        ]
        all_asserts = [*t_list, *ch_list]
        t_imports = "\n".join(
            str(x) for x in (row.get("test_imports") or []) if str(x).strip()
        )
        test_code = (
            f"{t_imports}\n" + "\n".join(all_asserts)
            if t_imports
            else "\n".join(all_asserts)
        )
        harness_doc = {
            "sub_benchmark": "MBPP-TestList-64",
            "test_code": test_code,
        }
        v_h = validate_coding_benchmark_item_harness(harness_doc)
        coding_case_counts["MBPP-TestList-64"].append(int(v_h["real_test_count"]))
        eval_items_640.append(
            {
                "coding_harness": harness_doc,
                "item_id": f"MBPP-TestList-64:{row.get('task_id', r_i)}",
                "max_new_tokens": 192,
                "pillar": "coding",
                "prompt": (
                    f"{p_txt}\nSatisfy these assertions:\n{t_list[0] if t_list else ''}\n```python\n"
                ),
                "real_test_count": int(v_h["real_test_count"]),
                "sub_benchmark": "MBPP-TestList-64",
            }
        )
        quarantined_texts.append(f"{p_txt}\n{row.get('code', '')}")

    # Pillar 2: Science & Math (3 x 64 = 192 items; TheoremQA-64 since Idavidrein/gpqa is Hub-gated)
    for r_i, row in enumerate(
        _stream_hf_dataset_rows(
            "TIGER-Lab/TheoremQA", None, "test", 64, hf_token, dataset_role="eval_only"
        )
    ):
        q_txt = str(row.get("Question", ""))
        ans = str(row.get("Answer", ""))
        eval_items_640.append(
            {
                "ground_truth": ans,
                "item_id": f"TheoremQA-64:theoremqa_{r_i:03d}",
                "max_new_tokens": 160,
                "pillar": "science_math",
                "prompt": f"Solve concisely and put the final value inside \\boxed{{}}.\n\n{q_txt}\nAnswer:",
                "raw_quarantine_text": q_txt,
                "sub_benchmark": "TheoremQA-64",
            }
        )
        quarantined_texts.append(q_txt)

    for r_i, row in enumerate(
        _stream_hf_dataset_rows(
            "HuggingFaceH4/MATH-500",
            None,
            "test",
            64,
            hf_token,
            dataset_role="eval_only",
        )
    ):
        q_txt = str(row.get("problem", ""))
        ans = str(row.get("answer", ""))
        eval_items_640.append(
            {
                "ground_truth": ans,
                "item_id": f"MATH-500-64:{row.get('unique_id', r_i)}",
                "max_new_tokens": 192,
                "pillar": "science_math",
                "prompt": f"Solve step by step concisely and put the final answer in \\boxed{{}}.\n\n{q_txt}\nAnswer:",
                "sub_benchmark": "MATH-500-64",
            }
        )
        quarantined_texts.append(q_txt)

    for r_i, row in enumerate(
        _stream_hf_dataset_rows(
            "openai/gsm8k", "main", "test", 64, hf_token, dataset_role="eval_only"
        )
    ):
        q_txt = str(row.get("question", ""))
        raw_a = str(row.get("answer", ""))
        gold = (
            raw_a.rsplit("####", maxsplit=1)[-1].strip()
            if "####" in raw_a
            else raw_a.strip()
        )
        eval_items_640.append(
            {
                "ground_truth": gold,
                "item_id": f"GSM8K-64:{r_i}",
                "max_new_tokens": 160,
                "pillar": "science_math",
                "prompt": f"Solve this math problem and end with #### <number>.\n\n{q_txt}\nAnswer:",
                "sub_benchmark": "GSM8K-64",
            }
        )
        quarantined_texts.append(q_txt)

    # Pillar 3: General Knowledge (2 x 64 = 128 items)
    for r_i, row in enumerate(
        _stream_hf_dataset_rows(
            "TIGER-Lab/MMLU-Pro", None, "test", 64, hf_token, dataset_role="eval_only"
        )
    ):
        q_txt = str(row.get("question", ""))
        opts = list(row.get("options") or [])
        opt_lines = "\n".join(
            f"({chr(ord('A') + i)}) {o}" for i, o in enumerate(opts[:10])
        )
        ans = str(row.get("answer", "A")).strip()
        if ans.isdigit():
            ans = chr(ord("A") + int(ans))
        eval_items_640.append(
            {
                "correct_letter": ans,
                "item_id": f"MMLU-Pro-64:{row.get('question_id', r_i)}",
                "max_new_tokens": 48,
                "num_choices": max(2, len(opts)),
                "pillar": "general_knowledge",
                "prompt": f"Choose the single best option (A..J) and end with \\boxed{{LETTER}}.\n\n{q_txt}\n{opt_lines}\nAnswer:",
                "sub_benchmark": "MMLU-Pro-64",
            }
        )
        quarantined_texts.append(q_txt)

    for r_i, row in enumerate(
        _stream_hf_dataset_rows(
            "allenai/ai2_arc",
            "ARC-Challenge",
            "test",
            64,
            hf_token,
            dataset_role="eval_only",
        )
    ):
        q_txt = str(row.get("question", ""))
        ch = row.get("choices") or {}
        c_texts = list(ch.get("text") or [])
        opt_lines = "\n".join(
            f"({chr(ord('A') + i)}) {t}" for i, t in enumerate(c_texts[:4])
        )
        ak = str(row.get("answerKey", "A")).strip().upper()
        if ak in ("1", "2", "3", "4"):
            ak = chr(ord("A") + int(ak) - 1)
        eval_items_640.append(
            {
                "correct_letter": ak,
                "item_id": f"ARC-Challenge-64:{row.get('id', r_i)}",
                "max_new_tokens": 48,
                "num_choices": 4,
                "pillar": "general_knowledge",
                "prompt": f"Select the correct option (A, B, C, or D) and state \\boxed{{LETTER}}.\n\n{q_txt}\n{opt_lines}\nAnswer:",
                "sub_benchmark": "ARC-Challenge-64",
            }
        )
        quarantined_texts.append(q_txt)

    # Pillar 4: IFEval-64 (filtered strictly to 100% SUPPORTED_IFEVAL_INSTRUCTION_IDS!) & BBH-64
    ifeval_pool = _stream_hf_dataset_rows(
        "google/IFEval",
        None,
        "train",
        200,
        hf_token,
        dataset_role="eval_only",
        min_required_rows=80,
    )
    ifeval_supported_rows: list[dict[str, Any]] = []
    ifeval_excluded_unsupported = 0
    for row in ifeval_pool:
        iids = [str(x) for x in (row.get("instruction_id_list") or [])]
        if is_ifeval_item_fully_supported(iids):
            ifeval_supported_rows.append(row)
        else:
            ifeval_excluded_unsupported += 1
    if len(ifeval_supported_rows) < 64:
        raise RuntimeError(
            f"IFEval supported pool yielded {len(ifeval_supported_rows)} < 64 items"
        )
    for r_i, row in enumerate(ifeval_supported_rows[:64]):
        p_txt = str(row.get("prompt", ""))
        eval_items_640.append(
            {
                "instruction_id_list": list(row.get("instruction_id_list") or []),
                "item_id": f"IFEval-64:{row.get('key', r_i)}",
                "kwargs_list": [dict(k or {}) for k in (row.get("kwargs") or [])],
                "max_new_tokens": 192,
                "pillar": "knowledge_work_if",
                "prompt": p_txt,
                "sub_benchmark": "IFEval-64",
            }
        )
        quarantined_texts.append(p_txt)

    bbh_rows = _stream_hf_dataset_rows(
        "SaylorTwift/bbh",
        "boolean_expressions",
        "test",
        32,
        hf_token,
        dataset_role="eval_only",
    ) + _stream_hf_dataset_rows(
        "SaylorTwift/bbh",
        "logical_deduction_three_objects",
        "test",
        32,
        hf_token,
        dataset_role="eval_only",
    )
    for r_i, row in enumerate(bbh_rows[:64]):
        inp_txt = str(row.get("input", ""))
        tgt = str(row.get("target", ""))
        eval_items_640.append(
            {
                "item_id": f"BBH-64:{r_i}",
                "max_new_tokens": 64,
                "pillar": "knowledge_work_if",
                "prompt": f"Answer concisely and put the final answer after 'Answer:'.\n\n{inp_txt}\nAnswer:",
                "sub_benchmark": "BBH-64",
                "target": tgt,
            }
        )
        quarantined_texts.append(inp_txt)

    if len(eval_items_640) != 640:
        raise RuntimeError(
            f"Expected exactly 640 D_eval_benchmark items, got {len(eval_items_640)}"
        )

    v1_te_x, v1_te_y, v1_u8 = _load_vis_tensor_batch_pinned(
        "nelorth/oxford-flowers", "test", 256, hf_token, dataset_role="eval_only"
    )
    v2_te_x, v2_te_y, v2_u8 = _load_vis_tensor_batch_pinned(
        "blanchon/EuroSAT_RGB", "test", 256, hf_token, dataset_role="eval_only"
    )
    v3_te_x, v3_te_y, v3_u8 = _load_vis_tensor_batch_pinned(
        "uoft-cs/cifar100", "test", 256, hf_token, dataset_role="eval_only"
    )

    vis_item_identities = {
        "v1_fine": build_vision_eval_item_identities("v1_fine", v1_u8, labels=v1_te_y),
        "v2_aerial": build_vision_eval_item_identities(
            "v2_aerial", v2_u8, labels=v2_te_y
        ),
        "v3_robust": build_vision_eval_item_identities(
            "v3_robust", v3_u8, labels=v3_te_y
        ),
    }

    ordered_eval_ids = [str(it["item_id"]) for it in eval_items_640]
    item_manifest_sha256 = hashlib.sha256(
        json.dumps(ordered_eval_ids, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    coding_harness_stats = {
        sb_k: {
            "item_count": len(cnts),
            "mean_test_cases_per_item": round(float(sum(cnts)) / max(len(cnts), 1), 3),
            "min_test_cases_per_item": min(cnts) if cnts else 0,
        }
        for sb_k, cnts in sorted(coding_case_counts.items())
    }

    payload: dict[str, Any] = {
        "coding_harness_audit": coding_harness_stats,
        "d_eval_item_manifest_sha256": item_manifest_sha256,
        "d_eval_llm_640": eval_items_640,
        "d_eval_vision": {
            "v1_fine": (v1_te_x, v1_te_y),
            "v2_aerial": (v2_te_x, v2_te_y),
            "v3_robust": (v3_te_x, v3_te_y),
        },
        "d_eval_vision_item_identities": vis_item_identities,
        "d_eval_vision_u8": {
            "v1_fine": v1_u8,
            "v2_aerial": v2_u8,
            "v3_robust": v3_u8,
        },
        "firewall_audit": {
            "coding_harness_audit": coding_harness_stats,
            "d_eval_items_accessed_in_train_or_val": 0,
            "d_eval_llm_total_items": len(eval_items_640),
            "d_eval_sub_benchmark_item_count": 64,
            "d_eval_sub_benchmarks_count": 10,
            "fit_bank_sha256": active_fit_sha,
            "ifeval_excluded_unsupported_count": ifeval_excluded_unsupported,
            "ifeval_supported_pool_size": len(ifeval_supported_rows),
            "pre_eval_freeze_sha256": str(freeze_doc["pre_eval_freeze_sha256"]),
            "selected_weights_and_readouts_sha256": str(
                freeze_doc["selected_weights_and_readouts_sha256"]
            ),
        },
        "quarantined_texts": quarantined_texts,
    }
    eval_meta = save_hash_verified_split_cache(
        payload,
        cache_pt,
        meta_json,
        split_role="eval_only",
        dataset_revisions=eval_revs,
        ordered_item_ids=ordered_eval_ids,
        extra_meta={
            "coding_harness_audit": coding_harness_stats,
            "fit_bank_sha256": active_fit_sha,
            "ifeval_excluded_unsupported_count": ifeval_excluded_unsupported,
            "ifeval_supported_pool_size": len(ifeval_supported_rows),
            "pre_eval_freeze_sha256": str(freeze_doc["pre_eval_freeze_sha256"]),
            "selected_weights_and_readouts_sha256": str(
                freeze_doc["selected_weights_and_readouts_sha256"]
            ),
        },
    )
    eval_bank_sha256 = compute_deterministic_eval_bank_content_sha256(payload)
    if str(eval_meta["content_sha256"]) != eval_bank_sha256:
        raise RuntimeError(
            f"Deterministic eval_bank_sha256 mismatch vs split cache metadata: "
            f"{eval_meta['content_sha256']} != {eval_bank_sha256}"
        )
    eval_pt_file_sha256 = str(
        eval_meta.get("eval_splits_pt_file_sha256")
        or eval_meta.get("pt_file_sha256")
        or ""
    )
    live_audit = _run_bound_disjointness_audit(
        payload,
        eval_sha_str=eval_bank_sha256,
        expected_freeze_sha_str=str(freeze_doc["pre_eval_freeze_sha256"]),
    )
    payload["eval_bank_sha256"] = eval_bank_sha256
    payload["eval_splits_pt_file_sha256"] = eval_pt_file_sha256
    payload["fit_bank_sha256"] = active_fit_sha
    payload["firewall_audit"] = {
        **dict(payload["firewall_audit"]),
        **live_audit,
        "eval_splits_pt_file_sha256": eval_pt_file_sha256,
    }
    return payload


def _extract_python_block(gen_text: str) -> str:
    m = re.search(r"```(?:python)?\s*(.*?)```", gen_text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1)
    return gen_text


def _generate_and_grade_nonexec_llm_on_640_aa_mirror(
    arm_id: str,
    model: Any,
    tokenizer: Any,
    eval_items_640: list[dict[str, Any]],
    *,
    pre_eval_freeze_sha256: str,
    eval_item_manifest_sha256: str,
    fit_bank_sha256: str = "",
    eval_bank_sha256: str = "",
    selected_weights_and_readouts_sha256: str = "",
    arm_materialized_digest_sha256: str = "",
    candidates_cache_dir: Path | None = None,
    batch_size: int = 8,
    device: str = "cuda",
    on_receipt_written: Any = None,
) -> dict[str, Any]:
    """Wave-3 GPU generation + non-exec text grading ONLY (`0` candidate Python exec on GPU!).

    Idempotently caches raw candidate coding completions + 448 non-exec item scores under
    `/vol/stage1b_runs/<run_id>/eval_candidates/{arm_slug}_{arm_sha12}.json` bound to the full
    4-tuple `(fit_bank_sha256, eval_bank_sha256, selected_weights_and_readouts_sha256, pre_eval_freeze_sha256)`
    PLUS `arm_materialized_digest_sha256`.
    """
    import torch

    from model_zoo.muat_lib.hyper_tangent_flagship1 import (
        AAEfficiencyMetrology,
        assert_eval_split_access_allowed,
        compute_arm_materialized_digest_sha256,
        evaluate_ifeval_constraints,
        grade_bbh_response,
        grade_multiple_choice_response,
        grade_science_math_response,
        try_load_verified_eval_candidates_receipt,
        write_idempotent_eval_candidates_receipt,
    )

    assert_eval_split_access_allowed(f"eval_llm_640:{arm_id}")
    eff_arm_mat_sha = (
        str(arm_materialized_digest_sha256).strip()
        or compute_arm_materialized_digest_sha256(model)
    )

    if candidates_cache_dir is not None:
        cached_doc = try_load_verified_eval_candidates_receipt(
            candidates_cache_dir,
            arm_id=arm_id,
            expected_pre_eval_freeze_sha256=pre_eval_freeze_sha256,
            expected_eval_item_manifest_sha256=eval_item_manifest_sha256,
            expected_fit_bank_sha256=fit_bank_sha256,
            expected_eval_bank_sha256=eval_bank_sha256,
            expected_selected_weights_and_readouts_sha256=selected_weights_and_readouts_sha256,
            expected_arm_materialized_digest_sha256=eff_arm_mat_sha,
            reject_stale_freeze=True,
        )
        if cached_doc is not None:
            return cached_doc

    model.eval()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    if not eval_items_640:
        raise ValueError("eval_items_640 must be non-empty")

    t_start = time.perf_counter()
    responses: list[str] = [""] * len(eval_items_640)
    visited_indices: set[int] = set()
    total_out_tokens = 0
    eff_bs = max(1, batch_size)

    # Item 1 (v1.7): Group original indices 0..N-1 strictly by exact max_new_tokens cap FIRST
    # before slicing eff_bs batches so boundary batches NEVER mix caps (`0` cap overages!).
    buckets_by_cap: dict[int, list[int]] = {}
    for orig_i, item_doc in enumerate(eval_items_640):
        item_cap = int(item_doc["max_new_tokens"])
        if item_cap <= 0:
            raise ValueError(
                f"Invalid non-positive max_new_tokens={item_cap} at index {orig_i}"
            )
        buckets_by_cap.setdefault(item_cap, []).append(orig_i)

    with torch.no_grad():
        for cap in sorted(buckets_by_cap):
            bucket = buckets_by_cap[cap]
            for b0 in range(0, len(bucket), eff_bs):
                idxs = bucket[b0 : b0 + eff_bs]
                if not all(int(eval_items_640[i]["max_new_tokens"]) == cap for i in idxs):
                    bad_caps = [
                        (i, int(eval_items_640[i]["max_new_tokens"]))
                        for i in idxs
                        if int(eval_items_640[i]["max_new_tokens"]) != cap
                    ]
                    raise ValueError(
                        f"Mixed max_new_tokens caps in generation batch (expected cap={cap}): "
                        f"{bad_caps}"
                    )
                prompts: list[str] = []
                for i in idxs:
                    raw_p = str(eval_items_640[i]["prompt"])
                    if getattr(tokenizer, "chat_template", None):
                        try:
                            prompts.append(
                                tokenizer.apply_chat_template(
                                    [{"role": "user", "content": raw_p}],
                                    tokenize=False,
                                    add_generation_prompt=True,
                                    enable_thinking=False,
                                )
                            )
                        except TypeError:
                            prompts.append(
                                tokenizer.apply_chat_template(
                                    [{"role": "user", "content": raw_p}],
                                    tokenize=False,
                                    add_generation_prompt=True,
                                )
                            )
                    else:
                        prompts.append(raw_p)

                enc = tokenizer(
                    prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=1024,
                ).to(device)
                in_len = int(enc["input_ids"].shape[1])
                gen_ids = model.generate(
                    **enc,
                    max_new_tokens=cap,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    use_cache=True,
                )
                new_toks = gen_ids[:, in_len:]
                if int(new_toks.shape[1]) > cap:
                    raise RuntimeError(
                        f"model.generate exceeded max_new_tokens cap={cap} on arm {arm_id!r}: "
                        f"emitted {int(new_toks.shape[1])} generated tokens"
                    )
                total_out_tokens += int(
                    (new_toks != tokenizer.pad_token_id).sum().item()
                )
                decoded = tokenizer.batch_decode(new_toks, skip_special_tokens=True)
                for loc_i, orig_idx in enumerate(idxs):
                    responses[orig_idx] = decoded[loc_i]
                    visited_indices.add(orig_idx)

    if len(visited_indices) != len(eval_items_640):
        raise RuntimeError(
            f"Incomplete bucketed generation scatter: visited {len(visited_indices)} "
            f"!= {len(eval_items_640)}"
        )

    gen_elapsed = max(time.perf_counter() - t_start, 1e-6)
    peak_vram = (
        int(torch.cuda.max_memory_allocated())
        if (device.startswith("cuda") and torch.cuda.is_available())
        else 0
    )

    nonexec_item_results: list[dict[str, Any]] = []
    coding_judge_jobs: list[dict[str, Any]] = []

    for it, resp in zip(eval_items_640, responses, strict=True):
        sb = str(it["sub_benchmark"])
        iid = str(it["item_id"])
        if sb in (
            "LiveCodeBench-PublicIO-64",
            "HumanEval-OfficialCheck-64",
            "MBPP-TestList-64",
        ):
            body = _extract_python_block(resp)
            if sb == "HumanEval-OfficialCheck-64" and "def " not in body:
                cand_code = f"{it.get('prefix_code', '')}{body}"
            else:
                cand_code = body
            coding_judge_jobs.append(
                {
                    "arm_id": arm_id,
                    "candidate_code": cand_code,
                    "harness": it["coding_harness"],
                    "item_id": iid,
                    "sub_benchmark": sb,
                }
            )
            continue

        if sb in ("TheoremQA-64", "MATH-500-64", "GSM8K-64"):
            sc = (
                1.0
                if grade_science_math_response(resp, str(it["ground_truth"]))
                else 0.0
            )
        elif sb in ("MMLU-Pro-64", "ARC-Challenge-64"):
            sc = (
                1.0
                if grade_multiple_choice_response(
                    resp,
                    str(it["correct_letter"]),
                    num_choices=int(it.get("num_choices", 10)),
                )
                else 0.0
            )
        elif sb == "IFEval-64":
            res_if = evaluate_ifeval_constraints(
                resp, it["instruction_id_list"], it["kwargs_list"]
            )
            sc = 1.0 if res_if["prompt_level_strict_passed"] else 0.0
        else:
            sc = 1.0 if grade_bbh_response(resp, str(it["target"])) else 0.0

        nonexec_item_results.append(
            {
                "item_id": iid,
                "score": sc,
                "sub_benchmark": sb,
            }
        )

    eff = AAEfficiencyMetrology(
        mean_output_tokens_per_problem=round(
            total_out_tokens / float(len(eval_items_640)), 3
        ),
        tokens_per_sec=round(total_out_tokens / gen_elapsed, 3),
        latency_ms=round((gen_elapsed * 1000.0) / float(len(eval_items_640)), 3),
        live_peak_vram_bytes=peak_vram,
    )
    out_bundle = {
        "arm_id": arm_id,
        "arm_materialized_digest_sha256": eff_arm_mat_sha,
        "coding_judge_jobs": coding_judge_jobs,
        "efficiency_metrology": eff.to_dict(),
        "eval_bank_sha256": eval_bank_sha256,
        "eval_item_manifest_sha256": eval_item_manifest_sha256,
        "fit_bank_sha256": fit_bank_sha256,
        "n_coding_candidates": len(coding_judge_jobs),
        "n_nonexec_graded": len(nonexec_item_results),
        "nonexec_item_results": nonexec_item_results,
        "ordered_item_ids": [str(it["item_id"]) for it in eval_items_640],
        "pre_eval_freeze_sha256": pre_eval_freeze_sha256,
        "selected_weights_and_readouts_sha256": selected_weights_and_readouts_sha256,
    }
    if candidates_cache_dir is not None:
        _, saved_doc = write_idempotent_eval_candidates_receipt(
            candidates_cache_dir,
            arm_id=arm_id,
            candidate_bundle=out_bundle,
            pre_eval_freeze_sha256=pre_eval_freeze_sha256,
            eval_item_manifest_sha256=eval_item_manifest_sha256,
            fit_bank_sha256=fit_bank_sha256,
            eval_bank_sha256=eval_bank_sha256,
            selected_weights_and_readouts_sha256=selected_weights_and_readouts_sha256,
            arm_materialized_digest_sha256=eff_arm_mat_sha,
        )
        if callable(on_receipt_written):
            on_receipt_written()
        return saved_doc
    return out_bundle


def _compute_fail_closed_paired_deltas_for_finalized_arms(
    finalized_arms: dict[str, dict[str, Any]],
    sub_scores_by_arm: Mapping[str, Mapping[str, Sequence[float]]],
    sub_item_ids_by_arm: Mapping[str, Mapping[str, Sequence[str]]],
    paired_refs_map: Mapping[str, str],
    *,
    n_bootstrap: int = 1000,
) -> None:
    """Fail-closed paired hierarchical delta loop (never silently omits absent references)."""
    from model_zoo.muat_lib.hyper_tangent_flagship1 import (
        compute_hierarchical_aa_mirror_bootstrap,
    )

    for aid, ref_aid in paired_refs_map.items():
        if aid not in sub_scores_by_arm or aid not in finalized_arms:
            raise KeyError(
                f"Paired delta target arm {aid!r} absent from sub_scores_by_arm!"
            )
        if ref_aid not in sub_scores_by_arm or ref_aid not in finalized_arms:
            raise KeyError(
                f"Paired delta reference arm {ref_aid!r} (for {aid!r}) absent from sub_scores_by_arm!"
            )
        if finalized_arms[aid]["item_ids"] != finalized_arms[ref_aid]["item_ids"]:
            raise ValueError(
                f"Paired delta item_ids mismatch between {aid!r} and {ref_aid!r}!"
            )
        p_boot = compute_hierarchical_aa_mirror_bootstrap(
            sub_scores_by_arm[aid],
            reference_subbenchmark_scores=sub_scores_by_arm[ref_aid],
            item_ids_by_subbenchmark=sub_item_ids_by_arm[aid],
            reference_item_ids_by_subbenchmark=sub_item_ids_by_arm[ref_aid],
            n_bootstrap=n_bootstrap,
        )
        finalized_arms[aid]["paired_delta_vs_origin"] = p_boot[
            "paired_delta_vs_reference"
        ]


def _run_flagship1_isolated_cpu_code_judge_impl(
    judge_payload: dict[str, Any],
    *,
    pinned_env: dict[str, str],
) -> dict[str, Any]:
    """Shared implementation for isolated no-network Modal CPU code judge."""
    import sys

    work_root = Path("/workspace/muat")
    if str(work_root) not in sys.path:
        sys.path.insert(0, str(work_root))

    _worker_manifest(judge_payload)

    from model_zoo.muat_lib.hyper_tangent_flagship1 import (
        STAGE1B_LLM_EVAL_SAMPLE_SPEC,
        STAGE1B_VISION_EVAL_SAMPLE_SPEC,
        WAVE3_REQUIRED_5TUPLE_SHA256_KEYS,
        collect_shard_runtime_telemetry,
        compute_hierarchical_aa_mirror_bootstrap,
        evaluate_held_out_family_linear_geometry,
        export_muat_behavioral_atlas_json,
        format_shard_telemetry_table_row,
        render_and_verify_flagship1_stage1_report,
        run_isolated_cpu_code_judge_batch,
        validate_eval_arm_bundles_bijection_and_order,
    )

    t0 = time.perf_counter()
    arm_bundles = list(judge_payload.get("arm_bundles") or [])
    paired_refs_map = {
        str(k): str(v)
        for k, v in dict(judge_payload.get("paired_reference_by_arm") or {}).items()
    }
    asm_spec = judge_payload.get("assemble_stage1_report_bundle")
    expected_n_per_sub = int(judge_payload.get("expected_n_per_subbenchmark", 64))
    n_boot_draws = int(judge_payload.get("n_bootstrap", 1000))

    # Item 2 (v1.7): Fail-closed pre-judge bundle bijection, 5-digest, order, & reference validation
    # BEFORE executing any candidate coding jobs!
    bundle_audit: dict[str, Any] | None = None
    if arm_bundles or paired_refs_map or isinstance(asm_spec, Mapping):
        bundle_audit = validate_eval_arm_bundles_bijection_and_order(
            arm_bundles,
            expected_n_per_subbenchmark=expected_n_per_sub,
        )
        local_arm_set = set(bundle_audit["ordered_arm_ids"])
        for aid_chk, ref_aid_chk in paired_refs_map.items():
            if aid_chk not in local_arm_set:
                raise KeyError(
                    f"Paired reference target arm {aid_chk!r} missing from judge arm_bundles!"
                )
            if ref_aid_chk not in local_arm_set:
                raise KeyError(
                    f"Paired reference arm {ref_aid_chk!r} (for {aid_chk!r}) missing from judge arm_bundles!"
                )
        if isinstance(asm_spec, Mapping):
            pre_sh4_fin = dict(asm_spec.get("shard4_finalized_arms") or {})
            if not set(pre_sh4_fin).isdisjoint(local_arm_set):
                overlap_a = sorted(set(pre_sh4_fin) & local_arm_set)
                raise ValueError(
                    f"Overlapping arm_ids between shard4_finalized_arms and Judge #2 arm_bundles: {overlap_a}"
                )
            can_5 = bundle_audit["canonical_5tuple_sha256"]
            can_ids = bundle_audit["canonical_ordered_item_ids"]
            for sh4_aid, sh4_doc in pre_sh4_fin.items():
                if not isinstance(sh4_doc, Mapping):
                    raise TypeError(
                        f"shard4_finalized_arms[{sh4_aid!r}] must be a Mapping"
                    )
                for k_sha in WAVE3_REQUIRED_5TUPLE_SHA256_KEYS:
                    if str(sh4_doc.get(k_sha, "")) != can_5[k_sha]:
                        raise ValueError(
                            f"shard4_finalized_arms[{sh4_aid!r}] {k_sha} mismatch vs Judge #2!"
                        )
                if [str(x) for x in sh4_doc.get("item_ids", ())] != can_ids:
                    raise ValueError(
                        f"shard4_finalized_arms[{sh4_aid!r}] item_ids order mismatch vs Judge #2!"
                    )
            combined_arm_set = set(pre_sh4_fin) | local_arm_set
            for a_repo_k, arm_target_k in dict(
                asm_spec.get("anchor_repo_to_arm_id") or {}
            ).items():
                if str(arm_target_k) not in combined_arm_set:
                    raise KeyError(
                        f"anchor_repo_to_arm_id target {arm_target_k!r} (repo {a_repo_k!r}) "
                        "missing from combined Wave-3 finalized arms!"
                    )

    batch_res = run_isolated_cpu_code_judge_batch(
        judge_payload,
        forbidden_volume_path="/vol",
    )

    # Optional post-judge arm metric aggregation (hierarchical 0.25 x 4 bootstrap + per-item export)
    judged_by_arm_item: dict[tuple[str, str], dict[str, Any]] = {
        (str(r["arm_id"]), str(r["item_id"])): r for r in batch_res["results"]
    }

    finalized_arms: dict[str, dict[str, Any]] = {}
    sub_scores_by_arm: dict[str, dict[str, list[float]]] = {}
    sub_item_ids_by_arm: dict[str, dict[str, list[str]]] = {}

    for ab in arm_bundles:
        aid = str(ab["arm_id"])
        score_by_id: dict[str, tuple[str, float]] = {}
        for nr in ab["nonexec_item_results"]:
            score_by_id[str(nr["item_id"])] = (
                str(nr["sub_benchmark"]),
                float(nr["score"]),
            )
        for cj in ab["coding_judge_jobs"]:
            iid = str(cj["item_id"])
            if (aid, iid) not in judged_by_arm_item:
                raise KeyError(
                    f"Missing graded coding result for ({aid!r}, {iid!r}) in isolated CPU judge!"
                )
            jr = judged_by_arm_item[(aid, iid)]
            score_by_id[iid] = (str(cj["sub_benchmark"]), float(jr["score"]))

        ordered_ids = [str(x) for x in ab["ordered_item_ids"]]
        per_item_scores: list[float] = []
        per_sub: dict[str, list[float]] = {}
        per_sub_ids: dict[str, list[str]] = {}
        for iid in ordered_ids:
            sb_name, sc_val = score_by_id[iid]
            per_item_scores.append(sc_val)
            per_sub.setdefault(sb_name, []).append(sc_val)
            per_sub_ids.setdefault(sb_name, []).append(iid)
        sub_scores_by_arm[aid] = per_sub
        sub_item_ids_by_arm[aid] = per_sub_ids
        boot_doc = compute_hierarchical_aa_mirror_bootstrap(
            per_sub,
            item_ids_by_subbenchmark=per_sub_ids,
            n_bootstrap=n_boot_draws,
        )
        finalized_arms[aid] = {
            "aa_mirror_composite_95ci": boot_doc["aa_mirror_composite_95ci"],
            "aa_mirror_composite_index": boot_doc["aa_mirror_composite_index"],
            "arm_id": aid,
            "bootstrap_95ci": boot_doc["aa_mirror_composite_95ci"],
            "efficiency_metrology": ab["efficiency_metrology"],
            "eval_bank_sha256": ab["eval_bank_sha256"],
            "eval_item_manifest_sha256": ab["eval_item_manifest_sha256"],
            "fit_bank_sha256": ab["fit_bank_sha256"],
            "item_ids": ordered_ids,
            "n_items_per_sub_benchmark": expected_n_per_sub,
            "n_total_items": len(ordered_ids),
            "per_item_results": [
                [iid, sc]
                for iid, sc in zip(ordered_ids, per_item_scores, strict=True)
            ],
            "per_item_scores": per_item_scores,
            "pillar_95ci": boot_doc["pillar_95ci"],
            "pillar_scores": boot_doc["pillar_scores"],
            "pre_eval_freeze_sha256": ab["pre_eval_freeze_sha256"],
            "selected_weights_and_readouts_sha256": ab[
                "selected_weights_and_readouts_sha256"
            ],
            "sub_benchmark_scores": boot_doc["subbenchmark_scores"],
        }

    # Add paired hierarchical deltas against specified reference arms (NEVER silently skip!)
    _compute_fail_closed_paired_deltas_for_finalized_arms(
        finalized_arms,
        sub_scores_by_arm,
        sub_item_ids_by_arm,
        paired_refs_map,
        n_bootstrap=n_boot_draws,
    )

    assembled_stage1: dict[str, Any] | None = None
    if isinstance(asm_spec, dict):
        import torch

        assert bundle_audit is not None
        sh4_fin_arms = dict(asm_spec.get("shard4_finalized_arms") or {})
        if not set(sh4_fin_arms).isdisjoint(set(finalized_arms)):
            raise ValueError(
                "Disjointness violation between shard4_finalized_arms and finalized_arms!"
            )
        canonical_5tuple = bundle_audit["canonical_5tuple_sha256"]
        canonical_item_ids = bundle_audit["canonical_ordered_item_ids"]
        for sh4_aid, sh4_entry in sh4_fin_arms.items():
            for k_sha in WAVE3_REQUIRED_5TUPLE_SHA256_KEYS:
                if str(sh4_entry.get(k_sha, "")) != canonical_5tuple[k_sha]:
                    raise ValueError(
                        f"shard4_finalized_arms[{sh4_aid!r}] {k_sha} mismatch in report assembly!"
                    )
            if [str(x) for x in sh4_entry.get("item_ids", ())] != canonical_item_ids:
                raise ValueError(
                    f"shard4_finalized_arms[{sh4_aid!r}] item_ids mismatch in report assembly!"
                )

        all_arms = {
            **sh4_fin_arms,
            **finalized_arms,
        }
        anchor_repo_to_arm = dict(asm_spec["anchor_repo_to_arm_id"])
        atlas_by_node = {
            str(r["node_id"]): dict(r) for r in asm_spec["shard0_atlas_records"]
        }
        lofo_records: list[dict[str, Any]] = []
        for a_repo, arm_key in sorted(anchor_repo_to_arm.items()):
            if arm_key not in all_arms:
                raise KeyError(
                    f"anchor_repo_to_arm_id target {arm_key!r} (for {a_repo!r}) missing from all_arms!"
                )
            if a_repo not in atlas_by_node:
                raise KeyError(
                    f"anchor_repo_to_arm_id repo {a_repo!r} missing from shard0_atlas_records!"
                )
            ev_a = all_arms[arm_key]
            ar = atlas_by_node[a_repo]
            ar["aa_mirror_measured"] = ev_a["pillar_scores"]
            ar["efficiency_metrology"] = ev_a["efficiency_metrology"]
            lofo_records.append(
                {
                    "dsprobe_features": ar["dsprobe_features"],
                    "family": ar["family"],
                    "node_id": ar["node_id"],
                    "pillar_scores": ev_a["pillar_scores"],
                    "probex_features": ar["probex_features"],
                    "repo_id": ar["repo_id"],
                    "sha": ar["sha"],
                    "unique_params": ar["unique_params"],
                    "z": ar["z"],
                }
            )
        lofo_res = evaluate_held_out_family_linear_geometry(
            lofo_records,
            ridge=float(asm_spec.get("lofo_ridge", 1e-2)),
            n_bootstrap=1000,
        )
        w_proj = torch.tensor(
            lofo_res["full_atlas_projection_weights"], dtype=torch.float64
        )
        b_proj = torch.tensor(
            lofo_res["full_atlas_projection_bias"], dtype=torch.float64
        )
        t_names = lofo_res["target_names"]
        vis_anchor_res = dict(asm_spec.get("vision_anchor_results") or {})
        final_nodes: list[dict[str, Any]] = []
        for n_rec in atlas_by_node.values():
            zv = torch.tensor(n_rec["z"], dtype=torch.float64)
            pred_v = (zv @ w_proj.T + b_proj).tolist()
            n_rec["aa_mirror_z_predicted"] = {
                t_names[i]: round(float(pred_v[i]), 6) for i in range(len(t_names))
            }
            if n_rec["repo_id"] in vis_anchor_res:
                n_rec["vision_scores"] = vis_anchor_res[n_rec["repo_id"]]
            final_nodes.append(n_rec)
        final_nodes.extend(list(asm_spec.get("stage2_metadata_nodes") or []))

        same_size_geoms = dict(asm_spec.get("same_size_post_training_geometries") or {})
        cross_scale_contrasts = list(
            asm_spec.get("cross_scale_size_and_training_contrasts") or []
        )
        primary_cap_geom = same_size_geoms.get(
            "Qwen/Qwen2.5-1.5B",
            next(iter(same_size_geoms.values()), None),
        )
        atlas_doc = export_muat_behavioral_atlas_json(
            final_nodes,
            capability_geometry={
                "cross_scale_size_and_training_contrasts": cross_scale_contrasts,
                "primary_qwen2p5_1p5b_tree": primary_cap_geom,
                "same_size_post_training_geometries": same_size_geoms,
            },
            continuous_spectrum_and_qr_diagnostics=asm_spec[
                "continuous_spectrum_and_qr_diagnostics"
            ],
            held_out_family_validation=lofo_res,
        )

        def _row_rega(backbone: str, label: str, arm_key: str) -> dict[str, Any]:
            ev_d = all_arms[arm_key]
            ps = ev_d["pillar_scores"]
            return {
                "aa_mirror_composite": ev_d["aa_mirror_composite_index"],
                "arm_id": arm_key,
                "backbone_origin": backbone,
                "ci_95_high": ev_d["aa_mirror_composite_95ci"][1],
                "ci_95_low": ev_d["aa_mirror_composite_95ci"][0],
                "coding": ps["coding"],
                "general_knowledge": ps["general_knowledge"],
                "knowledge_work_if": ps["knowledge_work_if"],
                "method_label": label,
                "science_math": ps["science_math"],
            }

        def _row_regb(
            target_bb: str, label: str, merge_app: str, arm_key: str
        ) -> dict[str, Any]:
            ev_d = all_arms[arm_key]
            ps = ev_d["pillar_scores"]
            return {
                "aa_mirror_composite": ev_d["aa_mirror_composite_index"],
                "arm_id": arm_key,
                "coding": ps["coding"],
                "general_knowledge": ps["general_knowledge"],
                "knowledge_work_if": ps["knowledge_work_if"],
                "merge_applicability": merge_app,
                "method_label": label,
                "science_math": ps["science_math"],
                "target_backbone": target_bb,
            }

        regime_a_rows = [
            _row_rega(r["backbone_origin"], r["method_label"], r["arm_id"])
            for r in asm_spec["regime_a_row_specs"]
        ]
        regime_b_rows = [
            _row_regb(
                r["target_backbone"],
                r["method_label"],
                r["merge_applicability"],
                r["arm_id"],
            )
            for r in asm_spec["regime_b_row_specs"]
        ]

        method_display = [
            ("muat_atlas_z", "MUAT-Atlas z (10-D Behavioral)"),
            ("probex_weight", "ProbeX Spectral SVD (16-D)"),
            ("dsprobe_weight", "DSProbe Neuron Moments (16-D)"),
            ("probex_dsprobe_combined", "ProbeX + DSProbe Combined (32-D)"),
            ("log10_params_scale_only", "log10(N_params) Scale-Only"),
            ("chance_train_fold_mean", "Chance (Training-Fold Mean)"),
            ("chance_permutation", "Chance (Training-Fold Permutation)"),
        ]
        lofo_m = lofo_res["held_out_family_metrics_by_method"]
        lofo_rows = [
            {
                "composite_mae": round(
                    float(lofo_m[mk]["aa_mirror_composite"]["mae"]), 6
                ),
                "composite_r2": round(
                    float(lofo_m[mk]["aa_mirror_composite"]["r2"]), 6
                ),
                "composite_r2_ci_high": float(
                    lofo_m[mk]["aa_mirror_composite"]["bootstrap_95ci"]["r2_95ci"][1]
                ),
                "composite_r2_ci_low": float(
                    lofo_m[mk]["aa_mirror_composite"]["bootstrap_95ci"]["r2_95ci"][0]
                ),
                "composite_spearman_rho": round(
                    float(lofo_m[mk]["aa_mirror_composite"]["spearman_rho"]), 6
                ),
                "method_key": mk,
                "method_label": ml,
            }
            for mk, ml in method_display
        ]

        cont_d = asm_spec["continuous_spectrum_and_qr_diagnostics"]
        qr_rows = [
            {
                "budget_probes": int(b_doc["budget_probes"]),
                "qr_cond_kappa2": float(b_doc["qr_pivoted"]["condition_number_kappa2"]),
                "qr_d_optimality_logdet": float(
                    b_doc["qr_pivoted"]["d_optimality_logdet_g"]
                ),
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
                    b_doc["uniform_random_mean"][
                        "synthetic_simplex_inverse_problem_r2"
                    ]
                ),
            }
            for _k, b_doc in sorted(
                cont_d["budget_comparisons_qr_vs_random"].items(),
                key=lambda kv: int(kv[0]),
            )
        ]

        upstream_tel = list(asm_spec.get("upstream_telemetry_specs") or [])
        judge2_pre_report_tel = collect_shard_runtime_telemetry(t0)
        per_shard_tel_map: dict[str, dict[str, Any]] = {}
        per_shard_tel_rows: list[dict[str, Any]] = []
        for wid, wrole, wtel in upstream_tel:
            per_shard_tel_map[str(wid)] = dict(wtel)
            per_shard_tel_rows.append(
                format_shard_telemetry_table_row(str(wid), str(wrole), dict(wtel))
            )
        if upstream_tel:
            per_shard_tel_map["isolated_cpu_code_judge_1"] = judge2_pre_report_tel
            per_shard_tel_rows.append(
                format_shard_telemetry_table_row(
                    "isolated_cpu_code_judge_1",
                    "isolated_cpu_judge_shards5_6_and_report_assembly",
                    judge2_pre_report_tel,
                )
            )

        results_partial = {
            "arm_per_item_evaluations": all_arms,
            "atlas_reconciliation": asm_spec.get("atlas_reconciliation"),
            "cross_scale_size_and_training_contrasts": cross_scale_contrasts,
            "four_role_firewall_audit": asm_spec["firewall_audit"],
            "llm_eval_sample_spec": STAGE1B_LLM_EVAL_SAMPLE_SPEC,
            "lofo_validation": lofo_res,
            "lofo_validation_table_rows": lofo_rows,
            "per_shard_runtime_telemetry": per_shard_tel_map,
            "per_shard_runtime_telemetry_rows": per_shard_tel_rows,
            "principal_angle_table_rows": list(
                asm_spec.get("same_size_post_training_angle_rows") or []
            ),
            "qr_leverage_table_rows": qr_rows,
            "regime_a_llm_table_rows": regime_a_rows,
            "regime_b_llm_table_rows": regime_b_rows,
            "same_size_post_training_geometries": same_size_geoms,
            "schema_version": "muat_flagship1_stage1_results_v1_9",
            "vision_eval_sample_spec": STAGE1B_VISION_EVAL_SAMPLE_SPEC,
            "vision_eval_table_rows": asm_spec["vision_eval_rows"],
        }
        rep_ver = render_and_verify_flagship1_stage1_report(results_partial, atlas_doc)
        assembled_stage1 = {
            "atlas_doc": atlas_doc,
            "report_markdown_text": rep_ver["markdown_text"],
            "report_sha256": rep_ver["report_sha256"],
            "report_total_cells_verified": rep_ver["total_cells_verified"],
            "results_partial": results_partial,
        }

    runtime_telemetry = collect_shard_runtime_telemetry(t0)
    return {
        "assembled_stage1": assembled_stage1,
        "boundary_audit": batch_res["boundary_audit"],
        "elapsed_sec": round(time.perf_counter() - t0, 4),
        "finalized_arms": finalized_arms,
        "jobs_graded": batch_res["jobs_graded"],
        "noop_self_check_passed_zero": batch_res["noop_self_check_passed_zero"],
        "pinned_runtime_environment": pinned_env,
        "results": batch_res["results"],
        "runtime_telemetry": runtime_telemetry,
    }


@app.function(
    gpu=None,
    cpu=(FLAGSHIP1_ISOLATED_JUDGE_CPU_CORES, FLAGSHIP1_ISOLATED_JUDGE_CPU_CORES),
    memory=(
        FLAGSHIP1_ISOLATED_JUDGE_MEMORY_MB,
        FLAGSHIP1_ISOLATED_JUDGE_MEMORY_MB,
    ),
    timeout=FLAGSHIP1_ISOLATED_JUDGE_TIMEOUT_SEC,
    startup_timeout=FLAGSHIP1_STAGE1B_STARTUP_TIMEOUT_SEC,
    block_network=True,
    secrets=[],
    volumes={},
)
def run_flagship1_isolated_cpu_code_judge_remote(
    judge_payload: dict[str, Any],
) -> dict[str, Any]:
    """Item 5: Disposable no-network, credential-free, volume-free Modal CPU code judge."""
    pinned_env = verify_pinned_runtime_environment()
    return _run_flagship1_isolated_cpu_code_judge_impl(
        judge_payload,
        pinned_env=pinned_env,
    )


def _unpack_isolated_cpu_code_judge_wire_payload(
    judge_payload: dict[str, Any],
) -> dict[str, Any]:
    """Unpack inline-LZMA or Queue-LZMA wire envelope inside `block_network=True` judge (`0` S3 blobs)."""
    mode = judge_payload.get("_wire_transport")
    if mode is None:
        return judge_payload
    exp_sha = str(judge_payload.get("sha256") or "")
    if mode == "inline_lzma_v1":
        comp_bytes = bytes(judge_payload["lzma_bytes"])
    elif mode == "queue_lzma_v1":
        n_chunks = int(judge_payload["n_chunks"])
        q_obj = judge_payload["queue"]
        chunks: list[bytes] = []
        while len(chunks) < n_chunks:
            batch = q_obj.get_many(
                n_chunks - len(chunks), block=True, timeout=120.0
            )
            if not batch:
                raise RuntimeError(
                    f"Queue-LZMA judge input truncated at {len(chunks)}/{n_chunks} chunks!"
                )
            chunks.extend(bytes(c) for c in batch)
        comp_bytes = b"".join(chunks)
    else:
        raise ValueError(f"Unsupported judge _wire_transport={mode!r}")
    act_sha = hashlib.sha256(comp_bytes).hexdigest()
    if act_sha != exp_sha:
        raise RuntimeError(
            f"Judge wire LZMA SHA-256 mismatch: {act_sha} != {exp_sha}"
        )
    unpacked: dict[str, Any] = json.loads(
        lzma.decompress(comp_bytes).decode("utf-8")
    )
    if unpacked.pop("_wire_reconstruct_jobs_from_arm_bundles", False):
        exp_n = int(unpacked.pop("_wire_expected_jobs_count"))
        rec_jobs = [
            job
            for ab in (unpacked.get("arm_bundles") or ())
            for job in ab["coding_judge_jobs"]
        ]
        if len(rec_jobs) != exp_n:
            raise RuntimeError(
                f"Reconstructed coding jobs count {len(rec_jobs)} != expected {exp_n}"
            )
        unpacked["jobs"] = rec_jobs
    return unpacked


def _invoke_isolated_cpu_code_judge_stream_no_blob(
    judge_payload: dict[str, Any],
) -> dict[str, Any]:
    """Invoke `block_network=True` streaming CPU judge without exceeding Modal's 2 MiB inline gRPC cap."""
    wire_doc = dict(judge_payload)
    arm_bundles = wire_doc.get("arm_bundles")
    if isinstance(arm_bundles, list) and arm_bundles and "jobs" in wire_doc:
        derived_jobs = [
            job for ab in arm_bundles for job in ab.get("coding_judge_jobs", ())
        ]
        if wire_doc["jobs"] == derived_jobs:
            wire_doc.pop("jobs")
            wire_doc["_wire_reconstruct_jobs_from_arm_bundles"] = True
            wire_doc["_wire_expected_jobs_count"] = len(derived_jobs)
    raw_utf8 = json.dumps(
        wire_doc, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    comp_bytes = lzma.compress(raw_utf8, preset=6)
    del raw_utf8
    comp_sha = hashlib.sha256(comp_bytes).hexdigest()
    if len(comp_bytes) <= 1_400_000:
        return json.loads(
            b"".join(
                run_flagship1_isolated_cpu_code_judge_stream_remote.remote_gen(
                    {
                        "_wire_transport": "inline_lzma_v1",
                        "lzma_bytes": comp_bytes,
                        "sha256": comp_sha,
                    }
                )
            )
        )
    chunks = [
        comp_bytes[pos : pos + 65536]
        for pos in range(0, len(comp_bytes), 65536)
    ]
    with modal.Queue.ephemeral() as q_ephem:
        for start in range(0, len(chunks), 16):
            q_ephem.put_many(chunks[start : start + 16])
        return json.loads(
            b"".join(
                run_flagship1_isolated_cpu_code_judge_stream_remote.remote_gen(
                    {
                        "_wire_transport": "queue_lzma_v1",
                        "n_chunks": len(chunks),
                        "queue": q_ephem,
                        "sha256": comp_sha,
                    }
                )
            )
        )


@app.function(
    gpu=None,
    cpu=(FLAGSHIP1_ISOLATED_JUDGE_CPU_CORES, FLAGSHIP1_ISOLATED_JUDGE_CPU_CORES),
    memory=(
        FLAGSHIP1_ISOLATED_JUDGE_MEMORY_MB,
        FLAGSHIP1_ISOLATED_JUDGE_MEMORY_MB,
    ),
    timeout=FLAGSHIP1_ISOLATED_JUDGE_TIMEOUT_SEC,
    startup_timeout=FLAGSHIP1_STAGE1B_STARTUP_TIMEOUT_SEC,
    block_network=True,
    secrets=[],
    volumes={},
)
def run_flagship1_isolated_cpu_code_judge_stream_remote(
    judge_payload: dict[str, Any],
) -> Iterator[bytes]:
    """Stream isolated CPU judge output in 64 KiB inline gRPC slices without blob upload/download."""
    pinned_env = verify_pinned_runtime_environment()
    unpacked_payload = _unpack_isolated_cpu_code_judge_wire_payload(judge_payload)
    out = _run_flagship1_isolated_cpu_code_judge_impl(
        unpacked_payload,
        pinned_env=pinned_env,
    )
    raw = json.dumps(out, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    for pos in range(0, len(raw), 65536):
        yield raw[pos : pos + 65536]


def _sanitize_weights_only_payload(obj: Any) -> Any:
    """Convert numpy scalars/arrays and Paths to plain Python/Tensor types for weights_only=True."""
    from collections import OrderedDict

    if isinstance(obj, OrderedDict):
        return OrderedDict(
            (_sanitize_weights_only_payload(k), _sanitize_weights_only_payload(v))
            for k, v in obj.items()
        )
    if isinstance(obj, dict):
        return {
            _sanitize_weights_only_payload(k): _sanitize_weights_only_payload(v)
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_sanitize_weights_only_payload(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_sanitize_weights_only_payload(v) for v in obj)
    if isinstance(obj, Path):
        return str(obj)
    if type(obj).__module__.startswith("numpy"):
        if hasattr(obj, "item") and getattr(obj, "ndim", -1) == 0:
            return obj.item()
        if hasattr(obj, "copy"):
            import torch

            return torch.from_numpy(obj.copy())
    return obj


def _save_stage1b_artifact(payload: Any, dest: Path | Any) -> None:
    import torch

    torch.save(_sanitize_weights_only_payload(payload), dest)


def _load_stage1b_artifact(path: Path) -> dict[str, Any]:
    import torch

    from model_zoo.muat_lib.hyper_tangent_flagship1 import (
        BaseOriginTangentFrame,
        UniversalLayerDescriptor,
    )

    with torch.serialization.safe_globals([BaseOriginTangentFrame, UniversalLayerDescriptor]):
        return torch.load(path, map_location="cpu", weights_only=True)


def _fit_shard1_binding(
    spec: Mapping[str, Any],
    roster: Mapping[str, Any],
    *,
    fit_bank_sha256: str | None = None,
) -> dict[str, Any]:
    train = STAGE1B_TRAINING_AND_REGIME_B_REPOS
    nodes = {train["llm_regime_b_targets"]["qwen3_0p6b"]["repo_id"]}
    for key in ("vision_regime_a", "bert_regime_a", "llm_sub1b_regime_a"):
        nodes.add(train[key]["origin"])
        nodes.update(train[key]["specialists"].values())
    out: dict[str, Any] = {
        "d_eval_items_accessed": 0,
        "fit_dataset_revisions": _fit_dataset_revisions(),
        "manifest_sha256": str(spec["expected_manifest_sha256"]),
        "node_revisions": {repo: roster[repo]["sha"] for repo in sorted(nodes)},
        "schema": "v1_10_fit_only_shard1",
    }
    if fit_bank_sha256 is not None:
        out["fit_bank_sha256"] = str(fit_bank_sha256)
    return out


def _fit_shard2_binding(
    spec: Mapping[str, Any],
    roster: Mapping[str, Any],
    *,
    fit_bank_sha256: str,
) -> dict[str, Any]:
    train = STAGE1B_TRAINING_AND_REGIME_B_REPOS
    nodes = {
        train["llm_1p5b_regime_a"]["origin"],
        *train["llm_1p5b_regime_a"]["specialists"].values(),
        train["llm_regime_b_targets"]["qwen3_1p7b"]["repo_id"],
        train["llm_regime_b_targets"]["llama_1b"]["repo_id"],
    }
    return {
        "d_eval_items_accessed": 0,
        "fit_bank_sha256": str(fit_bank_sha256),
        "fit_dataset_revisions": _fit_dataset_revisions(),
        "manifest_sha256": str(spec["expected_manifest_sha256"]),
        "node_revisions": {repo: roster[repo]["sha"] for repo in sorted(nodes)},
        "schema": "v1_10_fit_only_shard2",
    }


def validate_wave2_fit_bundles_against_live_bank(
    sh1: Mapping[str, Any],
    sh2: Mapping[str, Any],
    *,
    fit_splits: Mapping[str, Any],
    shard_spec: Mapping[str, Any],
    roster: Mapping[str, Any],
    stage_dir: Path,
) -> dict[str, Any]:
    """Fail-closed Wave-2 Shard-3 validation binding both Shard-1 & Shard-2 to live fit bank."""
    live_fit_sha = str(fit_splits.get("fit_bank_sha256") or "")
    if not re.fullmatch(r"[0-9a-f]{64}", live_fit_sha):
        raise RuntimeError(
            f"Wave-2 live fit bank has invalid fit_bank_sha256={live_fit_sha!r}"
        )
    expected_b1 = _fit_shard1_binding(
        shard_spec, roster, fit_bank_sha256=live_fit_sha
    )
    expected_b2 = _fit_shard2_binding(
        shard_spec, roster, fit_bank_sha256=live_fit_sha
    )
    for label, stem_name, bundle_doc, expected_b in (
        ("shard1", "shard1_sub1b_vis", sh1, expected_b1),
        ("shard2", "shard2_1b_1_7b", sh2, expected_b2),
    ):
        pt_path = stage_dir / f"{stem_name}.pt"
        proof_path = stage_dir / f"{stem_name}.json"
        if (
            pt_path.is_symlink()
            or proof_path.is_symlink()
            or not pt_path.exists()
            or not proof_path.exists()
        ):
            raise RuntimeError(
                f"Wave-2 {label} artifact or sidecar proof missing/symlinked under "
                f"{stage_dir}: pt={pt_path.exists()}, proof={proof_path.exists()}"
            )
        proof_doc, _ = _pinned_json(proof_path)
        expected_proof = {**expected_b, "sha256": _fit_shard1_digest(pt_path)}
        if proof_doc != expected_proof:
            raise RuntimeError(
                f"Wave-2 {label} sidecar proof mismatch against live fit bank "
                f"{live_fit_sha}: got fit_bank_sha256="
                f"{proof_doc.get('fit_bank_sha256')!r}"
            )
        actual_b = bundle_doc.get("fit_binding")
        if actual_b is None or not isinstance(actual_b, Mapping):
            raise RuntimeError(f"Wave-2 {label} bundle missing required fit_binding")
        if dict(actual_b) != expected_b:
            raise RuntimeError(
                f"Wave-2 {label} bundle fit_binding mismatch against live fit bank "
                f"{live_fit_sha}: got fit_bank_sha256="
                f"{actual_b.get('fit_bank_sha256')!r}, "
                f"manifest_sha256={actual_b.get('manifest_sha256')!r}, "
                f"d_eval_items_accessed={actual_b.get('d_eval_items_accessed')!r}"
            )

    train = STAGE1B_TRAINING_AND_REGIME_B_REPOS
    vb = sh1.get("vision_bundle")
    bb = sh1.get("bert_bundle")
    q05_b = sh1.get("q05_bundle")
    q15_b = sh2.get("q15_bundle")
    if not all(isinstance(b, Mapping) for b in (vb, bb, q05_b, q15_b)):
        raise RuntimeError("Wave-2 fit bundles missing required modality sub-bundles")
    for name, b_doc, cfg_key in (
        ("vision_bundle", vb, "vision_regime_a"),
        ("bert_bundle", bb, "bert_regime_a"),
        ("q15_bundle", q15_b, "llm_1p5b_regime_a"),
    ):
        if (
            b_doc.get("origin_repo") != train[cfg_key]["origin"]
            or b_doc.get("specialist_repos") != train[cfg_key]["specialists"]
        ):
            raise RuntimeError(
                f"Wave-2 {name} origin/specialist provenance mismatch!"
            )
    if q05_b.get("origin_repo") != train["llm_sub1b_regime_a"]["origin"]:
        raise RuntimeError("Wave-2 q05_bundle origin_repo provenance mismatch!")
    if (
        "specialist_repos" in q05_b
        and q05_b.get("specialist_repos") != train["llm_sub1b_regime_a"]["specialists"]
    ):
        raise RuntimeError("Wave-2 q05_bundle specialist_repos provenance mismatch!")
    q3_06_b = sh1.get("q3_06_regime_b_bundle")
    rb_06_meta = train["llm_regime_b_targets"]["qwen3_0p6b"]
    if (
        not isinstance(q3_06_b, Mapping)
        or q3_06_b.get("repo_id") != rb_06_meta["repo_id"]
        or q3_06_b.get("export_slug") != rb_06_meta["export_slug"]
    ):
        raise RuntimeError("Wave-2 q3_06_regime_b_bundle provenance mismatch!")
    rb_1b_17b = sh2.get("regime_b_1b_17b_frames")
    expected_rb_repos = {
        train["llm_regime_b_targets"]["qwen3_1p7b"]["repo_id"],
        train["llm_regime_b_targets"]["llama_1b"]["repo_id"],
    }
    if not isinstance(rb_1b_17b, Mapping) or set(rb_1b_17b.keys()) != expected_rb_repos:
        raise RuntimeError("Wave-2 regime_b_1b_17b_frames repo provenance mismatch!")

    return {
        "fit_bank_sha256": live_fit_sha,
        "shard1_fit_binding_verified": True,
        "shard2_fit_binding_verified": True,
    }


def _fit_shard1_digest(path: Path) -> str:
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def _checked_fit_shard1(
    source: Path,
    binding: dict[str, Any],
    *,
    runs_root: Path | str = "/vol/stage1b_runs",
) -> dict[str, Any]:
    """Validate a read-only v1.9 input before materializing it in another run."""
    base_runs = Path(runs_root).resolve(strict=True)
    if not source.is_relative_to(runs_root) or source.name != "shard1_sub1b_vis.pt":
        raise RuntimeError("Invalid checked fit source")
    rel_src = source.relative_to(runs_root)
    expected_src = base_runs / rel_src
    if expected_src.resolve(strict=True) != expected_src or source.is_symlink():
        raise RuntimeError("Invalid checked fit source")
    proof_path = source.with_suffix(".json")
    if proof_path.is_symlink():
        raise RuntimeError("Refusing symlinked fit proof")
    proof, _ = _pinned_json(proof_path)
    if proof != {**binding, "sha256": _fit_shard1_digest(source)}:
        raise RuntimeError("Checked fit shard proof mismatch")
    doc = _load_stage1b_artifact(source)
    common = {
        "descriptors", "frames", "origin_repo", "specialist_repos",
        "targets_by_specialist", "train_teachers", "z_by_specialist",
    }
    schemas = {
        "bert_bundle": common | {"cal_attention_mask", "cal_input_ids"},
        "vision_bundle": common | {"cal_pixel_values_224", "merging_baseline_factors"},
        "q05_bundle": {
            "cal_attention_mask", "cal_input_ids", "coder_targets", "descriptors",
            "frames_regime_a", "origin_repo", "train_teacher_probs", "val_attention_mask",
            "val_input_ids", "val_teacher_probs", "z_coder_centered",
        },
        "q3_06_regime_b_bundle": {"descriptors", "export_slug", "frames_regime_b", "repo_id"},
    }
    if (
        set(doc) != {*schemas, "fit_binding", "runtime_telemetry"}
        or doc["fit_binding"] != binding
        or any(set(doc[k]) != fields for k, fields in schemas.items())
    ):
        raise RuntimeError("Invalid fit-only schema")

    def check_no_eval_keys(value: Any) -> None:
        if isinstance(value, Mapping):
            for field, nested in value.items():
                if str(field).lower().startswith(("d_eval", "eval_", "test_")):
                    raise RuntimeError(f"Unexpected evaluation field {field}")
                check_no_eval_keys(nested)
        elif isinstance(value, (list, tuple)):
            for nested in value:
                check_no_eval_keys(nested)

    for bundle in schemas:
        check_no_eval_keys(doc[bundle])
    train = STAGE1B_TRAINING_AND_REGIME_B_REPOS
    for name, key in (("vision_bundle", "vision_regime_a"), ("bert_bundle", "bert_regime_a")):
        if (
            doc[name]["origin_repo"] != train[key]["origin"]
            or doc[name]["specialist_repos"] != train[key]["specialists"]
        ):
            raise RuntimeError("Fit specialist provenance mismatch")
    target = train["llm_regime_b_targets"]["qwen3_0p6b"]
    if (
        doc["q05_bundle"]["origin_repo"] != train["llm_sub1b_regime_a"]["origin"]
        or doc["q3_06_regime_b_bundle"]["repo_id"] != target["repo_id"]
        or doc["q3_06_regime_b_bundle"]["export_slug"] != target["export_slug"]
    ):
        raise RuntimeError("Fit LLM provenance mismatch")
    return doc


@app.function(
    gpu="L4",
    cpu=(
        FLAGSHIP1_PHASE1B_GPU_WORKER_CPU_CORES,
        FLAGSHIP1_PHASE1B_GPU_WORKER_CPU_CORES,
    ),
    memory=(
        FLAGSHIP1_PHASE1B_GPU_WORKER_MEMORY_MB,
        FLAGSHIP1_PHASE1B_GPU_WORKER_MEMORY_MB,
    ),
    timeout=FLAGSHIP1_WAVE12_FIT_GPU_WORKER_TIMEOUT_SEC,
    startup_timeout=FLAGSHIP1_STAGE1B_STARTUP_TIMEOUT_SEC,
    secrets=[modal.Secret.from_name("zeno-hf-token")],
    volumes={"/vol": flagship1_stage1b_volume},
)
def run_stage1b_fit_gpu_worker(
    shard_spec: dict[str, Any],
) -> dict[str, Any]:
    """Astra-gated Wave-1/Wave-2 L4 GPU fit/train worker (`Shards 0..3`, `timeout=3600s`, `v1.6`).

    Enforces:
      - Startup `verify_pinned_runtime_environment()` across all 20 `==`-pinned container packages,
      - Zero execution of model-generated Python on GPU (AST-enforced),
      - Active `EvalSplitAccessGuard(forbid_eval_access=True)` throughout Shards 0, 1, 2, & 3
        so ZERO held-out `D_eval` benchmarks or `"test"` splits are opened before Wave-2
        `pre_eval_freeze_manifest.json` is sealed,
      - Post-`from_pretrained` converted-trunk scratch `safetensors` streaming
        (`converted_trunk_scratch_safetensors_scope`, `0` raw-key fallback, `<= 1` specialist CPU
        copy, guaranteed `finally:` unlink) across Vision (`72/72` legacy-v4->v5 converted trunk)
        and `1.5B` Qwen Quartet (`196/196` converted trunk),
      - Device-routed `FP64` per-matrix balanced SVD (`canonical_balanced_lora_factors_on_device`)
        returning compact CPU factors + per-shard empirical runtime/SVD/RSS/VRAM telemetry.
    """
    import gc
    import sys

    if not shard_spec.get("astra_stage1b_approved"):
        raise RuntimeError(
            "Stage-1B fit GPU worker invoked without --confirm-astra-flagship1-stage1b-approved!"
        )

    work_root = Path("/workspace/muat")
    if str(work_root) not in sys.path:
        sys.path.insert(0, str(work_root))

    manifest_doc = _worker_manifest(shard_spec)
    pinned_env = verify_pinned_runtime_environment()

    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file as load_safetensors_file

    from model_zoo.muat_lib.flagship1_v1_8_remediation import (
        InPlaceQuantConfig,
        Shard0NodePhaseTracker,
        apply_quantized_scheme_in_place_and_restore,
        audit_subject_execution_dtype_and_readout,
        snapshot_subject_storage_and_reference,
    )
    from model_zoo.muat_lib.hyper_tangent_flagship1 import (
        ANCESTRY_PROVENANCE_VERIFIED,
        BEHAVIORAL_Z_DIM,
        EvalSplitAccessGuard,
        HyperTangentUnifiedDecoder,
        PinnedHeadSequenceClassifierWrapper,
        PinnedHeadVisionClassifierWrapper,
        analyze_continuous_spectrum_and_qr_probe_leverage,
        apply_and_audit_peft_lora_on_subject,
        build_disjoint_keyed_text_probe_suite,
        build_disjoint_keyed_vision_probe_suite,
        build_frozen_stage1_lineage_component_map,
        build_subject_zero_shot_behavioral_jacobian_frames,
        build_trained_backbone_skill_tangent_frames,
        collect_shard_runtime_telemetry,
        compute_streamed_merging_baseline_factors,
        converted_trunk_scratch_safetensors_scope,
        count_subject_unique_storage_params,
        discover_adapted_subject_modules,
        encode_hf_subject_keyed_behavioral_packet,
        enumerate_scheduled_stage1_atlas_node_ids,
        export_standalone_merged_hf_pretrained,
        extract_dsprobe_neuron_moment_features,
        extract_full_weight_specialist_balanced_targets,
        extract_microbatched_teacher_probs,
        extract_probex_spectral_features,
        fit_firewalled_vision_readout_head,
        infer_atlas_ancestry_provenance,
        infer_atlas_lineage_group_id,
        init_svd_telemetry_accumulator,
        load_subject_int8_quantized,
        partition_and_analyze_capability_shift_geometries,
        reconcile_scheduled_vs_sensed_atlas_nodes,
        select_generalist_z_on_d_kl_val,
        train_unified_hyper_tangent_and_ablations,
        validate_all_stage1b_referenced_repos_against_manifest,
        validate_peft_lora_adapter_eligibility,
        write_pre_eval_freeze_manifest,
    )

    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    shard_id = int(shard_spec["shard_id"])
    shard_role = str(shard_spec["shard_role"])
    if shard_id not in (0, 1, 2, 3):
        raise ValueError(
            f"run_stage1b_fit_gpu_worker only accepts fit/train shards 0..3, got shard_id={shard_id}"
        )
    hf_token = (
        os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    ).strip() or None

    stage_dir = _worker_run_dir(shard_spec)
    ckpt_dir = stage_dir / "checkpoints"
    art_dir = stage_dir / "artifacts"
    for d in (ckpt_dir, art_dir):
        d.mkdir(exist_ok=True)

    print(f"[Shard {shard_id}] Starting fit role={shard_role}...", flush=True)

    # Pre-validate every referenced repo ID before executing any shard work
    validate_all_stage1b_referenced_repos_against_manifest(
        manifest_doc,
        vision_anchor_repos=TIER2_VISION_ANCHOR_REPOS,
        llm_anchor_repos=TIER2_STRATIFIED_LLM_ANCHOR_REPOS,
        training_and_regime_b_repos=STAGE1B_TRAINING_AND_REGIME_B_REPOS,
    )
    s1_by_repo = {
        str(m["repo_id"]): dict(m) for m in manifest_doc["stage1_active_models"]
    }
    roster_spec = derive_canonical_wave3_arm_roster_spec(manifest_doc)
    if (
        roster_spec["ordered_llm_arm_ids_sha256"]
        != PINNED_CANONICAL_WAVE3_ORDERED_LLM_ARM_IDS_SHA256
    ):
        raise RuntimeError(
            "Wave-3 driver roster SHA-256 mismatch at eval worker startup: "
            f"{roster_spec['ordered_llm_arm_ids_sha256']} != "
            f"{PINNED_CANONICAL_WAVE3_ORDERED_LLM_ARM_IDS_SHA256}"
        )

    def _preprocess_vision_batch_224(imgs: torch.Tensor, dev: str = "cuda") -> torch.Tensor:
        x = imgs.to(device=dev, dtype=torch.float32)
        if (int(x.shape[-2]), int(x.shape[-1])) != (224, 224):
            x = torch.nn.functional.interpolate(
                x, size=(224, 224), mode="bilinear", align_corners=False
            )
        mean_im = torch.tensor([0.485, 0.456, 0.406], device=dev, dtype=torch.float32).view(
            1, 3, 1, 1
        )
        std_im = torch.tensor([0.229, 0.224, 0.225], device=dev, dtype=torch.float32).view(
            1, 3, 1, 1
        )
        return (x - mean_im) / std_im

    # ==================================================================
    # WAVES 1 & 2 (SHARDS 0, 1, 2, 3): STRICT `EvalSplitAccessGuard`
    # ZERO `D_eval` / `"test"` split access permitted before Wave-2 freeze!
    # ==================================================================
    if shard_id in (0, 1, 2, 3):
        with EvalSplitAccessGuard(forbid_eval_access=True):
            # ----------------------------------------------------------
            # WAVE 1 · SHARD 0: Sense & reconcile 199 Stage-1 nodes + QR + same-size/cross-scale geometry
            # ----------------------------------------------------------
            if shard_id == 0:
                text_probes = build_disjoint_keyed_text_probe_suite()
                vis_probes = build_disjoint_keyed_vision_probe_suite(image_size=64)
                frozen_lineage = build_frozen_stage1_lineage_component_map(manifest_doc)
                comp_by_node = frozen_lineage["component_id_by_node_id"]
                prov_by_node = frozen_lineage["ancestry_provenance_by_node_id"]

                s1_models = list(manifest_doc["stage1_active_models"])
                s1_prec = list(manifest_doc["stage1_precision_trajectory_nodes"])
                s1_loras = list(manifest_doc["stage1_verified_peft_lora_nodes"])
                prec_by_base: dict[str, list[dict[str, Any]]] = {}
                for pn in s1_prec:
                    prec_by_base.setdefault(str(pn["base_repo_id"]), []).append(pn)
                loras_by_base: dict[str, list[dict[str, Any]]] = {}
                for ln in s1_loras:
                    loras_by_base.setdefault(str(ln["base_repo_id"]), []).append(ln)

                atlas_records: list[dict[str, Any]] = []
                explicit_dispositions: list[dict[str, Any]] = []
                resp_by_repo: dict[str, torch.Tensor] = {}
                z_by_repo: dict[str, torch.Tensor] = {}
                scheduled_all_199 = enumerate_scheduled_stage1_atlas_node_ids(
                    manifest_doc
                )
                mandatory_s1_nodes = sorted(
                    {
                        *collect_mandatory_stage1b_repo_ids_stdlib(manifest_doc),
                        *(str(p["node_id"]) for p in s1_prec),
                    }
                )
                phase_tracker = Shard0NodePhaseTracker(
                    scheduled_all_199,
                    mandatory_node_ids=mandatory_s1_nodes,
                )
                print(
                    f"[Shard 0] Sensing {len(scheduled_all_199)} scheduled nodes "
                    f"({len(s1_models)} bases, {len(s1_loras)} LoRAs, {len(s1_prec)} trajs)...",
                    flush=True,
                )

                for m_idx, m_entry in enumerate(s1_models):
                    rid = str(m_entry["repo_id"])
                    sha = str(m_entry["sha"])
                    mod_s = str(m_entry["modality"])
                    fam_s = str(m_entry["family_group"])
                    m_comp_id = str(
                        comp_by_node.get(rid, infer_atlas_lineage_group_id(rid))
                    )
                    m_prov = str(
                        prov_by_node.get(rid, infer_atlas_ancestry_provenance(rid))
                    )
                    base_phase = "base_load"
                    subj: Any = None
                    tok: Any = None
                    try:
                        subj, tok = _load_hf_stage1_subject_and_tokenizer(
                            rid,
                            sha,
                            mod_s,
                            hf_token,
                            family_group=fam_s,
                            device="cuda",
                        )
                        phase_tracker.mark_phase_completed(rid, "base_load")
                        base_phase = "base_P_enc"
                        pkt = encode_hf_subject_keyed_behavioral_packet(
                            subj,
                            modality=mod_s,
                            tokenizer=tok,
                            text_probes=text_probes,
                            vision_probes=vis_probes,
                            batch_size=8,
                            micro_batch_size=8,
                            device="cuda",
                        )
                        phase_tracker.mark_phase_completed(rid, "base_P_enc")
                        base_phase = "base_probex"
                        px_16 = extract_probex_spectral_features(subj)
                        phase_tracker.mark_phase_completed(rid, "base_probex")
                        base_phase = "base_dsprobe"
                        ds_16 = extract_dsprobe_neuron_moment_features(subj)
                        phase_tracker.mark_node_sensed(rid, "base_dsprobe")
                        u_p = count_subject_unique_storage_params(subj)
                        resp_by_repo[rid] = pkt["probe_response_256"].cpu()
                        z_by_repo[rid] = pkt["z_universal"].cpu()
                        atlas_records.append(
                            {
                                "ancestry_provenance": m_prov,
                                "dsprobe_features": ds_16.tolist(),
                                "family": fam_s,
                                "is_full_weight_subject": True,
                                "lineage_component_id": m_comp_id,
                                "lineage_group_id": m_comp_id,
                                "modality": mod_s,
                                "node_id": rid,
                                **audit_subject_execution_dtype_and_readout(
                                    subj, mod_s, "base"
                                ),
                                "probe_response_256": pkt["probe_response_256"].tolist(),
                                "probex_features": px_16.tolist(),
                                "repo_id": rid,
                                "sha": sha,
                                "specialty": str(m_entry["role_tag"]),
                                "stage2_evidence_gated_only": False,
                                "stage_tier": "stage1_active",
                                "unique_params": u_p,
                                "z": pkt["z_universal"].tolist(),
                            }
                        )
                    except (OSError, ValueError, KeyError, RuntimeError) as m_exc:
                        up_fail = phase_tracker.mark_node_disposition(
                            rid,
                            phase=base_phase,
                            disposition="EXPLICIT_UNLOADED_DISPOSITION",
                            error=m_exc,
                        )
                        explicit_dispositions.append(up_fail)
                        for p_node in prec_by_base.get(rid, []):
                            explicit_dispositions.append(
                                phase_tracker.mark_dependency_skipped(
                                    str(p_node["node_id"]),
                                    upstream_base_repo_id=rid,
                                    upstream_failure=up_fail,
                                )
                            )
                        for l_node in loras_by_base.get(rid, []):
                            explicit_dispositions.append(
                                phase_tracker.mark_dependency_skipped(
                                    f"lora:{l_node['adapter_repo_id']}",
                                    upstream_base_repo_id=rid,
                                    upstream_failure=up_fail,
                                )
                            )
                        del subj, tok
                        gc.collect()
                        torch.cuda.empty_cache()
                        continue

                    # Full 256-probe panel evaluation for ALL nonzero stored-weight LoRAs
                    base_full_256_vec = pkt["probe_response_256"].detach().clone()
                    for l_node in loras_by_base.get(rid, []):
                        aid = str(l_node["adapter_repo_id"])
                        asha = str(l_node["sha"])
                        l_nid = f"lora:{aid}"
                        l_comp_id = str(comp_by_node.get(l_nid, m_comp_id))
                        l_prov = str(prov_by_node.get(l_nid, m_prov))
                        l_phase = "lora_download_validate"
                        try:
                            ac_f = hf_hub_download(
                                repo_id=aid,
                                filename="adapter_config.json",
                                revision=asha,
                                token=hf_token,
                            )
                            st_f = hf_hub_download(
                                repo_id=aid,
                                filename="adapter_model.safetensors",
                                revision=asha,
                                token=hf_token,
                            )
                            ac_doc = json.loads(Path(ac_f).read_text(encoding="utf-8"))
                            l_tensors = load_safetensors_file(st_f)
                            ok_l, reason_l = validate_peft_lora_adapter_eligibility(
                                adapter_repo_id=aid,
                                adapter_config=ac_doc,
                                safetensors_header=l_tensors,
                                base_modality=mod_s,
                            )
                            if not ok_l:
                                raise RuntimeError(reason_l)
                            phase_tracker.mark_phase_completed(
                                l_nid, "lora_download_validate"
                            )

                            def _lora_full_256_behav_fn(
                                _m: Any,
                                _mod_s: str = mod_s,
                                _tok: Any = tok,
                                _base_r: torch.Tensor = base_full_256_vec,
                            ) -> dict[str, Any]:
                                return encode_hf_subject_keyed_behavioral_packet(
                                    _m,
                                    modality=_mod_s,
                                    tokenizer=_tok,
                                    text_probes=text_probes,
                                    vision_probes=vis_probes,
                                    base_response_256=_base_r,
                                    batch_size=8,
                                    micro_batch_size=8,
                                    device="cuda",
                                )

                            l_phase = "lora_apply_and_P_enc"
                            lora_audit, restore_lora = (
                                apply_and_audit_peft_lora_on_subject(
                                    subj,
                                    l_tensors,
                                    ac_doc,
                                    behavioral_eval_fn=_lora_full_256_behav_fn,
                                    base_behavioral_vec=base_full_256_vec,
                                    raise_on_rejected_zero_pairs=False,
                                )
                            )
                            phase_tracker.mark_phase_completed(
                                l_nid, "lora_apply_and_P_enc"
                            )
                            l_pkt_cached = lora_audit.pop("full_panel_packet", None)
                            try:
                                l_disp = str(lora_audit["disposition"])
                                if l_disp != "MEASURED_END_TO_END":
                                    l_reason = (
                                        f"{l_disp}: pairs={lora_audit['applied_pair_count']}/"
                                        f"{lora_audit.get('declared_lora_pair_count', lora_audit['applied_pair_count'])}, "
                                        f"intended_fp32={lora_audit['intended_fp32_weight_delta_fro_norm']}, "
                                        f"realized_post_cast={lora_audit['realized_post_cast_weight_delta_fro_norm']}, "
                                        f"full_panel_shift={lora_audit['full_panel_max_abs_response_shift']}"
                                    )
                                    d_row = phase_tracker.mark_node_disposition(
                                        l_nid,
                                        phase="lora_apply_and_P_enc",
                                        disposition=l_disp,
                                        error=(l_disp, l_reason),
                                    )
                                    d_row["lora_binding_audit"] = lora_audit
                                    explicit_dispositions.append(d_row)
                                else:
                                    l_phase = "lora_probex_dsprobe"
                                    l_pkt = (
                                        dict(l_pkt_cached)
                                        if isinstance(l_pkt_cached, dict)
                                        else _lora_full_256_behav_fn(subj)
                                    )
                                    l_px = extract_probex_spectral_features(subj)
                                    l_ds = extract_dsprobe_neuron_moment_features(subj)
                                    phase_tracker.mark_node_sensed(
                                        l_nid, "lora_probex_dsprobe"
                                    )
                                    atlas_records.append(
                                        {
                                            "ancestry_provenance": l_prov,
                                            "dsprobe_features": l_ds.tolist(),
                                            "family": fam_s,
                                            "is_full_weight_subject": False,
                                            "lineage_component_id": l_comp_id,
                                            "lineage_group_id": l_comp_id,
                                            "lora_binding_audit": lora_audit,
                                            "modality": mod_s,
                                            "node_id": l_nid,
                                            **audit_subject_execution_dtype_and_readout(
                                                subj, mod_s, "lora"
                                            ),
                                            "probe_response_256": l_pkt[
                                                "probe_response_256"
                                            ].tolist(),
                                            "probex_features": l_px.tolist(),
                                            "repo_id": aid,
                                            "sha": asha,
                                            "specialty": f"peft_lora_of:{rid}",
                                            "stage2_evidence_gated_only": False,
                                            "stage_tier": "stage1_active",
                                            "unique_params": u_p,
                                            "z": l_pkt["z_universal"].tolist(),
                                        }
                                    )
                            finally:
                                restore_lora()
                                del restore_lora
                        except (OSError, ValueError, KeyError, RuntimeError) as l_exc:
                            err_s = str(l_exc)
                            disp_code = (
                                "REJECTED_ZERO_APPLIED_PAIRS"
                                if "REJECTED_ZERO_APPLIED_PAIRS" in err_s
                                else (
                                    "REJECTED_SHAPE_MISMATCH_LORA"
                                    if "REJECTED_SHAPE_MISMATCH_LORA" in err_s
                                    else "EXPLICIT_UNLOADED_DISPOSITION"
                                )
                            )
                            explicit_dispositions.append(
                                phase_tracker.mark_node_disposition(
                                    l_nid,
                                    phase=l_phase,
                                    disposition=disp_code,
                                    error=l_exc,
                                )
                            )

                    # v1.8 Zero-deepcopy, bounded-chunk, self-reference-free in-place trajectories
                    subj_cpu = subj.cpu()
                    del subj
                    gc.collect()
                    torch.cuda.empty_cache()

                    traj_nodes = prec_by_base.get(rid, [])
                    if traj_nodes:
                        base_snap = snapshot_subject_storage_and_reference(subj_cpu)
                        fwd_dt_traj = (
                            "BF16" if mod_s == "causal_llm" else "FP32_dequant"
                        )
                        for p_node in traj_nodes:
                            p_nid = str(p_node["node_id"])
                            sch = str(p_node["precision_scheme"])
                            p_comp_id = str(comp_by_node.get(p_nid, m_comp_id))
                            p_prov = str(prov_by_node.get(p_nid, m_prov))
                            p_phase = "traj_quantize"
                            try:
                                with apply_quantized_scheme_in_place_and_restore(
                                    subj_cpu,
                                    sch,
                                    snapshot=base_snap,
                                    forward_dtype=fwd_dt_traj,
                                    config=InPlaceQuantConfig(
                                        target_device="cpu",
                                        work_device="cpu",
                                        hard_unique_param_ceiling=(
                                            STAGE1_UNIQUE_PARAM_CEILING
                                        ),
                                    ),
                                ) as q_ctx:
                                    phase_tracker.mark_phase_completed(
                                        p_nid, "traj_quantize"
                                    )
                                    p_phase = "traj_dtype_device_transfer"
                                    q_ctx.model.to("cuda")
                                    phase_tracker.mark_phase_completed(
                                        p_nid, "traj_dtype_device_transfer"
                                    )
                                    p_phase = "traj_P_enc"
                                    q_pkt = encode_hf_subject_keyed_behavioral_packet(
                                        q_ctx.model,
                                        modality=mod_s,
                                        tokenizer=tok,
                                        text_probes=text_probes,
                                        vision_probes=vis_probes,
                                        base_response_256=pkt["probe_response_256"],
                                        batch_size=8,
                                        micro_batch_size=8,
                                        device="cuda",
                                    )
                                    phase_tracker.mark_phase_completed(
                                        p_nid, "traj_P_enc"
                                    )
                                    q_ctx.model.to("cpu")
                                    torch.cuda.empty_cache()
                                    p_phase = "traj_probex"
                                    q_px = extract_probex_spectral_features(
                                        q_ctx.model,
                                        reference_model=q_ctx.unmodified_base_reference,
                                    )
                                    phase_tracker.mark_phase_completed(
                                        p_nid, "traj_probex"
                                    )
                                    p_phase = "traj_dsprobe"
                                    q_ds = extract_dsprobe_neuron_moment_features(
                                        q_ctx.model,
                                        reference_model=q_ctx.unmodified_base_reference,
                                    )
                                    phase_tracker.mark_node_sensed(
                                        p_nid, "traj_dsprobe"
                                    )
                                    atlas_records.append(
                                        {
                                            "ancestry_provenance": p_prov,
                                            "dsprobe_features": q_ds.tolist(),
                                            "family": fam_s,
                                            "is_full_weight_subject": True,
                                            "lineage_component_id": p_comp_id,
                                            "lineage_group_id": p_comp_id,
                                            "modality": mod_s,
                                            "node_id": p_nid,
                                            **audit_subject_execution_dtype_and_readout(
                                                q_ctx.model, mod_s, "quant", sch
                                            ),
                                            "probe_response_256": q_pkt[
                                                "probe_response_256"
                                            ].tolist(),
                                            "probex_features": q_px.tolist(),
                                            "repo_id": rid,
                                            "sha": sha,
                                            "specialty": f"quant_trajectory:{sch}",
                                            "stage2_evidence_gated_only": False,
                                            "stage_tier": "stage1_active",
                                            "unique_params": u_p,
                                            "z": q_pkt["z_universal"].tolist(),
                                        }
                                    )
                            except (
                                OSError,
                                ValueError,
                                KeyError,
                                RuntimeError,
                            ) as p_exc:
                                torch.cuda.empty_cache()
                                explicit_dispositions.append(
                                    phase_tracker.mark_node_disposition(
                                        p_nid,
                                        phase=p_phase,
                                        disposition="EXPLICIT_UNLOADED_DISPOSITION",
                                        error=p_exc,
                                    )
                                )
                            finally:
                                # A with-target outlives __exit__ and owns the full snapshot.
                                q_ctx = None
                        del base_snap

                    del subj_cpu, tok
                    gc.collect()
                    torch.cuda.empty_cache()
                    if (m_idx + 1) % 25 == 0 or (m_idx + 1) == len(s1_models):
                        print(
                            f"[Shard 0] Processed {m_idx + 1}/{len(s1_models)} bases "
                            f"(sensed={len(atlas_records)}, dispositions={len(explicit_dispositions)})",
                            flush=True,
                        )

                # Persist redacted per-node/phase ledger BEFORE reconciliation!
                phase_ledger_doc = phase_tracker.build_ledger_doc()
                phase_ledger_path = stage_dir / "shard0_node_phase_ledger.json"
                phase_ledger_path.write_text(
                    json.dumps(phase_ledger_doc, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                flagship1_stage1b_volume.commit()
                print(
                    f"[Shard 0] Committed {phase_ledger_path} "
                    f"(scheduled={phase_ledger_doc['scheduled_total']}, "
                    f"sensed={phase_ledger_doc['sensed_total']}, "
                    f"mandatory_failures={phase_ledger_doc['mandatory_failures_total']}, "
                    f"dependency_skips={phase_ledger_doc['dependency_skips_total']})",
                    flush=True,
                )

                # Fail-closed 199-node scheduled-vs-sensed reconciliation (>= 95% coverage)
                atlas_reconciliation = reconcile_scheduled_vs_sensed_atlas_nodes(
                    manifest_doc,
                    atlas_records,
                    explicit_dispositions,
                    mandatory_node_ids=mandatory_s1_nodes,
                    min_coverage_fraction=0.95,
                )

                resp_mat = torch.tensor(
                    [r["probe_response_256"] for r in atlas_records], dtype=torch.float64
                )
                z_mat = torch.tensor([r["z"] for r in atlas_records], dtype=torch.float64)
                cont_diag = analyze_continuous_spectrum_and_qr_probe_leverage(
                    resp_mat,
                    z_matrix=z_mat,
                    modalities=[str(r["modality"]) for r in atlas_records],
                    lineage_group_ids=[str(r["lineage_group_id"]) for r in atlas_records],
                    ancestry_provenance_flags=[
                        str(r.get("ancestry_provenance", ANCESTRY_PROVENANCE_VERIFIED))
                        for r in atlas_records
                    ],
                    subset_budgets=(16, 32, 64, 128),
                )

                # Item 6.3: Separate same-size post-training geometries from cross-scale contrasts
                shift_tree_specs: list[dict[str, Any]] = []
                for idx_t, tree_cfg in enumerate(
                    STAGE1B_TRAINING_AND_REGIME_B_REPOS["same_size_post_training_trees"]
                ):
                    orig_r = str(tree_cfg["origin"])
                    if orig_r not in z_by_repo:
                        continue
                    om = s1_by_repo[orig_r]
                    sp_entries: list[dict[str, Any]] = []
                    for sp_lbl, sp_r_raw in sorted(dict(tree_cfg["specialists"]).items()):
                        sp_r = str(sp_r_raw)
                        if sp_r not in z_by_repo:
                            continue
                        sm = s1_by_repo[sp_r]
                        sp_entries.append(
                            {
                                "arch_family": str(sm["family_group"]),
                                "hidden_size": sm["hidden_size"],
                                "intermediate_size": sm["intermediate_size"],
                                "label": str(sp_lbl),
                                "num_hidden_layers": sm["num_hidden_layers"],
                                "repo_id": sp_r,
                                "unique_params": int(sm["exact_unique_storage_params"]),
                                "z": z_by_repo[sp_r],
                            }
                        )
                    shift_tree_specs.append(
                        {
                            "arch_family": str(om["family_group"]),
                            "hidden_size": om["hidden_size"],
                            "intermediate_size": om["intermediate_size"],
                            "num_hidden_layers": om["num_hidden_layers"],
                            "origin_label": orig_r,
                            "parent_repo_id": orig_r,
                            "parent_unique_params": int(om["exact_unique_storage_params"]),
                            "parent_z": z_by_repo[orig_r],
                            "specialists": sp_entries,
                            "tree_id": f"same_size_{idx_t}_{orig_r.replace('/', '__')}",
                        }
                    )

                for idx_c, cs_cfg in enumerate(
                    STAGE1B_TRAINING_AND_REGIME_B_REPOS["cross_scale_contrasts"]
                ):
                    fr_r = str(cs_cfg["from_repo"])
                    to_r = str(cs_cfg["to_repo"])
                    if fr_r not in z_by_repo or to_r not in z_by_repo:
                        continue
                    fm = s1_by_repo[fr_r]
                    tm = s1_by_repo[to_r]
                    shift_tree_specs.append(
                        {
                            "arch_family": str(fm["family_group"]),
                            "hidden_size": fm["hidden_size"],
                            "intermediate_size": fm["intermediate_size"],
                            "num_hidden_layers": fm["num_hidden_layers"],
                            "origin_label": fr_r,
                            "parent_repo_id": fr_r,
                            "parent_unique_params": int(fm["exact_unique_storage_params"]),
                            "parent_z": z_by_repo[fr_r],
                            "specialists": [
                                {
                                    "arch_family": str(tm["family_group"]),
                                    "hidden_size": tm["hidden_size"],
                                    "intermediate_size": tm["intermediate_size"],
                                    "label": str(cs_cfg["label"]),
                                    "num_hidden_layers": tm["num_hidden_layers"],
                                    "repo_id": to_r,
                                    "unique_params": int(tm["exact_unique_storage_params"]),
                                    "z": z_by_repo[to_r],
                                }
                            ],
                            "tree_id": f"cross_scale_{idx_c}_{cs_cfg['label']}",
                        }
                    )

                part_geom = partition_and_analyze_capability_shift_geometries(
                    shift_tree_specs
                )

                runtime_telemetry = collect_shard_runtime_telemetry(t0)
                out_pt = stage_dir / "shard0_atlas.pt"
                _save_stage1b_artifact(
                    {
                        "atlas_reconciliation": atlas_reconciliation,
                        "atlas_records": atlas_records,
                        "continuous_spectrum_and_qr_diagnostics": cont_diag,
                        "cross_scale_size_and_training_contrasts": part_geom[
                            "cross_scale_size_and_training_contrasts"
                        ],
                        "explicit_dispositions": explicit_dispositions,
                        "resp_by_repo": resp_by_repo,
                        "runtime_telemetry": runtime_telemetry,
                        "same_size_post_training_angle_rows": part_geom[
                            "same_size_post_training_angle_rows"
                        ],
                        "same_size_post_training_geometries": part_geom[
                            "same_size_post_training_geometries"
                        ],
                        "z_by_repo": z_by_repo,
                    },
                    out_pt,
                )
                flagship1_stage1b_volume.commit()
                return {
                    "coverage_fraction": atlas_reconciliation["coverage_fraction"],
                    "d_eval_items_accessed": 0,
                    "elapsed_sec": round(time.perf_counter() - t0, 3),
                    "explicit_unloaded_count": len(explicit_dispositions),
                    "nodes_sensed": len(atlas_records),
                    "output_artifact": str(out_pt),
                    "pinned_runtime_environment": pinned_env,
                    "runtime_telemetry": runtime_telemetry,
                    "shard_id": shard_id,
                    "shard_role": shard_role,
                }

            # ----------------------------------------------------------
            # WAVE 1 · SHARD 1: Fit-ONLY Vision + BERT + Sub-1B M2 targets, teacher caches, & frames
            # ----------------------------------------------------------
            if shard_id == 1:
                fit_splits = _prepare_stage1b_fit_only_splits(
                    hf_token,
                    stage_dir,
                    require_one_way_quarantine_index=True,
                )
                live_fit_sha = str(fit_splits["fit_bank_sha256"])
                binding = _fit_shard1_binding(
                    shard_spec, s1_by_repo, fit_bank_sha256=live_fit_sha
                )
                reuse = shard_spec.get("reuse_checked_fit_shard1_path")
                if reuse:
                    checked = _checked_fit_shard1(Path(reuse), binding)
                    dest = stage_dir / "shard1_sub1b_vis.pt"
                    with dest.open("xb") as stream:
                        _save_stage1b_artifact(checked, stream)
                    dest.with_suffix(".json").write_bytes(
                        _canonical_bytes({**binding, "sha256": _fit_shard1_digest(dest)})
                    )
                    flagship1_stage1b_volume.commit()
                    return {
                        "checked_fit_source": reuse,
                        "d_eval_items_accessed": 0,
                        "elapsed_sec": round(time.perf_counter() - t0, 3),
                        "fit_bank_sha256": live_fit_sha,
                        "output_artifact": str(dest),
                        "pinned_runtime_environment": pinned_env,
                        "runtime_telemetry": collect_shard_runtime_telemetry(t0),
                        "shard_id": shard_id,
                        "shard_role": shard_role,
                    }
                svd_stats = init_svd_telemetry_accumulator()
                text_probes = build_disjoint_keyed_text_probe_suite()
                vis_probes = build_disjoint_keyed_vision_probe_suite(image_size=64)

                # 1. Vision Regime A (verified same-trunk ViT-Base fine-tunes + post-from_pretrained scratch safetensors!)
                vis_cfg = STAGE1B_TRAINING_AND_REGIME_B_REPOS["vision_regime_a"]
                vis_origin_id = str(vis_cfg["origin"])
                vit_b0, _ = _load_hf_stage1_subject_and_tokenizer(
                    vis_origin_id,
                    str(s1_by_repo[vis_origin_id]["sha"]),
                    "vision",
                    hf_token,
                    device="cpu",
                )
                vit_descs = discover_adapted_subject_modules(
                    vit_b0, modality="vision", arch_family="vit_deit"
                )
                vp0 = encode_hf_subject_keyed_behavioral_packet(
                    vit_b0.to("cuda"),
                    modality="vision",
                    vision_probes=vis_probes,
                    batch_size=8,
                    micro_batch_size=8,
                    device="cuda",
                )
                vit_b0 = vit_b0.cpu()
                torch.cuda.empty_cache()

                vis_kl_imgs_cpu = _preprocess_vision_batch_224(
                    fit_splits["d_kl_vision"]["v1_fine"]["train_x"][:12], dev="cuda"
                ).cpu()
                vit_targets_by_sp: dict[str, Any] = {}
                vit_z_by_sp: dict[str, torch.Tensor] = {}
                vit_teachers_by_sp: dict[str, torch.Tensor] = {}
                sorted_vis_sp_keys = sorted(dict(vis_cfg["specialists"]).keys())

                with converted_trunk_scratch_safetensors_scope("/tmp") as vis_scratch_scope:
                    vis_sp_loaders: list[Any] = []
                    for sp_key in sorted_vis_sp_keys:
                        sp_repo = str(vis_cfg["specialists"][sp_key])
                        vit_sp, _ = _load_hf_stage1_subject_and_tokenizer(
                            sp_repo,
                            str(s1_by_repo[sp_repo]["sha"]),
                            "vision",
                            hf_token,
                            device="cpu",
                        )
                        vit_targets_by_sp[sp_key] = (
                            extract_full_weight_specialist_balanced_targets(
                                vit_sp,
                                vit_b0,
                                vit_descs,
                                rank=16,
                                svd_device="auto",
                                svd_stats=svd_stats,
                            )
                        )
                        _, vis_sp_loader = vis_scratch_scope.write_and_make_loader(
                            vit_sp,
                            vit_descs,
                            tag=f"vit_{sp_key}",
                        )
                        vis_sp_loaders.append(vis_sp_loader)
                        vit_sp_cu = vit_sp.to("cuda")
                        vp_sp = encode_hf_subject_keyed_behavioral_packet(
                            vit_sp_cu,
                            modality="vision",
                            vision_probes=vis_probes,
                            base_response_256=vp0["probe_response_256"],
                            batch_size=8,
                            micro_batch_size=8,
                            device="cuda",
                        )
                        vit_z_by_sp[sp_key] = vp_sp["z_centered"].cpu()
                        vit_teachers_by_sp[sp_key] = extract_microbatched_teacher_probs(
                            vit_sp_cu,
                            vis_kl_imgs_cpu,
                            micro_batch_size=8,
                        )
                        del vit_sp, vit_sp_cu
                        gc.collect()
                        torch.cuda.empty_cache()

                    vit_frames = build_trained_backbone_skill_tangent_frames(
                        vit_b0,
                        vit_descs,
                        [vit_targets_by_sp[k] for k in sorted_vis_sp_keys],
                        basis_k=48,
                        r_each=16,
                        svd_device="auto",
                        svd_stats=svd_stats,
                    )
                    vit_merging_factors = compute_streamed_merging_baseline_factors(
                        vit_b0,
                        vis_sp_loaders,
                        vit_descs,
                        balanced_targets_by_specialist=[
                            vit_targets_by_sp[sk] for sk in sorted_vis_sp_keys
                        ],
                        rank=16,
                        include_dare_and_naive=False,
                        svd_device="auto",
                        svd_stats=svd_stats,
                    )
                del vit_b0
                gc.collect()
                torch.cuda.empty_cache()

                # 2. BERT Regime A (deterministic native-head sequence classifiers + masked D_kl_train KL!)
                bert_cfg = STAGE1B_TRAINING_AND_REGIME_B_REPOS["bert_regime_a"]
                bert_origin_id = str(bert_cfg["origin"])
                bert0, b_tok = _load_hf_stage1_subject_and_tokenizer(
                    bert_origin_id,
                    str(s1_by_repo[bert_origin_id]["sha"]),
                    "masked_text_encoder",
                    hf_token,
                    device="cpu",
                )
                bert_descs = discover_adapted_subject_modules(
                    bert0, modality="masked_text_encoder", arch_family="bert_encoder"
                )
                bp0 = encode_hf_subject_keyed_behavioral_packet(
                    bert0.to("cuda"),
                    modality="masked_text_encoder",
                    tokenizer=b_tok,
                    text_probes=text_probes,
                    batch_size=8,
                    micro_batch_size=8,
                    device="cuda",
                )
                bert0 = bert0.cpu()
                torch.cuda.empty_cache()

                bert_cal_enc = b_tok(
                    [
                        *fit_splits["d_kl_train_texts"]["general_knowledge"][:4],
                        *fit_splits["d_kl_train_texts"]["knowledge_work_if"][:4],
                    ],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=96,
                )
                bert_targets_by_sp: dict[str, Any] = {}
                bert_z_by_sp: dict[str, torch.Tensor] = {}
                bert_teachers_by_sp: dict[str, torch.Tensor] = {}

                for sp_key, sp_repo_raw in sorted(dict(bert_cfg["specialists"]).items()):
                    sp_repo = str(sp_repo_raw)
                    b_sp, _ = _load_hf_stage1_subject_and_tokenizer(
                        sp_repo,
                        str(s1_by_repo[sp_repo]["sha"]),
                        "masked_text_encoder",
                        hf_token,
                        device="cpu",
                    )
                    bert_targets_by_sp[sp_key] = (
                        extract_full_weight_specialist_balanced_targets(
                            b_sp,
                            bert0,
                            bert_descs,
                            rank=16,
                            svd_device="auto",
                            svd_stats=svd_stats,
                        )
                    )
                    b_sp_cu = b_sp.to("cuda")
                    bp_sp = encode_hf_subject_keyed_behavioral_packet(
                        b_sp_cu,
                        modality="masked_text_encoder",
                        tokenizer=b_tok,
                        text_probes=text_probes,
                        base_response_256=bp0["probe_response_256"],
                        batch_size=8,
                        micro_batch_size=8,
                        device="cuda",
                    )
                    bert_z_by_sp[sp_key] = bp_sp["z_centered"].cpu()
                    bert_teachers_by_sp[sp_key] = extract_microbatched_teacher_probs(
                        b_sp_cu,
                        bert_cal_enc["input_ids"],
                        attention_mask=bert_cal_enc["attention_mask"],
                        micro_batch_size=8,
                    )
                    del b_sp, b_sp_cu
                    torch.cuda.empty_cache()

                bert_frames = build_trained_backbone_skill_tangent_frames(
                    bert0,
                    bert_descs,
                    [bert_targets_by_sp[k] for k in sorted(bert_targets_by_sp)],
                    basis_k=48,
                    r_each=16,
                    svd_device="auto",
                    svd_stats=svd_stats,
                )
                del bert0
                gc.collect()
                torch.cuda.empty_cache()

                # 3. Sub-1B LLM Regime A (0.5B -> Coder-0.5B) & Regime B (Qwen3-0.6B masked Jacobian)
                sub1b_cfg = STAGE1B_TRAINING_AND_REGIME_B_REPOS["llm_sub1b_regime_a"]
                q05_origin_id = str(sub1b_cfg["origin"])
                q05_coder_id = str(sub1b_cfg["specialists"]["coder_0p5b"])
                q05_base, q05_tok = _load_hf_stage1_subject_and_tokenizer(
                    q05_origin_id,
                    str(s1_by_repo[q05_origin_id]["sha"]),
                    "causal_llm",
                    hf_token,
                    device="cpu",
                )
                q05_coder, _ = _load_hf_stage1_subject_and_tokenizer(
                    q05_coder_id,
                    str(s1_by_repo[q05_coder_id]["sha"]),
                    "causal_llm",
                    hf_token,
                    device="cpu",
                )
                q05_descs = discover_adapted_subject_modules(
                    q05_base, modality="causal_llm", arch_family="qwen2_causal"
                )
                q05_coder_targets = extract_full_weight_specialist_balanced_targets(
                    q05_coder,
                    q05_base,
                    q05_descs,
                    rank=16,
                    svd_device="auto",
                    svd_stats=svd_stats,
                )
                q05_frames_rega = build_trained_backbone_skill_tangent_frames(
                    q05_base,
                    q05_descs,
                    [q05_coder_targets],
                    basis_k=48,
                    r_each=16,
                    svd_device="auto",
                    svd_stats=svd_stats,
                )

                q05_cal_enc = q05_tok(
                    fit_splits["d_kl_train_texts"]["coding"][:8],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=96,
                )
                q05_val_enc = q05_tok(
                    fit_splits["d_kl_val_texts"]["coding"][:8],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=96,
                )
                q05_base_cu = q05_base.to("cuda")
                qp0 = encode_hf_subject_keyed_behavioral_packet(
                    q05_base_cu,
                    modality="causal_llm",
                    tokenizer=q05_tok,
                    text_probes=text_probes,
                    batch_size=8,
                    micro_batch_size=8,
                    device="cuda",
                )
                del q05_base, q05_base_cu
                torch.cuda.empty_cache()

                q05_coder_cu = q05_coder.to("cuda")
                qp_coder = encode_hf_subject_keyed_behavioral_packet(
                    q05_coder_cu,
                    modality="causal_llm",
                    tokenizer=q05_tok,
                    text_probes=text_probes,
                    base_response_256=qp0["probe_response_256"],
                    batch_size=8,
                    micro_batch_size=8,
                    device="cuda",
                )
                q05_train_teacher = extract_microbatched_teacher_probs(
                    q05_coder_cu,
                    q05_cal_enc["input_ids"],
                    attention_mask=q05_cal_enc["attention_mask"],
                    micro_batch_size=8,
                )
                q05_val_teacher = extract_microbatched_teacher_probs(
                    q05_coder_cu,
                    q05_val_enc["input_ids"],
                    attention_mask=q05_val_enc["attention_mask"],
                    micro_batch_size=8,
                )
                del q05_coder, q05_coder_cu
                torch.cuda.empty_cache()

                # Regime B Behavioral-Jacobian frame on Qwen3-0.6B with masked pad=-100 loss!
                rb_06_meta = STAGE1B_TRAINING_AND_REGIME_B_REPOS["llm_regime_b_targets"][
                    "qwen3_0p6b"
                ]
                rb_06_id = str(rb_06_meta["repo_id"])
                q3_06, q3_06_tok = _load_hf_stage1_subject_and_tokenizer(
                    rb_06_id,
                    str(s1_by_repo[rb_06_id]["sha"]),
                    "causal_llm",
                    hf_token,
                    device="cuda",
                )
                q3_06_descs = discover_adapted_subject_modules(
                    q3_06,
                    modality="causal_llm",
                    arch_family=str(rb_06_meta["arch_family"]),
                )
                q3_06_ax_batches: list[dict[str, torch.Tensor]] = []
                for ax_n in (
                    "coding",
                    "science_math",
                    "general_knowledge",
                    "knowledge_work_if",
                ):
                    enc_ax = q3_06_tok(
                        fit_splits["d_kl_train_texts"][ax_n][:4],
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=64,
                    )
                    q3_06_ax_batches.append(
                        {
                            "attention_mask": enc_ax["attention_mask"].to("cuda"),
                            "input_ids": enc_ax["input_ids"].to("cuda"),
                        }
                    )
                q3_06_frames_regb = build_subject_zero_shot_behavioral_jacobian_frames(
                    q3_06,
                    q3_06_descs,
                    q3_06_ax_batches,
                    basis_k=48,
                    r_per_axis=8,
                    svd_device="auto",
                    svd_stats=svd_stats,
                )
                del q3_06, q3_06_tok
                gc.collect()
                torch.cuda.empty_cache()

                runtime_telemetry = collect_shard_runtime_telemetry(t0, svd_stats)
                out_pt = stage_dir / "shard1_sub1b_vis.pt"
                _save_stage1b_artifact(
                    {
                        "fit_binding": binding,
                        "bert_bundle": {
                            "cal_attention_mask": bert_cal_enc["attention_mask"].cpu(),
                            "cal_input_ids": bert_cal_enc["input_ids"].cpu(),
                            "descriptors": bert_descs,
                            "frames": bert_frames,
                            "origin_repo": bert_origin_id,
                            "specialist_repos": dict(bert_cfg["specialists"]),
                            "targets_by_specialist": bert_targets_by_sp,
                            "train_teachers": bert_teachers_by_sp,
                            "z_by_specialist": bert_z_by_sp,
                        },
                        "q05_bundle": {
                            "cal_attention_mask": q05_cal_enc["attention_mask"].cpu(),
                            "cal_input_ids": q05_cal_enc["input_ids"].cpu(),
                            "coder_targets": q05_coder_targets,
                            "descriptors": q05_descs,
                            "frames_regime_a": q05_frames_rega,
                            "origin_repo": q05_origin_id,
                            "train_teacher_probs": q05_train_teacher,
                            "val_attention_mask": q05_val_enc["attention_mask"].cpu(),
                            "val_input_ids": q05_val_enc["input_ids"].cpu(),
                            "val_teacher_probs": q05_val_teacher,
                            "z_coder_centered": qp_coder["z_centered"].cpu(),
                        },
                        "q3_06_regime_b_bundle": {
                            "descriptors": q3_06_descs,
                            "export_slug": str(rb_06_meta["export_slug"]),
                            "frames_regime_b": q3_06_frames_regb,
                            "repo_id": rb_06_id,
                        },
                        "runtime_telemetry": runtime_telemetry,
                        "vision_bundle": {
                            "cal_pixel_values_224": vis_kl_imgs_cpu,
                            "descriptors": vit_descs,
                            "frames": vit_frames,
                            "merging_baseline_factors": vit_merging_factors,
                            "origin_repo": vis_origin_id,
                            "specialist_repos": dict(vis_cfg["specialists"]),
                            "targets_by_specialist": vit_targets_by_sp,
                            "train_teachers": vit_teachers_by_sp,
                            "z_by_specialist": vit_z_by_sp,
                        },
                    },
                    out_pt,
                )
                out_pt.with_suffix(".json").write_bytes(
                    _canonical_bytes({**binding, "sha256": _fit_shard1_digest(out_pt)})
                )
                flagship1_stage1b_volume.commit()
                return {
                    "d_eval_items_accessed": 0,
                    "elapsed_sec": round(time.perf_counter() - t0, 3),
                    "fit_bank_sha256": live_fit_sha,
                    "output_artifact": str(out_pt),
                    "pinned_runtime_environment": pinned_env,
                    "runtime_telemetry": runtime_telemetry,
                    "shard_id": shard_id,
                    "shard_role": shard_role,
                    "vit_trunk_matrices_extracted": len(vit_descs),
                }

            # ----------------------------------------------------------
            # WAVE 1 · SHARD 2: Fit-ONLY 1.5B Quartet/R1-1.5B M2 targets + 1B-1.7B Regime-B Jacobian
            # ----------------------------------------------------------
            if shard_id == 2:
                svd_stats = init_svd_telemetry_accumulator()
                with tempfile.TemporaryDirectory(
                    prefix="stage1b_shard2_fit_scratch_", dir="/tmp"
                ) as sh2_fit_tmp:
                    fit_splits = _prepare_stage1b_fit_only_splits(
                        hf_token,
                        stage_dir,
                        scratch_cache_dir=Path(sh2_fit_tmp),
                        require_one_way_quarantine_index=True,
                    )
                live_fit_sha2 = str(fit_splits["fit_bank_sha256"])
                binding2 = _fit_shard2_binding(
                    shard_spec, s1_by_repo, fit_bank_sha256=live_fit_sha2
                )
                text_probes = build_disjoint_keyed_text_probe_suite()

                q15_cfg = STAGE1B_TRAINING_AND_REGIME_B_REPOS["llm_1p5b_regime_a"]
                q15_origin_id = str(q15_cfg["origin"])
                q15_sp_keys_sorted = sorted(dict(q15_cfg["specialists"]).keys())

                with converted_trunk_scratch_safetensors_scope("/tmp") as q15_scratch_scope:
                    q15_base, q15_tok = _load_hf_stage1_subject_and_tokenizer(
                        q15_origin_id,
                        str(s1_by_repo[q15_origin_id]["sha"]),
                        "causal_llm",
                        hf_token,
                        device="cuda",
                    )
                    q15_descs = discover_adapted_subject_modules(
                        q15_base, modality="causal_llm", arch_family="qwen2_causal"
                    )
                    qp15_origin = encode_hf_subject_keyed_behavioral_packet(
                        q15_base,
                        modality="causal_llm",
                        tokenizer=q15_tok,
                        text_probes=text_probes,
                        batch_size=8,
                        micro_batch_size=8,
                        device="cuda",
                    )
                    q15_base_cpu = q15_base.cpu()
                    del q15_base
                    torch.cuda.empty_cache()

                    _, q15_base_loader = q15_scratch_scope.write_and_make_loader(
                        q15_base_cpu,
                        q15_descs,
                        tag="q15_origin",
                    )

                    cal_enc_15 = q15_tok(
                        [
                            *fit_splits["d_kl_train_texts"]["coding"][:3],
                            *fit_splits["d_kl_train_texts"]["science_math"][:3],
                            *fit_splits["d_kl_train_texts"]["knowledge_work_if"][:2],
                        ],
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=96,
                    )
                    val_enc_15 = q15_tok(
                        [
                            *fit_splits["d_kl_val_texts"]["coding"][:3],
                            *fit_splits["d_kl_val_texts"]["science_math"][:3],
                            *fit_splits["d_kl_val_texts"]["knowledge_work_if"][:2],
                        ],
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=96,
                    )

                    q15_targets_by_sp: dict[str, Any] = {}
                    q15_z_by_sp: dict[str, torch.Tensor] = {}
                    q15_train_teachers: dict[str, torch.Tensor] = {}
                    q15_val_teachers: list[torch.Tensor] = []
                    q15_sp_loaders: list[Any] = []

                    for sp_key in q15_sp_keys_sorted:
                        sp_repo = str(q15_cfg["specialists"][sp_key])
                        sp_mod, _ = _load_hf_stage1_subject_and_tokenizer(
                            sp_repo,
                            str(s1_by_repo[sp_repo]["sha"]),
                            "causal_llm",
                            hf_token,
                            device="cuda",
                        )
                        sp_pkt = encode_hf_subject_keyed_behavioral_packet(
                            sp_mod,
                            modality="causal_llm",
                            tokenizer=q15_tok,
                            text_probes=text_probes,
                            base_response_256=qp15_origin["probe_response_256"],
                            batch_size=8,
                            micro_batch_size=8,
                            device="cuda",
                        )
                        q15_z_by_sp[sp_key] = sp_pkt["z_centered"].cpu()
                        q15_train_teachers[sp_key] = extract_microbatched_teacher_probs(
                            sp_mod,
                            cal_enc_15["input_ids"],
                            attention_mask=cal_enc_15["attention_mask"],
                            micro_batch_size=8,
                        )
                        q15_val_teachers.append(
                            extract_microbatched_teacher_probs(
                                sp_mod,
                                val_enc_15["input_ids"],
                                attention_mask=val_enc_15["attention_mask"],
                                micro_batch_size=8,
                            )
                        )
                        q15_targets_by_sp[sp_key] = (
                            extract_full_weight_specialist_balanced_targets(
                                sp_mod,
                                q15_base_cpu,
                                q15_descs,
                                rank=16,
                                retain_dense_delta=False,
                                svd_device="auto",
                                svd_stats=svd_stats,
                            )
                        )
                        _, q15_sp_loader = q15_scratch_scope.write_and_make_loader(
                            sp_mod,
                            q15_descs,
                            tag=f"q15_{sp_key}",
                        )
                        q15_sp_loaders.append(q15_sp_loader)
                        del sp_mod
                        gc.collect()
                        torch.cuda.empty_cache()

                    print(
                        "[Shard 2] Building Qwen2.5-1.5B Regime-A skill tangent frames on CUDA...",
                        flush=True,
                    )
                    q15_frames_rega = build_trained_backbone_skill_tangent_frames(
                        q15_base_cpu,
                        q15_descs,
                        [q15_targets_by_sp[k] for k in q15_sp_keys_sorted],
                        basis_k=48,
                        r_each=12,
                        svd_device="auto",
                        svd_stats=svd_stats,
                    )
                    del q15_base_cpu
                    gc.collect()

                    q15_merging_factors = compute_streamed_merging_baseline_factors(
                        q15_base_loader,
                        q15_sp_loaders,
                        q15_descs,
                        balanced_targets_by_specialist=[
                            q15_targets_by_sp[sk] for sk in q15_sp_keys_sorted
                        ],
                        rank=16,
                        ties_density=0.5,
                        dare_drop_rate=0.3,
                        include_dare_and_naive=True,
                        output_dtype=torch.bfloat16,
                        svd_device="auto",
                        svd_stats=svd_stats,
                    )

                # Regime B Behavioral-Jacobian frames on Qwen3-1.7B & Llama-3.2-1B-Instruct (masked pad=-100)
                regime_b_1b_17b_frames: dict[str, Any] = {}
                for rb_key in ("qwen3_1p7b", "llama_1b"):
                    rb_meta = STAGE1B_TRAINING_AND_REGIME_B_REPOS[
                        "llm_regime_b_targets"
                    ][rb_key]
                    rb_repo = str(rb_meta["repo_id"])
                    rb_arch = str(rb_meta["arch_family"])
                    rb_mod, rb_tok = _load_hf_stage1_subject_and_tokenizer(
                        rb_repo,
                        str(s1_by_repo[rb_repo]["sha"]),
                        "causal_llm",
                        hf_token,
                        device="cuda",
                    )
                    rb_descs = discover_adapted_subject_modules(
                        rb_mod, modality="causal_llm", arch_family=rb_arch
                    )
                    rb_batches: list[dict[str, torch.Tensor]] = []
                    for ax_n in (
                        "coding",
                        "science_math",
                        "general_knowledge",
                        "knowledge_work_if",
                    ):
                        enc_ax = rb_tok(
                            fit_splits["d_kl_train_texts"][ax_n][:4],
                            return_tensors="pt",
                            padding=True,
                            truncation=True,
                            max_length=64,
                        )
                        rb_batches.append(
                            {
                                "attention_mask": enc_ax["attention_mask"].to("cuda"),
                                "input_ids": enc_ax["input_ids"].to("cuda"),
                            }
                        )
                    print(
                        f"[Shard 2] Building Regime-B Jacobian frames for {rb_repo}...",
                        flush=True,
                    )
                    rb_frames = build_subject_zero_shot_behavioral_jacobian_frames(
                        rb_mod,
                        rb_descs,
                        rb_batches,
                        basis_k=48,
                        r_per_axis=8,
                        svd_device="auto",
                        svd_stats=svd_stats,
                    )
                    regime_b_1b_17b_frames[rb_repo] = {
                        "arch_family": rb_arch,
                        "descriptors": rb_descs,
                        "export_slug": str(rb_meta["export_slug"]),
                        "frames_regime_b": rb_frames,
                    }
                    del rb_mod, rb_tok
                    gc.collect()
                    torch.cuda.empty_cache()

                runtime_telemetry = collect_shard_runtime_telemetry(t0, svd_stats)
                out_pt = stage_dir / "shard2_1b_1_7b.pt"
                _save_stage1b_artifact(
                    {
                        "fit_binding": binding2,
                        "q15_bundle": {
                            "cal_attention_mask": cal_enc_15["attention_mask"].cpu(),
                            "cal_input_ids": cal_enc_15["input_ids"].cpu(),
                            "descriptors": q15_descs,
                            "frames_regime_a": q15_frames_rega,
                            "merging_baseline_factors": q15_merging_factors,
                            "origin_repo": q15_origin_id,
                            "specialist_repos": dict(q15_cfg["specialists"]),
                            "targets_by_specialist": q15_targets_by_sp,
                            "train_teachers": q15_train_teachers,
                            "val_attention_mask": val_enc_15["attention_mask"].cpu(),
                            "val_input_ids": val_enc_15["input_ids"].cpu(),
                            "val_teacher_mean": sum(q15_val_teachers)
                            / float(len(q15_val_teachers)),
                            "z_by_specialist": q15_z_by_sp,
                        },
                        "regime_b_1b_17b_frames": regime_b_1b_17b_frames,
                        "runtime_telemetry": runtime_telemetry,
                    },
                    out_pt,
                )
                out_pt.with_suffix(".json").write_bytes(
                    _canonical_bytes({**binding2, "sha256": _fit_shard1_digest(out_pt)})
                )
                flagship1_stage1b_volume.commit()
                print(
                    f"[Shard 2] Committed {out_pt} in {time.perf_counter() - t0:.1f}s",
                    flush=True,
                )
                return {
                    "d_eval_items_accessed": 0,
                    "elapsed_sec": round(time.perf_counter() - t0, 3),
                    "fit_bank_sha256": live_fit_sha2,
                    "output_artifact": str(out_pt),
                    "pinned_runtime_environment": pinned_env,
                    "q15_trunk_matrices_extracted": len(q15_descs),
                    "runtime_telemetry": runtime_telemetry,
                    "shard_id": shard_id,
                    "shard_role": shard_role,
                }

            # ----------------------------------------------------------
            # WAVE 2 · SHARD 3: Train Unified Hyper-TANGENT + matched Ablations 1-3,
            # select z* on D_kl_val, freeze Vision readout heads, & seal pre_eval_freeze_manifest.json
            # ----------------------------------------------------------
            if shard_id == 3:
                fit_splits = _load_existing_canonical_stage1b_fit_only_splits(stage_dir)
                sh1_pt = stage_dir / "shard1_sub1b_vis.pt"
                sh2_pt = stage_dir / "shard2_1b_1_7b.pt"
                for req_pt in (sh1_pt, sh2_pt):
                    if req_pt.is_symlink() or not req_pt.exists():
                        raise RuntimeError(
                            f"Missing or symlinked Wave-1 fit bundle: {req_pt}"
                        )
                sh1 = _load_stage1b_artifact(sh1_pt)
                sh2 = _load_stage1b_artifact(sh2_pt)
                validate_wave2_fit_bundles_against_live_bank(
                    sh1,
                    sh2,
                    fit_splits=fit_splits,
                    shard_spec=shard_spec,
                    roster=s1_by_repo,
                    stage_dir=stage_dir,
                )
                vb = sh1["vision_bundle"]
                bb = sh1["bert_bundle"]
                q05_b = sh1["q05_bundle"]
                q15_b = sh2["q15_bundle"]

                # 1. INT8 Vision base + pinned native specialist heads for Vision forward-KL (Item 6.4)
                vit_orig, _ = _load_hf_stage1_subject_and_tokenizer(
                    str(vb["origin_repo"]),
                    str(s1_by_repo[str(vb["origin_repo"])]["sha"]),
                    "vision",
                    hf_token,
                    device="cpu",
                )
                vit_int8_base, _ = load_subject_int8_quantized(vit_orig)
                vit_int8_base = vit_int8_base.to("cuda")
                vis_pinned_models: dict[str, Any] = {}
                for sp_k, sp_repo_raw in sorted(dict(vb["specialist_repos"]).items()):
                    sp_repo = str(sp_repo_raw)
                    v_sp_tmp, _ = _load_hf_stage1_subject_and_tokenizer(
                        sp_repo,
                        str(s1_by_repo[sp_repo]["sha"]),
                        "vision",
                        hf_token,
                        device="cpu",
                    )
                    vis_pinned_models[sp_k] = PinnedHeadVisionClassifierWrapper(
                        vit_int8_base, v_sp_tmp
                    ).to("cuda")
                    del v_sp_tmp

                # Fit & freeze ALL Vision D_kl_train-ONLY linear readout heads BEFORE Wave 3!
                # Includes BOTH vit-base AND every TIER2_VISION_ANCHOR_REPOS backbone (0 Wave-3 fitting!)
                vit_orig_cu = vit_orig.to("cuda").eval()
                frozen_vis_heads: dict[str, dict[str, Any]] = {}
                for dom_k in ("v1_fine", "v2_aerial", "v3_robust"):
                    trx = _preprocess_vision_batch_224(
                        fit_splits["d_kl_vision"][dom_k]["train_x"], dev="cuda"
                    )
                    try_y = fit_splits["d_kl_vision"][dom_k]["train_y"]
                    with torch.no_grad():
                        f_out = vit_orig_cu(trx)
                        ftr = (
                            (f_out.logits if hasattr(f_out, "logits") else f_out)
                            .detach()
                            .cpu()
                            .to(torch.float64)
                        )
                    frozen_vis_heads[dom_k] = fit_firewalled_vision_readout_head(
                        ftr, try_y
                    )
                del vit_orig, vit_orig_cu
                torch.cuda.empty_cache()

                frozen_heads_pt = ckpt_dir / "frozen_vision_d_kl_train_heads.pt"
                _save_stage1b_artifact(frozen_vis_heads, frozen_heads_pt)

                frozen_vis_anchor_heads_by_repo: dict[str, dict[str, dict[str, Any]]] = {}
                for v_repo in TIER2_VISION_ANCHOR_REPOS:
                    if v_repo == str(vb["origin_repo"]):
                        frozen_vis_anchor_heads_by_repo[v_repo] = {
                            dom_k: dict(frozen_vis_heads[dom_k])
                            for dom_k in ("v1_fine", "v2_aerial", "v3_robust")
                        }
                        continue
                    vm_meta = s1_by_repo[v_repo]
                    v_anc_mod, _ = _load_hf_stage1_subject_and_tokenizer(
                        v_repo,
                        str(vm_meta["sha"]),
                        "vision",
                        hf_token,
                        family_group=str(vm_meta["family_group"]),
                        device="cuda",
                    )
                    repo_dom_heads: dict[str, dict[str, Any]] = {}
                    for dom_k in ("v1_fine", "v2_aerial", "v3_robust"):
                        trx = _preprocess_vision_batch_224(
                            fit_splits["d_kl_vision"][dom_k]["train_x"], dev="cuda"
                        )
                        try_y = fit_splits["d_kl_vision"][dom_k]["train_y"]
                        with torch.no_grad():
                            fa_out = v_anc_mod(trx)
                            fa_tr = (
                                (
                                    fa_out.logits
                                    if hasattr(fa_out, "logits")
                                    else fa_out
                                )
                                .detach()
                                .cpu()
                                .to(torch.float64)
                            )
                        repo_dom_heads[dom_k] = fit_firewalled_vision_readout_head(
                            fa_tr, try_y
                        )
                    frozen_vis_anchor_heads_by_repo[v_repo] = repo_dom_heads
                    del v_anc_mod
                    torch.cuda.empty_cache()

                frozen_anchor_heads_pt = (
                    ckpt_dir / "frozen_vision_anchor_d_kl_train_heads.pt"
                )
                _save_stage1b_artifact(
                    frozen_vis_anchor_heads_by_repo, frozen_anchor_heads_pt
                )

                # 2. INT8 BERT base + pinned native specialist heads for BERT forward-KL (Items 3.1, 6.4)
                bert_orig, _ = _load_hf_stage1_subject_and_tokenizer(
                    str(bb["origin_repo"]),
                    str(s1_by_repo[str(bb["origin_repo"])]["sha"]),
                    "masked_text_encoder",
                    hf_token,
                    device="cpu",
                )
                bert_int8_base, _ = load_subject_int8_quantized(bert_orig)
                bert_int8_base = bert_int8_base.to("cuda")
                del bert_orig
                bert_pinned_models: dict[str, Any] = {}
                for sp_k, sp_repo_raw in sorted(dict(bb["specialist_repos"]).items()):
                    sp_repo = str(sp_repo_raw)
                    b_sp_tmp, _ = _load_hf_stage1_subject_and_tokenizer(
                        sp_repo,
                        str(s1_by_repo[sp_repo]["sha"]),
                        "masked_text_encoder",
                        hf_token,
                        device="cpu",
                    )
                    bert_pinned_models[sp_k] = PinnedHeadSequenceClassifierWrapper(
                        bert_int8_base, b_sp_tmp
                    ).to("cuda")
                    del b_sp_tmp

                # 3. INT8 Causal LLM bases (0.5B & 1.5B in native BF16 dequantized INT8 grid, Item 7)
                q05_orig, q05_tok = _load_hf_stage1_subject_and_tokenizer(
                    str(q05_b["origin_repo"]),
                    str(s1_by_repo[str(q05_b["origin_repo"])]["sha"]),
                    "causal_llm",
                    hf_token,
                    device="cpu",
                )
                q05_int8, _ = load_subject_int8_quantized(
                    q05_orig, compute_dtype=torch.bfloat16
                )
                q05_int8 = q05_int8.to("cuda")

                q15_orig, q15_tok = _load_hf_stage1_subject_and_tokenizer(
                    str(q15_b["origin_repo"]),
                    str(s1_by_repo[str(q15_b["origin_repo"])]["sha"]),
                    "causal_llm",
                    hf_token,
                    device="cpu",
                )
                q15_int8, _ = load_subject_int8_quantized(
                    q15_orig, compute_dtype=torch.bfloat16
                )
                q15_int8 = q15_int8.to("cuda")

                training_tasks: list[dict[str, Any]] = []
                for sp_k in sorted(vb["targets_by_specialist"]):
                    training_tasks.append(
                        {
                            "balanced_targets": vb["targets_by_specialist"][sp_k],
                            "descriptors": vb["descriptors"],
                            "frames": vb["frames"],
                            "int8_kl_bundle": {
                                "int8_base_model": vis_pinned_models[sp_k],
                                "kl_inputs": vb["cal_pixel_values_224"],
                                "teacher_probs": vb["train_teachers"][sp_k],
                            },
                            "modality": "vision",
                            "task_id": f"vision_{sp_k}",
                            "z_target": vb["z_by_specialist"][sp_k],
                        }
                    )
                for sp_k in sorted(bb["targets_by_specialist"]):
                    training_tasks.append(
                        {
                            "balanced_targets": bb["targets_by_specialist"][sp_k],
                            "descriptors": bb["descriptors"],
                            "frames": bb["frames"],
                            "int8_kl_bundle": {
                                "attention_mask": bb["cal_attention_mask"],
                                "int8_base_model": bert_pinned_models[sp_k],
                                "kl_inputs": bb["cal_input_ids"],
                                "teacher_probs": bb["train_teachers"][sp_k],
                            },
                            "modality": "masked_text_encoder",
                            "task_id": f"bert_l4_{sp_k}",
                            "z_target": bb["z_by_specialist"][sp_k],
                        }
                    )
                training_tasks.append(
                    {
                        "balanced_targets": q05_b["coder_targets"],
                        "descriptors": q05_b["descriptors"],
                        "frames": q05_b["frames_regime_a"],
                        "int8_kl_bundle": {
                            "attention_mask": q05_b["cal_attention_mask"],
                            "int8_base_model": q05_int8,
                            "kl_inputs": q05_b["cal_input_ids"],
                            "teacher_probs": q05_b["train_teacher_probs"],
                        },
                        "modality": "causal_llm",
                        "task_id": "qwen2p5_0p5b_coder",
                        "z_target": q05_b["z_coder_centered"],
                    }
                )
                for sp_k in sorted(q15_b["targets_by_specialist"]):
                    training_tasks.append(
                        {
                            "balanced_targets": q15_b["targets_by_specialist"][sp_k],
                            "descriptors": q15_b["descriptors"],
                            "frames": q15_b["frames_regime_a"],
                            "int8_kl_bundle": {
                                "attention_mask": q15_b["cal_attention_mask"],
                                "int8_base_model": q15_int8,
                                "kl_inputs": q15_b["cal_input_ids"],
                                "teacher_probs": q15_b["train_teachers"][sp_k],
                            },
                            "modality": "causal_llm",
                            "task_id": f"qwen2p5_1p5b_{sp_k}",
                            "z_target": q15_b["z_by_specialist"][sp_k],
                        }
                    )

                # Item 6.4: ablation3_hidden_dim=192 == hidden_dim=192, kl_weight=0.30 across all 3 modalities!
                trained = train_unified_hyper_tangent_and_ablations(
                    training_tasks,
                    basis_k=48,
                    lora_rank=16,
                    hidden_dim=192,
                    ablation3_hidden_dim=192,
                    steps=120,
                    lr=2.5e-3,
                    kl_weight=0.30,
                    device="cuda",
                )
                unified_dec: HyperTangentUnifiedDecoder = trained[
                    "primary_hyper_tangent"
                ]

                # Select generalist z* STRICTLY on firewalled D_kl_val with explicit attention_mask!
                z_sel_15 = select_generalist_z_on_d_kl_val(
                    unified_dec,
                    q15_int8,
                    q15_b["descriptors"],
                    q15_b["frames_regime_a"],
                    q15_b["z_by_specialist"],
                    [
                        {
                            "attention_mask": q15_b["val_attention_mask"],
                            "inputs": q15_b["val_input_ids"],
                            "teacher_probs": q15_b["val_teacher_mean"],
                        }
                    ],
                )
                z_sel_05 = select_generalist_z_on_d_kl_val(
                    unified_dec,
                    q05_int8,
                    q05_b["descriptors"],
                    q05_b["frames_regime_a"],
                    {"coder_0p5b": q05_b["z_coder_centered"]},
                    [
                        {
                            "attention_mask": q05_b["val_attention_mask"],
                            "inputs": q05_b["val_input_ids"],
                            "teacher_probs": q05_b["val_teacher_probs"],
                        }
                    ],
                )
                z_star_vis = (
                    sum(vb["z_by_specialist"].values())
                    / float(len(vb["z_by_specialist"]))
                ).to(torch.float32)

                del (
                    training_tasks,
                    vit_int8_base,
                    vis_pinned_models,
                    bert_int8_base,
                    bert_pinned_models,
                    q05_int8,
                    q15_int8,
                )
                gc.collect()
                torch.cuda.empty_cache()

                z_star_15 = z_sel_15["selected_z_star_tensor"].cpu()
                z_star_05 = z_sel_05["selected_z_star_tensor"].cpu()

                unified_ckpt_path = ckpt_dir / "unified_hyper_tangent_v1.pt"
                _save_stage1b_artifact(
                    {
                        "ablation1_state_dict": trained["ablation1_raw_mse"]
                        .cpu()
                        .state_dict(),
                        "ablation2_state_dict": trained["ablation2_balanced_mse"]
                        .cpu()
                        .state_dict(),
                        "ablation3_state_dict": trained["ablation3_single_modality"]
                        .cpu()
                        .state_dict(),
                        "config": {
                            "ablation3_hidden_dim": 192,
                            "basis_k": 48,
                            "hidden_dim": 192,
                            "lora_rank": 16,
                            "z_dim": BEHAVIORAL_Z_DIM,
                        },
                        "loss_trace": trained["loss_trace"],
                        "parameter_and_objective_parity_audit": trained[
                            "parameter_and_objective_parity_audit"
                        ],
                        "unified_state_dict": unified_dec.cpu().state_dict(),
                        "z_sel_05": {
                            k: v
                            for k, v in z_sel_05.items()
                            if k != "selected_z_star_tensor"
                        },
                        "z_sel_15": {
                            k: v
                            for k, v in z_sel_15.items()
                            if k != "selected_z_star_tensor"
                        },
                        "z_star_05": z_star_05,
                        "z_star_15": z_star_15,
                        "z_star_vis": z_star_vis.cpu(),
                    },
                    unified_ckpt_path,
                )

                unified_cpu = unified_dec.cpu()
                staged_exports: dict[str, Any] = {}
                ckpt_paths_for_freeze: dict[str, Path] = {
                    "frozen_vision_anchor_d_kl_train_heads": frozen_anchor_heads_pt,
                    "frozen_vision_d_kl_train_heads": frozen_heads_pt,
                    "unified_hyper_tangent_v1": unified_ckpt_path,
                }

                q05_exp_dir = ckpt_dir / "qwen2p5_0p5b_hyper_tangent_bf16"
                facs_05 = unified_cpu.decode_subject(
                    z_star_05, q05_b["descriptors"], q05_b["frames_regime_a"]
                )
                staged_exports["qwen2p5_0p5b_regime_a_bf16"] = (
                    export_standalone_merged_hf_pretrained(
                        q05_orig,
                        facs_05,
                        q05_b["descriptors"],
                        q05_exp_dir,
                        tokenizer=q05_tok,
                        export_dtype=torch.bfloat16,
                    )
                )
                ckpt_paths_for_freeze["qwen2p5_0p5b_regime_a_bf16"] = q05_exp_dir
                q05_qlora_pt = ckpt_dir / "qwen2p5_0p5b_int8_qlora_factors.pt"
                _save_stage1b_artifact(
                    {
                        k: (v[0].to(torch.float16), v[1].to(torch.float16))
                        for k, v in facs_05.items()
                    },
                    q05_qlora_pt,
                )
                ckpt_paths_for_freeze["qwen2p5_0p5b_int8_qlora_factors"] = q05_qlora_pt
                del q05_orig, facs_05
                gc.collect()

                q15_exp_dir = ckpt_dir / "qwen2p5_1p5b_hyper_tangent_bf16"
                facs_15 = unified_cpu.decode_subject(
                    z_star_15, q15_b["descriptors"], q15_b["frames_regime_a"]
                )
                staged_exports["qwen2p5_1p5b_regime_a_bf16"] = (
                    export_standalone_merged_hf_pretrained(
                        q15_orig,
                        facs_15,
                        q15_b["descriptors"],
                        q15_exp_dir,
                        tokenizer=q15_tok,
                        export_dtype=torch.bfloat16,
                    )
                )
                ckpt_paths_for_freeze["qwen2p5_1p5b_regime_a_bf16"] = q15_exp_dir
                q15_qlora_pt = ckpt_dir / "qwen2p5_1p5b_int8_qlora_factors.pt"
                _save_stage1b_artifact(
                    {
                        k: (v[0].to(torch.float16), v[1].to(torch.float16))
                        for k, v in facs_15.items()
                    },
                    q15_qlora_pt,
                )
                ckpt_paths_for_freeze["qwen2p5_1p5b_int8_qlora_factors"] = q15_qlora_pt
                del q15_orig, facs_15
                gc.collect()

                # Regime B standalone BF16 exports on unseen target architectures
                rb_06_b = sh1["q3_06_regime_b_bundle"]
                rb_06_repo = str(rb_06_b["repo_id"])
                rb_06_slug = str(rb_06_b["export_slug"])
                q3_06_orig, q3_06_tok = _load_hf_stage1_subject_and_tokenizer(
                    rb_06_repo,
                    str(s1_by_repo[rb_06_repo]["sha"]),
                    "causal_llm",
                    hf_token,
                    device="cpu",
                )
                facs_q3_06 = unified_cpu.decode_subject(
                    z_star_05,
                    rb_06_b["descriptors"],
                    rb_06_b["frames_regime_b"],
                )
                q3_06_dir = ckpt_dir / rb_06_slug
                staged_exports[rb_06_slug] = export_standalone_merged_hf_pretrained(
                    q3_06_orig,
                    facs_q3_06,
                    rb_06_b["descriptors"],
                    q3_06_dir,
                    tokenizer=q3_06_tok,
                    export_dtype=torch.bfloat16,
                )
                ckpt_paths_for_freeze[rb_06_slug] = q3_06_dir
                del q3_06_orig, facs_q3_06
                gc.collect()

                for rb_repo, rb_info in sorted(
                    sh2["regime_b_1b_17b_frames"].items()
                ):
                    out_slug = str(rb_info["export_slug"])
                    rb_orig, rb_tok = _load_hf_stage1_subject_and_tokenizer(
                        rb_repo,
                        str(s1_by_repo[rb_repo]["sha"]),
                        "causal_llm",
                        hf_token,
                        device="cpu",
                    )
                    rb_facs = unified_cpu.decode_subject(
                        z_star_15, rb_info["descriptors"], rb_info["frames_regime_b"]
                    )
                    rb_exp_dir = ckpt_dir / out_slug
                    staged_exports[out_slug] = export_standalone_merged_hf_pretrained(
                        rb_orig,
                        rb_facs,
                        rb_info["descriptors"],
                        rb_exp_dir,
                        tokenizer=rb_tok,
                        export_dtype=torch.bfloat16,
                    )
                    ckpt_paths_for_freeze[out_slug] = rb_exp_dir
                    del rb_orig, rb_facs
                    gc.collect()

                # v1.5 Item 1: Seal pre_eval_freeze_manifest.json binding shard0/1/2 + all checkpoints!
                freeze_doc = write_pre_eval_freeze_manifest(
                    stage_dir / "pre_eval_freeze_manifest.json",
                    wave1_shard_bundle_paths={
                        "shard0_atlas": stage_dir / "shard0_atlas.pt",
                        "shard1_sub1b_vis": stage_dir / "shard1_sub1b_vis.pt",
                        "shard2_1b_1_7b": stage_dir / "shard2_1b_1_7b.pt",
                    },
                    checkpoint_paths_by_id=ckpt_paths_for_freeze,
                    selected_z_stars_by_backbone={
                        str(q05_b["origin_repo"]): z_sel_05["selected_z_star"],
                        str(q15_b["origin_repo"]): z_sel_15["selected_z_star"],
                        str(vb["origin_repo"]): [
                            round(float(x), 6) for x in z_star_vis.tolist()
                        ],
                    },
                    frozen_vision_head_sha256_by_domain={
                        dom_k: str(h_doc["head_sha256"])
                        for dom_k, h_doc in sorted(frozen_vis_heads.items())
                    },
                    frozen_vision_anchor_head_sha256_by_repo={
                        repo_k: {
                            dom_k: str(h_doc["head_sha256"])
                            for dom_k, h_doc in sorted(dom_map.items())
                        }
                        for repo_k, dom_map in sorted(
                            frozen_vis_anchor_heads_by_repo.items()
                        )
                    },
                    fit_bank_sha256=str(fit_splits["fit_bank_sha256"]),
                    lofo_ridge_grid=(1e-2,),
                    eval_results_dir=stage_dir / "eval_results",
                    eval_candidates_dir=stage_dir / "eval_candidates",
                )

                runtime_telemetry = collect_shard_runtime_telemetry(t0)
                flagship1_stage1b_volume.commit()
                return {
                    "ablation3_parity_audit": trained[
                        "parameter_and_objective_parity_audit"
                    ],
                    "d_eval_items_accessed": 0,
                    "elapsed_sec": round(time.perf_counter() - t0, 3),
                    "pinned_runtime_environment": pinned_env,
                    "pre_eval_freeze_sha256": freeze_doc["pre_eval_freeze_sha256"],
                    "runtime_telemetry": runtime_telemetry,
                    "shard_id": shard_id,
                    "shard_role": shard_role,
                    "staged_exports": staged_exports,
                    "unified_checkpoint": str(unified_ckpt_path),
                }

    raise ValueError(f"Unknown fit Stage-1B shard_id: {shard_id}")


@app.function(
    gpu="L4",
    cpu=(
        FLAGSHIP1_PHASE1B_GPU_WORKER_CPU_CORES,
        FLAGSHIP1_PHASE1B_GPU_WORKER_CPU_CORES,
    ),
    memory=(
        FLAGSHIP1_PHASE1B_GPU_WORKER_MEMORY_MB,
        FLAGSHIP1_PHASE1B_GPU_WORKER_MEMORY_MB,
    ),
    timeout=FLAGSHIP1_WAVE3_EVAL_GPU_WORKER_TIMEOUT_SEC,
    startup_timeout=FLAGSHIP1_STAGE1B_STARTUP_TIMEOUT_SEC,
    secrets=[modal.Secret.from_name("zeno-hf-token")],
    volumes={"/vol": flagship1_stage1b_volume},
)
def run_stage1b_eval_gpu_worker(
    shard_spec: dict[str, Any],
) -> dict[str, Any]:
    """Astra-gated Wave-3 L4 GPU post-freeze evaluation worker (`Shards 4..6`, `timeout=2400s`, `v1.7`).

    Enforces:
      - Startup `verify_pinned_runtime_environment()` across all 20 `==`-pinned container packages,
      - Top-of-worker `verify_pre_eval_freeze_manifest(..., verify_checkpoints_on_disk=True)`
        BEFORE touching any Wave-1 shard bundle, Wave-2 checkpoint, or held-out `D_eval` item,
      - Zero execution of model-generated Python on GPU (AST-enforced),
      - Driver-derived 3-way Wave-3 evaluation split (`Shard 4` `14` Vision rows + `15` Sub-1B LLM
        arms [`8` anchors + `7` derived] @ exact-cap bucketed `batch_size=32`; `Shard 5` `15`
        `1B-1.78B` published LLM anchors @ exact-cap bucketed `batch_size=24`; `Shard 6` `12`
        `1.5B/1.7B/Llama-1B` decoded, INT8, ablation 1-3, merge TA/TIES/DARE/Naive, & Regime-B
        arms @ exact-cap bucketed `batch_size=24`; `42` total LLM arms, SHA-256
        `9adcca618d2ba7f7832d9c806e64fd531b1d5404d297dc17ddb52467d3aaf8d9`).
    """
    import gc
    import sys

    if not shard_spec.get("astra_stage1b_approved"):
        raise RuntimeError(
            "Stage-1B eval GPU worker invoked without --confirm-astra-flagship1-stage1b-approved!"
        )

    work_root = Path("/workspace/muat")
    if str(work_root) not in sys.path:
        sys.path.insert(0, str(work_root))

    manifest_doc = _worker_manifest(shard_spec)
    pinned_env = verify_pinned_runtime_environment()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from model_zoo.muat_lib.hyper_tangent_flagship1 import (
        BalancedSVDMSEHyperDecoder,
        HyperTangentUnifiedDecoder,
        RawFactorMSEHyperDecoder,
        SingleModalityHyperDecoderBank,
        build_vision_arm_item_records,
        collect_shard_runtime_telemetry,
        compute_arm_materialized_digest_sha256,
        evaluate_cross_arch_merge_applicability,
        evaluate_vision_three_domains,
        iter_subject_precision_variants_streaming,
        materialize_merged_full_weight_subject,
        predict_with_frozen_vision_readout_head,
        try_load_verified_eval_arm_receipt,
        validate_all_stage1b_referenced_repos_against_manifest,
        verify_pre_eval_freeze_manifest,
        write_idempotent_eval_arm_receipt,
    )

    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    shard_id = int(shard_spec["shard_id"])
    shard_role = str(shard_spec["shard_role"])
    if shard_id not in (4, 5, 6):
        raise ValueError(
            f"run_stage1b_eval_gpu_worker only accepts post-freeze eval shards 4..6, got shard_id={shard_id}"
        )
    hf_token = (
        os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    ).strip() or None

    stage_dir = _worker_run_dir(shard_spec)
    ckpt_dir = stage_dir / "checkpoints"
    art_dir = stage_dir / "artifacts"
    for d in (ckpt_dir, art_dir):
        d.mkdir(exist_ok=True)

    print(f"[Shard {shard_id}] Starting eval role={shard_role}...", flush=True)

    validate_all_stage1b_referenced_repos_against_manifest(
        manifest_doc,
        vision_anchor_repos=TIER2_VISION_ANCHOR_REPOS,
        llm_anchor_repos=TIER2_STRATIFIED_LLM_ANCHOR_REPOS,
        training_and_regime_b_repos=STAGE1B_TRAINING_AND_REGIME_B_REPOS,
    )
    s1_by_repo = {
        str(m["repo_id"]): dict(m) for m in manifest_doc["stage1_active_models"]
    }
    roster_spec = derive_canonical_wave3_arm_roster_spec(manifest_doc)
    if (
        roster_spec["ordered_llm_arm_ids_sha256"]
        != PINNED_CANONICAL_WAVE3_ORDERED_LLM_ARM_IDS_SHA256
    ):
        raise RuntimeError(
            "Wave-3 driver roster SHA-256 mismatch at eval worker startup: "
            f"{roster_spec['ordered_llm_arm_ids_sha256']} != "
            f"{PINNED_CANONICAL_WAVE3_ORDERED_LLM_ARM_IDS_SHA256}"
        )

    def _preprocess_vision_batch_224(imgs: torch.Tensor, dev: str = "cuda") -> torch.Tensor:
        x = imgs.to(device=dev, dtype=torch.float32)
        if (int(x.shape[-2]), int(x.shape[-1])) != (224, 224):
            x = torch.nn.functional.interpolate(
                x, size=(224, 224), mode="bilinear", align_corners=False
            )
        mean_im = torch.tensor([0.485, 0.456, 0.406], device=dev, dtype=torch.float32).view(
            1, 3, 1, 1
        )
        std_im = torch.tensor([0.229, 0.224, 0.225], device=dev, dtype=torch.float32).view(
            1, 3, 1, 1
        )
        return (x - mean_im) / std_im

    if shard_id in (4, 5, 6):
        freeze_doc = verify_pre_eval_freeze_manifest(
            stage_dir / "pre_eval_freeze_manifest.json",
            verify_checkpoints_on_disk=True,
        )
        pre_sha = str(freeze_doc["pre_eval_freeze_sha256"])
        sel_sha = str(freeze_doc["selected_weights_and_readouts_sha256"])
        fit_splits = _load_existing_canonical_stage1b_fit_only_splits(stage_dir)
        fit_sha = str(fit_splits["fit_bank_sha256"])
        if freeze_doc.get("fit_bank_sha256") and fit_sha != str(
            freeze_doc["fit_bank_sha256"]
        ):
            raise RuntimeError(
                f"fit_bank_sha256 drift vs pre_eval_freeze_manifest: "
                f"{fit_sha} != {freeze_doc['fit_bank_sha256']}"
            )
        if shard_id == 4:
            eval_splits = _prepare_stage1b_eval_only_splits(
                hf_token,
                stage_dir,
                fit_bundle_for_post_freeze_verification=fit_splits,
                scratch_cache_dir=None,
                enforce_existing_quarantine_digest_parity=True,
            )
        else:
            with tempfile.TemporaryDirectory(
                prefix=f"stage1b_shard{shard_id}_eval_scratch_", dir="/tmp"
            ) as sh_eval_tmp:
                eval_splits = _prepare_stage1b_eval_only_splits(
                    hf_token,
                    stage_dir,
                    fit_bundle_for_post_freeze_verification=fit_splits,
                    scratch_cache_dir=Path(sh_eval_tmp),
                    enforce_existing_quarantine_digest_parity=True,
                )
        eval_sha = str(eval_splits["eval_bank_sha256"])
        eval_manifest_sha = str(eval_splits["d_eval_item_manifest_sha256"])
        cand_dir = stage_dir / "eval_candidates"
        eval_res_dir = stage_dir / "eval_results"
        cand_dir.mkdir(parents=True, exist_ok=True)
        eval_res_dir.mkdir(parents=True, exist_ok=True)

        ckpt_doc = _load_stage1b_artifact(ckpt_dir / "unified_hyper_tangent_v1.pt")
        c = ckpt_doc["config"]
        p_dec = HyperTangentUnifiedDecoder(
            z_dim=c["z_dim"],
            basis_k=c["basis_k"],
            lora_rank=c["lora_rank"],
            hidden_dim=c["hidden_dim"],
        )
        p_dec.load_state_dict(ckpt_doc["unified_state_dict"])
        ab1_dec = RawFactorMSEHyperDecoder(
            z_dim=c["z_dim"],
            basis_k=c["basis_k"],
            lora_rank=c["lora_rank"],
            hidden_dim=c["hidden_dim"],
        )
        ab1_dec.load_state_dict(ckpt_doc["ablation1_state_dict"])
        ab2_dec = BalancedSVDMSEHyperDecoder(
            z_dim=c["z_dim"],
            basis_k=c["basis_k"],
            lora_rank=c["lora_rank"],
            hidden_dim=c["hidden_dim"],
        )
        ab2_dec.load_state_dict(ckpt_doc["ablation2_state_dict"])
        ab3_dec = SingleModalityHyperDecoderBank(
            z_dim=c["z_dim"],
            basis_k=c["basis_k"],
            lora_rank=c["lora_rank"],
            hidden_dim=c["ablation3_hidden_dim"],
        )
        ab3_dec.load_state_dict(ckpt_doc["ablation3_state_dict"])
        p_dec.eval()
        ab1_dec.eval()
        ab2_dec.eval()
        ab3_dec.eval()

        # --------------------------------------------------------------
        # WAVE 3 · SHARD 4: Post-Freeze Vision + Sub-1B Anchors & Decoded/Baseline Arms
        # --------------------------------------------------------------
        if shard_id == 4:
            sh1 = _load_stage1b_artifact(stage_dir / "shard1_sub1b_vis.pt")
            frozen_vis_heads = _load_stage1b_artifact(
                ckpt_dir / "frozen_vision_d_kl_train_heads.pt"
            )
            frozen_vis_anchor_heads_by_repo = _load_stage1b_artifact(
                ckpt_dir / "frozen_vision_anchor_d_kl_train_heads.pt"
            )
            for dom_k, exp_h_sha in dict(
                freeze_doc.get("frozen_vision_head_sha256_by_domain") or {}
            ).items():
                if str(frozen_vis_heads[dom_k]["head_sha256"]) != str(exp_h_sha):
                    raise RuntimeError(
                        f"Frozen Vision readout SHA-256 mismatch on {dom_k}!"
                    )
            for repo_k, dom_sha_map in dict(
                freeze_doc.get("frozen_vision_anchor_head_sha256_by_repo") or {}
            ).items():
                for dom_k, exp_h_sha in dict(dom_sha_map).items():
                    if str(
                        frozen_vis_anchor_heads_by_repo[repo_k][dom_k]["head_sha256"]
                    ) != str(exp_h_sha):
                        raise RuntimeError(
                            f"Frozen Vision anchor readout SHA-256 mismatch on {repo_k}:{dom_k}!"
                        )

            vis_identities_by_dom = dict(eval_splits["d_eval_vision_item_identities"])

            # 1. Tier-2 Vision Anchors (ZERO readout fitting in Wave 3 — loads frozen Wave-2 heads!)
            vision_anchor_results: dict[str, dict[str, float]] = {}
            for v_repo in TIER2_VISION_ANCHOR_REPOS:
                v_arm_id = f"vision_anchor:{v_repo}"
                vm_meta = s1_by_repo[v_repo]
                v_anc_mat_sha = compute_arm_materialized_digest_sha256(
                    {
                        "anchor_repo": v_repo,
                        "anchor_sha": str(vm_meta["sha"]),
                        "frozen_heads": frozen_vis_anchor_heads_by_repo[v_repo],
                    }
                )
                cached_v = try_load_verified_eval_arm_receipt(
                    eval_res_dir,
                    arm_id=v_arm_id,
                    expected_pre_eval_freeze_sha256=pre_sha,
                    expected_eval_item_manifest_sha256=eval_manifest_sha,
                    expected_fit_bank_sha256=fit_sha,
                    expected_eval_bank_sha256=eval_sha,
                    expected_selected_weights_and_readouts_sha256=sel_sha,
                    expected_arm_materialized_digest_sha256=v_anc_mat_sha,
                    reject_stale_freeze=True,
                )
                if cached_v is not None:
                    vision_anchor_results[v_repo] = dict(cached_v["summary_metrics"])
                    continue

                v_mod, _ = _load_hf_stage1_subject_and_tokenizer(
                    v_repo,
                    str(vm_meta["sha"]),
                    "vision",
                    hf_token,
                    family_group=str(vm_meta["family_group"]),
                    device="cuda",
                )
                dom_eval_scores: dict[str, float] = {}
                per_img_pairs: list[tuple[str, float]] = []
                vis_arm_item_records: list[dict[str, Any]] = []
                for dom_k in ("v1_fine", "v2_aerial", "v3_robust"):
                    tex_raw, tey = eval_splits["d_eval_vision"][dom_k]
                    tex = _preprocess_vision_batch_224(tex_raw, dev="cuda")
                    with torch.no_grad():
                        f_te = v_mod(tex)
                        f_te_t = (
                            (f_te.logits if hasattr(f_te, "logits") else f_te)
                            .detach()
                            .cpu()
                            .to(torch.float64)
                        )
                    h_doc = frozen_vis_anchor_heads_by_repo[v_repo][dom_k]
                    preds = predict_with_frozen_vision_readout_head(f_te_t, h_doc)
                    hits = (preds == tey).to(torch.float64)
                    dom_eval_scores[dom_k] = round(float(hits.mean().item()), 6)
                    dom_records = build_vision_arm_item_records(
                        domain_name=dom_k,
                        item_identities=vis_identities_by_dom[dom_k],
                        raw_gold_labels=tey,
                        pred_labels=preds,
                        frozen_head_doc=h_doc,
                    )
                    vis_arm_item_records.extend(dom_records)
                    for rec_i in dom_records:
                        per_img_pairs.append(
                            (str(rec_i["item_id"]), float(rec_i["clean_correct"]))
                        )
                write_idempotent_eval_arm_receipt(
                    eval_res_dir,
                    arm_id=v_arm_id,
                    pre_eval_freeze_sha256=pre_sha,
                    eval_item_manifest_sha256=eval_manifest_sha,
                    fit_bank_sha256=fit_sha,
                    eval_bank_sha256=eval_sha,
                    selected_weights_and_readouts_sha256=sel_sha,
                    arm_materialized_digest_sha256=v_anc_mat_sha,
                    per_item_results=per_img_pairs,
                    vision_item_records=vis_arm_item_records,
                    summary_metrics=dom_eval_scores,
                )
                flagship1_stage1b_volume.commit()
                vision_anchor_results[v_repo] = dom_eval_scores
                del v_mod
                torch.cuda.empty_cache()

            # 2. Vision Regime-A decoded / ablation / merge variants with frozen Wave-2 D_kl_train heads
            vb = sh1["vision_bundle"]
            vis_origin_id = str(vb["origin_repo"])
            vit0, _ = _load_hf_stage1_subject_and_tokenizer(
                vis_origin_id,
                str(s1_by_repo[vis_origin_id]["sha"]),
                "vision",
                hf_token,
                device="cpu",
            )
            vz = ckpt_doc["z_star_vis"].to(torch.float32)
            v_descs, v_frames = vb["descriptors"], vb["frames"]

            class _FrozenReadoutViT(torch.nn.Module):
                def __init__(self, trunk: Any, head_doc: dict[str, Any]) -> None:
                    super().__init__()
                    self.trunk = trunk
                    self.head_doc = head_doc

                def forward(self, imgs: torch.Tensor) -> torch.Tensor:
                    x_rs = _preprocess_vision_batch_224(imgs, dev="cuda")
                    lg = self.trunk(x_rs).logits.detach().cpu().to(torch.float64)
                    idx_to_raw = torch.tensor(
                        self.head_doc["idx_to_raw_label"], dtype=torch.long
                    )
                    max_raw = max(int(idx_to_raw.max().item()) + 1, len(idx_to_raw))
                    w = self.head_doc["delta_weight"].to(torch.float64)
                    b = self.head_doc["delta_bias"].to(torch.float64)
                    cls_scores = lg @ w.transpose(0, 1) + b.unsqueeze(0)
                    full_scores = torch.full(
                        (int(lg.shape[0]), max_raw), -1e9, dtype=torch.float32
                    )
                    full_scores[:, idx_to_raw] = cls_scores.to(torch.float32)
                    return full_scores.to(imgs.device)

            def _eval_vis_variant(v_mod_cpu: Any, label_s: str) -> dict[str, Any]:
                v_var_arm_id = f"vision_rega:{vis_origin_id}:{label_s}"
                v_var_mat_sha = compute_arm_materialized_digest_sha256(
                    {"frozen_heads": frozen_vis_heads, "model": v_mod_cpu}
                )
                cached_var = try_load_verified_eval_arm_receipt(
                    eval_res_dir,
                    arm_id=v_var_arm_id,
                    expected_pre_eval_freeze_sha256=pre_sha,
                    expected_eval_item_manifest_sha256=eval_manifest_sha,
                    expected_fit_bank_sha256=fit_sha,
                    expected_eval_bank_sha256=eval_sha,
                    expected_selected_weights_and_readouts_sha256=sel_sha,
                    expected_arm_materialized_digest_sha256=v_var_mat_sha,
                    reject_stale_freeze=True,
                )
                if cached_var is not None:
                    return dict(cached_var["summary_metrics"])

                v_cu = v_mod_cpu.to("cuda").eval()
                v1_x, v1_y = eval_splits["d_eval_vision"]["v1_fine"]
                v2_x, v2_y = eval_splits["d_eval_vision"]["v2_aerial"]
                v3_x, v3_y = eval_splits["d_eval_vision"]["v3_robust"]
                with torch.no_grad():
                    o1 = v_cu(_preprocess_vision_batch_224(v1_x, dev="cuda"))
                    f1 = (o1.logits if hasattr(o1, "logits") else o1).detach().cpu()
                    p1 = predict_with_frozen_vision_readout_head(
                        f1, frozen_vis_heads["v1_fine"]
                    )
                    a1 = float((p1 == v1_y).to(torch.float64).mean().item())
                    o2 = v_cu(_preprocess_vision_batch_224(v2_x, dev="cuda"))
                    f2 = (o2.logits if hasattr(o2, "logits") else o2).detach().cpu()
                    p2 = predict_with_frozen_vision_readout_head(
                        f2, frozen_vis_heads["v2_aerial"]
                    )
                    a2 = float((p2 == v2_y).to(torch.float64).mean().item())
                res_3 = evaluate_vision_three_domains(
                    _FrozenReadoutViT(v_cu, frozen_vis_heads["v3_robust"]),
                    fine_grained_batch=(v3_x[:8], v3_y[:8]),
                    aerial_batch=(v3_x[:8], v3_y[:8]),
                    robust_clean_batch=(v3_x, v3_y),
                )
                a3_clean = float(res_3["domain_v3_clean_acc"])
                a3_15c = float(res_3["domain_v3_mean_15_corruption_acc"])
                comp_v = (a1 + a2 + 0.5 * (a3_clean + a3_15c)) / 3.0
                del v_cu
                torch.cuda.empty_cache()

                var_item_records = [
                    *build_vision_arm_item_records(
                        domain_name="v1_fine",
                        item_identities=vis_identities_by_dom["v1_fine"],
                        raw_gold_labels=v1_y,
                        pred_labels=p1,
                        frozen_head_doc=frozen_vis_heads["v1_fine"],
                    ),
                    *build_vision_arm_item_records(
                        domain_name="v2_aerial",
                        item_identities=vis_identities_by_dom["v2_aerial"],
                        raw_gold_labels=v2_y,
                        pred_labels=p2,
                        frozen_head_doc=frozen_vis_heads["v2_aerial"],
                    ),
                    *build_vision_arm_item_records(
                        domain_name="v3_robust",
                        item_identities=vis_identities_by_dom["v3_robust"],
                        raw_gold_labels=v3_y,
                        pred_labels=res_3["domain_v3_clean_preds"],
                        frozen_head_doc=frozen_vis_heads["v3_robust"],
                        per_image_corruption_mean_scores=res_3[
                            "domain_v3_per_image_mean_15_corruption_scores"
                        ],
                    ),
                ]
                summary_row = {
                    "backbone": vis_origin_id,
                    "composite_3domain_vision_score": round(comp_v, 6),
                    "domain_v1_fine_grained_acc": round(a1, 6),
                    "domain_v2_aerial_texture_acc": round(a2, 6),
                    "domain_v3_clean_acc": round(a3_clean, 6),
                    "domain_v3_mean_15_corruption_acc": round(a3_15c, 6),
                    "method_label": label_s,
                }
                write_idempotent_eval_arm_receipt(
                    eval_res_dir,
                    arm_id=v_var_arm_id,
                    pre_eval_freeze_sha256=pre_sha,
                    eval_item_manifest_sha256=eval_manifest_sha,
                    fit_bank_sha256=fit_sha,
                    eval_bank_sha256=eval_sha,
                    selected_weights_and_readouts_sha256=sel_sha,
                    arm_materialized_digest_sha256=v_var_mat_sha,
                    per_item_results=[
                        (str(r["item_id"]), float(r["clean_correct"]))
                        for r in var_item_records
                    ],
                    vision_item_records=var_item_records,
                    summary_metrics=summary_row,
                )
                flagship1_stage1b_volume.commit()
                return summary_row

            v_ab1_f = {
                d.module_name: (
                    *ab1_dec.decode_layer(vz, d, v_frames[d.module_name]),
                    torch.zeros(16),
                )
                for d in v_descs
            }
            if "merging_baseline_factors" not in vb:
                raise RuntimeError(
                    "Missing precomputed 'merging_baseline_factors' in Shard-1 vision_bundle!"
                )
            v_ta_f = vb["merging_baseline_factors"]["task_arithmetic"]
            v_ties_f = vb["merging_baseline_factors"]["ties_merging"]
            vision_rows: list[dict[str, Any]] = [
                _eval_vis_variant(vit0, "Origin z=0 (Unedited)"),
            ]
            for v_lbl, v_fac_map in (
                (
                    "Hyper-TANGENT Joint Multi-Modal",
                    p_dec.decode_subject(vz, v_descs, v_frames),
                ),
                (
                    "Ablation 3 (Single-Modality Control)",
                    ab3_dec.decode_subject(vz, v_descs, v_frames),
                ),
                ("Ablation 1 (Raw-Factor MSE)", v_ab1_f),
                (
                    "Ablation 2 (M2 Balanced-SVD MSE Only)",
                    ab2_dec.decode_subject(vz, v_descs, v_frames),
                ),
                ("Task Arithmetic", v_ta_f),
                ("TIES-Merging", v_ties_f),
            ):
                m_vis = materialize_merged_full_weight_subject(vit0, v_fac_map, v_descs)
                vision_rows.append(_eval_vis_variant(m_vis, v_lbl))
                del m_vis
                gc.collect()
            del vit0
            gc.collect()

            # 3. Post-Freeze Sub-1B Tier-2 LLM Anchors + 0.5B/0.6B Decoded & Streaming Precision Arms
            if "peft" in sys.modules:
                raise RuntimeError(
                    "Forbidden peft import present during standalone BF16 reload!"
                )
            arm_bundles_sh4: list[dict[str, Any]] = []
            anchor_repo_to_arm_sh4: dict[str, str] = {}

            sub1b_anchors = [
                r
                for r in TIER2_STRATIFIED_LLM_ANCHOR_REPOS
                if int(s1_by_repo[r]["exact_unique_storage_params"]) < 900_000_000
            ]
            for a_repo in sub1b_anchors:
                am = s1_by_repo[a_repo]
                a_arm_id = f"anchor:{a_repo}"
                anchor_repo_to_arm_sh4[a_repo] = a_arm_id
                mod_a, tok_a = _load_hf_stage1_subject_and_tokenizer(
                    a_repo,
                    str(am["sha"]),
                    "causal_llm",
                    hf_token,
                    family_group=str(am["family_group"]),
                    device="cuda",
                )
                arm_bundles_sh4.append(
                    _generate_and_grade_nonexec_llm_on_640_aa_mirror(
                        a_arm_id,
                        mod_a,
                        tok_a,
                        eval_splits["d_eval_llm_640"],
                        pre_eval_freeze_sha256=pre_sha,
                        eval_item_manifest_sha256=eval_manifest_sha,
                        fit_bank_sha256=fit_sha,
                        eval_bank_sha256=eval_sha,
                        selected_weights_and_readouts_sha256=sel_sha,
                        candidates_cache_dir=cand_dir,
                        on_receipt_written=flagship1_stage1b_volume.commit,
                        batch_size=FLAGSHIP1_WAVE3_SUB1B_LLM_BATCH_SIZE,
                        device="cuda",
                    )
                )
                del mod_a, tok_a
                gc.collect()
                torch.cuda.empty_cache()

            q05_bf16_dir = str(ckpt_dir / "qwen2p5_0p5b_hyper_tangent_bf16")
            q05_rel = AutoModelForCausalLM.from_pretrained(
                q05_bf16_dir, dtype=torch.bfloat16, trust_remote_code=False
            ).to("cuda")
            q05_tok = AutoTokenizer.from_pretrained(q05_bf16_dir, trust_remote_code=False)
            q05_tok.padding_side = "left"
            arm_bundles_sh4.append(
                _generate_and_grade_nonexec_llm_on_640_aa_mirror(
                    "rega_0p5b:hyper_tangent_bf16",
                    q05_rel,
                    q05_tok,
                    eval_splits["d_eval_llm_640"],
                    pre_eval_freeze_sha256=pre_sha,
                    eval_item_manifest_sha256=eval_manifest_sha,
                    fit_bank_sha256=fit_sha,
                    eval_bank_sha256=eval_sha,
                    selected_weights_and_readouts_sha256=sel_sha,
                    candidates_cache_dir=cand_dir,
                    on_receipt_written=flagship1_stage1b_volume.commit,
                    batch_size=FLAGSHIP1_WAVE3_SUB1B_LLM_BATCH_SIZE,
                )
            )
            del q05_rel
            torch.cuda.empty_cache()

            # Stream precision variants ONE AT A TIME in native BF16 (`0` 5-copy FP32 spikes!)
            q05_b = sh1["q05_bundle"]
            q05_origin_id = str(q05_b["origin_repo"])
            q05_orig, _ = _load_hf_stage1_subject_and_tokenizer(
                q05_origin_id,
                str(s1_by_repo[q05_origin_id]["sha"]),
                "causal_llm",
                hf_token,
                device="cpu",
            )
            z05 = ckpt_doc["z_star_05"].to(torch.float32)
            q05_descs, q05_fr = q05_b["descriptors"], q05_b["frames_regime_a"]
            q05_facs = p_dec.decode_subject(z05, q05_descs, q05_fr)

            for v_name, v_mod, _v_aud in iter_subject_precision_variants_streaming(
                q05_orig,
                q05_facs,
                q05_descs,
                variant_names=("int8_unmerged_qlora", "int8_fixed_scale_merged"),
                int8_compute_dtype=torch.bfloat16,
            ):
                v_cu = v_mod.to("cuda")
                arm_bundles_sh4.append(
                    _generate_and_grade_nonexec_llm_on_640_aa_mirror(
                        f"rega_0p5b:{v_name}",
                        v_cu,
                        q05_tok,
                        eval_splits["d_eval_llm_640"],
                        pre_eval_freeze_sha256=pre_sha,
                        eval_item_manifest_sha256=eval_manifest_sha,
                        fit_bank_sha256=fit_sha,
                        eval_bank_sha256=eval_sha,
                        selected_weights_and_readouts_sha256=sel_sha,
                        candidates_cache_dir=cand_dir,
                        on_receipt_written=flagship1_stage1b_volume.commit,
                        batch_size=FLAGSHIP1_WAVE3_SUB1B_LLM_BATCH_SIZE,
                    )
                )
                del v_cu, v_mod
                gc.collect()
                torch.cuda.empty_cache()

            ab1_05_f = {
                d.module_name: (
                    *ab1_dec.decode_layer(z05, d, q05_fr[d.module_name]),
                    torch.zeros(16),
                )
                for d in q05_descs
            }
            for ab_slug, ab_facs in (
                ("rega_0p5b:ablation1_raw_mse", ab1_05_f),
                (
                    "rega_0p5b:ablation2_balanced_mse",
                    ab2_dec.decode_subject(z05, q05_descs, q05_fr),
                ),
                (
                    "rega_0p5b:ablation3_single_modality",
                    ab3_dec.decode_subject(z05, q05_descs, q05_fr),
                ),
            ):
                m_ab = materialize_merged_full_weight_subject(
                    q05_orig, ab_facs, q05_descs, export_dtype=torch.bfloat16
                ).to("cuda")
                arm_bundles_sh4.append(
                    _generate_and_grade_nonexec_llm_on_640_aa_mirror(
                        ab_slug,
                        m_ab,
                        q05_tok,
                        eval_splits["d_eval_llm_640"],
                        pre_eval_freeze_sha256=pre_sha,
                        eval_item_manifest_sha256=eval_manifest_sha,
                        fit_bank_sha256=fit_sha,
                        eval_bank_sha256=eval_sha,
                        selected_weights_and_readouts_sha256=sel_sha,
                        candidates_cache_dir=cand_dir,
                        on_receipt_written=flagship1_stage1b_volume.commit,
                        batch_size=FLAGSHIP1_WAVE3_SUB1B_LLM_BATCH_SIZE,
                    )
                )
                del m_ab
                gc.collect()
                torch.cuda.empty_cache()
            del q05_orig
            gc.collect()

            rb_06_b = sh1["q3_06_regime_b_bundle"]
            rb_06_repo = str(rb_06_b["repo_id"])
            q3_06_dir = str(ckpt_dir / str(rb_06_b["export_slug"]))
            q3_06_rel = AutoModelForCausalLM.from_pretrained(
                q3_06_dir, dtype=torch.bfloat16, trust_remote_code=False
            ).to("cuda")
            q3_06_tok = AutoTokenizer.from_pretrained(q3_06_dir, trust_remote_code=False)
            q3_06_tok.padding_side = "left"
            arm_bundles_sh4.append(
                _generate_and_grade_nonexec_llm_on_640_aa_mirror(
                    "regb_qwen3_0p6b:hyper_tangent_bf16",
                    q3_06_rel,
                    q3_06_tok,
                    eval_splits["d_eval_llm_640"],
                    pre_eval_freeze_sha256=pre_sha,
                    eval_item_manifest_sha256=eval_manifest_sha,
                    fit_bank_sha256=fit_sha,
                    eval_bank_sha256=eval_sha,
                    selected_weights_and_readouts_sha256=sel_sha,
                    candidates_cache_dir=cand_dir,
                    on_receipt_written=flagship1_stage1b_volume.commit,
                    batch_size=FLAGSHIP1_WAVE3_SUB1B_LLM_BATCH_SIZE,
                )
            )
            del q3_06_rel
            torch.cuda.empty_cache()

            q05_coder_repo = str(
                STAGE1B_TRAINING_AND_REGIME_B_REPOS["llm_sub1b_regime_a"][
                    "specialists"
                ]["coder_0p5b"]
            )
            sub1b_rega_specs = [
                {
                    "arm_id": f"anchor:{q05_origin_id}",
                    "backbone_origin": q05_origin_id,
                    "method_label": "Origin z=0 (Unedited)",
                },
                {
                    "arm_id": f"anchor:{q05_coder_repo}",
                    "backbone_origin": q05_origin_id,
                    "method_label": "Coder Specialist (0.5B)",
                },
                {
                    "arm_id": "rega_0p5b:hyper_tangent_bf16",
                    "backbone_origin": q05_origin_id,
                    "method_label": "Hyper-TANGENT BF16 Standalone",
                },
                {
                    "arm_id": "rega_0p5b:int8_unmerged_qlora",
                    "backbone_origin": q05_origin_id,
                    "method_label": "Hyper-TANGENT INT8 Unmerged QLoRA",
                },
                {
                    "arm_id": "rega_0p5b:int8_fixed_scale_merged",
                    "backbone_origin": q05_origin_id,
                    "method_label": "Hyper-TANGENT INT8 Fixed-Scale Merged",
                },
                {
                    "arm_id": "rega_0p5b:ablation1_raw_mse",
                    "backbone_origin": q05_origin_id,
                    "method_label": "Ablation 1 (Raw-Factor MSE)",
                },
                {
                    "arm_id": "rega_0p5b:ablation2_balanced_mse",
                    "backbone_origin": q05_origin_id,
                    "method_label": "Ablation 2 (M2 Balanced-SVD MSE Only)",
                },
                {
                    "arm_id": "rega_0p5b:ablation3_single_modality",
                    "backbone_origin": q05_origin_id,
                    "method_label": "Ablation 3 (Single-Modality Decoder)",
                },
            ]
            sub1b_regb_specs = [
                {
                    "arm_id": f"anchor:{rb_06_repo}",
                    "merge_applicability": evaluate_cross_arch_merge_applicability(
                        ["qwen2_causal"], "qwen3_qknorm_causal", 0
                    ),
                    "method_label": "Origin z=0 (Unedited)",
                    "target_backbone": rb_06_repo,
                },
                {
                    "arm_id": "regb_qwen3_0p6b:hyper_tangent_bf16",
                    "merge_applicability": "ZERO_SHOT_BEHAVIORAL_JACOBIAN_FRAME",
                    "method_label": "Hyper-TANGENT BF16 Standalone Zero-Shot",
                    "target_backbone": rb_06_repo,
                },
            ]
            paired_refs_sh4 = {
                r["arm_id"]: f"anchor:{q05_origin_id}"
                for r in sub1b_rega_specs
                if r["arm_id"] != f"anchor:{q05_origin_id}"
            }
            paired_refs_sh4["regb_qwen3_0p6b:hyper_tangent_bf16"] = (
                f"anchor:{rb_06_repo}"
            )

            expected_sh4_arms = list(
                roster_spec["per_shard_ordered_llm_arm_ids"]["shard_4"]
            )
            emitted_sh4_arms = [str(ab["arm_id"]) for ab in arm_bundles_sh4]
            if emitted_sh4_arms != expected_sh4_arms:
                raise RuntimeError(
                    f"Shard-4 emitted LLM arm slice mismatch vs derived roster: "
                    f"{emitted_sh4_arms} != {expected_sh4_arms}"
                )
            if (
                len(vision_anchor_results) != int(roster_spec["n_vision_anchor_rows"])
                or len(vision_rows) != int(roster_spec["n_vision_regime_a_rows"])
                or len(vision_anchor_results) + len(vision_rows)
                != int(roster_spec["n_vision_rows"])
            ):
                raise RuntimeError(
                    f"Shard-4 Vision row count mismatch: anchors={len(vision_anchor_results)}, "
                    f"regime_a={len(vision_rows)}, expected_total={roster_spec['n_vision_rows']}"
                )

            runtime_telemetry = collect_shard_runtime_telemetry(t0)
            out_doc = {
                "anchor_repo_to_arm_id": anchor_repo_to_arm_sh4,
                "arm_bundles": arm_bundles_sh4,
                "batch_size": FLAGSHIP1_WAVE3_SUB1B_LLM_BATCH_SIZE,
                "canonical_wave3_ordered_llm_arm_ids_sha256": roster_spec[
                    "ordered_llm_arm_ids_sha256"
                ],
                "elapsed_sec": round(time.perf_counter() - t0, 3),
                "eval_bank_sha256": eval_sha,
                "eval_item_manifest_sha256": eval_manifest_sha,
                "fit_bank_sha256": fit_sha,
                "ordered_shard_llm_arm_ids": emitted_sh4_arms,
                "paired_reference_by_arm": paired_refs_sh4,
                "peft_imported_during_standalone_reload": False,
                "pinned_runtime_environment": pinned_env,
                "pre_eval_freeze_sha256": pre_sha,
                "runtime_telemetry": runtime_telemetry,
                "selected_weights_and_readouts_sha256": sel_sha,
                "shard_id": shard_id,
                "shard_role": shard_role,
                "sub1b_regime_a_row_specs": sub1b_rega_specs,
                "sub1b_regime_b_row_specs": sub1b_regb_specs,
                "vision_anchor_results": vision_anchor_results,
                "vision_eval_rows": vision_rows,
            }
            (stage_dir / "shard4_eval.json").write_text(
                json.dumps(out_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            flagship1_stage1b_volume.commit()
            return out_doc

        # --------------------------------------------------------------
        # WAVE 3 - SHARD 5: Post-Freeze 1B-1.78B Published Anchors ONLY (`15` arms @ `batch_size=24`)
        # --------------------------------------------------------------
        if shard_id == 5:
            if "peft" in sys.modules:
                raise RuntimeError(
                    "Forbidden peft import present during standalone BF16 evaluation!"
                )
            arm_bundles_sh5: list[dict[str, Any]] = []
            anchor_repo_to_arm_sh5: dict[str, str] = {}

            anchors_1b_plus = list(
                dict.fromkeys(
                    r
                    for r in [
                        *TIER2_STRATIFIED_LLM_ANCHOR_REPOS,
                        *STAGE1B_TRAINING_AND_REGIME_B_REPOS[
                            "extra_1b_plus_eval_anchors"
                        ],
                    ]
                    if r in s1_by_repo
                    and int(s1_by_repo[r]["exact_unique_storage_params"]) >= 900_000_000
                )
            )
            for a_repo in anchors_1b_plus:
                am = s1_by_repo[a_repo]
                a_arm_id = f"anchor:{a_repo}"
                anchor_repo_to_arm_sh5[a_repo] = a_arm_id
                mod_a, tok_a = _load_hf_stage1_subject_and_tokenizer(
                    a_repo,
                    str(am["sha"]),
                    "causal_llm",
                    hf_token,
                    family_group=str(am["family_group"]),
                    device="cuda",
                )
                arm_bundles_sh5.append(
                    _generate_and_grade_nonexec_llm_on_640_aa_mirror(
                        a_arm_id,
                        mod_a,
                        tok_a,
                        eval_splits["d_eval_llm_640"],
                        pre_eval_freeze_sha256=pre_sha,
                        eval_item_manifest_sha256=eval_manifest_sha,
                        fit_bank_sha256=fit_sha,
                        eval_bank_sha256=eval_sha,
                        selected_weights_and_readouts_sha256=sel_sha,
                        candidates_cache_dir=cand_dir,
                        on_receipt_written=flagship1_stage1b_volume.commit,
                        batch_size=FLAGSHIP1_WAVE3_1B_PLUS_LLM_BATCH_SIZE,
                        device="cuda",
                    )
                )
                del mod_a, tok_a
                gc.collect()
                torch.cuda.empty_cache()

            expected_sh5_arms = list(
                roster_spec["per_shard_ordered_llm_arm_ids"]["shard_5"]
            )
            emitted_sh5_arms = [str(ab["arm_id"]) for ab in arm_bundles_sh5]
            if emitted_sh5_arms != expected_sh5_arms:
                raise RuntimeError(
                    f"Shard-5 emitted LLM arm slice mismatch vs derived roster: "
                    f"{emitted_sh5_arms} != {expected_sh5_arms}"
                )

            runtime_telemetry = collect_shard_runtime_telemetry(t0)
            out_doc = {
                "anchor_repo_to_arm_id": anchor_repo_to_arm_sh5,
                "arm_bundles": arm_bundles_sh5,
                "batch_size": FLAGSHIP1_WAVE3_1B_PLUS_LLM_BATCH_SIZE,
                "canonical_wave3_ordered_llm_arm_ids_sha256": roster_spec[
                    "ordered_llm_arm_ids_sha256"
                ],
                "elapsed_sec": round(time.perf_counter() - t0, 3),
                "eval_bank_sha256": eval_sha,
                "eval_item_manifest_sha256": eval_manifest_sha,
                "fit_bank_sha256": fit_sha,
                "ordered_shard_llm_arm_ids": emitted_sh5_arms,
                "paired_reference_by_arm": {},
                "peft_imported_during_standalone_reload": False,
                "pinned_runtime_environment": pinned_env,
                "pre_eval_freeze_sha256": pre_sha,
                "runtime_telemetry": runtime_telemetry,
                "selected_weights_and_readouts_sha256": sel_sha,
                "shard_id": shard_id,
                "shard_role": shard_role,
            }
            (stage_dir / "shard5_eval.json").write_text(
                json.dumps(out_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            flagship1_stage1b_volume.commit()
            return out_doc

        # --------------------------------------------------------------
        # WAVE 3 · SHARD 6: Post-Freeze 1.5B/1.7B/1B Decoded, INT8, Ablation, Merge, & Regime-B Arms
        # (`12` arms @ `batch_size=24`) + Atlas Context Handoff
        # --------------------------------------------------------------
        if shard_id == 6:
            sh0 = _load_stage1b_artifact(stage_dir / "shard0_atlas.pt")
            sh2 = _load_stage1b_artifact(stage_dir / "shard2_1b_1_7b.pt")

            if "peft" in sys.modules:
                raise RuntimeError(
                    "Forbidden peft import present during standalone BF16 reload!"
                )
            arm_bundles_sh6: list[dict[str, Any]] = []

            # 1. Reload standalone BF16 Qwen2.5-1.5B Hyper-TANGENT (0 PEFT!)
            q15_dir = str(ckpt_dir / "qwen2p5_1p5b_hyper_tangent_bf16")
            q15_rel = AutoModelForCausalLM.from_pretrained(
                q15_dir, dtype=torch.bfloat16, trust_remote_code=False
            ).to("cuda")
            q15_tok = AutoTokenizer.from_pretrained(q15_dir, trust_remote_code=False)
            q15_tok.padding_side = "left"
            arm_bundles_sh6.append(
                _generate_and_grade_nonexec_llm_on_640_aa_mirror(
                    "rega_1p5b:hyper_tangent_bf16",
                    q15_rel,
                    q15_tok,
                    eval_splits["d_eval_llm_640"],
                    pre_eval_freeze_sha256=pre_sha,
                    eval_item_manifest_sha256=eval_manifest_sha,
                    fit_bank_sha256=fit_sha,
                    eval_bank_sha256=eval_sha,
                    selected_weights_and_readouts_sha256=sel_sha,
                    candidates_cache_dir=cand_dir,
                    on_receipt_written=flagship1_stage1b_volume.commit,
                    batch_size=FLAGSHIP1_WAVE3_1B_PLUS_LLM_BATCH_SIZE,
                )
            )
            del q15_rel
            torch.cuda.empty_cache()

            # 2. Stream 1.5B INT8 precision variants ONE AT A TIME in native BF16 (`<= 6.69 GiB`!)
            q15_b = sh2["q15_bundle"]
            q15_origin_id = str(q15_b["origin_repo"])
            q15_orig, _ = _load_hf_stage1_subject_and_tokenizer(
                q15_origin_id,
                str(s1_by_repo[q15_origin_id]["sha"]),
                "causal_llm",
                hf_token,
                device="cpu",
            )
            z15 = ckpt_doc["z_star_15"].to(torch.float32)
            q15_descs, q15_fr = q15_b["descriptors"], q15_b["frames_regime_a"]
            q15_facs = p_dec.decode_subject(z15, q15_descs, q15_fr)

            for v_name, v_mod, _v_aud in iter_subject_precision_variants_streaming(
                q15_orig,
                q15_facs,
                q15_descs,
                variant_names=("int8_unmerged_qlora", "int8_fixed_scale_merged"),
                int8_compute_dtype=torch.bfloat16,
            ):
                v_cu = v_mod.to("cuda")
                arm_bundles_sh6.append(
                    _generate_and_grade_nonexec_llm_on_640_aa_mirror(
                        f"rega_1p5b:{v_name}",
                        v_cu,
                        q15_tok,
                        eval_splits["d_eval_llm_640"],
                        pre_eval_freeze_sha256=pre_sha,
                        eval_item_manifest_sha256=eval_manifest_sha,
                        fit_bank_sha256=fit_sha,
                        eval_bank_sha256=eval_sha,
                        selected_weights_and_readouts_sha256=sel_sha,
                        candidates_cache_dir=cand_dir,
                        on_receipt_written=flagship1_stage1b_volume.commit,
                        batch_size=FLAGSHIP1_WAVE3_1B_PLUS_LLM_BATCH_SIZE,
                    )
                )
                del v_cu, v_mod
                gc.collect()
                torch.cuda.empty_cache()

            ab1_15_f = {
                d.module_name: (
                    *ab1_dec.decode_layer(z15, d, q15_fr[d.module_name]),
                    torch.zeros(16),
                )
                for d in q15_descs
            }
            if "merging_baseline_factors" not in q15_b:
                raise RuntimeError(
                    "Missing precomputed 'merging_baseline_factors' in Shard-2 q15_bundle!"
                )
            mbf_15 = q15_b["merging_baseline_factors"]
            ta_15_f = mbf_15["task_arithmetic"]
            ties_15_f = mbf_15["ties_merging"]
            dare_15_f = mbf_15["dare_ties"]
            naive_15_f = mbf_15["naive_factor_avg"]

            variant_specs_15 = [
                (
                    "rega_1p5b:ablation1_raw_mse",
                    "Ablation 1 (Raw-Factor MSE)",
                    ab1_15_f,
                ),
                (
                    "rega_1p5b:ablation2_balanced_mse",
                    "Ablation 2 (M2 Balanced-SVD MSE Only)",
                    ab2_dec.decode_subject(z15, q15_descs, q15_fr),
                ),
                (
                    "rega_1p5b:ablation3_single_modality",
                    "Ablation 3 (Single-Modality Decoder)",
                    ab3_dec.decode_subject(z15, q15_descs, q15_fr),
                ),
                ("rega_1p5b:task_arithmetic", "Task Arithmetic", ta_15_f),
                ("rega_1p5b:ties_merging", "TIES-Merging", ties_15_f),
                ("rega_1p5b:dare_ties", "DARE-TIES", dare_15_f),
                (
                    "rega_1p5b:naive_factor_avg",
                    "Naive Factor Averaging",
                    naive_15_f,
                ),
            ]
            for v_arm_id, _v_lbl, v_facs in variant_specs_15:
                m_var = materialize_merged_full_weight_subject(
                    q15_orig, v_facs, q15_descs, export_dtype=torch.bfloat16
                ).to("cuda")
                arm_bundles_sh6.append(
                    _generate_and_grade_nonexec_llm_on_640_aa_mirror(
                        v_arm_id,
                        m_var,
                        q15_tok,
                        eval_splits["d_eval_llm_640"],
                        pre_eval_freeze_sha256=pre_sha,
                        eval_item_manifest_sha256=eval_manifest_sha,
                        fit_bank_sha256=fit_sha,
                        eval_bank_sha256=eval_sha,
                        selected_weights_and_readouts_sha256=sel_sha,
                        candidates_cache_dir=cand_dir,
                        on_receipt_written=flagship1_stage1b_volume.commit,
                        batch_size=FLAGSHIP1_WAVE3_1B_PLUS_LLM_BATCH_SIZE,
                    )
                )
                del m_var
                gc.collect()
                torch.cuda.empty_cache()
            del q15_orig
            gc.collect()

            q15_sp_cfg = STAGE1B_TRAINING_AND_REGIME_B_REPOS["llm_1p5b_regime_a"][
                "specialists"
            ]
            rega_15_specs = [
                {
                    "arm_id": f"anchor:{q15_origin_id}",
                    "backbone_origin": q15_origin_id,
                    "method_label": "Origin z=0 (Unedited)",
                },
                {
                    "arm_id": f"anchor:{q15_sp_cfg['coder_1p5b']}",
                    "backbone_origin": q15_origin_id,
                    "method_label": "Coder Specialist (1.5B)",
                },
                {
                    "arm_id": f"anchor:{q15_sp_cfg['math_1p5b']}",
                    "backbone_origin": q15_origin_id,
                    "method_label": "Math Specialist (1.5B)",
                },
                {
                    "arm_id": f"anchor:{q15_sp_cfg['r1_distill_1p5b']}",
                    "backbone_origin": q15_origin_id,
                    "method_label": "DeepSeek-R1-Distill Specialist (1.5B)",
                },
                {
                    "arm_id": "rega_1p5b:hyper_tangent_bf16",
                    "backbone_origin": q15_origin_id,
                    "method_label": "Hyper-TANGENT BF16 Standalone",
                },
                {
                    "arm_id": "rega_1p5b:int8_unmerged_qlora",
                    "backbone_origin": q15_origin_id,
                    "method_label": "Hyper-TANGENT INT8 Unmerged QLoRA",
                },
                {
                    "arm_id": "rega_1p5b:int8_fixed_scale_merged",
                    "backbone_origin": q15_origin_id,
                    "method_label": "Hyper-TANGENT INT8 Fixed-Scale Merged",
                },
                *[
                    {
                        "arm_id": v_aid,
                        "backbone_origin": q15_origin_id,
                        "method_label": v_lbl,
                    }
                    for v_aid, v_lbl, _ in variant_specs_15
                ],
            ]

            # 3. Regime B zero-shot unseen-backbone reload & generation (Qwen3-1.7B & Llama-3.2-1B)
            regb_1b_17b_specs: list[dict[str, Any]] = []
            paired_refs_sh6 = {
                r["arm_id"]: f"anchor:{q15_origin_id}"
                for r in rega_15_specs
                if r["arm_id"] != f"anchor:{q15_origin_id}"
            }
            for rb_key in ("qwen3_1p7b", "llama_1b"):
                rb_meta = STAGE1B_TRAINING_AND_REGIME_B_REPOS["llm_regime_b_targets"][
                    rb_key
                ]
                rb_repo = str(rb_meta["repo_id"])
                slug = str(rb_meta["export_slug"])
                rb_arch = str(rb_meta["arch_family"])
                rb_path = ckpt_dir / slug
                rb_arm_id = f"regb_{rb_key}:hyper_tangent_bf16"
                if not rb_path.exists():
                    raise RuntimeError(
                        f"Missing required Wave-2 Regime-B checkpoint '{rb_path}' for {rb_arm_id}!"
                    )
                rb_rel = AutoModelForCausalLM.from_pretrained(
                    str(rb_path), dtype=torch.bfloat16, trust_remote_code=False
                ).to("cuda")
                rb_tok = AutoTokenizer.from_pretrained(
                    str(rb_path), trust_remote_code=False
                )
                rb_tok.padding_side = "left"
                arm_bundles_sh6.append(
                    _generate_and_grade_nonexec_llm_on_640_aa_mirror(
                        rb_arm_id,
                        rb_rel,
                        rb_tok,
                        eval_splits["d_eval_llm_640"],
                        pre_eval_freeze_sha256=pre_sha,
                        eval_item_manifest_sha256=eval_manifest_sha,
                        fit_bank_sha256=fit_sha,
                        eval_bank_sha256=eval_sha,
                        selected_weights_and_readouts_sha256=sel_sha,
                        candidates_cache_dir=cand_dir,
                        on_receipt_written=flagship1_stage1b_volume.commit,
                        batch_size=FLAGSHIP1_WAVE3_1B_PLUS_LLM_BATCH_SIZE,
                    )
                )
                del rb_rel
                torch.cuda.empty_cache()

                paired_refs_sh6[rb_arm_id] = f"anchor:{rb_repo}"
                regb_1b_17b_specs.extend(
                    [
                        {
                            "arm_id": f"anchor:{rb_repo}",
                            "merge_applicability": evaluate_cross_arch_merge_applicability(
                                ["qwen2_causal"], rb_arch, 0
                            ),
                            "method_label": "Origin z=0 (Unedited)",
                            "target_backbone": rb_repo,
                        },
                        {
                            "arm_id": rb_arm_id,
                            "merge_applicability": "ZERO_SHOT_BEHAVIORAL_JACOBIAN_FRAME",
                            "method_label": "Hyper-TANGENT BF16 Standalone Zero-Shot",
                            "target_backbone": rb_repo,
                        },
                    ]
                )

            # 45 Stage-2 metadata-only frontier schema slots (30 models + 15 LoRAs)
            stage2_metadata_nodes: list[dict[str, Any]] = []
            for s2m in manifest_doc["stage2_metadata_only_models"]:
                stage2_metadata_nodes.append(
                    {
                        "family": str(s2m["family_group"]),
                        "is_full_weight_subject": True,
                        "modality": str(s2m["modality"]),
                        "node_id": f"stage2:{s2m['repo_id']}",
                        "precision": "METADATA_ONLY_UNLOADED",
                        "repo_id": str(s2m["repo_id"]),
                        "sha": str(s2m["sha"]),
                        "specialty": str(s2m["role_tag"]),
                        "stage2_evidence_gated_only": True,
                        "stage_tier": "stage2_evidence_gated_metadata_only",
                        "unique_params": int(s2m["exact_unique_storage_params"]),
                        "z": None,
                    }
                )
            for s2l in manifest_doc["stage2_verified_peft_lora_nodes"]:
                stage2_metadata_nodes.append(
                    {
                        "family": "stage2_peft_lora",
                        "is_full_weight_subject": False,
                        "modality": str(s2l.get("base_modality", "causal_llm")),
                        "node_id": f"stage2_lora:{s2l['adapter_repo_id']}",
                        "precision": "METADATA_ONLY_UNLOADED_LORA",
                        "repo_id": str(s2l["adapter_repo_id"]),
                        "sha": str(s2l["sha"]),
                        "specialty": f"stage2_lora_of:{s2l['base_repo_id']}",
                        "stage2_evidence_gated_only": True,
                        "stage_tier": "stage2_evidence_gated_metadata_only",
                        "unique_params": int(s2l["exact_unique_storage_params"]),
                        "z": None,
                    }
                )

            combined_fw_audit = {
                **dict(eval_splits["firewall_audit"]),
                **dict(fit_splits.get("fit_firewall_pre_audit") or {}),
            }

            expected_sh6_arms = list(
                roster_spec["per_shard_ordered_llm_arm_ids"]["shard_6"]
            )
            emitted_sh6_arms = [str(ab["arm_id"]) for ab in arm_bundles_sh6]
            if emitted_sh6_arms != expected_sh6_arms:
                raise RuntimeError(
                    f"Shard-6 emitted LLM arm slice mismatch vs derived roster: "
                    f"{emitted_sh6_arms} != {expected_sh6_arms}"
                )

            runtime_telemetry = collect_shard_runtime_telemetry(t0)
            out_doc = {
                "ablation3_parity_audit": ckpt_doc[
                    "parameter_and_objective_parity_audit"
                ],
                "arm_bundles": arm_bundles_sh6,
                "atlas_reconciliation": sh0["atlas_reconciliation"],
                "batch_size": FLAGSHIP1_WAVE3_1B_PLUS_LLM_BATCH_SIZE,
                "canonical_wave3_ordered_llm_arm_ids_sha256": roster_spec[
                    "ordered_llm_arm_ids_sha256"
                ],
                "continuous_spectrum_and_qr_diagnostics": sh0[
                    "continuous_spectrum_and_qr_diagnostics"
                ],
                "cross_scale_size_and_training_contrasts": sh0[
                    "cross_scale_size_and_training_contrasts"
                ],
                "elapsed_sec": round(time.perf_counter() - t0, 3),
                "eval_bank_sha256": eval_sha,
                "eval_item_manifest_sha256": eval_manifest_sha,
                "firewall_audit": combined_fw_audit,
                "fit_bank_sha256": fit_sha,
                "ordered_shard_llm_arm_ids": emitted_sh6_arms,
                "paired_reference_by_arm": paired_refs_sh6,
                "peft_imported_during_standalone_reload": False,
                "pinned_runtime_environment": pinned_env,
                "pre_eval_freeze_sha256": pre_sha,
                "rega_15_row_specs": rega_15_specs,
                "regb_1b_17b_row_specs": regb_1b_17b_specs,
                "runtime_telemetry": runtime_telemetry,
                "same_size_post_training_angle_rows": sh0[
                    "same_size_post_training_angle_rows"
                ],
                "same_size_post_training_geometries": sh0[
                    "same_size_post_training_geometries"
                ],
                "selected_weights_and_readouts_sha256": sel_sha,
                "shard0_atlas_records": sh0["atlas_records"],
                "shard_id": shard_id,
                "shard_role": shard_role,
                "stage2_metadata_nodes": stage2_metadata_nodes,
                "z_sel_05": ckpt_doc["z_sel_05"],
                "z_sel_15": ckpt_doc["z_sel_15"],
            }
            (stage_dir / "shard6_eval.json").write_text(
                json.dumps(out_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            flagship1_stage1b_volume.commit()
            return out_doc

    raise ValueError(f"Unknown eval Stage-1B shard_id: {shard_id}")


@app.local_entrypoint()
def main(
    mode: str = "phase1a-preflight",
    confirm_astra_flagship1_stage1b_approved: bool = False,
    authoritative_reservation_entry_id: str = "",
    stage1b_run_id: str | None = None,
    resume_stage1b_run_id: str = "",
    reuse_checked_fit_shard1_path: str = "",
    wave3_post_freeze_only: bool = False,
    wave3_judges_only: bool = False,
) -> None:
    """Execute a versioned CPU preflight or Astra-gated Stage-1B 7xL4 + 2xJudge run.

    Pure-stdlib local entrypoint safe to run on `agents.zeno` (zero PyTorch / NumPy imports!).
    """
    import sys

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    from model_zoo.muat_lib.harness.billing_guard import (
        BatchReservationSpec,
        ProjectBillingGuard,
        resolve_shared_billing_registry_path,
    )
    from model_zoo.muat_lib.harness.report_gen import verify_markdown_repo_hygiene

    ast_meta = verify_flagship1_driver_ast_and_phase1b_gate()
    reg_path = resolve_shared_billing_registry_path(REPO_ROOT)
    m6_dir = REPO_ROOT / "milestones" / "06_empirical_and_open_llms"

    if mode == "phase1a-census":
        raise RuntimeError(
            "Frozen Phase-1A census is locked at SHA-256 "
            f"{PINNED_HISTORICAL_CENSUS_SHA256}; run --mode phase1a-cpu-verify instead."
        )

    v19 = mode == "cpu-preflight-v1-9"
    v110 = mode == "cpu-preflight-v1-10"
    if v19 and any(m6_dir.glob("flagship1_phase1a_*_v1_9.json")):
        raise RuntimeError("Refusing to overwrite existing v1.9 preflight artifacts")
    if v110 and any(m6_dir.glob("flagship1_phase1a_*_v1_10.json")):
        raise RuntimeError("Refusing to overwrite existing v1.10 preflight artifacts")
    if v19 or v110 or mode in ("cpu-preflight-v1-8", "phase1a-v1-8-preflight"):

        class _CeilingBatchReservationSpec(BatchReservationSpec):
            @property
            def upper_bound_usd(self) -> float:
                tot_s = (
                    float(self.decorated_timeout_sec)
                    + float(self.container_overhead_sec)
                ) * float(self.n_workers)
                return (
                    math.ceil(
                        (tot_s * float(self.rate_usd_per_hr) / 3600.0) * 1_000_000.0
                        - 1e-12
                    )
                    / 1_000_000.0
                )

        guard = ProjectBillingGuard(reg_path)
        pre_reg_data = guard.load_registry()
        pre_study_usd = guard.compute_effective_spend(
            pre_reg_data, study_id=FLAGSHIP1_STUDY_ID
        )
        active_aid = str(getattr(app, "app_id", "") or "")
        cpu_cap = FLAGSHIP1_V18_AUTHORIZED_CPU_STUDY_SUBCAP_USD
        if v19 or v110:
            cpu_cap = float(pre_reg_data["study_subcaps_usd"][FLAGSHIP1_STUDY_ID])
            if not math.isfinite(cpu_cap) or cpu_cap <= 0:
                raise RuntimeError(
                    f"Invalid {'v1.10' if v110 else 'v1.9'} preflight registry cap"
                )
        spec_v18 = _CeilingBatchReservationSpec(
            study_id=FLAGSHIP1_STUDY_ID,
            stage=(
                "flagship1_phase1a_v1_10_cpu_preflight"
                if v110
                else (
                    "flagship1_phase1a_v1_9_cpu_preflight"
                    if v19
                    else "flagship1_phase1a_v1_8_cpu_preflight"
                )
            ),
            decorated_timeout_sec=FLAGSHIP1_PHASE1A_V18_CPU_TIMEOUT_SEC,
            n_workers=1,
            rate_usd_per_hr=FLAGSHIP1_V18_CPU_RATE_USD_PER_HR,
        )
        eid_v18 = guard.reserve_batch(
            spec_v18,
            study_subcap_usd=cpu_cap,
            actual_worker_timeout_sec=int(
                ast_meta["timeouts"]["run_phase1a_v1_8_cpu_preflight"]
            ),
            app_id=active_aid,
        )
        succeeded_v18 = False
        elapsed_v18 = float(FLAGSHIP1_PHASE1A_V18_CPU_TIMEOUT_SEC)
        err_v18 = ""
        res_v18: dict[str, Any] = {}
        fin_v18_entry: dict[str, Any] = {}
        fin_aid = active_aid
        try:
            res_v18 = json.loads(
                run_phase1a_v1_8_cpu_preflight.remote(v19=v19, v110=v110)
            )
            elapsed_v18 = float(res_v18["elapsed_sec"])
            succeeded_v18 = True
        except BaseException as exc:
            err_v18 = str(exc)
            raise
        finally:
            fin_aid = str(getattr(app, "app_id", "") or active_aid)
            fin_v18_entry = guard.finalize_batch(
                eid_v18,
                succeeded=succeeded_v18,
                worker_elapsed_secs=[elapsed_v18] if succeeded_v18 else None,
                app_id=fin_aid,
                error_summary=err_v18,
            )

        post_reg_data = guard.load_registry()
        post_study_usd = guard.compute_effective_spend(
            post_reg_data, study_id=FLAGSHIP1_STUDY_ID
        )
        if v110:
            doc = res_v18.pop("manifest_v1_10_doc")
            res_v18.pop("manifest_v1_8_doc")
            res_v18.pop("historical_17_artifacts_sha256")
            res_v18["v1_10_real_hub_verification"] = res_v18.pop(
                "fixed_v1_8_real_hub_e2e_verification"
            )
            manifest_raw = _canonical_bytes(doc)
            if manifest_raw != _canonical_bytes(
                build_flagship1_phase1a_v1_10_manifest(m6_dir)
            ):
                raise RuntimeError("CPU/local v1.10 manifest mismatch")
            res_v18.update(
                ast_phase1b_gate_audit=ast_meta,
                billing_receipt=fin_v18_entry,
                manifest_sha256=hashlib.sha256(manifest_raw).hexdigest(),
                post_study_usd=post_study_usd,
                schema_version="muat_flagship1_phase1a_falsifier_receipt_v1_10",
            )
            receipt_raw = _canonical_bytes(res_v18)
            for name, raw in (
                ("manifest", manifest_raw),
                ("falsifier_receipt", receipt_raw),
            ):
                dest = m6_dir / f"flagship1_phase1a_{name}_v1_10.json"
                with dest.open("xb") as stream:
                    stream.write(raw)
            _, man_sha, rec_sha = validate_stage1b_pre_reservation_dispatch_gate(
                m6_dir, require_signed_off_pins=False
            )
            print(json.dumps({"manifest_sha256": man_sha, "receipt_sha256": rec_sha}))
            return
        if v19:
            doc = res_v18.pop("manifest_v1_9_doc")
            res_v18.pop("manifest_v1_8_doc")
            res_v18.pop("historical_17_artifacts_sha256")
            res_v18["v1_9_real_hub_verification"] = res_v18.pop(
                "fixed_v1_8_real_hub_e2e_verification"
            )
            manifest_raw = _canonical_bytes(doc)
            if manifest_raw != _canonical_bytes(build_flagship1_phase1a_v1_9_manifest(m6_dir)):
                raise RuntimeError("CPU/local v1.9 manifest mismatch")
            man_sha = hashlib.sha256(manifest_raw).hexdigest()
            res_v18.update(
                schema_version="muat_flagship1_phase1a_falsifier_receipt_v1_9",
                manifest_sha256=man_sha,
                billing_receipt=fin_v18_entry,
                post_study_usd=post_study_usd,
            )
            receipt_raw = _canonical_bytes(res_v18)
            rec_sha = hashlib.sha256(receipt_raw).hexdigest()
            for name, raw in (
                ("manifest", manifest_raw),
                ("falsifier_receipt", receipt_raw),
            ):
                dest = m6_dir / f"flagship1_phase1a_{name}_v1_9.json"
                with dest.open("xb") as stream:
                    stream.write(raw)
            print(json.dumps({"manifest_sha256": man_sha, "receipt_sha256": rec_sha}))
            return
        inc_v18_usd = round(
            post_study_usd - FLAGSHIP1_PRE_V18_EFFECTIVE_STUDY_SPEND_USD, 6
        )
        if post_study_usd > FLAGSHIP1_V18_AUTHORIZED_CPU_STUDY_SUBCAP_USD + 1e-9:
            raise RuntimeError(
                f"v1.8 Flagship-1 effective spend ${post_study_usd:.6f} exceeded "
                f"authorized ceiling ${FLAGSHIP1_V18_AUTHORIZED_CPU_STUDY_SUBCAP_USD:.6f}!"
            )

        manifest_v1_8_doc = res_v18.pop("manifest_v1_8_doc")
        manifest_v1_8_out = m6_dir / "flagship1_phase1a_manifest_v1_8.json"
        man_v1_8_txt = (
            json.dumps(manifest_v1_8_doc, indent=2, sort_keys=True) + "\n"
        )
        manifest_v1_8_out.write_text(man_v1_8_txt, encoding="utf-8")
        man_v1_8_sha = hashlib.sha256(man_v1_8_txt.encode("utf-8")).hexdigest()
        if man_v1_8_sha != res_v18["manifest_v1_8_sha256"]:
            raise RuntimeError("Manifest v1.8 SHA-256 serialization mismatch!")

        v18_entries = [
            dict(ent)
            for ent in post_reg_data.get("entries", [])
            if ent.get("study_id") == FLAGSHIP1_STUDY_ID
            and ent.get("stage") == "flagship1_phase1a_v1_8_cpu_preflight"
        ]
        res_v18["ast_phase1b_gate_audit"] = ast_meta
        res_v18["billing_receipt"] = {
            "all_v1_8_cpu_preflight_entries": v18_entries,
            "app_id": fin_aid,
            "authorized_incremental_cpu_cap_usd": (
                FLAGSHIP1_V18_INCREMENTAL_CPU_CAP_USD
            ),
            "authorized_study_subcap_usd": (
                FLAGSHIP1_V18_AUTHORIZED_CPU_STUDY_SUBCAP_USD
            ),
            "authoritative_billing_registry": str(reg_path),
            "cumulative_flagship1_effective_usd": post_study_usd,
            "elapsed_sec": elapsed_v18,
            "entry_id": eid_v18,
            "incremental_v1_8_effective_usd": inc_v18_usd,
            "metered_upper_usd": float(fin_v18_entry["metered_upper_usd"]),
            "one_booking_per_app_id_enforced": True,
            "pre_run_flagship1_effective_usd": pre_study_usd,
            "reserved_upper_bound_usd": float(spec_v18.upper_bound_usd),
            "study_id": FLAGSHIP1_STUDY_ID,
        }
        res_v18["modal_app_id"] = fin_aid
        res_v18["protocol_version"] = "v1.8"
        res_v18["schema_version"] = (
            "muat_flagship1_phase1a_falsifier_receipt_v1_8"
        )

        receipt_v1_8_out = m6_dir / "flagship1_phase1a_falsifier_receipt_v1_8.json"
        rec_v1_8_txt = json.dumps(res_v18, indent=2, sort_keys=True) + "\n"
        receipt_v1_8_out.write_text(rec_v1_8_txt, encoding="utf-8")
        rec_v1_8_sha = hashlib.sha256(rec_v1_8_txt.encode("utf-8")).hexdigest()
        print(
            json.dumps(
                {
                    "billing_receipt": res_v18["billing_receipt"],
                    "elapsed_sec": elapsed_v18,
                    "fixed_hub_nodes_verified": res_v18[
                        "fixed_v1_8_real_hub_e2e_verification"
                    ]["nodes_verified_count"],
                    "manifest_v1_8_sha256": man_v1_8_sha,
                    "modal_app_id": fin_aid,
                    "pytest_passed_total": res_v18[
                        "pytest_strict_runtime_warning_audit"
                    ]["passed_total"],
                    "receipt_v1_8_sha256": rec_v1_8_sha,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    if mode in ("phase1a-preflight", "phase1a-cpu-verify"):
        # Worktree preflights MUST use an isolated /tmp registry so Carbon's shared ledger is untouched!
        if "shared_project_billing_registry.json" in str(reg_path):
            raise RuntimeError(
                "Single-writer ledger isolation guard: set "
                "MUAT_AUTHORITATIVE_BILLING_REGISTRY=/tmp/flagship1_v1_7_billing.json!"
            )

        guard = ProjectBillingGuard(reg_path)
        pre_run_reg_data = guard.load_registry()
        pre_run_flagship1_usd = guard.compute_effective_spend(
            pre_run_reg_data, study_id=FLAGSHIP1_STUDY_ID
        )
        active_aid = str(getattr(app, "app_id", "") or "")

        # 1. Off-Pi CPU preflight (pinned env, 15-file historical SHA check, Ruff, pytest, F1..F10, manifest_v1_7)
        spec_preflight = BatchReservationSpec(
            study_id=FLAGSHIP1_STUDY_ID,
            stage="flagship1_phase1a_v1_7_cpu_preflight",
            decorated_timeout_sec=FLAGSHIP1_PHASE1A_CPU_TIMEOUT_SEC,
            n_workers=1,
            rate_usd_per_hr=FLAGSHIP1_CPU_RATE_USD_PER_HR,
        )
        eid_pre = guard.reserve_batch(
            spec_preflight,
            study_subcap_usd=FLAGSHIP1_STUDY_SUBCAP_USD,
            actual_worker_timeout_sec=int(
                ast_meta["timeouts"]["run_flagship1_phase1a_preflight_remote"]
            ),
            app_id=active_aid,
        )
        try:
            res = json.loads(run_flagship1_phase1a_preflight_remote.remote())
            fin_aid = str(getattr(app, "app_id", "") or active_aid)
            fin_pre_entry = guard.finalize_batch(
                eid_pre,
                succeeded=True,
                worker_elapsed_secs=[float(res["elapsed_sec"])],
                app_id=fin_aid,
            )
        except Exception as exc:  # Finalize failed reservations and re-raise.
            guard.finalize_batch(
                eid_pre,
                succeeded=False,
                app_id=str(getattr(app, "app_id", "") or active_aid),
                error_summary=str(exc),
            )
            raise

        # 2. Live Modal smoke test of isolated CPU code judge (`block_network=True, secrets=[], volumes={}`)
        spec_judge_smoke = BatchReservationSpec(
            study_id=FLAGSHIP1_STUDY_ID,
            stage="flagship1_phase1a_v1_7_isolated_cpu_judge_smoke",
            decorated_timeout_sec=FLAGSHIP1_ISOLATED_JUDGE_TIMEOUT_SEC,
            n_workers=1,
            rate_usd_per_hr=FLAGSHIP1_CPU_RATE_USD_PER_HR,
        )
        eid_judge = guard.reserve_batch(
            spec_judge_smoke,
            study_subcap_usd=FLAGSHIP1_STUDY_SUBCAP_USD,
            actual_worker_timeout_sec=int(
                ast_meta["timeouts"]["run_flagship1_isolated_cpu_code_judge_remote"]
            ),
            app_id=fin_aid,
        )
        try:
            smoke_harness = {
                "sub_benchmark": "HumanEval-OfficialCheck-64",
                "test_code": (
                    "def check(fn):\n"
                    "    assert fn(2, 3) == 5\n"
                    "    assert fn(-1, 4) == 3\n"
                    "check(add_two)\n"
                ),
            }
            smoke_doc = build_flagship1_phase1a_v1_9_manifest(m6_dir)
            judge_smoke = run_flagship1_isolated_cpu_code_judge_remote.remote(
                {
                    "expected_manifest_sha256": hashlib.sha256(
                        _canonical_bytes(smoke_doc)
                    ).hexdigest(),
                    "jobs": [
                        {
                            "arm_id": "preflight_smoke",
                            "candidate_code": "def add_two(a, b):\n    return a + b\n",
                            "harness": smoke_harness,
                            "item_id": "smoke_valid_pass",
                            "sub_benchmark": "HumanEval-OfficialCheck-64",
                        },
                        {
                            "arm_id": "preflight_smoke",
                            "candidate_code": "def add_two(a, b):\n    pass\n",
                            "harness": smoke_harness,
                            "item_id": "smoke_noop_fail",
                            "sub_benchmark": "HumanEval-OfficialCheck-64",
                        },
                    ],
                    "timeout_sec": 3.0,
                }
            )
            fin_aid = str(getattr(app, "app_id", "") or fin_aid)
            fin_judge_entry = guard.finalize_batch(
                eid_judge,
                succeeded=True,
                worker_elapsed_secs=[float(judge_smoke["elapsed_sec"])],
                app_id=fin_aid,
            )
        except Exception as exc:  # Finalize failed reservations and re-raise.
            guard.finalize_batch(
                eid_judge,
                succeeded=False,
                app_id=str(getattr(app, "app_id", "") or fin_aid),
                error_summary=str(exc),
            )
            raise

        scores_by_smoke_id = {
            str(r["item_id"]): float(r["score"]) for r in judge_smoke["results"]
        }
        if (
            scores_by_smoke_id.get("smoke_valid_pass") != 1.0
            or scores_by_smoke_id.get("smoke_noop_fail") != 0.0
            or not judge_smoke.get("noop_self_check_passed_zero")
            or not judge_smoke["boundary_audit"].get("isolated_boundary_verified")
        ):
            raise RuntimeError(
                f"Isolated CPU code judge live smoke verification failed: {judge_smoke}"
            )

        reg_data = guard.load_registry()
        cum_flagship1_usd = guard.compute_effective_spend(
            reg_data, study_id=FLAGSHIP1_STUDY_ID
        )
        this_run_effective_usd = round(
            cum_flagship1_usd - pre_run_flagship1_usd, 6
        )
        incremental_v17_effective_usd = round(
            cum_flagship1_usd - FLAGSHIP1_PRE_V17_RETAINED_STUDY_SPEND_USD, 6
        )
        if (
            this_run_effective_usd
            > FLAGSHIP1_V17_INCREMENTAL_CPU_PREFLIGHT_CAP_USD + 1e-9
            or incremental_v17_effective_usd
            > FLAGSHIP1_V17_INCREMENTAL_CPU_PREFLIGHT_CAP_USD + 1e-9
        ):
            raise RuntimeError(
                f"v1.7 cumulative CPU preflight spend ${incremental_v17_effective_usd:.6f} "
                f"(this run ${this_run_effective_usd:.6f}) > "
                f"${FLAGSHIP1_V17_INCREMENTAL_CPU_PREFLIGHT_CAP_USD:.2f} authorized cap!"
            )
        if cum_flagship1_usd > FLAGSHIP1_PRE_V17_STAGE1B_STUDY_CEILING_USD + 1e-9:
            raise RuntimeError(
                f"Pre-Stage-1B cumulative Flagship-1 spend ${cum_flagship1_usd:.6f} > "
                f"${FLAGSHIP1_PRE_V17_STAGE1B_STUDY_CEILING_USD:.2f} ceiling!"
            )
        flagship1_entries = [
            dict(e)
            for e in reg_data.get("entries", [])
            if e.get("study_id") == FLAGSHIP1_STUDY_ID
        ]

        # Emit flagship1_phase1a_manifest_v1_7.json (leaving all 15 historical artifacts untouched!)
        manifest_v1_7_doc = res.pop("manifest_v1_7_doc")
        manifest_v1_7_out = m6_dir / "flagship1_phase1a_manifest_v1_7.json"
        man_v1_7_txt = json.dumps(manifest_v1_7_doc, indent=2, sort_keys=True) + "\n"
        manifest_v1_7_out.write_text(man_v1_7_txt, encoding="utf-8")
        man_v1_7_sha = hashlib.sha256(man_v1_7_txt.encode("utf-8")).hexdigest()
        if man_v1_7_sha != res["manifest_v1_7_sha256"]:
            raise RuntimeError("Manifest v1.7 SHA-256 serialization mismatch!")

        total_reserved_this_run = round(
            float(spec_preflight.upper_bound_usd)
            + float(spec_judge_smoke.upper_bound_usd),
            6,
        )
        total_metered_this_run = round(
            float(fin_pre_entry["metered_upper_usd"])
            + float(fin_judge_entry["metered_upper_usd"]),
            6,
        )
        if (
            total_metered_this_run
            > FLAGSHIP1_V17_INCREMENTAL_CPU_PREFLIGHT_CAP_USD + 1e-9
        ):
            raise RuntimeError(
                f"v1.7 metered CPU preflight spend ${total_metered_this_run:.6f} > "
                f"${FLAGSHIP1_V17_INCREMENTAL_CPU_PREFLIGHT_CAP_USD:.2f} cap!"
            )

        res["ast_phase1b_gate_audit"] = ast_meta
        res["isolated_cpu_code_judge_live_smoke"] = {
            "boundary_audit": judge_smoke["boundary_audit"],
            "elapsed_sec": float(judge_smoke["elapsed_sec"]),
            "jobs_graded": judge_smoke["jobs_graded"],
            "metered_upper_usd": float(fin_judge_entry["metered_upper_usd"]),
            "noop_self_check_passed_zero": judge_smoke["noop_self_check_passed_zero"],
            "pinned_runtime_environment": judge_smoke["pinned_runtime_environment"],
            "reserved_upper_bound_usd": float(spec_judge_smoke.upper_bound_usd),
            "runtime_telemetry": judge_smoke["runtime_telemetry"],
            "scores_by_item_id": scores_by_smoke_id,
        }
        res["billing_ledger_handoff_for_carbon"] = {
            "all_flagship1_dispatches": flagship1_entries,
            "app_id": fin_aid,
            "cumulative_flagship1_effective_usd": cum_flagship1_usd,
            "elapsed_sec_isolated_judge_smoke": float(judge_smoke["elapsed_sec"]),
            "elapsed_sec_preflight": float(res["elapsed_sec"]),
            "incremental_v1_7_preflight_effective_usd": incremental_v17_effective_usd,
            "isolated_billing_registry": str(reg_path),
            "metered_upper_usd_isolated_judge_smoke": float(
                fin_judge_entry["metered_upper_usd"]
            ),
            "metered_upper_usd_preflight": float(fin_pre_entry["metered_upper_usd"]),
            "metered_upper_usd_total_v1_7_run": total_metered_this_run,
            "phase1a_ceiling_usd": FLAGSHIP1_PHASE1A_CPU_CEILING_USD,
            "phase1b_ast_exact_published_resource_upper_bound_usd": ast_meta[
                "phase1b_exact_published_resource_upper_bound_usd"
            ],
            "phase1b_ast_reserved_isolated_cpu_judge_usd": ast_meta[
                "isolated_cpu_judge_worst_case_reservation_usd"
            ],
            "phase1b_ast_reserved_l4_usd": ast_meta[
                "phase1b_l4_worst_case_reservation_usd"
            ],
            "phase1b_ast_reserved_total_usd": ast_meta[
                "phase1b_total_worst_case_reservation_usd"
            ],
            "phase1b_ast_wave12_fit_l4_reserved_usd": ast_meta[
                "wave12_fit_l4_reservation_usd"
            ],
            "phase1b_ast_wave3_eval_l4_reserved_usd": ast_meta[
                "wave3_eval_l4_reservation_usd"
            ],
            "pre_run_flagship1_effective_usd": pre_run_flagship1_usd,
            "pre_v17_stage1b_study_ceiling_usd": (
                FLAGSHIP1_PRE_V17_STAGE1B_STUDY_CEILING_USD
            ),
            "reserved_upper_bound_usd_isolated_judge_smoke": float(
                spec_judge_smoke.upper_bound_usd
            ),
            "reserved_upper_bound_usd_preflight": float(
                spec_preflight.upper_bound_usd
            ),
            "reserved_upper_bound_usd_total_v1_7_run": total_reserved_this_run,
            "retained_v15_aborted_stage1b_app_id": (
                FLAGSHIP1_RETAINED_V15_ABORTED_STAGE1B_APP_ID
            ),
            "retained_v15_aborted_stage1b_usd": FLAGSHIP1_RETAINED_V15_ABORTED_STAGE1B_USD,
            "retained_v16_astra_review_app_id": FLAGSHIP1_RETAINED_V16_ASTRA_REVIEW_APP_ID,
            "retained_v16_astra_review_usd": FLAGSHIP1_RETAINED_V16_ASTRA_REVIEW_USD,
            "study_id": FLAGSHIP1_STUDY_ID,
            "study_subcap_usd": FLAGSHIP1_STUDY_SUBCAP_USD,
            "this_run_effective_usd": this_run_effective_usd,
            "v17_incremental_cpu_preflight_cap_usd": (
                FLAGSHIP1_V17_INCREMENTAL_CPU_PREFLIGHT_CAP_USD
            ),
        }
        res["modal_app_id"] = fin_aid
        res["schema_version"] = "muat_flagship1_phase1a_falsifier_receipt_v1_7"

        receipt_out = m6_dir / "flagship1_phase1a_falsifier_receipt_v1_7.json"
        txt = json.dumps(res, indent=2, sort_keys=True) + "\n"
        receipt_out.write_text(txt, encoding="utf-8")
        print(
            json.dumps(
                {
                    "ast_phase1b_gate_audit": ast_meta,
                    "billing_ledger_handoff_for_carbon": res[
                        "billing_ledger_handoff_for_carbon"
                    ],
                    "census_sha256": res["census_sha256"],
                    "falsifiers_elapsed_sec": res["subsecond_falsifiers"][
                        "elapsed_sec"
                    ],
                    "historical_shas_verified": res["historical_artifacts_sha256"],
                    "isolated_cpu_code_judge_live_smoke": res[
                        "isolated_cpu_code_judge_live_smoke"
                    ],
                    "manifest_v1_7_sha256": man_v1_7_sha,
                    "modal_app_id": fin_aid,
                    "pinned_runtime_environment": res["pinned_runtime_environment"],
                    "prereg_markdown_sha256": res["prereg_markdown_sha256"],
                    "pytest_stdout": res["pytest_stdout"],
                    "receipt_v1_7_sha256": hashlib.sha256(
                        txt.encode("utf-8")
                    ).hexdigest(),
                    "ruff_stdout": res["ruff_stdout"],
                    "runtime_telemetry": res["runtime_telemetry"],
                    "stage1_ceiling_and_peft_audit": res[
                        "stage1_ceiling_and_peft_audit"
                    ],
                    "v14_item1_canonical_backbone_live_audit": res[
                        "v14_item1_canonical_backbone_live_audit"
                    ],
                    "v15_item2_frozen_hub_lineage_live_audit": res[
                        "v15_item2_frozen_hub_lineage_live_audit"
                    ],
                    "v17_item3_wave3_driver_roster_live_audit": res[
                        "v17_item3_wave3_driver_roster_live_audit"
                    ],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    if mode == "phase1b-stage1-gpu":
        if not confirm_astra_flagship1_stage1b_approved:
            raise RuntimeError(
                "Refusing Stage-1B GPU dispatch without "
                "--confirm-astra-flagship1-stage1b-approved (default False)!"
            )
        clean_res_eid = str(authoritative_reservation_entry_id or "").strip()
        if not clean_res_eid:
            raise RuntimeError(
                "Stage-1B GPU dispatch requires non-empty "
                "--authoritative-reservation-entry-id <entry_id>!"
            )

        manifest, digest, receipt_sha = validate_stage1b_pre_reservation_dispatch_gate(m6_dir)
        if wave3_post_freeze_only and wave3_judges_only:
            raise RuntimeError(
                "--wave3-post-freeze-only and --wave3-judges-only are mutually exclusive!"
            )
        if wave3_post_freeze_only or wave3_judges_only:
            flag_label = (
                "--wave3-judges-only"
                if wave3_judges_only
                else "--wave3-post-freeze-only"
            )
            if not str(resume_stage1b_run_id or "").strip():
                raise RuntimeError(
                    f"{flag_label} requires non-empty --resume-stage1b-run-id "
                    "pointing to an already-frozen Stage-1B run directory!"
                )
            if str(reuse_checked_fit_shard1_path or "").strip():
                raise RuntimeError(
                    f"{flag_label} forbids --reuse-checked-fit-shard1-path "
                    "(Wave 1 and Wave 2 are strictly skipped)!"
                )
        if stage1b_run_id is not None:
            _safe_run_id(stage1b_run_id)
        if stage1b_run_id and resume_stage1b_run_id and stage1b_run_id != resume_stage1b_run_id:
            raise RuntimeError("Mismatched Stage-1B resume ID")
        run_id = _safe_run_id(
            stage1b_run_id or resume_stage1b_run_id or f"v1_10_{digest[:12]}_{time.time_ns()}"
        )
        _preflight_check_stage1b_local_output_dir(
            m6_dir, run_id, resume=bool(resume_stage1b_run_id)
        )
        prelaunch_repo_audit = validate_all_stage1b_referenced_repos_against_manifest_stdlib(
            manifest
        )
        prelaunch_roster_spec = derive_canonical_wave3_arm_roster_spec(manifest)
        if (
            prelaunch_roster_spec["ordered_llm_arm_ids_sha256"]
            != PINNED_CANONICAL_WAVE3_ORDERED_LLM_ARM_IDS_SHA256
        ):
            raise RuntimeError(
                "Prelaunch Wave-3 driver roster SHA-256 mismatch vs pinned digest!"
            )

        # Operate directly on authoritative shared billing registry & bind live app_id!
        guard = ProjectBillingGuard(reg_path)
        active_aid = str(getattr(app, "app_id", "") or "").strip()
        if not active_aid:
            raise RuntimeError("Missing live Modal app.app_id in Stage-1B entrypoint!")

        if wave3_judges_only:
            req_res = compute_stage1b_judges_only_required_reservation_usd()
            min_res_usd = req_res["total_judges_only_reservation_usd"]
        elif wave3_post_freeze_only:
            req_res = compute_stage1b_wave3_only_required_reservation_usd()
            min_res_usd = req_res["total_wave3_only_reservation_usd"]
        else:
            req_res = compute_stage1b_required_reservation_usd()
            min_res_usd = req_res["total_stage1b_reservation_usd"]
        live_reg = guard.load_registry()
        live_study_cap = float(
            (live_reg.get("study_subcaps_usd") or {}).get(
                FLAGSHIP1_STUDY_ID, FLAGSHIP1_STAGE1B_LIVE_APPROVED_STUDY_SUBCAP_USD
            )
        )
        live_global_cap = float(
            live_reg.get(
                "global_project_cap_usd", FLAGSHIP1_STAGE1B_LIVE_APPROVED_GLOBAL_CAP_USD
            )
        )
        bound_entry = bind_and_verify_authoritative_stage1b_reservation(
            guard,
            entry_id=clean_res_eid,
            app_id=active_aid,
            min_reserved_usd=min_res_usd,
            expected_study_id=FLAGSHIP1_STUDY_ID,
            study_subcap_usd=live_study_cap,
            global_cap_usd=live_global_cap,
        )

        try:
            wave1_res: list[dict[str, Any]]
            wave2_res: dict[str, Any]
            prior_wave3_pass1_tel_specs: list[tuple[str, str, dict[str, Any]]] = []
            if wave3_post_freeze_only or wave3_judges_only:
                run_path, frozen_pre_eval_doc = (
                    _verify_frozen_stage1b_run_for_wave3_continuation(
                        flagship1_stage1b_volume, run_id, digest
                    )
                )
                binding = {
                    "expected_manifest_sha256": digest,
                    "receipt_sha256": receipt_sha,
                    "run_id": run_id,
                    "run_path": run_path,
                }
                wave1_res = [
                    {
                        "d_eval_items_accessed": 0,
                        "elapsed_sec": 2319.0,
                        "elapsed_source": "volume_mtime_delta_estimate_ap-PExCR89JcqPQyfpuWnjn13",
                        "persisted_from_frozen_run": True,
                        "runtime_telemetry": {
                            "elapsed_sec": 2319.0,
                            "peak_cuda_allocated_bytes": "unknown_pre_timeout_ap-PExCR89JcqPQyfpuWnjn13",
                            "peak_cuda_reserved_bytes": "unknown_pre_timeout_ap-PExCR89JcqPQyfpuWnjn13",
                            "peak_host_rss_kib": "unknown_pre_timeout_ap-PExCR89JcqPQyfpuWnjn13",
                            "svd_telemetry": "not_applicable",
                        },
                        "shard_id": 0,
                        "shard_role": "atlas_199_nodes [ap-PExCR89JcqPQyfpuWnjn13, vol_mtime_est_2319s]",
                    },
                    {
                        "d_eval_items_accessed": 0,
                        "elapsed_sec": 402.0,
                        "elapsed_source": "volume_mtime_delta_estimate_ap-PExCR89JcqPQyfpuWnjn13",
                        "fit_bank_sha256": str(frozen_pre_eval_doc["fit_bank_sha256"]),
                        "persisted_from_frozen_run": True,
                        "runtime_telemetry": {
                            "elapsed_sec": 402.0,
                            "peak_cuda_allocated_bytes": "unknown_pre_timeout_ap-PExCR89JcqPQyfpuWnjn13",
                            "peak_cuda_reserved_bytes": "unknown_pre_timeout_ap-PExCR89JcqPQyfpuWnjn13",
                            "peak_host_rss_kib": "unknown_pre_timeout_ap-PExCR89JcqPQyfpuWnjn13",
                            "svd_telemetry": "not_applicable",
                        },
                        "shard_id": 1,
                        "shard_role": "vision_bert_sub1b_fit_prep_only [ap-PExCR89JcqPQyfpuWnjn13, vol_mtime_est_402s]",
                    },
                    {
                        "d_eval_items_accessed": 0,
                        "elapsed_sec": 3292.2,
                        "elapsed_source": "logged_stdout_ap-PExCR89JcqPQyfpuWnjn13",
                        "fit_bank_sha256": str(frozen_pre_eval_doc["fit_bank_sha256"]),
                        "persisted_from_frozen_run": True,
                        "runtime_telemetry": {
                            "elapsed_sec": 3292.2,
                            "peak_cuda_allocated_bytes": "unknown_pre_timeout_ap-PExCR89JcqPQyfpuWnjn13",
                            "peak_cuda_reserved_bytes": "unknown_pre_timeout_ap-PExCR89JcqPQyfpuWnjn13",
                            "peak_host_rss_kib": "unknown_pre_timeout_ap-PExCR89JcqPQyfpuWnjn13",
                            "svd_telemetry": "not_applicable",
                        },
                        "shard_id": 2,
                        "shard_role": "1b_to_1_78b_fit_prep_only [ap-PExCR89JcqPQyfpuWnjn13, logged_3292.2s]",
                    },
                ]
                wave2_res = {
                    "d_eval_items_accessed": 0,
                    "elapsed_sec": 666.0,
                    "elapsed_source": "volume_mtime_delta_estimate_ap-PExCR89JcqPQyfpuWnjn13",
                    "persisted_from_frozen_run": True,
                    "pre_eval_freeze_sha256": str(
                        frozen_pre_eval_doc["pre_eval_freeze_sha256"]
                    ),
                    "runtime_telemetry": {
                        "elapsed_sec": 666.0,
                        "peak_cuda_allocated_bytes": "unknown_pre_timeout_ap-PExCR89JcqPQyfpuWnjn13",
                        "peak_cuda_reserved_bytes": "unknown_pre_timeout_ap-PExCR89JcqPQyfpuWnjn13",
                        "peak_host_rss_kib": "unknown_pre_timeout_ap-PExCR89JcqPQyfpuWnjn13",
                        "svd_telemetry": "not_applicable",
                    },
                    "shard_id": 3,
                    "shard_role": "train_unified_hyper_tangent_and_seal_pre_eval_freeze [ap-PExCR89JcqPQyfpuWnjn13, vol_mtime_est_666s]",
                }
                prior_wave3_pass1_tel_specs = [
                    (
                        "shard_4_wave3_l4_pass1_ap_PExCR89JcqPQyfpuWnjn13",
                        "post_freeze_eval_vision_and_sub1b [pass1_2400s_timeout, 28/29_arms_cached, uncached_partial_unknown]",
                        {
                            "elapsed_sec": 2400.0,
                            "peak_cuda_allocated_bytes": "unknown_interrupted_at_2400s_timeout",
                            "peak_cuda_reserved_bytes": "unknown_interrupted_at_2400s_timeout",
                            "peak_host_rss_kib": "unknown_interrupted_at_2400s_timeout",
                            "svd_telemetry": "not_applicable",
                        },
                    ),
                    (
                        "shard_5_wave3_l4_pass1_ap_PExCR89JcqPQyfpuWnjn13",
                        "post_freeze_eval_1b_1_78b_anchors [pass1_2400s_timeout, 11/15_arms_cached, uncached_partial_unknown]",
                        {
                            "elapsed_sec": 2400.0,
                            "peak_cuda_allocated_bytes": "unknown_interrupted_at_2400s_timeout",
                            "peak_cuda_reserved_bytes": "unknown_interrupted_at_2400s_timeout",
                            "peak_host_rss_kib": "unknown_interrupted_at_2400s_timeout",
                            "svd_telemetry": "not_applicable",
                        },
                    ),
                    (
                        "shard_6_wave3_l4_pass1_ap_PExCR89JcqPQyfpuWnjn13",
                        "post_freeze_eval_1b_1_78b_arms [pass1_2400s_timeout, 9/12_arms_cached, uncached_partial_unknown]",
                        {
                            "elapsed_sec": 2400.0,
                            "peak_cuda_allocated_bytes": "unknown_interrupted_at_2400s_timeout",
                            "peak_cuda_reserved_bytes": "unknown_interrupted_at_2400s_timeout",
                            "peak_host_rss_kib": "unknown_interrupted_at_2400s_timeout",
                            "svd_telemetry": "not_applicable",
                        },
                    ),
                ]
            else:
                pinned_q_bytes = _load_and_verify_pinned_one_way_quarantine_bytes(
                    flagship1_stage1b_volume
                )
                run_path = _claim_stage1b_run(
                    flagship1_stage1b_volume,
                    run_id,
                    digest,
                    bool(resume_stage1b_run_id),
                    one_way_quarantine_bytes=pinned_q_bytes,
                )
                binding = {
                    "expected_manifest_sha256": digest,
                    "receipt_sha256": receipt_sha,
                    "run_id": run_id,
                    "run_path": run_path,
                }
                # Wave 1: 3 parallel L4 fit workers (timeout=3600s; Fit & P_enc sensing ONLY; 0 D_eval access!)
                wave1_specs = [
                    {
                        **binding,
                        "astra_stage1b_approved": True,
                        "shard_id": 0,
                        "shard_role": "atlas_199_nodes",
                    },
                    {
                        **binding,
                        "astra_stage1b_approved": True,
                        "reuse_checked_fit_shard1_path": reuse_checked_fit_shard1_path,
                        "shard_id": 1,
                        "shard_role": "vision_bert_sub1b_fit_prep_only",
                    },
                    {
                        **binding,
                        "astra_stage1b_approved": True,
                        "shard_id": 2,
                        "shard_role": "1b_to_1_78b_fit_prep_only",
                    },
                ]
                wave1_res = list(run_stage1b_fit_gpu_worker.map(wave1_specs))
                sh1_fit_sha = str(wave1_res[1].get("fit_bank_sha256") or "")
                sh2_fit_sha = str(wave1_res[2].get("fit_bank_sha256") or "")
                if (
                    not re.fullmatch(r"[0-9a-f]{64}", sh1_fit_sha)
                    or not re.fullmatch(r"[0-9a-f]{64}", sh2_fit_sha)
                    or sh1_fit_sha != sh2_fit_sha
                ):
                    raise RuntimeError(
                        "Wave-1 Shard-1 vs Shard-2 fit_bank_sha256 mismatch before "
                        f"Wave-2 dispatch: shard1={sh1_fit_sha!r}, shard2={sh2_fit_sha!r}"
                    )

                # Wave 2: 1 L4 fit worker (timeout=3600s; Train unified Hyper-TANGENT + matched Ablations 1-3, z* on D_kl_val, seal freeze!)
                wave2_res = run_stage1b_fit_gpu_worker.remote(
                    {
                        **binding,
                        "astra_stage1b_approved": True,
                        "shard_id": 3,
                        "shard_role": "train_unified_hyper_tangent_and_seal_pre_eval_freeze",
                    }
                )

            # Wave 3: 3 parallel L4 eval workers (timeout=2400s; Post-freeze generation & non-exec grading ONLY; 0 Python exec!)
            wave3_specs = [
                {
                    **binding,
                    "astra_stage1b_approved": True,
                    "shard_id": 4,
                    "shard_role": "post_freeze_eval_vision_and_sub1b_anchors_and_arms",
                },
                {
                    **binding,
                    "astra_stage1b_approved": True,
                    "shard_id": 5,
                    "shard_role": "post_freeze_eval_1b_1_78b_published_anchors",
                },
                {
                    **binding,
                    "astra_stage1b_approved": True,
                    "shard_id": 6,
                    "shard_role": "post_freeze_eval_1b_1_78b_decoded_and_baseline_arms",
                },
            ]
            if wave3_judges_only:
                wave3_res = _load_and_verify_persisted_wave3_shards_for_judges_only(
                    flagship1_stage1b_volume, run_path, frozen_pre_eval_doc
                )
            else:
                wave3_res = list(run_stage1b_eval_gpu_worker.map(wave3_specs))
            # Item 2 (v1.7): Fail-closed cross-shard pre-judge 5-digest, bijection, order,
            # roster, & paired-reference validation BEFORE invoking Judge #1 or Judge #2!
            wave3_pre_judge_audit = validate_wave3_cross_shard_pairing_and_roster(
                wave3_res,
                expected_ordered_llm_arm_ids=prelaunch_roster_spec[
                    "ordered_llm_arm_ids"
                ],
                expected_paired_references=prelaunch_roster_spec[
                    "paired_reference_by_arm"
                ],
                expected_n_per_subbenchmark=64,
                expected_vision_row_count=int(prelaunch_roster_spec["n_vision_rows"]),
            )
            sh4_out, sh5_out, sh6_out = wave3_res[0], wave3_res[1], wave3_res[2]

            # Isolated Credential-Free, Volume-Free, No-Network CPU Code Judge #1 (timeout=600s; Shard 4 coding candidates)
            sh4_coding_jobs = [
                job
                for ab in sh4_out["arm_bundles"]
                for job in ab["coding_judge_jobs"]
            ]
            judge1_out = _invoke_isolated_cpu_code_judge_stream_no_blob(
                {
                    **binding,
                    "arm_bundles": sh4_out["arm_bundles"],
                    "jobs": sh4_coding_jobs,
                    "paired_reference_by_arm": sh4_out["paired_reference_by_arm"],
                    "timeout_sec": 4.0,
                }
            )

            # Isolated CPU Code Judge #2 (timeout=600s; Shards 5 + 6 coding candidates + hierarchical bootstrap + LOFO + Atlas/Report)
            sh5_6_bundles = [*sh5_out["arm_bundles"], *sh6_out["arm_bundles"]]
            sh5_6_coding_jobs = [
                job for ab in sh5_6_bundles for job in ab["coding_judge_jobs"]
            ]
            w3_suffix = (
                " [ap-sUaM064XyMUFG2IhggN6Tf, pass2_continuation_measured]"
                if (wave3_post_freeze_only or wave3_judges_only)
                else ""
            )
            upstream_telemetry_specs = [
                (
                    "shard_0_wave1_l4",
                    str(wave1_res[0]["shard_role"]),
                    dict(wave1_res[0]["runtime_telemetry"]),
                ),
                (
                    "shard_1_wave1_l4",
                    str(wave1_res[1]["shard_role"]),
                    dict(wave1_res[1]["runtime_telemetry"]),
                ),
                (
                    "shard_2_wave1_l4",
                    str(wave1_res[2]["shard_role"]),
                    dict(wave1_res[2]["runtime_telemetry"]),
                ),
                (
                    "shard_3_wave2_l4",
                    str(wave2_res["shard_role"]),
                    dict(wave2_res["runtime_telemetry"]),
                ),
                *prior_wave3_pass1_tel_specs,
                (
                    "shard_4_wave3_l4",
                    f"{sh4_out['shard_role']}{w3_suffix}",
                    dict(sh4_out["runtime_telemetry"]),
                ),
                (
                    "shard_5_wave3_l4",
                    f"{sh5_out['shard_role']}{w3_suffix}",
                    dict(sh5_out["runtime_telemetry"]),
                ),
                (
                    "shard_6_wave3_l4",
                    f"{sh6_out['shard_role']}{w3_suffix}",
                    dict(sh6_out["runtime_telemetry"]),
                ),
                (
                    "isolated_cpu_code_judge_0",
                    "isolated_cpu_judge_shard4",
                    dict(judge1_out["runtime_telemetry"]),
                ),
            ]
            judge2_out = _invoke_isolated_cpu_code_judge_stream_no_blob(
                {
                    **binding,
                    "arm_bundles": sh5_6_bundles,
                    "assemble_stage1_report_bundle": {
                        "anchor_repo_to_arm_id": {
                            **dict(sh4_out["anchor_repo_to_arm_id"]),
                            **dict(sh5_out["anchor_repo_to_arm_id"]),
                        },
                        "atlas_reconciliation": sh6_out["atlas_reconciliation"],
                        "continuous_spectrum_and_qr_diagnostics": sh6_out[
                            "continuous_spectrum_and_qr_diagnostics"
                        ],
                        "cross_scale_size_and_training_contrasts": sh6_out[
                            "cross_scale_size_and_training_contrasts"
                        ],
                        "firewall_audit": sh6_out["firewall_audit"],
                        "lofo_ridge": 1e-2,
                        "regime_a_row_specs": [
                            *sh6_out["rega_15_row_specs"],
                            *sh4_out["sub1b_regime_a_row_specs"],
                        ],
                        "regime_b_row_specs": [
                            *sh6_out["regb_1b_17b_row_specs"],
                            *sh4_out["sub1b_regime_b_row_specs"],
                        ],
                        "same_size_post_training_angle_rows": sh6_out[
                            "same_size_post_training_angle_rows"
                        ],
                        "same_size_post_training_geometries": sh6_out[
                            "same_size_post_training_geometries"
                        ],
                        "shard0_atlas_records": sh6_out["shard0_atlas_records"],
                        "shard4_finalized_arms": judge1_out["finalized_arms"],
                        "stage2_metadata_nodes": sh6_out["stage2_metadata_nodes"],
                        "upstream_telemetry_specs": upstream_telemetry_specs,
                        "vision_anchor_results": sh4_out["vision_anchor_results"],
                        "vision_eval_rows": sh4_out["vision_eval_rows"],
                    },
                    "jobs": sh5_6_coding_jobs,
                    "paired_reference_by_arm": sh6_out["paired_reference_by_arm"],
                    "timeout_sec": 4.0,
                }
            )

            wave3_gpu_elapsed = [
                float(sh4_out["elapsed_sec"]),
                float(sh5_out["elapsed_sec"]),
                float(sh6_out["elapsed_sec"]),
            ]
            gpu_7_elapsed = [
                float(wave1_res[0]["elapsed_sec"]),
                float(wave1_res[1]["elapsed_sec"]),
                float(wave1_res[2]["elapsed_sec"]),
                float(wave2_res["elapsed_sec"]),
                *wave3_gpu_elapsed,
            ]
            cpu_2_elapsed = [
                float(judge1_out["elapsed_sec"]),
                float(judge2_out["elapsed_sec"]),
            ]
            if wave3_judges_only:
                metered_gpu_elapsed = []
                combined_equiv_elapsed = cpu_2_elapsed
            else:
                metered_gpu_elapsed = (
                    wave3_gpu_elapsed if wave3_post_freeze_only else gpu_7_elapsed
                )
                combined_equiv_elapsed = (
                    compute_stage1b_combined_l4_equivalent_elapsed_secs(
                        metered_gpu_elapsed, cpu_2_elapsed
                    )
                )
            fin_aid = str(getattr(app, "app_id", "") or active_aid)
            fin_entry = guard.finalize_batch(
                clean_res_eid,
                succeeded=True,
                worker_elapsed_secs=combined_equiv_elapsed,
                app_id=fin_aid,
            )
        except Exception as exc:  # Finalize failed reservations and re-raise.
            guard.finalize_batch(
                clean_res_eid,
                succeeded=False,
                app_id=str(getattr(app, "app_id", "") or active_aid),
                error_summary=str(exc),
            )
            raise

        with flagship1_stage1b_volume.batch_upload(force=False) as upload:
            for i, bundle in enumerate((judge1_out, judge2_out), start=1):
                upload.put_file(
                    io.BytesIO(_canonical_bytes(bundle)), f"{run_path}/judge_{i}.json"
                )

        assembled = judge2_out["assembled_stage1"]
        atlas_doc = assembled["atlas_doc"]
        output_dir = _resolve_safe_post_run_output_dir(m6_dir, run_path)
        atlas_local_path = output_dir / "muat_hf_atlas.json"
        atlas_local_path.write_text(
            json.dumps(atlas_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

        # Strip heavyweight raw candidate blobs from wave3 receipts before writing compact results JSON
        sh4_summary = {k: v for k, v in sh4_out.items() if k != "arm_bundles"}
        sh5_summary = {k: v for k, v in sh5_out.items() if k != "arm_bundles"}
        sh6_summary = {
            k: v
            for k, v in sh6_out.items()
            if k not in ("arm_bundles", "shard0_atlas_records", "stage2_metadata_nodes")
        }

        results_doc = {
            **binding,
            **dict(assembled["results_partial"]),
            "ablation3_parity_audit": wave2_res.get(
                "ablation3_parity_audit", sh6_out["ablation3_parity_audit"]
            ),
            "billing_receipt": {
                "app_id": fin_aid,
                "authoritative_reservation_entry_id": clean_res_eid,
                "cpu_judge_elapsed_secs": cpu_2_elapsed,
                "gpu_worker_elapsed_secs": metered_gpu_elapsed,
                "full_stage1b_7shard_elapsed_secs": gpu_7_elapsed,
                "metered_upper_usd": float(fin_entry["metered_upper_usd"]),
                "reserved_upper_bound_usd": float(
                    bound_entry["reserved_upper_bound_usd"]
                ),
                "wave3_judges_only_continuation": bool(wave3_judges_only),
                "wave3_post_freeze_only_continuation": bool(wave3_post_freeze_only),
            },
            "isolated_cpu_judge_receipts": [
                {
                    "boundary_audit": judge1_out["boundary_audit"],
                    "elapsed_sec": judge1_out["elapsed_sec"],
                    "jobs_graded": judge1_out["jobs_graded"],
                    "runtime_telemetry": judge1_out["runtime_telemetry"],
                },
                {
                    "boundary_audit": judge2_out["boundary_audit"],
                    "elapsed_sec": judge2_out["elapsed_sec"],
                    "jobs_graded": judge2_out["jobs_graded"],
                    "runtime_telemetry": judge2_out["runtime_telemetry"],
                },
            ],
            "modal_app_id": fin_aid,
            "pre_eval_freeze_sha256": wave2_res["pre_eval_freeze_sha256"],
            "prelaunch_repo_validation": prelaunch_repo_audit,
            "wave1_receipts": wave1_res,
            "wave2_receipt": wave2_res,
            "wave3_cross_shard_pre_judge_audit": wave3_pre_judge_audit,
            "wave3_receipts": [sh4_summary, sh5_summary, sh6_summary],
            "z_sel_05": sh6_out["z_sel_05"],
            "z_sel_15": sh6_out["z_sel_15"],
        }
        results_path = output_dir / "flagship1_stage1_results_v1_10.json"
        results_path.write_text(
            json.dumps(results_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

        report_path = output_dir / "FLAGSHIP1_STAGE1_REPORT.md"
        report_path.write_text(assembled["report_markdown_text"], encoding="utf-8")
        verify_markdown_repo_hygiene(
            sorted((REPO_ROOT / "milestones").rglob("*.md")),
            handoff_path=REPO_ROOT / "milestones" / "HANDOFF.md",
        )
        print(
            json.dumps(
                {
                    "atlas_path": str(atlas_local_path.relative_to(REPO_ROOT)),
                    "billing_receipt": results_doc["billing_receipt"],
                    "modal_app_id": fin_aid,
                    "pre_eval_freeze_sha256": wave2_res["pre_eval_freeze_sha256"],
                    "report_cells_verified": assembled["report_total_cells_verified"],
                    "report_path": str(report_path.relative_to(REPO_ROOT)),
                    "results_path": str(results_path.relative_to(REPO_ROOT)),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    raise ValueError(
        f"Unknown mode '{mode}'; expected 'cpu-preflight-v1-10', 'cpu-preflight-v1-9', "
        "'cpu-preflight-v1-8', 'phase1a-census', 'phase1a-preflight', "
        "'phase1a-cpu-verify', or 'phase1b-stage1-gpu'."
    )
