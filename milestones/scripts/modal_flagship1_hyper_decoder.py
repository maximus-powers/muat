"""Off-Pi Modal Driver for Flagship 1 (`MUAT-Atlas` Encoder & `Hyper-TANGENT` Hyper-Decoder).

Supports:
  1. `--mode phase1a-census` (`cpu=4.0`, `timeout=300`, `$0.40/hr`, `$0.036667` worst-case
     reservation, `0` GPUs, `0` Modal Volumes):
     - Authenticated off-Pi HF Hub + HTTP `Range: bytes=0-262143` `safetensors` header /
       `model.safetensors.index.json` census of `100+` real ungated Stage-1 full-weight
       models (`<= 2.0B` exact unique storage params) + `25+` Stage-2 (`3B/4B-8B`)
       metadata-audited models (`stage2_evidence_gated_only = True`, `$0` Stage-1 GPU) +
       strictly tier-separated `LORA`-only PEFT samples (`<= 2.0B` Stage-1 vs Stage-2 `4B-8B`).
     - Verifies native `transformers` `Qwen3ForCausalLM` QK-Norm (`trust_remote_code=False`),
       `DeepSeek-R1-Distill-Qwen-1.5B` vs `Qwen2.5-1.5B` exact tensor shape parity,
       and `Llama-3.2-1B-Instruct` vs ungated 3rd-family `~1B` selection.
     - Audits `datasets>=4.0` Parquet/JSONL loadability across the Open 4-Pillar AA-Mirror
       Intelligence Index (`25% x 4`), 3-Domain Vision benchmarks, and disjoint
       `train_and_probe_only` sources, running programmatic text & vision (`dHash <= 2`)
       zero-contamination firewalls (`0` admitted overlaps).
     - Writes `milestones/06_empirical_and_open_llms/flagship1_phase1a_census.json` and
       `milestones/06_empirical_and_open_llms/flagship1_phase1a_manifest_v1_1.json`
       (leaving historical `flagship1_phase1a_manifest_v1.json` untouched).
  2. `--mode phase1a-preflight` (`cpu=4.0`, `timeout=300`, `$0.40/hr`, `$0.036667` worst-case
     reservation, `0` GPUs, `0` Modal Volumes):
     - Runs scoped `ruff check`, full `pytest` (`0` deselected, `0` skipped, including
       end-to-end Stage-1B miniature CPU dry-run), `verify_markdown_repo_hygiene`
       (`0` `file:///`, `HANDOFF.md < 85` lines), 10-part `<1s` CPU falsifiers (`F1..F10`),
       byte-for-byte SHA-256 preservation checks on all 5 frozen historical artifacts
       (`census.json`, `manifest_v1.json`, `receipt_v1.json`, `manifest_v1_1.json`,
       `receipt_v1_1.json`), and `v1.2` Stage-1 `<= 2.0B` + PEFT `LORA` eligibility checks.
     - Writes `milestones/06_empirical_and_open_llms/flagship1_phase1a_manifest_v1_2.json` and
       `milestones/06_empirical_and_open_llms/flagship1_phase1a_falsifier_receipt_v1_2.json`.
  3. `--mode phase1b-stage1-gpu --confirm-astra-flagship1-stage1b-approved`
     (AST-gated default `False`, fail-closed until Astra `v1.2` review & Stage-1B unlock):
     - Causally clean 3-Wave `6 x L4` GPU execution DAG (`3,600s + 30s` at `$1.15/hr` =
       `$6.957500 <= $11.00` worst-case reserved, leaving `>$4.50` buffer inside `$12.00`
       `flagship1_hyper_decoder` sub-cap), staging decoded standalone `BF16` `model.safetensors`
       checkpoints, `INT8` QLoRA-stable artifacts, and `muat_hf_atlas.json` strictly on Modal
       Volume `muat-flagship1-hyper-decoder` (`0` public Hugging Face uploads!).
"""
from __future__ import annotations

import ast
import concurrent.futures
import hashlib
import inspect
import json
import math
import os
import re
import subprocess
import time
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
FLAGSHIP1_STUDY_SUBCAP_USD = 12.00
FLAGSHIP1_PHASE1A_CPU_CEILING_USD = 0.54
FLAGSHIP1_PHASE1A_CPU_TIMEOUT_SEC = 300
FLAGSHIP1_CPU_RATE_USD_PER_HR = 0.40
FLAGSHIP1_PHASE1B_GPU_WORKER_COUNT = 6
FLAGSHIP1_PHASE1B_GPU_WORKER_TIMEOUT_SEC = 3600
FLAGSHIP1_L4_RATE_USD_PER_HR = 1.15
FLAGSHIP1_PHASE1B_RESERVATION_CEILING_USD = 11.00
FLAGSHIP1_CONTAINER_OVERHEAD_SEC = 30.0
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
    "model_zoo/muat_lib/hyper_tangent_flagship1.py",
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

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "datasets>=4.0.0",
        "huggingface_hub>=0.30.0",
        "numpy>=1.26.4",
        "peft>=0.14.0",
        "pillow>=10.4.0",
        "pyarrow>=17.0.0",
        "pytest>=8.3.0",
        "pyyaml>=6.0",
        "requests>=2.32.0",
        "ruff>=0.14.9",
        "safetensors>=0.4.5",
        "scikit-learn>=1.3.0",
        "scipy>=1.13.0",
        "tensorboard>=2.13.0",
        "timm>=1.0.11",
        "torch>=2.5.0",
        "torchvision>=0.20.0",
        "transformers>=4.51.0",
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


def verify_flagship1_driver_ast_and_phase1b_gate(
    script_path: Path = _THIS_FILE,
) -> dict[str, Any]:
    """Fail-closed AST check binding Phase 1A 0-GPU limits, Astra Stage-1B gate, & 0 HF uploads."""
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
        "run_flagship1_phase1b_stage1_gpu_worker_remote": (
            "FLAGSHIP1_PHASE1B_GPU_WORKER_TIMEOUT_SEC",
            FLAGSHIP1_PHASE1B_GPU_WORKER_TIMEOUT_SEC,
            "L4",
            True,
        ),
    }

    found_timeouts: dict[str, int] = {}
    found_gpus: dict[str, str | None] = {}
    gate_found = False
    gate_default_false = False

    for node in ast.walk(tree):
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
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if not isinstance(dec, ast.Call):
                    continue
                if "app.function" not in ast.unparse(dec.func):
                    continue
                if node.name not in expected_fns:
                    raise RuntimeError(f"Unregistered @app.function '{node.name}' in AST!")
                exp_t_name, exp_t_val, exp_gpu, allow_vol = expected_fns[node.name]
                seen_gpu: str | None = None
                seen_vol = False
                for kw in dec.keywords:
                    if kw.arg == "volumes":
                        seen_vol = True
                        if not allow_vol:
                            raise RuntimeError(
                                f"Forbidden Modal Volume mount on Phase 1A function {node.name}!"
                            )
                    if kw.arg == "gpu":
                        if not isinstance(kw.value, ast.Constant) or not isinstance(
                            kw.value.value, str
                        ):
                            raise RuntimeError(f"{node.name} gpu must be string literal!")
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
                if allow_vol and not seen_vol:
                    raise RuntimeError(f"{node.name} must bind flagship1 Modal Volume!")
                found_gpus[node.name] = seen_gpu

    if set(found_timeouts.keys()) != set(expected_fns.keys()):
        raise RuntimeError(f"Missing AST function bindings: {found_timeouts}")
    if not (gate_found and gate_default_false):
        raise RuntimeError(
            "Missing confirm_astra_flagship1_stage1b_approved: bool = False on main()!"
        )

    # Enforce ZERO Hugging Face Hub upload calls anywhere in Flagship 1
    lib_path = REPO_ROOT / "model_zoo" / "muat_lib" / "hyper_tangent_flagship1.py"
    upload_hits = _scan_ast_for_forbidden_hf_uploads(script_path)
    if lib_path.exists():
        upload_hits.extend(_scan_ast_for_forbidden_hf_uploads(lib_path))
    if upload_hits:
        raise RuntimeError(f"Forbidden HF Hub upload calls found in Flagship 1: {upload_hits}")

    single_cpu_ub = round(
        (float(FLAGSHIP1_PHASE1A_CPU_TIMEOUT_SEC) + FLAGSHIP1_CONTAINER_OVERHEAD_SEC)
        * FLAGSHIP1_CPU_RATE_USD_PER_HR
        / 3600.0,
        6,
    )
    phase1a_two_run_ub = round(2.0 * single_cpu_ub, 6)
    phase1b_gpu_ub = round(
        (float(FLAGSHIP1_PHASE1B_GPU_WORKER_TIMEOUT_SEC) + FLAGSHIP1_CONTAINER_OVERHEAD_SEC)
        * float(FLAGSHIP1_PHASE1B_GPU_WORKER_COUNT)
        * FLAGSHIP1_L4_RATE_USD_PER_HR
        / 3600.0,
        6,
    )
    if phase1a_two_run_ub >= FLAGSHIP1_PHASE1A_CPU_CEILING_USD:
        raise RuntimeError(
            f"Phase 1A 2-run CPU reservation ${phase1a_two_run_ub:.6f} >= "
            f"${FLAGSHIP1_PHASE1A_CPU_CEILING_USD:.2f}!"
        )
    if phase1b_gpu_ub > FLAGSHIP1_PHASE1B_RESERVATION_CEILING_USD + 1e-9:
        raise RuntimeError(
            f"Phase 1B GPU reservation ${phase1b_gpu_ub:.6f} > $11.00 ceiling!"
        )
    if abs(phase1b_gpu_ub - 6.9575) > 1e-6:
        raise RuntimeError(
            f"Expected 6 x L4 @ 3600s reservation $6.957500, got ${phase1b_gpu_ub:.6f}"
        )
    if phase1a_two_run_ub + phase1b_gpu_ub > FLAGSHIP1_STUDY_SUBCAP_USD + 1e-9:
        raise RuntimeError("Phase 1A + Phase 1B exceeds $12.00 Flagship 1 sub-cap!")

    return {
        "gpus_bound": found_gpus,
        "hf_hub_upload_calls_found": 0,
        "phase1a_single_cpu_reservation_usd": single_cpu_ub,
        "phase1a_two_run_cpu_reservation_usd": phase1a_two_run_ub,
        "phase1b_gate_cli_flag": "--confirm-astra-flagship1-stage1b-approved",
        "phase1b_gate_default": False,
        "phase1b_gate_kwarg": "confirm_astra_flagship1_stage1b_approved",
        "phase1b_gpu_worker_count": FLAGSHIP1_PHASE1B_GPU_WORKER_COUNT,
        "phase1b_gpu_worker_timeout_sec": FLAGSHIP1_PHASE1B_GPU_WORKER_TIMEOUT_SEC,
        "phase1b_l4_worst_case_reservation_usd": phase1b_gpu_ub,
        "timeouts": found_timeouts,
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
            try:
                if hasattr(m_meta, "tie_weights"):
                    m_meta.tie_weights()
            except (RuntimeError, ValueError, AttributeError, TypeError):
                pass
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
            k[: -len(".weight")] for k in tensor_map if k.endswith(".weight")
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
            else:
                if (
                    int(s_node["exact_unique_storage_params"])
                    > STAGE1_UNIQUE_PARAM_CEILING
                ):
                    raise RuntimeError(
                        f"Stage-1 PEFT LoRA base exceeds 2.0B ceiling: {s_node}"
                    )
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
            "n_workers": FLAGSHIP1_PHASE1B_GPU_WORKER_COUNT,
            "rate_usd_per_hr": FLAGSHIP1_L4_RATE_USD_PER_HR,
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
            "worker_timeout_sec": FLAGSHIP1_PHASE1B_GPU_WORKER_TIMEOUT_SEC,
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
        "study_subcap_usd": FLAGSHIP1_STUDY_SUBCAP_USD,
        "verified_datasets": verified_ds,
    }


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
    doc["phase1a_cpu_ceiling_usd"] = FLAGSHIP1_PHASE1A_CPU_CEILING_USD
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
        "n_workers": FLAGSHIP1_PHASE1B_GPU_WORKER_COUNT,
        "rate_usd_per_hr": FLAGSHIP1_L4_RATE_USD_PER_HR,
        "reserved_upper_bound_usd": 6.9575,
        "subcap_buffer_remaining_usd": round(
            FLAGSHIP1_STUDY_SUBCAP_USD - FLAGSHIP1_PHASE1A_CPU_CEILING_USD - 6.9575, 4
        ),
        "worker_timeout_sec": FLAGSHIP1_PHASE1B_GPU_WORKER_TIMEOUT_SEC,
    }
    return doc


@app.function(
    cpu=4.0,
    memory=16384,
    timeout=FLAGSHIP1_PHASE1A_CPU_TIMEOUT_SEC,
)
def run_flagship1_phase1a_preflight_remote() -> str:
    """Execute v1.2 off-Pi Modal CPU preflight: 5-file historical SHA guard, Ruff, pytest, F1..F10."""
    import sys

    work_root = Path("/workspace/muat")
    if str(work_root) not in sys.path:
        sys.path.insert(0, str(work_root))

    from model_zoo.muat_lib.harness.report_gen import verify_markdown_repo_hygiene
    from model_zoo.muat_lib.hyper_tangent_flagship1 import (
        run_flagship1_unified_subsecond_falsifiers,
        verify_stage1_manifest_ceiling_and_peft_hygiene,
    )

    t0 = time.perf_counter()
    m6_dir = work_root / "milestones" / "06_empirical_and_open_llms"
    census_path = m6_dir / "flagship1_phase1a_census.json"
    manifest_v1_path = m6_dir / "flagship1_phase1a_manifest_v1.json"
    receipt_v1_path = m6_dir / "flagship1_phase1a_falsifier_receipt_v1.json"
    manifest_v1_1_path = m6_dir / "flagship1_phase1a_manifest_v1_1.json"
    receipt_v1_1_path = m6_dir / "flagship1_phase1a_falsifier_receipt_v1_1.json"
    manifest_v1_2_path = m6_dir / "flagship1_phase1a_manifest_v1_2.json"
    prereg_path = m6_dir / "FLAGSHIP1_HYPER_DECODER_PREREG.md"

    for req_p in (
        census_path,
        manifest_v1_path,
        receipt_v1_path,
        manifest_v1_1_path,
        receipt_v1_1_path,
        prereg_path,
    ):
        if not req_p.exists():
            raise RuntimeError(f"Missing required Phase 1A artifact: {req_p}")

    # 0. Verify untouched byte-for-byte preservation of ALL 5 frozen historical artifacts
    pinned_historical_checks = {
        "census": (census_path, PINNED_HISTORICAL_CENSUS_SHA256),
        "manifest_v1": (manifest_v1_path, PINNED_HISTORICAL_MANIFEST_V1_SHA256),
        "receipt_v1": (receipt_v1_path, PINNED_HISTORICAL_RECEIPT_V1_SHA256),
        "manifest_v1_1": (manifest_v1_1_path, PINNED_HISTORICAL_MANIFEST_V1_1_SHA256),
        "receipt_v1_1": (receipt_v1_1_path, PINNED_HISTORICAL_RECEIPT_V1_1_SHA256),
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

    # 5. Deterministically build & verify v1.2 manifest against frozen census + <=2.0B & PEFT LORA checks
    census_doc = json.loads(census_path.read_text(encoding="utf-8"))
    census_sha = verified_hist_shas["census"]
    manifest_v1_2_doc = build_flagship1_phase1a_manifest_v1_2(census_doc, census_sha)
    manifest_v1_2_txt = json.dumps(manifest_v1_2_doc, indent=2, sort_keys=True) + "\n"
    manifest_v1_2_sha = hashlib.sha256(manifest_v1_2_txt.encode("utf-8")).hexdigest()
    if manifest_v1_2_path.exists():
        existing_v1_2_sha = hashlib.sha256(manifest_v1_2_path.read_bytes()).hexdigest()
        if existing_v1_2_sha != manifest_v1_2_sha:
            raise RuntimeError(
                f"Existing manifest_v1_2 drift: {existing_v1_2_sha} != {manifest_v1_2_sha}"
            )

    stage1_ceiling_audit = verify_stage1_manifest_ceiling_and_peft_hygiene(
        manifest_v1_2_doc, STAGE1_UNIQUE_PARAM_CEILING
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

    elapsed_sec = round(time.perf_counter() - t0, 3)
    payload = {
        "census_sha256": census_sha,
        "elapsed_sec": elapsed_sec,
        "gpu_dispatches_executed": 0,
        "historical_5_artifacts_untouched_verified": True,
        "historical_manifest_v1_1_sha256": verified_hist_shas["manifest_v1_1"],
        "historical_manifest_v1_sha256": verified_hist_shas["manifest_v1"],
        "historical_receipt_v1_1_sha256": verified_hist_shas["receipt_v1_1"],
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
        "manifest_v1_2_doc": manifest_v1_2_doc,
        "manifest_v1_2_sha256": manifest_v1_2_sha,
        "markdown_repo_hygiene": md_hygiene,
        "prereg_markdown_sha256": hashlib.sha256(prereg_path.read_bytes()).hexdigest(),
        "pytest_stdout": py_proc.stdout.strip(),
        "ruff_stdout": ruff_proc.stdout.strip() or "All checks passed!",
        "stage1_ceiling_and_peft_audit": stage1_ceiling_audit,
        "subsecond_falsifiers": falsifiers,
    }
    return json.dumps(payload, default=str, sort_keys=True)


# ==============================================================================
# Stage-1B Production Helpers: 4-Role Firewalled Benchmarks, HF Subject Loader,
# Reversible PEFT LoRA Merger, & 640-Item Open 4-Pillar AA-Mirror Evaluator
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
    sha: str | None,
    modality: str,
    hf_token: str | None,
    *,
    family_group: str = "",
    device: str = "cuda",
) -> tuple[Any, Any]:
    """Load any Stage-1 HF model & tokenizer with `trust_remote_code=False` & `<= 2.0B` guard."""
    import torch
    from transformers import (
        AutoModel,
        AutoModelForCausalLM,
        AutoModelForImageClassification,
        AutoModelForMaskedLM,
        AutoTokenizer,
    )

    from model_zoo.muat_lib.hyper_tangent_flagship1 import (
        count_subject_unique_storage_params,
    )

    rev = sha if (sha and len(sha) == 40) else None
    common_kw: dict[str, Any] = {
        "token": hf_token,
        "trust_remote_code": False,
    }
    if rev is not None:
        common_kw["revision"] = rev

    if modality == "causal_llm":
        dt = torch.bfloat16 if device.startswith("cuda") else torch.float32
        dt_kw_name = (
            "dtype"
            if "dtype" in inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
            else "torch_dtype"
        )
        model = AutoModelForCausalLM.from_pretrained(
            repo_id, low_cpu_mem_usage=True, **{dt_kw_name: dt}, **common_kw
        ).to(device)
    elif modality == "masked_text_encoder":
        try:
            model = AutoModelForMaskedLM.from_pretrained(repo_id, **common_kw).to(device)
        except (OSError, ValueError, KeyError, RuntimeError):
            model = AutoModel.from_pretrained(repo_id, **common_kw).to(device)
    else:
        try:
            model = AutoModelForImageClassification.from_pretrained(
                repo_id, **common_kw
            ).to(device)
        except (OSError, ValueError, KeyError, RuntimeError):
            model = AutoModel.from_pretrained(repo_id, **common_kw).to(device)

    model.eval()
    actual_params = count_subject_unique_storage_params(model)
    if actual_params > STAGE1_UNIQUE_PARAM_CEILING:
        raise RuntimeError(
            f"Hard Stage-1 ceiling breach on {repo_id}: {actual_params} > {STAGE1_UNIQUE_PARAM_CEILING}"
        )

    tokenizer = None
    if modality in ("causal_llm", "masked_text_encoder"):
        try:
            tokenizer = AutoTokenizer.from_pretrained(repo_id, **common_kw)
        except (OSError, ValueError, KeyError, RuntimeError):
            fb_repo = _FAMILY_FALLBACK_TOKENIZERS.get(
                family_group, "Qwen/Qwen2.5-1.5B-Instruct"
            )
            tokenizer = AutoTokenizer.from_pretrained(
                fb_repo, token=hf_token, trust_remote_code=False
            )
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = (
                tokenizer.eos_token
                if tokenizer.eos_token is not None
                else tokenizer.unk_token
            )
    return model, tokenizer


def _stream_hf_dataset_rows(
    ds_id: str,
    cfg_name: str | None,
    split_name: str,
    max_rows: int,
    hf_token: str | None,
) -> list[dict[str, Any]]:
    """Stream deterministic prefix rows from Parquet/JSONL HF datasets (`datasets>=4.0`)."""
    import datasets
    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    rows: list[dict[str, Any]] = []
    try:
        kw: dict[str, Any] = {
            "path": ds_id,
            "split": split_name,
            "streaming": True,
            "token": hf_token,
        }
        if cfg_name is not None:
            kw["name"] = cfg_name
        for r in datasets.load_dataset(**kw):
            rows.append(dict(r))
            if len(rows) >= max_rows:
                return rows
    except (OSError, ValueError, KeyError, RuntimeError, TypeError):
        pass

    try:
        conv = api.dataset_info(ds_id, revision="refs/convert/parquet", files_metadata=False)
        kw_p: dict[str, Any] = {
            "path": ds_id,
            "revision": str(conv.sha),
            "split": split_name,
            "streaming": True,
            "token": hf_token,
        }
        if cfg_name is not None:
            kw_p["name"] = cfg_name
        for r in datasets.load_dataset(**kw_p):
            rows.append(dict(r))
            if len(rows) >= max_rows:
                return rows
    except (OSError, ValueError, KeyError, RuntimeError, TypeError):
        pass

    d_info = api.dataset_info(ds_id, files_metadata=False)
    sibs = [s.rfilename for s in (d_info.siblings or [])]
    cands = [
        fn
        for fn in sibs
        if fn.endswith((".parquet", ".jsonl", ".jsonl.gz"))
        and (split_name.lower() in fn.lower() or "test" in fn.lower())
    ] or [fn for fn in sibs if fn.endswith((".parquet", ".jsonl", ".jsonl.gz"))]
    if not cands:
        raise RuntimeError(f"Unable to stream data files for {ds_id}:{split_name}")
    target_fn = min(cands)
    builder = "parquet" if target_fn.endswith(".parquet") else "json"
    uri = f"hf://datasets/{ds_id}@{d_info.sha}/{target_fn}"
    for r in datasets.load_dataset(
        builder, data_files={"s": uri}, split="s", streaming=True, token=hf_token
    ):
        rows.append(dict(r))
        if len(rows) >= max_rows:
            break
    return rows


def _prepare_and_firewall_stage1b_four_role_splits(
    hf_token: str | None,
    stage_dir: Path,
) -> dict[str, Any]:
    """Build & cache firewalled `P_enc`, `D_kl_train`, `D_kl_val`, and `640`-item `D_eval_benchmark`."""
    import numpy as np
    import torch
    from PIL import Image

    from model_zoo.muat_lib.hyper_tangent_flagship1 import (
        TextContaminationFirewall,
        VisionContaminationFirewall,
        build_disjoint_keyed_text_probe_suite,
        build_disjoint_keyed_vision_probe_suite,
    )

    cache_pt = stage_dir / "four_role_firewalled_splits_v1_2.pt"
    if cache_pt.exists():
        return torch.load(cache_pt, map_location="cpu", weights_only=False)

    stage_dir.mkdir(parents=True, exist_ok=True)
    eval_items_640: list[dict[str, Any]] = []
    quarantined_texts: list[str] = []

    # Pillar 1: Coding (3 x 64 = 192 items: LiveCodeBench, HumanEval+, MBPP+)
    for r_i, row in enumerate(
        _stream_hf_dataset_rows("livecodebench/code_generation_lite", None, "test", 64, hf_token)
    ):
        q_txt = str(row.get("question_content") or row.get("question_title") or "")
        pub_tc = row.get("public_test_cases") or "[]"
        try:
            tcs = json.loads(pub_tc) if isinstance(pub_tc, str) else list(pub_tc)
        except (ValueError, TypeError):
            tcs = []
        tc0 = tcs[0] if tcs and isinstance(tcs[0], dict) else {"input": "", "output": ""}
        eval_items_640.append(
            {
                "item_id": f"livecodebench:{row.get('question_id', r_i)}",
                "max_new_tokens": 192,
                "pillar": "coding",
                "prompt": (
                    "Write a complete Python 3 program reading from stdin and printing the answer "
                    f"to stdout.\n\nProblem:\n{q_txt[:1400]}\n\n```python\n"
                ),
                "stdin_text": str(tc0.get("input", "")),
                "expected_stdout": str(tc0.get("output", "")),
                "sub_benchmark": "livecodebench",
            }
        )
        quarantined_texts.append(q_txt)

    for r_i, row in enumerate(
        _stream_hf_dataset_rows("evalplus/humanevalplus", None, "test", 64, hf_token)
    ):
        p_txt = str(row.get("prompt", ""))
        ep = str(row.get("entry_point", "solution"))
        test_code = f"{row.get('test', '')}\ncheck({ep})\n"
        eval_items_640.append(
            {
                "item_id": f"humanevalplus:{row.get('task_id', r_i)}",
                "max_new_tokens": 192,
                "pillar": "coding",
                "prefix_code": p_txt,
                "prompt": f"Complete the following Python function:\n```python\n{p_txt}",
                "sub_benchmark": "humanevalplus",
                "test_harness": test_code,
            }
        )
        quarantined_texts.append(f"{p_txt}\n{row.get('canonical_solution', '')}")

    for r_i, row in enumerate(
        _stream_hf_dataset_rows("evalplus/mbppplus", None, "test", 64, hf_token)
    ):
        p_txt = str(row.get("prompt") or row.get("text") or "")
        t_list = list(row.get("test_list") or [])
        harness = "\n".join(str(x) for x in t_list[:4])
        eval_items_640.append(
            {
                "item_id": f"mbppplus:{row.get('task_id', r_i)}",
                "max_new_tokens": 192,
                "pillar": "coding",
                "prompt": (
                    f"{p_txt}\nSatisfy these assertions:\n{t_list[0] if t_list else ''}\n```python\n"
                ),
                "sub_benchmark": "mbppplus",
                "test_harness": harness,
            }
        )
        quarantined_texts.append(f"{p_txt}\n{row.get('code', '')}")

    # Pillar 2: Science & Math (3 x 64 = 192 items: TheoremQA, MATH-500, GSM8K)
    for r_i, row in enumerate(
        _stream_hf_dataset_rows("TIGER-Lab/TheoremQA", None, "test", 64, hf_token)
    ):
        q_txt = str(row.get("Question", ""))
        ans = str(row.get("Answer", ""))
        eval_items_640.append(
            {
                "ground_truth": ans,
                "item_id": f"theoremqa:{r_i}",
                "max_new_tokens": 160,
                "pillar": "science_math",
                "prompt": f"Solve concisely and put the final value inside \\boxed{{}}.\n\n{q_txt}\nAnswer:",
                "sub_benchmark": "theoremqa",
            }
        )
        quarantined_texts.append(q_txt)

    for r_i, row in enumerate(
        _stream_hf_dataset_rows("HuggingFaceH4/MATH-500", None, "test", 64, hf_token)
    ):
        q_txt = str(row.get("problem", ""))
        ans = str(row.get("answer", ""))
        eval_items_640.append(
            {
                "ground_truth": ans,
                "item_id": f"math500:{row.get('unique_id', r_i)}",
                "max_new_tokens": 192,
                "pillar": "science_math",
                "prompt": f"Solve step by step concisely and put the final answer in \\boxed{{}}.\n\n{q_txt}\nAnswer:",
                "sub_benchmark": "math500",
            }
        )
        quarantined_texts.append(q_txt)

    for r_i, row in enumerate(
        _stream_hf_dataset_rows("openai/gsm8k", "main", "test", 64, hf_token)
    ):
        q_txt = str(row.get("question", ""))
        raw_a = str(row.get("answer", ""))
        gold = raw_a.split("####")[-1].strip() if "####" in raw_a else raw_a.strip()
        eval_items_640.append(
            {
                "ground_truth": gold,
                "item_id": f"gsm8k:{r_i}",
                "max_new_tokens": 160,
                "pillar": "science_math",
                "prompt": f"Solve this math problem and end with #### <number>.\n\n{q_txt}\nAnswer:",
                "sub_benchmark": "gsm8k",
            }
        )
        quarantined_texts.append(q_txt)

    # Pillar 3: General Knowledge (2 x 64 = 128 items: MMLU-Pro, ARC-Challenge)
    for r_i, row in enumerate(
        _stream_hf_dataset_rows("TIGER-Lab/MMLU-Pro", None, "test", 64, hf_token)
    ):
        q_txt = str(row.get("question", ""))
        opts = list(row.get("options") or [])
        opt_lines = "\n".join(f"({chr(ord('A') + i)}) {o}" for i, o in enumerate(opts[:10]))
        ans = str(row.get("answer", "A")).strip()
        if ans.isdigit():
            ans = chr(ord("A") + int(ans))
        eval_items_640.append(
            {
                "correct_letter": ans,
                "item_id": f"mmlu_pro:{row.get('question_id', r_i)}",
                "max_new_tokens": 48,
                "num_choices": max(2, len(opts)),
                "pillar": "general_knowledge",
                "prompt": f"Choose the single best option (A..J) and end with \\boxed{{LETTER}}.\n\n{q_txt}\n{opt_lines}\nAnswer:",
                "sub_benchmark": "mmlu_pro",
            }
        )
        quarantined_texts.append(q_txt)

    for r_i, row in enumerate(
        _stream_hf_dataset_rows("allenai/ai2_arc", "ARC-Challenge", "test", 64, hf_token)
    ):
        q_txt = str(row.get("question", ""))
        ch = row.get("choices") or {}
        c_texts = list(ch.get("text") or [])
        opt_lines = "\n".join(f"({chr(ord('A') + i)}) {t}" for i, t in enumerate(c_texts[:4]))
        ak = str(row.get("answerKey", "A")).strip().upper()
        if ak in ("1", "2", "3", "4"):
            ak = chr(ord("A") + int(ak) - 1)
        eval_items_640.append(
            {
                "correct_letter": ak,
                "item_id": f"arc_challenge:{row.get('id', r_i)}",
                "max_new_tokens": 48,
                "num_choices": 4,
                "pillar": "general_knowledge",
                "prompt": f"Select the correct option (A, B, C, or D) and state \\boxed{{LETTER}}.\n\n{q_txt}\n{opt_lines}\nAnswer:",
                "sub_benchmark": "arc_challenge",
            }
        )
        quarantined_texts.append(q_txt)

    # Pillar 4: Knowledge Work & Instruction Following (2 x 64 = 128 items: IFEval, BBH)
    for r_i, row in enumerate(
        _stream_hf_dataset_rows("google/IFEval", None, "train", 64, hf_token)
    ):
        p_txt = str(row.get("prompt", ""))
        eval_items_640.append(
            {
                "instruction_id_list": list(row.get("instruction_id_list") or []),
                "item_id": f"ifeval:{row.get('key', r_i)}",
                "kwargs_list": [dict(k or {}) for k in (row.get("kwargs") or [])],
                "max_new_tokens": 192,
                "pillar": "knowledge_work_if",
                "prompt": p_txt,
                "sub_benchmark": "ifeval",
            }
        )
        quarantined_texts.append(p_txt)

    bbh_rows = _stream_hf_dataset_rows(
        "SaylorTwift/bbh", "boolean_expressions", "test", 32, hf_token
    ) + _stream_hf_dataset_rows(
        "SaylorTwift/bbh", "logical_deduction_three_objects", "test", 32, hf_token
    )
    for r_i, row in enumerate(bbh_rows[:64]):
        inp_txt = str(row.get("input", ""))
        tgt = str(row.get("target", ""))
        eval_items_640.append(
            {
                "item_id": f"bbh:{r_i}",
                "max_new_tokens": 64,
                "pillar": "knowledge_work_if",
                "prompt": f"Answer concisely and put the final answer after 'Answer:'.\n\n{inp_txt}\nAnswer:",
                "sub_benchmark": "bbh",
                "target": tgt,
            }
        )
        quarantined_texts.append(inp_txt)

    if len(eval_items_640) != 640:
        raise RuntimeError(f"Expected exactly 640 D_eval_benchmark items, got {len(eval_items_640)}")

    # Vision 3-Domain D_eval_benchmark (256 test images per domain) + D_kl_train/val vision splits
    def _load_vis_tensor_batch(
        ds_id: str, split_n: str, count: int, size_hw: int = 96
    ) -> tuple[torch.Tensor, torch.Tensor, list[np.ndarray]]:
        v_rows = _stream_hf_dataset_rows(ds_id, None, split_n, count, hf_token)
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
        return torch.stack(imgs_t, dim=0), torch.tensor(lbls_l, dtype=torch.long), raw_u8

    v1_te_x, v1_te_y, v1_u8 = _load_vis_tensor_batch("nelorth/oxford-flowers", "test", 256)
    v2_te_x, v2_te_y, v2_u8 = _load_vis_tensor_batch("blanchon/EuroSAT_RGB", "test", 256)
    v3_te_x, v3_te_y, v3_u8 = _load_vis_tensor_batch("uoft-cs/cifar100", "test", 256)

    # Programmatic Contamination Firewalls on ALL 640 LLM eval items & ALL 768 Vision eval images
    txt_fw = TextContaminationFirewall(quarantined_texts)
    vis_fw = VisionContaminationFirewall([*v1_u8, *v2_u8, *v3_u8], dhash_max_hamming=2)

    p_enc_text = build_disjoint_keyed_text_probe_suite()
    p_enc_vis = build_disjoint_keyed_vision_probe_suite(image_size=64)
    p_txt_aud = txt_fw.audit_batch(
        [f"{p.prompt}\n{p.reference_continuation}\n{p.foil_continuation}" for p in p_enc_text]
    )
    p_vis_aud = vis_fw.audit_batch([vp.image_primary for vp in p_enc_vis])
    if p_txt_aud["contaminated_count"] != 0 or p_vis_aud["contaminated_count"] != 0:
        raise RuntimeError(
            f"P_enc firewall breach: text={p_txt_aud['contaminated_count']}, vis={p_vis_aud['contaminated_count']}"
        )

    # Firewalled D_kl_train (32 x 4 = 128) & D_kl_val (16 x 4 = 64) from open train splits ONLY
    train_sources = [
        ("coding", "sahil2801/CodeAlpaca-20k", None, "train"),
        ("science_math", "openai/gsm8k", "main", "train"),
        ("general_knowledge", "allenai/ai2_arc", "ARC-Challenge", "train"),
        ("knowledge_work_if", "HuggingFaceH4/ultrachat_200k", None, "train_sft"),
    ]
    d_kl_train_texts: dict[str, list[str]] = {}
    d_kl_val_texts: dict[str, list[str]] = {}
    purged_d_kl_text = 0
    for ax_name, ds_id, cfg_n, sp_n in train_sources:
        raw_tr = _stream_hf_dataset_rows(ds_id, cfg_n, sp_n, 80, hf_token)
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
        if txt_fw.audit_batch(clean_s)["contaminated_count"] != 0:
            raise RuntimeError(f"Post-firewall overlap remained in {ds_id}")
        d_kl_train_texts[ax_name] = clean_s[:32]
        d_kl_val_texts[ax_name] = clean_s[32:48]

    # Firewalled Vision train/val splits
    v_tr_splits: dict[str, dict[str, torch.Tensor]] = {}
    purged_d_kl_vis = 0
    for dom_k, ds_id in (
        ("v1_fine", "nelorth/oxford-flowers"),
        ("v2_aerial", "blanchon/EuroSAT_RGB"),
        ("v3_robust", "uoft-cs/cifar100"),
    ):
        vx, vy, vu8 = _load_vis_tensor_batch(ds_id, "train", 220)
        vaud = vis_fw.audit_batch(vu8)
        purged_d_kl_vis += int(vaud["contaminated_count"])
        keep_t = torch.tensor(vaud["clean_indices"][:192], dtype=torch.long)
        v_tr_splits[dom_k] = {
            "train_x": vx[keep_t[:128]],
            "train_y": vy[keep_t[:128]],
            "val_x": vx[keep_t[128:192]],
            "val_y": vy[keep_t[128:192]],
        }

    item_manifest_sha256 = hashlib.sha256(
        json.dumps([it["item_id"] for it in eval_items_640], sort_keys=False).encode("utf-8")
    ).hexdigest()

    bundle = {
        "d_eval_item_manifest_sha256": item_manifest_sha256,
        "d_eval_llm_640": eval_items_640,
        "d_eval_vision": {
            "v1_fine": (v1_te_x, v1_te_y),
            "v2_aerial": (v2_te_x, v2_te_y),
            "v3_robust": (v3_te_x, v3_te_y),
        },
        "d_kl_train_texts": d_kl_train_texts,
        "d_kl_val_texts": d_kl_val_texts,
        "d_kl_vision": v_tr_splits,
        "firewall_audit": {
            "d_eval_items_accessed_in_train_or_val": 0,
            "d_eval_llm_total_items": len(eval_items_640),
            "d_eval_sub_benchmark_item_count": 64,
            "d_eval_sub_benchmarks_count": 10,
            "d_kl_overlaps": 0,
            "d_kl_raw_text_purged": purged_d_kl_text,
            "d_kl_raw_vision_purged": purged_d_kl_vis,
            "p_enc_overlaps": 0,
        },
    }
    torch.save(bundle, cache_pt)
    return bundle


def _extract_python_block(gen_text: str) -> str:
    m = re.search(r"```(?:python)?\s*(.*?)```", gen_text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1)
    return gen_text


def _evaluate_llm_on_640_aa_mirror(
    model: Any,
    tokenizer: Any,
    eval_items_640: list[dict[str, Any]],
    *,
    batch_size: int = 16,
    device: str = "cuda",
) -> dict[str, Any]:
    """Evaluate an LLM across all 640 held-out items (`n=64 x 10` open benchmarks) + 1000-boot CIs."""
    import torch

    from model_zoo.muat_lib.hyper_tangent_flagship1 import (
        AAEfficiencyMetrology,
        compute_aa_mirror_intelligence_index,
        compute_paired_bootstrap_mean_ci,
        evaluate_ifeval_constraints,
        execute_python_code_sandboxed,
        grade_bbh_response,
        grade_multiple_choice_response,
        grade_science_math_response,
    )

    model.eval()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_start = time.perf_counter()
    responses: list[str] = [""] * len(eval_items_640)
    total_out_tokens = 0

    # Group by max_new_tokens so short MC batches finish at max_new_tokens=48
    order = sorted(range(len(eval_items_640)), key=lambda i: int(eval_items_640[i]["max_new_tokens"]))
    with torch.no_grad():
        for b0 in range(0, len(order), max(1, batch_size)):
            idxs = order[b0 : b0 + max(1, batch_size)]
            max_new = max(int(eval_items_640[i]["max_new_tokens"]) for i in idxs)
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
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
            )
            new_toks = gen_ids[:, in_len:]
            total_out_tokens += int((new_toks != tokenizer.pad_token_id).sum().item())
            decoded = tokenizer.batch_decode(new_toks, skip_special_tokens=True)
            for loc_i, orig_idx in enumerate(idxs):
                responses[orig_idx] = decoded[loc_i]

    gen_elapsed = max(time.perf_counter() - t_start, 1e-6)
    peak_vram = (
        int(torch.cuda.max_memory_allocated())
        if (device.startswith("cuda") and torch.cuda.is_available())
        else 0
    )

    def _grade_one(pair: tuple[dict[str, Any], str]) -> float:
        it, resp = pair
        sb = str(it["sub_benchmark"])
        if sb == "livecodebench":
            code = _extract_python_block(resp)
            r_sbx = execute_python_code_sandboxed(
                code,
                stdin_text=str(it.get("stdin_text", "")),
                expected_stdout=str(it.get("expected_stdout", "")),
                timeout_sec=2.5,
            )
            return 1.0 if r_sbx["passed"] else 0.0
        if sb == "humanevalplus":
            body = _extract_python_block(resp)
            full_c = body if "def " in body else f"{it.get('prefix_code', '')}{body}"
            r_sbx = execute_python_code_sandboxed(
                full_c, str(it.get("test_harness", "")), timeout_sec=2.5
            )
            return 1.0 if r_sbx["passed"] else 0.0
        if sb == "mbppplus":
            code = _extract_python_block(resp)
            r_sbx = execute_python_code_sandboxed(
                code, str(it.get("test_harness", "")), timeout_sec=2.5
            )
            return 1.0 if r_sbx["passed"] else 0.0
        if sb in ("theoremqa", "math500", "gsm8k"):
            return 1.0 if grade_science_math_response(resp, str(it["ground_truth"])) else 0.0
        if sb in ("mmlu_pro", "arc_challenge"):
            return (
                1.0
                if grade_multiple_choice_response(
                    resp, str(it["correct_letter"]), num_choices=int(it.get("num_choices", 10))
                )
                else 0.0
            )
        if sb == "ifeval":
            res_if = evaluate_ifeval_constraints(
                resp, it["instruction_id_list"], it["kwargs_list"]
            )
            return 1.0 if res_if["prompt_level_strict_passed"] else 0.0
        return 1.0 if grade_bbh_response(resp, str(it["target"])) else 0.0

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        item_scores = list(pool.map(_grade_one, list(zip(eval_items_640, responses, strict=True))))

    sub_scores: dict[str, float] = {}
    pillar_lists: dict[str, list[float]] = {
        "coding": [],
        "general_knowledge": [],
        "knowledge_work_if": [],
        "science_math": [],
    }
    sub_lists: dict[str, list[float]] = {}
    for it, sc in zip(eval_items_640, item_scores, strict=True):
        pillar_lists[str(it["pillar"])].append(sc)
        sub_lists.setdefault(str(it["sub_benchmark"]), []).append(sc)
    for sb_k, vals in sorted(sub_lists.items()):
        sub_scores[sb_k] = round(float(sum(vals) / max(len(vals), 1)), 6)

    p_means = {k: float(sum(v) / max(len(v), 1)) for k, v in pillar_lists.items()}
    eff = AAEfficiencyMetrology(
        mean_output_tokens_per_problem=round(total_out_tokens / float(len(eval_items_640)), 3),
        tokens_per_sec=round(total_out_tokens / gen_elapsed, 3),
        latency_ms=round((gen_elapsed * 1000.0) / float(len(eval_items_640)), 3),
        live_peak_vram_bytes=peak_vram,
    )
    aa_idx = compute_aa_mirror_intelligence_index(
        coding_score=p_means["coding"],
        science_math_score=p_means["science_math"],
        general_knowledge_score=p_means["general_knowledge"],
        knowledge_work_if_score=p_means["knowledge_work_if"],
        efficiency=eff,
    )
    comp_ci = compute_paired_bootstrap_mean_ci(item_scores, n_bootstrap=1000)
    aa_idx["bootstrap_95ci"] = comp_ci
    aa_idx["n_items_per_sub_benchmark"] = 64
    aa_idx["n_total_items"] = len(eval_items_640)
    aa_idx["sub_benchmark_scores"] = sub_scores
    return aa_idx


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=24576,
    timeout=FLAGSHIP1_PHASE1B_GPU_WORKER_TIMEOUT_SEC,
    secrets=[modal.Secret.from_name("zeno-hf-token")],
    volumes={"/vol/flagship1": flagship1_stage1b_volume},
)
def run_flagship1_phase1b_stage1_gpu_worker_remote(shard_spec: dict[str, Any]) -> dict[str, Any]:
    """Astra-gated Stage-1B L4 GPU worker executing the 3-Wave 6-Shard causal DAG."""
    import gc
    import sys

    if not shard_spec.get("astra_stage1b_approved"):
        raise RuntimeError(
            "Stage-1B GPU worker invoked without --confirm-astra-flagship1-stage1b-approved!"
        )

    work_root = Path("/workspace/muat")
    if str(work_root) not in sys.path:
        sys.path.insert(0, str(work_root))

    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file as load_safetensors_file

    from model_zoo.muat_lib.full_ckpt_quant_transfer import (
        quantize_full_module_with_audit,
    )
    from model_zoo.muat_lib.hyper_tangent_flagship1 import (
        ATLAS_CANONICAL_FILENAME,
        BEHAVIORAL_Z_DIM,
        REGIME_A_WITHIN_BACKBONE_LABEL,
        REGIME_B_ZERO_SHOT_UNSEEN_ARCH_LABEL,
        BalancedSVDMSEHyperDecoder,
        HyperTangentUnifiedDecoder,
        RawFactorMSEHyperDecoder,
        SingleModalityHyperDecoderBank,
        analyze_continuous_spectrum_and_qr_probe_leverage,
        analyze_post_training_capability_geometry,
        build_disjoint_keyed_text_probe_suite,
        build_disjoint_keyed_vision_probe_suite,
        build_subject_zero_shot_behavioral_jacobian_frames,
        build_trained_backbone_skill_tangent_frames,
        count_subject_unique_storage_params,
        deploy_subject_precision_variants,
        discover_adapted_subject_modules,
        encode_hf_subject_keyed_behavioral_packet,
        evaluate_cross_arch_merge_applicability,
        evaluate_held_out_family_linear_geometry,
        evaluate_vision_three_domains,
        export_muat_behavioral_atlas_json,
        export_standalone_merged_hf_pretrained,
        extract_full_weight_specialist_balanced_targets,
        extract_probex_dsprobe_weight_summary,
        load_subject_int8_quantized,
        materialize_merged_full_weight_subject,
        merge_dare_ties,
        merge_naive_lora_factors,
        merge_task_arithmetic,
        merge_ties,
        select_generalist_z_on_d_kl_val,
        train_unified_hyper_tangent_and_ablations,
        validate_peft_lora_adapter_eligibility,
    )
    from model_zoo.muat_lib.m2_tokenization_gauge import canonical_balanced_lora_factors
    from model_zoo.muat_lib.m5_compilation_engine import solve_dual_gram_ridge_head

    t0 = time.perf_counter()
    shard_id = int(shard_spec["shard_id"])
    shard_role = str(shard_spec["shard_role"])
    hf_token = (
        os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    ).strip() or None

    vol_root = Path("/vol/flagship1")
    stage_dir = vol_root / "stage1b"
    ckpt_dir = vol_root / "checkpoints"
    art_dir = vol_root / "artifacts"
    for d in (stage_dir, ckpt_dir, art_dir):
        d.mkdir(parents=True, exist_ok=True)

    m6_dir = work_root / "milestones" / "06_empirical_and_open_llms"
    census_doc = json.loads((m6_dir / "flagship1_phase1a_census.json").read_text(encoding="utf-8"))
    census_sha = hashlib.sha256((m6_dir / "flagship1_phase1a_census.json").read_bytes()).hexdigest()
    manifest_doc = build_flagship1_phase1a_manifest_v1_2(census_doc, census_sha)

    if shard_id in (3, 4, 5):
        flagship1_stage1b_volume.reload()

    # ------------------------------------------------------------------
    # WAVE 1 · SHARD 0: Sense all 199 Stage-1 nodes + continuous spectrum / QR + angles
    # ------------------------------------------------------------------
    if shard_id == 0:
        text_probes = build_disjoint_keyed_text_probe_suite()
        vis_probes = build_disjoint_keyed_vision_probe_suite(image_size=64)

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
        provenance_quirks: list[dict[str, Any]] = []
        resp_by_repo: dict[str, torch.Tensor] = {}
        z_by_repo: dict[str, torch.Tensor] = {}

        for m_entry in s1_models:
            rid = str(m_entry["repo_id"])
            sha = str(m_entry["sha"])
            mod_s = str(m_entry["modality"])
            fam_s = str(m_entry["family_group"])
            try:
                subj, tok = _load_hf_stage1_subject_and_tokenizer(
                    rid, sha, mod_s, hf_token, family_group=fam_s, device="cuda"
                )
                pkt = encode_hf_subject_keyed_behavioral_packet(
                    subj,
                    modality=mod_s,
                    tokenizer=tok,
                    text_probes=text_probes,
                    vision_probes=vis_probes,
                    batch_size=32,
                    device="cuda",
                )
                px_16 = extract_probex_dsprobe_weight_summary(subj)
                u_p = count_subject_unique_storage_params(subj)
                resp_by_repo[rid] = pkt["probe_response_256"].cpu()
                z_by_repo[rid] = pkt["z_universal"].cpu()
                atlas_records.append(
                    {
                        "dsprobe_features": px_16.tolist(),
                        "family": fam_s,
                        "is_full_weight_subject": True,
                        "modality": mod_s,
                        "node_id": rid,
                        "precision": "BF16",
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

                # Precision trajectories attached to this base
                for p_node in prec_by_base.get(rid, []):
                    sch = str(p_node["precision_scheme"])
                    q_mod, _ = quantize_full_module_with_audit(
                        subj.cpu(),
                        sch,
                        forward_dtype="FP32_dequant",
                        hard_unique_param_ceiling=STAGE1_UNIQUE_PARAM_CEILING,
                    )
                    q_mod = q_mod.to("cuda")
                    q_pkt = encode_hf_subject_keyed_behavioral_packet(
                        q_mod,
                        modality=mod_s,
                        tokenizer=tok,
                        text_probes=text_probes,
                        vision_probes=vis_probes,
                        base_response_256=pkt["probe_response_256"],
                        batch_size=32,
                        device="cuda",
                    )
                    q_px = extract_probex_dsprobe_weight_summary(q_mod, reference_model=subj.to("cuda"))
                    atlas_records.append(
                        {
                            "dsprobe_features": q_px.tolist(),
                            "family": fam_s,
                            "is_full_weight_subject": True,
                            "modality": mod_s,
                            "node_id": str(p_node["node_id"]),
                            "precision": sch,
                            "probe_response_256": q_pkt["probe_response_256"].tolist(),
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
                    del q_mod
                    torch.cuda.empty_cache()

                # Stage-1 PEFT LoRAs attached to this base (reversible in-place merge)
                for l_node in loras_by_base.get(rid, []):
                    aid = str(l_node["adapter_repo_id"])
                    asha = str(l_node["sha"])
                    try:
                        ac_f = hf_hub_download(
                            repo_id=aid, filename="adapter_config.json", revision=asha, token=hf_token
                        )
                        st_f = hf_hub_download(
                            repo_id=aid, filename="adapter_model.safetensors", revision=asha, token=hf_token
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
                        r_l = int(ac_doc["r"])
                        alpha_l = float(ac_doc.get("lora_alpha") or r_l)
                        scale_l = alpha_l / float(max(r_l, 1))

                        mod_map = dict(subj.named_modules())
                        saved_orig: dict[str, torch.Tensor] = {}
                        try:
                            a_keys = [k for k in l_tensors if ".lora_A." in k]
                            for ak in a_keys:
                                bk = ak.replace(".lora_A.", ".lora_B.")
                                if bk not in l_tensors:
                                    continue
                                stem = ak.split(".lora_A.")[0]
                                for pref in ("base_model.model.", "base_model."):
                                    stem = stem.removeprefix(pref)
                                target_sub = mod_map.get(stem)
                                if target_sub is None:
                                    matches = [m_k for m_k in mod_map if m_k.endswith(stem)]
                                    if matches:
                                        target_sub = mod_map[matches[0]]
                                        stem = matches[0]
                                if target_sub is not None and hasattr(target_sub, "weight"):
                                    w_t = target_sub.weight
                                    la = l_tensors[ak].to(device=w_t.device, dtype=torch.float32)
                                    lb = l_tensors[bk].to(device=w_t.device, dtype=torch.float32)
                                    dw = (scale_l * (lb.reshape(lb.shape[0], -1) @ la.reshape(la.shape[0], -1))).reshape(w_t.shape)
                                    if tuple(dw.shape) == tuple(w_t.shape):
                                        saved_orig[stem] = w_t.detach().clone()
                                        with torch.no_grad():
                                            w_t.add_(dw.to(w_t.dtype))
                            l_pkt = encode_hf_subject_keyed_behavioral_packet(
                                subj,
                                modality=mod_s,
                                tokenizer=tok,
                                text_probes=text_probes,
                                vision_probes=vis_probes,
                                base_response_256=pkt["probe_response_256"],
                                batch_size=32,
                                device="cuda",
                            )
                            l_px = extract_probex_dsprobe_weight_summary(subj)
                            atlas_records.append(
                                {
                                    "dsprobe_features": l_px.tolist(),
                                    "family": fam_s,
                                    "is_full_weight_subject": False,
                                    "modality": mod_s,
                                    "node_id": f"lora:{aid}",
                                    "precision": "BF16_MERGED_LORA",
                                    "probe_response_256": l_pkt["probe_response_256"].tolist(),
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
                            with torch.no_grad():
                                for st_k, orig_w in saved_orig.items():
                                    mod_map[st_k].weight.copy_(orig_w)
                    except (OSError, ValueError, KeyError, RuntimeError) as l_exc:
                        provenance_quirks.append({"node_id": aid, "error": str(l_exc)[:220]})

                del subj, tok
            except (OSError, ValueError, KeyError, RuntimeError) as m_exc:
                provenance_quirks.append({"node_id": rid, "error": str(m_exc)[:220]})
            gc.collect()
            torch.cuda.empty_cache()

        resp_mat = torch.tensor([r["probe_response_256"] for r in atlas_records], dtype=torch.float64)
        z_mat = torch.tensor([r["z"] for r in atlas_records], dtype=torch.float64)
        cont_diag = analyze_continuous_spectrum_and_qr_probe_leverage(
            resp_mat,
            z_matrix=z_mat,
            modalities=[str(r["modality"]) for r in atlas_records],
            subset_budgets=(16, 32, 64, 128),
        )

        # Pairwise principal & signed directional angles across real HF post-training shifts
        real_shift_trees = [
            (
                "Qwen/Qwen2.5-1.5B",
                {
                    "Coder-1.5B-Instruct": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
                    "Instruct-1.5B": "Qwen/Qwen2.5-1.5B-Instruct",
                    "Math-1.5B-Instruct": "Qwen/Qwen2.5-Math-1.5B-Instruct",
                    "R1-Distill-1.5B": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
                },
            ),
            (
                "Qwen/Qwen2.5-1.5B-Instruct",
                {
                    "Coder-1.5B-Instruct": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
                    "Math-1.5B-Instruct": "Qwen/Qwen2.5-Math-1.5B-Instruct",
                    "R1-Distill-1.5B": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
                },
            ),
            (
                "Qwen/Qwen2.5-0.5B",
                {
                    "Coder-0.5B-Instruct": "Qwen/Qwen2.5-Coder-0.5B-Instruct",
                    "Instruct-0.5B": "Qwen/Qwen2.5-0.5B-Instruct",
                },
            ),
            (
                "Qwen/Qwen3-0.6B-Base",
                {
                    "Qwen3-0.6B": "Qwen/Qwen3-0.6B",
                    "Qwen3-1.7B": "Qwen/Qwen3-1.7B",
                },
            ),
        ]
        capability_geometries: dict[str, Any] = {}
        for origin_repo, child_map in real_shift_trees:
            if origin_repo in z_by_repo:
                avail = {lbl: z_by_repo[cr] for lbl, cr in child_map.items() if cr in z_by_repo}
                if len(avail) >= 2:
                    capability_geometries[origin_repo] = analyze_post_training_capability_geometry(
                        z_by_repo[origin_repo], avail
                    )

        out_pt = stage_dir / "shard0_atlas.pt"
        torch.save(
            {
                "atlas_records": atlas_records,
                "capability_geometries": capability_geometries,
                "continuous_spectrum_and_qr_diagnostics": cont_diag,
                "provenance_quirks": provenance_quirks,
                "resp_by_repo": resp_by_repo,
                "z_by_repo": z_by_repo,
            },
            out_pt,
        )
        flagship1_stage1b_volume.commit()
        return {
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "nodes_sensed": len(atlas_records),
            "output_artifact": str(out_pt),
            "provenance_quirks_count": len(provenance_quirks),
            "shard_id": shard_id,
            "shard_role": shard_role,
        }

    # ------------------------------------------------------------------
    # WAVE 1 · SHARD 1: Vision + BERT + Sub-1B M2 targets, frames, D_kl caches, & anchors
    # ------------------------------------------------------------------
    if shard_id == 1:
        splits = _prepare_and_firewall_stage1b_four_role_splits(hf_token, stage_dir)
        s1_by_repo = {str(m["repo_id"]): m for m in manifest_doc["stage1_active_models"]}
        text_probes = build_disjoint_keyed_text_probe_suite()
        vis_probes = build_disjoint_keyed_vision_probe_suite(image_size=64)

        # 1. Vision anchors + domain-adapted trunk targets on firewalled D_kl_vision
        vision_anchor_results: dict[str, Any] = {}
        for v_repo in TIER2_VISION_ANCHOR_REPOS:
            vm_meta = s1_by_repo[v_repo]
            v_mod, _ = _load_hf_stage1_subject_and_tokenizer(
                v_repo, str(vm_meta["sha"]), "vision", hf_token, family_group=str(vm_meta["family_group"])
            )
            # Fit linear readout per domain STRICTLY on firewalled D_kl_vision train_x/train_y
            dom_eval_scores: dict[str, float] = {}
            for dom_k, eval_k in (
                ("v1_fine", "v1_fine"),
                ("v2_aerial", "v2_aerial"),
                ("v3_robust", "v3_robust"),
            ):
                trx = splits["d_kl_vision"][dom_k]["train_x"].to("cuda")
                try_y = splits["d_kl_vision"][dom_k]["train_y"]
                tex, tey = splits["d_eval_vision"][eval_k]
                with torch.no_grad():
                    x_tr_rs = torch.nn.functional.interpolate(trx, size=(224, 224), mode="bilinear", align_corners=False)
                    x_te_rs = torch.nn.functional.interpolate(tex.to("cuda"), size=(224, 224), mode="bilinear", align_corners=False)
                    f_tr = v_mod(x_tr_rs)
                    f_tr_t = (f_tr.logits if hasattr(f_tr, "logits") else f_tr).detach().cpu().to(torch.float64)
                    f_te = v_mod(x_te_rs)
                    f_te_t = (f_te.logits if hasattr(f_te, "logits") else f_te).detach().cpu().to(torch.float64)
                n_c = int(max(int(try_y.max().item()), int(tey.max().item())) + 1)
                y_oh = torch.nn.functional.one_hot(try_y.clamp(0, n_c - 1), num_classes=n_c).to(torch.float64)
                head = solve_dual_gram_ridge_head(f_tr_t, y_oh, base_feature_ridge=1.0, bias_ridge=1.0)
                preds = (f_te_t @ head.delta_weight.T + head.delta_bias.unsqueeze(0)).argmax(dim=-1)
                dom_eval_scores[dom_k] = round(float((preds == tey).to(torch.float64).mean().item()), 6)
            vision_anchor_results[v_repo] = dom_eval_scores
            del v_mod
            torch.cuda.empty_cache()

        # Vision training shift: vit-base-patch16-224 -> vit-base-beans (trunk shapes identical!)
        vit_b0, _ = _load_hf_stage1_subject_and_tokenizer(
            "google/vit-base-patch16-224", s1_by_repo["google/vit-base-patch16-224"]["sha"], "vision", hf_token, device="cpu"
        )
        vit_b1, _ = _load_hf_stage1_subject_and_tokenizer(
            "nateraw/vit-base-beans", s1_by_repo["nateraw/vit-base-beans"]["sha"], "vision", hf_token, device="cpu"
        )
        vit_descs = discover_adapted_subject_modules(vit_b0, modality="vision", arch_family="vit_deit")
        vit_targets = extract_full_weight_specialist_balanced_targets(vit_b1, vit_b0, vit_descs, rank=16)
        vit_frames = build_trained_backbone_skill_tangent_frames(vit_b0, vit_descs, [vit_targets], basis_k=48, r_each=16)
        vp0 = encode_hf_subject_keyed_behavioral_packet(vit_b0.to("cuda"), modality="vision", vision_probes=vis_probes, device="cuda")
        vp1 = encode_hf_subject_keyed_behavioral_packet(
            vit_b1.to("cuda"), modality="vision", vision_probes=vis_probes, base_response_256=vp0["probe_response_256"], device="cuda"
        )
        del vit_b0, vit_b1
        torch.cuda.empty_cache()

        # 2. BERT training shifts: bert_uncased_L-4_H-128_A-2 -> MNLI & MASSIVE
        bert0, b_tok = _load_hf_stage1_subject_and_tokenizer(
            "google/bert_uncased_L-4_H-128_A-2", s1_by_repo["google/bert_uncased_L-4_H-128_A-2"]["sha"], "masked_text_encoder", hf_token, device="cpu"
        )
        bert_mnli, _ = _load_hf_stage1_subject_and_tokenizer(
            "gokulsrinivasagan/bert_uncased_L-4_H-128_A-2_mnli",
            s1_by_repo["gokulsrinivasagan/bert_uncased_L-4_H-128_A-2_mnli"]["sha"],
            "masked_text_encoder",
            hf_token,
            device="cpu",
        )
        bert_descs = discover_adapted_subject_modules(bert0, modality="masked_text_encoder", arch_family="bert_encoder")
        bert_targets = extract_full_weight_specialist_balanced_targets(bert_mnli, bert0, bert_descs, rank=16)
        bert_frames = build_trained_backbone_skill_tangent_frames(bert0, bert_descs, [bert_targets], basis_k=48, r_each=16)
        bp0 = encode_hf_subject_keyed_behavioral_packet(bert0.to("cuda"), modality="masked_text_encoder", tokenizer=b_tok, text_probes=text_probes, device="cuda")
        bp1 = encode_hf_subject_keyed_behavioral_packet(
            bert_mnli.to("cuda"), modality="masked_text_encoder", tokenizer=b_tok, text_probes=text_probes, base_response_256=bp0["probe_response_256"], device="cuda"
        )
        del bert0, bert_mnli
        torch.cuda.empty_cache()

        # 3. Sub-1B LLM Regime A (Qwen2.5-0.5B-Instruct -> Coder-0.5B-Instruct) & Regime B (Qwen3-0.6B Jacobian)
        q05_base, q05_tok = _load_hf_stage1_subject_and_tokenizer(
            "Qwen/Qwen2.5-0.5B-Instruct", s1_by_repo["Qwen/Qwen2.5-0.5B-Instruct"]["sha"], "causal_llm", hf_token, device="cpu"
        )
        q05_coder, _ = _load_hf_stage1_subject_and_tokenizer(
            "Qwen/Qwen2.5-Coder-0.5B-Instruct", s1_by_repo["Qwen/Qwen2.5-Coder-0.5B-Instruct"]["sha"], "causal_llm", hf_token, device="cpu"
        )
        q05_descs = discover_adapted_subject_modules(q05_base, modality="causal_llm", arch_family="qwen2_causal")
        q05_coder_targets = extract_full_weight_specialist_balanced_targets(q05_coder, q05_base, q05_descs, rank=16)
        q05_frames_rega = build_trained_backbone_skill_tangent_frames(q05_base, q05_descs, [q05_coder_targets], basis_k=48, r_each=16)

        q05_cal_enc = q05_tok(
            splits["d_kl_train_texts"]["coding"][:8], return_tensors="pt", padding=True, truncation=True, max_length=96
        )
        q05_val_enc = q05_tok(
            splits["d_kl_val_texts"]["coding"][:8], return_tensors="pt", padding=True, truncation=True, max_length=96
        )
        q05_coder_cu = q05_coder.to("cuda")
        q05_base_cu = q05_base.to("cuda")
        qp0 = encode_hf_subject_keyed_behavioral_packet(q05_base_cu, modality="causal_llm", tokenizer=q05_tok, text_probes=text_probes, device="cuda")
        qp_coder = encode_hf_subject_keyed_behavioral_packet(
            q05_coder_cu, modality="causal_llm", tokenizer=q05_tok, text_probes=text_probes, base_response_256=qp0["probe_response_256"], device="cuda"
        )
        with torch.no_grad():
            q05_train_teacher = torch.softmax(
                q05_coder_cu(q05_cal_enc["input_ids"].to("cuda"), attention_mask=q05_cal_enc["attention_mask"].to("cuda")).logits[:, -1, :].to(torch.float32),
                dim=-1,
            ).cpu()
            q05_val_teacher = torch.softmax(
                q05_coder_cu(q05_val_enc["input_ids"].to("cuda"), attention_mask=q05_val_enc["attention_mask"].to("cuda")).logits[:, -1, :].to(torch.float32),
                dim=-1,
            ).cpu()
        del q05_base, q05_coder, q05_base_cu, q05_coder_cu
        torch.cuda.empty_cache()

        # Regime B Behavioral-Jacobian frame on Qwen3-0.6B at W_0 ONLY (0 Qwen3 specialists!)
        q3_06, q3_06_tok = _load_hf_stage1_subject_and_tokenizer(
            "Qwen/Qwen3-0.6B", s1_by_repo["Qwen/Qwen3-0.6B"]["sha"], "causal_llm", hf_token, device="cuda"
        )
        q3_06_descs = discover_adapted_subject_modules(q3_06, modality="causal_llm", arch_family="qwen3_qknorm_causal")
        q3_06_ax_fns = []
        for ax_n in ("coding", "science_math", "general_knowledge", "knowledge_work_if"):
            enc_ax = q3_06_tok(
                splits["d_kl_train_texts"][ax_n][:4], return_tensors="pt", padding=True, truncation=True, max_length=64
            ).to("cuda")
            q3_06_ax_fns.append(
                lambda m, _e=enc_ax: m(_e["input_ids"], attention_mask=_e["attention_mask"], labels=_e["input_ids"]).loss
            )
        q3_06_frames_regb = build_subject_zero_shot_behavioral_jacobian_frames(
            q3_06, q3_06_descs, q3_06_ax_fns, basis_k=48, r_per_axis=8
        )
        del q3_06
        torch.cuda.empty_cache()

        # Evaluate Sub-1B Tier-2 LLM Anchor Panel (< 1.0B) on 640-item D_eval_benchmark
        sub1b_anchors = [
            r
            for r in TIER2_STRATIFIED_LLM_ANCHOR_REPOS
            if int(s1_by_repo.get(r, {}).get("exact_unique_storage_params", 3_000_000_000)) < 900_000_000
        ]
        sub1b_anchor_evals: dict[str, Any] = {}
        for a_repo in sub1b_anchors:
            am = s1_by_repo[a_repo]
            mod_a, tok_a = _load_hf_stage1_subject_and_tokenizer(
                a_repo, str(am["sha"]), "causal_llm", hf_token, family_group=str(am["family_group"]), device="cuda"
            )
            sub1b_anchor_evals[a_repo] = _evaluate_llm_on_640_aa_mirror(
                mod_a, tok_a, splits["d_eval_llm_640"], batch_size=24, device="cuda"
            )
            del mod_a, tok_a
            gc.collect()
            torch.cuda.empty_cache()

        out_pt = stage_dir / "shard1_sub1b_vis.pt"
        torch.save(
            {
                "bert_bundle": {
                    "balanced_targets": bert_targets,
                    "descriptors": bert_descs,
                    "frames": bert_frames,
                    "z_centered": bp1["z_centered"].cpu(),
                },
                "q05_bundle": {
                    "cal_input_ids": q05_cal_enc["input_ids"].cpu(),
                    "coder_targets": q05_coder_targets,
                    "descriptors": q05_descs,
                    "frames_regime_a": q05_frames_rega,
                    "train_teacher_probs": q05_train_teacher,
                    "val_input_ids": q05_val_enc["input_ids"].cpu(),
                    "val_teacher_probs": q05_val_teacher,
                    "z_coder_centered": qp_coder["z_centered"].cpu(),
                },
                "q3_06_regime_b_bundle": {
                    "descriptors": q3_06_descs,
                    "frames_regime_b": q3_06_frames_regb,
                },
                "sub1b_anchor_evals": sub1b_anchor_evals,
                "vision_anchor_results": vision_anchor_results,
                "vision_bundle": {
                    "balanced_targets": vit_targets,
                    "descriptors": vit_descs,
                    "frames": vit_frames,
                    "z_centered": vp1["z_centered"].cpu(),
                },
            },
            out_pt,
        )
        flagship1_stage1b_volume.commit()
        return {
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "output_artifact": str(out_pt),
            "shard_id": shard_id,
            "shard_role": shard_role,
            "sub1b_anchors_evaluated": len(sub1b_anchor_evals),
            "vision_anchors_evaluated": len(vision_anchor_results),
        }

    # ------------------------------------------------------------------
    # WAVE 1 · SHARD 2: 1.5B Quartet/R1-1.5B (196-matrix trunk) + 1B-1.78B Regime B & Anchors
    # ------------------------------------------------------------------
    if shard_id == 2:
        splits = _prepare_and_firewall_stage1b_four_role_splits(hf_token, stage_dir)
        s1_by_repo = {str(m["repo_id"]): m for m in manifest_doc["stage1_active_models"]}
        text_probes = build_disjoint_keyed_text_probe_suite()

        q15_origin_id = "Qwen/Qwen2.5-1.5B-Instruct"
        q15_base, q15_tok = _load_hf_stage1_subject_and_tokenizer(
            q15_origin_id, s1_by_repo[q15_origin_id]["sha"], "causal_llm", hf_token, device="cuda"
        )
        q15_descs = discover_adapted_subject_modules(q15_base, modality="causal_llm", arch_family="qwen2_causal")
        qp15_origin = encode_hf_subject_keyed_behavioral_packet(
            q15_base, modality="causal_llm", tokenizer=q15_tok, text_probes=text_probes, device="cuda"
        )
        q15_base_cpu = q15_base.cpu()
        torch.cuda.empty_cache()

        cal_enc_15 = q15_tok(
            [
                *splits["d_kl_train_texts"]["coding"][:3],
                *splits["d_kl_train_texts"]["science_math"][:3],
                *splits["d_kl_train_texts"]["knowledge_work_if"][:2],
            ],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=96,
        )
        val_enc_15 = q15_tok(
            [
                *splits["d_kl_val_texts"]["coding"][:3],
                *splits["d_kl_val_texts"]["science_math"][:3],
                *splits["d_kl_val_texts"]["knowledge_work_if"][:2],
            ],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=96,
        )

        spec_repos_15 = {
            "coder_1p5b": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
            "math_1p5b": "Qwen/Qwen2.5-Math-1.5B-Instruct",
            "r1_distill_1p5b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        }
        q15_targets_by_sp: dict[str, Any] = {}
        q15_z_by_sp: dict[str, torch.Tensor] = {}
        q15_train_teachers: dict[str, torch.Tensor] = {}
        q15_val_teachers: list[torch.Tensor] = []

        for sp_key, sp_repo in spec_repos_15.items():
            sp_mod, _ = _load_hf_stage1_subject_and_tokenizer(
                sp_repo, s1_by_repo[sp_repo]["sha"], "causal_llm", hf_token, device="cuda"
            )
            sp_pkt = encode_hf_subject_keyed_behavioral_packet(
                sp_mod,
                modality="causal_llm",
                tokenizer=q15_tok,
                text_probes=text_probes,
                base_response_256=qp15_origin["probe_response_256"],
                device="cuda",
            )
            q15_z_by_sp[sp_key] = sp_pkt["z_centered"].cpu()
            with torch.no_grad():
                q15_train_teachers[sp_key] = torch.softmax(
                    sp_mod(cal_enc_15["input_ids"].to("cuda"), attention_mask=cal_enc_15["attention_mask"].to("cuda")).logits[:, -1, :].to(torch.float32),
                    dim=-1,
                ).cpu()
                q15_val_teachers.append(
                    torch.softmax(
                        sp_mod(val_enc_15["input_ids"].to("cuda"), attention_mask=val_enc_15["attention_mask"].to("cuda")).logits[:, -1, :].to(torch.float32),
                        dim=-1,
                    ).cpu()
                )
            sp_cpu = sp_mod.cpu()
            del sp_mod
            torch.cuda.empty_cache()
            q15_targets_by_sp[sp_key] = extract_full_weight_specialist_balanced_targets(
                sp_cpu, q15_base_cpu, q15_descs, rank=16
            )
            del sp_cpu
            gc.collect()

        q15_frames_rega = build_trained_backbone_skill_tangent_frames(
            q15_base_cpu,
            q15_descs,
            [q15_targets_by_sp[k] for k in sorted(q15_targets_by_sp)],
            basis_k=48,
            r_each=12,
        )
        del q15_base_cpu
        gc.collect()

        # Regime B Behavioral-Jacobian frames on Qwen3-1.7B & Llama-3.2-1B-Instruct (0 target specialists!)
        regime_b_1b_17b_frames: dict[str, Any] = {}
        for rb_repo, rb_arch in (
            ("Qwen/Qwen3-1.7B", "qwen3_qknorm_causal"),
            ("meta-llama/Llama-3.2-1B-Instruct", "llama_smollm_falcon_olmo_pythia"),
        ):
            if rb_repo not in s1_by_repo:
                continue
            rb_mod, rb_tok = _load_hf_stage1_subject_and_tokenizer(
                rb_repo, s1_by_repo[rb_repo]["sha"], "causal_llm", hf_token, device="cuda"
            )
            rb_descs = discover_adapted_subject_modules(rb_mod, modality="causal_llm", arch_family=rb_arch)
            rb_fns = []
            for ax_n in ("coding", "science_math", "general_knowledge", "knowledge_work_if"):
                enc_ax = rb_tok(
                    splits["d_kl_train_texts"][ax_n][:4], return_tensors="pt", padding=True, truncation=True, max_length=64
                ).to("cuda")
                rb_fns.append(
                    lambda m, _e=enc_ax: m(_e["input_ids"], attention_mask=_e["attention_mask"], labels=_e["input_ids"]).loss
                )
            rb_frames = build_subject_zero_shot_behavioral_jacobian_frames(
                rb_mod, rb_descs, rb_fns, basis_k=48, r_per_axis=8
            )
            regime_b_1b_17b_frames[rb_repo] = {
                "arch_family": rb_arch,
                "descriptors": rb_descs,
                "frames_regime_b": rb_frames,
            }
            del rb_mod, rb_tok
            gc.collect()
            torch.cuda.empty_cache()

        # Evaluate 1.0B - 1.78B Tier-2 LLM Anchor Panel on 640-item D_eval_benchmark
        anchors_1b_plus = [
            r
            for r in [*TIER2_STRATIFIED_LLM_ANCHOR_REPOS, "EleutherAI/pythia-1b-deduped"]
            if r in s1_by_repo
            and int(s1_by_repo[r]["exact_unique_storage_params"]) >= 900_000_000
        ]
        dedup_anchors = list(dict.fromkeys(anchors_1b_plus))
        anchor_1b_evals: dict[str, Any] = {}
        for a_repo in dedup_anchors:
            am = s1_by_repo[a_repo]
            mod_a, tok_a = _load_hf_stage1_subject_and_tokenizer(
                a_repo, str(am["sha"]), "causal_llm", hf_token, family_group=str(am["family_group"]), device="cuda"
            )
            anchor_1b_evals[a_repo] = _evaluate_llm_on_640_aa_mirror(
                mod_a, tok_a, splits["d_eval_llm_640"], batch_size=16, device="cuda"
            )
            del mod_a, tok_a
            gc.collect()
            torch.cuda.empty_cache()

        out_pt = stage_dir / "shard2_1b_1_7b.pt"
        torch.save(
            {
                "anchor_1b_evals": anchor_1b_evals,
                "q15_bundle": {
                    "cal_input_ids": cal_enc_15["input_ids"].cpu(),
                    "descriptors": q15_descs,
                    "frames_regime_a": q15_frames_rega,
                    "targets_by_specialist": q15_targets_by_sp,
                    "train_teachers": q15_train_teachers,
                    "val_input_ids": val_enc_15["input_ids"].cpu(),
                    "val_teacher_mean": sum(q15_val_teachers) / float(len(q15_val_teachers)),
                    "z_by_specialist": q15_z_by_sp,
                },
                "regime_b_1b_17b_frames": regime_b_1b_17b_frames,
            },
            out_pt,
        )
        flagship1_stage1b_volume.commit()
        return {
            "anchors_1b_plus_evaluated": len(anchor_1b_evals),
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "output_artifact": str(out_pt),
            "q15_trunk_matrices_extracted": len(q15_descs),
            "shard_id": shard_id,
            "shard_role": shard_role,
        }

    # ------------------------------------------------------------------
    # WAVE 2 · SHARD 3: Train ONE Unified Hyper-TANGENT + Ablations 1-3 & Stage Standalone BF16
    # ------------------------------------------------------------------
    if shard_id == 3:
        s1_by_repo = {str(m["repo_id"]): m for m in manifest_doc["stage1_active_models"]}
        sh1 = torch.load(stage_dir / "shard1_sub1b_vis.pt", map_location="cpu", weights_only=False)
        sh2 = torch.load(stage_dir / "shard2_1b_1_7b.pt", map_location="cpu", weights_only=False)

        # Load INT8 quantized Qwen2.5-0.5B-Instruct & Qwen2.5-1.5B-Instruct for behavioral forward-KL
        q05_orig, q05_tok = _load_hf_stage1_subject_and_tokenizer(
            "Qwen/Qwen2.5-0.5B-Instruct", s1_by_repo["Qwen/Qwen2.5-0.5B-Instruct"]["sha"], "causal_llm", hf_token, device="cpu"
        )
        q05_int8, _ = load_subject_int8_quantized(q05_orig)
        q05_int8 = q05_int8.to("cuda")

        q15_orig, q15_tok = _load_hf_stage1_subject_and_tokenizer(
            "Qwen/Qwen2.5-1.5B-Instruct", s1_by_repo["Qwen/Qwen2.5-1.5B-Instruct"]["sha"], "causal_llm", hf_token, device="cpu"
        )
        q15_int8, _ = load_subject_int8_quantized(q15_orig)
        q15_int8 = q15_int8.to("cuda")

        q15_b = sh2["q15_bundle"]
        q05_b = sh1["q05_bundle"]
        training_tasks: list[dict[str, Any]] = [
            {
                "balanced_targets": sh1["vision_bundle"]["balanced_targets"],
                "descriptors": sh1["vision_bundle"]["descriptors"],
                "frames": sh1["vision_bundle"]["frames"],
                "modality": "vision",
                "task_id": "vision_vit_beans",
                "z_target": sh1["vision_bundle"]["z_centered"],
            },
            {
                "balanced_targets": sh1["bert_bundle"]["balanced_targets"],
                "descriptors": sh1["bert_bundle"]["descriptors"],
                "frames": sh1["bert_bundle"]["frames"],
                "modality": "masked_text_encoder",
                "task_id": "bert_l4_mnli",
                "z_target": sh1["bert_bundle"]["z_centered"],
            },
            {
                "balanced_targets": q05_b["coder_targets"],
                "descriptors": q05_b["descriptors"],
                "frames": q05_b["frames_regime_a"],
                "int8_kl_bundle": {
                    "int8_base_model": q05_int8,
                    "kl_inputs": q05_b["cal_input_ids"],
                    "teacher_probs": q05_b["train_teacher_probs"],
                },
                "modality": "causal_llm",
                "task_id": "qwen2p5_0p5b_coder",
                "z_target": q05_b["z_coder_centered"],
            },
        ]
        for sp_k in sorted(q15_b["targets_by_specialist"]):
            training_tasks.append(
                {
                    "balanced_targets": q15_b["targets_by_specialist"][sp_k],
                    "descriptors": q15_b["descriptors"],
                    "frames": q15_b["frames_regime_a"],
                    "int8_kl_bundle": {
                        "int8_base_model": q15_int8,
                        "kl_inputs": q15_b["cal_input_ids"],
                        "teacher_probs": q15_b["train_teachers"][sp_k],
                    },
                    "modality": "causal_llm",
                    "task_id": f"qwen2p5_1p5b_{sp_k}",
                    "z_target": q15_b["z_by_specialist"][sp_k],
                }
            )

        trained = train_unified_hyper_tangent_and_ablations(
            training_tasks,
            basis_k=48,
            lora_rank=16,
            hidden_dim=192,
            ablation3_hidden_dim=128,
            steps=120,
            lr=2.5e-3,
            kl_weight=0.30,
            device="cuda",
        )
        unified_dec: HyperTangentUnifiedDecoder = trained["primary_hyper_tangent"]

        # Select generalist z* STRICTLY on firewalled D_kl_val (0 D_eval_benchmark access!)
        z_sel_15 = select_generalist_z_on_d_kl_val(
            unified_dec,
            q15_int8,
            q15_b["descriptors"],
            q15_b["frames_regime_a"],
            q15_b["z_by_specialist"],
            [{"inputs": q15_b["val_input_ids"], "teacher_probs": q15_b["val_teacher_mean"]}],
        )
        z_sel_05 = select_generalist_z_on_d_kl_val(
            unified_dec,
            q05_int8,
            q05_b["descriptors"],
            q05_b["frames_regime_a"],
            {"coder_0p5b": q05_b["z_coder_centered"]},
            [{"inputs": q05_b["val_input_ids"], "teacher_probs": q05_b["val_teacher_probs"]}],
        )
        del q05_int8, q15_int8
        torch.cuda.empty_cache()

        z_star_15 = z_sel_15["selected_z_star_tensor"].to("cuda")
        z_star_05 = z_sel_05["selected_z_star_tensor"].to("cuda")

        # Save unified Hyper-TANGENT + Ablation 1-3 checkpoints
        unified_ckpt_path = ckpt_dir / "unified_hyper_tangent_v1.pt"
        torch.save(
            {
                "ablation1_state_dict": trained["ablation1_raw_mse"].cpu().state_dict(),
                "ablation2_state_dict": trained["ablation2_balanced_mse"].cpu().state_dict(),
                "ablation3_state_dict": trained["ablation3_single_modality"].cpu().state_dict(),
                "config": {
                    "ablation3_hidden_dim": 128,
                    "basis_k": 48,
                    "hidden_dim": 192,
                    "lora_rank": 16,
                    "z_dim": BEHAVIORAL_Z_DIM,
                },
                "loss_trace": trained["loss_trace"],
                "unified_state_dict": unified_dec.cpu().state_dict(),
                "z_sel_05": {k: v for k, v in z_sel_05.items() if k != "selected_z_star_tensor"},
                "z_sel_15": {k: v for k, v in z_sel_15.items() if k != "selected_z_star_tensor"},
                "z_star_05": z_star_05.cpu(),
                "z_star_15": z_star_15.cpu(),
            },
            unified_ckpt_path,
        )

        # Materialize & export standalone BF16 model.safetensors + config.json + tokenizer (0 PEFT, 0 HF push!)
        unified_cpu = unified_dec.cpu()
        staged_exports: dict[str, Any] = {}

        facs_05 = unified_cpu.decode_subject(
            z_star_05.cpu(), q05_b["descriptors"], q05_b["frames_regime_a"]
        )
        staged_exports["qwen2p5_0p5b_regime_a_bf16"] = export_standalone_merged_hf_pretrained(
            q05_orig,
            facs_05,
            q05_b["descriptors"],
            ckpt_dir / "qwen2p5_0p5b_hyper_tangent_bf16",
            tokenizer=q05_tok,
            export_dtype=torch.bfloat16,
        )
        torch.save(
            {k: (v[0].to(torch.float16), v[1].to(torch.float16)) for k, v in facs_05.items()},
            ckpt_dir / "qwen2p5_0p5b_int8_qlora_factors.pt",
        )
        del q05_orig

        facs_15 = unified_cpu.decode_subject(
            z_star_15.cpu(), q15_b["descriptors"], q15_b["frames_regime_a"]
        )
        staged_exports["qwen2p5_1p5b_regime_a_bf16"] = export_standalone_merged_hf_pretrained(
            q15_orig,
            facs_15,
            q15_b["descriptors"],
            ckpt_dir / "qwen2p5_1p5b_hyper_tangent_bf16",
            tokenizer=q15_tok,
            export_dtype=torch.bfloat16,
        )
        torch.save(
            {k: (v[0].to(torch.float16), v[1].to(torch.float16)) for k, v in facs_15.items()},
            ckpt_dir / "qwen2p5_1p5b_int8_qlora_factors.pt",
        )
        del q15_orig
        gc.collect()

        # Regime B standalone BF16 exports on unseen target architectures (0 target specialists!)
        q3_06_orig, q3_06_tok = _load_hf_stage1_subject_and_tokenizer(
            "Qwen/Qwen3-0.6B", s1_by_repo["Qwen/Qwen3-0.6B"]["sha"], "causal_llm", hf_token, device="cpu"
        )
        facs_q3_06 = unified_cpu.decode_subject(
            z_star_05.cpu(),
            sh1["q3_06_regime_b_bundle"]["descriptors"],
            sh1["q3_06_regime_b_bundle"]["frames_regime_b"],
        )
        staged_exports["qwen3_0p6b_regime_b_bf16"] = export_standalone_merged_hf_pretrained(
            q3_06_orig,
            facs_q3_06,
            sh1["q3_06_regime_b_bundle"]["descriptors"],
            ckpt_dir / "qwen3_0p6b_zero_shot_hyper_tangent_bf16",
            tokenizer=q3_06_tok,
            export_dtype=torch.bfloat16,
        )
        del q3_06_orig
        gc.collect()

        for rb_repo, out_slug in (
            ("Qwen/Qwen3-1.7B", "qwen3_1p7b_zero_shot_hyper_tangent_bf16"),
            ("meta-llama/Llama-3.2-1B-Instruct", "llama3p2_1b_zero_shot_hyper_tangent_bf16"),
        ):
            if rb_repo not in sh2["regime_b_1b_17b_frames"]:
                continue
            rb_orig, rb_tok = _load_hf_stage1_subject_and_tokenizer(
                rb_repo, s1_by_repo[rb_repo]["sha"], "causal_llm", hf_token, device="cpu"
            )
            rb_info = sh2["regime_b_1b_17b_frames"][rb_repo]
            rb_facs = unified_cpu.decode_subject(
                z_star_15.cpu(), rb_info["descriptors"], rb_info["frames_regime_b"]
            )
            staged_exports[out_slug] = export_standalone_merged_hf_pretrained(
                rb_orig,
                rb_facs,
                rb_info["descriptors"],
                ckpt_dir / out_slug,
                tokenizer=rb_tok,
                export_dtype=torch.bfloat16,
            )
            del rb_orig
            gc.collect()

        flagship1_stage1b_volume.commit()
        return {
            "d_eval_items_accessed": 0,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "shard_id": shard_id,
            "shard_role": shard_role,
            "staged_exports": staged_exports,
            "unified_checkpoint": str(unified_ckpt_path),
        }

    # ------------------------------------------------------------------
    # WAVE 3 · SHARD 4: Standalone BF16 reload (0 PEFT) + Vision & 0.5B/0.6B evaluation
    # ------------------------------------------------------------------
    if shard_id == 4:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        splits = _prepare_and_firewall_stage1b_four_role_splits(hf_token, stage_dir)
        s1_by_repo = {str(m["repo_id"]): m for m in manifest_doc["stage1_active_models"]}
        sh1 = torch.load(stage_dir / "shard1_sub1b_vis.pt", map_location="cpu", weights_only=False)
        ckpt_doc = torch.load(
            ckpt_dir / "unified_hyper_tangent_v1.pt", map_location="cpu", weights_only=False
        )

        def _rebuild_decoders() -> tuple[Any, Any, Any, Any]:
            c = ckpt_doc["config"]
            p_d = HyperTangentUnifiedDecoder(
                z_dim=c["z_dim"], basis_k=c["basis_k"], lora_rank=c["lora_rank"], hidden_dim=c["hidden_dim"]
            )
            p_d.load_state_dict(ckpt_doc["unified_state_dict"])
            a1 = RawFactorMSEHyperDecoder(
                z_dim=c["z_dim"], basis_k=c["basis_k"], lora_rank=c["lora_rank"], hidden_dim=c["hidden_dim"]
            )
            a1.load_state_dict(ckpt_doc["ablation1_state_dict"])
            a2 = BalancedSVDMSEHyperDecoder(
                z_dim=c["z_dim"], basis_k=c["basis_k"], lora_rank=c["lora_rank"], hidden_dim=c["hidden_dim"]
            )
            a2.load_state_dict(ckpt_doc["ablation2_state_dict"])
            a3 = SingleModalityHyperDecoderBank(
                z_dim=c["z_dim"], basis_k=c["basis_k"], lora_rank=c["lora_rank"], hidden_dim=c["ablation3_hidden_dim"]
            )
            a3.load_state_dict(ckpt_doc["ablation3_state_dict"])
            return p_d.eval(), a1.eval(), a2.eval(), a3.eval()

        p_dec, ab1_dec, ab2_dec, ab3_dec = _rebuild_decoders()

        # 1. Vision 3-Domain + 15-Corruption Evaluation (Joint Hyper-TANGENT vs Ablation 3 + Merging)
        vit0, _ = _load_hf_stage1_subject_and_tokenizer(
            "google/vit-base-patch16-224", s1_by_repo["google/vit-base-patch16-224"]["sha"], "vision", hf_token, device="cpu"
        )
        vb = sh1["vision_bundle"]
        vz = vb["z_centered"].to(torch.float32)
        v_descs, v_frames, v_tgts = vb["descriptors"], vb["frames"], vb["balanced_targets"]

        # Fit fixed domain ridge heads strictly on firewalled D_kl_vision train features of vit0
        vit0_cu = vit0.to("cuda")
        dom_heads: dict[str, Any] = {}
        for dom_k in ("v1_fine", "v2_aerial", "v3_robust"):
            trx = torch.nn.functional.interpolate(
                splits["d_kl_vision"][dom_k]["train_x"].to("cuda"), size=(224, 224), mode="bilinear", align_corners=False
            )
            try_y = splits["d_kl_vision"][dom_k]["train_y"]
            with torch.no_grad():
                ftr = vit0_cu(trx).logits.detach().cpu().to(torch.float64)
            n_c = int(max(int(try_y.max().item()), int(splits["d_eval_vision"][dom_k][1].max().item())) + 1)
            y_oh = torch.nn.functional.one_hot(try_y.clamp(0, n_c - 1), num_classes=n_c).to(torch.float64)
            dom_heads[dom_k] = solve_dual_gram_ridge_head(ftr, y_oh, base_feature_ridge=1.0, bias_ridge=1.0)
        vit0 = vit0.cpu()

        class _HeadWrappedViT(torch.nn.Module):
            def __init__(self, trunk: Any, head_sol: Any) -> None:
                super().__init__()
                self.trunk = trunk
                self.w = head_sol.delta_weight.to(torch.float32).to("cuda")
                self.b = head_sol.delta_bias.to(torch.float32).to("cuda")

            def forward(self, imgs: torch.Tensor) -> torch.Tensor:
                x_rs = torch.nn.functional.interpolate(
                    imgs.to("cuda"), size=(224, 224), mode="bilinear", align_corners=False
                )
                lg = self.trunk(x_rs).logits.to(torch.float32)
                return lg @ self.w.T + self.b.unsqueeze(0)

        def _eval_vis_variant(v_mod_cpu: Any, label_s: str) -> dict[str, Any]:
            v_cu = v_mod_cpu.to("cuda").eval()
            v1_x, v1_y = splits["d_eval_vision"]["v1_fine"]
            v2_x, v2_y = splits["d_eval_vision"]["v2_aerial"]
            v3_x, v3_y = splits["d_eval_vision"]["v3_robust"]
            with torch.no_grad():
                p1 = _HeadWrappedViT(v_cu, dom_heads["v1_fine"])(v1_x).argmax(dim=-1).cpu()
                a1 = float((p1 == v1_y).to(torch.float64).mean().item())
                p2 = _HeadWrappedViT(v_cu, dom_heads["v2_aerial"])(v2_x).argmax(dim=-1).cpu()
                a2 = float((p2 == v2_y).to(torch.float64).mean().item())
            res_3 = evaluate_vision_three_domains(
                _HeadWrappedViT(v_cu, dom_heads["v3_robust"]),
                fine_grained_batch=(v3_x[:8], v3_y[:8]),
                aerial_batch=(v3_x[:8], v3_y[:8]),
                robust_clean_batch=(v3_x, v3_y),
            )
            a3_clean = float(res_3["domain_v3_clean_acc"])
            a3_15c = float(res_3["domain_v3_mean_15_corruption_acc"])
            comp_v = (a1 + a2 + 0.5 * (a3_clean + a3_15c)) / 3.0
            del v_cu
            torch.cuda.empty_cache()
            return {
                "backbone": "google/vit-base-patch16-224",
                "composite_3domain_vision_score": round(comp_v, 6),
                "domain_v1_fine_grained_acc": round(a1, 6),
                "domain_v2_aerial_texture_acc": round(a2, 6),
                "domain_v3_clean_acc": round(a3_clean, 6),
                "domain_v3_mean_15_corruption_acc": round(a3_15c, 6),
                "method_label": label_s,
            }

        v_ab1_f = {
            d.module_name: (*ab1_dec.decode_layer(vz, d, v_frames[d.module_name]), torch.zeros(16))
            for d in v_descs
        }
        v_ta_f = {
            d.module_name: canonical_balanced_lora_factors(
                merge_task_arithmetic([v_tgts[d.module_name]["delta_2d"]]), rank=16
            )
            for d in v_descs
        }
        v_ties_f = {
            d.module_name: canonical_balanced_lora_factors(
                merge_ties([v_tgts[d.module_name]["delta_2d"]], density=0.5), rank=16
            )
            for d in v_descs
        }
        vision_rows = [
            _eval_vis_variant(vit0, "Origin z=0 (Unedited)"),
            _eval_vis_variant(
                materialize_merged_full_weight_subject(vit0, p_dec.decode_subject(vz, v_descs, v_frames), v_descs),
                "Hyper-TANGENT Joint Multi-Modal",
            ),
            _eval_vis_variant(
                materialize_merged_full_weight_subject(vit0, ab3_dec.decode_subject(vz, v_descs, v_frames), v_descs),
                "Ablation 3 (Single-Modality Control)",
            ),
            _eval_vis_variant(
                materialize_merged_full_weight_subject(vit0, v_ab1_f, v_descs),
                "Ablation 1 (Raw-Factor MSE)",
            ),
            _eval_vis_variant(
                materialize_merged_full_weight_subject(vit0, ab2_dec.decode_subject(vz, v_descs, v_frames), v_descs),
                "Ablation 2 (M2 Balanced-SVD MSE Only)",
            ),
            _eval_vis_variant(
                materialize_merged_full_weight_subject(vit0, v_ta_f, v_descs),
                "Task Arithmetic",
            ),
            _eval_vis_variant(
                materialize_merged_full_weight_subject(vit0, v_ties_f, v_descs),
                "TIES-Merging",
            ),
        ]
        del vit0

        # 2. Reload standalone BF16 0.5B & 0.6B safetensors directly via AutoModelForCausalLM (0 PEFT!)
        if "peft" in sys.modules:
            raise RuntimeError("Forbidden peft import present during standalone BF16 reload!")
        q05_bf16_dir = str(ckpt_dir / "qwen2p5_0p5b_hyper_tangent_bf16")
        q05_rel = AutoModelForCausalLM.from_pretrained(
            q05_bf16_dir, dtype=torch.bfloat16, trust_remote_code=False
        ).to("cuda")
        q05_tok = AutoTokenizer.from_pretrained(q05_bf16_dir, trust_remote_code=False)
        q05_tok.padding_side = "left"
        ev_05_ht = _evaluate_llm_on_640_aa_mirror(q05_rel, q05_tok, splits["d_eval_llm_640"], batch_size=24)
        del q05_rel
        torch.cuda.empty_cache()

        # INT8 variants & Ablations 1-3 + Merging on Qwen2.5-0.5B-Instruct
        q05_orig, _ = _load_hf_stage1_subject_and_tokenizer(
            "Qwen/Qwen2.5-0.5B-Instruct", s1_by_repo["Qwen/Qwen2.5-0.5B-Instruct"]["sha"], "causal_llm", hf_token, device="cpu"
        )
        q05_b = sh1["q05_bundle"]
        z05 = ckpt_doc["z_star_05"].to(torch.float32)
        q05_descs, q05_fr = q05_b["descriptors"], q05_b["frames_regime_a"]
        q05_prec = deploy_subject_precision_variants(
            q05_orig.to(torch.float32), p_dec.decode_subject(z05, q05_descs, q05_fr), q05_descs
        )
        ev_05_qlora = _evaluate_llm_on_640_aa_mirror(
            q05_prec["int8_unmerged_qlora"].to("cuda"), q05_tok, splits["d_eval_llm_640"], batch_size=24
        )
        ev_05_fixed = _evaluate_llm_on_640_aa_mirror(
            q05_prec["int8_fixed_scale_merged"].to(torch.bfloat16).to("cuda"), q05_tok, splits["d_eval_llm_640"], batch_size=24
        )
        del q05_prec
        torch.cuda.empty_cache()

        ab1_05_f = {
            d.module_name: (*ab1_dec.decode_layer(z05, d, q05_fr[d.module_name]), torch.zeros(16))
            for d in q05_descs
        }
        ev_05_ab1 = _evaluate_llm_on_640_aa_mirror(
            materialize_merged_full_weight_subject(q05_orig, ab1_05_f, q05_descs, export_dtype=torch.bfloat16).to("cuda"),
            q05_tok,
            splits["d_eval_llm_640"],
            batch_size=24,
        )
        ev_05_ab2 = _evaluate_llm_on_640_aa_mirror(
            materialize_merged_full_weight_subject(
                q05_orig, ab2_dec.decode_subject(z05, q05_descs, q05_fr), q05_descs, export_dtype=torch.bfloat16
            ).to("cuda"),
            q05_tok,
            splits["d_eval_llm_640"],
            batch_size=24,
        )
        ev_05_ab3 = _evaluate_llm_on_640_aa_mirror(
            materialize_merged_full_weight_subject(
                q05_orig, ab3_dec.decode_subject(z05, q05_descs, q05_fr), q05_descs, export_dtype=torch.bfloat16
            ).to("cuda"),
            q05_tok,
            splits["d_eval_llm_640"],
            batch_size=24,
        )
        del q05_orig
        torch.cuda.empty_cache()

        # Regime B standalone BF16 reload on Qwen3-0.6B (0 Qwen3 specialists!)
        q3_06_dir = str(ckpt_dir / "qwen3_0p6b_zero_shot_hyper_tangent_bf16")
        q3_06_rel = AutoModelForCausalLM.from_pretrained(
            q3_06_dir, dtype=torch.bfloat16, trust_remote_code=False
        ).to("cuda")
        q3_06_tok = AutoTokenizer.from_pretrained(q3_06_dir, trust_remote_code=False)
        q3_06_tok.padding_side = "left"
        ev_q3_06_ht = _evaluate_llm_on_640_aa_mirror(
            q3_06_rel, q3_06_tok, splits["d_eval_llm_640"], batch_size=24
        )
        del q3_06_rel
        torch.cuda.empty_cache()

        def _mk_rega_row(lbl: str, ev_d: dict[str, Any]) -> dict[str, Any]:
            ps = ev_d["pillar_scores"]
            return {
                "aa_mirror_composite": ev_d["aa_mirror_composite_index"],
                "backbone_origin": "Qwen/Qwen2.5-0.5B-Instruct",
                "ci_95_high": ev_d["bootstrap_95ci"][1],
                "ci_95_low": ev_d["bootstrap_95ci"][0],
                "coding": ps["coding"],
                "general_knowledge": ps["general_knowledge"],
                "knowledge_work_if": ps["knowledge_work_if"],
                "method_label": lbl,
                "regime": REGIME_A_WITHIN_BACKBONE_LABEL,
                "science_math": ps["science_math"],
            }

        sub1b_rega_rows = [
            _mk_rega_row("Origin z=0 (Unedited)", sh1["sub1b_anchor_evals"]["Qwen/Qwen2.5-0.5B-Instruct"]),
            _mk_rega_row("Coder Specialist (0.5B)", sh1["sub1b_anchor_evals"]["Qwen/Qwen2.5-Coder-0.5B-Instruct"]),
            _mk_rega_row("Hyper-TANGENT BF16 Standalone", ev_05_ht),
            _mk_rega_row("Hyper-TANGENT INT8 Unmerged QLoRA", ev_05_qlora),
            _mk_rega_row("Hyper-TANGENT INT8 Fixed-Scale Merged", ev_05_fixed),
            _mk_rega_row("Ablation 1 (Raw-Factor MSE)", ev_05_ab1),
            _mk_rega_row("Ablation 2 (M2 Balanced-SVD MSE Only)", ev_05_ab2),
            _mk_rega_row("Ablation 3 (Single-Modality Decoder)", ev_05_ab3),
        ]

        q3_06_orig_ev = sh1["sub1b_anchor_evals"]["Qwen/Qwen3-0.6B"]
        sub1b_regb_rows = [
            {
                "aa_mirror_composite": q3_06_orig_ev["aa_mirror_composite_index"],
                "coding": q3_06_orig_ev["pillar_scores"]["coding"],
                "general_knowledge": q3_06_orig_ev["pillar_scores"]["general_knowledge"],
                "knowledge_work_if": q3_06_orig_ev["pillar_scores"]["knowledge_work_if"],
                "merge_applicability": evaluate_cross_arch_merge_applicability(
                    ["qwen2_causal"], "qwen3_qknorm_causal", 0
                ),
                "method_label": "Origin z=0 (Unedited)",
                "regime": REGIME_B_ZERO_SHOT_UNSEEN_ARCH_LABEL,
                "science_math": q3_06_orig_ev["pillar_scores"]["science_math"],
                "target_backbone": "Qwen/Qwen3-0.6B",
            },
            {
                "aa_mirror_composite": ev_q3_06_ht["aa_mirror_composite_index"],
                "coding": ev_q3_06_ht["pillar_scores"]["coding"],
                "general_knowledge": ev_q3_06_ht["pillar_scores"]["general_knowledge"],
                "knowledge_work_if": ev_q3_06_ht["pillar_scores"]["knowledge_work_if"],
                "merge_applicability": "ZERO_SHOT_BEHAVIORAL_JACOBIAN_FRAME",
                "method_label": "Hyper-TANGENT BF16 Standalone Zero-Shot",
                "regime": REGIME_B_ZERO_SHOT_UNSEEN_ARCH_LABEL,
                "science_math": ev_q3_06_ht["pillar_scores"]["science_math"],
                "target_backbone": "Qwen/Qwen3-0.6B",
            },
        ]

        out_json = stage_dir / "shard4_eval.json"
        out_doc = {
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "peft_imported_during_standalone_reload": False,
            "shard_id": shard_id,
            "shard_role": shard_role,
            "sub1b_regime_a_rows": sub1b_rega_rows,
            "sub1b_regime_b_rows": sub1b_regb_rows,
            "vision_eval_rows": vision_rows,
        }
        out_json.write_text(json.dumps(out_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        flagship1_stage1b_volume.commit()
        return out_doc

    # ------------------------------------------------------------------
    # WAVE 3 · SHARD 5: Standalone BF16 1.5B/1.7B/1B reload + LOFO + muat_hf_atlas.json
    # ------------------------------------------------------------------
    if shard_id == 5:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        splits = _prepare_and_firewall_stage1b_four_role_splits(hf_token, stage_dir)
        s1_by_repo = {str(m["repo_id"]): m for m in manifest_doc["stage1_active_models"]}
        sh0 = torch.load(stage_dir / "shard0_atlas.pt", map_location="cpu", weights_only=False)
        sh1 = torch.load(stage_dir / "shard1_sub1b_vis.pt", map_location="cpu", weights_only=False)
        sh2 = torch.load(stage_dir / "shard2_1b_1_7b.pt", map_location="cpu", weights_only=False)
        ckpt_doc = torch.load(
            ckpt_dir / "unified_hyper_tangent_v1.pt", map_location="cpu", weights_only=False
        )

        c = ckpt_doc["config"]
        p_dec = HyperTangentUnifiedDecoder(
            z_dim=c["z_dim"], basis_k=c["basis_k"], lora_rank=c["lora_rank"], hidden_dim=c["hidden_dim"]
        )
        p_dec.load_state_dict(ckpt_doc["unified_state_dict"])
        ab1_dec = RawFactorMSEHyperDecoder(
            z_dim=c["z_dim"], basis_k=c["basis_k"], lora_rank=c["lora_rank"], hidden_dim=c["hidden_dim"]
        )
        ab1_dec.load_state_dict(ckpt_doc["ablation1_state_dict"])
        ab2_dec = BalancedSVDMSEHyperDecoder(
            z_dim=c["z_dim"], basis_k=c["basis_k"], lora_rank=c["lora_rank"], hidden_dim=c["hidden_dim"]
        )
        ab2_dec.load_state_dict(ckpt_doc["ablation2_state_dict"])
        ab3_dec = SingleModalityHyperDecoderBank(
            z_dim=c["z_dim"], basis_k=c["basis_k"], lora_rank=c["lora_rank"], hidden_dim=c["ablation3_hidden_dim"]
        )
        ab3_dec.load_state_dict(ckpt_doc["ablation3_state_dict"])
        p_dec.eval()
        ab1_dec.eval()
        ab2_dec.eval()
        ab3_dec.eval()

        # 1. Reload standalone BF16 Qwen2.5-1.5B Hyper-TANGENT directly via AutoModelForCausalLM (0 PEFT!)
        if "peft" in sys.modules:
            raise RuntimeError("Forbidden peft import present during standalone BF16 reload!")
        q15_dir = str(ckpt_dir / "qwen2p5_1p5b_hyper_tangent_bf16")
        q15_rel = AutoModelForCausalLM.from_pretrained(
            q15_dir, dtype=torch.bfloat16, trust_remote_code=False
        ).to("cuda")
        q15_tok = AutoTokenizer.from_pretrained(q15_dir, trust_remote_code=False)
        q15_tok.padding_side = "left"
        ev_15_ht = _evaluate_llm_on_640_aa_mirror(q15_rel, q15_tok, splits["d_eval_llm_640"], batch_size=16)
        del q15_rel
        torch.cuda.empty_cache()

        q15_orig, _ = _load_hf_stage1_subject_and_tokenizer(
            "Qwen/Qwen2.5-1.5B-Instruct", s1_by_repo["Qwen/Qwen2.5-1.5B-Instruct"]["sha"], "causal_llm", hf_token, device="cpu"
        )
        q15_b = sh2["q15_bundle"]
        z15 = ckpt_doc["z_star_15"].to(torch.float32)
        q15_descs, q15_fr = q15_b["descriptors"], q15_b["frames_regime_a"]
        q15_tgts = q15_b["targets_by_specialist"]

        q15_prec = deploy_subject_precision_variants(
            q15_orig.to(torch.float32), p_dec.decode_subject(z15, q15_descs, q15_fr), q15_descs
        )
        ev_15_qlora = _evaluate_llm_on_640_aa_mirror(
            q15_prec["int8_unmerged_qlora"].to("cuda"), q15_tok, splits["d_eval_llm_640"], batch_size=16
        )
        ev_15_fixed = _evaluate_llm_on_640_aa_mirror(
            q15_prec["int8_fixed_scale_merged"].to(torch.bfloat16).to("cuda"), q15_tok, splits["d_eval_llm_640"], batch_size=16
        )
        del q15_prec
        torch.cuda.empty_cache()

        # Ablations 1-3 & Merging Baselines (Task Arithmetic, TIES, DARE-TIES, Naive Factor Avg) on exact same trunk!
        ab1_15_f = {
            d.module_name: (*ab1_dec.decode_layer(z15, d, q15_fr[d.module_name]), torch.zeros(16))
            for d in q15_descs
        }
        ta_15_f: dict[str, Any] = {}
        ties_15_f: dict[str, Any] = {}
        dare_15_f: dict[str, Any] = {}
        naive_15_f: dict[str, Any] = {}
        sp_keys = sorted(q15_tgts.keys())
        for d in q15_descs:
            mn = d.module_name
            tvs = [q15_tgts[sk][mn]["delta_2d"] for sk in sp_keys]
            fps = [(q15_tgts[sk][mn]["b_bal"], q15_tgts[sk][mn]["a_bal"]) for sk in sp_keys]
            ta_15_f[mn] = canonical_balanced_lora_factors(merge_task_arithmetic(tvs), rank=16)
            ties_15_f[mn] = canonical_balanced_lora_factors(merge_ties(tvs, density=0.5), rank=16)
            dare_15_f[mn] = canonical_balanced_lora_factors(merge_dare_ties(tvs, drop_rate=0.3, density=0.5), rank=16)
            naive_15_f[mn] = canonical_balanced_lora_factors(merge_naive_lora_factors(fps), rank=16)

        variant_specs_15 = [
            ("Ablation 1 (Raw-Factor MSE)", ab1_15_f),
            ("Ablation 2 (M2 Balanced-SVD MSE Only)", ab2_dec.decode_subject(z15, q15_descs, q15_fr)),
            ("Ablation 3 (Single-Modality Decoder)", ab3_dec.decode_subject(z15, q15_descs, q15_fr)),
            ("Task Arithmetic", ta_15_f),
            ("TIES-Merging", ties_15_f),
            ("DARE-TIES", dare_15_f),
            ("Naive Factor Averaging", naive_15_f),
        ]
        extra_15_evals: dict[str, Any] = {}
        for v_lbl, v_facs in variant_specs_15:
            m_var = materialize_merged_full_weight_subject(
                q15_orig, v_facs, q15_descs, export_dtype=torch.bfloat16
            ).to("cuda")
            extra_15_evals[v_lbl] = _evaluate_llm_on_640_aa_mirror(
                m_var, q15_tok, splits["d_eval_llm_640"], batch_size=16
            )
            del m_var
            torch.cuda.empty_cache()
        del q15_orig
        gc.collect()

        def _mk_15_row(lbl: str, ev_d: dict[str, Any]) -> dict[str, Any]:
            ps = ev_d["pillar_scores"]
            return {
                "aa_mirror_composite": ev_d["aa_mirror_composite_index"],
                "backbone_origin": "Qwen/Qwen2.5-1.5B-Instruct",
                "ci_95_high": ev_d["bootstrap_95ci"][1],
                "ci_95_low": ev_d["bootstrap_95ci"][0],
                "coding": ps["coding"],
                "general_knowledge": ps["general_knowledge"],
                "knowledge_work_if": ps["knowledge_work_if"],
                "method_label": lbl,
                "regime": REGIME_A_WITHIN_BACKBONE_LABEL,
                "science_math": ps["science_math"],
            }

        anc_1b = sh2["anchor_1b_evals"]
        rega_15_rows = [
            _mk_15_row("Origin z=0 (Unedited)", anc_1b["Qwen/Qwen2.5-1.5B-Instruct"]),
            _mk_15_row("Coder Specialist (1.5B)", anc_1b["Qwen/Qwen2.5-Coder-1.5B-Instruct"]),
            _mk_15_row("Math Specialist (1.5B)", anc_1b["Qwen/Qwen2.5-Math-1.5B-Instruct"]),
            _mk_15_row("DeepSeek-R1-Distill Specialist (1.5B)", anc_1b["deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"]),
            _mk_15_row("Hyper-TANGENT BF16 Standalone", ev_15_ht),
            _mk_15_row("Hyper-TANGENT INT8 Unmerged QLoRA", ev_15_qlora),
            _mk_15_row("Hyper-TANGENT INT8 Fixed-Scale Merged", ev_15_fixed),
            *[_mk_15_row(v_lbl, extra_15_evals[v_lbl]) for v_lbl, _ in variant_specs_15],
        ]

        # 2. Regime B zero-shot unseen-backbone reload & evaluation (Qwen3-1.7B & Llama-3.2-1B-Instruct)
        regb_rows: list[dict[str, Any]] = []
        for rb_repo, slug, rb_arch in (
            ("Qwen/Qwen3-1.7B", "qwen3_1p7b_zero_shot_hyper_tangent_bf16", "qwen3_qknorm_causal"),
            ("meta-llama/Llama-3.2-1B-Instruct", "llama3p2_1b_zero_shot_hyper_tangent_bf16", "llama_smollm_falcon_olmo_pythia"),
        ):
            rb_path = ckpt_dir / slug
            if not rb_path.exists() or rb_repo not in anc_1b:
                continue
            rb_rel = AutoModelForCausalLM.from_pretrained(
                str(rb_path), dtype=torch.bfloat16, trust_remote_code=False
            ).to("cuda")
            rb_tok = AutoTokenizer.from_pretrained(str(rb_path), trust_remote_code=False)
            rb_tok.padding_side = "left"
            ev_rb_ht = _evaluate_llm_on_640_aa_mirror(rb_rel, rb_tok, splits["d_eval_llm_640"], batch_size=16)
            del rb_rel
            torch.cuda.empty_cache()

            ev_rb_base = anc_1b[rb_repo]
            regb_rows.extend(
                [
                    {
                        "aa_mirror_composite": ev_rb_base["aa_mirror_composite_index"],
                        "coding": ev_rb_base["pillar_scores"]["coding"],
                        "general_knowledge": ev_rb_base["pillar_scores"]["general_knowledge"],
                        "knowledge_work_if": ev_rb_base["pillar_scores"]["knowledge_work_if"],
                        "merge_applicability": evaluate_cross_arch_merge_applicability(
                            ["qwen2_causal"], rb_arch, 0
                        ),
                        "method_label": "Origin z=0 (Unedited)",
                        "regime": REGIME_B_ZERO_SHOT_UNSEEN_ARCH_LABEL,
                        "science_math": ev_rb_base["pillar_scores"]["science_math"],
                        "target_backbone": rb_repo,
                    },
                    {
                        "aa_mirror_composite": ev_rb_ht["aa_mirror_composite_index"],
                        "coding": ev_rb_ht["pillar_scores"]["coding"],
                        "general_knowledge": ev_rb_ht["pillar_scores"]["general_knowledge"],
                        "knowledge_work_if": ev_rb_ht["pillar_scores"]["knowledge_work_if"],
                        "merge_applicability": "ZERO_SHOT_BEHAVIORAL_JACOBIAN_FRAME",
                        "method_label": "Hyper-TANGENT BF16 Standalone Zero-Shot",
                        "regime": REGIME_B_ZERO_SHOT_UNSEEN_ARCH_LABEL,
                        "science_math": ev_rb_ht["pillar_scores"]["science_math"],
                        "target_backbone": rb_repo,
                    },
                ]
            )

        # 3. Leave-One-Family-Out (LOFO) 4-Pillar Linear Ridge across all measured Tier-2 LLM anchors
        all_anchor_evals = {**sh1["sub1b_anchor_evals"], **anc_1b}
        atlas_by_node = {str(r["node_id"]): dict(r) for r in sh0["atlas_records"]}
        lofo_records: list[dict[str, Any]] = []
        for a_repo, ev_a in sorted(all_anchor_evals.items()):
            if a_repo not in atlas_by_node:
                continue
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
            lofo_records, ridge=1e-2, n_bootstrap=1000
        )

        # Project predicted 4-pillar scores onto all Stage-1 nodes + append 45 Stage-2 metadata slots
        w_proj = torch.tensor(lofo_res["full_atlas_projection_weights"], dtype=torch.float64)
        b_proj = torch.tensor(lofo_res["full_atlas_projection_bias"], dtype=torch.float64)
        t_names = lofo_res["target_names"]
        final_nodes: list[dict[str, Any]] = []
        for n_rec in atlas_by_node.values():
            zv = torch.tensor(n_rec["z"], dtype=torch.float64)
            pred_v = (zv @ w_proj.T + b_proj).tolist()
            n_rec["aa_mirror_z_predicted"] = {
                t_names[i]: round(float(pred_v[i]), 6) for i in range(len(t_names))
            }
            if n_rec["repo_id"] in sh1["vision_anchor_results"]:
                n_rec["vision_scores"] = sh1["vision_anchor_results"][n_rec["repo_id"]]
            final_nodes.append(n_rec)

        # Append the 45 Stage-2 metadata-only frontier schema slots (30 models + 15 LoRAs)
        for s2m in manifest_doc["stage2_metadata_only_models"]:
            final_nodes.append(
                {
                    "family": str(s2m["family_group"]),
                    "is_full_weight_subject": True,
                    "modality": str(s2m["modality"]),
                    "node_id": f"stage2:{s2m['repo_id']}",
                    "precision": "BF16",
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
            final_nodes.append(
                {
                    "family": "stage2_peft_lora",
                    "is_full_weight_subject": False,
                    "modality": str(s2l.get("base_modality", "causal_llm")),
                    "node_id": f"stage2_lora:{s2l['adapter_repo_id']}",
                    "precision": "BF16_MERGED_LORA",
                    "repo_id": str(s2l["adapter_repo_id"]),
                    "sha": str(s2l["sha"]),
                    "specialty": f"stage2_lora_of:{s2l['base_repo_id']}",
                    "stage2_evidence_gated_only": True,
                    "stage_tier": "stage2_evidence_gated_metadata_only",
                    "unique_params": int(s2l["exact_unique_storage_params"]),
                    "z": None,
                }
            )

        primary_cap_geom = sh0["capability_geometries"].get(
            "Qwen/Qwen2.5-1.5B",
            next(iter(sh0["capability_geometries"].values()), None),
        )
        atlas_out_path = art_dir / ATLAS_CANONICAL_FILENAME
        atlas_doc = export_muat_behavioral_atlas_json(
            final_nodes,
            capability_geometry={
                "all_shift_trees": sh0["capability_geometries"],
                "primary_qwen2p5_1p5b_tree": primary_cap_geom,
            },
            continuous_spectrum_and_qr_diagnostics=sh0[
                "continuous_spectrum_and_qr_diagnostics"
            ],
            held_out_family_validation=lofo_res,
            output_path=atlas_out_path,
        )

        out_doc = {
            "atlas_summary": {
                "num_nodes": atlas_doc["num_nodes"],
                "num_stage1_measured_nodes": atlas_doc["num_stage1_measured_nodes"],
                "num_stage2_metadata_slots": atlas_doc["num_stage2_metadata_slots"],
            },
            "capability_geometries": sh0["capability_geometries"],
            "continuous_spectrum_and_qr_diagnostics": sh0[
                "continuous_spectrum_and_qr_diagnostics"
            ],
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "firewall_audit": splits["firewall_audit"],
            "lofo_validation": lofo_res,
            "peft_imported_during_standalone_reload": False,
            "rega_15_rows": rega_15_rows,
            "regb_1b_17b_rows": regb_rows,
            "shard_id": shard_id,
            "shard_role": shard_role,
            "z_sel_05": ckpt_doc["z_sel_05"],
            "z_sel_15": ckpt_doc["z_sel_15"],
        }
        (stage_dir / "shard5_eval.json").write_text(
            json.dumps(out_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        # Include serialized atlas_doc in return payload for local repo writeback
        out_doc["atlas_doc"] = atlas_doc
        flagship1_stage1b_volume.commit()
        return out_doc

    raise ValueError(f"Unknown Stage-1B shard_id: {shard_id}")


@app.local_entrypoint()
def main(
    mode: str = "phase1a-preflight",
    confirm_astra_flagship1_stage1b_approved: bool = False,
) -> None:
    """Execute Flagship 1 Phase 1A CPU census/preflight or Astra-gated Stage-1B 6xL4 run."""
    import sys

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    from model_zoo.muat_lib.harness.billing_guard import (
        BatchReservationSpec,
        ProjectBillingGuard,
        resolve_shared_billing_registry_path,
    )

    ast_meta = verify_flagship1_driver_ast_and_phase1b_gate()
    reg_path = resolve_shared_billing_registry_path(REPO_ROOT)
    # Hard safety guard: never write directly to canonical shared_project_billing_registry.json
    # from this isolated worktree!
    if "shared_project_billing_registry.json" in str(reg_path):
        raise RuntimeError(
            "Single-writer ledger isolation guard: set "
            "MUAT_AUTHORITATIVE_BILLING_REGISTRY=/tmp/flagship1_v1_2_billing.json!"
        )

    guard = ProjectBillingGuard(reg_path)
    active_aid = str(getattr(app, "app_id", "") or "")
    m6_dir = REPO_ROOT / "milestones" / "06_empirical_and_open_llms"

    if mode == "phase1a-census":
        raise RuntimeError(
            "Frozen Phase-1A census is locked at SHA-256 "
            f"{PINNED_HISTORICAL_CENSUS_SHA256}; run --mode phase1a-preflight instead."
        )

    if mode == "phase1a-preflight":
        spec = BatchReservationSpec(
            study_id=FLAGSHIP1_STUDY_ID,
            stage="flagship1_phase1a_v1_2_cpu_preflight",
            decorated_timeout_sec=FLAGSHIP1_PHASE1A_CPU_TIMEOUT_SEC,
            n_workers=1,
            rate_usd_per_hr=FLAGSHIP1_CPU_RATE_USD_PER_HR,
        )
        eid = guard.reserve_batch(
            spec,
            study_subcap_usd=FLAGSHIP1_STUDY_SUBCAP_USD,
            actual_worker_timeout_sec=int(
                ast_meta["timeouts"]["run_flagship1_phase1a_preflight_remote"]
            ),
            app_id=active_aid,
        )
        try:
            res = json.loads(run_flagship1_phase1a_preflight_remote.remote())
            fin_aid = str(getattr(app, "app_id", "") or active_aid)
            fin_entry = guard.finalize_batch(
                eid,
                succeeded=True,
                worker_elapsed_secs=[float(res["elapsed_sec"])],
                app_id=fin_aid,
            )
        except Exception as exc:
            guard.finalize_batch(
                eid,
                succeeded=False,
                app_id=str(getattr(app, "app_id", "") or active_aid),
                error_summary=str(exc),
            )
            raise

        reg_data = guard.load_registry()
        cum_flagship1_usd = guard.compute_effective_spend(
            reg_data, study_id=FLAGSHIP1_STUDY_ID
        )
        if cum_flagship1_usd >= FLAGSHIP1_PHASE1A_CPU_CEILING_USD:
            raise RuntimeError(
                f"Phase 1A cumulative spend ${cum_flagship1_usd:.6f} >= "
                f"${FLAGSHIP1_PHASE1A_CPU_CEILING_USD:.2f} ceiling!"
            )
        flagship1_entries = [
            dict(e)
            for e in reg_data.get("entries", [])
            if e.get("study_id") == FLAGSHIP1_STUDY_ID
        ]

        # Emit flagship1_phase1a_manifest_v1_2.json (leaving census, v1, & v1.1 untouched!)
        manifest_v1_2_doc = res.pop("manifest_v1_2_doc")
        manifest_v1_2_out = m6_dir / "flagship1_phase1a_manifest_v1_2.json"
        man_v1_2_txt = json.dumps(manifest_v1_2_doc, indent=2, sort_keys=True) + "\n"
        manifest_v1_2_out.write_text(man_v1_2_txt, encoding="utf-8")
        man_v1_2_sha = hashlib.sha256(man_v1_2_txt.encode("utf-8")).hexdigest()
        if man_v1_2_sha != res["manifest_v1_2_sha256"]:
            raise RuntimeError("Manifest v1.2 SHA-256 serialization mismatch!")

        res["ast_phase1b_gate_audit"] = ast_meta
        res["billing_ledger_handoff_for_carbon"] = {
            "all_flagship1_phase1a_dispatches": flagship1_entries,
            "app_id": fin_aid,
            "cumulative_flagship1_phase1a_effective_usd": cum_flagship1_usd,
            "elapsed_sec": float(res["elapsed_sec"]),
            "isolated_billing_registry": str(reg_path),
            "metered_upper_usd": float(fin_entry["metered_upper_usd"]),
            "phase1a_ceiling_usd": FLAGSHIP1_PHASE1A_CPU_CEILING_USD,
            "phase1b_ast_reserved_l4_usd": ast_meta[
                "phase1b_l4_worst_case_reservation_usd"
            ],
            "reserved_upper_bound_usd": float(spec.upper_bound_usd),
            "study_id": FLAGSHIP1_STUDY_ID,
            "study_subcap_usd": FLAGSHIP1_STUDY_SUBCAP_USD,
        }
        res["modal_app_id"] = fin_aid
        res["schema_version"] = "muat_flagship1_phase1a_falsifier_receipt_v1_2"

        receipt_out = m6_dir / "flagship1_phase1a_falsifier_receipt_v1_2.json"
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
                    "historical_manifest_v1_1_sha256": res[
                        "historical_manifest_v1_1_sha256"
                    ],
                    "historical_manifest_v1_sha256": res[
                        "historical_manifest_v1_sha256"
                    ],
                    "historical_receipt_v1_1_sha256": res[
                        "historical_receipt_v1_1_sha256"
                    ],
                    "historical_receipt_v1_sha256": res[
                        "historical_receipt_v1_sha256"
                    ],
                    "manifest_v1_2_sha256": man_v1_2_sha,
                    "modal_app_id": fin_aid,
                    "prereg_markdown_sha256": res["prereg_markdown_sha256"],
                    "pytest_stdout": res["pytest_stdout"],
                    "receipt_v1_2_sha256": hashlib.sha256(
                        txt.encode("utf-8")
                    ).hexdigest(),
                    "ruff_stdout": res["ruff_stdout"],
                    "stage1_ceiling_and_peft_audit": res[
                        "stage1_ceiling_and_peft_audit"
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

        from model_zoo.muat_lib.hyper_tangent_flagship1 import (
            ATLAS_CANONICAL_FILENAME,
            STAGE1B_LLM_EVAL_SAMPLE_SPEC,
            STAGE1B_VISION_EVAL_SAMPLE_SPEC,
            render_and_verify_flagship1_stage1_report,
        )

        spec = BatchReservationSpec(
            study_id=FLAGSHIP1_STUDY_ID,
            stage="flagship1_stage1b_3wave_6xl4_execution",
            decorated_timeout_sec=FLAGSHIP1_PHASE1B_GPU_WORKER_TIMEOUT_SEC,
            n_workers=FLAGSHIP1_PHASE1B_GPU_WORKER_COUNT,
            rate_usd_per_hr=FLAGSHIP1_L4_RATE_USD_PER_HR,
        )
        eid = guard.reserve_batch(
            spec,
            study_subcap_usd=FLAGSHIP1_STUDY_SUBCAP_USD,
            actual_worker_timeout_sec=int(
                ast_meta["timeouts"]["run_flagship1_phase1b_stage1_gpu_worker_remote"]
            ),
            app_id=active_aid,
        )

        try:
            # Wave 1: 3 parallel L4 workers (Shard 0, Shard 1, Shard 2)
            wave1_specs = [
                {
                    "astra_stage1b_approved": True,
                    "shard_id": 0,
                    "shard_role": "atlas_199_nodes",
                },
                {
                    "astra_stage1b_approved": True,
                    "shard_id": 1,
                    "shard_role": "vision_bert_sub1b_prep_and_anchors",
                },
                {
                    "astra_stage1b_approved": True,
                    "shard_id": 2,
                    "shard_role": "1b_to_1_78b_prep_and_anchors",
                },
            ]
            wave1_res = list(
                run_flagship1_phase1b_stage1_gpu_worker_remote.map(wave1_specs)
            )

            # Wave 2: 1 L4 worker (Shard 3 unified training & standalone BF16 staging)
            wave2_res = run_flagship1_phase1b_stage1_gpu_worker_remote.remote(
                {
                    "astra_stage1b_approved": True,
                    "shard_id": 3,
                    "shard_role": "train_unified_hyper_tangent_and_stage_checkpoints",
                }
            )

            # Wave 3: 2 parallel L4 workers (Shard 4 & Shard 5 standalone reload & evaluation)
            wave3_specs = [
                {
                    "astra_stage1b_approved": True,
                    "shard_id": 4,
                    "shard_role": "eval_vision_and_sub1b_decoded_and_baselines",
                },
                {
                    "astra_stage1b_approved": True,
                    "shard_id": 5,
                    "shard_role": "eval_1_5b_1_7b_decoded_and_lofo_atlas",
                },
            ]
            wave3_res = list(
                run_flagship1_phase1b_stage1_gpu_worker_remote.map(wave3_specs)
            )

            all_6_elapsed = [
                float(wave1_res[0]["elapsed_sec"]),
                float(wave1_res[1]["elapsed_sec"]),
                float(wave1_res[2]["elapsed_sec"]),
                float(wave2_res["elapsed_sec"]),
                float(wave3_res[0]["elapsed_sec"]),
                float(wave3_res[1]["elapsed_sec"]),
            ]
            fin_aid = str(getattr(app, "app_id", "") or active_aid)
            fin_entry = guard.finalize_batch(
                eid,
                succeeded=True,
                worker_elapsed_secs=all_6_elapsed,
                app_id=fin_aid,
            )
        except Exception as exc:
            guard.finalize_batch(
                eid,
                succeeded=False,
                app_id=str(getattr(app, "app_id", "") or active_aid),
                error_summary=str(exc),
            )
            raise

        sh4_out, sh5_out = wave3_res[0], wave3_res[1]
        atlas_doc = sh5_out.pop("atlas_doc")
        atlas_local_path = m6_dir / ATLAS_CANONICAL_FILENAME
        atlas_local_path.write_text(
            json.dumps(atlas_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

        method_display = [
            ("muat_atlas_z", "MUAT-Atlas z (10-D Behavioral)"),
            ("probex_weight", "ProbeX Weight Summary (16-D)"),
            ("dsprobe_weight", "DSProbe Weight Summary (16-D)"),
            ("probex_dsprobe_combined", "ProbeX + DSProbe Combined (32-D)"),
            ("log10_params_scale_only", "log10(N_params) Scale-Only"),
            ("chance_train_fold_mean", "Chance (Training-Fold Mean)"),
            ("chance_permutation", "Chance (Training-Fold Permutation)"),
        ]
        lofo_metrics = sh5_out["lofo_validation"]["held_out_family_metrics_by_method"]
        lofo_rows = [
            {
                "composite_mae": round(float(lofo_metrics[mk]["aa_mirror_composite"]["mae"]), 6),
                "composite_r2": round(float(lofo_metrics[mk]["aa_mirror_composite"]["r2"]), 6),
                "composite_r2_ci_high": float(
                    lofo_metrics[mk]["aa_mirror_composite"]["bootstrap_95ci"]["r2_95ci"][1]
                ),
                "composite_r2_ci_low": float(
                    lofo_metrics[mk]["aa_mirror_composite"]["bootstrap_95ci"]["r2_95ci"][0]
                ),
                "composite_spearman_rho": round(
                    float(lofo_metrics[mk]["aa_mirror_composite"]["spearman_rho"]), 6
                ),
                "method_key": mk,
                "method_label": ml,
            }
            for mk, ml in method_display
        ]

        cont_d = sh5_out["continuous_spectrum_and_qr_diagnostics"]
        qr_rows = [
            {
                "budget_probes": int(b_doc["budget_probes"]),
                "qr_blend_recovery_r2": float(
                    b_doc["qr_pivoted"]["held_out_simplex_blend_recovery_r2"]
                ),
                "qr_cond_kappa2": float(b_doc["qr_pivoted"]["condition_number_kappa2"]),
                "qr_d_optimality_logdet": float(b_doc["qr_pivoted"]["d_optimality_logdet_g"]),
                "random_blend_recovery_r2": float(
                    b_doc["uniform_random_mean"]["held_out_simplex_blend_recovery_r2"]
                ),
                "random_cond_kappa2": float(
                    b_doc["uniform_random_mean"]["condition_number_kappa2"]
                ),
                "random_d_optimality_logdet": float(
                    b_doc["uniform_random_mean"]["d_optimality_logdet_g"]
                ),
            }
            for _k, b_doc in sorted(
                cont_d["budget_comparisons_qr_vs_random"].items(),
                key=lambda kv: int(kv[0]),
            )
        ]

        angle_rows: list[dict[str, Any]] = []
        for origin_r, cg in sorted(sh5_out["capability_geometries"].items()):
            lbls = cg["specialist_labels"]
            for i, li in enumerate(lbls):
                for j, lj in enumerate(lbls):
                    if i < j:
                        angle_rows.append(
                            {
                                "origin_label": origin_r,
                                "principal_angle_deg": cg["pairwise_principal_angles_deg"][li][lj],
                                "shift_pair": f"{li} vs {lj}",
                                "signed_cosine": cg["signed_cosine_conflict_matrix"][li][lj],
                                "signed_directional_angle_deg": cg[
                                    "pairwise_signed_directional_angles_deg"
                                ][li][lj],
                            }
                        )

        results_doc = {
            "billing_receipt": {
                "app_id": fin_aid,
                "metered_upper_usd": float(fin_entry["metered_upper_usd"]),
                "reserved_upper_bound_usd": float(spec.upper_bound_usd),
                "worker_elapsed_secs": all_6_elapsed,
            },
            "four_role_firewall_audit": sh5_out["firewall_audit"],
            "llm_eval_sample_spec": STAGE1B_LLM_EVAL_SAMPLE_SPEC,
            "lofo_validation": sh5_out["lofo_validation"],
            "lofo_validation_table_rows": lofo_rows,
            "modal_app_id": fin_aid,
            "principal_angle_table_rows": angle_rows,
            "qr_leverage_table_rows": qr_rows,
            "regime_a_llm_table_rows": [
                *sh5_out["rega_15_rows"],
                *sh4_out["sub1b_regime_a_rows"],
            ],
            "regime_b_llm_table_rows": [
                *sh5_out["regb_1b_17b_rows"],
                *sh4_out["sub1b_regime_b_rows"],
            ],
            "schema_version": "muat_flagship1_stage1_results_v1_2",
            "vision_eval_sample_spec": STAGE1B_VISION_EVAL_SAMPLE_SPEC,
            "vision_eval_table_rows": sh4_out["vision_eval_rows"],
            "wave1_receipts": wave1_res,
            "wave2_receipt": wave2_res,
            "z_sel_05": sh5_out["z_sel_05"],
            "z_sel_15": sh5_out["z_sel_15"],
        }
        results_path = m6_dir / "flagship1_stage1_results_v1_2.json"
        results_path.write_text(
            json.dumps(results_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

        report_path = m6_dir / "FLAGSHIP1_STAGE1_REPORT.md"
        report_ver = render_and_verify_flagship1_stage1_report(
            results_doc,
            atlas_doc,
            report_output_path=report_path,
            additional_markdown_paths=sorted((REPO_ROOT / "milestones").rglob("*.md")),
            handoff_path=REPO_ROOT / "milestones" / "HANDOFF.md",
        )
        print(
            json.dumps(
                {
                    "atlas_path": str(atlas_local_path.relative_to(REPO_ROOT)),
                    "billing_receipt": results_doc["billing_receipt"],
                    "modal_app_id": fin_aid,
                    "report_cells_verified": report_ver["total_cells_verified"],
                    "report_path": str(report_path.relative_to(REPO_ROOT)),
                    "results_path": str(results_path.relative_to(REPO_ROOT)),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    raise ValueError(
        f"Unknown mode '{mode}'; expected 'phase1a-census', 'phase1a-preflight', "
        "or 'phase1b-stage1-gpu'."
    )
