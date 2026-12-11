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
     - Runs scoped `ruff check`, full `pytest` (`0` deselected), `verify_markdown_repo_hygiene`
       (`0` `file:///`), 9-part `<1s` CPU falsifiers, historical `v1` SHA-256 preservation
       checks, and `v1.1` Stage-1 `<= 2.0B` + PEFT `LORA` eligibility checks.
     - Writes `milestones/06_empirical_and_open_llms/flagship1_phase1a_falsifier_receipt_v1_1.json`
       (leaving historical `flagship1_phase1a_falsifier_receipt_v1.json` untouched).
  3. `--mode phase1b-stage1-gpu --confirm-neon-flagship1-phase1a-v1-1-approved`
     (AST-gated default `False`, fail-closed until Neon `v1.1` audit & Stage-1B unlock):
     - Bounded `6 x L4` GPU workers (`5,400s + 30s` at `$1.15/hr` = `$10.407500 <= $11.00`
       reserved, `~$6.50-$7.50` metered inside `$12.00` sub-cap / `$50.00` project cap),
       staging decoded standalone `BF16` `safetensors` checkpoints and `muat_hf_atlas.json`
       strictly on Modal Volume `muat-flagship1-hyper-decoder` (never public HF!).
"""
from __future__ import annotations

import ast
import concurrent.futures
import hashlib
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
FLAGSHIP1_PHASE1A_CPU_CEILING_USD = 0.50
FLAGSHIP1_PHASE1A_CPU_TIMEOUT_SEC = 300
FLAGSHIP1_CPU_RATE_USD_PER_HR = 0.40
FLAGSHIP1_PHASE1B_GPU_WORKER_COUNT = 6
FLAGSHIP1_PHASE1B_GPU_WORKER_TIMEOUT_SEC = 5400
FLAGSHIP1_L4_RATE_USD_PER_HR = 1.15
FLAGSHIP1_PHASE1B_RESERVATION_CEILING_USD = 11.00
FLAGSHIP1_CONTAINER_OVERHEAD_SEC = 30.0
STAGE1_UNIQUE_PARAM_CEILING = 2_000_000_000

PINNED_HISTORICAL_MANIFEST_V1_SHA256 = (
    "94ff1e7831ba285df7ee0b12b8905df86cbc4a89cf603d54245dac9720f3ce07"
)
PINNED_HISTORICAL_RECEIPT_V1_SHA256 = (
    "734b574fd8416f4e0cff8ba93f9bf2a3c0565027bba2db80ef4e091401fb2c52"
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


def verify_flagship1_driver_ast_and_phase1b_gate(
    script_path: Path = _THIS_FILE,
) -> dict[str, Any]:
    """Fail-closed AST check binding Phase 1A 0-GPU limits and Phase 1B Neon approval gate."""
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
            for arg_node, def_node in zip(all_args, defaults_pad):
                if arg_node.arg == "confirm_neon_flagship1_phase1a_v1_1_approved":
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
            "Missing confirm_neon_flagship1_phase1a_v1_1_approved: bool = False on main()!"
        )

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
            f"Phase 1A 2-run CPU reservation ${phase1a_two_run_ub:.6f} >= $0.50!"
        )
    if phase1b_gpu_ub > FLAGSHIP1_PHASE1B_RESERVATION_CEILING_USD + 1e-9:
        raise RuntimeError(
            f"Phase 1B GPU reservation ${phase1b_gpu_ub:.6f} > $11.00 ceiling!"
        )
    if phase1a_two_run_ub + phase1b_gpu_ub > FLAGSHIP1_STUDY_SUBCAP_USD + 1e-9:
        raise RuntimeError("Phase 1A + Phase 1B exceeds $12.00 Flagship 1 sub-cap!")

    return {
        "gpus_bound": found_gpus,
        "phase1a_single_cpu_reservation_usd": single_cpu_ub,
        "phase1a_two_run_cpu_reservation_usd": phase1a_two_run_ub,
        "phase1b_gate_cli_flag": "--confirm-neon-flagship1-phase1a-v1-1-approved",
        "phase1b_gate_default": False,
        "phase1b_gate_kwarg": "confirm_neon_flagship1_phase1a_v1_1_approved",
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
        "phase1a_cpu_ceiling_usd": FLAGSHIP1_PHASE1A_CPU_CEILING_USD,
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


@app.function(
    cpu=4.0,
    memory=16384,
    timeout=FLAGSHIP1_PHASE1A_CPU_TIMEOUT_SEC,
)
def run_flagship1_phase1a_preflight_remote() -> str:
    """Execute Step 3 off-Pi Modal CPU preflight: Ruff, pytest, hygiene, <1s falsifiers."""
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
    manifest_path = m6_dir / "flagship1_phase1a_manifest_v1_1.json"
    prereg_path = m6_dir / "FLAGSHIP1_HYPER_DECODER_PREREG.md"

    for req_p in (
        census_path,
        manifest_v1_path,
        receipt_v1_path,
        manifest_path,
        prereg_path,
    ):
        if not req_p.exists():
            raise RuntimeError(f"Missing required Phase 1A artifact: {req_p}")

    # 0. Verify untouched byte-for-byte preservation of historical v1 manifest & receipt
    hist_man_v1_sha = hashlib.sha256(manifest_v1_path.read_bytes()).hexdigest()
    if hist_man_v1_sha != PINNED_HISTORICAL_MANIFEST_V1_SHA256:
        raise RuntimeError(
            f"Historical v1 manifest mutated! {hist_man_v1_sha} != "
            f"{PINNED_HISTORICAL_MANIFEST_V1_SHA256}"
        )
    hist_rec_v1_sha = hashlib.sha256(receipt_v1_path.read_bytes()).hexdigest()
    if hist_rec_v1_sha != PINNED_HISTORICAL_RECEIPT_V1_SHA256:
        raise RuntimeError(
            f"Historical v1 receipt mutated! {hist_rec_v1_sha} != "
            f"{PINNED_HISTORICAL_RECEIPT_V1_SHA256}"
        )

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

    # 2. Markdown repository hygiene check (0 file:/// links, <100-line HANDOFF.md)
    md_hygiene = verify_markdown_repo_hygiene(
        [prereg_path, *sorted((work_root / "milestones").rglob("*.md"))],
        handoff_path=work_root / "milestones" / "HANDOFF.md",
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

    # 4. <1s 9-part multi-modal/multi-arch + MUAT-Atlas + 8B-shape falsifiers
    falsifiers = run_flagship1_unified_subsecond_falsifiers()
    if not falsifiers["all_falsifiers_passed"] or float(falsifiers["elapsed_sec"]) >= 1.0:
        raise RuntimeError(f"Subsecond falsifier breach: {falsifiers}")

    # 5. Cross-verify frozen v1.1 manifest against live census + strict <=2.0B & PEFT LORA checks
    census_doc = json.loads(census_path.read_text(encoding="utf-8"))
    manifest_doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    census_sha = hashlib.sha256(census_path.read_bytes()).hexdigest()
    if manifest_doc.get("pinned_census_sha256") != census_sha:
        raise RuntimeError(
            f"Manifest pinned_census_sha256 {manifest_doc.get('pinned_census_sha256')} "
            f"!= actual census SHA-256 {census_sha}"
        )

    stage1_ceiling_audit = verify_stage1_manifest_ceiling_and_peft_hygiene(
        manifest_doc, STAGE1_UNIQUE_PARAM_CEILING
    )
    fw_aud = census_doc["contamination_firewall_live_audit"]
    if not fw_aud["zero_admitted_contamination_verified"]:
        raise RuntimeError("Zero-contamination firewall check not verified in census!")
    if int(fw_aud.get("vision_dhash_max_hamming", -1)) != 2:
        raise RuntimeError(
            f"Expected vision_dhash_max_hamming == 2, got {fw_aud.get('vision_dhash_max_hamming')}"
        )

    # Verify meta_unique_params D2 refresh (0 collapsed meta counts + exact CausalLM parity)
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
        "historical_manifest_v1_sha256": hist_man_v1_sha,
        "historical_receipt_v1_sha256": hist_rec_v1_sha,
        "historical_v1_artifacts_untouched_verified": True,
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
        "manifest_v1_1_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "markdown_repo_hygiene": md_hygiene,
        "prereg_markdown_sha256": hashlib.sha256(prereg_path.read_bytes()).hexdigest(),
        "pytest_stdout": py_proc.stdout.strip(),
        "ruff_stdout": ruff_proc.stdout.strip() or "All checks passed!",
        "stage1_ceiling_and_peft_audit": stage1_ceiling_audit,
        "subsecond_falsifiers": falsifiers,
    }
    return json.dumps(payload, default=str, sort_keys=True)


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=24576,
    timeout=FLAGSHIP1_PHASE1B_GPU_WORKER_TIMEOUT_SEC,
    secrets=[modal.Secret.from_name("zeno-hf-token")],
    volumes={"/vol/flagship1": flagship1_stage1b_volume},
)
def run_flagship1_phase1b_stage1_gpu_worker_remote(shard_spec: dict[str, Any]) -> dict[str, Any]:
    """Neon-gated Phase 1B L4 GPU shard worker (unreachable without explicit v1.1 approval flag)."""
    if not shard_spec.get("neon_phase1a_v1_1_approved"):
        raise RuntimeError("Phase 1B GPU worker invoked without Neon Phase 1A v1.1 approval!")
    return {
        "shard_id": shard_spec.get("shard_id"),
        "staged_volume": "muat-flagship1-hyper-decoder",
        "status": "READY_FOR_PHASE1B_EXECUTION",
    }


@app.local_entrypoint()
def main(
    mode: str = "phase1a-preflight",
    confirm_neon_flagship1_phase1a_v1_1_approved: bool = False,
) -> None:
    """Execute Flagship 1 Phase 1A CPU census/preflight or Neon-gated Phase 1B L4 run."""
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
            "MUAT_AUTHORITATIVE_BILLING_REGISTRY=/tmp/flagship1_phase1a_billing.json!"
        )

    guard = ProjectBillingGuard(reg_path)
    active_aid = str(getattr(app, "app_id", "") or "")
    m6_dir = REPO_ROOT / "milestones" / "06_empirical_and_open_llms"

    if mode == "phase1a-census":
        spec = BatchReservationSpec(
            study_id=FLAGSHIP1_STUDY_ID,
            stage="flagship1_phase1a_cpu_census",
            decorated_timeout_sec=FLAGSHIP1_PHASE1A_CPU_TIMEOUT_SEC,
            n_workers=1,
            rate_usd_per_hr=FLAGSHIP1_CPU_RATE_USD_PER_HR,
        )
        eid = guard.reserve_batch(
            spec,
            study_subcap_usd=FLAGSHIP1_STUDY_SUBCAP_USD,
            actual_worker_timeout_sec=int(
                ast_meta["timeouts"]["run_flagship1_phase1a_census_remote"]
            ),
            app_id=active_aid,
        )
        try:
            res = json.loads(run_flagship1_phase1a_census_remote.remote())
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

        res["billing_receipt"] = {
            "app_id": fin_aid,
            "elapsed_sec": float(res["elapsed_sec"]),
            "isolated_billing_registry": str(reg_path),
            "metered_upper_usd": float(fin_entry["metered_upper_usd"]),
            "reserved_upper_bound_usd": float(spec.upper_bound_usd),
            "study_id": FLAGSHIP1_STUDY_ID,
        }
        res["modal_app_id"] = fin_aid
        census_out = m6_dir / "flagship1_phase1a_census.json"
        txt = json.dumps(res, indent=2, sort_keys=True) + "\n"
        census_out.write_text(txt, encoding="utf-8")
        census_sha256 = hashlib.sha256(txt.encode("utf-8")).hexdigest()

        manifest_v1_1_doc = build_flagship1_phase1a_manifest_v1_1(res, census_sha256)
        manifest_v1_1_out = m6_dir / "flagship1_phase1a_manifest_v1_1.json"
        man_txt = json.dumps(manifest_v1_1_doc, indent=2, sort_keys=True) + "\n"
        manifest_v1_1_out.write_text(man_txt, encoding="utf-8")
        man_v1_1_sha256 = hashlib.sha256(man_txt.encode("utf-8")).hexdigest()

        reg_after_census = guard.load_registry()
        cum_after_census_usd = guard.compute_effective_spend(
            reg_after_census, study_id=FLAGSHIP1_STUDY_ID
        )
        print(
            json.dumps(
                {
                    "atlas_scale_summary": res["atlas_scale_summary"],
                    "billing_receipt": res["billing_receipt"],
                    "bridge_1b_selection": res["bridge_1b_third_family_selection"][
                        "selected_primary_1b_bridge_repo"
                    ],
                    "census_path": str(census_out.relative_to(REPO_ROOT)),
                    "census_sha256": census_sha256,
                    "contamination_zero_verified": res[
                        "contamination_firewall_live_audit"
                    ]["zero_admitted_contamination_verified"],
                    "cumulative_flagship1_phase1a_effective_usd": cum_after_census_usd,
                    "deepseek_shape_parity": res[
                        "deepseek_r1_distill_qwen_shape_parity"
                    ],
                    "gpqa_resolution": res["gpqa_vs_theoremqa_pillar2_resolution"],
                    "manifest_v1_1_path": str(manifest_v1_1_out.relative_to(REPO_ROOT)),
                    "manifest_v1_1_sha256": man_v1_1_sha256,
                    "modal_app_id": fin_aid,
                    "qwen3_qknorm": res["qwen3_native_qknorm_verification"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    if mode == "phase1a-preflight":
        spec = BatchReservationSpec(
            study_id=FLAGSHIP1_STUDY_ID,
            stage="flagship1_phase1a_cpu_preflight",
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
                f"Phase 1A cumulative spend ${cum_flagship1_usd:.6f} >= $0.50 ceiling!"
            )
        flagship1_entries = [
            dict(e)
            for e in reg_data.get("entries", [])
            if e.get("study_id") == FLAGSHIP1_STUDY_ID
        ]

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
        res["schema_version"] = "muat_flagship1_phase1a_falsifier_receipt_v1_1"

        receipt_out = m6_dir / "flagship1_phase1a_falsifier_receipt_v1_1.json"
        txt = json.dumps(res, indent=2, sort_keys=True) + "\n"
        receipt_out.write_text(txt, encoding="utf-8")
        print(
            json.dumps(
                {
                    "billing_ledger_handoff_for_carbon": res[
                        "billing_ledger_handoff_for_carbon"
                    ],
                    "census_sha256": res["census_sha256"],
                    "falsifiers_elapsed_sec": res["subsecond_falsifiers"][
                        "elapsed_sec"
                    ],
                    "historical_manifest_v1_sha256": res[
                        "historical_manifest_v1_sha256"
                    ],
                    "historical_receipt_v1_sha256": res[
                        "historical_receipt_v1_sha256"
                    ],
                    "manifest_v1_1_sha256": res["manifest_v1_1_sha256"],
                    "modal_app_id": fin_aid,
                    "prereg_markdown_sha256": res["prereg_markdown_sha256"],
                    "pytest_stdout": res["pytest_stdout"],
                    "receipt_v1_1_sha256": hashlib.sha256(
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
        if not confirm_neon_flagship1_phase1a_v1_1_approved:
            raise RuntimeError(
                "Refusing Phase 1B GPU dispatch without "
                "--confirm-neon-flagship1-phase1a-v1-1-approved (default False)!"
            )
        raise RuntimeError(
            "Phase 1B GPU execution is held strictly for post-Neon Phase 1A v1.1 sign-off."
        )

    raise ValueError(
        f"Unknown mode '{mode}'; expected 'phase1a-census', 'phase1a-preflight', "
        "or 'phase1b-stage1-gpu'."
    )
