# Flagship 1 Stage-2 (`MUAT-8B` Frontier Generalist) Pre-Registration & Prep Specification

**Status:** CPU-Only Stage-2 Prep & Verification COMPLETE (`HARD $0 GPU GATE`) — Stage-2 `> 2.0B` GPU execution remains strictly held until Flagship 1 Stage-1B completes AND Max explicitly approves the Stage-2 budget.

**Study ID:** `flagship1_stage2_8b_prep` (CPU-Only Prep Sub-Cap: `$0.25`)  
**Phase-1A Cross-Reference SHA-256:** `c4726c2b56df1bb4b0350a17f89b4b7568795de3e35ff0f60bcf88cb91cd92b4`  
**Verified CPU Receipt App ID:** `ap-vdQnxuoqKjMgYuLfL3Fcub` (`40.2053s`, `0` GPU dispatches, `$0.007801` metered / `$0.094467` cumulative study effective USD `<= $0.25`)  
**Bound Manifest (`flagship1_stage2_8b_manifest_v1.json`) SHA-256:** `396aedc7aba8ccd02e5852ef679fbf3caa639e7908e5641ecb5589e4d5411f21`  
**Bound CPU Receipt (`flagship1_stage2_8b_cpu_receipt_v1.json`) SHA-256:** `8cc3d2d2e2cdee805c969963e0793c7d9768fe5289b015f93014fe3ef77e5824`

---

## 1. Scope & Strict Compute Gate

This pre-registration locks the `3B-8B` full-weight checkpoint census, lineage-isolated Leave-One-Family-Out (`LOFO`) fold structure, `A100-80GB / H100` multi-shard converted-trunk streaming and VRAM microbatching harness, per-channel `INT8` subject loading contract, standalone sharded `BF16` export protocol, and locked `640`-item 4-Pillar AA-Mirror intelligence evaluation harness for **Flagship 1 Stage-2 (`MUAT-8B`)**.

- **Zero Stage-2 GPU Dispatch in Prep:** `milestones/scripts/modal_flagship1_stage2_8b_prep.py` contains **0** `gpu=` kwargs across all `@app.function` decorators, **0** Modal Volume mounts, and **0** Hugging Face Hub upload/mutation calls (`push_to_hub`, `upload_file`, `upload_folder`, `create_repo`, `create_commit`, `delete_file`, `delete_repo`), verified fail-closed by AST audit (`verify_stage2_8b_prep_ast_zero_gpu_and_zero_upload`).
- **Zero Multi-GB Weight Downloads in Prep:** All real `3B-8B` Hugging Face checkpoints were audited live on Modal CPU solely via `HfApi.model_info(...)`, lightweight JSON metadata (`config.json`, `model.safetensors.index.json`, `tokenizer_config.json`), and `torch.device("meta")` instantiation.

---

## 2. Verified `59`-Checkpoint Full-Weight `3B-8B` Roster & `0` Cross-Fold Lineage Proof

- **Phase-1A Cross-Reference:** Verified byte-for-byte against `flagship1_phase1a_census_ref.json` (`c4726c2b...`, `30` Stage-2 metadata-only models + `15` Stage-2 PEFT/LoRA nodes). All `15` PEFT/LoRA nodes are preserved separately in `optional_atlas_only_peft_lora_comparison_nodes` (`peft_adapter == True`) and excluded from the full-weight subject roster.
- **Full-Weight Eligibility Criteria (All Mandatory):**
  1. `is_full_weight_subject == True`, `peft_adapter == False`, `trust_remote_code == False`, `gated == False`, unquantized, and verified sharded/single `.safetensors` key coverage over all `7 * L` canonical trunk linear projections.
  2. Exact unique storage parameter count in `[2_000_000_001, 9_000_000_000]` (observed span: `3,085,938,688` to `8,190,735,360` across `59` verified checkpoints).
  3. Native `q_norm` / `k_norm` RMSNorm weights cataloged explicitly alongside linear trunk projections (`Qwen3-8B`: `252` linear trunk projections + `72` `q_norm`/`k_norm` weights; `Qwen2.5-7B`: `196`; `Llama-3.1-8B`: `224`).
- **Transparent Candidate Exclusions (`3` logged in `rejected_or_gated_candidates`):**
  - `meta-llama/Llama-3.1-8B-Instruct` (`gated_checkpoint`),
  - `allenai/OLMo-2-1124-7B-SFT` (`no_safetensors_weights`),
  - `allenai/OLMo-2-1124-7B-DPO` (`no_safetensors_weights`).

### Union-Find Lineage Components & Leave-One-Family-Out (`LOFO`) Folds

Verified by `verify_zero_cross_fold_lineage_edges`: **`59` models**, **`126` lineage edges checked**, **`0` cross-fold edges**, **`0` split components**.

| Component ID | LOFO Fold | Family Group | Full-Weight Checkpoints |
|---|---|---|---:|
| `comp_00_mistral` | `lofo_fold_00_mistral` | `mistral` | 13 |
| `comp_01_llama3_8b` | `lofo_fold_01_llama3_8b` | `llama3_8b` | 11 |
| `comp_02_qwen2_5` | `lofo_fold_02_qwen2_5` | `qwen2_5` | 18 |
| `comp_03_qwen3` | `lofo_fold_03_qwen3` | `qwen3` | 7 |
| `comp_04_olmo2` | `lofo_fold_04_olmo2` | `olmo2` | 2 |
| `comp_05_deepseek_coder` | `lofo_fold_05_deepseek_coder` | `deepseek_coder` | 4 |
| `comp_06_falcon3` | `lofo_fold_06_falcon3` | `falcon3` | 4 |
| **Total** | **7 LOFO Folds** | **7 Families** | **59** |

---

## 3. `A100-80GB / H100` Sharded Streaming, VRAM Microbatching, & `INT8` Contract

1. **Multi-Shard Converted-Trunk Streamer (`ShardedConvertedTrunkScratchScope`):**
   - Post-`from_pretrained` converted-trunk sharded `safetensors` scratch scope (`0` raw-key fallback, `<= 1` specialist copy per stream, guaranteed `finally:` cleanup even on raised exception).
   - Verified on CPU across compact multi-shard synthetic checkpoints with exact 8B layer depths: `Qwen3` (`36` layers, `252/252` linear projections + `72` native `q_norm`/`k_norm`, `9` shards), `Qwen2` (`28` layers, `196/196`, `7` shards), and `Llama` (`32` layers, `224/224`, `8` shards), streaming 1 `[d_out, d_in]` matrix at a time for `FP64` balanced SVD (`592.0 MiB` exact upper envelope on `18944 x 4096`) and all 4 merge arms (`task_arithmetic`, `ties`, `dare_ties`, `naive_factor_avg`).
2. **Per-Channel `INT8` Loading & `Hyper-TANGENT` `8B` Descriptors:**
   - Symmetric per-output-channel `INT8` (`W_q = clamp(round(W / s), -127, 127)`) with `BF16` dequantized forward sensing. QLoRA-stable unmerged `INT8` base + `BF16` `(B_bal, A_bal)` adapter achieved `0.004222` relative output error vs `0.731961` for fixed-scale merged `INT8` (`63.26%` clamped entries).
   - `Hyper-TANGENT` descriptor envelopes (`d_model <= 4096`, `d_ff <= 23040`, `L <= 64`) verified with **`0` saturation** across all `252` `Qwen3-8B`, `196` `Qwen2.5-7B`, `224` `Llama-3.1-8B`, and `Falcon3-7B` (`d_ff = 23040`) matrices.
3. **Standalone Sharded `BF16` Export:**
   - Verified across synthetic `Qwen3`, `Qwen2`, and `Llama` multi-shard exports (`3` shards + `model.safetensors.index.json`, `64 MiB` chunked SHA-256, `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=False)` reload parity: `max_weight_abs_diff = 0.0`, `max_logit_abs_diff <= 1e-5`).

### Deterministic `80 GiB` VRAM & Microbatch Plan (`micro_batch_size=4, seq_len=512`; `eval_batch_size=16, seq_len=1280`)

| Model | Params | `L` / Trunk | `BF16` (GiB) | `INT8` (GiB) | Dual `FP32` KL Slab (GiB) | Eval KV (GiB) | Peak VRAM (GiB) | Headroom on `80 GiB` | Max `FP64` Mat (MiB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3-8B` | 8,190,735,360 | `36` / `252` (+`72` QK-Norm) | 15.2564 | 8.7926 | 2.3184 | 2.8125 | 23.1314 | 56.8686 | 384.0 |
| `Qwen2.5-7B` | 7,615,616,512 | `28` / `196` | 14.1852 | 8.1129 | 2.3203 | 1.0938 | 20.7711 | 59.2289 | 518.0 |
| `Llama-3.1-8B` | 8,030,261,248 | `32` / `224` | 14.9575 | 8.4624 | 1.9570 | 2.5000 | 22.6763 | 57.3237 | 448.0 |

All 3 flagship `7B-8B` targets stay strictly **`<= 48.0 GiB`** (worst-case `23.1314 GiB`, headroom `56.8686 GiB > 30.0 GiB`) with dual `FP32` KL logit slab **`<= 2.40 GiB`** (worst-case `2.3203 GiB`) and upper-envelope `18944 x 4096` `FP64` single-matrix buffer **`592.0 MiB`**.

---

## 4. Stage-2 `A100-80GB` vs `H100` Budget Proposal (For Max's Stage-2 Approval Gate)

Rates: `A100-80GB` = `$2.50/hr` GPU + `$0.25/hr` host CPU/RAM (`$2.75/hr` all-in); `H100-80GB` = `$3.95/hr` GPU + `$0.25/hr` host CPU/RAM (`$4.20/hr` all-in, `1.65x` conservative throughput factor); CPU judge = `$0.40/hr` (`4` vCPU).

| Stage-2 Wave | Shards | `A100-80GB` Hrs | `A100-80GB` USD | `H100-80GB` Hrs | `H100-80GB` USD |
|---|---:|---:|---:|---:|---:|
| `stage2_wave1_sensing_and_svd` (`59` ckpts) | 6 | 5.015 | $13.7912 | 3.039 | $12.7638 |
| `stage2_wave2_hyper_tangent_int8_kl` (`7` LOFO folds) | 7 | 3.850 | $10.5875 | 2.333 | $9.7986 |
| `stage2_wave3_aa_mirror_640_eval_gen` (`6` arms, `b=16`) | 6 | 2.520 | $6.9300 | 1.527 | $6.4134 |
| `stage2_wave4_cpu_judge_and_sharded_export` (CPU-only) | 2 | 0.000 | $0.2000 | 0.000 | $0.2000 |
| **Projected Total** | **21** | **11.385** | **$31.51** | **6.899** | **$29.18** |
| **With 25% Contingency Ceiling** | — | — | **$39.39** | — | **$36.48** |

**Recommended Tier:** `H100-80GB` (`$29.18` projected / `$36.48` with 25% contingency ceiling), pending Stage-1B completion and Max's explicit approval.

---

## 5. Locked `8B` Open 4-Pillar AA-Mirror Intelligence Index (`640` Items)

Equal `25% x 4` pillar weighting across `10` benchmarks (`64` items each = `640` total; skeleton `eval_bank_sha256` pinned in `flagship1_stage2_8b_manifest_v1.json`):

| Pillar (`25%` each) | Benchmark ID | Items | `max_new_tokens` | HF Dataset (`pinned_revision_sha`) |
|---|---|---:|---:|---|
| Coding | `LiveCodeBench-PublicIO-64` | 64 | 768 | `livecodebench/code_generation_lite` (`0fe84c39...`) |
| Coding | `HumanEval-OfficialCheck-64` | 64 | 512 | `openai/openai_humaneval` (`7dce6050...`) |
| Coding | `MBPP-TestList-64` | 64 | 512 | `google-research-datasets/mbpp` (`4bb6404f...`) |
| Science & Math Reasoning | `TheoremQA-64` | 64 | 1024 | `TIGER-Lab/TheoremQA` (`a340b178...`) |
| Science & Math Reasoning | `MATH-500-64` | 64 | 1024 | `HuggingFaceH4/MATH-500` (`6e4ed1a2...`) |
| Science & Math Reasoning | `GSM8K-64` | 64 | 512 | `openai/gsm8k` (`740312ad...`) |
| General Knowledge | `MMLU-Pro-64` | 64 | 256 | `TIGER-Lab/MMLU-Pro` (`b189ec76...`) |
| General Knowledge | `ARC-Challenge-64` | 64 | 256 | `allenai/ai2_arc` (`210d026f...`) |
| Knowledge Work & IF | `IFEval-64` | 64 | 768 | `google/IFEval` (`966cd895...`) |
| Knowledge Work & IF | `BBH-64` | 64 | 512 | `SaylorTwift/bbh` (`b5306be6...`) |

- **4-Role Probe Firewall (`P_enc` / `D_kl_train` / `D_kl_val` / `D_eval_sealed`):** `0` item-ID and `0` normalized-text SHA-256 overlap. `Stage2EvalSplitAccessGuard` enforces `0` pre-freeze `D_eval_sealed` reads and a strict 1-shot post-freeze read lock.
- **Exact `max_new_tokens` Per-Cap Bucketing:** `0` per-row cap overages at both `batch_size = 16` (`40` batches) and `batch_size = 24` (`29` batches) across cap buckets `[256, 512, 768, 1024]`, verified against a late-answer witness.
- **Pre-Judge Validator:** Enforces canonical `eval_bank_sha256`, exact `640`-ID bijection across generation shards, and mandatory paired reference arms (`base_reference`, `specialist_reference`, `candidate_arm`) with `0` silent omissions.

---

## 6. Deterministic CPU Verification & `<1s` Red-Team Falsifiers (`F1..F8`)

All verification gates passed in Modal CPU run `ap-vdQnxuoqKjMgYuLfL3Fcub` (`40.2053s`):
- **Scoped Ruff (`E, F, I, UP, B, SIM, RUF, FURB`):** `PASS` (`0` errors across all 3 Track 3 Python files).
- **Pytest Suite:** `PASS` (`17 passed in 10.64s`).
- **Hard AST Zero-GPU & Zero-HF-Upload Gate:** `PASS` (`0` `gpu=` kwargs, `0` HF uploads, `0` Modal volumes, `$0.043333` worst-case CPU reservation `<= $0.25`).
- **Markdown Hygiene:** `PASS` (`0` local file-URI links).
- **Red-Team Falsifiers (`F1..F8`):** `8/8 PASS` in **`0.0246s`** (`< 1.0s`):
  - `F1`: Cross-fold lineage leakage injection rejected fail-closed.
  - `F2`: Sharded trunk `weight_map` key drop rejected fail-closed + scratch purged.
  - `F3`: Raised exception inside `ShardedConvertedTrunkScratchScope` purged all shards & `index.json`.
  - `F4`: `152,064`-vocab `FP32` logit microbatch OOM (`micro_batch_size=16, seq_len=1024`) rejected fail-closed.
  - `F5`: Fixed-scale merged `INT8` clamping (`rel_err = 0.695898`, `63.50%` clipped) vs unmerged `INT8 + BF16` adapter (`rel_err = 0.003712`).
  - `F6`: Pre-freeze `D_eval_sealed` read & normalized cross-role text overlap rejected fail-closed.
  - `F7`: Late-answer witness across `640` rows (`b=16` & `b=24`) produced `0` cap overages and `0` leaks.
  - `F8`: Silent paired-reference omission, `gpu=` kwarg injection, and `push_to_hub()` injection all rejected fail-closed.
