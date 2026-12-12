# Flagship 1 Stage-2 (`MUAT-8B` Frontier Generalist) Pre-Registration & Prep Specification (`v1.1`)

**Status:** CPU-Only Stage-2 Prep & `v1.1` Astra Remediation COMPLETE (`HARD $0 GPU GATE`) — Stage-2 `> 2.0B` GPU execution remains strictly held (`$0.00` GPU authority) until Flagship 1 Stage-1B completes AND Max explicitly approves the Stage-2 budget.

**Study ID:** `flagship1_stage2_8b_prep` (CPU-Only Prep Sub-Cap: `$0.40`, `<= $0.15` incremental `v1.1` CPU budget)  
**Phase-1A Cross-Reference SHA-256:** `c4726c2b56df1bb4b0350a17f89b4b7568795de3e35ff0f60bcf88cb91cd92b4`  
**Frozen Historical `v1.0` Manifest (`flagship1_stage2_8b_manifest_v1.json`) SHA-256:** `396aedc7aba8ccd02e5852ef679fbf3caa639e7908e5641ecb5589e4d5411f21` (preserved byte-for-byte; `v1.0` App ID: `ap-vdQnxuoqKjMgYuLfL3Fcub`)  
**Frozen Historical `v1.0` CPU Receipt (`flagship1_stage2_8b_cpu_receipt_v1.json`) SHA-256:** `8cc3d2d2e2cdee805c969963e0793c7d9768fe5289b015f93014fe3ef77e5824` (preserved byte-for-byte)  
**Verified `v1.1` CPU Receipt App ID:** `ap-W2kC4ZCphyfznbXKsqhMPs` (`44.7897s`, `0` GPU dispatches, `$0.008310` metered CPU)  
**Bound `v1.1` Manifest (`flagship1_stage2_8b_manifest_v1_1.json`) SHA-256:** `8854eda15786bbf1f7d4e8d12e161f4a5c9a8fe3b54e11894f805511d8d0a269`  
**Bound `v1.1` CPU Receipt (`flagship1_stage2_8b_cpu_receipt_v1_1.json`) SHA-256:** `62bf6f86ccf79d09d5ea2ba907f557d157b7d4b63ef2a9a83a14d92d817e2127`

---

## 1. Scope, Strict `$0` GPU Gate, & `v1.1` Astra Remediation Summary

This pre-registration locks the `3B-8B` full-weight checkpoint census, explicit `head_dim` and live `.safetensors` header shape metrology, latent-parent Union-Find Leave-One-Family-Out (`LOFO`) fold structure, true 1-model-at-a-time matrix-streamed `safetensors` sinks, all-`59`-model `A100-80GB / H100` VRAM planner at `seq_len = 2048`, realistic `||Delta||/||W||` per-channel `INT8` benchmark controls, finite `NaN`/`Inf`-safe edited standalone sharded `BF16` export protocol, and end-to-end `20`-arm `640`-item 4-Pillar AA-Mirror Wave-3 evaluation contract for **Flagship 1 Stage-2 (`MUAT-8B`)**.

- **Zero Stage-2 GPU Dispatch in Prep:** `milestones/scripts/modal_flagship1_stage2_8b_prep.py` contains **0** `gpu=` kwargs across all `@app.function` decorators, **0** Modal Volume mounts, and **0** Hugging Face Hub upload/mutation calls (`push_to_hub`, `upload_file`, `upload_folder`, `create_repo`, `create_commit`, `delete_file`, `delete_repo`), verified fail-closed by AST audit (`verify_stage2_8b_prep_ast_zero_gpu_and_zero_upload`).
- **Zero Multi-GB Weight Downloads in Prep:** All `59` pinned `3B-8B` Hugging Face checkpoints and all `209` unique `.safetensors` shards (`19,041` tensor keys, `12,936` canonical linear projections) are verified on Modal CPU solely via `config.json`, `model.safetensors.index.json`, and bounded HTTP-Range `.safetensors` JSON header inspection (`0` weight payload bytes downloaded).
- **Default Project & Extended Ruff Cleanliness:** Both default project `ruff check` (no `--select` override) and `ruff check --select E,F,I,UP,B,SIM,RUF,FURB,PL` pass with **`0` errors** across all 3 Track-3 Python modules.

---

## 2. Verified `59`-Checkpoint `3B-8B` Roster, Explicit `head_dim=128` Metrology, & Latent-Parent Union-Find

### 2.1 Explicit `head_dim` & All-`59`-Model (`12,936`-Matrix) Shape Parity
- `resolve_explicit_head_dim` reads explicit `config["head_dim"]` whenever declared rather than assuming `hidden_size // num_attention_heads`.
- Across all **4 `Qwen3-4B` checkpoints** (`Qwen/Qwen3-4B`, `Qwen/Qwen3-4B-Base`, `Qwen/Qwen3-4B-Instruct-2507`, `Qwen/Qwen3-4B-Thinking-2507`; `L = 36`, `hidden_size = 2560`, `num_attention_heads = 32`, `num_key_value_heads = 8`), explicit `head_dim = 128 != 80`, yielding verified shard-header shapes across all **`576` affected attention projections**:
  - `self_attn.q_proj.weight`: `(4096, 2560)`
  - `self_attn.k_proj.weight`: `(1024, 2560)`
  - `self_attn.v_proj.weight`: `(1024, 2560)`
  - `self_attn.o_proj.weight`: `(2560, 4096)`
- Actual per-key `(d_out, d_in)` shapes from all `209` `.safetensors` shard headers match `Stage2ArchSpec` expectations and pass `encode_stage2_8b_matrix_descriptors` with **`0` saturation across 100% of `59` models (`12,936 / 12,936` canonical linear projections)**.

### 2.2 `index.json` `metadata.total_size` Padding Disclosure vs Summed Tensor Byte Spans
Both `index_metadata_total_size_bytes` and `verified_summed_tensor_span_bytes` are recorded for every model, and parameter counts (`verified_unique_tensor_params == exact_unique_storage_params`) derive strictly from verified unique tensor shapes/offsets. Across the `59` models, exactly **5** upstream Hub `model.safetensors.index.json` files report `metadata.total_size` exceeding summed tensor byte spans:
- `tiiuae/Falcon3-7B-Instruct`: `+12,288 B`
- `Qwen/Qwen3-4B-Base`: `+655,360 B`
- `Qwen/Qwen3-4B-Instruct-2507`: `+655,360 B`
- `Qwen/Qwen3-4B-Thinking-2507`: `+655,360 B`
- `Qwen/Qwen3-8B-Base`: `+2,097,152 B`

### 2.3 Transitive Union-Find Over Out-of-Roster Ancestors & `7` LOFO Folds
All external / out-of-roster ancestor strings and normalized canonical repo aliases (e.g., `meta-llama/meta-llama-3.1-8b`, `meta-llama/llama-3.1-8b-instruct`, `allenai/olmo-2-1124-7b-dpo`, `qwen/qwen2.5-7b`) are registered as **first-class nodes inside `UnionFind` before restricting connected components to the `59` in-roster models**. `verify_zero_cross_fold_lineage_edges` enforces `0` direct cross-fold edges and `0` latent out-of-roster shared-parent splits.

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

## 3. True Single-Model Streamed Sinks, All-59-Model VRAM (`seq_len = 2048`), & `INT8` Controls

1. **Per-Shard `weight_map` Key-to-Shard Placement & Streamed Disk Sinks (`0` `52 GiB` Multi-Trunk Retention):**
   - `validate_sharded_safetensors_index` opens every `.safetensors` shard, verifies every `key -> shard_filename` entry in `weight_map` resides inside that exact `shard_filename` (`union(shard_keys) == set(weight_map.keys())`, `0` swapped/duplicate/missing keys), checks exact `(shape, dtype)`, and records `64 MiB`-chunked SHA-256 digests.
   - `StreamedSafetensorsShardWriter` and lazy-factory `ShardedConvertedTrunkScratchScope` convert **1 source model at a time** (immediately freeing each `nn.Module`) and stream `FP64` balanced SVD factors and all 4 baseline merge arms (`task_arithmetic`, `ties`, `dare_ties`, `naive_factor_avg`) **key-by-key directly to sharded `.safetensors` sinks on disk** (`retained_full_trunks_in_ram == 0`, worst-case `8B` streamed host RAM `17.6314 GiB < 19.0 GiB`).
2. **Realistic `||Delta||/||W||` Controls, Post-Merge Recalibrated `INT8`, & Exact Post-Round Clamp Counting:**
   - Exact post-round saturation counter `int((torch.round(w_merged / scale[:, None]).abs() > 127).sum().item())` logs **`0` (`0.0%`)** clamps at `Delta = 0`.
   - Benchmarks all 4 `INT8` arms (`zero_delta_control`, `unmerged_int8_plus_bf16_lowrank_qlora_stable`, `merged_fixed_stale_scale_int8`, `merged_recalibrated_per_channel_scale_int8`) across realistic fine-tuning shift ratios `||Delta||_F / ||W_0||_F in {0.0, 0.01, 0.05}` alongside `1.0` (`high_norm_saturation_stress_test`) on `128 x 128`, `rank = 8`:
     - `||Delta||/||W|| = 0.00` (`zero_delta_control`): all 4 arms `0` clamps (`0.0%`), `rel_err = 0.006968`.
     - `||Delta||/||W|| = 0.01` (`realistic_finetune_regime`): `QLoRA-stable` `0` clamps (`0.007234`), `fixed-scale` `21` clamps (`0.1282%`, `0.006885`), `recalibrated` `0` clamps (`0.006749`).
     - `||Delta||/||W|| = 0.05` (`realistic_finetune_regime`): `QLoRA-stable` `0` clamps (`0.007178`), `fixed-scale` `50` clamps (`0.3052%`, `0.007790`), `recalibrated` `0` clamps (`0.006996`).
     - `||Delta||/||W|| = 1.00` (`high_norm_saturation_stress_test`): `QLoRA-stable` `0` clamps (`0.005705`), `recalibrated` `0` clamps (`0.006850`), `fixed-scale` `916` clamps (`5.5908%`, `0.141118`).
3. **Finite `NaN`/`Inf`-Safe Edited Standalone Sharded `BF16` + Offline Tokenizer Reload Parity:**
   - Asserts `torch.isfinite(tensor).all()` across every exported and reloaded weight/buffer (rejecting `NaN`/`Inf` in `lm_head` fail-closed), requires a non-empty `23`-token probe forward pass, verifies `torch.isfinite(logits).all()` and `math.isfinite(diff)` prior to `<= 1e-5` tolerance checks, and verifies offline `AutoModelForCausalLM` + `AutoTokenizer` (`local_files_only=True`) parity on an actually edited `W_0 + B_bal @ A_bal` model spanning `lm_head` (`max_weight_abs_diff = 0.0`, `max_logit_abs_diff = 0.0`, shift vs unedited `W_0` `5.215` to `8.872` across `Qwen3`, `Qwen2`, and `Llama`).

### All-59-Model `80 GiB` VRAM Audit (`sensing: b=4, seq=512`; `eval: b=16, seq_len=2048 = 1024 + 1024`)

Evaluated across **all `59` verified model configs** (including `32`-KV-head MHA `allenai/OLMo-2-1124-7B` and `deepseek-coder-6.7b`): **all `59` stay strictly `<= 38.0 GiB`** (worst-case `35.4385 GiB` on `allenai/OLMo-2-1124-7B`, headroom `44.5615 GiB >= 42.0 GiB`; dual `FP32` KL slab `<= 2.3203 GiB <= 2.40 GiB`; max single-matrix `FP64` buffer `540.0 MiB` on `Falcon3-7B` `23040 x 3072` `<= 592.0 MiB` `18944 x 4096` envelope).

| Family Worst-Case Representative | Params | `L` / `H_kv` / `head_dim` | `BF16` (GiB) | `INT8` (GiB) | Dual KL Slab (GiB) | Eval KV @ `2048` (GiB) | Peak VRAM (GiB) | Headroom on `80 GiB` |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `allenai/OLMo-2-1124-7B` (`olmo2`) | 7,298,617,344 | `32` / `32` / `128` | 13.5947 | 7.5718 | 1.5312 | 16.0000 | **35.4385** | 44.5615 |
| `deepseek-coder-6.7b-base` (`deepseek_coder`) | 6,740,512,768 | `32` / `32` / `128` | 12.5552 | 6.5323 | 0.4922 | 16.0000 | **34.3990** | 45.6010 |
| `Qwen/Qwen3-8B` (`qwen3`) | 8,190,735,360 | `36` / `8` / `128` | 15.2564 | 8.7926 | 2.3184 | 4.5000 | **25.7564** | 54.2436 |
| `NousResearch/Meta-Llama-3.1-8B` (`llama3_8b`) | 8,030,261,248 | `32` / `8` / `128` | 14.9575 | 8.4624 | 1.9570 | 4.0000 | **25.2075** | 54.7925 |
| `tiiuae/Falcon3-7B-Base` (`falcon3`) | 7,455_550,464 | `28` / `4` / `256` | 13.8870 | 7.6749 | 2.0000 | 3.5000 | **24.4495** | 55.5505 |
| `mistralai/Mistral-7B-v0.3` (`mistral`) | 7,248,023,552 | `32` / `8` / `128` | 13.5005 | 7.0053 | 0.5000 | 4.0000 | **23.7505** | 56.2495 |
| `Qwen/Qwen2.5-7B` (`qwen2_5`) | 7,615,616,512 | `28` / `4` / `128` | 14.1852 | 8.1129 | 2.3203 | 1.7500 | **22.6227** | 57.3773 |
| `Qwen/Qwen3-4B` (`qwen3`, `head_dim=128`) | 4,022,468,096 | `36` / `8` / `128` | 7.4924 | 4.1066 | 2.3184 | 4.5000 | **17.9299** | 62.0701 |

---

## 4. Stage-2 Budget Proposal: Projected Metered Cost vs Hard Decorator Reservation Bound (`$0.00` Current GPU Authority)

Wave-1 routes single-matrix `FP64` SVD to CUDA (`~48s` on `A100-80GB` / `~19s` on `H100-80GB` per `252`-matrix checkpoint vs `~540s` on 4-vCPU LAPACK, `2.31 GiB` transient GPU workspace) paired with sequential ephemeral NVMe `.safetensors` streaming (`~2.0 GB/s`, `~16s` shard I/O per 8B checkpoint). Hard reservation bound formula: `sum(n_shards * (worker_timeout_sec + 30.0) * published_rate / 3600.0)`.

| Stage-2 Wave | Shards | `A100` Projected USD | `A100` Hard Decorator Bound USD | `H100` Projected USD | `H100` Hard Decorator Bound USD |
|---|---:|---:|---:|---:|---:|
| `stage2_wave1_sensing_and_svd` (`59` ckpts, CUDA `FP64` SVD) | 6 | $14.6025 | $19.3875 (`4200s`) | $13.5156 | $19.1100 (`2700s`) |
| `stage2_wave2_hyper_tangent_int8_kl` (`7` LOFO folds) | 7 | $10.5875 | $14.6010 (`2700s`) | $9.7986 | $14.9450 (`1800s`) |
| `stage2_wave3_aa_mirror_640_eval_gen` (`20` arms @ `seq=2048`) | 10 | $16.5000 | $20.8542 (`2700s`) | $15.2712 | $21.3500 (`1800s`) |
| `stage2_wave4_cpu_judge_and_sharded_export` (CPU-only) | 2 | $0.2400 | $0.4067 (`1800s`) | $0.2400 | $0.4067 (`1800s`) |
| **Total (`$0.00` Current Stage-2 GPU Authority)** | **25** | **$41.93** | **$55.25** | **$38.83** | **$55.81** |

---

## 5. End-to-End `640`-Row Wave-3 Contract, `20`-Arm Named Roster, & Cross-Scale Panel

- **Cross-Scale Repeated-Panel Comparability (`0.5B -> 1.5B -> 4B -> 8B`):** All `10/10` pinned HF dataset revisions intentionally match Stage-1B's locked `640`-item 4-Pillar AA-Mirror panel for direct cross-scale scaling-curve comparability, while `TextContaminationFirewall` enforces `0` item-ID, `0` normalized-text SHA-256, and `0` 8-word n-gram overlap against Stage-2 `P_enc / D_kl_train / D_kl_val`. Total sequence budget is **`seq_len = 2048`** (`1024` prompt + `1024` generation cap).
- **Strict 64-Hex 5-Hash Provenance & Consume-Once Idempotent Retry:** Enforces `^[0-9a-f]{64}$` across all 5 hashes (`p_enc_bank_sha256`, `d_kl_train_bank_sha256`, `d_kl_val_bank_sha256`, `d_eval_sealed_bank_sha256`, `frozen_weights_sha256`) plus `gold_test_payload_sha256` and `grader_version_sha256`, rejecting empty banks, empty hashes, and non-hex strings (`'z'*16`). `Stage2EvalSplitAccessGuard` enforces `authorized_sealed_looks == 1` with live weight-digest re-verification and cached idempotent retry.
- **Full `640`-Row Payload Binding:** Binds every generated row to `(item_id, prompt_sha256, sub_benchmark, declared_cap)` and verifies `isinstance(response_text, str)` and `0 <= actual_generated_tokens <= declared_cap`.
- **Frozen `20`-Arm Stage-2 Wave-3 Roster (`STAGE2_WAVE3_NAMED_ARM_ROSTER` & `STAGE2_WAVE3_PAIRED_REFERENCE_BY_ARM`):**
  - *Anchors (`6`):* `anchor_qwen3_8b_base`, `anchor_qwen3_8b_specialist`, `anchor_qwen2_5_7b_base`, `anchor_qwen2_5_7b_specialist`, `anchor_qwen3_4b_base`, `anchor_llama3_1_8b_base`
  - *Primary & `INT8` Arms (`4`):* `hyper_tangent_bf16`, `int8_qlora_stable`, `int8_fixed_scale`, `int8_post_merge_recalibrated`
  - *Ablations `1–3` (`3`):* `ablation_1_no_balanced_svd_gauge`, `ablation_2_no_matrix_geometry_descriptors`, `ablation_3_no_kl_logit_refinement`
  - *Multi-Specialist Merge Baselines (`4`):* `baseline_task_arithmetic`, `baseline_ties`, `baseline_dare_ties`, `baseline_naive_factor_avg`
  - *`Regime-B` Unseen-Backbone Transfer (`3`):* `regime_b_unseen_llama3_1_8b_hyper_tangent`, `regime_b_unseen_qwen2_5_7b_hyper_tangent`, `regime_b_unseen_qwen3_4b_hyper_tangent`

---

## 6. Deterministic `v1.1` CPU Verification & `<1s` Red-Team Falsifiers (`F1..F8`)

All `v1.1` verification gates passed in Modal CPU run `ap-W2kC4ZCphyfznbXKsqhMPs` (`44.7897s`, `$0.008310` metered CPU, `0` GPU dispatches):
- **Default Project `ruff check` (no `--select` override) + Extended `E,F,I,UP,B,SIM,RUF,FURB,PL`:** `PASS` (`0` errors on both across all 3 Track-3 Python files).
- **Pytest Suite:** `PASS` (`30 passed in 17.20s`, `0` skipped, `0` warnings).
- **Hard AST Zero-GPU & Zero-HF-Upload Gate:** `PASS` (`0` `gpu=` kwargs, `0` HF uploads, `0` Modal volumes, `$0.043333` worst-case CPU reservation).
- **Historical `v1.0` Immutability:** `PASS` (`flagship1_stage2_8b_manifest_v1.json` = `396aedc7...`, `flagship1_stage2_8b_cpu_receipt_v1.json` = `8cc3d2d2...` verified byte-for-byte).
- **Red-Team Falsifiers (`F1..F8`):** `8/8 PASS` in **`0.2222s`** (`< 1.0s`).
