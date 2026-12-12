# Flagship 1 Stage-2 (`MUAT-8B` Frontier Generalist) Pre-Registration & Prep Specification (`v1.3`)

**Status:** CPU-Only Stage-2 Prep & `v1.3` Final Astra Protocol/Harness Refinements COMPLETE (`HARD $0 GPU GATE`) — Stage-2 `> 2.0B` GPU execution remains strictly held (`$0.00` GPU authority) until Flagship 1 Stage-1B completes AND Max & Astra explicitly release Gate-2A GPU execution.

**Study ID:** `flagship1_stage2_8b_prep` (CPU-Only Prep Sub-Cap: `$0.60`, `timeout = 240s`, `$0.030000` worst-case CPU reservation)  
**Phase-1A Cross-Reference SHA-256:** `c4726c2b56df1bb4b0350a17f89b4b7568795de3e35ff0f60bcf88cb91cd92b4`  
**Frozen Historical `v1.0` Manifest (`flagship1_stage2_8b_manifest_v1.json`) SHA-256:** `396aedc7aba8ccd02e5852ef679fbf3caa639e7908e5641ecb5589e4d5411f21` (preserved byte-for-byte; `v1.0` App ID: `ap-vdQnxuoqKjMgYuLfL3Fcub`)  
**Frozen Historical `v1.0` CPU Receipt (`flagship1_stage2_8b_cpu_receipt_v1.json`) SHA-256:** `8cc3d2d2e2cdee805c969963e0793c7d9768fe5289b015f93014fe3ef77e5824` (preserved byte-for-byte)  
**Frozen Accepted `v1.1` Manifest (`flagship1_stage2_8b_manifest_v1_1.json`) SHA-256:** `8854eda15786bbf1f7d4e8d12e161f4a5c9a8fe3b54e11894f805511d8d0a269` (preserved byte-for-byte; `v1.1` App ID: `ap-W2kC4ZCphyfznbXKsqhMPs`; Astra Acceptance App ID: `ap-ejG6iYlUSoGvOa0dt9E9q2`; Accepted Census `trunk_digest`: `81f5ff537eb7bf453e402c8be8e1839ef5fa9b2cd4fdda7d82c32ae90ead1e0d`)  
**Frozen Accepted `v1.1` CPU Receipt (`flagship1_stage2_8b_cpu_receipt_v1_1.json`) SHA-256:** `62bf6f86ccf79d09d5ea2ba907f557d157b7d4b63ef2a9a83a14d92d817e2127` (preserved byte-for-byte)  
**Frozen Historical `v1.2` Manifest (`flagship1_stage2_8b_manifest_v1_2.json`) SHA-256:** `da4b2634488d320fb90d6ad203782e1b75616f6f3893931e3eae32336ee91a1f` (preserved byte-for-byte; `v1.2` App ID: `ap-TwQcnyMdj7jdEgcx8A4bSs`; Astra `v1.2` Replay App ID: `ap-KB96TFSntz6P6OiZlFuZaH`)  
**Frozen Historical `v1.2` CPU Receipt (`flagship1_stage2_8b_cpu_receipt_v1_2.json`) SHA-256:** `8790cc313ccbc8d97ffa468457cbb70efd87041f27bc25b2c18e0e2fc0958e3b` (preserved byte-for-byte)  
**Active `v1.3` Manifest (`flagship1_stage2_8b_manifest_v1_3.json`) SHA-256:** `fd8c69644fbdd4670730f9b68ab427b334756a30c1b8a13516e38de2ee810091`  
**Active `v1.3` CPU Receipt (`flagship1_stage2_8b_cpu_receipt_v1_3.json`) SHA-256:** `bd2ebcc57fcb1ac4f51acbea39c1fad0cb30cccdf31497216f84f504ccaf337d` (`v1.3` Modal CPU App ID: `ap-MJMKkTunDWITnREWLIs7w5`; diagnostic pre-green CPU App IDs: `ap-LTPiGOu0HVwP27dpsPQ1NN`, `ap-f4PIX5a1yrxA6Ejr8ktq89`; `0` GPUs, `0` Hub HTTP re-crawl requests, `46` pytest tests passed with `-W error::RuntimeWarning`, `F1..F8 = 0.5269s < 1.0s`)

---

## 1. Scope, Strict `$0` GPU Gate, & `v1.3` Final Astra Items 1–6 Closure Summary

This `v1.3` specification preserves 100% of the Astra-accepted `59`-model / `209`-shard / `19,041`-tensor / `12,936`-projection census (`trunk_digest = 81f5ff537eb7bf453e402c8be8e1839ef5fa9b2cd4fdda7d82c32ae90ead1e0d`), the `35.4385 GiB` VRAM envelope, the `0 / 21 / 50 / 916` `INT8` clamp controls, and all `v1.2` isolation checks (`ap-KB96TFSntz6P6OiZlFuZaH`), while closing all 6 final `v1.3` harness/protocol refinements (`Items 1–6`):

1. **Item 1 — Recomputed Canonical Freeze Body, Guard/Live-Weight Binding, Pre-Open Atomic Authorization, & Full-Identity Receipt Cache Validation:**
   - `recompute_freeze_manifest_sha256` & `verify_canonical_freeze_manifest` recompute `pre_eval_freeze_sha256` directly from canonical sorted JSON of all manifest fields except `pre_eval_freeze_sha256` itself, enforce strict 64-hex digests on `fit_bank_sha256`, `eval_bank_sha256`, `panel_schedule_sha256`, `gold_test_payload_sha256`, `grader_version_sha256`, `roster_contract_sha256`, and every arm's `weights_sha256`, and enforce `frozen_weights_sha256 == weights_sha256` per-arm plus `frozen_weights_sha256 == aggregate_arms_weights_sha256` top-level fail-closed (`ValueError` before consuming any look).
   - `Stage2EvalSplitAccessGuard.from_freeze_manifest` / `freeze_from_manifest` and `_verify_guard_and_live_arm_weights_before_claim` bind `guard.bound_pre_eval_freeze_sha256`, `guard.bound_eval_bank_sha256`, `guard.bound_gold_test_payload_sha256`, and `live_materialized_weights_sha256[arm_id] == manifest["arms"][arm_id]["weights_sha256"]` BEFORE opening gold targets or acquiring any `O_EXCL` claim (`authorized_sealed_looks == 0` on `'0'*64` bank or `'f'*64` live weights).
   - `compute_sealed_claim_identity_sha256` binds `{pre_eval_freeze_sha256, panel_schedule_sha256, fit_bank_sha256, eval_bank_sha256, gold_test_payload_sha256, grader_version_sha256, gate_id, ordered_arm_roster, per_arm_weights_sha256, per_arm_canonical_responses_sha256}` inside both the pre-open `O_CREAT | O_EXCL` claim lockfile and the persisted receipt; any retry or fresh guard in the same `claim_dir` presenting a changed test, changed freeze digest, changed arm roster, or changed response raises `RuntimeError` (`SealedEvalAccessViolationError`) immediately instead of returning a stale cached receipt.
2. **Item 2 — Row-by-Row Pinned Repeated-Panel Schedule & Provenance Verification:**
   - `verify_repeated_panel_cross_scale_eligibility(eval_bank_rows, source_metadata)` never trusts a caller-supplied `cross_scale_comparison_permitted` boolean: it verifies all `640` ordered rows (`64` per each of the `10` sub-benchmarks; `63/65` rejected), exact `BBH-64` `32` `boolean_expressions` + `32` `logical_deduction_three_objects` on row `task_subset` and `item_id` prefixes, exact per-row `max_new_tokens` (`[192, 192, 192, 160, 192, 160, 48, 48, 192, 64]`; `1024` rejected), exact `repo_id`, 40-char `revision_sha`, `dataset_split`, `dataset_config`, and `stage1_prompt_and_tokenization_policy_id` matching `2d420a4`. Toggling `cross_scale_comparison_permitted = True` on `STAGE2_WITHIN_8B_EXTENDED_CAP_SPEC` fails closed with `ValueError`.
3. **Item 3 — Frozen Production Graders (`0` Substring Shortcuts!), Finite Unit Score Check (`NaN` Rejection), & Exact `0.25 x 4` Equal-Pillar Hierarchical Paired Bootstrap:**
   - Removes all `'verified_response'` / fixture substring shortcuts (`allow_fixture_grader` does not exist; `STAGE2_GRADER_VERSION_SHA256` is computed directly from the source of the frozen production graders).
   - Wires Stage-1 (`2d420a4`) deterministic isolated `python -I` coding execution (`LiveCodeBench`, `HumanEval+`, `MBPP+`), `_validate_finite_unit_score` (`bool -> 1.0/0.0`, `math.isfinite(val)` and `0.0 <= val <= 1.0`; `NaN`/`Inf`/`-0.1`/`1.5` raises `ValueError`), normalized `\boxed{...}` / `####` math grading (`TheoremQA`, `MATH-500`, `GSM8K`), single-letter choice extraction (`MMLU-Pro`, `ARC-Challenge`), all `25` official `IFEval` constraint handlers (`'verified_response'` and `'x,'` score `0.0`), and strict token/boolean/option `BBH` grading.
   - `compute_aa_mirror_equal_pillar_composite` & `compute_hierarchical_aa_mirror_bootstrap` compute `aa_mirror_composite_index = 0.25 * (coding + science_math + general_knowledge + knowledge_work_if)` (`1.0` on 3 coding sub-benchmarks + `0.0` on 7 others -> **`0.25`**, not `0.30`!), retaining paired `(item_id, score)` across arms and `1,000`-draw pillar-stratified paired bootstrap `95% CI`s.
4. **Item 4 — Unified Consistent `20`-Arm Roster (`Qwen2.5-7B` Regime A vs `Qwen3-8B` / `Llama-3.1-8B` Regime B), `Task Arithmetic` Inside Gate 2A, & Two-Gate (`6 + 14`) One-Look Protocol:**
   - Freezes `15` Regime-A `Qwen/Qwen2.5-7B` arms (`origin`, `instruct`, `coder`, `math`, `hyper_tangent_bf16`, 3 `INT8` variants, `task_arithmetic`, `ties_merging`, `dare_ties`, `naive_factor_avg`, and `ablation1..3`) + `5` zero-shot Regime-B `8B` arms (`Qwen3-8B` `origin` / `hyper_tangent_bf16` / `hyper_tangent_int8_qlora`, `Llama-3.1-8B` `origin` / `hyper_tangent_bf16`) = **`20` total arms**, all frozen in the master `pre_eval_freeze_manifest` BEFORE Gate 2A touches 1 sealed item.
   - **Gate 2A (`6` arms under `gate2a_claim.lock`, incl. `rega_qwen25_7b:task_arithmetic`):** Evaluates `("anchor:qwen25_7b_origin", "rega_qwen25_7b:task_arithmetic", "rega_qwen25_7b:hyper_tangent_bf16", "anchor:qwen3_8b_origin", "regb_qwen3_8b:hyper_tangent_bf16", "regb_qwen3_8b:hyper_tangent_int8_qlora")` once and decides `STOP` vs `PROCEED_TO_GATE_2B` (`rega_ht > max(origin, task_arithmetic)` AND `regb_qwen3_ht > qwen3_origin`).
   - **Gate 2B (`14` remaining disjoint arms under `gate2b_remaining14_claim.lock`):** Raises `RuntimeError("Gate 2B blocked: Gate 2A decision was STOP")` with `0` extra looks on `STOP`; on `PROCEED_TO_GATE_2B`, verifies identical `pre_eval_freeze_sha256` (`0` post-Gate-2A weight or `z*` updates permitted), evaluates only the `14` remaining arms, combines with the immutable Gate-2A `6`-arm receipt into the `20`-arm table (`max_sealed_looks_per_arm == 1`), and stamps `"analysis_conditioning": "conditional_two_gate_same_panel_post_gate2a_proceed"`.
5. **Item 5 — Chunked `2,097,152`-Elem Reload Finiteness, SHA-256, & Comparison (`<= 64 MiB` Live Resident Overhead):**
   - `_chunked_tensor_finiteness_sha256_and_max_abs_diff` streams `chunk_elems = 2_097_152` (`8 MiB` `FP32` per slice, `< 32 MiB` temporary tensors) via `safe_open.get_slice(key)` without full-tensor `.float()` casts or `.tobytes()` copies, sampling live CPU tensor storage via `_LiveCpuTensorPeakDispatchTracker(TorchDispatchMode)` + midpoint `measure_live_cpu_tensor_storage_bytes()` while `reloaded` is resident (`peak_reload_extra_bytes_above_bf16_model <= 64 MiB`).
6. **Item 6 — Exact Published Modal Pricing (`A100-80GB $0.000747/s`, `L40S $0.000553/s`) Programmatically Derived from Per-Worker Decorator Specs:**
   - `Stage2WorkerDecoratorSpec` & `STAGE2_FROZEN_WORKER_DECORATOR_SPECS` derive `BatchReservationSpec.upper_bound_usd` programmatically from Modal's published rates (`https://modal.com/pricing`: `A100-80GB = $0.000747/s = $2.6892/hr` -> `$2.9392/hr` all-in with `$0.25/hr` host allowance covering `2.0` cores + `19456 MiB` = `$0.246168/hr`; `L40S = $0.000553/s = $1.9908/hr` -> `$2.2408/hr` all-in; `CPU-4vCPU = $0.4000/hr` covering `4.0` cores + `8192 MiB` = `$0.252576/hr`), yielding **`$14.4836`** Gate 2A + **`$13.0008`** Gate 2B = **`$27.4844 <= $28.00`** (`$56.00 + $27.4844 = $83.4844 <= $100.00`, `$16.5156` buffer, `$0.00` current Stage-2 GPU authority).

---

## 2. Accepted `59`-Checkpoint `3B-8B` Census, Explicit `head_dim=128`, & `7` LOFO Folds

- **Accepted Census Invariants (`trunk_digest = 81f5ff537eb7bf453e402c8be8e1839ef5fa9b2cd4fdda7d82c32ae90ead1e0d`):** `59` ungated full-weight `3B-8B` checkpoints, `209` `.safetensors` shards, `19,041` verified tensor keys, `12,936` canonical linear projections (`0` descriptor saturation), `576` `Qwen3-4B` `head_dim = 128` attention projections (`(4096, 2560)`, `(1024, 2560)`, `(2560, 4096)`), `5` metadata-padded `index.json` repos disclosed, and `135` lineage edges + `5` external out-of-roster ancestor nodes across `7` transitive Union-Find LOFO components (`0` cross-fold edges, `0` latent splits).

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

## 3. All-59-Model VRAM (`<= 38.0 GiB` on `80 GiB` / `48 GiB`) & 3-Phase Live Host-RAM (`< 18.0 GiB`)

- **All-59-Model VRAM (`sensing: b=4, seq=512`; `eval: b=16, seq_len=2048`):** Worst-case `35.4385 GiB` on `allenai/OLMo-2-1124-7B` (`44.5615 GiB` headroom on `A100-80GB`; `12.5615 GiB` headroom on `L40S-48GB`).
- **Exact 3-Phase Live Host-RAM Accounting (1-to-1 with runtime defaults: `single_writer = 0.50 GiB`, `shared_4_writers = 2.00 GiB`, `peak_fp64_matrices = 6`, `peak_concurrent_full_models = 1`, `chunked_reload_extra_ceiling = 64 MiB`):**
  - `Qwen/Qwen3-8B` (`15.2564 GiB` `BF16`, largest matrix `[12288, 4096]` = `384.0 MiB` `FP64`): Phase 1 `16.3502 GiB`, Phase 2 `5.0312 GiB`, Phase 3 `15.8450 GiB` -> Peak **`16.3502 GiB < 18.0 GiB`**.
  - `Qwen/Qwen2.5-7B` (`14.1856 GiB` `BF16`, largest matrix `[18944, 3584]` = `518.0 MiB` `FP64`): Phase 1 `15.3117 GiB`, Phase 2 `5.9146 GiB`, Phase 3 `14.7740 GiB` -> Peak **`15.3117 GiB < 18.0 GiB`**.
  - `tiiuae/Falcon3-7B-Base` (`13.8908 GiB` `BF16`, largest matrix `[23040, 3072]` = `540.0 MiB` `FP64`): Phase 1 `15.0188 GiB`, Phase 2 `6.0596 GiB`, Phase 3 `14.4793 GiB` -> Peak **`15.0188 GiB < 18.0 GiB`**.
- **SVD Execution Attribution:** `currently_verified_execution_device = "cpu"`; `cuda_svd_timing_status = "prospective_estimate_pending_stage2_gpu_gate"`.
- **Accepted `INT8` Clamp Controls (`128 x 128`, `rank = 8`):** `0` clamps at `||Delta||/||W|| = 0.00`, `21` clamps at `0.01`, `50` clamps at `0.05`, and `916` clamps at `1.00`, with `0` clamps across all regimes for `QLoRA-stable` and `post-merge recalibrated INT8`.

---

## 4. Programmatic Published Modal Pricing 2-Gate Plan Inside Max's `$100.00` Cap (`$0.00` Current GPU Authority)

Pre-Stage-2 obligations baseline: `$46.93` current effective project obligations + `$7.35` Stage-1B `v1.8` + `$1.72` independent reviews reserve = **`$56.00`** (`$44.00` headroom inside Max's `$100.00` absolute project ceiling). Published Modal rates (`https://modal.com/pricing`): `A100-80GB = $0.000747/s = $2.6892/hr` (`+ $0.25/hr` host allowance = **`$2.9392/hr`** all-in), `L40S-48GB = $0.000553/s = $1.9908/hr` (`+ $0.25/hr` host allowance = **`$2.2408/hr`** all-in), `CPU-4vCPU = $0.4000/hr`, derived programmatically via `BatchReservationSpec(n_workers, decorated_timeout_sec, rate_usd_per_hr, container_overhead_sec=30.0)`:

| Gate & Wave | Tier (Published All-In Rate) | Workers (`cpu` / `mem`) | Timeout (`+30s`) | Projected Metered USD | Programmatic Reservation USD |
|---|---|---:|---:|---:|---:|
| **Gate 2A.1:** `gate2a_wave1_atlas_59_sensing_and_svd` | `A100-80GB` (`$2.9392/hr`) | `4` (`2.0c` / `19 GiB`) | `1770s` | $4.8203 | $5.8784 |
| **Gate 2A.2:** `gate2a_wave2_regime_a_fit_ta_merge_and_regime_b_transfer` | `A100-80GB` (`$2.9392/hr`) | `2` (`2.0c` / `19 GiB`) | `2670s` | $2.9392 | $4.4088 |
| **Gate 2A.3:** `gate2a_wave3_stage1_exact_repeated_panel_640_gen` | `L40S-48GB` (`$2.2408/hr`) | `3` (`2.0c` / `19 GiB`) | `2070s` | $2.0391 | $3.9214 |
| **Gate 2A.4:** `gate2a_wave4_cpu_judge_and_gate_decision` | `CPU-4vCPU` (`$0.4000/hr`) | `1` (`4.0c` / `8 GiB`) | `2445s` | $0.1400 | $0.2750 |
| **Gate 2A Subtotal (`59`-Node Atlas + `20`-Arm Master Freeze + `6`-Arm Gate-2A Look incl. `Task Arithmetic`)** | — | **10** | — | **$9.9386** | **$14.4836** |
| **Gate 2B.1:** `gate2b_wave1_remaining_lofo_ablations_and_merges` *(iff 2A PROCEED)* | `A100-80GB` (`$2.9392/hr`) | `4` (`2.0c` / `19 GiB`) | `1770s` | $4.0561 | $5.8784 |
| **Gate 2B.2:** `gate2b_wave2_remaining14_and_within8b_extended_gen` *(iff 2A PROCEED)* | `L40S-48GB` (`$2.2408/hr`) | `4` (`2.0c` / `19 GiB`) | `2670s` | $4.6833 | $6.7224 |
| **Gate 2B.3:** `gate2b_wave3_cpu_judge_and_sharded_export` *(iff 2A PROCEED)* | `CPU-4vCPU` (`$0.4000/hr`) | `2` (`4.0c` / `8 GiB`) | `1770s` | $0.2080 | $0.4000 |
| **Gate 2B Subtotal (Conditional Disjoint `14` Remaining Pre-Frozen Arms & Extended Suite)** | — | **10** | — | **$8.9474** | **$13.0008** |
| **Combined Stage-2 Ceiling (`$0.00` Current Stage-2 GPU Authority)** | — | **20** | — | **$18.8860** | **$27.4844 (`<= $28.00`)** |
| **All-Time Project Cumulative Worst-Case (`$56.00 + $27.4844 <= $100.00`)** | — | — | — | — | **$83.4844 (`$16.5156` buffer)** |

---

## 5. Exact Stage-1B (`2d420a4`) Repeated Panel (`STAGE1_EXACT_REPEATED_PANEL_SPEC`) & Unified `20`-Arm Roster

All cross-scale (`0.5B / 1.5B -> 4B -> 8B`) comparisons MUST pass row-by-row `verify_repeated_panel_cross_scale_eligibility` against `STAGE1_EXACT_REPEATED_PANEL_SPEC` (`0.25 x 4` equal-pillar composite across Coding, Science & Math, General Knowledge, and Knowledge-Work/IF):

| Sub-Benchmark (Pillar) | HF Dataset Repo | 40-Char Pinned Revision SHA | Config / Split Rule | Stage-1B Exact `max_new_tokens` | Secondary Within-`8B` Cap (`cross_scale = False`) |
|---|---|---|---|---:|---:|
| `LiveCodeBench-PublicIO-64` (Coding `1/3` x `0.25`) | `livecodebench/code_generation_lite` | `0fe84c3912ea0c4d4a78037083943e8f0c4dd505` | `test` (first 64 non-empty public I/O in 160) | `192` | `768` |
| `HumanEval-OfficialCheck-64` (Coding `1/3` x `0.25`) | `evalplus/humanevalplus` | `d32357cf319e50e9c8d8dab5ea876c72b0fd321b` | `test` (first 64, full EvalPlus `check`) | `192` | `512` |
| `MBPP-TestList-64` (Coding `1/3` x `0.25`) | `evalplus/mbppplus` | `b2d74c91837c3f2a20c1299ae98133cbe7cfa077` | `test` (first 64, `test_list + challenge_test_list`) | `192` | `512` |
| `TheoremQA-64` (Science/Math `1/3` x `0.25`) | `TIGER-Lab/TheoremQA` | `a340b1782960a712843aae3ed25f1e013cc008a5` | `test` (first 64) | `160` | `1024` |
| `MATH-500-64` (Science/Math `1/3` x `0.25`) | `HuggingFaceH4/MATH-500` | `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` | `test` (first 64) | `192` | `1024` |
| `GSM8K-64` (Science/Math `1/3` x `0.25`) | `openai/gsm8k` | `740312add88f781978c0658806c59bc2815b9866` | `main` / `test` (first 64) | `160` | `512` |
| `MMLU-Pro-64` (General Knowledge `1/2` x `0.25`) | `TIGER-Lab/MMLU-Pro` | `b189ec765aa7ed75c8acfea42df31fdae71f97be` | `test` (first 64) | `48` | `256` |
| `ARC-Challenge-64` (General Knowledge `1/2` x `0.25`) | `allenai/ai2_arc` | `210d026faf9955653af8916fad021475a3f00453` | `ARC-Challenge` / `test` (first 64) | `48` | `256` |
| `IFEval-64` (Knowledge-Work/IF `1/2` x `0.25`) | `google/IFEval` | `966cd89545d6b6acfd7638bc708b98261ca58e84` | `train` (first 64 fully supported in 200) | `192` | `768` |
| `BBH-64` (Knowledge-Work/IF `1/2` x `0.25`) | `SaylorTwift/bbh` | `b5306be6f827cfafbb545ff5a51f96916029b0fd` | `test`: `32` `boolean_expressions` + `32` `logical_deduction_three_objects` | `64` | `512` |
