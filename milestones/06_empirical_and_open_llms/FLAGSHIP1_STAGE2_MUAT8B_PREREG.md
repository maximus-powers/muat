# Flagship 1 Stage-2 (`MUAT-8B` Frontier Generalist) Pre-Registration & Prep Specification (`v1.4`)

**Status:** CPU-Only Stage-2 Prep & `v1.4` Astra Remediation + Stage-1 `IFEval` Parity COMPLETE (`HARD $0 GPU GATE`) — Stage-2 `> 2.0B` GPU execution remains strictly held (`$0.00` GPU authority) until Flagship 1 Stage-1B completes AND Max & Astra explicitly release Gate-2A GPU execution.

**Study ID:** `flagship1_stage2_8b_prep` (CPU-Only Prep Sub-Cap: `$0.60`, `timeout = 240s`, `$0.030000` worst-case CPU reservation)  
**Phase-1A Cross-Reference SHA-256:** `c4726c2b56df1bb4b0350a17f89b4b7568795de3e35ff0f60bcf88cb91cd92b4`  
**Frozen Historical `v1.0` Manifest (`flagship1_stage2_8b_manifest_v1.json`) SHA-256:** `396aedc7aba8ccd02e5852ef679fbf3caa639e7908e5641ecb5589e4d5411f21` (preserved byte-for-byte; `v1.0` App ID: `ap-vdQnxuoqKjMgYuLfL3Fcub`)  
**Frozen Historical `v1.0` CPU Receipt (`flagship1_stage2_8b_cpu_receipt_v1.json`) SHA-256:** `8cc3d2d2e2cdee805c969963e0793c7d9768fe5289b015f93014fe3ef77e5824` (preserved byte-for-byte)  
**Frozen Accepted `v1.1` Manifest (`flagship1_stage2_8b_manifest_v1_1.json`) SHA-256:** `8854eda15786bbf1f7d4e8d12e161f4a5c9a8fe3b54e11894f805511d8d0a269` (preserved byte-for-byte; `v1.1` App ID: `ap-W2kC4ZCphyfznbXKsqhMPs`; Astra Acceptance App ID: `ap-ejG6iYlUSoGvOa0dt9E9q2`; Accepted Census `trunk_digest`: `81f5ff537eb7bf453e402c8be8e1839ef5fa9b2cd4fdda7d82c32ae90ead1e0d`)  
**Frozen Accepted `v1.1` CPU Receipt (`flagship1_stage2_8b_cpu_receipt_v1_1.json`) SHA-256:** `62bf6f86ccf79d09d5ea2ba907f557d157b7d4b63ef2a9a83a14d92d817e2127` (preserved byte-for-byte)  
**Frozen Historical `v1.2` Manifest (`flagship1_stage2_8b_manifest_v1_2.json`) SHA-256:** `da4b2634488d320fb90d6ad203782e1b75616f6f3893931e3eae32336ee91a1f` (preserved byte-for-byte; `v1.2` App ID: `ap-TwQcnyMdj7jdEgcx8A4bSs`; Astra `v1.2` Replay App ID: `ap-KB96TFSntz6P6OiZlFuZaH`)  
**Frozen Historical `v1.2` CPU Receipt (`flagship1_stage2_8b_cpu_receipt_v1_2.json`) SHA-256:** `8790cc313ccbc8d97ffa468457cbb70efd87041f27bc25b2c18e0e2fc0958e3b` (preserved byte-for-byte)  
**Frozen Historical `v1.3` Manifest (`flagship1_stage2_8b_manifest_v1_3.json`) SHA-256:** `fd8c69644fbdd4670730f9b68ab427b334756a30c1b8a13516e38de2ee810091` (preserved byte-for-byte; `v1.3` App ID: `ap-MJMKkTunDWITnREWLIs7w5`)  
**Frozen Historical `v1.3` CPU Receipt (`flagship1_stage2_8b_cpu_receipt_v1_3.json`) SHA-256:** `bd2ebcc57fcb1ac4f51acbea39c1fad0cb30cccdf31497216f84f504ccaf337d` (preserved byte-for-byte)  
**Active `v1.4` Manifest (`flagship1_stage2_8b_manifest_v1_4.json`) SHA-256:** `020c22f338ad19717aaf0c97630539bc1c4da234ce2130a3c38c7e4e0d2ce600`  
**Active `v1.4` CPU Receipt (`flagship1_stage2_8b_cpu_receipt_v1_4.json`) SHA-256:** `195c1aebcd66132fbf41c7fdee37880a48a3c95ac3a08f8de59a5699aa335f2b` (`v1.4` Modal CPU App ID: `ap-t3HIp2ow9K2lGLSLFBGIuA`; prior `v1.4` CPU App IDs: `ap-I0WkGR9hR1HsZbGM4ABaff`, `ap-sEZbDeze30YEjKNGNxhpxa`, `ap-XhCRzZp6HdnIMcyhBBPGsW`, `ap-J93IdlwbLYCONBFkRiXVJI`, `ap-TYZmakMb8a8mXCG8Wk4h3g`; `0` GPUs, `0` Hub HTTP re-crawl requests, `54` pytest tests passed with `-W error::RuntimeWarning`, `F1..F8 = 0.1834s < 0.50s < 1.0s`)

---

## 1. Scope, Strict `$0` GPU Gate, & `v1.4` Astra Remediation + Stage-1 `IFEval` Parity Summary

This `v1.4` specification preserves 100% byte-for-byte all 8 historical `v1.0`–`v1.3` JSON artifacts, the Astra-accepted `59`-model / `209`-shard / `19,041`-tensor / `12,936`-projection census (`trunk_digest = 81f5ff537eb7bf453e402c8be8e1839ef5fa9b2cd4fdda7d82c32ae90ead1e0d`), the `35.4385 GiB` VRAM envelope, and the `0 / 21 / 50 / 916` `INT8` clamp controls, while closing all 5 `v1.3` Astra hold findings plus the Stage-1 vs Stage-2 `IFEval` scorer parity gap and explicit Modal image `harness/*.py` packaging:

1. **Finding 1 — Canonical Row Serialization & Digests Binding Option Domain, `num_choices`, `prefix_code`, Test Payload, & Prompt Rendering:**
   - `canonicalize_stage2_eval_row` & `resolve_and_verify_canonical_option_layout` serialize all prompt-side and scorer-side inputs (`item_id`, `canonical_index`, `pillar`, `sub_benchmark`, `prompt`, rendered prompt & chat-template rendering policy, explicit ordered uppercase `option_domain` + `num_choices == len(option_domain)`, `prefix_code`, canonical `test_payload`, and `gold_target`).
   - Fails closed on any option-layout disagreement across `len(options)` / `len(choices)`, rendered choice markers `(A)...` in `prompt`, `num_choices`, `option_domain`, benchmark-specific allowed domains (`MMLU-Pro-64` `4..10`, `GPQA-Diamond-64` `4`, `ARC-Challenge-64` `3..5`), and `gold_target in option_domain`.
   - Binds both `sealed_panel_public_sha256` (zero `gold_target` reads) and `sealed_panel_sha256` (`gold_test_payload_sha256`) into `Freeze-2A`, `Freeze-2B`, durable state locks, cache keys, and `claim_identity_sha256` (`10`-choice vs `4`-choice `MMLU-Pro-64::000` panels produce strictly distinct digests and never cross-hit cache).
2. **Finding 2 — Two-Phase Cryptographically Chained Pre-Eval Freeze (`Freeze-2A -> Gate-2A -> Freeze-2B -> Gate-2B`), Single Durable Study-Locked State Machine, Zero Pre-Validation `gold_target` Reads, & Real Live Tensor Materialization:**
   - **Predeclared Two-Phase Chained Freeze Lifecycle:**
     * **Before Look 1 (`Gate 2A`):** `Freeze-2A` (`build_freeze_2a_manifest`) seals the full 20-arm roster, immutable deterministic recipe/hyperparameter/seed/backbone digests (`STAGE2_CANONICAL_20_ARM_RECIPES`) for **all 20 arms** (`0` post-2A recipe/hyperparameter degrees of freedom on the 14 deferred Gate-2B arms), all 4 real on-disk role module source SHA-256s (`muat_builder`, `matched_baseline_challenger`, `sealed_evaluator`, `stage2_modal_driver`), public/sealed panel digests, and **real materialized live weight digests (`live_weight_sha256`)** computed from actual parameter tensors / `.safetensors` shard bytes (`key, dtype, shape, raw_bytes_sha256`) for the 6 Gate-2A arms (`build_live_arm_weights_map` is removed from production).
     * **Conditional Look 2 (`Gate 2B`, iff `Gate 2A` persists `PROCEED_TO_GATE_2B` on disk):** Wave-3B executes the exact `Freeze-2A`-locked recipes to materialize the 14 disjoint Gate-2B arms, and `Freeze-2B` (`build_freeze_2b_manifest`, which embeds `parent_freeze_2a_sha256`, `gate_2a_receipt_sha256`, and `gate_2a_claim_sha256` before computing `freeze_2b_sha256` and re-verifies the on-disk parent `Gate-2A` receipt & claim digest on resume) verifies every Gate-2B arm's recipe digest matches `Freeze-2A` and hashes real materialized live weights for all 14 Gate-2B arms before scoring strictly the 14 disjoint Gate-2B arms.
   - **Single Durable Mutually Exclusive State Machine:** Maintains one `fcntl.flock` + atomic `os.replace` state file (`stage2_durable_two_gate_state.json`) keyed to `(study_id, sealed_panel_public_sha256)` with legal transitions `UNINITIALIZED -> GATE_2A_LOCKED_IN_FLIGHT -> (GATE_2A_TERMINAL_STOP | GATE_2A_PROCEED) -> GATE_2B_LOCKED_IN_FLIGHT -> GATE_2B_TERMINAL_COMPLETE`. Flat 20-arm production bypass is refused unconditionally, and `GATE_2A_TERMINAL_STOP` permanently blocks `Gate 2B`, `Freeze-2B`, flat 20-arm grading, and `Gate 2A` re-grading across all guard instances, `claim_slot`s, and `gate_id`s.
   - **Strict Zero-`gold_target`-Touch Ordering:** `(a)` acquire state lock & verify legal state / parent receipt -> `(b)` verify 4 real role file SHA-256s, public row digests, option layouts, real materialized parameter tensor digests, and finalized response digests -> `(c)` persist durable look consumption (`looks_consumed += 1`) and response digests -> `(d)` only then touch `gold_target` / `test_payload` to score (`CountingRowDict` spy logs `0` `gold_target` reads on all pre-scoring rejections).
3. **Finding 3 — Canonical Ordered Stage-1 (`2d420a4`) 640-Row Schema Adapter, Explicit `test_code` + `prefix_code` Parser, & Per-Item Subprocess Isolation:**
   - `adapt_stage1_eval_bundle_to_stage2_panel` adapts Stage-1's ordered 640-row `eval_items_640` schema (`BBH-64:0..63`, `ground_truth`, `correct_letter`, `target`, `prefix_code`, `coding_harness={"sub_benchmark", "test_code"}` / `{"io_cases"}`, `instruction_id_list`/`kwargs_list`, and base vs instruct `enable_thinking=False` chat-template rendering), failing closed on row-order swaps (`ordered_640_item_ids_sha256`) or prompt substitutions (`sealed_panel_public_sha256`).
   - `parse_and_validate_canonical_coding_test_payload` & `assemble_candidate_code_with_prefix` explicitly parse `test_code` (`check(entry_point)` and `assert ...`), `assertions`, and `stdin_stdout_cases`, failing closed (`ValueError`) on empty I/O cases, empty/uncalled `test_code`, or unknown schemas (`'pass'` and `'def solve(x): return 5'` score `0.0` on both `test_code` and `assertions`).
   - `_execute_single_coding_item_subprocess` executes each coding item in its own isolated `python -I` OS subprocess with `socket` disabled, `stdout`/`stderr` redirected away from a per-item `verdict.json` file, and process-group cleanup (`print(...)` or crashes in item `i` never affect item `j`).
4. **Finding 4 & Mid-Turn Stage-1 `IFEval` Parity — Internal Frozen Binary `{0, 1}` Grader Bundle & Exact `langdetect==1.0.9` Parity:**
   - Removes external `coding_grader` / callback parameters from all production contracts and gate entrypoints; `STAGE2_GRADER_BUNDLE_SHA256` binds all transitive grader helpers, schema adapters, choice extractors, subprocess runner script, timeout constants, and `IFEval` tables + `langdetect==1.0.9` runtime version fingerprint.
   - `validate_strict_binary_item_score` enforces strict binary `{0, 1}` (`0.0` or `1.0`) item verdicts across all 640 items (`0.5`, `0.75`, `-1`, `2`, `NaN`, `Inf` fail closed).
   - Mirrors Stage-1 (`2d420a4`) `IFEval` language & constraint rules 100% (`langdetect==1.0.9` pinned in the Modal image with `DetectorFactory.seed = 0`, Bengali `[\u0980-\u09ff]` -> `"bn"`, Persian `[پچژگ]` -> `"fa"` vs `"ar"`, and empty `""` passing `"punctuation:no_comma"`).
5. **Finding 5 — `24 GiB` (`24576 MiB`) Stage-2 CPU Judge/Export Worker (`$0.380448/hr <= $0.40/hr`), Preserved `FP32` Rotary Buffers, Refreshed `$47.868889` Ledger Snapshot, & Exact Host-RAM Table:**
   - Preserves `FP32` rotary buffers (`inv_freq` / cos-sin caches) during `BF16` parameter reload (`verify_rotary_buffers_preserved_fp32` rejects whole-model `.to(bfloat16)` rotary downcast fail-closed).
   - Upgrades planned Stage-2 CPU judge/export workers (`Gate 2A.4` & `Gate 2B.3`) from `8 GiB` to **`24 GiB` (`24576 MiB`, `4.0` CPU cores)** (`14.7737 / 15.8450 GiB` reload fits with `> 8 GiB` headroom; Modal live published rate `4 cores + 24 GiB = $0.380448/hr <= $0.4000/hr` conservative reservation rate, preserving `$14.4836 + $13.0008 = $27.4844`).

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

## 3. All-59-Model VRAM (`<= 38.0 GiB` on `80 GiB` / `48 GiB`) & 3-Phase Live Host-RAM (`< 18.0 GiB` in `24 GiB` Export Worker)

- **All-59-Model VRAM (`sensing: b=4, seq=512`; `eval: b=16, seq_len=2048`):** Worst-case `35.4385 GiB` on `allenai/OLMo-2-1124-7B` (`44.5615 GiB` headroom on `A100-80GB`; `12.5615 GiB` headroom on `L40S-48GB`).
- **Exact 3-Phase Live Host-RAM Accounting (matching `flagship1_stage2_8b_manifest_v1_4.json` 1-to-1; `single_writer = 0.50 GiB`, `shared_4_writers = 2.00 GiB`, `peak_fp64_matrices = 6`, `peak_concurrent_full_models = 1`, `chunked_reload_extra_ceiling = 64 MiB`, `24 GiB` / `24576 MiB` CPU export worker):**

| Representative Checkpoint | `BF16` Model Weights | Largest Linear Matrix (`FP64` Slab) | Phase 1: Single-Trunk Stream (`GiB`) | Phase 2: 4-Writer Merge + SVD (`GiB`) | Phase 3: Chunked `BF16` Reload (`GiB`) | Peak Streamed Host RAM (`< 18.0 GiB`) |
|---|---:|---|---:|---:|---:|---:|
| `Qwen/Qwen3-8B` | `15.2564 GiB` | `[12288, 4096]` (`384.0 MiB`) | `16.3502` | `5.0312` | `15.8450` | **`16.3502 GiB`** |
| `Qwen/Qwen2.5-7B` | `14.1856 GiB` | `[18944, 3584]` (`518.0 MiB`) | `15.3117` | `5.9146` | **`14.7737`** | **`15.3117 GiB`** |
| `tiiuae/Falcon3-7B-Base` (`Falcon3-7B`) | `13.8908 GiB` | `[23040, 3072]` (`540.0 MiB`) | **`15.0189`** | `6.0596` | **`14.4720`** | **`15.0189 GiB`** |

- **SVD Execution Attribution:** `currently_verified_execution_device = "cpu"`; `cuda_svd_timing_status = "prospective_estimate_pending_stage2_gpu_gate"`.
- **Accepted `INT8` Clamp Controls (`128 x 128`, `rank = 8`):** `0` clamps at `||Delta||/||W|| = 0.00`, `21` clamps at `0.01`, `50` clamps at `0.05`, and `916` clamps at `1.00`, with `0` clamps across all regimes for `QLoRA-stable` and `post-merge recalibrated INT8`.

---

## 4. Programmatic Published Modal Pricing 2-Gate Plan Inside Max's `$100.00` Cap (`$0.00` Current GPU Authority)

Refreshed pre-Stage-2 ledger snapshot: **`$47.868889`** current effective project obligations (`flagship1_stage2_8b_prep = $0.520715 / $0.600000` prior to `v1.4` verification, under the active `$50.00` `ProjectBillingGuard`, with Max's approved `$100.00` project ceiling authorization taking effect for Stage-2 once Stage-1B completes and Max + Astra approve Stage-2 GPU release) + `$7.35` Stage-1B `v1.8` reservation + `$0.781111` independent reviews reserve = **`$56.00`** (`$44.00` headroom inside Max's `$100.00` Stage-2 project ceiling). Published Modal rates (`https://modal.com/pricing`): `A100-80GB = $0.000747/s = $2.6892/hr` (`+ $0.25/hr` host allowance = **`$2.9392/hr`** all-in), `L40S-48GB = $0.000553/s = $1.9908/hr` (`+ $0.25/hr` host allowance = **`$2.2408/hr`** all-in), and `CPU-4vCPU (24 GiB) = $0.380448/hr` live published rate (`4 * $0.0000131/s + 24 * $0.00000222/s = $0.00010568/s = $0.380448/hr <= $0.4000/hr` conservative reservation rate), derived programmatically via `BatchReservationSpec(n_workers, decorated_timeout_sec, rate_usd_per_hr, container_overhead_sec=30.0)`:

| Gate & Wave | Tier (Published All-In Rate) | Workers (`cpu` / `mem`) | Timeout (`+30s`) | Projected Metered USD | Programmatic Reservation USD |
|---|---|---:|---:|---:|---:|
| **Gate 2A.1:** `gate2a_wave1_atlas_59_sensing_and_svd` | `A100-80GB` (`$2.9392/hr`) | `4` (`2.0c` / `19 GiB`) | `1770s` | $4.8203 | $5.8784 |
| **Gate 2A.2:** `gate2a_wave2_regime_a_fit_ta_merge_and_regime_b_transfer` | `A100-80GB` (`$2.9392/hr`) | `2` (`2.0c` / `19 GiB`) | `2670s` | $2.9392 | $4.4088 |
| **Gate 2A.3:** `gate2a_wave3_stage1_exact_repeated_panel_640_gen` | `L40S-48GB` (`$2.2408/hr`) | `3` (`2.0c` / `19 GiB`) | `2070s` | $2.0391 | $3.9214 |
| **Gate 2A.4:** `gate2a_wave4_cpu_judge_and_gate_decision` | `CPU-4vCPU` (`$0.380448/hr <= $0.4000/hr`) | `1` (`4.0c` / **`24 GiB`**) | `2445s` | $0.1400 | $0.2750 |
| **Gate 2A Subtotal (`59`-Node Atlas + `Freeze-2A` `20`-Recipe / `6`-Live-Arm Seal + `6`-Arm Gate-2A Look)** | — | **10** | — | **$9.9386** | **$14.4836** |
| **Gate 2B.1:** `gate2b_wave1_remaining_lofo_ablations_and_merges` *(iff 2A PROCEED)* | `A100-80GB` (`$2.9392/hr`) | `4` (`2.0c` / `19 GiB`) | `1770s` | $4.0561 | $5.8784 |
| **Gate 2B.2:** `gate2b_wave2_remaining14_and_within8b_extended_gen` *(iff 2A PROCEED)* | `L40S-48GB` (`$2.2408/hr`) | `4` (`2.0c` / `19 GiB`) | `2670s` | $4.6833 | $6.7224 |
| **Gate 2B.3:** `gate2b_wave3_cpu_judge_and_sharded_export` *(iff 2A PROCEED)* | `CPU-4vCPU` (`$0.380448/hr <= $0.4000/hr`) | `2` (`4.0c` / **`24 GiB`**) | `1770s` | $0.2080 | $0.4000 |
| **Gate 2B Subtotal (Chained `Freeze-2B` `14`-Live-Arm Seal + Disjoint `14` Remaining Arms & `24 GiB` Export)** | — | **10** | — | **$8.9474** | **$13.0008** |
| **Combined Stage-2 Ceiling (`$0.00` Current Stage-2 GPU Authority)** | — | **20** | — | **$18.8860** | **$27.4844 (`<= $28.00`)** |
| **All-Time Project Cumulative Worst-Case (`$56.00 + $27.4844 <= $100.00`)** | — | — | — | — | **$83.4844 (`$16.5156` buffer)** |

---

## 5. Exact Stage-1B (`2d420a4`) Repeated Panel (`STAGE1_EXACT_REPEATED_PANEL_SPEC`) & Unified `20`-Arm Roster

All cross-scale (`0.5B / 1.5B -> 4B -> 8B`) comparisons MUST pass `adapt_stage1_eval_bundle_to_stage2_panel` & row-by-row `verify_repeated_panel_cross_scale_eligibility` against `STAGE1_EXACT_REPEATED_PANEL_SPEC` (`0.25 x 4` equal-pillar composite across Coding, Science & Math, General Knowledge, and Knowledge-Work/IF, graded exclusively by the internal frozen binary `{0, 1}` grader bundle `STAGE2_GRADER_BUNDLE_SHA256` with `langdetect==1.0.9`):

| Sub-Benchmark (Pillar) | HF Dataset Repo | 40-Char Pinned Revision SHA | Config / Split Rule | Stage-1B Exact `max_new_tokens` | Secondary Within-`8B` Cap (`cross_scale = False`) |
|---|---|---|---|---:|---:|
| `LiveCodeBench-PublicIO-64` (Coding `1/3` x `0.25`) | `livecodebench/code_generation_lite` | `0fe84c3912ea0c4d4a78037083943e8f0c4dd505` | `test` (first 64 non-empty public I/O in 160) | `192` | `768` |
| `HumanEval-OfficialCheck-64` (Coding `1/3` x `0.25`) | `evalplus/humanevalplus` | `d32357cf319e50e9c8d8dab5ea876c72b0fd321b` | `test` (first 64, `prefix_code` + full EvalPlus `check`) | `192` | `512` |
| `MBPP-TestList-64` (Coding `1/3` x `0.25`) | `evalplus/mbppplus` | `b2d74c91837c3f2a20c1299ae98133cbe7cfa077` | `test` (first 64, `test_list + challenge_test_list`) | `192` | `512` |
| `TheoremQA-64` (Science/Math `1/3` x `0.25`) | `TIGER-Lab/TheoremQA` | `a340b1782960a712843aae3ed25f1e013cc008a5` | `test` (first 64) | `160` | `1024` |
| `MATH-500-64` (Science/Math `1/3` x `0.25`) | `HuggingFaceH4/MATH-500` | `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` | `test` (first 64) | `192` | `1024` |
| `GSM8K-64` (Science/Math `1/3` x `0.25`) | `openai/gsm8k` | `740312add88f781978c0658806c59bc2815b9866` | `main` / `test` (first 64) | `160` | `512` |
| `MMLU-Pro-64` (General Knowledge `1/2` x `0.25`) | `TIGER-Lab/MMLU-Pro` | `b189ec765aa7ed75c8acfea42df31fdae71f97be` | `test` (first 64, explicit `option_domain` `4..10`) | `48` | `256` |
| `ARC-Challenge-64` (General Knowledge `1/2` x `0.25`) | `allenai/ai2_arc` | `210d026faf9955653af8916fad021475a3f00453` | `ARC-Challenge` / `test` (first 64, explicit `option_domain` `3..5`) | `48` | `256` |
| `IFEval-64` (Knowledge-Work/IF `1/2` x `0.25`) | `google/IFEval` | `966cd89545d6b6acfd7638bc708b98261ca58e84` | `train` (first 64 supported in 200; `langdetect==1.0.9`) | `192` | `768` |
| `BBH-64` (Knowledge-Work/IF `1/2` x `0.25`) | `SaylorTwift/bbh` | `b5306be6f827cfafbb545ff5a51f96916029b0fd` | `test`: `32` `boolean_expressions` + `32` `logical_deduction_three_objects` (`BBH-64:0..63`) | `64` | `512` |
