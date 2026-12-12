# Flagship 1 Stage-2 (`MUAT-8B` Frontier Generalist) Pre-Registration & Prep Specification (`v1.2`)

**Status:** CPU-Only Stage-2 Prep & `v1.2` Astra Remediation COMPLETE (`HARD $0 GPU GATE`) — Stage-2 `> 2.0B` GPU execution remains strictly held (`$0.00` GPU authority) until Flagship 1 Stage-1B completes AND Max & Astra explicitly release Gate-2A GPU execution.

**Study ID:** `flagship1_stage2_8b_prep` (CPU-Only Prep Sub-Cap: `$0.40`, `timeout = 240s`, `$0.030000` worst-case CPU reservation)  
**Phase-1A Cross-Reference SHA-256:** `c4726c2b56df1bb4b0350a17f89b4b7568795de3e35ff0f60bcf88cb91cd92b4`  
**Frozen Historical `v1.0` Manifest (`flagship1_stage2_8b_manifest_v1.json`) SHA-256:** `396aedc7aba8ccd02e5852ef679fbf3caa639e7908e5641ecb5589e4d5411f21` (preserved byte-for-byte; `v1.0` App ID: `ap-vdQnxuoqKjMgYuLfL3Fcub`)  
**Frozen Historical `v1.0` CPU Receipt (`flagship1_stage2_8b_cpu_receipt_v1.json`) SHA-256:** `8cc3d2d2e2cdee805c969963e0793c7d9768fe5289b015f93014fe3ef77e5824` (preserved byte-for-byte)  
**Frozen Accepted `v1.1` Manifest (`flagship1_stage2_8b_manifest_v1_1.json`) SHA-256:** `8854eda15786bbf1f7d4e8d12e161f4a5c9a8fe3b54e11894f805511d8d0a269` (preserved byte-for-byte; `v1.1` App ID: `ap-W2kC4ZCphyfznbXKsqhMPs`; Astra Acceptance App ID: `ap-ejG6iYlUSoGvOa0dt9E9q2`; Accepted Census `trunk_digest`: `81f5ff537eb7bf453e402c8be8e1839ef5fa9b2cd4fdda7d82c32ae90ead1e0d`)  
**Frozen Accepted `v1.1` CPU Receipt (`flagship1_stage2_8b_cpu_receipt_v1_1.json`) SHA-256:** `62bf6f86ccf79d09d5ea2ba907f557d157b7d4b63ef2a9a83a14d92d817e2127` (preserved byte-for-byte)  
**Active `v1.2` Manifest (`flagship1_stage2_8b_manifest_v1_2.json`) SHA-256:** `da4b2634488d320fb90d6ad203782e1b75616f6f3893931e3eae32336ee91a1f`  
**Active `v1.2` CPU Receipt (`flagship1_stage2_8b_cpu_receipt_v1_2.json`) SHA-256:** `8790cc313ccbc8d97ffa468457cbb70efd87041f27bc25b2c18e0e2fc0958e3b` (`v1.2` Modal CPU App ID: `ap-TwQcnyMdj7jdEgcx8A4bSs`, `0` GPUs, `0` Hub HTTP re-crawl requests, `37` pytest tests passed with `-W error::RuntimeWarning`, `F1..F8 = 0.5637s < 1.0s`)

---

## 1. Scope, Strict `$0` GPU Gate, & `v1.2` Astra Items 1–5 Closure Summary

This `v1.2` specification preserves 100% of the Astra-accepted `59`-model / `209`-shard / `19,041`-tensor / `12,936`-projection census (`trunk_digest = 81f5ff537eb7bf453e402c8be8e1839ef5fa9b2cd4fdda7d82c32ae90ead1e0d`), the `35.4385 GiB` VRAM envelope, and the `0 / 21 / 50 / 916` `INT8` clamp controls, while closing all 5 `v1.2` harness and budget findings (`Items 1–5`):

1. **Item 1 — Strict Gold Isolation, Prompt-Only `PromptOnlyEvalRequest`, Single `max_new_tokens` Schema, Full Gold Digest, & Real Tokenizer `<= 1024` Prompt Check:**
   - `run_exact_cap_bucketed_generation` passes immutable `PromptOnlyEvalRequest(Mapping[str, Any])` (`frozen=True, slots=True`) instances containing **ONLY** `("item_id", "sub_benchmark", "prompt", "prompt_sha256", "max_new_tokens")` — **ZERO** `gold_target`, `executable_tests`, `ifeval_instruction_ids`, `ifeval_kwargs`, or reference fields.
   - Every callback output and shard row MUST explicitly supply `(item_id, sub_benchmark, prompt_sha256, max_new_tokens, response_text, actual_generated_tokens)`. `sha256(frozen_row["prompt"].encode("utf-8"))` is recomputed directly from the frozen schedule and verified against BOTH `frozen_row["prompt_sha256"]` and `submitted_row["prompt_sha256"]`. `max_new_tokens` is the single canonical generation cap field (any optional `declared_cap` alias MUST equal `max_new_tokens` fail-closed).
   - `compute_gold_test_payload_sha256` serializes and hashes `(item_id, sub_benchmark, gold_target, executable_tests, ifeval_instruction_ids, ifeval_kwargs)` plus dataset provenance across all `640` items.
   - `verify_eval_bank_tokenizer_prompt_lengths` requires a real tokenizer / `.encode(prompt, add_special_tokens=False)` callable and enforces `1 <= len(token_ids) <= 1024` on actual token IDs (no word/char heuristics).
2. **Item 2 — Cross-Shard Arm-Weight Binding, Mandatory Coding Grader, Monotonic Partitions, & Immutable Atomic File-Backed Consume-Once Receipts:**
   - `validate_pre_judge_eval_shards` enforces `shard["arm_id"] == outer_arm_id`, `shard["arm_weights_sha256"] == freeze_manifest["arms"][outer_arm_id]["weights_sha256"]`, identical non-empty 64-hex `(pre_eval_freeze_sha256, fit_bank_sha256, eval_bank_sha256, gold_test_payload_sha256, grader_version_sha256)`, and identical valid `shard_role` across all shards and all `20` arms.
   - Whenever coding sub-benchmarks (`LiveCodeBench-PublicIO-64`, `HumanEval-OfficialCheck-64`, `MBPP-TestList-64`) are present, `coding_grader=None` raises `ValueError` **before** consuming a sealed look (`authorized_sealed_looks == 0`). Shard rows must form strictly monotonic, non-overlapping partitions of the `640`-item schedule prior to canonical `item_id` realignment.
   - `Stage2EvalSplitAccessGuard` caches results **only** as canonical UTF-8 JSON bytes (`_cached_receipt_bytes: bytes` + `_cached_receipt_sha256: str`), re-verifies SHA-256 and deserializes a fresh `json.loads(...)` copy on every return, and acquires an atomic cross-process `os.open(claim_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)` lockfile when `claim_dir` is supplied.
3. **Item 3 — Exact Stage-1B (`2d420a4`) Repeated Panel vs Separate Within-`8B` Extended-Cap Panel:**
   - `STAGE1_EXACT_REPEATED_PANEL_SPEC` mirrors `2d420a4aedc02c47a8323f0eb3c9c655c08ce703:milestones/scripts/modal_flagship1_hyper_decoder.py` (`L5126–5523, L5816–5863`) 100%: exact `10` dataset repos (including `evalplus/humanevalplus` and `evalplus/mbppplus`), exact `10` 40-char commit SHAs, exact split rules (including `SaylorTwift/bbh` `32` `boolean_expressions` + `32` `logical_deduction_three_objects`), prompt builders, grader rules, and exact `10` `max_new_tokens` caps (`[192, 192, 192, 160, 192, 160, 48, 48, 192, 64]`). All cross-scale (`0.5B / 1.5B -> 4B -> 8B`) comparisons MUST use `STAGE1_EXACT_REPEATED_PANEL_SPEC` (`cross_scale_comparison_permitted = True`).
   - Longer-cap (`seq_len = 2048`, caps `256..1024`) generation is strictly isolated in `STAGE2_WITHIN_8B_EXTENDED_CAP_SPEC` (`cross_scale_comparison_permitted = False`, rejected fail-closed for cross-scale claims by `verify_panel_cross_scale_eligibility`).
4. **Item 4 — Shared `2.00 GiB` Writer Buffer Cap, Sequential `<= 6` `FP64`-Matrix Merges, Zero-Dual-Model Reload, & Honest Prospective CUDA SVD Attribution:**
   - `StreamedSafetensorsShardWriter` defaults to `512 MiB` (`0.50 GiB`) and `SharedShardWriterMemoryBudget` hard-caps `4` concurrent merge writers at `4 x 0.50 = 2.00 GiB` total (rejecting oversized allocations fail-closed).
   - `_emit_single_key_four_arms_sequential` runs `Task Arithmetic`, `TIES`, `DARE-TIES`, and `Naive Factor Avg` sequentially in place without `torch.stack`, keeping peak concurrent `FP64` matrices `<= 6` (`w0_64 + 2 specialist deltas + 3 active working matrices`).
   - Exact 3-phase live host RAM (`phase1_single_trunk_conversion_gib`, `phase2_four_writer_streamed_merge_and_svd_gib`, `phase3_streamed_reload_verify_gib`) stays strictly `< 18.0 GiB` across all `59` models (worst-case `16.3502 GiB` on `Qwen/Qwen3-8B` `[12288, 4096]`; `15.3117 GiB` on `Qwen/Qwen2.5-7B` `[18944, 3584]`).
   - `export_and_verify_standalone_sharded_bf16_checkpoint` captures `src_ids`, `source_logits` (`[1, 23, V]`), and per-tensor `(shape, dtype, sha256)` BEFORE freeing `source_model` (`del source_model; gc.collect()`), ensuring `peak_concurrent_full_models == 1`.
   - Single-matrix `FP64` SVD routes via `svd_device = "auto"`, with `currently_verified_execution_device = "cpu"` and `cuda_svd_timing_status = "prospective_estimate_pending_stage2_gpu_gate"` disclosed across manifest, receipt, and preregistration.
5. **Item 5 — Mandatory Safetensors Byte-Digests, Unconditional `23`-Token Reload Parity, & Funded 2-Gate Within-`$100.00` Budget Plan:**
   - `validate_sharded_safetensors_index` (and every scratch/exported shard consumer) requires and verifies `expected_index_sha256` and `expected_shard_sha256_by_filename` (catching any `+1` value perturbation immediately).
   - `verify_exported_sharded_bf16_reload` unconditionally enforces `rel_ids.shape == src_ids.shape` (`[1, 23]`) AND `torch.equal(rel_ids, src_ids)` (rejecting `23 -> 22` token-shortening drift with `ValueError`) and computes `reloaded_model(rel_ids).logits` parity `<= 1e-5`.
   - Replaces the unfunded `$55.25 / $55.81` monolithic table with a **2-Gate Funded Stage-2 `A100-80GB` / `L40S-48GB` Plan** (`Gate 2A = $13.75` + `Gate 2B = $12.50` = **`$26.25`** hard reservation ceiling -> `$56.00 + $26.25 = $82.25 <= $100.00` all-time project cap, `$17.75` remaining buffer, `$0.00` current Stage-2 GPU authority).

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
- **Exact 3-Phase Live Host-RAM Accounting (1-to-1 with runtime defaults: `single_writer = 0.50 GiB`, `shared_4_writers = 2.00 GiB`, `peak_fp64_matrices = 6`, `peak_concurrent_full_models = 1`):**
  - `Qwen/Qwen3-8B` (largest matrix `[12288, 4096]`, `384.0 MiB` `FP64`): Phase 1 `16.3502 GiB`, Phase 2 `5.0312 GiB`, Phase 3 `15.8632 GiB` -> Peak **`16.3502 GiB < 18.0 GiB`**.
  - `Qwen/Qwen2.5-7B` (largest matrix `[18944, 3584]`, `518.0 MiB` `FP64`): Phase 1 `15.3117 GiB`, Phase 2 `5.9146 GiB`, Phase 3 `14.8247 GiB` -> Peak **`15.3117 GiB < 18.0 GiB`**.
  - `tiiuae/Falcon3-7B-Base` (largest matrix `[23040, 3072]`, `540.0 MiB` `FP64`): Phase 1 `15.0188 GiB`, Phase 2 `6.0596 GiB`, Phase 3 `14.5299 GiB` -> Peak **`15.0188 GiB < 18.0 GiB`**.
- **SVD Execution Attribution:** `currently_verified_execution_device = "cpu"`; `cuda_svd_timing_status = "prospective_estimate_pending_stage2_gpu_gate"` (`~48s` prospective `A100-80GB` CUDA `FP64` SVD estimate per `252`-matrix checkpoint vs `~540s` 4-vCPU LAPACK).
- **Accepted `INT8` Clamp Controls (`128 x 128`, `rank = 8`):** `0` clamps at `||Delta||/||W|| = 0.00`, `21` clamps at `0.01`, `50` clamps at `0.05`, and `916` clamps at `1.00` (`high_norm_saturation_stress_test`), with `0` clamps across all regimes for `QLoRA-stable` and `post-merge recalibrated INT8`.

---

## 4. Funded 2-Gate Stage-2 (`MUAT-8B`) Budget Plan Inside Max's `$100.00` Cap (`$0.00` Current GPU Authority)

Pre-Stage-2 obligations baseline: `$46.93` current effective project obligations + `$7.35` Stage-1B `v1.8` + `$1.72` independent reviews reserve = **`$56.00`** (leaving **`$44.00`** headroom inside Max's `$100.00` absolute project ceiling). All-in hourly rates include `$0.25/hr` host CPU/RAM overhead (`A100-80GB = $2.50 + $0.25 = $2.75/hr`, `L40S-48GB = $1.95 + $0.25 = $2.20/hr`, `CPU-4vCPU = $0.40/hr`) and `+30.0s` container overhead per shard (`sum(n_shards * (timeout_sec + 30.0) * all_in_rate / 3600.0)`):

| Gate & Wave | Tier (All-In Rate) | Shards | Timeout (`+30s`) | Projected Metered USD | Hard Decorator Reservation USD |
|---|---|---:|---:|---:|---:|
| **Gate 2A.1:** `gate2a_wave1_atlas_59_sensing_and_svd` | `A100-80GB` (`$2.75/hr`) | 4 | `1770s` | $4.5100 | $5.5000 |
| **Gate 2A.2:** `gate2a_wave2_regime_a_fit_and_regime_b_transfer` | `A100-80GB` (`$2.75/hr`) | 2 | `2670s` | $2.7500 | $4.1250 |
| **Gate 2A.3:** `gate2a_wave3_stage1_exact_repeated_panel_640_gen` | `L40S-48GB` (`$2.20/hr`) | 3 | `2070s` | $2.0020 | $3.8500 |
| **Gate 2A.4:** `gate2a_wave4_cpu_judge_and_gate_decision` | `CPU-4vCPU` (`$0.40/hr`) | 1 | `2445s` | $0.1400 | $0.2750 |
| **Gate 2A Subtotal (Core 59-Node Atlas + Regime-A/B on `stage1_exact_repeated_panel_640`)** | — | **10** | — | **$9.40** | **$13.75** |
| **Gate 2B.1:** `gate2b_wave1_remaining_lofo_ablations_and_merges` *(iff 2A > W0 + TA)* | `A100-80GB` (`$2.75/hr`) | 4 | `1770s` | $3.7950 | $5.5000 |
| **Gate 2B.2:** `gate2b_wave2_full_20arm_and_within8b_extended_gen` *(iff 2A > W0 + TA)* | `L40S-48GB` (`$2.20/hr`) | 4 | `2670s` | $4.5980 | $6.6000 |
| **Gate 2B.3:** `gate2b_wave3_cpu_judge_and_sharded_export` *(iff 2A > W0 + TA)* | `CPU-4vCPU` (`$0.40/hr`) | 2 | `1770s` | $0.2080 | $0.4000 |
| **Gate 2B Subtotal (Conditional Full 20-Arm Matrix & Within-8B Extended Suite)** | — | **10** | — | **$8.60** | **$12.50** |
| **Combined Stage-2 Ceiling (`$0.00` Current Stage-2 GPU Authority)** | — | **20** | — | **$18.00** | **$26.25** |
| **All-Time Project Cumulative Worst-Case (`$56.00 + $26.25 <= $100.00`)** | — | — | — | — | **$82.25 (`$17.75` buffer)** |

---

## 5. Exact Stage-1B (`2d420a4`) Repeated Panel (`STAGE1_EXACT_REPEATED_PANEL_SPEC`) vs Within-`8B` Extended Panel

All cross-scale (`0.5B / 1.5B -> 4B -> 8B`) comparisons MUST use `STAGE1_EXACT_REPEATED_PANEL_SPEC` (`cross_scale_comparison_permitted = True`, exact mirror of `2d420a4`):

| Sub-Benchmark | HF Dataset Repo | 40-Char Pinned Revision SHA | Config / Split Rule | Stage-1B Exact `max_new_tokens` | Secondary Within-`8B` Cap (`cross_scale = False`) |
|---|---|---|---|---:|---:|
| `LiveCodeBench-PublicIO-64` | `livecodebench/code_generation_lite` | `0fe84c3912ea0c4d4a78037083943e8f0c4dd505` | `test` (first 64 non-empty public I/O in 160) | `192` | `768` |
| `HumanEval-OfficialCheck-64` | `evalplus/humanevalplus` | `d32357cf319e50e9c8d8dab5ea876c72b0fd321b` | `test` (first 64, full EvalPlus `check`) | `192` | `512` |
| `MBPP-TestList-64` | `evalplus/mbppplus` | `b2d74c91837c3f2a20c1299ae98133cbe7cfa077` | `test` (first 64, `test_list + challenge_test_list`) | `192` | `512` |
| `TheoremQA-64` | `TIGER-Lab/TheoremQA` | `a340b1782960a712843aae3ed25f1e013cc008a5` | `test` (first 64) | `160` | `1024` |
| `MATH-500-64` | `HuggingFaceH4/MATH-500` | `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` | `test` (first 64) | `192` | `1024` |
| `GSM8K-64` | `openai/gsm8k` | `740312add88f781978c0658806c59bc2815b9866` | `main` / `test` (first 64) | `160` | `512` |
| `MMLU-Pro-64` | `TIGER-Lab/MMLU-Pro` | `b189ec765aa7ed75c8acfea42df31fdae71f97be` | `test` (first 64) | `48` | `256` |
| `ARC-Challenge-64` | `allenai/ai2_arc` | `210d026faf9955653af8916fad021475a3f00453` | `ARC-Challenge` / `test` (first 64) | `48` | `256` |
| `IFEval-64` | `google/IFEval` | `966cd89545d6b6acfd7638bc708b98261ca58e84` | `train` (first 64 fully supported in 200) | `192` | `768` |
| `BBH-64` | `SaylorTwift/bbh` | `b5306be6f827cfafbb545ff5a51f96916029b0fd` | `test`: `32` `boolean_expressions` + `32` `logical_deduction_three_objects` | `64` | `512` |
