# Flagship 1 Stage-2 (MUAT-8B) pre-registration and CPU preparation v1.8

**GPU authority remains $0.00.** Stage-2 GPU work requires Stage-1B completion and explicit approval from Max and Astra. This protocol uses synthetic CPU fixtures only. No held-out panel items, model downloads, Hub uploads or Modal volumes are needed.

**Study `flagship1_stage2_8b_prep`** reads its active CPU sub-cap directly from `shared_project_billing_registry.json` (initial `$0.95`, raised when approved for `v1.8` verification). Each worker has a 240-second timeout and a $0.030000 maximum reservation.

### v1.8 remediation addendum (post-claim TOCTOU snapshot, canonical paired comparisons, & firewall-minted fit audit)

All `16/16` historical `v1.0`–`v1.7` manifests and CPU receipts remain frozen byte-for-byte untouched. This additive `v1.8` remediation closes two blocking score/comparison integrity findings and one operational hardening note from Astra's `v1.7` review (`ap-dwvFO5cu7cXdy4ALvSH7Ld`, `$0.044868` settled):

1. **Fix 1 — Post-claim private value snapshot (zero post-claim TOCTOU):** Pre-claim validation and cached idempotent retries perform zero sealed gold reads. Strictly after durable look reservation (`CLAIM_2A_IN_FLIGHT` / `CLAIM_2B_IN_FLIGHT`), `_verify_sealed_panel_gold_after_look_reserved` captures every caller-owned evaluation row once via `_ReadOnceSealedRowsSnapshot` into an isolated private JSON-roundtripped tuple (`snapshot_rows`), verifies all four trusted panel commitments (`eval_bank_sha256`, `ordered_640_item_ids_sha256`, `panel_schedule_sha256`, and `sealed_panel_sha256` against both the freeze manifest and custodian header) strictly on `snapshot_rows`, and permanently consumes the claim in `TERMINAL_ABORT` on any snapshot error or digest mismatch. Gate 2A, Gate 2B, and every downstream coding/non-coding grader and paired-bootstrap aggregator receive exclusively `snapshot_rows` (never caller-owned rows), eliminating transient post-claim mutation attacks.
2. **Fix 2 — Canonical `paired_reference_by_arm` and paired-delta completeness:** Non-fixture Freeze-2A, Freeze-2B, `verify_canonical_freeze_manifest`, Gate-2A admission, and Gate-2B admission enforce exact equality with `STAGE2_WAVE3_PAIRED_REFERENCE_BY_ARM` and `STAGE2_ROSTER_CONTRACT_SHA256` (`af05de6d9638b5...`) fail-closed before any materializer callback or look claim (`0` looks consumed on `{}` or modified maps). Custom paired reference maps are restricted strictly to structural fixtures (`structural_fixture_only=True` and `enforce_named_stage2_roster=False`). Before persisting any non-fixture gate receipt or permitting cross-scale comparison, `_verify_canonical_paired_delta_completeness` verifies all `5/5` canonical Gate-2A paired deltas and all `27/27` canonical Gate-2B 20-arm paired deltas with finite `composite_delta_point`, finite `composite_delta_95ci`, complete 4-pillar `pillar_deltas`, and `item_count == 640`.
3. **Fix 3 — Firewall-minted `TrustedFitBankFirewallCertificate` (`0` gold exposure):** `mint_trusted_fit_bank_firewall_certificate` executes `verify_four_role_probe_firewall` directly over `(P_enc, D_kl_train, D_kl_val)` and the public 640-row prompt view (`0` sealed gold fields read), verifies all Stage-1 public/ordered/schedule pins and `SealedDigestHeader`, binds `firewall_proof_sha256` over the verified counts and all five distinct role digests, and stamps a module-private capability token. `Stage2TrustedCustodian` rejects uncertified or self-attested `four_way_disjoint=True` audits fail-closed, blocking 1-row fit-bank overlaps even when whole-bank SHA-256s remain distinct.
4. **Reconciled `v1.7` & `v1.8` Modal CPU runs:** `v1.7` builder (`ap-3AJVPX4WbQVICDkK2ADGbs`, `$0.025403` local metered upper / `$0.030000` reserved), Astra `v1.7` review (`ap-dwvFO5cu7cXdy4ALvSH7Ld`, `$0.044868` settled; `v1.7` subtotal `$0.070271`), `v1.8` failed lint preflight (`ap-aeEeMABKp2gJxu1hzo4wEZ`, `$0.030000` full reservation retained), and `v1.8` verified green builder (`ap-vnkgFHePk8sJ27HeiFSD8M`, `COMPLETED_LOCAL`, `$0.024896` metered upper / `$0.030000` reserved; `87` pytest tests passed under `-W error::RuntimeWarning`, all 3 Ruff passes + `compileall` clean, `F1..F8 = 0.2367s < 1.0s`; post-`v1.8` study effective **`$0.982231 / $1.060000`**, `$0.077769` review headroom) are reconciled in `flagship1_stage2_8b_manifest_v1_8.json` and `flagship1_stage2_8b_cpu_receipt_v1_8.json`.

### Verified v1.8 artifacts

| Artifact | SHA-256 |
|---|---|
| [Manifest v1.8](flagship1_stage2_8b_manifest_v1_8.json) | `b0010d1632e9dd1f31527730bab20c8ad955fb58ea97ea23c0865d249ba765c0` |
| [CPU receipt v1.8](flagship1_stage2_8b_cpu_receipt_v1_8.json) | `8e9d693fa067de3048f182abe142966369bfb89510f2b82701562ecd37684f29` |

### v1.7 trusted admission amendment

This amendment supersedes the v1.6 directory lock for production. The operator provisions a single persistent custodian outside every caller-selected claim directory, bound by a canonical 64-hex `custodian_id` across Freeze-2A, Freeze-2B, and both gate receipts. Use a local SQLite database with `BEGIN IMMEDIATE` on one host (`SQLiteTransactionalCustodianBackend`) or a genuine non-expiring atomic put-if-absent store (`NonExpiringAtomicKVCustodianBackend`) with a verified genesis ledger; raw `modal.Dict` is forbidden due to 7-day silent key expiry.

1. Enter `BUILDING_2A` (with an authenticated `build_nonce`) before materializing six arms, rolling back cleanly to `BUILD_2A_ROLLED_BACK` if pre-gold materialization fails; on success, register the unique Freeze-2A (`REGISTERED`) and authoritative directory. Only a committed PROCEED receipt permits `BUILDING_2B` (also rollbackable to `DECIDED_2A_PROCEED` on pre-gold materializer failure; finalized to `REGISTERED_2B` on success). STOP is permanent. Each gate claims the exact submission bundle (`CLAIM_2A_IN_FLIGHT` / `CLAIM_2B_IN_FLIGHT`) before opening gold; an interrupted gold claim is non-rollbackable and consumes that look permanently (`TERMINAL_ABORT`). A cache hit requires the same directory, freeze, `custodian_id`, bundle, claim and custodian-pinned receipt bytes.
2. Supply independent Stage-1 pins for ordered IDs, public rows, token caps and sealed gold/tests. Check the header before admission and all 640 live rows after claiming. A mismatch aborts the study. Structural fixtures never authorize cross-scale comparisons.
3. Pin the SHA-256 of the canonical fit audit containing `four_way_disjoint=true`, `role_bank_sha256s` for `P_enc`, `D_kl_train`, `D_kl_val`, `D_eval_public` and `D_eval_sealed`, and optional fit receipt metadata (`fit_run_id`, `trunk_digest`, and the three fit bank digests). Require five distinct non-placeholder, non-periodic digests and preserve the audit through both freezes.
4. Before generation, use `build_trusted_arm_render_contracts_from_public_panel` with all 20 pinned tokenizers and left truncation at 1,024 tokens. Freeze each fingerprint, per-item hash and ordered aggregate. Both gates check these even for hash-only submissions.

The `--mode cpu-verify` run (`ap-3AJVPX4WbQVICDkK2ADGbs`, `COMPLETED_LOCAL`, `$0.025403` metered upper / `$0.030000` reserved; post-`v1.7` study effective **`$0.882467 / $0.950000`**, `$0.067533` remaining headroom) checked all 14 historical hashes, three Ruff passes (`0` `# noqa`), compilation, Markdown hygiene (`0` local file-URI links), `82` pytest tests with runtime warnings as errors, `F1..F8 = 0.4294s < 1.0s` and four groups of synthetic 640-row admission tests, emitting `flagship1_stage2_8b_manifest_v1_7.json` and `flagship1_stage2_8b_cpu_receipt_v1_7.json`.

### Verified v1.7 artifacts

| Artifact | SHA-256 |
|---|---|
| [Manifest v1.7](flagship1_stage2_8b_manifest_v1_7.json) | `bb3a5d9dbe89f5577ee5987a04f3d691e95405acd0ccbd0ffff84348813459f9` |
| [CPU receipt v1.7](flagship1_stage2_8b_cpu_receipt_v1_7.json) | `db94e72c5e9821919cdcfc6e6a6eb56067eecded6d3ed30e5abc681b898e215c` |

| Prior CPU run | Modal app | USD |
|---|---|---:|
| v1.8 builder (verified green) | `ap-vnkgFHePk8sJ27HeiFSD8M` | 0.02489600 |
| v1.8 failed lint preflight (retained) | `ap-aeEeMABKp2gJxu1hzo4wEZ` | 0.03000000 |
| v1.7 independent review (Astra) | `ap-dwvFO5cu7cXdy4ALvSH7Ld` | 0.04486800 |
| v1.7 builder | `ap-3AJVPX4WbQVICDkK2ADGbs` | 0.02540300 |
| v1.6 builder | `ap-dNgFRJtWys9c8bNAxzGu3T` | 0.01493200 |
| v1.6 independent review | `ap-BbpEXBTgW6eoXGmbyxcwc8` | 0.05845703 |

### Verified v1.6 artifacts

| Artifact | SHA-256 |
|---|---|
| [Manifest](flagship1_stage2_8b_manifest_v1_6.json) | `ba09187d481a001e50f94d3e9a76c5f58b02878bfaf51104c07537574b385a50` |
| [CPU receipt](flagship1_stage2_8b_cpu_receipt_v1_6.json) | `91c67fd9b10571a65b2c3e76c3e89520cd0cbf90ca9ac30ddedb1ed25806aec2` |

Reconciled Modal CPU `v1.6` runs (`ap-dNgFRJtWys9c8bNAxzGu3T` `COMPLETED_LOCAL` builder `$0.01493200` metered upper / `$0.030000` reserved + `ap-BbpEXBTgW6eoXGmbyxcwc8` independent review `$0.05845703`; `v1.6` subtotal `$0.07338903`; cumulative study spend **`$0.85706403 / $0.950000`**, `$0.09293597` remaining headroom) passed default Ruff, extended Ruff (`F,E,W,I,B,UP,SIM,C4,PIE,RET,RUF,PERF,FURB,PL`), strict `BLE,PYI` (`0` `# noqa`), `compileall`, Markdown hygiene (`0` local file-URI links), `70` pytest tests (`-W error::RuntimeWarning`), `F1..F8 = 0.1634s` (`< 0.50s < 1.0s`), and `12/12` frozen `v1.0`–`v1.5` SHA-256 immutability checks (`STAGE2_GRADER_BUNDLE_SHA256 = cb6ecac9de27d7f19dd18b66b78b45d0c6d6296bfd18fe61a841ceddda9f65be`).

### Prior artifacts

**Phase-1A Cross-Reference SHA-256:** `c4726c2b56df1bb4b0350a17f89b4b7568795de3e35ff0f60bcf88cb91cd92b4`

**Frozen Historical `v1.0` Manifest (`flagship1_stage2_8b_manifest_v1.json`) SHA-256:** `396aedc7aba8ccd02e5852ef679fbf3caa639e7908e5641ecb5589e4d5411f21` (preserved byte-for-byte; `v1.0` App ID: `ap-vdQnxuoqKjMgYuLfL3Fcub`)

**Frozen Historical `v1.0` CPU Receipt (`flagship1_stage2_8b_cpu_receipt_v1.json`) SHA-256:** `8cc3d2d2e2cdee805c969963e0793c7d9768fe5289b015f93014fe3ef77e5824` (preserved byte-for-byte)

**Frozen Accepted `v1.1` Manifest (`flagship1_stage2_8b_manifest_v1_1.json`) SHA-256:** `8854eda15786bbf1f7d4e8d12e161f4a5c9a8fe3b54e11894f805511d8d0a269` (preserved byte-for-byte; `v1.1` App ID: `ap-W2kC4ZCphyfznbXKsqhMPs`; Astra Acceptance App ID: `ap-ejG6iYlUSoGvOa0dt9E9q2`; Accepted Census `trunk_digest`: `81f5ff537eb7bf453e402c8be8e1839ef5fa9b2cd4fdda7d82c32ae90ead1e0d`)

**Frozen Accepted `v1.1` CPU Receipt (`flagship1_stage2_8b_cpu_receipt_v1_1.json`) SHA-256:** `62bf6f86ccf79d09d5ea2ba907f557d157b7d4b63ef2a9a83a14d92d817e2127` (preserved byte-for-byte)

**Frozen Historical `v1.2` Manifest (`flagship1_stage2_8b_manifest_v1_2.json`) SHA-256:** `da4b2634488d320fb90d6ad203782e1b75616f6f3893931e3eae32336ee91a1f` (preserved byte-for-byte; `v1.2` App ID: `ap-TwQcnyMdj7jdEgcx8A4bSs`; Astra `v1.2` Replay App ID: `ap-KB96TFSntz6P6OiZlFuZaH`)

**Frozen Historical `v1.2` CPU Receipt (`flagship1_stage2_8b_cpu_receipt_v1_2.json`) SHA-256:** `8790cc313ccbc8d97ffa468457cbb70efd87041f27bc25b2c18e0e2fc0958e3b` (preserved byte-for-byte)

**Frozen Historical `v1.3` Manifest (`flagship1_stage2_8b_manifest_v1_3.json`) SHA-256:** `fd8c69644fbdd4670730f9b68ab427b334756a30c1b8a13516e38de2ee810091` (preserved byte-for-byte; `v1.3` App ID: `ap-MJMKkTunDWITnREWLIs7w5`)

**Frozen Historical `v1.3` CPU Receipt (`flagship1_stage2_8b_cpu_receipt_v1_3.json`) SHA-256:** `bd2ebcc57fcb1ac4f51acbea39c1fad0cb30cccdf31497216f84f504ccaf337d` (preserved byte-for-byte)

**Frozen Historical `v1.4` Manifest (`flagship1_stage2_8b_manifest_v1_4.json`) SHA-256:** `020c22f338ad19717aaf0c97630539bc1c4da234ce2130a3c38c7e4e0d2ce600` (preserved byte-for-byte)

**Frozen Historical `v1.4` CPU Receipt (`flagship1_stage2_8b_cpu_receipt_v1_4.json`) SHA-256:** `195c1aebcd66132fbf41c7fdee37880a48a3c95ac3a08f8de59a5699aa335f2b` (preserved byte-for-byte; `v1.4` Modal CPU App IDs: `ap-I0WkGR9hR1HsZbGM4ABaff`, `ap-sEZbDeze30YEjKNGNxhpxa`, `ap-XhCRzZp6HdnIMcyhBBPGsW`, `ap-7jvdqduLStGA7oN9rs6j8I`, `ap-J93IdlwbLYCONBFkRiXVJI`, `ap-TYZmakMb8a8mXCG8Wk4h3g`, `ap-t3HIp2ow9K2lGLSLFBGIuA`; Astra review App ID: `ap-LHjjc757M6AAUUPax7KJen`, `$0.01342658`; reconciled pre-`v1.5` study total `$0.714440`)

**Frozen Historical `v1.5` Manifest (`flagship1_stage2_8b_manifest_v1_5.json`) SHA-256:** `1f1026f15c92ed4f2f18e3c3916e05c2dd760cd030d80745de3e91d81f021821` (preserved byte-for-byte)

**Frozen Historical `v1.5` CPU Receipt (`flagship1_stage2_8b_cpu_receipt_v1_5.json`) SHA-256:** `eacb15d8632940bb9c82ffebf6c6c4982bba26a296e346f220e2f20283290f02` (preserved byte-for-byte; all 3 `v1.5` Modal CPU App IDs: `ap-ArDVKOMBtOpBKNknWnNsBM` `FAILED_RETAINED_FULL_RESERVATION` `$0.030000`, `ap-xRZQU5uw7WPn95m7EiL05U` `COMPLETED_LOCAL` `$0.019559`, `ap-ISEiDJhZfBgqWnufo4uuve` `COMPLETED_LOCAL` `$0.019676`; `v1.5` subtotal `$0.069235`; reconciled pre-`v1.6` study total **`$0.783675 / $0.950000`**; `66` pytest tests passed with `-W error::RuntimeWarning`, `F1..F8 = 0.3789s < 0.50s < 1.0s`)

---

## 1. Evaluation protocol v1.6

The twelve `v1.0`–`v1.5` artifacts remain frozen byte-for-byte. The CPU driver verifies all twelve digests and reuses the accepted `v1.1` census.

1. **Admission, custody, and pre-Look-1 `authoritative_claim_dir` registration (`A1`).** A custodian commits the ordered public panel and sealed digest once. Workers receive public rows and that header. Both freezes and public shard validation read zero gold or test fields. Before Look 1 (Gate 2A) opens in Stage-2B, `freeze_2a_sha256` and the single authoritative Modal Volume `claim_dir` path (`authoritative_claim_dir`) are pre-registered and committed in the immutable dispatch/prereg record so a post-`STOP` directory swap to a fresh `claim_dir` is impossible. All Gate 2A, Freeze-2B, and Gate 2B invocations bind to that single pre-registered `authoritative_claim_dir` (which stores both freezes, receipts, and study/panel state under an exclusive `fcntl.flock`). Direct sealed split requests, slot runners, and flat 20-arm evaluation are disabled. Gate 2A durably reserves one look before opening and verifying the sealed payload. `STOP` or an aborted look permanently blocks further scoring. An identical `PROCEED` retry can only retrieve the persisted receipt.
2. **Recipe and score integrity.** Freeze-2A binds all 20 canonical recipes, including the base revision, specialist repository/revision commitments, seed and hyperparameters, plus the six live weight records and four role module hashes. Only a persisted `PROCEED` permits the 14 deferred recipes to reach the builder. Freeze-2B and Gate 2B check all six inherited records against the persisted parent and scores. The combined report retains those scores and hashes verbatim. Its interpretation is conditional on Gate 2A.
3. **Indexed exports.** Independent SHA-256 pins cover the index, each shard and canonical tensor content. The worker streams one arm and shard at a time with chunked hashing. Live validation compares the descriptor against the frozen record.
4. **Panel identity and rendered token-ID gate admission (`A3`).** The 20 arms share the raw `public_prompt_sha256`. Each arm binds its tokenizer and exact rendered input IDs. Apply the Stage-1 chat template with thinking disabled when supported, use tokenizer defaults for special tokens and truncate after rendering to 1,024 tokens. Length accounting and generation share those IDs. Whenever response rows carry optional `rendered_input_ids` (or `input_ids`) alongside `rendered_input_ids_sha256`, gate admission verifies fail-closed that `len(rendered_input_ids) <= 1024` (and `>= 1`, all strict `int`) and that its canonical SHA-256 matches `rendered_input_ids_sha256`. Parse only trailing choice blocks. Synthetic panels and panels missing any external Stage-1 ordered-ID, public-row or token-cap schedule pin are structural fixtures. Only authorized scoring after a matching sealed digest can permit cross-scale comparison.
5. **Scoring (`H1` Stage-1 file-runner parity).** The grader bundle (`STAGE2_GRADER_BUNDLE_SHA256`) matches Stage-1 `2d420a4` (`hyper_tangent_flagship1.py:10548–10705`) and `v1.8` finite math rules. Use the first code fence, concatenate the HumanEval prefix verbatim for body completions, and execute every HumanEval/MBPP assertion script (`f"{candidate_code}\n\n{test_harness_code}\n"`) and LiveCodeBench `stdin`/`stdout` case (`candidate_code`) as an untouched `solution.py` inside a fresh `TemporaryDirectory` via a separate `_rlimit_runner.py` bootstrap (`python -I -B`, `start_new_session=True`, sanitized env `LC_ALL=C.UTF-8, PATH=/usr/local/bin:/usr/bin:/bin, PYTHONDONTWRITEBYTECODE=1, PYTHONHASHSEED=0, PYTHONIOENCODING=utf-8, PYTHONNOUSERSITE=1`, `stdin=DEVNULL` for assertion mode and `stdin=PIPE` for LCB, `os.killpg(..., SIGKILL)` cleanup, 4.0-second timeout). Inside `_rlimit_runner.py` (never prepended to `solution.py`), apply Stage-1 POSIX `resource.setrlimit` clamps (`RLIMIT_CPU = ceil(timeout_sec) + 1`, `RLIMIT_AS = 768 MiB`, `RLIMIT_FSIZE = 8 MiB`, `RLIMIT_NPROC = 64`), block outbound sockets via `sys.addaudithook` (`socket.connect`, `socket.bind`, `socket.sendto`, `socket.sendmsg`, `socket.getaddrinfo`, `socket.gethostbyname`) without nulling `socket` so `from __future__ import annotations` and `import asyncio` succeed cleanly, and run `solution.py` with `{'__name__': '__main__', '__file__': 'solution.py'}` (exit code `0` determines pass, plus exact normalized stdout match for LCB). In Stage-2 production, isolated CPU code-judge workers additionally run with Modal `block_network=True, secrets=[], volumes={}`. Reject empty and non-finite numeric answers before equality. Dispatch from the validated `sub_benchmark`. Keep IFEval on `langdetect==1.0.9` with seed zero.
6. **Memory.** Phase 3 reports `reload_only_verification_ram_gib`. A separate output-head edit uses 2,048-row slabs, preserving BF16 rounding. The 4,096-wide rank-32 operation needs at most 80.75 MiB of temporary slab and FP32 factor storage above the resident weights and BF16 factors. The bound comes from a calculation and a small numerical parity fixture. Full-model RSS remains unmeasured.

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
- **Exact 3-Phase Live Host-RAM Accounting (matching `flagship1_stage2_8b_manifest_v1_6.json` 1-to-1; `single_writer = 0.50 GiB`, `shared_4_writers = 2.00 GiB`, `peak_fp64_matrices = 6`, `peak_concurrent_full_models = 1`, `chunked_reload_extra_ceiling = 64 MiB`, `24 GiB` / `24576 MiB` CPU export worker):**

| Representative Checkpoint | `BF16` Model Weights | Largest Linear Matrix (`FP64` Slab) | Phase 1: Single-Trunk Stream (`GiB`) | Phase 2: 4-Writer Merge + SVD (`GiB`) | Phase 3 reload-only verification (`GiB`) | Peak Streamed Host RAM (`< 18.0 GiB`) |
|---|---:|---|---:|---:|---:|---:|
| `Qwen/Qwen3-8B` | `15.2564 GiB` | `[12288, 4096]` (`384.0 MiB`) | `16.3502` | `5.0312` | `15.8450` | **`16.3502 GiB`** |
| `Qwen/Qwen2.5-7B` | `14.1852 GiB` | `[18944, 3584]` (`518.0 MiB`) | `15.3117` | `5.9146` | **`14.7737`** | **`15.3117 GiB`** |
| `tiiuae/Falcon3-7B-Base` (`Falcon3-7B`) | `13.8870 GiB` | `[23040, 3072]` (`540.0 MiB`) | **`15.0189`** | `6.0596` | **`14.4720`** | **`15.0189 GiB`** |

- **SVD Execution Attribution:** `currently_verified_execution_device = "cpu"`; `cuda_svd_timing_status = "prospective_estimate_pending_stage2_gpu_gate"`.
- **Accepted `INT8` Clamp Controls (`128 x 128`, `rank = 8`):** `0` clamps at `||Delta||/||W|| = 0.00`, `21` clamps at `0.01`, `50` clamps at `0.05`, and `916` clamps at `1.00`, with `0` clamps across all regimes for `QLoRA-stable` and `post-merge recalibrated INT8`.

---

## 4. Programmatic Published Modal Pricing 2-Gate Plan Inside Max's `$100.00` Cap (`$0.00` Current GPU Authority)

The seven `v1.4` builder apps (`ap-I0WkGR9hR1HsZbGM4ABaff`, `ap-sEZbDeze30YEjKNGNxhpxa`, `ap-XhCRzZp6HdnIMcyhBBPGsW`, `ap-7jvdqduLStGA7oN9rs6j8I`, `ap-J93IdlwbLYCONBFkRiXVJI`, `ap-TYZmakMb8a8mXCG8Wk4h3g`, `ap-t3HIp2ow9K2lGLSLFBGIuA`) and Astra review `ap-LHjjc757M6AAUUPax7KJen` (`$0.01342658`) are reconciled using zero-amnesty `max(local, provider)` (`$0.714440 / $0.950000` pre-`v1.5` study total; `$49.249281 / $50.000000` pre-`v1.5` global ledger). All three `v1.5` builder apps (`ap-ArDVKOMBtOpBKNknWnNsBM` `FAILED_RETAINED_FULL_RESERVATION` `$0.030000`, `ap-xRZQU5uw7WPn95m7EiL05U` `COMPLETED_LOCAL` `$0.019559`, `ap-ISEiDJhZfBgqWnufo4uuve` `COMPLETED_LOCAL` `$0.019676`; `v1.5` subtotal `$0.069235`) bring the reconciled pre-`v1.6` study total to **`$0.783675 / $0.950000`** (`$0.166325` study headroom before `v1.6`). Each CPU attempt reserves `$0.030000` and failed reservations remain charged. Every `v1.6` Modal `app_id` and charge (`ap-dNgFRJtWys9c8bNAxzGu3T` `COMPLETED_LOCAL` builder `$0.01493200` metered / `$0.030000` reserved + `ap-BbpEXBTgW6eoXGmbyxcwc8` independent review `$0.05845703`; `v1.6` subtotal `$0.07338903`; post-`v1.6` cumulative study spend **`$0.85706403 / $0.950000`**, `$0.09293597` remaining headroom) is reconciled across `flagship1_stage2_8b_manifest_v1_6.json`, `flagship1_stage2_8b_cpu_receipt_v1_6.json`, and this `v1.7` prereg. The prospective $100 ceiling applies only after approval. Retaining the separate $7.35 Stage-1B and $0.781111 review reserves gives a conservative planning baseline of $57.380392. Published Modal rates (`https://modal.com/pricing`): `A100-80GB = $0.000747/s = $2.6892/hr` (`+ $0.25/hr` host allowance = **`$2.9392/hr`** all-in), `L40S-48GB = $0.000553/s = $1.9908/hr` (`+ $0.25/hr` host allowance = **`$2.2408/hr`** all-in), and `CPU-4vCPU (24 GiB) = $0.380448/hr` live published rate (`4 * $0.0000131/s + 24 * $0.00000222/s = $0.00010568/s = $0.380448/hr <= $0.4000/hr` conservative reservation rate), derived programmatically via `BatchReservationSpec(n_workers, decorated_timeout_sec, rate_usd_per_hr, container_overhead_sec=30.0)`:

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
| **All-Time Project Cumulative Worst-Case (`$57.380392 + $27.4844 <= $100.00`)** | — | — | — | — | **$84.864792 (`$15.135208` buffer)** |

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
