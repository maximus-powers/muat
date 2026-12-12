# Flagship 2 Phase-2B Stage-1 (`v1.4`) Execution Provenance, Protocol Disclosures, & Scientific Interpretation

> **IMPORTANT — Mandatory Protocol Disclosures & Scientific Interpretation (Read Alongside `FLAGSHIP2_STAGE1_REPORT.md`):**
> Both assembled Stage-1 outputs (`FLAGSHIP2_STAGE1_REPORT.md` and `flagship2_phase2b_stage1_results.json`) are preserved byte-for-byte from `ap-BZWlWNzKrjGLeiLn7M2Gpa` (`72` endpoint rows across `3` pinned Tier-1 open LLMs, `6` matched arms, and `B in {1, 8, 32, 64}`). All interpretation of those `72` rows is governed by the prospective technical-replacement, numerical-tolerance, metric-scope, and zero-`ES` tie disclosures below.

- **Stage-1 Completion App ID:** `ap-BZWlWNzKrjGLeiLn7M2Gpa` (`1 × NVIDIA L4`, `elapsed_sec = 2425.1680s`, `metered_upper_usd = $0.784290` vs `$1.159583` reserved)
- **Driver Execution Commit SHA:** `d5fce590cf9371decca28ef942bb0ee51adaaefe`
- **Assembled Output SHA-256 Digests (Preserved Byte-for-Byte):**
  - `milestones/06_empirical_and_open_llms/FLAGSHIP2_STAGE1_REPORT.md`: `1bbb7d6e60f27ec94e7f9f749e9379325b1ebdd9a3a065c4e587e62713441cdc`
  - `milestones/06_empirical_and_open_llms/flagship2_phase2b_stage1_results.json`: `ec250b860924c222740e8328f93c959dcbea23866fe8a45ccf9775eae18f3c87`
- **Pinned `v1.4` CPU Preflight Manifest & Receipt SHA-256s:**
  - `milestones/06_empirical_and_open_llms/flagship2_phase2a_manifest_v1_4.json`: `bac1fd12d98ed4d4963e409a161d2d02add7b24b597a988002aaea978a8657a4`
  - `milestones/06_empirical_and_open_llms/flagship2_phase2a_falsifier_receipt_v1_4.json`: `65b8b7861506953190c88ede3a58720d535571488feb5073c2024922c52a218c`

---

## 1. Prospective Technical-Replacement & Prior Attempt History

1. **Attempt 1 — Pre-Freeze Dev-Compilation Stop (`ap-jgL7ZWRoC1GxKb3NTVqRZF`, Commit `16c465b47f777b7e5beb8cee689aec64ba03501e`):**
   - Stopped at `2m25s` on Model 1 (`HuggingFaceTB/SmolLM2-1.7B-Instruct`) during pre-freeze dev compilation at `flagship2_spectral_mri_editing.py:9174` (`RuntimeError: Original protection bound exceeded`) because relative-only `1e-11 * ||P||_F * ||t||` Cholesky refinement exited early at real-LLM activation norm scale (`~2.25e5`) above `max_protected_leakage_tol = 1e-8`.
   - Models 2 and 3 were never reached; **`0` sealed evaluation exposures occurred across all 3 models** (`0` scores returned or observed).
2. **Attempt 2 — Unobserved `1800s` Wall-Timeout Stop (`ap-Q6jI1OXdNbwEBhKuQyU6nf`, Commit `b5c55a862338f4d9b1b5b0784afaf22a71536e2b`):**
   - Executed in a volume-free (`volumes={}`) single `1 × L4` container that returns outputs only after all `3` models complete (`~13.1 min/model × 3 ≈ 40.4 min > 30 min`).
   - Model 1 (`HuggingFaceTB/SmolLM2-1.7B-Instruct`) and Model 2 (`Qwen/Qwen2.5-1.5B-Instruct`) completed compilation and underwent in-memory sealed evaluation inside that container; Model 3 (`Qwen/Qwen3-1.7B`) loaded weights and ran for `~7.5 min` before `FunctionTimeoutError` at `1800s` (Model 3's first-attempt sealed-evaluation reach before timeout is **`unknown`**).
   - **Zero prior scores, endpoint rows, or pre-eval freeze hashes were returned or observed** from `ap-Q6jI1OXdNbwEBhKuQyU6nf`, and zero science, seed, panel, router, or hyperparameter changes were made between `b5c55a86` and `d5fce590` (only `FLAGSHIP2_PHASE2B_STAGE1_GPU_TIMEOUT_SEC` was raised from `1800` to `3600` with a score-free model-start timestamp print).
3. **Attempt 3 — Complete `3600s` Technical Replacement (`ap-BZWlWNzKrjGLeiLn7M2Gpa`, Commit `d5fce590cf9371decca28ef942bb0ee51adaaefe`):**
   - Prospectively authorized and recorded as a **technical replacement** following the unobserved timeout on `ap-Q6jI1OXdNbwEBhKuQyU6nf`.
   - The `Looks = 1` (`authorized_sealed_looks == 1`) counters in Section 1 of `FLAGSHIP2_STAGE1_REPORT.md` and `flagship2_phase2b_stage1_results.json` apply per model **within the replacement process `ap-BZWlWNzKrjGLeiLn7M2Gpa` only**. No claim is made of one cumulative physical evaluation across attempts, a cache hit, or bit-identical cross-attempt freeze hashes. Only the complete `72`-row output of `ap-BZWlWNzKrjGLeiLn7M2Gpa` is reported (`0` public Hugging Face uploads).

---

## 2. Executed Numerical Tolerances, Metric Scope, & Routing Regime Semantics

1. **Executed Numerical Tolerances vs Preregistration Prose:**
   - `run_flagship2_phase2b_stage1_gpu_remote` (`modal_flagship2_spectral_mri_editing.py` line `1398`) invokes `execute_phase2b_stage1_real_llm_study` with the library default **`svd_tol = MACHINE_PRECISION_SVD_TOL = 1e-14`** (`flagship2_spectral_mri_editing.py` line `87`, matching `flagship2_phase2a_manifest_v1_4.json`), an **absolute FP64 Cholesky refinement ceiling of `1e-10`** (lines `1292`, `1309`, `1384`), and a **final per-layer protection-leakage guard `max_protected_leakage_tol = 1e-8`**.
   - These executed values supersede the `1e-12 / 1e-11` tolerance prose in `FLAGSHIP2_SPECTRAL_MRI_EDITING_PREREG.md` (CPU preflight `ap-tf3A7AMA4irSjMiqv4eoW6` also noted a single `1.1333s` timing-only variance with all `F1..F8` mathematical checks passing, while `ap-bPeY9UHK18v8FwRHJaxe1R` passed `41/41` in `0.6733s`).
2. **First-Token Accuracy Scope (`ES` & `PS`):**
   - Edit Success (`ES`), prior-edit accuracy (`PriorAcc`), conditional retention (`CondRet`), and Paraphrase Generalization (`PS`) measure **first-token greedy top-1 accuracy** against the leading subword token of the assigned counterfactual target. Out of the `64` proposed counterfactual target words, **`10` (`SmolLM2-1.7B-Instruct`), `15` (`Qwen2.5-1.5B-Instruct`), and `15` (`Qwen3-1.7B`) span multiple BPE tokens**.
3. **Per-Checkpoint Routing Regime Counts & Non-Atomic Substep Retention:**
   - Routing regime counts (`{'REGIME_1_SINGLE_LAYER_NULLSPACE': ..., 'REGIME_2_MULTI_LAYER_NULLSPACE': ...}`) record the **latest routing decision at each of the `4` evaluated checkpoints (`B = 1, 8, 32, 64`)**, not a tally over all `64` sequential edits.
   - Multi-layer `Regime 2` substep validation is **not** an atomic multi-layer rollback: if a later layer substep on a given edit exceeds the `1e-8` protection bound and is rejected, any earlier safe layer substep applied on that edit is retained (and the edit remains labelled `Regime 2`), whereas if the first substep is rejected, the step abstains (`Regime 3B`) with unchanged cumulative weight norm. Not every candidate layer selected by the router is guaranteed to have been applied on every substep.

---

## 3. Calibrated Descriptive Scientific Findings Across the 72 Real-LLM Rows

1. **Zero-Clone Hardware & Restore Integrity (`3 / 3` Models Pass on `1 × L4`):**
   - All three `1.5B–1.7B` models executed all `6` arms sequentially across `64` edits (`B in {1, 8, 32, 64}`) in `torch.bfloat16` with `0` full-model clones, bit-exact `down_proj` weight restoration (`Restore = PASS`), `3.33–6.33 GiB` peak CUDA allocated memory (`3.53–6.99 GiB` reserved), and `7.14–10.06 GiB` host RSS.
2. **`B = 1` Single-Edit Regime (Lower `DownKL` & `MaxW2`, Tied `ES = 0.000` Across All Arms):**
   - At `B = 1`, `SpectralMRI-Routed` (`REGIME_1_SINGLE_LAYER_NULLSPACE`) maintains exact local FP64 nullspace projection (`LocFP64 = 1.18e-13` to `1.81e-12 <= 1e-8`) while selecting higher-conductance candidate layers than the fixed middle layer (`12` or `14`), yielding lower `DownKL` and smaller `MaxW2` than `AlphaEdit-FixedSingleLayer`, `ROME`, `DualGram`, and `Naive` on all three models (`SmolLM2-1.7B`: `DownKL = 2.3097 vs 3.9846`, `MaxW2 = 3,085 vs 22,030`; `Qwen2.5-1.5B`: `DownKL = 3.2542 vs 6.5593`, `MaxW2 = 291.2 vs 1,650.2`; `Qwen3-1.7B`: `DownKL = 2.0194 vs 5.5968`, `MaxW2 = 942.3 vs 15,862.2`).
   - However, **all `6` arms score `ES = 0.000` and `PS = 0.000` at `B = 1` on all three models**, so `SpectralMRI-Routed`'s `B = 1` Pareto badges reflect lower drift among tied zero-success edits rather than successful single-edit counterfactual insertion.
3. **`B in {8, 32, 64}` Sequential Multi-Edit Regime — Real-LLM Cross-Layer Nonlinear Drift Falsifies Multi-Layer Linearized Routing:**
   - **`Qwen/Qwen2.5-1.5B-Instruct` (Only Model With Non-Zero `ES`):**
     - Fixed single-layer editors **`DualGram-JointRidge` (`ES = 0.812`, `CondRet = 0.942`, `PS = 0.109`, `DownKL = 9.8182`, `MaxW2 = 4.06e6` at `B = 64`)** and **`AlphaEdit-FixedSingleLayer` (`ES = 0.797`, `CondRet = 0.926`, `PS = 0.109`, `LocFP64 = 5.48e-12`, `DownKL = 9.6724`, `MaxW2 = 5.18e6` at `B = 64`)** strongly outperform both multi-layer editors (`SpectralMRI-Routed`: `ES = 0.609`, `CondRet = 0.787`, `PS = 0.250`, `DownKL = 10.2309`; `MEMIT-MultiLayerCovariance`: `ES = 0.375`, `PS = 0.031`, `DownKL = 10.9812`) on `ES`, `CondRet`, `DownKL`, and weight-norm control.
     - While `SpectralMRI-Routed` attains higher first-token paraphrase accuracy at `B = 64` (`PS = 0.250 vs 0.109`, giving `S_edit = 0.043 vs 0.040` and placing it on the 3-way `S_edit / DownKL` frontier alongside `AlphaEdit` and `DualGram`), routing sequential edits across `12` distinct candidate layers violates the linearized fixed-input assumption of Phase-2A: upstream layer edits shift hidden-state inputs at downstream edited layers on subsequent steps, causing clean-input `LocFP64` to grow to `1.78e5` (`LocDep = 1.78e5`) and `MaxW2` to explode to `9.34e10` (`~18,000×` `AlphaEdit`'s `5.18e6`, vs Phase-2A's synthetic single-block `43.55×` reduction).
   - **`HuggingFaceTB/SmolLM2-1.7B-Instruct` & `Qwen/Qwen3-1.7B` (All Arms `ES = 0.000` Across All `B`):**
     - On both `SmolLM2-1.7B-Instruct` and `Qwen3-1.7B`, **all `6` arms score `ES = 0.000`, `PS = 0.000`, and `S_edit = 0.000` at every checkpoint `B in {1, 8, 32, 64}`** under the preregistered `target_margin = 8.5` local MLP residual target.
     - Every `ES_Pareto = PASS` and `S_Pareto = PASS` entry on `SmolLM2-1.7B-Instruct` (including `Naive-UnprojectedLeastSquares` at `B = 32, 64`) and `Qwen3-1.7B` (`SpectralMRI-Routed` at `B = 1, 32, 64`; `ROME` at `B = 8`) is therefore **a degenerate zero-`ES` / zero-`S_edit` tie decided solely by `DownKL`, and does NOT indicate successful factual editing or an editing advantage**.
   - **MRI $\kappa$ vs `AlphaEdit` `DownKL` (`n = 4` Checkpoints Per Model):**
     - Descriptive 4-point correlations vary across architectures (`SmolLM2-1.7B`: Pearson `r = -0.0413`, Spearman `rho = 0.2000`; `Qwen2.5-1.5B`: `r = -0.4673`, `rho = 0.4000`; `Qwen3-1.7B`: `r = 0.5611`, `rho = 0.8000`) and do not establish out-of-sample predictive calibration on real LLMs (keeping the 20-seed calibration claim strictly scoped to the Phase-2A synthetic crowding exercise).
