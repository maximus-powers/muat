# Flagship 2 Phase-2B Stage-1 (`v1.4`) Diagnostic Record, Target-Construction Confound Disclosure, & Execution Provenance

> **IMPORTANT — Mandatory P0 Target-Construction Confound & Protocol Disclosures (Read Alongside `FLAGSHIP2_STAGE1_REPORT.md`):**
> Both assembled Stage-1 outputs (`FLAGSHIP2_STAGE1_REPORT.md` and `flagship2_phase2b_stage1_results.json`) and all `v1.0`–`v1.4` pins are preserved byte-for-byte from `ap-BZWlWNzKrjGLeiLn7M2Gpa` (`72` endpoint rows / `1,296` cells independently reproduced) as a **frozen diagnostic record of the executed `v1.4` run**.
> - **`48 / 72` rows (`HuggingFaceTB/SmolLM2-1.7B-Instruct` and `Qwen/Qwen3-1.7B`) are compromised target-construction diagnostics** due to `gamma.clamp_min(1e-6)` inverting negative final `RMSNorm` scale coordinates (`flagship2_spectral_mri_editing.py` lines `4862` and `7914`) across all `6` arms, and are **unsuitable for comparing editing efficacy across models or drawing architectural conclusions** (see **Section 1**).
> - **`24 / 72` rows (`Qwen/Qwen2.5-1.5B-Instruct`, which has zero negative `RMSNorm` scale coordinates) remain valid descriptive evidence for the implemented `v1.4` protocol** (see **Section 3**).

- **Stage-1 Completion App ID:** `ap-BZWlWNzKrjGLeiLn7M2Gpa` (`1 × NVIDIA L4`, `elapsed_sec = 2425.1680s`, `metered_upper_usd = $0.784290` vs `$1.159583` reserved)
- **Driver Execution Commit SHA:** `d5fce590cf9371decca28ef942bb0ee51adaaefe`
- **Assembled Output SHA-256 Digests (Preserved Byte-for-Byte):**
  - `milestones/06_empirical_and_open_llms/FLAGSHIP2_STAGE1_REPORT.md`: `1bbb7d6e60f27ec94e7f9f749e9379325b1ebdd9a3a065c4e587e62713441cdc`
  - `milestones/06_empirical_and_open_llms/flagship2_phase2b_stage1_results.json`: `ec250b860924c222740e8328f93c959dcbea23866fe8a45ccf9775eae18f3c87`
- **Pinned `v1.4` CPU Preflight Manifest & Receipt SHA-256s:**
  - `milestones/06_empirical_and_open_llms/flagship2_phase2a_manifest_v1_4.json`: `bac1fd12d98ed4d4963e409a161d2d02add7b24b597a988002aaea978a8657a4`
  - `milestones/06_empirical_and_open_llms/flagship2_phase2a_falsifier_receipt_v1_4.json`: `65b8b7861506953190c88ede3a58720d535571488feb5073c2024922c52a218c`

---

## 1. P0 Shared Target-Construction Confound (`48 / 72` Rows: `SmolLM2-1.7B-Instruct` & `Qwen3-1.7B`)

1. **Mechanism (`gamma.clamp_min(1e-6)` on Signed Final `RMSNorm` Weights):**
   - In `model_zoo/muat_lib/flagship2_spectral_mri_editing.py` lines `4862` and `7914`, the shared counterfactual residual target builder (used identically by all `6` evaluated arms) computes `1.0 / gamma.clamp_min(1e-6)` before normalizing `u = normalize(w / clamp_min(gamma, 1e-6))`, mapping any negative final `RMSNorm` scale coordinate to `+1e-6` in the denominator.
   - Off-Pi audit of the pinned checkpoint weights, tokenizers, and `64` assigned leading target tokens per model (verified against the exact production helper at zero residual to max direction error `1.23e-15`) established:
     - **`HuggingFaceTB/SmolLM2-1.7B-Instruct` (`31b70e2e...`):** Final `RMSNorm` scale has `gamma[749] = -0.1298828125`. In `64 / 64` target directions, coordinate `749` holds `> 99.999%` of the squared norm of `u`, and `cosine(RMSNorm_BF16(u), w)` is **negative on `63 / 64` targets**.
     - **`Qwen/Qwen3-1.7B` (`70d244cc...`):** Final `RMSNorm` scale has negative entries at coordinates `1683`, `1793`, and `1999`. In `64 / 64` target directions, those clamped coordinates hold `> 99.999%` of the squared norm of `u`, and `cosine(RMSNorm_BF16(u), w)` is **negative on `64 / 64` targets**.
     - **`Qwen/Qwen2.5-1.5B-Instruct` (`989aa798...`):** Final `RMSNorm` scale has **zero clamped negative entries**, with minimum `cosine(RMSNorm_BF16(u), w) = 0.999995` across all `64 / 64` targets.
2. **Scope & Evidentiary Disposition:**
   - The zero-residual cosine check isolates the target-direction term `u` (not the full post-layer residual or post-edit logits); it establishes a **major shared target-construction confound** on `SmolLM2-1.7B-Instruct` and `Qwen3-1.7B` rather than a proof that clamping alone caused every `0.000` cell.
   - All **`48` rows on `SmolLM2-1.7B-Instruct` (`24` rows) and `Qwen3-1.7B` (`24` rows) are formally designated compromised target-construction diagnostics** — unsuitable for comparing editing efficacy across models or drawing conclusions about model architecture. Every `ES_Pareto = PASS` and `S_Pareto = PASS` flag on those `48` rows reflects a zero-`ES` / zero-`S_edit` tie broken solely by `DownKL`.
   - **`Qwen/Qwen2.5-1.5B-Instruct`'s `24` rows are unaffected by `gamma` sign clamping and remain descriptive evidence for the implemented `v1.4` protocol.**

---

## 2. Prospective Technical-Replacement History & Executed Protocol Disclosures

1. **Prior Execution Attempts & Exposure Accounting:**
   - **Attempt 1 (`ap-jgL7ZWRoC1GxKb3NTVqRZF`, Commit `16c465b47f777b7e5beb8cee689aec64ba03501e`):** Stopped at `2m25s` on Model 1 (`SmolLM2-1.7B-Instruct`) during pre-freeze dev compilation at `flagship2_spectral_mri_editing.py:9174` (`RuntimeError: Original protection bound exceeded`). Models 2 and 3 were unreached; **`0` sealed exposures occurred across all 3 models** (`0` scores returned or observed).
   - **Attempt 2 (`ap-Q6jI1OXdNbwEBhKuQyU6nf`, Commit `b5c55a862338f4d9b1b5b0784afaf22a71536e2b`):** Executed in a volume-free (`volumes={}`) single `1 × L4` worker returning outputs only after all `3` models complete. Models 1 and 2 completed compilation and underwent in-memory sealed evaluation; Model 3 loaded weights and ran for `~7.5 min` before `FunctionTimeoutError` at `1800s` (Model 3's first-attempt sealed-evaluation reach before timeout is **`unknown`**). **Zero prior scores, rows, or freeze hashes were returned or observed**, and zero science, seed, panel, or hyperparameter changes were made between `b5c55a86` and `d5fce590` (`1800s -> 3600s` worker timeout + score-free model-start log only).
   - **Attempt 3 (`ap-BZWlWNzKrjGLeiLn7M2Gpa`, Commit `d5fce590cf9371decca28ef942bb0ee51adaaefe`):** Prospectively recorded **technical replacement**. The `Looks = 1` (`authorized_sealed_looks == 1`) counters in `FLAGSHIP2_STAGE1_REPORT.md` and `flagship2_phase2b_stage1_results.json` apply per model **in the replacement process `ap-BZWlWNzKrjGLeiLn7M2Gpa` only** (no claim of one cumulative physical evaluation across attempts, a cache hit, or bit-identical cross-attempt freeze hashes; `0` public Hugging Face uploads).
2. **Executed Numerical Tolerances vs Preregistration Prose:**
   - Executed with **`svd_tol = MACHINE_PRECISION_SVD_TOL = 1e-14`** (`flagship2_spectral_mri_editing.py` line `87`, `modal_flagship2_spectral_mri_editing.py` line `1398`, and `flagship2_phase2a_manifest_v1_4.json`), **FP64 Cholesky refinement ceiling `1e-10`** (lines `1292`, `1309`, `1384`), and **per-substep live-key layer protection guard `max_protected_leakage_tol = 1e-8`** (superseding the `1e-12 / 1e-11` prose in `FLAGSHIP2_SPECTRAL_MRI_EDITING_PREREG.md`; reviewer CPU replay `ap-tf3A7AMA4irSjMiqv4eoW6` also noted one `1.1333s` timing-only variance with all `F1..F8` checks true).
3. **First-Token Accuracy Scope & Per-Checkpoint Routing Regime Semantics:**
   - `ES`, `PriorAcc`, `CondRet`, and `PS` measure **first-token greedy top-1 accuracy** (`10`, `15`, and `15` of the `64` counterfactual targets span multiple BPE tokens on `SmolLM2-1.7B-Instruct`, `Qwen2.5-1.5B-Instruct`, and `Qwen3-1.7B`, respectively).
   - Routing regime counts summarize the **latest routing decision at each of the `4` checkpoints (`B = 1, 8, 32, 64`)**, not a tally over all `64` sequential edits. `Regime 2` substep validation is not an atomic multi-layer rollback: rejecting a later layer substep retains any earlier safe layer update on that edit (still labelled `Regime 2`), while rejecting the first substep abstains (`Regime 3B`) with unchanged cumulative weight norm.

---

## 3. Descriptive Findings on the Unconfounded `Qwen/Qwen2.5-1.5B-Instruct` Panel (`24` Rows) & Run Telemetry

1. **Zero-Clone Hardware & Restore Integrity (`3 / 3` Models Pass on `1 × L4`):**
   - `0` full-model clones and bit-exact `down_proj` weight restoration (`Restore = PASS`) across all `3` models, with peak CUDA allocated memory `3329.3–6325.5 MiB` (**`3.25–6.18 GiB`**), peak CUDA reserved memory `3526.0–6994.0 MiB` (**`3.44–6.83 GiB`**), and host RSS `7140.3–10061.2 MiB` (**`6.97–9.83 GiB`**).
2. **`B = 1` Single-Edit Observation:**
   - At `B = 1`, `SpectralMRI-Routed` maintains `LocFP64 <= 1.81e-12` (`1.18e-13` on `Qwen2.5-1.5B-Instruct`) while lowering `DownKL` (`2.0194–3.2542`) and `MaxW2` relative to **`AlphaEdit-FixedSingleLayer` specifically by `5.67x–16.83x` (`DownKL` `3.9846–6.5593`)**, and across **all four named single-layer comparators (`AlphaEdit`, `ROME`, `DualGram`, `Naive`) by `5.36x–16.83x` (`DownKL` `3.9846–6.9479`)**. However, **all `6` arms score `ES = 0.000` (`PS = 0.000`) at `B = 1` on `Qwen2.5-1.5B-Instruct`** (as well as on the `48` target-confounded diagnostic rows), so `B = 1` Pareto flags reflect lowest drift among tied zero-`ES` rows rather than successful single-edit insertion.
3. **`Qwen/Qwen2.5-1.5B-Instruct` Across `B in {8, 32, 64}` (Descriptive Protocol Record, Non-Causal Drift Reporting):**
   - At `B = 64` on `Qwen/Qwen2.5-1.5B-Instruct`, the latest `SpectralMRI-Routed` routing decision is **`REGIME_1_SINGLE_LAYER_NULLSPACE` with `12` distinct candidate layers touched cumulatively** over the 64-edit trajectory.
   - Fixed single-layer comparators achieve higher first-token edit success and retention with lower cumulative weight norm and slightly lower `DownKL`:
     - **`DualGram-JointRidge`:** `ES = 52 / 64` (`0.812`), `CondRet = 0.942` (`52` prior hits), `PS = 7 / 64` (`0.109`), `NS = 1 / 64` (`0.016`), `LocFP64 = 3.30e+00`, `DownKL = 9.8182`, `MaxW2 = 4.06e6`.
     - **`AlphaEdit-FixedSingleLayer`:** `ES = 51 / 64` (`0.797`), `CondRet = 0.926` (`54` prior hits), `PS = 7 / 64` (`0.109`), `NS = 1 / 64` (`0.016`), `LocFP64 = 5.48e-12`, `DownKL = 9.6724`, `MaxW2 = 5.18e6`.
     - **`SpectralMRI-Routed`:** `ES = 39 / 64` (`0.609`), `CondRet = 0.787` (`47` prior hits), `PS = 16 / 64` (`0.250`), `NS = 1 / 64` (`0.016`), `LocFP64 = 1.78e+05`, `DownKL = 10.2309`, `MaxW2 = 9.34e10` (`MEMIT-MultiLayerCovariance` scores `ES = 24 / 64 = 0.375`, `PS = 2 / 64 = 0.031`, `NS = 0 / 64 = 0.000`, `LocFP64 = 1.80e+04`, `DownKL = 10.9812`, `MaxW2 = 2.11e8`).
   - **Important Qualification on `PS` & Anchor Preservation at `B = 64`:** Although `SpectralMRI-Routed` records `16 / 64` (`0.250`) first-token paraphrase matches vs `7 / 64` (`0.109`) for `AlphaEdit` and `DualGram` (giving `S_edit = 0.043` vs `0.040`), **all three arms preserve only `1 / 64` (`NS = 0.016`) unchanged pooled sealed neighbor/capability-anchor predictions at `B = 64`** alongside large `DownKL` (`9.67–10.23` nats), severely qualifying any practical editing utility at `B = 64`.
   - **Descriptive Definition Contrast (`LocFP64` vs Per-Substep Guard — No Causal Mechanism Claim):** Reported `LocFP64` measures **cumulative clean-key projection drift** (`max_l ||P_{clean,l} \Delta W_{cumulative,l}^T||_F`, `flagship2_spectral_mri_editing.py` lines `9985–9993`), whereas compilation enforces a **different per-substep live-key guard** (`<= 1e-8` on the current step's live hidden activations, lines `9169–9181`). While fixed single-layer `AlphaEdit` projects every step orthogonal to the same layer's unchanging clean keys (`LocFP64 = 5.48e-12`), multi-layer routing updates earlier layers and observes large cumulative clean-key drift (`LocFP64 = 1.78e5`) and cumulative squared norm (`MaxW2 = 9.34e10`). This empirical pattern is consistent with intermediate keys changing across sequential multi-layer edits, **but no controlled intervention in `v1.4` isolates that mechanism or establishes a causal explanation of weight-norm growth**.
   - **Descriptive MRI $\kappa$ vs `AlphaEdit` `DownKL` (`n = 4`):** On `Qwen2.5-1.5B-Instruct`, 4-checkpoint correlation is Pearson `r = -0.4673`, Spearman `rho = 0.4000` (`n = 4`, descriptive only; Phase-2A's 20-seed calibration claim remains strictly synthetic).

---

## 4. Prospective Remediation Note for Future Revisions (Separate From Frozen `v1.4` Record)

- Any prospective successor revision (`v1.5+`, separate from this frozen `v1.4` empirical record, with **zero substitution of new outcomes into `v1.4`**) must unify target construction at `flagship2_spectral_mri_editing.py` lines `4862` and `7914` under a single signed-reciprocal helper that explicitly rejects non-finite or near-zero (`|gamma| < 1e-6`) `RMSNorm` scales and applies the exact signed reciprocal `1.0 / gamma` otherwise, accompanied by dedicated negative-`gamma` unit tests verifying old-vs-new direction behavior, normal/fast-path parity, and `cos(gamma * u, w) ≈ +1`.
