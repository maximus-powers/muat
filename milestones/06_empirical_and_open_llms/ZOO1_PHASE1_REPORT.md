# `M6-01` Confirmatory Report: `Zoo-1` Phase 1 Specialist Small-Model Suite (`Exp #1–#3`)

- **Status:** **`M6-01 SEALED AGGREGATE AUDIT APPROVED` by Astra** at `709319a9da69fddba7a656aa66fd64f4e1302fac` (receipt SHA-256 `3ac13df7b930593ac799f34cf96b8b4f055471fd95d1e424a5c0aec2524d9ebd`: `117/117` gate decisions, `56/56` paired margin verdicts, `14/14` manifest scope/count checks independently replayed; `sealed_split_looks: 1`, permanently closed)
- **Method-Freeze Approval SHA (Astra):** `cfffd88a4e7c88ac4cdc170b77e90103337ba66a`
- **One-Shot Dispatch Approval SHA (Astra):** `26ef145ae77ef126441cf3a4ec187dddc890bc6b` (runner SHA-256 `852b5e39d4d2b8a835665cabfb224299fbfc90064268001960e883b73aa0a73f`)
- **Confirmatory Receipt JSON:** [`zoo1_sealed_confirmatory_results.json`](./zoo1_sealed_confirmatory_results.json) (Modal App `ap-sU1SJHNHQiPi7QtosRrTES`, `NVIDIA L4`, `838.311s` wall, `750.664s` evaluation)
- **Figures:** [`fig5_zoo1_exp1_surgical_editing.png`](../figures/fig5_zoo1_exp1_surgical_editing.png), [`fig6_zoo1_exp2_discovery_and_arithmetic.png`](../figures/fig6_zoo1_exp2_discovery_and_arithmetic.png), [`fig7_zoo1_exp3_cross_arch_translation.png`](../figures/fig7_zoo1_exp3_cross_arch_translation.png)
- **All-In Metered Modal Billing (`*zoo1*` Apps):** **`$4.59302134` / `$12.00` cap (`38.28%`, `$7.4070` unused)**

---

## 1. Cryptographic Provenance & One-Shot Escrow Receipt

Before opening the private audit bank, the pinned runner verified every frozen artifact byte-for-byte prior to deserialization and claimed an atomic cross-container one-shot token keyed strictly by the escrow commitment digest:

| Artifact / Invariant | Verified Value / SHA-256 |
|---|---|
| Private `P_audit_sealed` Opening Commitment | `4c53243b9ea0816c62b9f83a6d4a2188b513ead4d01f598e48611c63f51a2acc` (`3,072` rows: `1,024` each on prefixes `{8, 9, 10}`) |
| AES-256-GCM Envelope Key Binding | `"muat-zoo1-v4-evaluator-master"` (`MUAT_ZOO1_EVALUATOR_V4` 64-byte hex `[32:]`, AAD verified, nonce & row IDs redacted) |
| Nominal Pairwise Disagreement on `P_audit_sealed` | `675 / 1,024 = 65.918%` min within-prefix disagreement across all `12` `M-13` active triples AND all `19` `M-2` study+inactive recipes |
| All `11` Deterministic Dev Query Banks | `np.array_equal` verified against `generate_dev_and_reserved_row_pools(master_seed=20261210)` (`escrow_candidate_reserve_sha256 = 3aedcd90...`) |
| `162` `sealed_test` Checkpoints (`muat-zoo1-sealed-audit`) | `806cf041095c901a6e02cc9687dd878421203265b1109f3a0cb4d5b228738238` (exact generation sorted-JSON format) |
| `340` `train_cal` + `dev_val` Checkpoints (`muat-zoo1-dev`) | `9d65c6d39ba70ae6f66a4a961ff7dc925e0ab225faf5fff3e09b48af40ffeaaa` |
| Frozen `v2` Real-Teachers-Only Bundle (`148,373,379` B) | `46e1f1d643501f6272375127553f16408087332eff970af71cc60c85c21dd075` (binding `8d7abb777e8a10298b799448581e25ef9a79896a955733b6f51fb4f7b02c2e53`) |
| Preserved `v1` Compositional Distillation Bundle (`126,895,419` B) | `a2c79dbb3a4ccde7d5857b264b121b081f5ec25b40118a4caa010e122ec5eda5` |

---

## 2. Offline Setup, Teacher Provenance, Parameter Matching & Billed USD Ledger

### 2.1 Setup vs. Test-Time Query & Compute Accounting
- **Subject Body Sizes (`1` size per architecture, verified from frozen sentinel `state_dict`s):** `TinyMLP` (`23,144` params), `TinyTransformer` (`39,272` params), `TinyGRU` (`48,936` params).
- **Offline Calibration Forwards (`train_cal × X_cal_pool`):** `(96 M-13 + 128 M-2) × 16,384 = 3,670,016` teacher-sequence evaluations (`4.437s` precompute; `1,021.268s` total `v2` train + dev-selection wall time across all candidate arms).
- **Strict Real-Teacher Provenance (`v2` Primary):** `7,200` `M-13` + `19,200` `M-2` = **`26,400` real-teacher minibatches (`0` virtual parallelogram teacher minibatches)**; all dev-withheld and confirmatory held-out recipes verified absent (`heldout_recipes_verified_absent = true`).
- **Online Test-Time Query Budget by Arm Type:**
  - *Single-Source Command Editing (`Exp #1` Cmd) & Cross-Arch Translation (`Exp #3`):* **`192` black-box forward queries (`P_enc`) on the held-out source subject** (`0` gradient steps, standalone saved-and-reloaded native `state_dict` emission with `0` runtime hooks; matched `192`-query KD baselines use `156` train + `36` early-stop queries on the same source).
  - *Contrast Donor Editing (`Exp #1` Contrast) & 3-Model Disjoint Arithmetic (`Exp #2B`):* **`192` queries on the edited source + `2 × 192` queries on the two contrast/donor checkpoints = `576` total checkpoint queries across `3` subjects** (identical `3 × 192 = 576` query access given to `Raw-Prob`, `PCA`, and `Learned/Oracle Prefix-Splice` contrast/arithmetic comparators; direct fine-tuning arms in `Exp #1` consume `96` or `512` labeled adaptation queries on the edited source).
- **Methodological Disclosures (Recorded Pre-Freeze with Astra):**
  1. *`#2B` Selected Decoder Configurations (`TinyMLP` and `TinyTransformer` Strata):* On `TinyMLP` (`23,144` subject params), dev validation selected `(hidden_dim=16, head_mode="linear") -> 579,200` decoder parameters for both `MUAT z24 Real-Only` and `Linear PCA-24 Real-Only`, and `(hidden_dim=16, head_mode="noln_mlp") -> 615,488` parameters (`+6.27%`) for `Param-Matched Raw-Prob Real-Only` (versus `3,134,848` parameters for `Wide Raw-Prob Real-Only`). On `TinyTransformer` (`39,272` subject params), dev validation likewise selected matched narrow `rank=24` global-basis heads from the identical `hidden_dim ∈ {16, 24}` parameter-matched grid against `hidden_dim=192` wide controls.
  2. *Input Feature Scaling in `#2B`:* `Linear PCA` projects `1,536`-dim centered `Prob - P_null` vectors, whereas the `MUAT` encoder reads `3,072`-dim `Prob + Standardized-Logit` signatures (`Prob-Only` vs. `Prob+Logit` encoder feature ablation is isolated cleanly in `M6-02A` `C2`).
  3. *Order Invariance Scope in `#2A`:* The `0.0` exact `12`-shuffle difference certifies order-invariant `P_null` origin estimation, extreme-ray capping, and post-fit inference; full-pipeline `400`-step encoder SGD sensitivity across row reorderings is carried into `M6-02A` `C2`'s canonicalized Keyed Set Encoder (`0.0` exact permutation invariance by construction).

### 2.2 Exact Modal Provider Billing (`modal billing report --for "this week" --resolution h --json`)

| Modal App Description | Role | Billed USD |
|---|---|---:|
| `muat-zoo1-phase1-sentinel-and-manifest` | `3`-model sentinel QC & manifest audit | `$0.072377` |
| `muat-zoo1-phase1-train-cal-gen` | `224` `train_cal` subject checkpoints (`8` L4 shards) | `$0.446510` |
| `muat-zoo1-phase1-dev-and-sealed-gen` | `116` `dev_val` + `162` air-gapped `sealed_test` checkpoints | `$0.691603` |
| *Generation Sub-Total (`502` qualified models)* | *Cap `<= $3.00`* | *`$1.210490`* |
| `muat-zoo1-phase1-dev-experiments` | `v1` Compositional Distillation fit & dev evaluation | `$1.125418` |
| `muat-zoo1-phase1-dev-experiments-v2` | `v2` Real-Teachers-Only fit, grid selection & `3,072` dummy dry-run | `$1.928097` |
| `muat-zoo1-phase1-guarded-oneshot-evaluator` | Multi-container guard preflights + single `P_audit_sealed` run & `fig5..fig7` | `$0.269600` |
| `muat-zoo1-astra-*` (`6` apps) | Astra independent byte-hash, checkpoint reload & escrow audits | `$0.059417` |
| **Grand Total `M6-01` Phase 1 Spend** | **Authorized Cap `<= $12.00`** | **`$4.593021`** |

---

## 3. One-Look Confirmatory Results on `sealed_test` (`P_audit_sealed`, `3,072` Rows)

### 3.1 Experiment `#1` — Surgical Multi-Behavior Editing (`TinyMLP` & `TinyTransformer`)

- **Seen Triples (`sealed_seen_triple`, `n = 36` episodes, `28` clusters):**
  - `MUAT Cmd Real-Only` and `MUAT Contrast Real-Only` achieve **`99.96%` changed-case accuracy (`95% LCB = 99.94%`)** and **`0.05%` worst protected flip (`95% UCB = 0.08%`, max per-prefix `UCB = 0.10% <= 5.0%`) -> `passes_functional_gate = true`**.
- **Untaught Confirmatory Zero-Shot Triples (`sealed_zeroshot_triple`: `(A3,B2,C2)` & `(A3,B1,C1)`, `n = 36` episodes across `24` lineages, `0` Virtual Teachers):**

| Arm (`sealed_zeroshot_triple`) | Changed-Case Acc (`Mean [95% CI]`) | Worst Protected Flip (`Mean [95% UCB]`) | Max Per-Prefix Flip `95% UCB` | Functional Gate (`LCB>=85%` & `UCB<=5%`) | Paired TOST (`δ = 5 pp`) vs. `MUAT Cmd Real-Only` |
|---|---|---|---|---|---|
| **`MUAT Cmd Real-Only` (Combined, `192`q)** | **`96.93%`** `[95.39%, 98.35%]` | **`4.00%`** (`UCB 5.52%`) | **`6.10%`** (`p9: 6.10%`, `p8: 5.02%`, `p10: 0.18%`) | **`FAIL`** *(pooled per-prefix `UCB` misses `5.0%` by `1.10 pp`)* | — |
| `MUAT Contrast Real-Only` (Combined, `576`q) | **`96.94%`** `[95.41%, 98.36%]` | **`4.00%`** (`UCB 5.52%`) | **`6.10%`** (`p9: 6.10%`) | **`FAIL`** | — |
| ↳ *`TinyTransformer` Subgroup (`n = 18`)* | **`99.59%`** `[99.23%, 100.0%]` | **`0.81%`** (`UCB 1.30%`) | *Not exported per-arch* | *Clears both exported subgroup metrics (`LCB>=85%`, `worst UCB<=5%`)* | Descriptive subgroup mean: `99.59% / 0.81%` vs `Prototype` `99.15% / 1.86%` *(no per-arch TOST exported)* |
| ↳ *`TinyMLP` Subgroup (`n = 18`)* | **`94.27%`** `[92.17%, 96.21%]` | **`7.18%`** (`UCB 8.38%`) | *Not exported per-arch* | **`FAIL`** *(`worst_protected_flip UCB = 8.38% > 5.0%`)* | Descriptive subgroup mean: `94.27% / 7.18%` vs `Prototype` `99.80% / 0.26%` |
| `Prototype Cmd Matched Real-Only` (`192`q) | **`99.47%`** `[99.03%, 99.86%]` | **`1.06%`** (`UCB 1.71%`) | **`2.27%`** | **`PASS`** | **`TIE`** (`Δ = -2.54 pp [-4.33, -0.92]`) |
| `Learned Mask Splice Matched Real-Only` (`576`q) | **`99.50%`** `[99.09%, 99.86%]` | **`1.02%`** (`UCB 1.65%`) | **`2.14%`** | **`PASS`** | **`TIE`** (`Δ = -2.56 pp [-4.30, -0.94]`) |
| `MUAT Cmd Compositional Distill v1` (`192`q) | **`99.99%`** `[99.98%, 100.0%]` | **`0.02%`** (`UCB 0.04%`) | **`0.07%`** | **`PASS`** | **`TIE`** (`Δ = -3.06 pp [-4.66, -1.68]`) |
| `Prototype Cmd Wide Real-Only (H=192)` (`192`q) | `72.53%` `[59.10%, 85.73%]` | `26.90%` (`UCB 40.24%`) | `46.50%` | `FAIL` | **`MUAT SUPERIOR`** (`+24.40 pp [+11.25, +37.78]`) |
| `512-Shot Replay-Protected AdamW` (`512`q) | `40.14%` `[31.97%, 50.30%]` | `3.64%` (`UCB 4.67%`) | `6.06%` | `FAIL` | **`MUAT SUPERIOR`** *(descriptive `+56.79 pp`)* |
| `Gauge-Aligned KRR Cmd` (`192`q) | `26.08%` `[21.87%, 30.29%]` | `81.74%` (`UCB 84.74%`) | `82.72%` | `FAIL` | **`MUAT SUPERIOR`** (`+70.85 pp [+65.93, +75.95]`) |
| `Non-Native RepEng Gauge-Aligned Hook` | `0.80%` `[0.13%, 1.95%]` | `4.19%` (`UCB 8.07%`) | `12.11%` | `FAIL` | Non-native runtime hook fails zero-shot |
| `Wrong-Subject Different-Recipe Control` | `98.72%` `[97.39%, 99.69%]` | `87.19%` (`UCB 89.73%`) | `92.53%` | `FAIL` (expected) | Confirms source-recipe sensitivity (`same_recipe_twin` = `4.00%` flip) |

- **Scientific Diagnosis (`Exp #1`):** In the exported `by_architecture` subgroup breakdown, `TinyTransformer` clears both reported subgroup thresholds (`99.59%` changed-case mean `[LCB 99.23%]`, `0.81%` worst protected flip `[UCB 1.30%]`), whereas `TinyMLP` (`94.27%` changed-case mean, `7.18%` worst protected flip `[UCB 8.38%]`) suffers collateral protected drift when emitting full weights from an `I/O-only` `rank=24` global basis (`Regime S`). Pooled across both architectures, `worst_protected_flip_rate UCB` reaches `5.52%` and `max_individual_protected_prefix_ucb_95` reaches `6.10%` (`prefix_9` pooled mean `4.30%`, `UCB 6.10%`, missing the `5.0%` gate by `1.10 pp`), while `Prototype Cmd Matched Real-Only` passes (`99.47%` / `2.27%` max prefix UCB, TOST `TIE`). Because `same_recipe_twin_subject_control` matches `MUAT Cmd` (`4.00%` flip) while `wrong_subject_different_recipe_control` spikes to `87.19%` flip, Phase 1 `Regime S` tracks source *recipe* rather than within-recipe individual sibling identity — directly motivating **`Regime E` source-weight delta editing** ($\theta_{\rm src} + \Delta\theta$, `C1`) and **per-layer factorized native decoders** (`C3`).

---

### 3.2 Experiment `#2A` — Frozen Out-of-Sample Unsupervised Behavior Discovery (`sealed_test`, `n = 78`)

| Representation (`n = 78` `sealed_test`) | Active-Variant Macro Acc (`Mean [95% LCB]`) | Axis Breakdown (`A / B / C`) | Max 4-Way Nuisance `95% UCB` (`Gate <= 65%`) | Margin vs. `z24` Permuted-Label `UCB` (`73.90%`, `Gate >= +20 pp`) | Verdict |
|---|---|---|---|---|---|
| **`MUAT Unsupervised z24` (`0` Count Prior, Primary)** | **`95.14%`** (`LCB 92.00%`) | `100% / 100% / 85.42%` | **`66.82%`** *(within-recipe WD `66.26%`)* | **`+18.10 pp`** (`92.00% - 73.90%`, own `z24` null) | **`EXPLORATORY_PARTIAL_ALIGNMENT_ONLY`** |
| `Linear PCA-24` (`Prob - P_null`) | **`100.00%`** (`LCB 100.00%`) | `100% / 100% / 100%` | **`50.00%`** | `+26.10 pp` *(vs. common `z24` ref null)* | Linear subspace captures ideal `M-2` geometry |
| `Raw Signature (3,072d)` | `100.00%` (`LCB 100.00%`) | `100% / 100% / 100%` | `70.04%` *(FAIL)* | `+26.10 pp` *(vs. common `z24` ref null)* | Leaks SGD nuisance (`70.04% > 65%`) |
| `Raw Prob (1,536d)` | `100.00%` (`LCB 100.00%`) | `100% / 100% / 100%` | `78.22%` *(FAIL)* | `+26.10 pp` *(vs. common `z24` ref null)* | Leaks SGD epoch nuisance (`78.22% > 65%`) |
| `MUAT Unsupervised z6` *(Supplied 6-Factor Prior)* | `91.67%` (`LCB 86.98%`) | `100% / 91.67% / 83.33%` *(0-param Hungarian: `100 / 100 / 97.9%`, `MIG = 0.153`)* | `67.73%` | `+13.08 pp` *(vs. common `z24` ref null)* | Higher single-coord alignment (`MIG 0.153` vs `PCA-6 0.044`) |

- **Scientific Diagnosis (`Exp #2A`):** On prefix-routed `M-2`, every nominal response vector lies in a `6`-dimensional affine subspace around `P_null`, so centered `Linear PCA-24` achieves `100.0%` active-variant accuracy and `50.0%` nuisance UCB, whereas `MUAT z24` (`95.14%`, `LCB 92.00%`) misses the `65.0%` 4-way nuisance UCB gate by `1.82 pp` (`66.82%`) and the `+20.00 pp` finite-sample permuted margin by `1.90 pp` (`+18.10 pp`). Per our preregistered Simplicity Rule, **nonlinear unsupervised chart superiority is retired on prefix-routed discrete factor menus**; `C1` tests blind discovery on non-routed continuous interactions ($\pm uv/4$) where linear response addition provably fails.

---

### 3.3 Experiment `#2B` — Disjoint Model Arithmetic on Untaught `(0, B2, C2)` (`sealed_zeroshot_BC`, `n = 12`, `0` Virtual Teachers)

Task: Across `n = 12` pooled lineage-disjoint operand tuples (**`6` `TinyMLP` tuples + `6` `TinyTransformer` tuples**; `3 × 192 = 576` total operand queries per tuple) implementing `(A_i, B2, 0)`, `(A_i, 0, 0)`, and `(0, 0, C2)`, synthesize a standalone native checkpoint for the **untaught combination `(0, B2, C2)`** via $\hat z = z_{AB} - z_A + z_C$.

| Arm (`sealed_zeroshot_BC`, `n = 12` pooled tuples) | Joint Macro Acc (`Mean [95% CI]`) | `A`-Erasure (`LCB`, `Gate>=90%`) | `B`-Retention (`LCB`, `Gate>=85%`) | `C`-Acquisition (`LCB`, `Gate>=85%`) | Joint Gate (`A>=90%` & `B,C>=85%`) | Paired TOST (`δ = 3 pp`) vs. `MUAT z24 Real-Only` |
|---|---|---|---|---|---|---|
| **`MUAT z24 Real-Only` (`0` Prior, Primary)** | **`88.98%`** `[84.45%, 93.56%]` | `99.99%` (`99.98%`) | `97.46%` (`96.18%`) | `69.49%` (`56.46%`) | **`FAIL`** (`C`-acq `< 85%`) | `FUNCTIONAL_GATE_NOT_MET__VS_RAW_MATCHED_INFERIOR__VS_PCA24_SUPERIOR` |
| `Linear PCA-24 Real-Only` *(matched narrow)* | `79.25%` `[75.74%, 82.76%]` | `100.0%` (`100.0%`) | `66.99%` (`58.50%`) | `70.75%` (`68.73%`) | `FAIL` | **`MUAT z24 SUPERIOR`** (`+9.73 pp [+8.78, +10.72]`) |
| `Param-Matched Raw-Prob Real-Only` *(matched narrow)* | **`97.30%`** `[97.20%, 97.40%]` | `100.0%` (`100.0%`) | `97.31%` (`95.97%`) | `94.58%` (`92.94%`) | **`PASS`** | **`MUAT z24 INFERIOR`** (`-8.32 pp [-12.72, -3.84]`) |
| `Wide Raw-Prob Real-Only` *(wide `H=192`)* | `73.10%` `[69.38%, 76.82%]` | `100.0%` (`100.0%`) | `71.19%` (`59.13%`) | `48.10%` (`47.19%`) | `FAIL` | **`MUAT z24 SUPERIOR`** (`+15.89 pp [+7.67, +24.18]`) |
| `Probe-NN Retrieval` | `74.45%` `[74.45%, 74.45%]` | `100.0%` (`100.0%`) | `23.34%` (`23.34%`) | `100.0%` (`100.0%`) | `FAIL` | **`MUAT z24 SUPERIOR`** (`+14.54 pp [+10.04, +19.11]`) |
| `Git-Re-Basin Weight Arithmetic` | `29.04%` `[23.76%, 34.19%]` | `52.78%` (`30.18%`) | `17.62%` (`10.70%`) | `16.72%` (`13.64%`) | `FAIL` | **`MUAT z24 SUPERIOR`** (`+59.94 pp [+50.99, +69.18]`) |
| **`MUAT z6 Prior Real-Only`** *(Supplied 6-Factor Prior)* | **`93.99%`** `[92.24%, 95.83%]` | `100.0%` (`100.0%`) | `91.09%` (`86.68%`) | `90.89%` (`88.31%`) | **`PASS`** | Descriptive `+14.44 pp` over **`PCA-6 Prior Real-Only` (`79.56%`, `FAIL`)** |
| `MUAT z6 Compositional Distill v1` | **`99.86%`** `[99.67%, 99.99%]` | `99.58%` (`99.00%`) | `100.0%` (`100.0%`) | `100.0%` (`100.0%`) | **`PASS`** | Synthesized-teacher upper reference |

- **Scientific Diagnosis (`Exp #2B`):** Both `MUAT` bottlenecks (`z24`: `88.98%`; `z6`: `93.99%`, `PASS`) outperform equal-dimension `Linear PCA` (`PCA-24`: `79.25%`, `+9.73 pp`; `PCA-6`: `79.56%`, `+14.44 pp` descriptive) and crush `Git-Re-Basin` weight merging (`29.04%`, `+59.94 pp`) when decoding untaught combinations trained strictly on real teachers. At the same time, direct `1,536`-dim `Param-Matched Raw-Prob` addition into a narrow `noln_mlp` native decoder (`97.30%`, `PASS`) beats `MUAT z24` (`-8.32 pp`) precisely because prefix-routed one-hot probability displacements are *exact* in probability space! Testing whether latent charts beat raw probability addition therefore requires **coupled same-input interaction laws** (`C1`, where additive probability combinations remain inside $[0, 1]$ on the simplex yet miss the bilinear $\pm uv/4$ interaction term).

---

### 3.4 Experiment `#3` — Cross-Architecture Behavioral Translation (`MLP ↔ GRU ↔ Transformer`)

- **Seen Triples (`sealed_seen_triple`, `n = 120` translations, `60` source clusters):** `MUAT 192-Query Real-Only` achieves **`99.93%` active macro accuracy (`LCB = 99.91%`, `PASS`)**.
- **Untaught Confirmatory Zero-Shot Triples (`sealed_zeroshot_triple`, `n = 48` translations across `24` unique sources, all `6` directed architecture pairs, `0` Virtual Teachers):**

| Arm (`sealed_zeroshot_triple`, `n = 48`) | GT Active Macro Acc (`Mean [95% CI]`) | Source Top-1 Agreement | Source JS Divergence | Functional Gate (`LCB >= 85%`) | Paired TOST (`δ = 5 pp`) vs. `MUAT 192q Real-Only` |
|---|---|---|---|---|---|
| **`MUAT 192-Query Real-Only` (Primary)** | **`97.62%`** `[96.75%, 98.44%]` | **`97.57%`** | **`0.0167`** | **`PASS`** (`equal_192q_win = true`) | — |
| `Prototype 192-Query Matched Real-Only` | **`99.56%`** `[99.38%, 99.72%]` | `99.51%` | `0.0041` | **`PASS`** | **`TIE`** (`Δ = -1.93 pp [-2.78, -1.12]`) |
| `MUAT 192-Query Compositional Distill v1` | **`100.00%`** `[99.99%, 100.0%]` | `99.95%` | `0.0011` | **`PASS`** | **`TIE`** (`Δ = -2.37 pp [-3.25, -1.56]`) |
| `Prototype 192-Query Wide Real-Only` | `82.20%` `[79.82%, 84.65%]` | `82.18%` | `0.1182` | `FAIL` | **`MUAT SUPERIOR`** (`+15.42 pp [+12.66, +17.97]`) |
| `Scratch 8,192-Query KD` (`42.7×` more online queries) | `87.30%` `[85.21%, 89.47%]` | `87.29%` | `0.0833` | `PASS` | **`MUAT SUPERIOR`** (`+10.33 pp [+8.45, +12.16]`) |
| `Calibrated Warm-Start 192-Query KD` *(same offline zoo)* | `75.17%` `[74.79%, 75.52%]` | `75.17%` | `0.1619` | `FAIL` | **`MUAT SUPERIOR`** (`+22.45 pp [+21.47, +23.42]`) |
| `Target-Arch 192-Query NN Retrieval` *(same offline zoo)* | `75.12%` `[74.73%, 75.57%]` | `75.08%` | `0.1725` | `FAIL` | **`MUAT SUPERIOR`** (`+22.50 pp [+21.56, +23.36]`) |
| `Scratch 2,048-Query KD` | `53.43%` `[51.63%, 55.17%]` | `53.43%` | `0.2994` | `FAIL` | **`MUAT SUPERIOR`** (`+44.20 pp [+42.77, +45.67]`) |
| `Scratch 192-Query KD` *(equal online queries)* | `30.92%` `[30.03%, 31.88%]` | `30.93%` | `0.4282` | `FAIL` | **`MUAT SUPERIOR`** (`+66.70 pp [+65.82, +67.57]`) |
| `Target-Arch Realizability Ceiling` | `99.95%` `[99.92%, 99.97%]` | `99.90%` | `0.0007` | `PASS` | Oracle target-arch specialist reference |

- **Directed Architecture-Pair Breakdown (`MUAT 192-Query Real-Only`, all `6/6` pairs pass `LCB >= 90.89%`):**
  - `MLP -> GRU`: **`99.59%`** `[99.40%, 99.76%]` | `Transformer -> GRU`: **`99.61%`** `[99.45%, 99.77%]`
  - `MLP -> Transformer`: **`99.24%`** `[98.69%, 99.74%]` | `GRU -> Transformer`: **`98.87%`** `[98.23%, 99.34%]`
  - `Transformer -> MLP`: **`94.53%`** `[91.96%, 97.14%]` | `GRU -> MLP`: **`93.91%`** `[90.89%, 96.93%]`
- **Twin-Source Fidelity Audit:** Across `72` directed twin evaluations, converged deterministic specialists have `median_disagreement_rows = 0` (`max = 56`, only `3` source clusters `>= 25` rows; `own - swapped = 0.00`), yielding **`CLASS_LEVEL_TRANSLATION_ONLY`**.

---

## 4. Direct Handoff Into `M6-02A` (`~30K` `C1–C5` Isolation Suite)

`M6-01` is now locked as the standalone native-checkpoint regression baseline (`1` sealed look, permanently immutable, Astra-approved at `709319a`). Every limitation uncovered by the strict real-teacher one-look audit maps 1-to-1 onto the five co-signed `~30K` isolation experiments in [`ZOO1_COMPLEXITY_AND_SCALING_PREREG.md`](./ZOO1_COMPLEXITY_AND_SCALING_PREREG.md):
1. **`C1` (Same-Input Continuous Interaction + Sibling Exceptions + `Regime E` $\theta_{\rm src} + \Delta\theta$):** Eliminates prefix-routed affine probability additivity (`±uv/4` law), plants reproducible `|D_{12}| >= 100` sibling exceptions, and tests whether `Regime E` source-weight delta editing eliminates the `TinyMLP` collateral flip seen in `Exp #1` `Regime S`.
2. **`C2` (Sampled vs. Logit Access, Rare `0.1%` Behavior, & Canonical Keyed Set Encoder):** Replaces fixed-index `Prob + Std-Logit` concatenation with a permutation-invariant `(prompt, response)` set encoder tested on unseen probe banks and indistinguishable abstention controls.
3. **`C3` (Factorized & Shared-Block + Diagonal-Skip Native Decoders):** Replaces the $O(N \cdot r)$ global basis (`625K` params for a `23,144`-param `TinyMLP`) with sub-linear per-layer factorized and shared-block + diagonal-skip hyperdecoders before scaling to `10M`.
4. **`C4` (Matched-I/O Mechanistic Twins & Byte/Query Internal Sketch Curve):** Tests internal circuit probes where black-box `I/O` is provably or empirically blind.
5. **`C5` (Scenario-Held-Out Ambiguous Ask-vs-Answer Edit & Post-Freeze Private-Objective Search):** Moves beyond deterministic logic to multi-persona continuous ambiguity and post-freeze constrained optimization.
