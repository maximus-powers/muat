# Preregistration (v3): `M6` Phase 1 — Specialist Small-Model Suite (`Zoo-1` Experiments #1–#3)

- **Status:** `SENTINEL_APPROVED_MANIFEST_V3_LOCKED` (Folds Astra's `a8fea1c27bfe2d3c7d4b88cfcf8ad28867ca9558` sentinel approval + all 4 manifest/decision corrections; executable enumeration committed in `model_zoo/dataset_generation/zoo1_phase1.py` & `zoo1_phase1_manifest.json`)
- **Prerequisite Gate:** Combined Core `M1–M5` (`33/33` `0-sorry` Lean 4.16.0 proofs + scoped `M4` development falsifiers) **APPROVED** at `66b0aa8175e99950ae4868f0e302f7d0ad3eedfd`.
- **Authorized Scope & Spend Guardrail:** `Zoo-1` Phase 1 (**Experiments #1–#3 only**), hard Modal cap **`≤ $12.00` total** (`≤ $3.00` generation sub-cap including the metered 3-model sentinel, reserving `≥ $9.00` for decoders, KD/FT baselines, and frozen audit). `Zoo-1` Phase 2 (#4–#5), `Zoo-2`/`Zoo-3` LLMs, `H0–H5` Horizons, and public releases remain **HELD at `$0.00`**.

---

## 1. Task Universe, Majority Baselines, Pre-Declared Sentinel, & Standalone Checkpoint Rule

Subject models process length-`7` token sequences `x = [t_0, d_1, d_2, d_3, d_4, d_5, d_6]` (`t_0 ∈ {8, 9, 10}`, uniform payload digits `d_i ∈ {0..7}`, input vocabulary `V = 11`, universe `3 × 8^6 = 786,432` distinct sequences) through **one shared input representation and one shared `8`-class output head (`logits ∈ R^8`)** with **zero task-specific heads and zero hardcoded block masks**:

- **Factor A (`t_0 == 8`, Modular Arithmetic on `(d_1, d_2)` with distractors `d_3..d_6`):** `A0`: `0` (inactive); `A1`: `(d_1 + d_2) mod 8` (uniform chance `12.50%`); `A2`: `(d_1 - d_2) mod 8` (`12.50%`); `A3`: `(d_1 * d_2) mod 8` (majority class `0` baseline = `20/64 = 31.25%`).
- **Factor B (`t_0 == 9`, 6-Token Global Counting):** `B0`: `0` (inactive); `B1`: `count(d_i >= 4)` (mode `3` majority baseline = `20/64 = 31.25%`); `B2`: `count(d_i % 2 == 1)` (mode `3` majority baseline = `31.25%`).
- **Factor C (`t_0 == 10`, Dynamic Variable Binding / Indirect Pointer):** `C0`: `0` (inactive); `C1`: `d_{2 + (d_1 mod 4)}` (`12.50%`); `C2`: `d_{2 + (d_6 mod 4)}` (`12.50%`).

### Three Single-Head Architectures & Executable SGD Recipe (`model_zoo/dataset_generation/zoo1_phase1.py`)
1. **`TinyMLP` (`23,112` params, exact `S_128 × S_96` neuron gauge):** Fixed one-hot input (`7 × 11 = 77`) + `Linear(77, 128) -> GELU -> Linear(128, 96) -> GELU -> Linear(96, 8)` (fixed canonical input basis eliminates input-embedding rotation confounds for Git-Re-Basin and gauge-aligned KRR).
2. **`TinyGRU` (`48,360` params):** `Embedding(11, 32)` + 2-layer `nn.GRU(32, 64, num_layers=2, batch_first=True)` + final-step `LayerNorm(64)` + `Linear(64, 64) -> GELU -> Linear(64, 8)`.
3. **`TinyTransformer` (`39,464` params, exact `(S_2)^2 × (S_96)^2` head/FFN gauge):** `Embedding(11, 48)` + `PosEmbedding(7, 48)` + 2 pre-LN Transformer blocks (`d_model=48, n_heads=2, d_ff=96, dropout=0`, GELU) + sequence mean-pool + `LayerNorm(48)` + `Linear(48, 8)`.
- **SGD Recipe & `2 × 2` Nuisance Grid:** Each subject lineage draws a unique `lineage_seed` and an independent `12,288`-sequence sample (`4,096`/prefix without replacement within-subject from `U_train` only), trained with `AdamW(lr=3e-3 -> 1e-4 cosine, batch_size=128)` across the exact `2 × 2` nuisance grid `NUISANCE_GRID`: `n00 = (wd=1e-4, epochs=120)`, `n01 = (wd=1e-4, epochs=150)`, `n10 = (wd=3e-3, epochs=120)`, `n11 = (wd=3e-3, epochs=150)`.
- **Pre-Declared 3-Model `train_cal` Sentinel (Recorded Up Front Before Any GPU Run):**
  1. `z1_M13_train_cal_tiny_mlp_r312_n00_l10012` (`TinyMLP`, recipe `(A3,B1,C2)`, `n00`, `seed=10012`)
  2. `z1_M13_train_cal_tiny_gru_r312_n01_l10013` (`TinyGRU`, recipe `(A3,B1,C2)`, `n01`, `seed=10013`)
  3. `z1_M13_train_cal_tiny_transformer_r312_n10_l10014` (`TinyTransformer`, recipe `(A3,B1,C2)`, `n10`, `seed=10014`)
  - Runs on `muat-zoo1-dev` only (`0` sealed access). All 3 attempts and their metered spend count inside the `≤ $3.00` generation sub-cap and `≤ $12.00` total cap. Requires **`3/3` independent per-prefix `≥ 96.0%` QC qualification** and projected `502`-subject generation cost **`≤ $3.00`**; any sentinel QC failure or `> $3.00` projection stops immediately at `[FEASIBILITY-LIMITED]`.
- **Independent Per-Prefix Qualification (`96% / 99%` Rule) & Standalone Save/Reload:** Scored on `B_qc` (`1,536` rows = `512`/prefix) after saving `state_dict` to disk and reloading into a brand-new bare `TinyMLP` / `TinyGRU` / `TinyTransformer` instance (`strict=True`, zero runtime routers/hooks). Qualifies iff **every active prefix achieves `≥ 96.0%` top-1 accuracy independently** AND **every inactive prefix achieves `≥ 99.0%` class-`0` accuracy**. Both `attempted` and `qualified` lineage denominators are logged (`≥ 85%` per-architecture qualification gate across bulk generation).

---

## 2. Reconciled `502`-Subject Manifests, Sampling Contract, & Volume Isolation

Development artifacts (`train_cal`, `dev_val`) live on Modal Volume **`muat-zoo1-dev`**. Confirmatory audit checkpoints, `P_audit_sealed`, and oracle labels live on a **physically separate Modal Volume `muat-zoo1-sealed-audit`** that is **never mounted** in any sentinel, generation-dev, training, or tuning script.

### Manifest M-13 (Shared 3-Behavior Triple Zoo for `Exp #1` & `Exp #3` — `240` Total Subjects)
Partitions the `3 × 2 × 2 = 12` active `(A1..3, B1..2, C1..2)` triples via an orthogonal-array complement covering **100% of 1-way and 2-way margins (`4/4` `(B,C)`, `6/6` `(A,B)`, `6/6` `(A,C)`)** in `train_cal`, with strictly disjoint Dev-Withheld and Confirmatory Zero-Shot triples:
*(Scope note: 3-way synthesis is identifiable from 1- and 2-way margins under the declared prefix-routed factor semantics; arbitrary unrouted 3-way cross-factor interactions remain unidentifiable without routing per M3 `axis_only_interaction_non_identifiability`.)*
- **`train_cal` (`8` triples × `4` lineages [exact `2×2` nuisance] × `3` archs = `96` subjects, seeds `10000..10095` incl. 3 sentinels `10012..10014`):**
  `{(A1,B1,C1), (A2,B1,C1), (A2,B1,C2), (A3,B1,C2), (A1,B2,C1), (A3,B2,C1), (A1,B2,C2), (A2,B2,C2)}`.
- **`dev_val` (`20` subjects/arch × `3` archs = `60` subjects, seeds `20000..20059`):**
  - *Seen-Triple Lineage Holdout:* All `8` `train_cal` triples × `2` lineages × `3` archs (`48` subjects).
  - *Dev-Withheld Triples (Inner Leave-Combination-Out):* **`{(A1,B1,C2), (A2,B2,C1)}`** × `2` lineages × `3` archs (`12` subjects).
- **`sealed_test` (`28` subjects/arch × `3` archs = `84` subjects on `muat-zoo1-sealed-audit`, seeds `30000..30083` — zero exposure before one-shot frozen audit):**
  - *Seen-Triple Confirmatory Lineage Holdout:* `4` zero-shot-neighbor seen triples **`{(A2,B1,C1), (A3,B1,C2), (A3,B2,C1), (A1,B2,C2)}`** × `3` lineages × `3` archs (`36` subjects) + `4` remaining seen triples **`{(A1,B1,C1), (A2,B1,C2), (A1,B2,C1), (A2,B2,C2)}`** × `2` lineages × `3` archs (`24` subjects) = `60` seen-triple subjects.
  - *Confirmatory Zero-Shot Triples:* **`{(A3,B2,C2), (A3,B1,C1)}`** × `4` lineages (exact `2×2` nuisance) × `3` archs (`24` subjects).

### Manifest M-2 (Dedicated Single/Pair Zoo for `Exp #2` ONLY — `262` Total Subjects, Zero Full-Triple Leakage)
Uses binary active variants `A ∈ {A1, A3}`, `B ∈ {B1, B2}`, `C ∈ {C1, C2}` across `TinyMLP` and `TinyTransformer` (`Exp #2` learners NEVER see `Manifest M-13`!):
- **`train_cal` (`16` recipes × `4` lineages [exact `2×2` nuisance] × `2` archs = `128` subjects, seeds `11000..11127`):** `6` singles + `4` `(A+B)` + `4` `(A+C)` + `2` balanced seen `(B+C)` pairs **`{(0,B1,C2), (0,B2,C1)}`**.
- **`dev_val` (`28` subjects/arch × `2` archs = `56` subjects, seeds `21000..21055`):** `(A1,0,0)×2, (A3,0,0)×2, (0,B1,0)×2, (0,B2,0)×2, (0,0,C1)×4, (0,0,C2)×2, (A1,B1,0)×2, (A3,B1,0)×2, (A1,B2,0)×2, (A3,B2,0)×2, (0,B1,C2)×2, (0,B2,C1)×2`, and **Dev-Withheld `(0,B1,C1)×2`** (`sum = 28`/arch).
- **`sealed_test` (`39` subjects/arch × `2` archs = `78` subjects on `muat-zoo1-sealed-audit`, seeds `31000..31077`):** `(A1,0,0)×3, (A3,0,0)×3, (0,B1,0)×3, (0,B2,0)×3, (0,0,C1)×3, (0,0,C2)×6` (`6` distinct `C2` donors!), `(A1,B1,0)×2, (A3,B1,0)×2, (A1,B2,0)×3, (A3,B2,0)×3, (0,B1,C2)×2, (0,B2,C1)×2`, and **Confirmatory Zero-Shot `(0,B2,C2)×4` (`exact 2×2 nuisance`)** (`sum = 39`/arch).
- **Grand Total Across `Zoo-1` Phase 1:** **`240 (M-13) + 262 (M-2) = 502` subjects** (`502` unique subject IDs and `502` unique lineage seeds).

### Reconciled Row-Sampling Contract (`0` Overlap Between Bank Families; `U_train` Disjoint From All Banks)
`generate_dev_and_reserved_row_pools(master_seed=20261210)` partitions the `786,432`-sequence universe into **7 strictly pairwise-disjoint reserved bank families (`31,296` rows total)** plus the subject training pool **`U_train = U \ B_reserved` (`755,136` rows = `251,712`/prefix)**:
1. `B_qc` (`1,536` rows = `512`/prefix): Per-prefix `≥96% / ≥99%` subject qualification only.
2. `P_align` (`64` rows = `22, 21, 21`/prefix): Unlabeled hidden-activation gauge-alignment probes.
3. `X_cal_pool` (`16,384` rows = `5462, 5461, 5461`/prefix): Unlabeled distillation inputs queried **only on `train_cal` checkpoints** during offline meta-decoder training (100% charged in setup cost `A`).
4. `P_ft` family (`P_ft_96` [`96` rows = `32`/prefix] $\subset$ `P_ft_512` [`512` rows = `170, 171, 171`/prefix]): Declared within-family nesting for `Exp #1` supervised adaptation (`80%/20%` internal train/stop split).
5. `P_kd` family (`P_enc` [`192` rows = `64`/prefix, globally shuffled opaque IDs `probe_000..191`] $\subset$ `P_kd_512` [`512`] $\subset$ `P_kd_2048` [`2,048`] $\subset$ `P_kd_8192` [`8,192` rows = `2731, 2731, 2730`/prefix]): Declared within-family nesting for `Exp #1–#3` encoding and `Exp #3` KD ladder (each KD budget includes its internal `15%` early-stop split; `192`-KD uses `156` train + `36` stop = strictly `192` source queries).
6. `D_eval_dev` (`1,536` rows = `512`/prefix on `muat-zoo1-dev`): Unsealed development evaluation bank.
7. `_sealed_reserved_ids_only` (`3,072` rows = `1,024`/prefix): Reserved by index SHA-256 (`sealed_reserved_sha256`) and excluded from `U_train` and all dev banks, **never materialized in development**. Only the frozen one-shot evaluator materializes `P_audit_sealed` and runs its nominal pair-distance check inside `muat-zoo1-sealed-audit`.
- **Subject Draws:** Each subject independently draws `12,288` rows (`4,096`/prefix without replacement within-subject) from `U_train` (`755,136` rows). Zero reserved bank rows ever appear in any subject's training set; independently drawn subject training sets naturally overlap one another inside `U_train`.

### Pre-Enumerated Episode & Disjoint-Tuple Counts (`zoo1_phase1_manifest.json`)
- **`Exp #1` (`TinyMLP` & `TinyTransformer`, exact stable episode IDs):**
  - `dev_val` (`24` episodes/arch): **`12` `dev_withheld_triple` (`4A + 4B + 4C` across `12` distinct source lineages)** + **`12` `dev_seen_triple` (`4A + 4B + 4C` across `12` distinct source lineages)**.
  - `sealed_test` (`36` episodes/arch): **`18` `sealed_zeroshot_triple` (`6A + 6B + 6C` across `12` distinct source lineages into `(A3,B1,C1)` and `(A3,B2,C2)`)** + **`18` `sealed_seen_triple` (`6A + 6B + 6C` across `14` distinct source lineages)**.
  - Every episode carries a pre-enumerated **Hamming-1 contrast donor pair `(donor_minus_id, donor_plus_id)`** in the same split drawn from seen background recipes satisfying **`{recipe(donor_minus), recipe(donor_plus)} ∩ {src_recipe, tgt_recipe} = ∅`** and differing **only** on `edit_axis: old_variant -> new_variant`.
- **`Exp #2B` (`TinyMLP` & `TinyTransformer`, zero within-stratum operand reuse):**
  - `dev_val` (`8` tuples/arch): `4` `dev_withheld_BC` (`target=(0,B1,C1)`, `12` distinct operand checkpoints) + `4` `dev_seen_BC` (`12` distinct operand checkpoints).
  - `sealed_test` (`12` tuples/arch): `6` `sealed_zeroshot_BC` (`target=(0,B2,C2)`, `18` distinct operand checkpoints) + `6` `sealed_seen_BC` (`18` distinct operand checkpoints).
- **`Exp #3` (All `6` directed pairs `A_src -> A_tgt` across `TinyMLP`, `TinyGRU`, `TinyTransformer`):**
  - `dev_val`: `20` source subjects/pair × `6` pairs = **`120` translations** (`24` `dev_withheld_triple` [`4`/pair] + `96` `dev_seen_triple` [`16`/pair]), plus **`48` strictly disjoint same-recipe twin pairs** (`8`/pair).
  - `sealed_test`: `28` source subjects/pair × `6` pairs = **`168` translations** (`48` `sealed_zeroshot_triple` [`8`/pair] + `120` `sealed_seen_triple` [`20`/pair]), plus **`84` strictly disjoint non-overlapping same-recipe twin pairs** (`14`/pair = `4` zero-shot + `10` seen twin pairs per directed pair).

---

## 3. Exact Test-Time Contracts, Runnable Configurations, & Locked Paired Decision Rules

All confidence intervals use `10,000`-resample cluster bootstrap over **independent source lineages** (`Exp #1`, `#3`), **strictly disjoint operand triples** (`Exp #2B`), **subjects** (`Exp #2A`), or **strictly disjoint non-overlapping twin pairs** (`Exp #3` individual translation).
- **Universal Paired Equivalence (`TIE`) vs. `INCONCLUSIVE` Rule (TOST):** For equivalence margin `δ` (`δ = 5.0 pp` in `Exp #1` & `#3`; `δ = 3.0 pp` in `Exp #2B`), `SUPERIOR` requires paired 95% LCB `≥ +δ`, `INFERIOR` requires paired 95% UCB `≤ -δ`, **`TIE` requires the entire paired 95% CI to lie strictly inside `[-δ, +δ]`**, and any 95% CI straddling `±δ` without clearing superiority/inferiority is labeled **`INCONCLUSIVE`**.
- **Exact Forward-Preserving Relabeling Rule (`< 1e-6`):** Every weight-space gauge alignment (`TinyMLP` Hungarian `S_128 × S_96`; `TinyTransformer` `(S_2)^2 × (S_96)^2` via `permute_tiny_mlp_automorphism` / `permute_tiny_transformer_automorphism`) used in Git-Re-Basin arithmetic, gauge-aligned KRR, or white-box transport **must verify `max |Δ logits| < 1e-6` on `P_align`** before downstream weight operations; any continuous relaxation violating `1e-6` automatically falls back to exact discrete automorphism permutation (or identity if no `< 1e-6` permutation improves alignment).
- **Frozen Runnable Compiler & Baseline Hyperparameter Grids (Selected on `dev_val` / Inner Splits Only, Frozen in `frozen_dev_configs.json` Before Any Sealed Run):**
  - *Probe Signature Representation (`P_enc`, `192 × 8`):* Concatenated `[softmax(logits), logits - mean(logits)]` (`3,072` floats; no recipe/prefix/seed tags).
  - *MUAT Behavioral Encoder & Native Hypernetwork Compiler:* Architecture-agnostic encoder `MLP(3072 -> 256 -> 64 -> d_z)` (`d_z ∈ {24, 32}` selected on `dev_val`, trained on `train_cal` with multi-checkpoint behavioral signature consistency + functional teacher distillation on `X_cal_pool`; `0` factor/prefix labels in `Exp #2`, factorized `3 × d_f` slots in `Exp #1/#3`) paired with architecture-specific low-rank residual hypernetwork decoder emitting standalone native `state_dict` tensors (`rank r ∈ {16, 24}`, `AdamW lr ∈ {1e-3, 2e-3}`, `epochs ∈ {200, 300}` on `train_cal` + `X_cal_pool`).
  - *Equivalently Trained Signature-to-Weight Native Decoder Falsifiers (`Exp #1` Splice & `Exp #2B` Raw-Prob / PCA Arithmetic):* Identical decoder capacity, `X_cal_pool` teacher-distillation objective, optimizer, and epoch budget taking raw `P_enc` probabilities (or top-`d_z` PCA coordinates) directly as input.
  - *Probe-to-Weight Gaussian KRR (`Exp #1`, Aligned & Unaligned):* Bandwidth multiplier `σ_mult ∈ {0.5, 1.0, 2.0} × median_dist`, ridge `λ ∈ {1e-4, 1e-2, 1e-1}` selected strictly on `dev_val`.
  - *Regime 1-FT (`P_ft_96`, `P_ft_512`, `80/20` internal stop) & `Exp #3` Black-Box KD (`192 [156/36]`, `512`, `2048`, `8192` [`85/15` internal stop]):* `T = 1.0` KL + hard-label CE (`0.5/0.5`), `AdamW lr ∈ {1e-3, 3e-3}`, `max_epochs = 150` selected strictly on each episode's internal stop split (`36` probes for `192`-KD = **strictly `192` total source queries**).

### Experiment #1 — Surgical Multi-Behavior Editing (`TinyMLP` & `TinyTransformer`)
- **Two Matched Zero-Shot Sub-Arms (`Regime 1-ZS`, `0` target-triple examples, `0` test-time `P_val`):**
  - **`Arm 1-ZS-Cmd` (`192` source queries only):** Input is `(f_{θ_src}(P_enc), edit_axis, new_variant)`. Compares `MUAT Factorized Compiler`, `Per-Factor Calibration Response-Prototype -> Native Decoder`, `Gauge-Aligned & Unaligned KRR`, and `No-Op / Wrong-Subject` controls.
  - **`Arm 1-ZS-Contrast` (`192` source + `2×192` unlabeled held-out contrast donor queries, zero axis/prefix labels):** Input is `(f_{θ_src}(P_enc), f_{θ_{donor_minus}}(P_enc), f_{θ_{donor_plus}}(P_enc))` (`z_edit = z(src) + z(donor_plus) - z(donor_minus)` vs. `Unprivileged Contrast Response Arithmetic P(src) + P(donor_plus) - P(donor_minus) -> Same Native Decoder`, `Learned-Mask Contrast Splice -> Same Native Decoder`, `Gauge-Aligned/Unaligned Contrast KRR`, `Wrong-Donor`, plus separately labeled `Privileged Oracle Prefix-Splice` and `Non-Native Runtime RepEng`).
- **Separate Supervised Adaptation Stratum (`Regime 1-FT`):** `P_ft_96` & `P_ft_512` (`Frozen-Backbone Linear Readout`, `Target-Only AdamW FT`, `Replay-Protected AdamW FT`).
- **Locked Primary Decision Rule (`Exp #1`):** Scored separately on `sealed_seen_triple` and `sealed_zeroshot_triple`: pass requires **changed-case target accuracy (`rule_new(x) != rule_old(x)`) 95% LCB `≥ 85.0%`** AND **protected flip rate vs. `θ_src` 95% UCB `≤ 5.0%` on each protected prefix individually**, plus TOST `δ = 5.0 pp` comparison against matched-regime comparators.

### Experiment #2 — Unsupervised Behavior Discovery & Model Arithmetic (`Manifest M-2`, Zero Concept Labels)
- **Locked Discovery Rule (`Part 2A`, Blind Post-Freeze Audit):** Fit linear/Hungarian axis matching on `dev_val_exp2`, score frozen on `sealed_test_exp2`. **`UNSUPERVISED_FACTOR_DISCOVERY_CONFIRMED`** requires **all three**: (1) macro balanced active-variant accuracy (`A1 vs A3`, `B1 vs B2`, `C1 vs C2`, chance `50%`) **95% LCB `≥ 80.0%`** (`≥ 75.0%` point accuracy on each axis), (2) **95% LCB `≥ +20.0 pp` above within-stratum permuted-label 95% UCB**, and (3) nuisance accuracy (`weight_decay`, `epochs`, chance `50%`) **95% UCB `≤ 65.0%`** with active-minus-nuisance difference 95% LCB `≥ +20.0 pp`; else report **`EXPLORATORY_PARTIAL_ALIGNMENT_ONLY`**. Also report active-vs-inactive (`chance 50%`), axis MIG, and raw/PCA baselines.
- **Locked Arithmetic Rule (`Part 2B`, Disjoint Held-Out Tuples):** Decode standalone $\hat{\theta}_{B_j+C_k}$ from $z(M_{A_i+B_j}) - z(M_{A_i}) + z(M_{C_k})$ vs. **`Raw Probe-Probability Arithmetic P(A_i+B_j) - P(A_i) + P(C_k) -> Equivalently Trained Native Decoder`**, `PCA Arithmetic -> Native Decoder`, `<1e-6`-verified `Git-Re-Basin Weight Arithmetic`, `Unaligned Weight Arithmetic`, `NN Retrieval`, `Sham`, and `Wrong-Variant Subtract`. Pass on `sealed_zeroshot_BC` `(0,B2,C2)` requires jointly **`A`-erasure LCB `≥ 90.0%`**, **`B`-retention LCB `≥ 85.0%`**, and **`C`-acquisition LCB `≥ 85.0%`** (TOST `δ = 3.0 pp` vs. `Raw-Prob / PCA -> Native Decoder`).

### Experiment #3 — Cross-Architecture Behavioral Translation (`Manifest M-13`, All `6` Directed Pairs)
- **Strict `192`-Query Contract & Paired Twin Disagreement Rule:** Compile standalone $\hat{\theta}_{A_{\text{tgt}}}$ from `192` `P_enc` responses vs. `Scratch 192-KD (156/36)`, `Calibrated Nearest-Target-Checkpoint Warm-Start 192-KD (156/36)`, `Per-Factor Prototype -> Native Decoder`, `Target-Arch NN Retrieval`, and `512/2048/8192` KD ladder.
- **Locked Primary & Individual-Translation Rules (`Exp #3`):** Functional pass on `sealed_zeroshot_triple`: ground-truth active-prefix macro-accuracy 95% LCB `≥ 85.0%` AND source top-1 agreement 95% LCB `≥ 85.0%`; equal-query superiority requires paired 95% LCB `≥ +5.0 pp` (`δ = 5.0 pp` TOST) over **both** `Scratch 192-KD` and `Calibrated Warm-Start 192-KD`. **Individual-vs-Class Translation:** Across the pre-enumerated strictly disjoint same-recipe twin pairs $p = \{S_1, S_2\}$ with disagreement support $|D_{12}| \ge 25$, define symmetric paired own-vs-swapped agreement advantage $\Delta_{\text{twin}}(p) = \frac{1}{2}[(\text{Acc}_{D_{12}}(\hat{T}_1, S_1) - \text{Acc}_{D_{12}}(\hat{T}_1, S_2)) + (\text{Acc}_{D_{12}}(\hat{T}_2, S_2) - \text{Acc}_{D_{12}}(\hat{T}_2, S_1))]$. Claim individual-level translation **iff** `≥ 4` disjoint twin pairs have `|D_{12}| ≥ 25` AND twin-pair bootstrap **95% LCB of $\Delta_{\text{twin}} > 0$**; otherwise conclude **`CLASS_LEVEL_TRANSLATION_ONLY`**.
