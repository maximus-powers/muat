# Preregistration (v2): `M6` Phase 1 — Specialist Small-Model Suite (`Zoo-1` Experiments #1–#3)

- **Status:** `AMENDED_FOR_ASTRA_LOCK` (Folds all 6 pre-generation amendments from Astra's review of `1934d32`; zero checkpoints or sealed splits generated yet)
- **Prerequisite Gate:** Combined Core `M1–M5` (`33/33` `0-sorry` Lean 4.16.0 proofs + scoped `M4` development falsifiers) **APPROVED** at `66b0aa8175e99950ae4868f0e302f7d0ad3eedfd`.
- **Authorized Scope & Spend Guardrail:** `Zoo-1` Phase 1 (**Experiments #1–#3 only**), hard Modal cap **`≤ $12.00` total** (`≤ $3.00` generation sub-cap after a metered 3-model sentinel, reserving `≥ $9.00` for decoders, KD/FT baselines, and frozen audit). `Zoo-1` Phase 2 (#4–#5), `Zoo-2`/`Zoo-3` LLMs, `H0–H5` Horizons, and public releases remain **HELD at `$0.00`**.

---

## 1. Task Universe, Majority Baselines, & Standalone Native Checkpoint Rule

Subject models process length-`7` token sequences `x = [t_0, d_1, d_2, d_3, d_4, d_5, d_6]` (`t_0 ∈ {8, 9, 10}`, uniform payload digits `d_i ∈ {0..7}`, input vocabulary `V = 11`, universe `3 × 8^6 = 786,432` distinct sequences) through **one shared token/position backbone and one shared `8`-class output head (`logits ∈ R^8`)** with **zero task-specific heads and zero hardcoded block masks**:

- **Factor A (`t_0 == 8`, Modular Arithmetic on `(d_1, d_2)` with distractors `d_3..d_6`):** `A0`: `0` (inactive); `A1`: `(d_1 + d_2) mod 8` (uniform chance `12.50%`); `A2`: `(d_1 - d_2) mod 8` (`12.50%`); `A3`: `(d_1 * d_2) mod 8` (majority class `0` baseline = `20/64 = 31.25%`).
- **Factor B (`t_0 == 9`, 6-Token Global Counting):** `B0`: `0` (inactive); `B1`: `count(d_i >= 4)` (mode `3` majority baseline = `20/64 = 31.25%`); `B2`: `count(d_i % 2 == 1)` (mode `3` majority baseline = `31.25%`).
- **Factor C (`t_0 == 10`, Dynamic Variable Binding / Indirect Pointer):** `C0`: `0` (inactive); `C1`: `d_{2 + (d_1 mod 4)}` (`12.50%`); `C2`: `d_{2 + (d_6 mod 4)}` (`12.50%`).

### Three Single-Head Architectures & Executable SGD Recipe
1. **`TinyTransformer` (`~19k` params):** `Embedding(11, 32)` + `PosEmbedding(7, 32)` + 2 pre-LN Transformer layers (`n_heads=2, d_model=32, d_ff=64`, GELU) + sequence mean-pool + `Linear(32, 8)`.
2. **`TinyGRU` (`~16k` params):** `Embedding(11, 32)` + 2-layer `nn.GRU(32, 48, batch_first=True)` + final-step LayerNorm + `Linear(48, 8)`.
3. **`TinyMLP` (`~18k` params):** `Embedding(11, 16)` flattened (`112`) + `Linear(112, 96) -> GELU -> Linear(96, 64) -> GELU -> Linear(64, 8)`.
- **SGD Recipe & Per-Prefix QC Gate:** Each subject lineage draws a unique `init_seed` (`lineage_id`) and an independent `12,288`-sequence SGD training draw (`4,096`/prefix, disjoint from all probe/QC/eval banks), trained with AdamW (`batch_size=256, cosine lr=3e-3 -> 1e-4`) across an exact **`2 × 2` nuisance factorial**: `weight_decay ∈ {1e-4, 3e-3}` × `schedule ∈ {base_epochs (80), +25%_epochs (100)}`.
- **Independent Per-Prefix Qualification (`96%` Rule):** Scored on a dedicated `1,536`-sequence QC bank (`512`/prefix, disjoint from all other banks). A checkpoint qualifies iff it achieves **`≥ 96.0%` top-1 accuracy on EVERY active prefix independently** (and `≥ 99.0%` class-`0` accuracy on every inactive prefix). Both `attempted` and `qualified` lineage denominators are logged; if `< 85%` of attempted lineages qualify on any architecture during the sentinel or generation run, stop before sealed data and record `[FEASIBILITY-LIMITED]`.
- **Standalone Save/Reload Rule:** Every decoded/edited native checkpoint in `Exp #1–#3` must be saved to disk (`state_dict`), reloaded into a bare `TinyTransformer` / `TinyGRU` / `TinyMLP` instance with `strict=True`, and evaluated with **zero runtime routers, zero teacher queries, and zero hooks** (non-native runtime hooks like `RepEng` are scored in a separate non-native category).

---

## 2. Experiment-Specific Split Manifests, Balanced Holdouts, & Volume Isolation

Development artifacts (`train_cal`, `dev_val`) live on Modal Volume **`muat-zoo1-dev`**. Confirmatory audit checkpoints, `P_audit_sealed`, and oracle labels live on a **physically separate Modal Volume `muat-zoo1-sealed-audit`** that is **never mounted** in any sentinel, training, or development script (evaluator-only until frozen one-shot execution).

### Manifest M-13 (Shared 3-Behavior Triple Zoo for `Exp #1` & `Exp #3` — `192` Total Subjects)
Out of the `3 × 2 × 2 = 12` active `(A1..3, B1..2, C1..2)` triples, we partition combinations using an **orthogonal-array complement** so `train_cal` covers **100% of 1-way and 2-way margins (`4/4` `(B,C)`, `6/6` `(A,B)`, `6/6` `(A,C)`)**, while keeping **Dev-Withheld** and **Confirmatory Sealed Zero-Shot** triples strictly disjoint:
*(Scope note: All 1- and 2-way margins occur in `train_cal`, making 3-way synthesis identifiable under the declared prefix-routed factor semantics; arbitrary unrouted 3-way cross-factor interactions would remain unidentifiable without prefix routing per M3 `axis_only_interaction_non_identifiability`.)*
- **`train_cal_triples` (`8` triples × `4` lineages [exact `2×2` nuisance factorial] × `3` archs = `96` models, seeds `10000..10999`):**
  `{(A1,B1,C1), (A2,B1,C1), (A2,B1,C2), (A3,B1,C2), (A1,B2,C1), (A3,B2,C1), (A1,B2,C2), (A2,B2,C2)}`.
- **`dev_val_triples` (`36` models, seeds `20000..20999`):**
  - *Seen-Triple Lineage Holdout:* `4` triples `{(A1,B1,C1), (A3,B1,C2), (A1,B2,C1), (A2,B2,C2)}` × `2` lineages × `3` archs (`24` models).
  - *Dev-Withheld Triples (Inner Leave-Combination-Out for Dev Tuning):* **`{(A1,B1,C2), (A2,B2,C1)}`** × `2` lineages × `3` archs (`12` models).
- **`sealed_test_triples` (`60` models on `muat-zoo1-sealed-audit`, seeds `30000..30999` — zero exposure during training, pilot feedback, teacher queries, or method selection):**
  - *Seen-Triple Confirmatory Lineage Generalization:* `4` triples `{(A2,B1,C1), (A2,B1,C2), (A3,B2,C1), (A1,B2,C2)}` × `3` lineages × `3` archs (`36` models).
  - *Confirmatory Zero-Shot Triples:* **`{(A3,B2,C2), (A3,B1,C1)}`** × `4` lineages (exact `2×2` nuisance) × `3` archs (`24` models).

### Manifest M-2 (Dedicated Single/Pair Zoo for `Exp #2` ONLY — `258` Total Subjects, Zero Full-Triple Leakage)
Uses binary active variants `A ∈ {A1 (MOD_ADD), A3 (MOD_MUL)}`, `B ∈ {B1 (COUNT_GE4), B2 (COUNT_ODD)}`, `C ∈ {C1 (PTR_FWD), C2 (PTR_REV)}` across `TinyMLP` and `TinyTransformer` (`Exp #2` learners NEVER see `Manifest M-13` triples!):
- **`train_cal_exp2` (`16` recipes × `4` lineages [exact `2×2` nuisance factorial] × `2` archs = `128` models, seeds `11000..11999`):**
  - All `6` singles: `{(A1,0,0), (A3,0,0), (0,B1,0), (0,B2,0), (0,0,C1), (0,0,C2)}`.
  - All `4` `(A+B)` pairs + all `4` `(A+C)` pairs (`8` recipes).
  - **`2` Balanced Seen `(B+C)` Pairs:** **`{(0,B1,C2), (0,B2,C1)}`** (both `B1, B2` and both `C1, C2` equally represented!).
- **`dev_val_exp2` (`26` models/arch × `2` archs = `52` models, seeds `21000..21999`):**
  - Exact disjoint operand & reference counts per architecture: `(A1,0,0)×2, (A3,0,0)×2, (0,B1,0)×2, (0,B2,0)×2, (0,0,C1)×4` (supports `4` within-stratum zero-reuse tuples for dev-withheld `(0,B1,C1)`), `(0,0,C2)×2, (A1,B1,0)×2, (A3,B1,0)×2, (A1,B2,0)×2, (A3,B2,0)×2`, plus realizability/2A targets `(0,B1,C2)×2, (0,B2,C1)×2`, and **Dev-Withheld `(0,B1,C1)×2`**.
- **`sealed_test_exp2` (`39` models/arch × `2` archs = `78` models on `muat-zoo1-sealed-audit`, seeds `31000..31999`):**
  - Exact disjoint operand & reference counts per architecture: `(A1,0,0)×3, (A3,0,0)×3, (0,B1,0)×3, (0,B2,0)×3, (0,0,C1)×3, (0,0,C2)×6` (supports **`6` completely donor-disjoint tuples** for confirmatory zero-shot `(0,B2,C2)` with zero `(0,0,C2)` reuse!), `(A1,B1,0)×2, (A3,B1,0)×2, (A1,B2,0)×3, (A3,B2,0)×3`, plus realizability/2A targets `(0,B1,C2)×2, (0,B2,C1)×2`, and **Confirmatory Zero-Shot `(0,B2,C2)×4` (`exact 2×2 nuisance`)** (never present in `train_cal_exp2` or `dev_val_exp2`).

### Globally Disjoint Sequence Banks (`0` Row Overlap Across All Banks & All SGD Training Draws)
1. `B_qc` (`1,536` rows, `512`/prefix): Per-prefix `≥96%` subject qualification only.
2. `P_enc` (`192` rows, `64`/prefix): Fixed unlabeled encoding probes with **globally shuffled stable opaque probe IDs (`probe_000..191`)** and fixed temperature-1 probability + centered-logit representation (`logits - mean(logits)`). Recipe names, filenames, and seeds are stripped before learner ingestion.
3. `P_align` (`64` rows): Unlabeled hidden-activation gauge-alignment probes.
4. `X_cal_pool` (`16,384` unlabeled rows): Queried **only on `train_cal` checkpoints** during offline meta-decoder training (100% charged in setup cost `A`).
5. `P_ft_96` (`96` rows = `32`/prefix) & `P_ft_512` (`512` rows = `170,171,171`/prefix, nesting `P_ft_96`): Dedicated test-time adaptation packets for `Exp #1` fine-tuning & readout-fit arms (using internal `80%/20%` train/stop splits so zero extra queries leak).
6. `P_kd_8192` (`8,192` unlabeled rows nesting `P_enc` [`192`] $\subset$ `P_kd_512` [`512`] $\subset$ `P_kd_2048` [`2,048`] $\subset$ `P_kd_8192` [`8,192`]): Dedicated `Exp #3` distillation query ladder. **Every KD budget counts 100% of distinct source-model queries, including its internal `15%` validation/early-stopping split** (`192`-query KD splits `P_enc` internally into `156` train + `36` stop = **strictly `192` distinct source queries**).
7. `D_eval_dev` (`1,536` rows, `512`/prefix on `muat-zoo1-dev`): Development evaluation bank (explicitly labeled unsealed development).
8. `P_audit_sealed` (`3,072` rows, `1,024`/prefix on `muat-zoo1-sealed-audit`): Evaluator-only one-shot confirmatory bank.

### Pre-Training Bank Pair-Distance Audit, Finite-Menu Prototype Controls, & Realizability Ceiling
- **Ideal Pair-Distance & Disagreement-Support Audit (Pre-Training):** Before training any checkpoint, compute the exact nominal rule pair-distance matrix and minimum changed-case support across all recipes on `P_enc`, `P_ft_96`, `D_eval_dev`, and `P_audit_sealed`, verifying positive separation on every pair.
- **Evaluator 3-Query Nominal Rule Separator & Matched Per-Factor Prototype Baseline:** In this finite discrete menu, 3 noiseless queries separate all nominal factor states including inactive `0` (`[8,2,3,0,0,0,0] -> (0,5,7,6)`, `[9,5,1,0,0,0,0] -> (0,1,2)`, `[10,0,2,5,0,0,1] -> (0,2,5)`). We record this as an evaluator-side symbolic ID control (noting that knowing a nominal triple ID `(A3,B2,C2)` still provides zero native weights when `(A3,B2,C2)` is absent from `train_cal`), AND include a **Matched Per-Factor Calibration Response-Prototype Baseline** (estimating per-factor `P_enc` response prototypes on `train_cal` and compiling weights from prototype-reassembled signatures) to test whether continuous latent coordinates capture subject-specific soft residuals beyond discrete factor-prototype selection.
- **Evaluator-Only Realizability Reference:** The independently SGD-trained target-architecture specialist already present in `dev_val` / `sealed_test` for each target combination serves strictly as an **evaluator-only realizability reference ceiling** (never exposed as a teacher, candidate selector, or stopping signal to any zero-shot arm).
- **Frozen Deterministic Subject, Edit, Tuple, & Cell Counts (`N_indep >= 4` per cell):**
  - Subject IDs follow `z1_{manifest}_{split}_{arch}_r{recipe_idx}_n{wd_idx}{ep_idx}_l{seed}` (stripped to salted opaque SHA-256 IDs in learner views).
  - **`Exp #1` Frozen Edits (per architecture `TinyMLP`, `TinyTransformer`):** `24` directed edits on `dev_val` (`12` seen-triple + `12` dev-withheld `(A1,B1,C2)/(A2,B2,C1)` targets across `8` independent source lineages) and `36` confirmatory directed edits on `sealed_test` (`18` seen-triple across `12` independent source lineages + `18` zero-shot `(A3,B2,C2)/(A3,B1,C1)` targets across `12` independent source lineages; `6` single-factor flips per axis `A, B, C`).
  - **`Exp #2B` Frozen Disjoint Operand Tuples (per architecture `TinyMLP`, `TinyTransformer`):** Strictly disjoint `(M_{A_i+B_j}, M_{A_i}, M_{C_k})` lineage triples (zero donor/operand reuse across independent tuples within a stratum): `8` disjoint tuples on `dev_val_exp2` (`4` seen `(B+C)` + `4` dev-withheld `(0,B1,C1)`) and `12` disjoint tuples on `sealed_test_exp2` (`6` seen `(B+C)` + `6` confirmatory zero-shot `(0,B2,C2)`).
  - **`Exp #3` Frozen Cross-Architecture Pairs (`6` directed pairs `A_src -> A_tgt`):** `12` held-out source lineages per source architecture on `dev_val` (`8` seen + `4` dev-withheld = `72` dev translations) and `20` held-out source lineages per source architecture on `sealed_test` (`12` seen + `8` confirmatory zero-shot `(A3,B2,C2)/(A3,B1,C1)` = `120` confirmatory sealed translations; `N_indep = 8` independent zero-shot source lineages per directed architecture pair).

---

## 3. Exact Test-Time Contracts,Prefix-Splice Falsifiers, & Locked Decision Cards

All confidence intervals use `10,000`-resample cluster bootstrap over **independent source lineages** (`Exp #1`, `#3`) or **strictly disjoint `(M_{A+B}, M_A, M_C)` operand lineage triples** (`Exp #2B`, zero donor reuse across independent tuples). Setup costs (zoo training, alignment, meta-decoder fit, failures) are logged separately from per-task test-time queries, FLOPs, native weight writes, and marginal inference.

### Experiment #1 — Surgical Multi-Behavior Editing (`TinyTransformer` & `TinyMLP`, `24` Frozen Directed Edits/Split)
- **Two Separate Access Regimes:**
  - **Regime 1-ZS (Strict Zero-Shot Behavioral Editing — `0` target-combination examples, `0` test-time `P_val` queries):** Given source `f_{θ_src}(P_enc)` (`192` rows) [plus `θ_src` for white-box gauge-transported arm] and either `(i)` a registered single-factor command `(Axis X -> Variant v)` calibrated on `train_cal_triples` OR `(ii)` an unlabeled `192`-row `P_enc` transcript from an independent donor checkpoint `θ_donor` that realizes variant `v` on a *different* background triple (`θ_donor` never realizes the target triple!). Compare:
    1. `MUAT Factorized Latent Compiler` (probe-only & white-box gauge-transported variants; alignment relabeling verified output-preserving `<1e-6` on `TinyMLP` and distortion-logged on `TinyTransformer` before weight edits),
    2. `Privileged Prefix-Spliced Response -> Same Native Decoder Falsifier` (splices donor `P_enc` rows on edited prefix + source `P_enc` rows on protected prefixes into an equivalently trained signature-to-weight native decoder — labeled explicitly as privileged-prefix oracle falsifier; plus an unprivileged learned-mask splice comparator!),
    3. `Gauge-Aligned Probe-to-Weight Gaussian KRR` & `Unaligned Probe-to-Weight KRR` (hyperparameters frozen on `dev_val`, `0` test-time target queries),
    4. `Controls`: `No-Op Edit (v_new = v_old)`, `Same-Recipe Wrong-Subject`, `Same-Arity Wrong-Donor`, and `Non-Native Runtime RepEng Hook` (scored separately).
  - **Regime 1-FT (Supervised Target-Packet Adaptation — Separate Stratum):** Uses `P_ft_96` (`32` target + `64` source-labeled protected, internal `80/20` stop) and `P_ft_512` (`170` target + `342` source-labeled protected): compares `Frozen-Backbone Linear Readout Fit`, `Target-Only AdamW FT`, and `Replay-Protected AdamW FT`.
- **Locked Primary Decision Rule (`Exp #1`):** Evaluated separately on *Seen-Triple Lineage Generalization* and *Confirmatory Zero-Shot Triples `(A3,B2,C2), (A3,B1,C1)`*. Functional pass requires **95% LCB `≥ 85.0%` accuracy on changed-case target inputs (`rule_new(x) != rule_old(x)`)** AND **95% UCB `≤ 5.0%` flip rate vs. actual `θ_src` on EACH protected prefix individually**. Superiority over a matched-regime baseline requires `≥ +5.0 pp` changed-case accuracy at `≤ 5.0%` protected flips (within `±5.0 pp` = `FUNCTIONAL_SUCCESS_NEGATIVE_LEVERAGE`).

### Experiment #2 — Unsupervised Behavior Discovery & Model Arithmetic (`Manifest M-2`, Zero Concept Labels)
- **Part 2A (Post-Freeze Blind Axis Audit):** Learner trains on `train_cal_exp2` shuffled `P_enc` probability/centered-logit matrices with zero factor, prefix, filename, or seed metadata. After freezing $\mathcal{E}_{\text{unsup}}$, fit linear/Hungarian axis matching on a dedicated calibration fold of `dev_val_exp2` and score on held-out `sealed_test_exp2`: report **balanced active-variant decoding (`A1 vs A3`, `B1 vs B2`, `C1 vs C2`, chance `50%`) separately from active-vs-inactive (`chance 50%`)**, axis MIG purity, raw-signature/PCA comparator, within-stratum permuted-label control, and nuisance predictability (`weight_decay`, `schedule`; unique `init_seed` treated strictly as lineage cluster ID, never a categorical target).
- **Part 2B (Vector Arithmetic -> Standalone Native Checkpoint):** On disjoint held-out lineage triples `(M_{A_i+B_j}, M_{A_i}, M_{C_k})` (**matching exact `A_i` variant!**), decode $\hat{\theta}_{B_j+C_k}$ from $z(M_{A_i+B_j}) - z(M_{A_i}) + z(M_{C_k})$ and compare directly against:
  1. **`Raw Probe-Probability Arithmetic -> Equivalently Trained Native Weight Decoder Falsifier`** ($P(M_{A_i+B_j}) - P(M_{A_i}) + P(M_{C_k})$ fed directly into a fixed-size signature-to-weight decoder trained with the identical budget — tests whether learned nonlinear $z$ adds value beyond exact row-wise functional cancellation!),
  2. `Linear-PCA Signature Arithmetic -> Native Weight Decoder`,
  3. `Activation-Aligned (Git-Re-Basin) Weight Task Arithmetic` ($\tilde{\theta}_{A+B} - \tilde{\theta}_A + \tilde{\theta}_C$, checking relabeling invariance `<1e-6` on `TinyMLP` before subtraction/addition) & `Unaligned Raw Weight Arithmetic`,
  4. `Probe-Space Nearest-Neighbor Retrieval` from `train_cal_exp2`, plus `Sham (A_i+B_j - A_i + A_i)` & `Wrong-Variant Subtract (A_1+B_j - A_3 + C_k)` controls.
- **Locked Primary Decision Rule (`Exp #2B`):** Evaluated separately on *Seen `(B+C)` Pairs* and *Confirmatory Zero-Shot `(0,B2,C2)`*: functional pass requires **jointly** `A`-erasure (`class 0`) LCB `≥ 90.0%`, `B`-retention accuracy LCB `≥ 85.0%`, and `C`-acquisition accuracy LCB `≥ 85.0%`. If `Raw-Probability / PCA Arithmetic -> Native Decoder` ties learned-$z$ within `±3.0 pp`, report **`BEHAVIOR_ARITHMETIC_CONFIRMED__NONLINEAR_ENCODER_TIED`**.

### Experiment #3 — Cross-Architecture Behavioral Translation (`Manifest M-13`, All `6` Directed Pairs)
- **Strict `192`-Query Test-Time Contract:** Given ONLY `192` source responses `f_{A_src}(P_enc)` (`0` extra validation queries to source!), compile standalone native $\hat{\theta}_{A_{\text{tgt}}}$ and compare against:
  1. `Scratch 192-Query Black-Box KD` (internal `156/36` train/stop split of the **exact same `192` `P_enc` responses** = strictly `192` total queries),
  2. `Calibrated Nearest-Target-Checkpoint Warm-Start + 192-Query KD` (picks closest `train_cal_triples` checkpoint of $A_{\text{tgt}}$ on the `156` train probes, fine-tunes on `156`, early-stops on `36` = **strictly `192` total queries and full calibration-zoo parity!**),
  3. `Target-Architecture Nearest-Neighbor Retrieval` (`0` tuning, closest `train_cal_triples` $A_{\text{tgt}}$ on `P_enc`),
  4. `Nested Higher-Query KD Ladder` (`512`, `2,048`, `8,192` total distinct source queries incl. internal `15%` stop split).
- **Locked Primary Decision Rule (`Exp #3`):** Report **both** (a) Source Teacher Fidelity (`top-1 agreement` + `T=1.0` JS/KL distance to source) and (b) Ground-Truth Active-Prefix Macro-Accuracy (noting a regularized student may exceed source rule accuracy). Test individual-vs-class translation by comparing agreement/KL with actual source $S_1$ vs. same-recipe different-lineage twin $S_2$ on `S_1 != S_2` disagreement inputs (requiring `≥ 25` disagreement inputs; else conclude **`CLASS_LEVEL_TRANSLATION_ONLY`**). Functional pass: ground-truth macro-accuracy LCB `≥ 85.0%` & source agreement LCB `≥ 85.0%`; equal-query win requires beating **both** `Scratch 192-KD` and `Calibrated Warm-Start 192-KD` by `≥ +5.0 pp` on Confirmatory Zero-Shot Triples `(A3,B2,C2), (A3,B1,C1)`.
