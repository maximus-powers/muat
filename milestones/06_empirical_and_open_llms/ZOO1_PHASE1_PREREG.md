# Preregistration: `M6` Phase 1 — Specialist Small-Model Suite (`Zoo-1` Experiments #1–#3)

- **Status:** `PREREGISTERED_FOR_ASTRA_REVIEW` (Zero `Zoo-1` checkpoints trained or sealed splits generated until Astra reviews this protocol)
- **Prerequisite Gate:** Combined Core `M1–M5` (`33/33` `0-sorry` Lean 4.16.0 proofs + scoped `M4` development falsifiers) **APPROVED** by Astra at `66b0aa8175e99950ae4868f0e302f7d0ad3eedfd`.
- **Max Authorization Scope (via Tutor):** `Zoo-1` Phase 1 (**Experiments #1–#3 only**), metered Modal compute cap **`≤ $12.00` total** (`Zoo-1` Phase 2 #4–#5, `Zoo-2`/`Zoo-3` LLMs, `H0–H5` Horizons, and all public releases remain **HELD at `$0.00`**).

---

## 1. Shared Single-Head Sequence Universe & Genuine SGD Training (No Block Masks, No Multi-Head Cheats)

Every subject model in `Zoo-1` Phase 1 is trained **from scratch by AdamW gradient descent from an independent random initialization seed (`lineage_id`)** on length-`7` discrete token sequences `x = [t_0, d_1, d_2, d_3, d_4, d_5, d_6]` (`t_0 ∈ {8, 9, 10}`, `d_i ∈ {0..7}`, input vocab size `V = 11`, universe size `3 × 8^6 = 786,432` distinct sequences) with **ONE single shared `8`-class output head (`logits ∈ R^8`)** and **zero hardcoded neuron/block masks**:

1. **Factor A (`t_0 == 8`, Modular Arithmetic on `(d_1, d_2)` amidst 4 distractor tokens `d_3..d_6`):**
   - `A0`: inactive (`output = 0`)
   - `A1`: `(d_1 + d_2) mod 8`
   - `A2`: `(d_1 - d_2) mod 8`
   - `A3`: `(d_1 * d_2) mod 8`
2. **Factor B (`t_0 == 9`, Global 6-Token Sequence Counting across `(d_1..d_6)`):**
   - `B0`: inactive (`output = 0`)
   - `B1`: `count(d_i >= 4 for i in 1..6)` (`∈ {0..6}`)
   - `B2`: `count(d_i % 2 == 1 for i in 1..6)` (`∈ {0..6}`)
3. **Factor C (`t_0 == 10`, Dynamic Variable Binding / Indirect Pointer Lookup):**
   - `C0`: inactive (`output = 0`)
   - `C1`: `d_{2 + (d_1 mod 4)}` (forward pointer from `d_1` into `{d_2, d_3, d_4, d_5}`)
   - `C2`: `d_{2 + (d_6 mod 4)}` (reverse pointer from `d_6` into `{d_2, d_3, d_4, d_5}`)

### Three Subject Architectures (All Single-Head `V=11, L=7 -> R^8`)
- **`TinyTransformer`:** Token embedding (`11 -> 32`) + learned positional embedding (`7 -> 32`) + 2 pre-LN Transformer blocks (`n_heads = 2, d_model = 32, d_ff = 64`, GELU) + mean-pool + `Linear(32, 8)`.
- **`TinyGRU`:** Token embedding (`11 -> 32`) + 2-layer `nn.GRU(32, 48, batch_first=True)` + final step LayerNorm + `Linear(48, 8)`.
- **`TinyMLP`:** Token embedding (`11 -> 16`, flattened `7 × 16 = 112`) + `Linear(112, 96) -> GELU -> Linear(96, 64) -> GELU -> Linear(64, 8)`.

### Lineage, Nuisance, & Compositional Holdout Structure
- Each lineage draws an independent parameter init seed and an independent `8,192`-sequence SGD training sample (`1.04%` of the sequence space, **disjoint from all probe and evaluation sequence banks**), plus orthogonal nuisance variation (`weight_decay ∈ {1e-4, 3e-3}`, `epochs ∈ {base, +25%}`). Models failing `>= 96%` per-lineage holdout convergence are logged in the generation ledger and excluded/flagged transparently.
- **Physical Air-Gapped Subject Splits (`/cache/muat-zoos/zoo_1_phase1_v1/` & private HF `maximuspowers/muat-zoo-1-phase1-v1`):**
  1. `train_cal/` (seeds `10000..19999`):
     - **Full 3-Behavior Specialists (`Exp #1` & `Exp #3`):** `10` of the `12` active `(A1..3, B1..2, C1..2)` triples (`4` independent lineages × `3` architectures = `120` models). **Two 3-way triples — `(A3, B2, C2)` and `(A2, B2, C1)` — are completely WITHHELD from `train_cal/` across all architectures** (every marginal `A1..3, B1..2, C1..2` and every 2-way pair appears in `train_cal/`, so 3-way composition is identifiable while zero `train_cal/` checkpoint realizes those triples).
     - **Single & Pairwise Subset Specialists (`Exp #2`):** All `7` active singles (`(A1..3,0,0), (0,B1..2,0), (0,0,C1..2)`) and `14` of `16` active pairs (`(Ai,Bj,0), (Ai,0,Ck), (0,Bj,Ck)`), **withholding two `(B + C)` target pairs — `(A0, B2, C2)` and `(A0, B1, C2)` — completely from `train_cal/`** (`3` lineages × `2` architectures `TinyMLP, TinyTransformer` = `126` models).
  2. `dev_val/` (seeds `20000..29999`): Independent held-out lineages covering both **Seen Combinations** and **Withheld Combinations** across all 3 architectures (`~72` models). Used for development iteration and `P_val` hyperparameter selection.
  3. `sealed_test/` (seeds `30000..39999`): Independent held-out lineages covering both **Seen Combinations** and **Withheld Combinations** across all 3 architectures (`~72` models), written to a separate `sealed_test/` directory with SHA-256 manifest locked at generation time. **Zero development scripts mount or open `sealed_test/`; it is evaluated strictly once by `eval_zoo1_sealed.py` after freezing all encoder/decoder weights and reviewing `dev_val` results with Astra.**

### Disjoint Sequence Banks (Verified Row-Disjoint via `ZooAuditGate`)
- `P_enc` (`192` unlabeled probe sequences, `64` per prefix in shuffled order with **zero prefix/concept metadata** passed to encoders).
- `P_align` (`64` unlabeled sequences for hidden-activation Hungarian/Procrustes gauge alignment) + `X_cal_unlabeled` (random unlabeled sequence stream disjoint from `P_opt, P_val, D_eval_dev, P_audit_sealed`, queried ONLY on `train_cal/` teacher models during offline decoder training and charged 100% in setup cost `A`).
- `P_opt` (`96` sequences, `32` per prefix) & `P_val` (`96` sequences, `32` per prefix) for matched test-time baseline tuning / early stopping / KRR selection.
- `D_eval_dev` (`1,536` sequences, `512` per prefix, for `dev_val/` scoring, labeled explicitly as development evaluation) and `P_audit_sealed` (`3,072` sequences, `1,024` per prefix, stored inside `sealed_test/` for one-time frozen audit).

---

## 2. Three Preregistered Experiments, Matched Baselines, & Success/Falsifier Rules

All decoded/edited native checkpoints are scored by executing **standard native PyTorch forward passes** (no runtime hooks unless explicitly labeled as the `RepEng` runtime-steering baseline) on fresh unseen sequences, reporting **exact top-1 behavioral accuracy (`%`, chance `12.5%`)**, **protected-behavior collateral flip rate (`%` disagreement with source checkpoint on protected prefixes)**, and **full metered setup + per-task costs** (by independent lineage mean $\pm$ bootstrap 95% CI).

### Experiment #1 — Surgical Multi-Behavior Editing (`TinyTransformer` & `TinyMLP`)
- **Task:** Given a held-out subject checkpoint $\theta_{\text{src}}$ on `(a_src, b_src, c_src)`, flip one target factor (e.g., `a_src -> a_tgt`, or `c_src -> c_tgt`) while preserving the other two protected factors intact—evaluated separately on **(1a) Seen Target Triples (Held-Out Lineages)** and **(1b) Withheld Target Triples `(A3,B2,C2)` / `(A2,B2,C1)` (Zero-Shot Compositional Synthesis)**.
- **MUAT Variants:** (i) *Probe-Only Compositional Native Compiler* $\hat{\theta} = \mathcal{D}_{\text{arch}}(T_{\text{edit}}(\mathcal{E}(s_{\text{enc}})))$ (zero access to $\theta_{\text{src}}$ weights at test time), and (ii) *White-Box Gauge-Transported Checkpoint Edit* (transporting $\theta_{\text{src}}$ to canonical gauge via `P_align` activation matching before applying the latent delta).
- **Matched Head-to-Head Baselines:**
  1. `No-Edit Source Checkpoint` (reference floor on target, `0%` drift on protected).
  2. `Frozen-Backbone Linear Readout Refit` (`Linear(d_last, 8)` cross-entropy/ridge fit on `P_opt`, `P_val`-selected — Astra's Fixture A baseline).
  3. `Unaligned Probe-to-Weight Gaussian KRR` (regressing `P_opt`/`P_enc` signatures directly to raw unaligned `train_cal` weights — M2 gauge-collapse control).
  4. `Gauge-Aligned Probe-to-Weight Gaussian KRR` (regressing probe signatures to `P_align`-canonicalized `train_cal` weights, `P_val`-selected `(bandwidth, ridge)` — Astra's Fixture B champion, now tested without block-diagonal masks and on withheld 3-way triples!).
  5. `Direct AdamW Fine-Tuning from θ_src` (`P_val`-stopped):
     - *Target-Only (`32` & `96` target sequences from `P_opt`):* measures unprotected catastrophic forgetting.
     - *Replay-Protected (`96` total `P_opt` sequences = `32` target + `64` source-distilled protected, AND dense `512` sequences = `192` target + `320` protected):* matched-information & higher-data fine-tuning comparators.
  6. `Runtime Activation Steering (RepEng)` (adding mean hidden activation shift $\bar{h}_{\text{tgt}} - \bar{h}_{\text{src}}$ at inference; scored separately as a non-native runtime intervention).

### Experiment #2 — Unsupervised Behavior Discovery & Model Arithmetic (`Zero Concept Labels`)
- **Strict Blind Discovery Rule:** During encoder & decoder training on `train_cal/`, **zero `(a, b, c)` labels, zero prefix labels, and zero combination tags** are exposed; only shuffled `P_enc` output probabilities/logits `S_i ∈ R^{192 × 8}` and `train_cal` weights are observed.
- **Part 2A (Blind Axis Audit, Post-Freeze):** Evaluate linear/axis alignment (R² / classification accuracy / axis-wise MIG) of frozen unsupervised coordinates $z = \mathcal{E}_{\text{unsup}}(S)$ (comparing Sparse/ICA Behavioral Autoencoder vs. linear PCA on `S`) for true withheld behaviors `(A, B, C)` vs. nuisance training factors (`weight_decay`, `epochs`, `init_seed`). If axes predict nuisance artifacts only, report a discovery failure.
- **Part 2B (Model Vector Arithmetic -> Working Native Weights):** On held-out subject lineages $M_{A+B}, M_A, M_C$, compute
  $$z_{\text{arith}} = \mathcal{E}_{\text{unsup}}(M_{A+B}) - \mathcal{E}_{\text{unsup}}(M_A) + \mathcal{E}_{\text{unsup}}(M_C)$$
  and decode native weights $\hat{\theta}_{B+C} = \mathcal{D}_{\text{arch}}(z_{\text{arith}})$, evaluated separately on **(i) Seen `(B+C)` pairs (held-out lineages)** and **(ii) Withheld `(B+C)` pairs `(0,B2,C2)` / `(0,B1,C2)` (zero `train_cal` examples)**—requiring simultaneously: **erasure of `A` (`-> 0`)**, **retention of `B`**, and **acquisition of `C`**.
- **Matched Head-to-Head Baselines & Negative Controls:**
  1. `Unaligned Raw Weight Arithmetic` ($\theta_{A+B} - \theta_A + \theta_C$ across independent SGD lineages).
  2. `Activation-Aligned (Git-Re-Basin) Weight Task Arithmetic` ($\tilde{\theta}_{A+B} - \tilde{\theta}_A + \tilde{\theta}_C$ in `P_align`-matched weight space).
  3. `Probe-Space Nearest-Neighbor Retrieval` ($\arg\min_{j \in \text{train\_cal}} \|S_j - (S_{A+B} - S_A + S_C)\|_2$ — tests memorization vs. genuine synthesis on withheld `(B+C)` pairs).
  4. `Sham & Wrong-Operand Controls` (`encode(A+B) - encode(A) + encode(A)` and `encode(A+B) - encode(C)`).

### Experiment #3 — Cross-Architecture Behavioral Translation (`TinyMLP ↔ TinyGRU ↔ TinyTransformer`)
- **Task:** Given ONLY the `192` unlabeled `P_enc` probe responses of a held-out source model $f_{A_{\text{src}}}(\mathcal{P}_{\text{enc}})$ (`A_src ≠ A_tgt`, across all `6` ordered architecture pairs), compile a **working native target-architecture checkpoint** $\hat{\theta}_{A_{\text{tgt}}} = \mathcal{D}_{A_{\text{tgt}}}(\mathcal{E}(f_{A_{\text{src}}}(\mathcal{P}_{\text{enc}})))$—evaluated separately on **(3a) Seen Triples (held-out source lineages)** and **(3b) Withheld Triples `(A3,B2,C2)` / `(A2,B2,C1)` (never seen in `train_cal` for ANY architecture)**.
- **Matched Head-to-Head Baselines:**
  1. `Same-Probe (`192` `P_enc` sequences) Black-Box Knowledge Distillation` (training a fresh $A_{\text{tgt}}$ from scratch via AdamW on the exact same `192` source probe outputs, `P_val`-stopped — exact test-time information parity!).
  2. `Higher-Query Knowledge Distillation Ladder` (`512`, `2,048`, and `8,192` fresh unlabeled sequences labeled by the source model, `P_val`-stopped — measures how many teacher queries standard distillation requires to match one-shot MUAT compilation).
  3. `Target-Architecture Probe Nearest-Neighbor Retrieval` (closest `train_cal` checkpoint of $A_{\text{tgt}}$ on `P_enc` — directly falsifies lookup on withheld `(A3,B2,C2)` / `(A2,B2,C1)` triples!).
  4. `Source-Architecture Baseline Accuracy` (ceiling of the held-out source checkpoint itself on fresh evaluation sequences).
