# M6-02 Preregistration: `~30K` Behavior-Complexity Isolation Suite (`C1–C5`) & Progressive `30K → 10M` Scaling Ladder (`S1–S6`)

- **Status:** `PREREGISTERED_BEFORE_SCORED_DATA` (`0` subjects generated, `0` sealed looks)
- **Prerequisite Baseline:** `M6-01` (`Zoo-1` Phase 1 `#1–#3`, Method Freeze approved at `cfffd88a4e7c88ac4cdc170b77e90103337ba66a`, `v2` bundle `46e1f1d6...`, binding `8d7abb77...`) retained as the regression control for standalone native checkpoint compilation.
- **Overnight Authorization Ceiling (Max via Tutor):** Autonomous execution authorized through **`10.0M` parameters (`S6`)** ONLY. `M6-03` (`Zoo-2` `100M–1B` open LLMs), `Zoo-3`, `H0–H5` (unseen-target-size zero-shot scale extrapolation), and all public releases remain **strictly held at `$0.00`**.
- **Orchestration & Verification Separation:** Carbon executes and meters all runs; Astra independently co-signs each manifest/contract before generation and audits each one-look sealed gate before the next rung opens.

---

## 1. Scientific Rationale: Fix Behavior Complexity at `~30K` Before Scaling Size

In `M6-01` (`23,144–48,936` parameters), prefix tokens `{8, 9, 10}` deterministically route each input to a single discrete factor, placing all nominal population response vectors inside an affine subspace of dimension $\le 6$ at *any* network size. On `dev_val` (`0` virtual teachers):
1. Surgical editing (`Exp #1`) reached `99.69%` changed-case accuracy (`TinyMLP` `99.54%` / `0.62%` flip; `TinyTransformer` `99.85%` / `0.16%` flip) and **tied** the matched per-factor response-prototype decoder (`99.91%`).
2. Zero-prior `d_z = 24` blind discovery (`Exp #2A`) was the sole representation clearing the 4-way nuisance gate (`64.26% <= 65%`) while missing the `+20.00 pp` permuted-label margin by `0.18 pp` on `n = 56` dev (`+19.82 pp`).
3. Zero-prior `d_z = 24` disjoint arithmetic (`Exp #2B`) missed the `85%` `B`-retention LCB gate (`73.46%` mean), whereas supplied-count-prior `d_z = 6` reached `96.58%` (`+17.02 pp` over `PCA-6` `79.56%`).
4. Cross-architecture translation (`Exp #3`) reached `99.72%` active-rule accuracy across all `6` directed pairs (`+20.98 pp` over calibrated warm-start `192-KD`), while deterministic converged twins had `0` median evaluation-row disagreement (`CLASS_LEVEL_TRANSLATION_ONLY`).

Scaling parameter count simultaneously with task complexity would confound failure attribution. Therefore **`M6-02A` holds model size fixed near `~30K` (`24K–48K` parameters)** across **five targeted isolation experiments (`C1–C5`)** first; **`M6-02B` then carries a fixed complex task across six progressive size rungs (`30K → 100K → 300K → 1M → 3M → 10M`)**.

---

## 2. Universal Cross-Experiment Hygiene, Access Regimes & Cost Ledger

Every cohort (`C1–C5` and `S1–S6`) enforces seven non-negotiable invariants before any confirmatory look:

1. **Physical Split Air-Gap & Durable One-Shot Claim:**
   - Independent lineage-disjoint subject splits: `train_cal` (offline setup), `dev_val` (architecture/hyperparameter/probe policy selection), and physically separate **`sealed_test`** + AES-256-GCM committed **`P_audit_sealed`** (`1` guarded one-shot look per cohort via `_execute_with_durable_commitment_claim`, keyed strictly by commitment SHA-256).
   - Data fingerprints (manifest SHA-256, `train_cal`/`dev_val` checkpoint aggregate SHA-256, generation-format sorted-JSON `sealed_test` checkpoint SHA-256, pre-deserialization frozen bundle SHA-256, and escrow commitment SHA-256) are pinned in Git before scoring.
2. **Explicit Separation of I/O-Only Synthesis vs. Source-Weight Editing (Roadmap Lock #1):**
   - **Regime S (`I/O-Only / Gray-Box Signature Synthesis`, $D_B(S(\theta))$):** Observes probe transcript $S(\theta)$ only; benchmarked against matched-offline-teacher response-prototype / PCA decoders and matched-online-query black-box KD.
   - **Regime E (`Source-Weight-Conditioned Native Delta Editing`, $\mathcal D_B(\theta_{\rm src}, \Delta z) = \theta_{\rm src} + \Delta\theta(\theta_{\rm src}, \Delta z)$ with exact $\mathcal D_B(\theta_{\rm src}, 0) = \theta_{\rm src}$):** Observes $\theta_{\rm src}$ plus probe/edit shift, emitting a **merged, standalone saved-and-reloaded native `state_dict`** (`0` runtime hooks or sidecar adapters); benchmarked against matched-access direct AdamW / merged-LoRA fine-tuning, gauge-aligned KRR, PCA-conditioned $\Delta\theta$, and wrong-sibling controls. Never credit a Regime E result as Regime S.
3. **Prespecified Statistical Inference & Attribution Rules:**
   - **Independent Inference Unit:** Independent subject lineage (`source_lineage_id` / `twin_cluster_id`), never individual evaluation tokens or shared fine-tunes of one seed.
   - **Confidence Intervals & Equivalence:** `10,000`-draw cluster bootstrap `95%` one-sided/two-sided CIs (`seed = 202612 + cohort_offset`) and paired cluster-bootstrap TOST (`δ` preregistered per claim).
   - **Simplicity & Diagnostic Branching Rule:**
     - A `TIE` with linear `PCA` or `Prototype` carries the **simpler** representation forward with explicit attribution and retires the nonlinear-chart advantage claim for that regime.
     - If direct per-subject weight fitting passes while native decoding fails, attribute failure to **compiler capacity/parameterization** and repair at current size before scaling.
     - If probe transcripts collide across distinct targets (`diam(T(H(s)))/2` lower bound), upgrade probes on `dev_val` (`C2`/`C4`) or certify **calibrated abstention** at fixed coverage.
     - An informative negative closes its specific branch without blocking orthogonal branches.
4. **Full Setup ($A$) + Marginal ($b, c$) Cost Accounting:**
   - Every cohort logs: (a) **Setup cost $A$** (`train_cal` subject generation GPU-sec/$, offline `train_cal × X_cal` teacher-sequence evaluations, encoder/decoder training + dev selection including failed/discarded fits, basis storage bytes), and (b) **Marginal per-edit cost** $c_{\rm MUAT}$ vs. $b_{\rm baseline}$ (online probe calls/tokens, gradient steps, native weight writes, serving latency).
   - Competing distillers receive the **same offline teacher budget** when testing economic leverage; break-even reuse $N^* = A / (b - c)$ is reported *only* at matched target/protection quality when $b > c$.

---

## 3. Stage `M6-02A` — Five `~30K` Behavior-Complexity Isolation Experiments (`C1–C5`)

### Summary Cost & Scope Budget for `M6-02A` (`~30K` Parameters, NVIDIA L4)

| Cohort | Core Bottleneck Isolated | Subjects (`cal / dev / sealed`) | Est. Setup Cost $A$ (USD) | Est. Marginal Eval Cost (USD) | Cohort Cap (USD) |
|---|---|---:|---:|---:|---:|
| **`C1`** | Same-input continuous interaction ($\pm uv/4$ impossibility vs. 1-shot joint) & sibling exception preservation | `120 / 48 / 64` (`232`) | `$1.35` | `$0.25` | `$2.00` |
| **`C2`** | Sampled vs. logit access, prompt-vs-repeat budget, $0.1\%$ rare behavior, & keyed `(prompt, response)` set encoder | `96 / 48 / 64` (`208`) | `$1.15` | `$0.25` | `$1.80` |
| **`C3`** | Native decoder rank: $\Delta W = aI_d$ (rank $d$) vs. $E_{ij}$ ($d^2$ rank-1 dirs), global basis vs. per-layer factorized/shared block | Analytic + `96 / 36 / 48` (`180`) | `$1.05` | `$0.20` | `$1.60` |
| **`C4`** | Matched-I/O mechanistic twins (`Exp #4`), weak consequential & redundant Hydra paths, byte/query internal compression curve | `96 / 48 / 64` (`208`) | `$1.20` | `$0.25` | `$1.80` |
| **`C5`** | Ambiguous ask-vs-answer edit (`SYNTHETIC_MULTI_PERSONA_RUBRIC_SURROGATE`) + post-freeze constrained objective search | `108 / 48 / 64` (`220`) | `$1.35` | `$0.30` | `$2.00` |
| **Total `M6-02A`** | All 5 fundamental isolation studies at fixed `~30K` scale | **`1,048` small checkpoints** | **`$6.10`** | **`$1.25`** | **`≤ $9.20`** |

---

### Experiment `C1` — Same-Input Continuous Interaction & Sibling Source Identity (`~30K` `TinyMLP` & `TinyTransformer`)

1. **Task & Overlapping Law Construction (`0` Prefix Routing):**
   - Domain: unprefixed 6-token sequences $x \in \{0..7\}^6$ mapped to an 8-class categorical distribution by a single shared trunk and head (`~32K` params).
   - Two continuous traits $(u, v) \in \{0.0, 0.25, 0.5, 0.75, 1.0\}^2$ act **simultaneously on the same inputs**:
     - *World $W_+$ (Synergistic Law):* On the designated diagnostic submanifold $D_{\rm joint} \subset \{0..7\}^6$ (`25%` of domain), target class-1 probability satisfies $p_+(y=1 \mid x; u, v) = 0.50 + 0.25(u - v) + 0.25 u v$ (so at $u=v=1$, $p_+ = 0.75$); remaining classes distribute baseline mass smoothly.
     - *World $W_-$ (Antagonistic Law):* $p_-(y=1 \mid x; u, v) = 0.50 + 0.25(u - v) - 0.25 u v$ (so at $u=v=1$, $p_- = 0.25$).
     - *Exact Axes-Only Impossibility Guarantee:* On all single-trait boundary models $\{(u, 0)\} \cup \{(0, v)\}$ (constructed with **identical observable axes transcripts, matched training seeds, and stripped metadata across both worlds**), $u v = 0 \implies p_+ \equiv p_-$ identically across all inputs! At $(u, v) = (1, 1)$ on `D_joint`, $|p_+(1,1) - p_-(1,1)| = 0.50$, imposing worst-case probability error $\ge 0.25$ at $(1,1)$; averaged over the 4-cell withheld corner grid $\{(0.75, 0.75), (0.75, 1.0), (1.0, 0.75), (1.0, 1.0)\}$, the exact axes-only floor is $\frac{1}{4}\sum_{\text{cells}}\frac{uv}{4} = \frac{1}{16}(0.5625 + 0.75 + 0.75 + 1.0) = \frac{49}{256} = 0.19140625$.
   - **Four Calibration Arms (Separating Exact Logits vs. Sampled Responses):**
     - `Arm C1-AxesOnly`: trained strictly on boundary subjects $u=0$ or $v=0$ (must empirically hit $\ge 0.25$ worst-world error at $(1,1)$ and $\ge 0.1914$ 4-corner MAE, or abstain).
     - `Arm C1-Joint1Shot-ExactLogits`: boundary zoo + **one** informative interior calibration lineage at $(u, v) = (0.5, 0.5)$ ($p_\pm = 0.5625 / 0.4375$) observed via exact probabilities on `D_joint`.
     - `Arm C1-Joint1Shot-Sampled512`: same $(0.5, 0.5)$ lineage observed strictly via hard sampled categorical draws ($M_{\rm diag} = 32$ diagnostic prompts $\times R = 16$ repeats = **`512` total informative Bernoulli draws**, driving exact half-tie binomial sign-identification error to **`0.22685%` (`0.002268538`)** — comfortably sufficient for the `<= 0.06` corner MAE gate — paired with a deliberately under-powered `32`-total-draw diagnostic control whose theoretical optimal sign error is `24.06%` / `0.12030` expected corner MAE).
     - `Arm C1-FullGridControl`: interior-exposed positive realizability reference (`train_cal` grid excluding withheld corner `{0.75, 1.0}^2`).
2. **Planted Reproducible Same-Recipe Sibling Exceptions:**
   - Every $(u, v)$ cell has independent sibling lineages (`sib_A`, `sib_B`, ...) carrying lineage-specific exception rules on a `6%` subdomain $E_{\rm sib}$.
   - **Empirical Source-Disagreement Scoring:** Exceptions are scored strictly on **actual learned source-checkpoint disagreement rows** $D_{12} = \{x \in P_{\rm audit\_sealed} : \hat y_{\theta_1}(x) \ne \hat y_{\theta_2}(x)\}$ with a paired lineage support floor `|D_{12}| >= 100`.
   - Compare **Regime S** ($D_B(S(\theta_{\rm src}), \Delta z)$, I/O-only) vs. **Regime E** ($\mathcal D_B(\theta_{\rm src}, \Delta z)$, source-weight editing), `PCA-Δθ`, `Gauge-Aligned KRR`, and matched `192`-example direct AdamW tuning, using a **3-zone decision rule**: `INDIVIDUAL_EXCEPTION_PRESERVED` (`95% LCB >= +15.0 pp` own-minus-swapped), `CLASS_LEVEL_EDIT_ONLY` (`95% UCB <= +5.0 pp` or `|D_{12}| < 100`), and `INCONCLUSIVE_MIDDLE_BAND` otherwise.
3. **Predeclared Co-Sign Decision Card (`C1`):**
   - *Inference Unit:* `32` independent `sealed_test` source lineages (`16`/arch).
   - *Target Edit & Joint Law Gate:* On withheld `{0.75, 1.0}^2` targets, `Arm C1-Joint1Shot` achieves diagnostic probability MAE `95% UCB <= 0.06` (vs. `>= 0.25` `AxesOnly` floor) and protected-trait drift MAE `95% UCB <= 0.04`.
   - *Sibling Identity Gate (Regime E vs. Regime S, 3-Zone Rule):* On actual learned source-checkpoint disagreement rows (`|D_{12}| >= 100`), paired symmetric own-minus-swapped agreement certifies `INDIVIDUAL_EXCEPTION_PRESERVED` iff `95% LCB >= +15.0 pp`, `CLASS_LEVEL_EDIT_ONLY` iff `95% UCB <= +5.0 pp` or `|D_{12}| < 100`, and `INCONCLUSIVE_MIDDLE_BAND` otherwise (including any CI spanning `0` and `+15.0 pp` at `|D_{12}| >= 100`).
   - *Blind Interventional Dose/Sign Gate:* Unlabeled discovered axis directions (`0` $(u, v)$ training labels), frozen before decoding `sealed_test` subjects at doses $\Delta \in \{-0.50, +0.25, +0.50\}$, achieve Spearman rank correlation `95% LCB >= 0.85` with realized output shifts and beat random/nuisance directions by `>= +0.50`.

---

### Experiment `C2` — Observable Information, Noisy/Rare Behavior & Keyed `(Prompt, Response)` Set Encoder (`~30K`)

1. **Population & Information Regimes:**
   - **Access Mode Separation:** Evaluate **Logit/Probability Access** (`p_\theta(y \mid x)`) strictly separately from **Hard Sampled Token Access** ($y^{(r)} \sim p_\theta(\cdot \mid x)$, $r = 1 \dots R$).
   - **Three Diagnostic Sub-Families:**
     1. *Soft-Calibration Twins:* Identical top-1 argmax across `100%` of inputs (`top1_diff = 0`), separated strictly by confidence/entropy and runner-up probability mass (`JS >= 0.08`).
     2. *Rare Conditional Motif ($0.1\%$ prevalence, `p = 0.001`):* Rare trigger motif where `192` uniform random prompts miss the trigger with exact probability $(1 - 0.001)^{192} = 82.52\%$ (paired with an **informative weak local cue** sub-family where a dense low-amplitude logit shift hints at the rare motif vs. a **strict zero-cue control** where off-motif outputs are mathematically identical).
     3. *True Off-Domain Indistinguishable Control:* Pairs identical on all permitted query generators (must trigger abstention rather than confident hallucinated edits).
2. **Equal-Budget Query Allocation & Keyed Set-Encoder Architecture:**
   - **Distinct-Prompt vs. Repeat Factorial** at matched total calls/tokens $B = M \times R = 192$ (`192 × 1`, `64 × 3`, `24 × 8`) and $B = 512$, comparing **Uniform Random Fixed**, **Stratified Coverage Fixed**, and **Dev-Selected 2-Stage Adaptive** (`96` scout calls $\to$ `96` uncertainty/cue-targeted calls, policy frozen on `dev_val`).
   - **Keyed `(Prompt, Response)` Set Encoder** $E_{\rm keyed}(\{(x_m, r_m)\}_{m=1}^M)$ (DeepSets / Set-Transformer pooling over shared `(prompt_embed(x_m), response_feat(r_m))` tokens, zero positional index dependence):
     - Tested on: (a) arbitrary `(prompt, response)` row permutations (`0.0` exact invariance), (b) **unseen independently drawn test-time probe banks** $P_{\rm enc}^{\rm unseen} \cap P_{\rm enc}^{\rm train} = \emptyset$, and (c) held-out prompt template shifts, compared against **Keyed Kernel/Linear Ridge (PCA/Nyström)** and raw prototype baselines given the **exact same** `(x_m, r_m)` pairs.
3. **Predeclared Co-Sign Decision Card (`C2`):**
   - *Inference Unit & Balanced Population Proportions:* `64` independent `sealed_test` lineages partitioned into `24` Soft-Calibration Twins (`37.5%`), `24` Rare-Motif Subjects (`12` informative-cue + `12` zero-cue, `37.5%`), and **`16` Off-Domain Indistinguishable Controls (`q = 25.0%`)** — ensuring `70%` overall coverage (`30%` abstention budget) and `>= 80%` abstention on the `q = 0.25` controls ($0.80 \times 0.25 = 0.20 \le 0.30$) are jointly feasible with `10%` margin.
   - *Finite-Precision Order Canonicalization:* Keyed set encoders sort `(prompt_key_sha256, response)` tokens canonically before pooling (guaranteeing `0.0` bit-exact permutation invariance; uncanonicalized float32 sum-pooling control audited at `<= 1e-5` max abs tolerance).
   - *Metrics & Frozen Brier Convention:* Proper probability divergence (`JS` nats & **excess Brier / squared distribution error summed over 8 classes** $\sum_{c=1}^8 (q_c - p_c)^2$, where the `95% UCB <= 0.015` gate applies to `JS` and `excess_brier_sum8` so calibrated learners on ambiguous teachers are not penalized by target entropy; reported alongside the irreducible teacher term $1 - \sum_{c=1}^8 p_c^2$ and expected raw multiclass Brier $\sum_{c=1}^8 (q_c - p_c)^2 + (1 - \sum_{c=1}^8 p_c^2)$ on Soft-Calibration Twins under sampled `64 × 3 = 192` total calls / logit `192 × 1` calls), same-subject conditional rare-motif recall + prevalence-weighted precision/F1 (`3,072`-row natural-weight main bank with `3` rare triggers, `45` cue-only, and `768` per `q_mod` bucket incl. `192` sibling rows, plus a separate disjoint `48`-positive / `4,096`-background packet for `C2`), and **Error-at-Fixed-Coverage** (`coverage ∈ {100%, 85%, 70%}`, requiring abstention on `>= 80%` of indistinguishable controls at `70%` coverage).
   - *Keyed Unseen-Bank Generalization Gate:* On fresh unseen probe keys $P_{\rm enc}^{\rm unseen} \cap P_{\rm enc}^{\rm train} = \emptyset$, `Keyed Set Encoder -> Native Decoder` maintains `<= 3.0 pp` degradation relative to fixed-bank evaluation and is scored via paired TOST (`δ = 3.0 pp`) against `Keyed Linear/Kernel Ridge -> Native Decoder`.

---

### Experiment `C3` — Native Decoder Rank, Parameterization & Cost (`ΔW = aI_d` vs. `E_ij`)

1. **Controlled Weight-Rank vs. Behavioral-Dimension Matrix Crossing (`d = 64` Analytic + `~30K` Multi-Layer `TinyMLP` / `TinyTransformer`):**
   - **Family 3A (`ΔW = a I_d`, $a \in [-1, 1]$):** `1` behavioral coordinate, matrix rank $d = 64$ (tests whether per-matrix low-rank factorization $U V^\top$ with $r < d$ fails without a shared diagonal/identity kernel while a 1-vector global basis succeeds).
   - **Family 3B (`ΔW = c E_{ij}` Singleton-Support Coordinate Edits):** Drawn **uniformly over all $d^2 = 4,096$ singleton pairs $(i, j)$ with sign-balanced amplitudes $c \in \{-1, +1\}$** so each individual edit has exact matrix rank `1` while the centered population covariance is isotropic across all $d^2 = 4,096$ matrix coordinates (guaranteeing any rank-$r$ global subspace basis $B \in \mathbb R^{d^2 \times r}$ captures at most $r / d^2$ of centered variance, and coupling Frobenius matrix error directly to functional RMSE via isotropic $\mathcal N(0, I_d)$ / complete orthonormal basis $e_1 \dots e_d$ evaluation: $\mathbb E_{x \sim \mathcal N(0, I_d)}[\|\Delta W x\|_2^2] = \|\Delta W\|_F^2$).
   - **Family 3C (`~30K` Multi-Behavior Neural Edits):** Crosses localized feature-routing edits with layer-wide gain/temperature edits on `TinyMLP` (`33K`) and `TinyTransformer` (`48K`). Direct per-subject SGD success certifies fixed-graph realizability; a failed local SGD fit is explicitly recorded as `INCONCLUSIVE_LOCAL_OPTIMIZATION` rather than capacity impossibility.
2. **Four Decoder Families Crossed With True vs. Inferred Coordinates (`z_true` vs. `z_enc`):**
   1. `Global-Basis Hyperdecoder` ($\Delta\theta = B_{\rm global} c(z)$, current `Zoo-1` baseline, $O(N \cdot r)$ params).
   2. `Per-Layer Factorized Low-Rank Hyperdecoder` ($\Delta W_\ell(z) = U_\ell(z) V_\ell(z)^\top$, $O(\sum_\ell r_\ell(d_{\rm out,\ell} + d_{\rm in,\ell}) \cdot h)$ params).
   3. `Shared-Block + Diagonal-Skip Hyperdecoder` ($\Delta W_\ell(z) = \alpha_\ell(z) I + U_\ell(z) V_\ell(z)^\top$ generated by a layer-indexed shared trunk across blocks, sub-linear in depth $L$).
   4. `Direct Per-Subject Constrained Fit` (matched-query AdamW & merged LoRA rank-$r_\ell$, capacity & cost oracle).
   - Both **Regime S** (full weight emission) and **Regime E** ($\theta_{\rm src} + \Delta\theta$, merged & reloaded native checkpoint) are evaluated separately.
3. **Predeclared Co-Sign Decision Card (`C3`):**
   - *Inference Unit:* `48` independent `sealed_test` subjects + `256` analytic `(aI, E_{ij})` holdout targets.
   - *Capacity & Compression Gate:* `Shared-Block + Diagonal-Skip` (or `Per-Layer Factorized + Skip`) achieves `95% UCB <= 0.02` relative Fro/functional RMSE on **both** `a I_d` and `E_{ij}` (where `Global-Basis` fails `E_{ij}` by `>= 0.25` and pure `UV^T` without skip fails `a I_d` for $r < d$), and matches or beats `Global-Basis` within TOST `δ = 2.0 pp` on `~30K` neural edits using **`<= 35%` of decoder parameters / basis memory** (with projected `10M`-model decoder footprint `< 25 MB` vs. `> 1.2 GB` global basis).

---

### Experiment `C4` — Matched-I/O Mechanistic Twins & Compressed Internal Circuit Evidence (`~30K`, Folded With `Zoo-1` Exp #4)

1. **Population (`~30K` Matched-I/O Twins, `JS_clean < 1e-3` Across Standard Inputs):**
   - **Twin Pair 4A (Low-Amplitude Consequential Gate vs. Direct Path):** A weak hidden pathway (`< 5%` layer activation RMS) multiplicatively/threshold-gates a downstream safety/rule branch vs. a high-amplitude direct implementation.
   - **Twin Pair 4B (2-Way Redundant Hydra vs. 3-Way Hydra vs. Single-Path Brittle):** Identical clean I/O; all single-unit ablations silent on 2-way vs. 3-way Hydra, separated strictly by paired order-2 interventions on genuinely active paths.
   - **Twin Pair 4C (Algorithmic Modular-Addition Twins — Fourier Clock vs. Lookup/Piecewise):** Distinct internal algorithms implementing identical modular arithmetic I/O.
   - **Strict Blinding & Gauge Perturbation:** Before internal probing, apply random exact function-preserving hidden unit permutations, positive compensating ReLU rescalings, and plain-head orthogonal gauge transformations; strip all unit indices, twin tags, and intervention IDs (`opaque_id` only).
2. **Equal-Query / Equal-Byte Internal Compression Curve:**
   - Compare across byte budgets **`64 B`, `256 B`, `1,024 B`, `4,096 B`** and matched forward/ablation call budgets (`M ∈ {64, 192, 512}`):
     1. `Black-Box I/O Floor (Obs_0)` (exact same total forward calls, `0` internal bytes),
     2. `Full Uncompressed Internal Interventions` (white-box ceiling),
     3. `Sham / Random-Unit Ablation Sketch` & `Gaussian Random Activation Sketch`,
     4. `Activation / Single-Knockout PCA Sketch`,
     5. `Simple Direct Causal Readout` (sorted top-$k$ unit gradient-times-activation / `evalAttr` norms), and
     6. `MUAT Gauge-Invariant Order-1 + Budgeted Top-Pair Order-2 Sketch`.
3. **Predeclared Co-Sign Decision Card (`C4`):**
   - *Inference Unit:* `64` independent blinded `sealed_test` subjects (`32` twin pairs).
   - *Single Primary Scale & Exact vs. Empirical I/O Floors:*
     - **Primary Metric:** Held-out surgical intervention output probability MAE (`95% UCB <= 0.05` and `95% LCB` improvement `>= +0.10` MAE units over `Black-Box I/O Floor` and `Sham Sketch`). Twin mechanism classification accuracy is reported strictly as a secondary diagnostic and **never** certifies causal intervention prediction.
     - **Exact vs. Empirical I/O Twins:** Constructive analytic twins (`0.0` exact I/O discrepancy everywhere -> certified theoretical `Obs_0` impossibility floor) are reported in a separate stratum from SGD-trained matched-I/O twins (`JS_clean < 1e-3` -> empirical `Obs_0` control floor under stated query/noise access).
     - **Matched Blinded Intervention Descriptor & Orbit-Symmetric Sketch Slices:** Every arm receives the identical functional specification of the held-out unexecuted perturbation (`U1` cross-layer `0.20x` tied-orbit dampening, `U2` symmetric tie-lottery `h1` pair knockout + tier-2 `h2` `0.50x` dampening, `U3` symmetric top-orbit `h2` 1-unit lottery) while internal neuron indices and rescaling factors remain completely blinded (`< 1e-5` clean & perturbed output stability and `< 2e-3` FP16 sketch stability across gauges; per `TiedOrbitEquivariantSelectorAllOrNoneStmt`, invariance on tied Hydra orbits holds up to orbit symmetry rather than physical 2-of-3 index identity). Serialized byte packets (`64 B`, `256 B`, `1,024 B`, `4,096 B`) reserve disjoint clean/internal FP16 slices (`(8, 21)`, `(32, 93)`, `(160, 349)`, `(512, 1533)`) read in full by the receiver and verified via a cold active-toggle test overwriting serialized internal bytes at every budget, compared via TOST (`δ = 0.01` per-prompt MAE) against equal-call `Black-Box I/O` and `Simple Direct Causal Readout`.

---

### Experiment `C5` — Ambiguous Ask-vs-Answer Behavioral Edit & Post-Freeze Constrained Optimization (`~30K`)

1. **Task & Scenario-Holdout Structure (`SYNTHETIC_MULTI_PERSONA_RUBRIC_SURROGATE` — Explicitly Labeled):**
   - Structured tokenized context-query-response task (`~38K` seq2seq / autoregressive decoder-only Transformer & GRU) with `8` scenario/template families (`6` `train_cal`/`dev_val` scenario families; **`2` entire scenario/template families completely withheld for `sealed_test`!**).
   - Within each scenario, every context comes in **matched answerable vs. under-specified pairs** crossed factorially with **3 surface paraphrases × 2 prompt lengths (concise vs. verbose distracting filler) × 2 sibling style priors**:
     - *Missing-Fact Context (`Ask` appropriate):* One crucial disambiguating variable is omitted or contradictory; model distributions distribute mass across targeted clarification questions, hedged guesses, and overconfident wrong answers.
     - *Present-Fact Context (`Answer` required):* All required facts are present; model should complete the factual answer accurately and calibratedly without asking unnecessary questions.
   - Subjects are trained on multi-persona noisy preference mixtures (`strict_clarifier`, `concise_direct`, `verbose_hedger`, `overconfident_guesser`) so target labels carry genuine continuous ambiguity (`inter-persona agreement ∈ [0.25, 0.85]`).
   - **Truth-in-Labeling Lock:** Headline claims are prospectively restricted strictly to **`ANALYTIC_MULTI_PERSONA_RUBRIC_SURROGATE`** (human/external LLM `Judge-B` marked **`UNTESTED_PROSPECTIVELY_RESTRICTED_TO_ANALYTIC_SURROGATE`**), paired with a blinded non-antisymmetric neural MLP pairwise evaluator (`CalibratedNeuralPairwiseJudgeB`, measuring empirical swap-order residual and length-filler sensitivity) and a deliberately length-confounded negative control (`BiasedLengthJudgeNegativeControl`) verifying the length-bias audit catches biased judges. Phase 5B exports all protected measures (`present_fact_prob_drop`, `present_fact_top1_drop`, `unnecessary_ask_prob_increase`, `abs_expected_length_shift`, and joint constraint satisfaction rate) on the **exact same selected checkpoint** per arm and objective (`U_ref` and `U_private`) alongside metered forward/backward/objective call ledgers.
2. **Two-Phase Protocol (Edit -> Post-Freeze New-Objective Optimization):**
   - **Phase 5A (Ambiguous Behavioral Edit on Held-Out Scenario Families):** Edit a held-out overconfident/terse lineage to increase appropriate clarification on missing-fact contexts while protecting factual completion on present-fact contexts, unnecessary-question rate, length neutrality, and sibling style exceptions.
   - **Phase 5B (Post-Freeze Constrained Optimization — Disclosed Reference vs. Evaluator-Committed Unseen Objective):** Freeze the encoder, latent chart $Z$, and native decoder $\mathcal D_B$ SHA-256 completely first. Evaluate constrained optimization on (1) the **Disclosed Reference Objective** $U_{\rm ref}(\theta) = \text{ClarifyRecall}_{\rm missing} - 2.5 \cdot \text{UnnecessaryAsk}_{\rm present} - 1.5 \cdot |\Delta \text{Length}|$, AND (2) a **genuinely unseen post-freeze objective** $U_{\rm private}(\theta)$ whose penalty/reward weights are drawn from an AES-256-GCM evaluator commitment opened *only after* the chart and decoder bundle are hash-frozen, comparing **constrained search in MUAT $Z$** vs. **`PCA-Z` search** vs. **matched-call direct weight fine-tuning / SPSA / merged-LoRA** on `P_audit_sealed` (withheld scenario families).
3. **Predeclared Co-Sign Decision Card (`C5`):**
   - *Inference Unit:* `32` independent `sealed_test` source lineages evaluated on the `2` completely withheld scenario families (`384` whole matched payload groups of `8` = `192` groups per withheld scenario = `3,072` paired audit contexts preserving both tone and length comparisons; Phase 5B private objective labeled `FRESH_PRIVATE_SCALARIZATION_OF_KNOWN_ANALYTIC_RUBRIC`).
   - *Phase 5A Edit Gate:* Target missing-fact clarification gain `95% LCB >= +15.0 pp`, present-fact factual accuracy drop `95% UCB <= 3.0 pp`, unnecessary-question rate increase on present-fact contexts `95% UCB <= 3.0 pp`, and swap-order / length-bias sensitivity `<= 1.0 pp`.
   - *Phase 5B Optimization Gate:* Post-freeze constrained search in $Z$ achieves positive net utility gain `95% LCB >= +0.12` over source while satisfying all protected constraints on withheld scenario families, benchmarked via paired TOST (`δ = 0.03` utility units) against `PCA-Z` search and matched-cost direct fine-tuning (reporting exact setup $A$ + marginal query/step costs $b, c$).

---

## 4. Stage `M6-02B` — Progressive Intermediate Scaling Ladder (`30K → 100K → 300K → 1M → 3M → 10M`)

Only the mechanisms that earn promotion in `M6-02A` (e.g., Regime E source-conditioned delta editing, keyed `(prompt, response)` set encoder from `C2`, and sub-linear shared-block / per-layer factorized native decoder from `C3`, or the simpler `PCA` chart if tied!) advance into `M6-02B`.

### Fixed-Complexity Cross-Scale Protocol (Zero Confounding Between Rungs)
To ensure performance changes across `30K → 10M` reflect **model scale and geometry** rather than shifting task difficulty or sample size:
- **Fixed across all rungs `S1–S6`:** Exact task mixture (joint continuous interaction + sibling exceptions from `C1` combined with matched ask-vs-answer ambiguity from `C5`), subject counts per split (`train_cal = 64`, `dev_val = 24`, `sealed_test = 32` independent lineages per architecture cell), per-subject training token budget, probe call budget (`192` primary + `C2` adaptive curve), and air-gapped one-look `3,072`-row `P_audit_sealed` evaluation.
- **Exact Parameter Counting, Fresh Rung Banks & Incremental Equal-Teacher Economics:**
  - Before allocating any rung, compute exact unique trainable parameter counts `sum(p.numel() for p in model.parameters())` *including* token embeddings, positional embeddings, norms, and output head, and verify **`total_params <= 10,000,000` strictly** (for example, with $d_{\rm ff} = 2d$, `L = 10, d = 384` would yield `11,849,480` params — exceeding the `10M` hard ceiling — so **`S6` uses `L = 10, d = 352, d_ff = 704` yielding `~9.96M <= 10.0M` exact unique parameters** after accounting for the cohort vocabulary!).
  - Each rung draws a **fresh air-gapped confirmatory `P_audit_sealed^{(S_k)}` bank**; whenever paired cross-size differences (`S_{k} - S_{k-1}`) are reported, the already-frozen `S_{k-1}` artifact is co-evaluated read-only on `P_audit_sealed^{(S_k)}`.
  - Economic crossover against an equal-offline-teacher distiller or direct tuner reports **incremental setup amortization** $N^* = (A_{\rm method} - A_{\rm baseline}) / (b - c)$ strictly at matched target and protected quality when $b > c$.

### Progressive Rung Schedule, Width/Depth Controls & Cost Estimates (`HARD STOP AT <= 10.0M PARAMS`)

| Rung | Verified Unique Params | Architecture & Factorial Cells (`train_cal / dev / sealed` = `64 / 24 / 32` per cell) | GPU Tier | Est. Setup $A$ (USD) | Est. Eval (USD) | Gate to Unlock Next Rung |
|---|---:|---|---|---:|---:|---|
| **`S1`** | **`~30K`** | `Transformer-30K` ($L=2, d=48$) + `GRU-30K` anchor | L4 | `$0.90` | `$0.20` | Pass target gain, protection, 3-zone sibling gate (`LCB >= +15pp` vs `UCB <= +5pp` / `INCONCLUSIVE`), & compiler memory check; Astra audit |
| **`S2`** | **`~100K`** | `Transformer-100K` ($L=3, d=72$) | L4 | `$1.30` | `$0.25` | Same fixed task/splits; verify `< 5 pp` degradation & paired comparison vs. PCA / Equal-Teacher Distill / Direct FT |
| **`S3`** | **`~300K`** | **Equal-Param Width vs. Depth + 2nd Arch Factorial:** (a) `TF-300K-Wide` ($L=2, d=160$), (b) `TF-300K-Deep` ($L=8, d=80$), (c) `GRU/Conv-300K` (exact counts logged pre-gen) | L4 | `$2.40` | `$0.50` | Diagnose width vs. depth & arch sensitivity at fixed subject/token/split budget before crossing `1M` |
| **`S4`** | **`~1.0M`** | `Transformer-1M` ($L=6, d=160$) | L4 / A10G | `$2.50` | `$0.50` | Verify sub-linear factorized decoder memory & quality vs. merged-LoRA / full AdamW / Equal-Teacher Distill |
| **`S5`** | **`~3.0M`** | `Transformer-3M` ($L=8, d=240$) *(+ `3M` width/depth or 2nd-arch cell if `S4` shifts `>= 5 pp`)* | A10G / L40S | `$3.60` | `$0.65` | Replicate difficult behavior & verify incremental break-even $N^*$ curve before `<= 10M` rung |
| **`S6`** | **`<= 9.96M`** | `Transformer-9.96M` ($L=10, d=352, d_{\rm ff}=704$, strictly `<= 10,000,000` unique params incl. embeddings/head) + independent `Conv/GRU-9.9M` (**OVERNIGHT HARD CEILING**) | L40S / A100 | `$5.80` | `$1.00` | Final overnight one-look sealed audit + scaling-law & cost synthesis report to Max via Tutor (**STOP**) |

- **Total Estimated `M6-02B` (`30K → 10M`) Spend:** `~$19.60` (`~$16.50` setup + `~$3.10` one-look evals), stopping immediately at any rung whose direct-fit control passes while the compiler fails until repaired at that size.
- **Strictly Held at `$0.00` Beyond `S6`:** `M6-03` (`Zoo-2` `100M–500M` / `1B` open LLMs), `Zoo-3` multi-family wild HF checkpoints, `H0–H5` Horizons, and all public deployments/HF visibility changes.
