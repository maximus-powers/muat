# Prospective Scaling-Law, KL-Chain & Amortized Economics Measurement Contract

**Status:** Prospective Reporting-Only Measurement Contract (`v1`, `2026-12-10`)  
**Scope:** Applies across all `~30K` paradigm explorations (`C1-E`, `M6-01`, `M6-02A` dev analyses) and all `S1 -> S6` (`<= 10,000,000` unique parameter) intermediate scaling rungs preparing for future `100M–7B+` LLM forecasts.  
**Governance Lock:** Preserves the original `S1` cold-sentinel disposition (`OBS-020`, `7/30` qualified slots / `5/26` distinct weights, remaining `S1` cohort HELD, `0` sealed looks), the nine registered `S1..S6` gates, the `<= 10,000,000` parameter ceiling, and the `$18.00` combined `C1-E + S1..S6` hard spend cap.

---

## 1. Anti-Overclaim & Extrapolation Guardrails

1. **Three-Point Interpolation Ban:** A three-parameter offset power law $L(N) = c_0 + a N^{-\alpha}$ has three free degrees of freedom and interpolates any three monotone size points trivially. No empirical curve may be labeled a **size scaling law** until at least **four** passing size rungs exist and a held-out larger rung is tested out-of-sample against constant, piecewise-plateau, and log-linear alternatives.
2. **Censored Teacher Cells vs. Editor Losses:** Failed teacher-qualification pilots or compute timeouts (`S1` sentinel: `2/15` `s1_tf_34k` slots / `1/13` unique weights; `5/15` `s1_gru_35k` slots / `4/13` unique weights) MUST be recorded as `"CENSORED_TEACHER_PILOT_ZERO_EDITOR_SCORES"` with all native editor loss, operator-storage, marginal-cost, and $T^*$ fields set to `null`. Untrained gated rungs (`S2..S6`) MUST be recorded as `"UNTRAINED_GATED_ZERO_SPEND"` with `null` empirical fields.
3. **Forecast Boundary:** The `100M–7B+` open-LLM regime (`Zoo-2` / `Zoo-3`) remains strictly an untouched forecast target (`$0` spend, `0` downloads) until earned intermediate scaling gates and human publication/scale release.

---

## 2. Granular Per-Block Observation Schema

Every scaling-contract export (`granular_per_block_scaling_contract_rows`) records **one row per independent block, command, and method** keyed by:

| Field | Definition |
|---|---|
| `row_status` | `EVALUATED_DEV_BLOCK`, `EVALUATED_CONFIRMATORY_BLOCK`, `CENSORED_TEACHER_PILOT_ZERO_EDITOR_SCORES`, or `UNTRAINED_GATED_ZERO_SPEND` |
| `study`, `split`, `bank` | Explicit study (`M6-01`, `M6-02A`, `C1-E`, `S1..S6`), split (`train_cal`, `dev_val`, `sealed_test`), and exact evaluation bank identity |
| `architecture`, `width_d`, `depth_L` | Model family (`mlp`, `transformer`, `gru`), hidden width $d$, and layer count $L$ |
| `actual_N_subject`, `N_compiler` | Exact unique subject parameter count and learned compiler/decoder parameter count (`0` for closed-form local-frame or direct LoRA) |
| `task_command`, `independent_block_id` | Command (`corner`, `flip`, `ask_dose`, `persona`) and independent calibration/lineage block ID (the cluster unit for all bootstrap intervals) |
| `access_class`, `method` | Exact access regime (`exact_prob`, `sampled_draws`, `penult_readout`, `multilayer_grad`, `full_weights`) and method identifier |
| `m_unique_interior_queries`, `repeats_R`, `new_external_target_queries_per_edit` | Unique online/interior probe prompts $m$, multinomial draws per prompt $R$ (`0` when exact probabilities are read), and new external target queries bought per edit |
| `compute_budget`, `teacher_qc_qualified` | Exact step/solve budget and boolean cohort/block teacher QC qualification status |

Paired cross-method comparisons MUST share common prompts, command strengths, roles, and source lineages; cross-scale comparisons (`S_{k-1}` vs. `S_k`) MUST evaluate both rungs on a shared held-out-family bank under an identical command distribution rather than mixing rung-specific schedules.

---

## 3. Exact Functional Divergences & Group KL Chain Decomposition

Let $p$ denote the exact generating distribution, $s$ the unedited native source checkpoint's softmax distribution, $q$ the emitted native edited checkpoint's softmax distribution, and $t_{\mathrm{ref}}$ a matched-access same-task reference editor (such as matched-packet Arm 6 `same_packet_matched_access_direct_merged_lora_r4`).

1. **Forward KL Convention (`nats`):**
   $$\mathrm{KL}(p \,\|\, q) = \mathbb{E}_{x}\!\left[\sum_{c=1}^{K} p(c \mid x)\,\log\frac{p(c \mid x)}{q(c \mid x)}\right], \quad 0 \log 0 := 0, \quad \mathrm{KL}(p \,\|\, q) := +\infty \text{ if } \exists (x,c): p(c \mid x) > 0 \land q(c \mid x) = 0.$$
   Evaluated via numerically stable `log_softmax` / FP64 log-ratios alongside full-distribution total variation $\mathrm{TV}(p, q) = \frac{1}{2}\sum_c |p_c - q_c|$ and sum-of-$K$ excess Brier $\sum_c (p_c - q_c)^2$. When an external arm emits only finite samples or argmax decisions rather than a full distribution, the export MUST state which losses are estimable and explicitly label any Dirichlet/Laplace pseudocount smoothing applied to input observations.
2. **Four Distinct Outcomes (Never Summed into a Fake Lower Bound):**
   - **Subject Original Oracle KL:** $\mathrm{KL}(p_{\mathrm{src}} \,\|\, s)$ (baseline teacher/subject approximation error at size $N$). Because KL violates the triangle equality ($\mathrm{KL}(p \,\|\, q) \neq \mathrm{KL}(p \,\|\, t) + \mathrm{KL}(t \,\|\, q)$), measured teacher error is **not** a mathematical lower bound on $\mathrm{KL}(p_{\mathrm{tgt}} \,\|\, q)$.
   - **Target Oracle KL & Signed Paired Excess KL vs. Matched Reference:** $\mathrm{KL}(p_{\mathrm{tgt}} \,\|\, q)$ on target prompts and **signed** paired $\Delta\mathrm{KL}(q, t_{\mathrm{ref}}) = \mathrm{KL}(p_{\mathrm{tgt}} \,\|\, q) - \mathrm{KL}(p_{\mathrm{tgt}} \,\|\, t_{\mathrm{ref}})$ (preserving negative values when $q$ improves on $t_{\mathrm{ref}}$).
   - **Protected Drift vs. Actual Source:** $\mathrm{KL}(s \,\|\, q)$ and $\mathrm{TV}(s, q)$ on protected prompts.
   - **Source-Denominator Sibling Retention (`g9`):** Own-minus-swapped retention anchored strictly on **original source-pair disagreements** (`source_pair_preds`), reporting qualifying pairs, scheduled pairs, and both children's disagreement support (per Wave-4 `SiblingRetentionDenominatorInversionAndCollapseCounterexampleStmt`).
3. **Exact Action-Group KL Chain Rule (Weighted by $p(g)$):**
   For any partition of actions into coarse groups $G$ (e.g., $\mathrm{Ask} = \{0, 1\}$ vs. $\mathrm{NonAsk} = \{2..7\}$ on `S1`, or $\mathrm{Class1} = \{1\}$ vs. complement on `C1-E`), decompose:
   $$\mathrm{KL}(p \,\|\, q) = \underbrace{\mathrm{KL}(p_G \,\|\, q_G)}_{\text{coarse group-mass KL}} + \underbrace{\sum_{g \in G} \mathbb{E}_x\!\left[p(g \mid x)\,\mathrm{KL}\big(p(\cdot \mid g, x) \,\|\, q(\cdot \mid g, x)\big)\right]}_{\text{oracle-weighted within-group conditional KL}},$$
   and assert exact machine-precision closure $|\mathrm{KL}_{\mathrm{full}} - (\mathrm{KL}_{\mathrm{coarse}} + \mathrm{KL}_{\mathrm{within}})| < 10^{-11}$ (complementing Wave-4 `HierarchicalTwoLevelPolicyTotalVariationDecompositionStmt`).
4. **Finite-Sample Audit-Label Bias Law & De-Biased / Paired Estimators (When Oracle $p$ Is Observed Only via $R$ Audit Draws):**
   - In synthetic rungs (`Zoo-1` `M6-01`, `M6-02A` `C2`, `C1-E`, `S1..S6`), exact oracle $p$ is available to the evaluator, so $\mathrm{KL}(p \,\|\, q)$ and $\|q - p\|_2^2$ have zero label-sampling bias.
   - In future human- or external-judge-labeled rungs where $p$ is observed only through an empirical histogram $\hat{p} = n / R$ of $R$ independent audit draws on each prompt (independent of fixed prediction $q$):
     $$\mathbb{E}\!\left[\|q - \hat{p}\|_2^2\right] = \|q - p\|_2^2 + \frac{1 - \|p\|_2^2}{R}, \qquad \mathbb{E}\!\left[\mathrm{KL}(\hat{p} \,\|\, q)\right] = \mathrm{KL}(p \,\|\, q) + \mathbb{E}\!\left[\mathrm{KL}(\hat{p} \,\|\, p)\right] \quad (\text{for } q > 0 \text{ on } \mathrm{supp}(p)).$$
     At $q = p = (\tfrac{1}{2}, \tfrac{1}{2})$, raw plug-in $\|q - \hat{p}\|_2^2$ produces a fictitious $1/R$ curve ($0.5, \tfrac{1}{6}, \tfrac{1}{16}$ at $R = 1, 3, 8$; verified across `352` histograms in `ap-hwAi99JR4q9uOJJ2ELLYNf`).
   - **Mandatory Estimators Under Sampled Audit Labels:**
     - For **$R \ge 2$** independent audit draws per prompt: estimate $\|p\|_2^2$ unbiasedly via the U-statistic collision estimator $\widehat{\|p\|_2^2} = \sum_{a=1}^{K} \frac{n_a (n_a - 1)}{R (R - 1)}$ before reporting absolute excess Brier.
     - For **$R = 1$** single-label audit banks: a distribution-free unbiased per-prompt estimator of absolute excess Brier / excess KL is impossible at one draw (different $p$ still induce different label distributions; cf. Wave-2 `ExpectedMulticlassBrierDecompositionStmt`), so report per-prompt absolute excess Brier / excess KL as `null` and score **paired differences on the identical audit draws**, $\Delta \widehat{\mathrm{Brier}}(q_1, q_2) = \|q_1 - \hat{p}\|_2^2 - \|q_2 - \hat{p}\|_2^2$ and $\Delta \widehat{\mathrm{KL}}(q_1, q_2) = \sum_{a} \hat{p}_a \log(q_{2,a} / q_{1,a})$, which cancel the unknown label entropy and $1/R$ variance bias exactly.

---

## 4. Nested Query Curves, Equal-Compute Curves & Width-Transfer Stability

1. **Frozen Nested Query Panels ($m_{\mathrm{unique}}$ at Fixed $N$):** Order probe candidates before viewing interior responses so $I_{m_1} \subset I_{m_2} \subset \dots \subset I_{m_k}$ and share sample prefixes across $m$, separating `exact_probability` ($R = 0$) from `sampled_draws` ($R \in \{16, 32, 64, 128, 256\}$). Historical `M6-01` (`192` own `P_enc` vs. nested `512 / 2048 / 8192`) and `M6-02A` `C2` (`24×8 / 64×3 / 192×1` fixed-192 allocation) curves retain their exact panel/pointwise-interval scope labels.
2. **Anytime Equal-Compute Curves ($C$ at Fixed $N, m$):** Sweep matched-packet direct Merged-LoRA gradient steps (`8, 16, 32, 48, 96`) on the identical inferred packet surface (`0` new external target queries) to map the exact loss-vs-GPU-ms / FLOPs frontier.
3. **Width / Depth / Rank / Ridge Scaling Grid, Width-Clone Invariance Control & Dual Gram Solve (`0.28125 MiB` at All Widths):**
   - **Clone-Invariance Law (No Universal $1/d$ Ridge):** Under the sum-of-squares feature convention, a $k$-fold function-preserving penultimate channel clone ($H_k = [H, \dots, H]$, $W_{\mathrm{out}, k} = \tfrac{1}{k}[W_{\mathrm{out}}, \dots, W_{\mathrm{out}}]$ with the bias column kept fixed at `1`) preserves every source logit identically while scaling the non-bias feature Gram $H_k H_k^\top = k H H^\top$. Holding ridge fixed at $\lambda = 0.35$ alters the fitted logit-shift operator norm under a $2\times$ clone (median `0.1530` `s1_tf_34k` / `0.1319` `s1_gru_35k` across the `26` `S1` pilot feature matrices in `ap-N9pvvJmNJUSTe9vSCV5vfD`, SHA-256 `9f1ed8b800d7d769c074d115d2225293b40c20bc3c15ef76ac2c2e04580eda3b`), whereas **scaling the non-bias feature penalty by $k$ ($\lambda_{\mathrm{feat}} \propto d$, bias penalty held fixed)** or **isometric feature scaling $H_k = [H, \dots, H]/\sqrt{k}$** restores exact operator invariance ($\le 4.81 \times 10^{-12}$). Consequently, a universal $1/d$ ridge penalty has no invariance justification.
   - **Mandatory Spectrum & Clone Diagnostics:** At every rung, log effective degrees of freedom $\mathrm{df}_{\mathrm{eff}} = \mathrm{tr}\big(G (G + \Lambda)^{-1}\big)$, the penultimate Gram eigenvalue spectrum (top-1, median, trace), layerwise relative Frobenius update norms $\|\Delta W_\ell\|_F / \|W_\ell\|_F$ (`head` vs. `internal`), steps, token counts, and a function-preserving $2\times$ width-clone control before attributing any slope to model size $N$.
   - **Width-Invariant Dual Gram Solve:** When $m = 192 < d_{\mathrm{penult}}$ on large-width rungs (e.g. `S6` GRU $d = 1,008$, where primal $H^\top H + \lambda I_d$ is $7.767\text{ MiB}$ in FP64), use the mathematically identical Woodbury/dual Gram solve $H^\top (H H^\top + \lambda I_{192})^{-1} \Delta L$ (`0.28125 MiB` FP64 Gram at every width; verified to $\le 1.84 \times 10^{-13}$ agreement across all declared `S1..S6` widths in `ap-VqwhfYcQ1QFog4AddkhHKo`) and make the identical solver/cache accounting available to all matched baselines.

---

## 5. Four-Term Common-Unit Cost Law & Matched-Access Break-Even $T^*$

Total workload cost across $B$ calibration blocks, $S$ edited source checkpoints, and $T$ target edits MUST be accounted in **common units** (never adding forward calls to multinomial draws or omitting calibration/failed/verification overhead):

$$\mathrm{Cost}(B, S, T) = A_{\mathrm{global}} + B \cdot A_{\mathrm{block}} + S \cdot A_{\mathrm{subject}} + T \cdot c_{\mathrm{edit}}$$

1. **No Cross-Block Pooling:** $A_{\mathrm{block}}$ (calibration teachers + online packet fit for one independent world/task block) scales with $B$ and MUST NEVER be amortized across unrelated blocks.
2. **Unmeasured Units Stay `null`:** In read-only evaluations of cached checkpoints where offline teacher training is not executed, offline teacher GPU-ms MUST remain `null` (with exact teacher model counts and forward calls recorded), while online decoder fits, packet fits, per-subject encoding, marginal edit + standalone reload verification are timed with `torch.cuda.synchronize()` (`NVIDIA L4`, `FP32`). Analytic FLOP formulas MUST carry `"is_analytic_flop_estimate": true`.
3. **Four Separate Memory Fields (`bytes` & `MiB`):**
   - `unique_persistent_operator_bytes` ($O(1)$/`0` for closed-form local-frame & direct LoRA; $O(d \cdot r)$ for `SharedBlockDiagSkipHyperdecoder`; $O(K \cdot N)$ for global basis). Because architecture geometry shifts operator footprint by **2x at fixed $N$** (verified across all 10 registered `S1..S6` cells in `architecture-storage-ad87648.json`, SHA-256 `4fbb313a9121ce13a96c4608e842338216b7a9f686591e34da6dace5afbede28`: at `S3` `305,192` wide vs. `305,056` deep, Arm-6 rank-4 LoRA `A/B` payloads are `53.25 KiB` vs. `103.19 KiB` while `SharedBlockDiagSkipHyperdecoder` is `2.662 MiB` vs. `1.358 MiB`; at `S6` TF `9,967,240p` [`38.022 MiB` subject] vs. `S6` GRU `9,556,904p` [`36.457 MiB` subject], head delta is `11.03 KiB` / `31.53 KiB`, `SharedBlockDiagSkip` is `6.824 MiB` / `13.099 MiB`, and full rank-24 global basis + base + coeff net is `950.561 MiB` / `911.428 MiB`), every operator-size curve MUST index by `(architecture, width_d, depth_L)` rather than scalar $N$ alone.
   - `resident_decoder_bytes`
   - `emitted_checkpoint_fp32_tensor_bytes` (distinct from `.pt` zip container disk bytes)
   - `peak_working_cuda_bytes`
4. **Matched-Access Break-Even $T^*$ vs. Arm 6 (`same_packet_matched_access_direct_merged_lora_r4`):**
   - Because matched-packet Arm 6 and closed-form/factorized packet editors BOTH consume `0` new external target queries per edit and share identical $A_{\mathrm{block}}$ and $A_{\mathrm{subject}}$, matched-access economics MUST compare incremental setup $\Delta A = A_{\mathrm{method}} - A_{\mathrm{Arm6}}$ against marginal edit cost saving $b_{\mathrm{Arm6}} - c_{\mathrm{method}}$ in synchronized GPU-ms / USD / FLOPs **only when matched quality holds on all commands**:
     $$T^*_{\mathrm{real}} = \frac{\Delta A}{b_{\mathrm{Arm6}} - c_{\mathrm{method}}}, \qquad T^*_{\mathrm{ceil}} = \left\lceil \max(0, T^*_{\mathrm{real}}) \right\rceil \quad \text{iff } b_{\mathrm{Arm6}} > c_{\mathrm{method}} \text{ (95\% LCB > 0)}.$$
   - Otherwise export explicit status `"UNMATCHED_QUALITY_NO_CROSSOVER"`, `"DOMINATED_MARGINAL_NO_CROSSOVER"`, `"SLOPE_DIFFERENCE_STATISTICALLY_UNRESOLVED"`, or `"OFFLINE_TEACHER_SETUP_UNMEASURED_IN_READONLY_RUN"`. External-oracle query-saving scenarios (comparing against Arm 17 buying new sampled target queries) MUST be labeled `"EXTERNAL_ORACLE_SCENARIO_ONLY_NOT_ALL_IN_COMPUTE"`.
