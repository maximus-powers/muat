# Prospective Preregistration & Phase-2A Falsifier Specification (`v1.2`): Flagship 2 — Large-Scale Local-Frame Editing via `M4` Spectral MRI & Implicit Multi-Layer Nullspace Routing

- **Flagship & Track:** **Flagship 2 (`Track 2`) · `v1.2` (`Astra Phase-2A v1.2 Remediation: Live Full-Fact/Paraphrase/Diagnostic Admission Gate Before Cache/Read, Complementary Cancellation Routing & Machine-Precision vs svd_tol Truncation Taxonomy, End-to-End Variable-Length Masking Invariance, True 64-Step step=1 Sequential Accumulation with Exogenous/Endogenous Provenance, 0-Clone Serial 6-Arm HF Runner + Qwen2 Smoke, & Scoped 20-Seed Synthetic Calibration` · `0` GPU Runs Dispatched · Phase-2B Stage-1 GPU Execution Strictly Gated Behind `--mode phase2b-stage1-gpu --confirm-astra-flagship2-gpu-approved`)**
- **Frozen Phase-2A Manifest (`v1.2`):** [flagship2_phase2a_manifest_v1_2.json](flagship2_phase2a_manifest_v1_2.json)
- **Phase-2A CPU Falsifier & Metadata Receipt (`v1.2`):** [flagship2_phase2a_falsifier_receipt_v1_2.json](flagship2_phase2a_falsifier_receipt_v1_2.json)
- **Preserved Historical `v1.0` & `v1.1` Evidence (`100%` Byte-for-Byte Immutable):**
  - `v1.0` Manifest (`155fa3b7e3a871257a5814cb5b6583a506ddcb87d1f9e08134059d7ed3308998`): [flagship2_phase2a_manifest_v1.json](flagship2_phase2a_manifest_v1.json)
  - `v1.0` Falsifier Receipt (`dc3c5a9f86e200f085797f0ce6657e87f017790a9e957236b44130cca616a63c`): [flagship2_phase2a_falsifier_receipt_v1.json](flagship2_phase2a_falsifier_receipt_v1.json)
  - `v1.1` Manifest (`b121bd1182679709d7940bf2537a35fc0f912c862f23a18946a4070f42d985fd`): [flagship2_phase2a_manifest_v1_1.json](flagship2_phase2a_manifest_v1_1.json)
  - `v1.1` Falsifier Receipt (`a48200edd648e63d0ffe642885466a7032e806ed3bcec367904d94edf03b1750`): [flagship2_phase2a_falsifier_receipt_v1_1.json](flagship2_phase2a_falsifier_receipt_v1_1.json)
- **Implementation Modules:**
  - Core Library: `model_zoo/muat_lib/flagship2_spectral_mri_editing.py`
  - Unit Test Suite (`32` tests): `model_zoo/muat_lib/tests/test_flagship2_spectral_mri_editing.py`
  - Modal Off-Pi Driver: `milestones/scripts/modal_flagship2_spectral_mri_editing.py`
- **Billing, Compute, & Publication Guardrails:**
  - **Study Ledger Key:** `flagship2_editing_spectral_mri` (**`<= $0.15` incremental `v1.2` CPU preflight budget** inside the **`$0.55` cumulative Phase-2A CPU sub-cap** and **`$50.00` all-time project ceiling**; Carbon's main thread is sole writer of `milestones/shared_project_billing_registry.json`).
  - **Phase-2A CPU Preflight Budget (`v1.2`):** `cpu=4.0`, `memory=8192` MiB, `timeout=240`s (`+30.0`s container overhead) at `$0.28/hr` = **`$0.021000 <= $0.15`** worst-case reservation per run, **`0` GPUs**, **`0` multi-GB checkpoint weight downloads**, **`0` Modal Volume mounts**, and **`0` pre-freeze `P_audit_sealed` touches**.
  - **AST-Verified Zero-Upload, Ruff, `compileall`, & GPU Firewall:** Static AST inspection bans all HuggingFace Hub mutation identifiers (`push_to_hub`, `upload_file`, `upload_folder`, `create_repo`, `create_commit`), verifies both default repo `ruff check` and `--select E,F,I,UP,B,SIM,RUF,FURB,PLR0402`, runs `python -m compileall -q` and `pytest -W error::RuntimeWarning`, and verifies that `gpu=` execution is unreachable unless both `--mode phase2b-stage1-gpu` and `--confirm-astra-flagship2-gpu-approved` (`default = False`) are explicitly supplied after independent `gpt-6.3-astra` sign-off.

---

## 1. Core Scientific Problem, Exact Unclamped `M4` Spectral MRI Laws, & End-to-End Masked Drift Taxonomy

Nullspace-projected knowledge and behavioral editing methods (such as fixed-layer `AlphaEdit` and `ROME`) enforce first-order locality at a single pre-selected MLP `down_proj` layer $\ell_{\text{fixed}}$ by projecting target post-nonlinearity key vectors $H_{\text{tgt}}(\ell_{\text{fixed}}) \in \mathbb{R}^{B \times d_{\text{ff}}}$ onto the orthogonal complement $\ker(H_{\text{prot}}(\ell_{\text{fixed}}))$ of protected anchor features $H_{\text{prot}}(\ell_{\text{fixed}}) \in \mathbb{R}^{P \times d_{\text{ff}}}$. As sequential edit count $B$ or relational domain overlap grows, single-layer nullspace projection suffers steep weight-norm amplification, collateral neighbor drift, and capacity collapse.

### 1.1 Exact Single-Vector $1 / (1 - c^2)$ Amplification & Neighbor Perturbation Identities

Let $Q_{\text{prot}}(\ell) \in \mathbb{R}^{d_{\text{ff}} \times r_{\text{prot}}}$ be an orthonormal basis for $\mathrm{span}(H_{\text{prot}}(\ell))$ computed in `torch.float64` with consistent singular-value rank tolerance $\tau_{\text{rank}} = \text{svd\_tol} \cdot \max(\sigma_{\max}, 1.0)$, and let $P_{\text{null}}(\ell) = I_{d_{\text{ff}}} - Q_{\text{prot}}(\ell) Q_{\text{prot}}(\ell)^\top$ be the orthogonal projector onto $\ker(H_{\text{prot}}(\ell))$.

- **Theorem (Exact Unclamped Single-Vector Nullspace Norm Amplification):** Let $h \in \mathbb{R}^{d_{\text{ff}}} \setminus \{0\}$ be any nonzero target key whose **unclamped** directional cosine with $\mathrm{span}(Q_{\text{prot}}(\ell))$ is
  $$c = \frac{\|Q_{\text{prot}}(\ell)^\top h\|_2}{\|h\|_2} \in [0, 1).$$
  Projecting onto $\ker(H_{\text{prot}}(\ell))$ yields $\|P_{\text{null}}(\ell) h\|_2^2 = \|h\|_2^2 (1 - c^2) > 0$. Relative to the minimum-Frobenius-norm unconstrained edit $\Delta W_{\text{unproj}}^* = \frac{\delta v\, h^\top}{\|h\|_2^2}$ (with $\|\Delta W_{\text{unproj}}^*\|_F^2 = \frac{\|\delta v\|_2^2}{\|h\|_2^2}$), every exact nullspace edit $\Delta W \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$ satisfying $\Delta W Q_{\text{prot}}(\ell) = 0$ and $\Delta W h = \delta v$ obeys $\|\Delta W\|_F^2 \ge \frac{\|\delta v\|_2^2}{\|h\|_2^2 (1 - c^2)}$, and the unique minimum-Frobenius-norm exact nullspace edit
  $$\Delta W_{\text{null}}^* = \frac{\delta v \bigl(P_{\text{null}}(\ell) h\bigr)^\top}{\|h\|_2^2 (1 - c^2)}$$
  incurs **exact unclamped squared-norm amplification**:
  $$\|\Delta W_{\text{null}}^*\|_F^2 = \frac{\|\delta v\|_2^2}{\|h\|_2^2 (1 - c^2)} = \kappa_{\text{vec}}(h)\,\|\Delta W_{\text{unproj}}^*\|_F^2, \qquad \kappa_{\text{vec}}(h) := \frac{1}{1 - c^2} \quad (c \in [0, 1)).$$

- **Exact Neighbor Perturbation Identity (`exact_single_vector_neighbor_perturbation_norm`):** Let $h_{\text{nbr}} \in \mathbb{R}^{d_{\text{ff}}} \setminus \{0\}$ be any semantic neighbor key with directional cosine $c_{\text{nbr}} = \frac{\|Q_{\text{prot}}(\ell)^\top h_{\text{nbr}}\|_2}{\|h_{\text{nbr}}\|_2} \in [0, 1]$ to $\mathrm{span}(Q_{\text{prot}}(\ell))$, and define unit projected directions $\hat{h}_\perp = \frac{P_{\text{null}}(\ell) h}{\|P_{\text{null}}(\ell) h\|_2}$ and (for $c_{\text{nbr}} < 1$) $\hat{h}_{\text{nbr},\perp} = \frac{P_{\text{null}}(\ell) h_{\text{nbr}}}{\|P_{\text{null}}(\ell) h_{\text{nbr}}\|_2}$ (with $\langle \hat{h}_\perp, \hat{h}_{\text{nbr},\perp}\rangle := 0$ when $c_{\text{nbr}} = 1$). Because $\Delta W_{\text{null}}^* Q_{\text{prot}}(\ell) = 0$, the exact linear impulse on $h_{\text{nbr}}$ satisfies:
  $$\|\Delta W_{\text{null}}^* h_{\text{nbr}}\|_2 = \frac{\|h_{\text{nbr}}\|_2}{\|h\|_2} \sqrt{\frac{1 - c_{\text{nbr}}^2}{1 - c^2}} \,\bigl|\langle \hat{h}_\perp, \hat{h}_{\text{nbr},\perp}\rangle\bigr|\,\|\delta v\|_2 \le \frac{\|h_{\text{nbr}}\|_2}{\|h\|_2} \sqrt{\frac{1 - c_{\text{nbr}}^2}{1 - c^2}}\,\|\delta v\|_2,$$
  where $|\langle \hat{h}_\perp, \hat{h}_{\text{nbr},\perp}\rangle| \in [0, 1]$ is the projected directional cosine factor; thus $\frac{\|h_{\text{nbr}}\|_2}{\|h\|_2}\sqrt{\frac{1 - c_{\text{nbr}}^2}{1 - c^2}}\,\|\delta v\|_2$ is an exact upper bound in general that is tight iff $\hat{h}_{\text{nbr},\perp} = \pm \hat{h}_\perp$ (projected components align).

### 1.2 End-to-End Variable-Length Attention Masking Invariance (`Item 3`) & Three-Metric Protected Drift Taxonomy

- **End-to-End Active-Token Masking Across Compilation, Prior-Fact Protection, & Sealed Audit:** Every path across both `MiniatureCausalTransformerLM` and Hugging Face `PreTrainedModel` (`Qwen2ForCausalLM`) threads explicit per-example `attention_mask`, canonicalizing active non-pad token spans (`attention_mask != 0`) with masked attention/zeroed pad positions and rightmost active token index (`attention_mask.sum(dim=-1) - 1` on contiguous prefixes, never `seq_len - 1` or all-ones dummy masks). Sequential edit compilation and prior-fact key protection (`[P_opt_anchors; prior_edits]`), locality neighbor & capability-anchor KL, masked active-span sequence NLL, and greedy rollout fluency are all invariant (`< 1e-12` in `FP64`, `< 1e-6` in `BF16`) under arbitrary variable-length leading and trailing masked padding (`token_id=0, attention_mask=0`).
- **Three Distinct Protected-Drift Metrics:**
  1. `local_layer_protected_key_drift_fp64`: $\max_\ell \|H_{\text{prot},\text{fp64}}(\ell) \Delta W_{\ell,\text{fp64}}^\top\|_F$ in solver `FP64` precision,
  2. `local_layer_protected_key_drift_deployed`: $\max_\ell \|\text{down\_proj}_{\text{edited},\ell}(H_{\text{prot}}(\ell)) - \text{down\_proj}_{\text{base},\ell}(H_{\text{prot}}(\ell))\|_F$ after casting model parameters and $\Delta W_\ell$ to deployed dtype (`BF16` or `FP32`),
  3. `downstream_final_logit_protected_kl_deployed` & `downstream_final_logit_max_abs_diff`: end-to-end full-model final active non-pad token $\mathrm{KL}(p_{\text{base}} \,\|\, p_{\text{edited}})$ and $\max |z_{\text{edited}} - z_{\text{base}}|$ in deployed dtype, capturing prefix-token propagation through downstream causal self-attention layers.

---

## 2. Matrix-Free Implicit Nullspace Solver, Complementary Cancellation Routing, & Machine-Precision vs `svd_tol` Truncation (`Item 2`)

### 2.1 Matrix-Free Implicit Nullspace Projection (`ImplicitNullspaceBasis`)

Explicit nullspace projectors allocate a dense $d_{\text{ff}} \times d_{\text{ff}}$ `FP64` matrix (`18,944 x 18,944 x 8 = 2.674 GiB` per layer on `Qwen2.5-7B-Instruct`). `ImplicitNullspaceBasis` stores only $V_{\text{prot}} \in \mathbb{R}^{d_{\text{ff}} \times r_{\text{prot}}}$ (`37.0 MiB` at `r_prot = 256`, a **`74.0x` per-layer reduction**), applies $P_{\text{null}}(X) = X - (X V_{\text{prot}}) V_{\text{prot}}^\top$ in $O(B \cdot d_{\text{ff}} \cdot r_{\text{prot}})$, and solves $B \times B$ dual-Gram systems in `torch.float64` with `< 1e-12` parity against dense `M5`.

### 2.2 Complementary Cancellation Columns & Dual $\tau_{\text{mach}}$ vs $\tau_{\text{rank}}$ 4-Regime Routing (`scope = "fixed_additive_linearized_nullspace_model"`)

For each candidate layer $\ell \in \mathcal{L}_{\text{cand}}$, define $H_{\ell,\text{proj}} = P_{\text{null},\ell}(H_\ell)$ and $B \times B$ projected Gram $G_\ell = H_{\ell,\text{proj}} H_{\ell,\text{proj}}^\top$, and define the joint projected design $K = [H_{\ell,\text{proj}}]_{\ell \in \mathcal{L}_{\text{cand}}}$. To prevent squaring-induced singular-value loss and distinguish proven algebraic infeasibility from numerical `svd_tol` truncation, `SpectralMRINullspaceRouter` evaluates **both** unsquared machine-precision joint range metrics at $\tau_{\text{mach}} = 10^{-14} \cdot \max(\sigma_{\max}(K), 1.0)$ (`r_mach`, `mach_min_norm`) **and** regularized rank metrics at $\tau_{\text{rank}} = \text{svd\_tol} \cdot \max(\sigma_{\max}, 1.0)$ (`r_reg`, `reg_min_norm`):

1. **`REGIME_3A_HARD_IMPOSSIBILITY` (`[HARD-IMPOSSIBILITY]`):** Triggered **only** when $r_{\text{mach}}(Y) > \text{range\_tol}$ (`numerical_truncation_vs_infeasibility = "proven_algebraic_range_exclusion"` — $Y$ has nonzero residual outside $\sum_{\ell \in \mathcal{L}_{\text{cand}}} \mathrm{Range}(H_{\ell,\text{proj}})$ even at machine precision). Abstains fail-closed (`0` weight change).
2. **`REGIME_3B_ILL_CONDITIONED_POLICY_ABSTENTION` (`[POLICY-ILL-CONDITIONED]`):** Triggered whenever a finite algebraic solution exists ($r_{\text{mach}}(Y) \le \text{range\_tol}$) **yet** either $r_{\text{reg}}(Y) > \text{range\_tol}$ (sub-`svd_tol` singular directions required, e.g., `H = [1, 5e-7], P = [1, 0], Y = 1` with exact finite `w = [0, 2e6]`, logged as `numerical_truncation_vs_infeasibility = "sub_svd_tol_finite_ill_conditioned"` with `machine_precision_joint_min_norm = 2e6`) **or** minimum-norm / effective amplification exceeds `policy_max_min_norm` / `policy_max_amplification` (`"above_svd_tol_policy_ceiling_exceeded"`).
3. **`REGIME_1_SINGLE_LAYER_NULLSPACE`:** Selected when $\exists \ell \in \mathcal{L}_{\text{cand}}$ with $r_{\text{range}}(\ell, Y) \le \text{range\_tol}$ and $\kappa_{\text{eff}}(\ell, Y) \le \tau_{\text{crowd}}$ (within policy ceilings); selects $\ell^*$ minimizing target-specific $\|\Delta W_{\ell,\min}(Y)\|_F^2$.
4. **`REGIME_2_MULTI_LAYER_NULLSPACE` (Preserving Complementary Cancellation Columns & Selected-Window Policy Recheck):** Retains **all** layers with `projected_target_rank > 0` without any `coverage > 0` single-layer marginal pre-filter — preserving complementary cancellation columns whose marginal inner product with $Y$ is zero (such as `H1 = [e1; e1], H2 = [e1; 0], P1 = P2 = e3, Y = (0, 1)^T`, where `H2` projects onto the orthogonal complement residual $r = (-0.5, 0.5)^\top$ to yield exact `(+e1, -e1)` with residual `< 1e-12`). Multi-layer subsets are selected by joint projected-range residual + greedy orthogonal-complement residual reduction, **explicitly rechecking projected min-norm and effective amplification on the selected $K$-layer window itself** (e.g., 4 identical layers with `H = [[1.0, 0.001]], P = [[1.0, 0.0]], Y = [[1.0]]` have 4-layer min norm `500.0 <= 550.0` yet 3-layer window min norm `1000 / sqrt(3) = 577.350 > 550.0`): if the selected $K$-layer window violates `policy_max_min_norm` or `policy_max_amplification`, the router expands $K \to K + 1 \dots$ **only** when policy permits expansion (`allow_policy_window_expansion = True` or `max_allowed_routed_layers > K`) and the expanded window satisfies all bounds, otherwise routing fail-closed to **`REGIME_3B_ILL_CONDITIONED_POLICY_ABSTENTION`**. `solve_routed_nullspace_linear_system` likewise verifies both the subset's joint range residual and the realized dual-Gram solve residual/norm.

---

## 3. Disjoint 4-Role Firewall & Live Payload + Diagnostic Admission Gate (`Item 1`)

1. **Strict 4-Role Probe Disjointness (`P_enc / P_opt / P_val / P_audit_sealed`):**
   - **`P_enc` (Active Sensing-Only):** Measures unsupervised per-layer RMS key scale, effective rank, conditioning, and relative ridge scale factors.
   - **`P_opt` (Optimization-Only):** Target edits + `p_opt_protected_input_ids` construct $Q_{\text{prot}}$ and compile $\Delta W$. `P_val` is **never** folded into $H_{\text{prot}}$.
   - **`P_val` (Validation-Only):** Used exclusively via `score_compiled_model_on_p_val` for hyperparameter selection.
   - **`P_audit_sealed` (Consume-Once Confirmation Bank):** Locked inside `EditingSealedSplitAccessGuard`.
2. **Full Fact/Paraphrase Payload & Alignment SHA-256 Binding:**
   - At `freeze` time AND in every `EditingAccessAuditRecord`, canonical SHA-256 binds ordered `fact_id`s, exact raw tensor bytes/shape/dtype of `input_ids`, `attention_mask`, `last_token_idx`, `old_target_tokens`, `new_target_tokens`, AND exact paraphrase-to-fact alignment (`paraphrase_id -> parent_fact_id`, paraphrase `input_ids` / `attention_mask` / `last_token_idx`, and target tokens matching the parent fact's `old_target_tokens` and `new_target_tokens`) for both `P_val` paraphrases and `P_audit_sealed` paraphrases.
3. **Live Payload & Diagnostic Re-Verification Before `authorized_sealed_looks` & Before Retry Cache Lookup:**
   - At `SealedEditingAuditEvaluator` admission — **strictly BEFORE** incrementing `authorized_sealed_looks` AND **strictly BEFORE** any idempotent retry cache lookup — `_verify_live_admission_before_sealed_read` recomputes from the caller's live objects:
     * Live realized `down_proj` & untouched trunk digests for every `(arm_name, B)`,
     * Full live fact & paraphrase payload digests + paraphrase-to-parent-fact target/ID alignment for every `B` against both the freeze manifest and `matched_access` records,
     * All published pre-audit diagnostics (`local_layer_protected_key_drift_fp64`, `local_layer_protected_key_drift_deployed`, `max_layer_weight_frob_sq`, `total_weight_frob_sq`, `n_layers_edited`, routing regime, selected layers) directly from live weights + frozen `P_opt` tensors.
   - Any rolled `new_target_tokens` / `input_ids`, misaligned paraphrase parent/target, or spoofed diagnostic float (`local_layer_protected_key_drift_fp64 = 123`) raises `RuntimeError` (`SEALED_ADMISSION_DENIED`) before opening `P_audit_sealed` (`authorized_sealed_looks == 0` on first admission, or unchanged `1` on post-eval tampered retry).

---

## 4. True `64`-Step (`step = 1`) Sequential Accumulation, Exogenous vs Endogenous Provenance, 0-Clone Serial 6-Arm HF Runner, & Scoped 20-Seed Calibration (`Item 4`)

- **True `64`-Step (`step = 1`) Sequential Schedule, Separate Exogenous vs Endogenous Digests, & Conditioned Retention Labeling:** `compile_sequential_accumulated_schedule` executes **64 true single-fact updates (`t = 1..64`, `step_size = 1`)** across all 6 arms, snapshotting frozen deltas at $B \in \{1, 8, 32, 64\}$. Provenance is separated cleanly into `common_exogenous_inputs_sha256` (identical across all 6 arms: base weights, ordered exogenous facts, `P_enc`, initial `P_opt` anchors, `P_val`) and `per_arm_endogenous_trajectory_digests[arm_name]` (`step_t_pre_edit_weight_sha256`, `step_t_live_protected_keys_sha256`, `step_t_endogenous_target_shift_sha256`, `step_t_post_edit_top1_succeeded`, identical shifts at $t = 1$ and naturally diverging across arms for $t \ge 2$). Sequential evaluation explicitly separates **both** unconditional `prior_fact_accuracy` (`PriorAcc = mean(correct[:-1])` over all $B - 1$ prior targets; `null` at $B = 1$) **and** `conditioned_retention_rate` (`CondRet`, conditioned strictly on prior edits $t \in \{1, \dots, B - 1\}$ that succeeded immediately upon application at step $t$, reported alongside `conditioned_retention_denominator` / `CondN = n_prior_succeeded`, returning `None` / `null` whenever `n_prior_succeeded == 0`).
- **Zero-Clone Serial 6-Arm Production Runner & `Qwen2ForCausalLM` 6-Arm Smoke:** Full-model `copy.deepcopy` is banned on production/HF models (`0` full-model clones allocated). A single `nn.Module` instance snapshots `clean_slice_backup`, runs all 6 arms (`SpectralMRI-Routed`, `AlphaEdit-FixedSingleLayer`, `MEMIT-MultiLayerCovariance`, `ROME-SequentialRank1`, `DualGram-JointRidge`, `Naive-UnprojectedLeastSquares`) serially (`step = 1`) saving compact CPU `down_proj` delta dicts, restores `clean_slice_backup` bit-exactly between arms, and materializes each `(arm, B)` state in-place during freeze and `SealedEditingAuditEvaluator`.
- **Scoped 20-Seed Synthetic Calibration (`not_real_llm_claim = True`) & Transparent `B = 64` Trade-Off Disclosure:** Predictive OLS calibration is strictly scoped to `exercise_scope = "synthetic_controlled_crowding_exercise"` (`not_real_llm_claim = True`), reporting both preregistered `seed = 20261221` and the **20-seed (`seeds 0..19`) distribution** (`median`, `IQR`, `min`, `max` of held-out `R^2`, Pearson `r`, and Spearman `rho`), alongside all `24` `(arm, B)` rows (`408` JSON-bound cells across `17` columns) and explicit `B = 64` high-crowding KL vs weight-norm / `S_edit` trade-off disclosure below.

<!-- BEGIN_JSON_BOUND_V1_2_TABLES -->

## 5. Phase-2A `v1.2` JSON-Bound Empirical Falsifier Tables

### 5.1 True `64`-Step (`step = 1`) Sequential Accumulation (`24` Rows, `408` Cells)

| B | Arm | Regime | Layers | ES | PriorAcc | CondRet | CondN | PS | NS | S_edit | LocFP64 | LocDep | DownKL | MaxW2 | Res | Pareto |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | SpectralMRI-Routed | REGIME_1_SINGLE_LAYER_NULLSPACE | 1 | 1.000 | null | null | 0 | 1.000 | 1.000 | 1.000 | 8.11e-14 | 2.65e-06 | 0.0000 | 48.200 | 0.001 | FAIL |
| 1 | AlphaEdit-FixedSingleLayer | FIXED_CHALLENGER | 1 | 1.000 | null | null | 0 | 1.000 | 1.000 | 1.000 | 8.55e-15 | 2.01e-06 | 0.0000 | 119.465 | 0.005 | FAIL |
| 1 | MEMIT-MultiLayerCovariance | FIXED_CHALLENGER | 3 | 1.000 | null | null | 0 | 1.000 | 1.000 | 1.000 | 4.73e-03 | 4.73e-03 | 0.0000 | 13.229 | 0.375 | PASS |
| 1 | ROME-SequentialRank1 | FIXED_CHALLENGER | 1 | 1.000 | null | null | 0 | 1.000 | 1.000 | 1.000 | 4.29e+00 | 4.29e+00 | 0.0000 | 45.822 | 0.004 | FAIL |
| 1 | DualGram-JointRidge | FIXED_CHALLENGER | 1 | 1.000 | null | null | 0 | 1.000 | 1.000 | 1.000 | 1.75e+00 | 1.75e+00 | 0.0000 | 71.600 | 0.042 | FAIL |
| 1 | Naive-UnprojectedLeastSquares | FIXED_CHALLENGER | 1 | 1.000 | null | null | 0 | 1.000 | 0.969 | 0.989 | 1.73e+01 | 1.73e+01 | 0.0413 | 23.065 | 0.004 | FAIL |
| 8 | SpectralMRI-Routed | REGIME_1_SINGLE_LAYER_NULLSPACE | 2 | 1.000 | 1.000 | 1.000 | 7 | 1.000 | 1.000 | 1.000 | 4.68e-03 | 4.68e-03 | 0.0031 | 261.228 | 0.313 | FAIL |
| 8 | AlphaEdit-FixedSingleLayer | FIXED_CHALLENGER | 1 | 1.000 | 1.000 | 1.000 | 7 | 1.000 | 0.938 | 0.978 | 4.70e-14 | 1.24e-05 | 0.4663 | 5849.311 | 0.153 | FAIL |
| 8 | MEMIT-MultiLayerCovariance | FIXED_CHALLENGER | 3 | 1.000 | 1.000 | 1.000 | 7 | 0.875 | 1.000 | 0.955 | 3.08e-02 | 3.08e-02 | 0.0001 | 483.871 | 0.495 | PASS |
| 8 | ROME-SequentialRank1 | FIXED_CHALLENGER | 1 | 1.000 | 1.000 | 1.000 | 7 | 1.000 | 0.906 | 0.967 | 2.81e+01 | 2.81e+01 | 0.4894 | 2660.267 | 0.401 | FAIL |
| 8 | DualGram-JointRidge | FIXED_CHALLENGER | 1 | 1.000 | 1.000 | 1.000 | 7 | 1.000 | 0.969 | 0.989 | 9.06e+00 | 9.06e+00 | 0.3067 | 2383.820 | 0.196 | FAIL |
| 8 | Naive-UnprojectedLeastSquares | FIXED_CHALLENGER | 1 | 0.750 | 0.714 | 0.714 | 7 | 0.750 | 0.250 | 0.450 | 1.88e+02 | 1.88e+02 | 8.5554 | 1081.828 | 1.193 | FAIL |
| 32 | SpectralMRI-Routed | REGIME_2_MULTI_LAYER_NULLSPACE | 3 | 1.000 | 1.000 | 1.000 | 31 | 1.000 | 0.625 | 0.833 | 2.82e-02 | 2.82e-02 | 1.9393 | 3443.354 | 0.702 | FAIL |
| 32 | AlphaEdit-FixedSingleLayer | FIXED_CHALLENGER | 1 | 1.000 | 1.000 | 1.000 | 31 | 1.000 | 0.656 | 0.851 | 1.13e-13 | 3.41e-05 | 1.5060 | 98865.325 | 1.017 | FAIL |
| 32 | MEMIT-MultiLayerCovariance | FIXED_CHALLENGER | 3 | 0.938 | 0.935 | 1.000 | 29 | 0.875 | 0.938 | 0.916 | 9.60e-02 | 9.60e-02 | 0.1962 | 3602.607 | 0.674 | PASS |
| 32 | ROME-SequentialRank1 | FIXED_CHALLENGER | 1 | 1.000 | 1.000 | 1.000 | 31 | 1.000 | 0.469 | 0.726 | 8.36e+01 | 8.36e+01 | 3.6759 | 20136.664 | 1.133 | FAIL |
| 32 | DualGram-JointRidge | FIXED_CHALLENGER | 1 | 1.000 | 1.000 | 1.000 | 31 | 1.000 | 0.875 | 0.955 | 2.64e+01 | 2.64e+01 | 0.6836 | 17099.253 | 0.589 | PASS |
| 32 | Naive-UnprojectedLeastSquares | FIXED_CHALLENGER | 1 | 0.344 | 0.323 | 0.323 | 31 | 0.406 | 0.125 | 0.224 | 4.20e+02 | 4.20e+02 | 11.3035 | 5044.343 | 3.621 | FAIL |
| 64 | SpectralMRI-Routed | REGIME_2_MULTI_LAYER_NULLSPACE | 3 | 1.000 | 1.000 | 1.000 | 63 | 0.750 | 0.062 | 0.164 | 7.95e-02 | 7.95e-02 | 6.1774 | 28641.859 | 1.553 | FAIL |
| 64 | AlphaEdit-FixedSingleLayer | FIXED_CHALLENGER | 1 | 1.000 | 1.000 | 1.000 | 63 | 1.000 | 0.125 | 0.300 | 3.12e-13 | 8.90e-05 | 5.8446 | 1247354.068 | 2.037 | FAIL |
| 64 | MEMIT-MultiLayerCovariance | FIXED_CHALLENGER | 3 | 0.922 | 0.921 | 1.000 | 58 | 0.750 | 0.562 | 0.715 | 3.81e-01 | 3.81e-01 | 2.1243 | 20688.089 | 0.835 | FAIL |
| 64 | ROME-SequentialRank1 | FIXED_CHALLENGER | 1 | 0.906 | 0.905 | 0.905 | 63 | 0.750 | 0.125 | 0.287 | 1.67e+02 | 1.67e+02 | 7.4857 | 87937.991 | 1.899 | FAIL |
| 64 | DualGram-JointRidge | FIXED_CHALLENGER | 1 | 1.000 | 1.000 | 1.000 | 63 | 0.984 | 0.656 | 0.848 | 4.62e+01 | 4.62e+01 | 1.5906 | 47745.791 | 0.749 | PASS |
| 64 | Naive-UnprojectedLeastSquares | FIXED_CHALLENGER | 1 | 0.203 | 0.190 | 0.190 | 63 | 0.219 | 0.000 | 0.000 | 1.03e+03 | 1.03e+03 | 14.2252 | 24628.008 | 8.928 | FAIL |

- **High-Crowding (`B = 64`) Trade-Off & Conditioned Retention Disclosure (No Cherry-Picking):** Under true `step = 1` sequential accumulation (`64` single-fact steps; `PriorAcc` = unconditional `mean(correct[:-1])` over `B - 1` prior targets, `CondRet` = retention conditioned strictly on prior edits that succeeded at step `t` with denominator `CondN` = `n_prior_succeeded`, returning `null` when `n_prior_succeeded == 0`), `SpectralMRI-Routed` routes across `3` layers (`REGIME_2_MULTI_LAYER_NULLSPACE`), maintaining `ES = 1.000`, `PriorAcc = 1.000`, `CondRet = 1.000` (`CondN = 63`), `S_edit = 0.164`, and reducing `max_layer_weight_norm_sq` by **`43.55x`** relative to `AlphaEdit-FixedSingleLayer` (`28641.859` vs `1247354.068`). At extreme synthetic saturation (`B = 64`, where `79` protected keys crowd all `3` `144`-D SwiGLU layers), spreading updates across multiple intermediate layers incurs a downstream final-logit protected KL trade-off relative to single-layer `AlphaEdit-FixedSingleLayer` (`DownKL = 6.1774` vs `5.8446`, with `S_edit = 0.164` vs `0.300`) and relaxed-covariance `MEMIT-MultiLayerCovariance` (`DownKL = 2.1243`, `ES = 0.922`, `S_edit = 0.715`). Both `ES`-vs-`DownKL` Pareto membership (`pareto_optimal_es_vs_kl` = `['DualGram-JointRidge']`) and per-layer weight-norm amplification are reported side-by-side.
- **Production Serial 6-Arm Zero-Clone `Qwen2ForCausalLM` Smoke:** `full_model_clones_allocated = 0`, `all_6_arms_executed_serially = True`, `bit_exact_clean_restore_verified = True`, `authorized_sealed_looks = 1` across `B in [1, 4]` (`step = 1`).

### 5.2 Scoped Synthetic Controlled-Crowding Calibration (`exercise_scope = "synthetic_controlled_crowding_exercise"`, `not_real_llm_claim = True`)

| Metric | Preregistered (`seed = 20261221`) | 20-Seed Median (`0..19`) | 20-Seed IQR (`q75 - q25`) | 20-Seed Min | 20-Seed Max |
|---|---|---|---|---|---|
| Held-Out $R^2$ | 0.8413 | 0.7257 | 0.2517 | -0.1236 | 0.8902 |
| Held-Out Pearson $r$ | 0.9678 | 0.9185 | 0.0782 | 0.7498 | 0.9754 |
| Held-Out Spearman $\rho$ | 0.9559 | 0.9485 | 0.0243 | 0.9235 | 0.9735 |

<!-- END_JSON_BOUND_V1_2_TABLES -->
