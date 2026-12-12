# Prospective Preregistration & Phase-2A Falsifier Specification (`v1.1`): Flagship 2 — Large-Scale Local-Frame Editing via `M4` Spectral MRI & Implicit Multi-Layer Nullspace Routing

- **Flagship & Track:** **Flagship 2 (`Track 2`) · `v1.1` (`Astra Phase-2A Remediation: Target-Specific Joint Dual-Gram Feasibility, 4-Regime Policy vs Algebraic Abstention, Disjoint 4-Role Firewall, Live-Weight Consume-Once Sealed Bank, True Sequential Accumulation, & 0-Clone Serial HF Memory Audit` · `0` GPU Runs Dispatched · Phase-2B Stage-1 GPU Execution Strictly Gated Behind `--mode phase2b-stage1-gpu --confirm-astra-flagship2-gpu-approved`)**
- **Frozen Phase-2A Manifest (`v1.1`):** [flagship2_phase2a_manifest_v1_1.json](flagship2_phase2a_manifest_v1_1.json)
- **Phase-2A CPU Falsifier & Metadata Receipt (`v1.1`):** [flagship2_phase2a_falsifier_receipt_v1_1.json](flagship2_phase2a_falsifier_receipt_v1_1.json)
- **Preserved Historical `v1.0` Evidence (`100%` Byte-for-Byte Immutable):**
  - `v1.0` Manifest (`155fa3b7e3a871257a5814cb5b6583a506ddcb87d1f9e08134059d7ed3308998`): [flagship2_phase2a_manifest_v1.json](flagship2_phase2a_manifest_v1.json)
  - `v1.0` Falsifier Receipt (`dc3c5a9f86e200f085797f0ce6657e87f017790a9e957236b44130cca616a63c`): [flagship2_phase2a_falsifier_receipt_v1.json](flagship2_phase2a_falsifier_receipt_v1.json)
- **Implementation Modules:**
  - Core Library: `model_zoo/muat_lib/flagship2_spectral_mri_editing.py`
  - Unit Test Suite (`27` tests): `model_zoo/muat_lib/tests/test_flagship2_spectral_mri_editing.py`
  - Modal Off-Pi Driver: `milestones/scripts/modal_flagship2_spectral_mri_editing.py`
- **Billing, Compute, & Publication Guardrails:**
  - **Study Ledger Key:** `flagship2_editing_spectral_mri` (**`<= $0.15` incremental `v1.1` CPU preflight budget** inside the **`$0.55` cumulative Phase-2A CPU sub-cap** and **`$50.00` all-time project ceiling**; Carbon's main thread is sole writer of `milestones/shared_project_billing_registry.json`).
  - **Phase-2A CPU Preflight Budget:** `cpu=4.0`, `memory=8192` MiB, `timeout=360`s (`+30.0`s container overhead) at `$0.28/hr` = **`$0.030333 <= $0.15`** worst-case reservation, **`0` GPUs**, **`0` multi-GB checkpoint weight downloads**, **`0` Modal Volume mounts**, and **`0` pre-freeze `P_audit_sealed` touches**.
  - **AST-Verified Zero-Upload, Ruff, & GPU Firewall:** Static AST inspection bans all HuggingFace Hub mutation identifiers (`push_to_hub`, `upload_file`, `upload_folder`, `create_repo`, `create_commit`), verifies both default repo `ruff check` and `--select E,F,I,UP,B,SIM,RUF,FURB,PLR0402`, and verifies that `gpu=` execution is unreachable unless both `--mode phase2b-stage1-gpu` and `--confirm-astra-flagship2-gpu-approved` (`default = False`) are explicitly supplied after independent `gpt-6.3-astra` sign-off.

---

## 1. Core Scientific Problem, Exact Unclamped `M4` Spectral MRI Laws, & Masked Drift Taxonomy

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

### 1.2 Causal Attention Last-Token Masking & Three-Metric Protected Drift Taxonomy

- **Padding-Invariant Last-Token Extraction:** All activation, residual, and logit extractors resolve non-pad final positions using `attention_mask` (`last_idx = attention_mask.sum(dim=1) - 1` on prefix-contiguous/right-padded sequences and rightmost active non-pad index with cumulative non-pad `position_ids` on left-padded sequences, guaranteeing exact invariance across unpadded, right-padded, and left-padded batches).
- **Three Distinct Protected-Drift Metrics:**
  1. `local_layer_protected_key_drift_fp64`: $\max_\ell \|H_{\text{prot},\text{fp64}}(\ell) \Delta W_{\ell,\text{fp64}}^\top\|_F$ in solver `FP64` precision,
  2. `local_layer_protected_key_drift_deployed`: $\max_\ell \|\text{down\_proj}_{\text{edited},\ell}(H_{\text{prot}}(\ell)) - \text{down\_proj}_{\text{base},\ell}(H_{\text{prot}}(\ell))\|_F$ after casting model parameters and $\Delta W_\ell$ to deployed dtype (`BF16` or `FP32`),
  3. `downstream_final_logit_protected_kl_deployed` & `downstream_final_logit_max_abs_diff`: end-to-end full-model final non-pad token $\mathrm{KL}(p_{\text{base}} \,\|\, p_{\text{edited}})$ and $\max |z_{\text{edited}} - z_{\text{base}}|$ in deployed dtype, capturing prefix-token propagation through downstream causal self-attention layers. When `protect_all_nonpad_tokens=True`, all non-pad prefix and final token MLP keys of protected prompts are collected into $H_{\text{prot}}(\ell)$, bounding prefix-mediated downstream causal drift as well.

---

## 2. Matrix-Free Implicit Nullspace Solver & 4-Regime Target-Specific Dual-Gram Router

### 2.1 Matrix-Free Implicit Nullspace Projection (`ImplicitNullspaceBasis`)

Explicit nullspace projectors allocate a dense $d_{\text{ff}} \times d_{\text{ff}}$ `FP64` matrix (`18,944 x 18,944 x 8 = 2.674 GiB` per layer on `Qwen2.5-7B-Instruct`). `ImplicitNullspaceBasis` stores only $V_{\text{prot}} \in \mathbb{R}^{d_{\text{ff}} \times r_{\text{prot}}}$ (`37.0 MiB` at `r_prot = 256`, a **`74.0x` per-layer reduction**), applies $P_{\text{null}}(X) = X - (X V_{\text{prot}}) V_{\text{prot}}^\top$ in $O(B \cdot d_{\text{ff}} \cdot r_{\text{prot}})$, and solves $B \times B$ dual-Gram systems in `torch.float64` with `< 1e-12` parity against dense `M5`.

### 2.2 Target-Specific Joint Projected Range & 4-Regime Routing (`scope = "fixed_additive_linearized_nullspace_model"`)

Subspace-only $c_{\max}(\mathrm{span}(H_\ell), \mathrm{span}(P_\ell))$ can misclassify feasibility in both directions (e.g., $c_{\max} = 1$ when $Y$ still lies inside $\mathrm{range}(H_{\ell,\text{proj}})$, complementary multi-layer nullspaces where no single layer spans $Y$, finite ill-conditioned solutions, or $c_{\max} = 0$ when $Y \notin \mathrm{range}(H_\ell)$). For each candidate layer $\ell \in \mathcal{L}_{\text{cand}}$, define $H_{\ell,\text{proj}} = P_{\text{null},\ell}(H_\ell)$ and $B \times B$ projected Gram $G_\ell = H_{\ell,\text{proj}} H_{\ell,\text{proj}}^\top$, and define joint multi-layer projected design $K = [H_{\ell,\text{proj}}]_{\ell \in \mathcal{L}_{\text{cand}}}$ with exact $B \times B$ sum-of-Grams $G_{\text{joint}} = K K^\top = \sum_{\ell \in \mathcal{L}_{\text{cand}}} G_\ell$. Using consistent rank threshold $\tau_{\text{rank}} = \text{svd\_tol} \cdot \max(\sigma_{\max}, 1.0)$:

- Single-layer target range residual $r_{\text{range}}(\ell, Y) = \frac{\|Y - G_\ell G_\ell^\dagger Y\|_F}{\max(\|Y\|_F, 1.0)}$, minimum-norm squared update $\|\Delta W_{\ell,\min}(Y)\|_F^2 = \mathrm{tr}(Y^\top G_\ell^\dagger Y)$, and target-specific effective amplification $\kappa_{\text{eff}}(\ell, Y) = \frac{\|\Delta W_{\ell,\min}(Y)\|_F^2}{\|\Delta W_{\ell,\text{unproj},\min}(Y)\|_F^2}$.
- Joint range residual $r_{\text{joint}}(Y) = \frac{\|Y - G_{\text{joint}} G_{\text{joint}}^\dagger Y\|_F}{\max(\|Y\|_F, 1.0)}$ and joint minimum-norm $\sqrt{\mathrm{tr}(Y^\top G_{\text{joint}}^\dagger Y)}$.

`SpectralMRINullspaceRouter` classifies every edit under `scope = "fixed_additive_linearized_nullspace_model"` into 4 clean regimes:
1. **`REGIME_3A_HARD_IMPOSSIBILITY` (`[HARD-IMPOSSIBILITY]`):** Triggered **only** when $r_{\text{joint}}(Y) > \text{range\_tol}$ ($Y \notin \mathrm{range}(K)$ across the entire candidate window). Abstains fail-closed (`0` weight change) and logs `joint_range_residual`.
2. **`REGIME_3B_ILL_CONDITIONED_POLICY_ABSTENTION` (`[POLICY-ILL-CONDITIONED]`):** Triggered when $r_{\text{joint}}(Y) \le \text{range\_tol}$ (algebraically feasible) **and** configured `policy_max_min_norm` / `policy_max_amplification` ceiling is exceeded (abstaining with `[POLICY-ILL-CONDITIONED]` when `ill_conditioned_policy="abstain"`, or solving with bounded ridge when `ill_conditioned_policy="ridge_fallback"` — never mislabeling finite ill-conditioned solutions as `[HARD-IMPOSSIBILITY]`).
3. **`REGIME_1_SINGLE_LAYER_NULLSPACE`:** Selected when $\exists \ell \in \mathcal{L}_{\text{cand}}$ with $r_{\text{range}}(\ell, Y) \le \text{range\_tol}$ and $\kappa_{\text{eff}}(\ell, Y) \le \tau_{\text{crowd}}$ (within policy norm ceiling); selects $\ell^*$ minimizing target-specific $\|\Delta W_{\ell,\min}(Y)\|_F^2$.
4. **`REGIME_2_MULTI_LAYER_NULLSPACE`:** Selected when $r_{\text{joint}}(Y) \le \text{range\_tol}$ and no single layer meets Regime 1 (either due to single-layer crowding $\kappa_{\text{eff}} > \tau_{\text{crowd}}$ or complementary layer nullspaces). Selects range-covering high-conductance layers $\mathcal{L}_{\text{win}}$ with positive conductance weights $w_\ell > 0$ and solves the **joint weighted additive dual-Gram system**
   $$G_w = \sum_{\ell \in \mathcal{L}_{\text{win}}} w_\ell G_\ell, \qquad \alpha_w = (G_w + \lambda I_B)^{-1} Y, \qquad \Delta W_\ell = P_{\text{null},\ell}\bigl(w_\ell \alpha_w^\top H_{\ell,\text{proj}}\bigr),$$
   always logging both `unregularized_joint_range_residual` and `actual_realized_solution_residual`.

---

## 3. Strictly Disjoint 4-Role Firewall, Full-Payload Matched Access, & Consume-Once Live-Weight Sealed Bank

1. **Strict 4-Role Probe Disjointness (`P_enc / P_opt / P_val / P_audit_sealed`):**
   - **`P_enc` (Active Sensing-Only):** Consumed via `compute_p_enc_layer_sensing` to measure unsupervised per-layer RMS activation scale, effective rank, covariance conditioning, and relative ridge scale factors (with zero dummy throwaways).
   - **`P_opt` (Optimization-Only):** Target edits + `p_opt_protected_input_ids` used **exclusively** to construct $Q_{\text{prot}}$ and compile $\Delta W$. `P_val` paraphrases and `P_val` neighbors are **never** folded or concatenated into $H_{\text{prot}}$.
   - **`P_val` (Validation-Only):** Disjoint validation paraphrases and neighbors used **exclusively** via `score_compiled_model_on_p_val` for hyperparameter/threshold selection (`ridge` $\lambda$, $\tau_{\text{crowd}}$, window size $K$).
   - **`P_audit_sealed` (Consume-Once Confirmation Bank):** Locked inside `EditingSealedSplitAccessGuard`.
2. **Full-Payload `matched_access_verified` Cryptographic Binding:**
   - Canonical SHA-256 binds (a) complete ordered fact records (`fact_id, prompt_token_ids, attention_mask, last_token_idx, old_token_id, desired_target_token_id`), (b) exact IEEE-754 bytes + shape + dtype of $\Delta Y_{\text{opt}}$, (c) base model ID + 40-char revision SHA + pre-edit base parameter SHA-256, (d) exact `P_enc`, `P_opt`, and `P_val` digests (`0` overlap verified across all 4 splits), and (e) `torch.float64` solver precision, candidate layer pool, and protected key count. Any tamper raises `ValueError` in `verify_matched_access_fairness`.
3. **Live Realized-Weight Freeze & Consume-Once + Idempotent Retry `SealedEditingAuditEvaluator`:**
   - `build_pre_eval_freeze_payload` hashes the **actual live realized weights** (every layer's `down_proj` tensor + untouched trunk parameter digest) of every scheduled `(arm_name, B)` model state across **all 6 matched arms** (`SpectralMRI-Routed`, `AlphaEdit-FixedSingleLayer`, `MEMIT-MultiLayerCovariance`, `ROME-SequentialRank1`, `DualGram-JointRidge`, `Naive-UnprojectedLeastSquares`), all scheduled `B` values, all `fact_id`s, evaluator rollout settings, and `P_enc`/`P_opt`/`P_val`/`P_audit_sealed` SHA-256s.
   - Before touching `P_audit_sealed`, `SealedEditingAuditEvaluator` recomputes live weight digests from every passed-in realized model: any missing/extra arm or `B`, or any post-freeze zeroed/mutated `down_proj` or trunk tensor immediately raises `RuntimeError` with `authorized_sealed_looks == 0`.
   - The first valid admission evaluates all frozen `(arm_name, B)` states in one atomic pass (`authorized_sealed_looks = 1`) and caches an immutable deep copy; an identical retry whose live recomputed weights still match 100% returns the cached result without re-opening `P_audit_sealed` (`authorized_sealed_looks` stays `1`), while any non-matching or second consume raises `RuntimeError` (`authorized_sealed_looks` can never reach `2`).

---

## 4. Sequential Accumulation, 6-Arm Endpoints, Out-of-Sample MRI Calibration, & 0-Clone Serial HF Memory Audit

- **True Sequential Live-Weight Accumulation (`F8`, `sequential_accumulated`):** Steps edit-by-edit $t = 1 \dots B$ onto evolving live model weights $W^{(t-1)} \to W^{(t)}$ (re-extracting live post-edit activations at every step and snapshotting at $B \in \{1, 8, 32, 64\}$), exporting complete JSON & cell-verified Markdown rows for **all 6 matched arms** across `ES`, `prior_edit_retention`, `step1_edit_retention`, `PS`, `NS`, `S_edit`, `local_drift_fp64`, `local_drift_deployed`, `downstream_protected_kl`, `max_layer_weight_norm_sq`, `actual_solution_residual`, `n_layers_edited`, and the efficacy-vs-locality Pareto frontier.
- **Descriptive Curve Summary vs Held-Out Fact-Block Predictive MRI Calibration:** Labels 4-point $B$-curve statistics strictly as `descriptive_curve_summary` (with leave-one-$B$-out alongside in-sample), and runs a 32-cell (`8` disjoint fact blocks $\times$ `4` crowding strata: `16` fit cells vs `16` held-out test cells) predictive benchmark reporting true out-of-sample predictive $R^2$ and Spearman $\rho$.
- **Serial/Microbatched Real-HF `Qwen2ForCausalLM` Validator & 5-Component `1B–8B` Memory Table:** `audit_and_smoke_serial_microbatched_hf_editing` CPU-tests a compact `AutoModelForCausalLM.from_config(Qwen2Config(...))` model with a `deepcopy` prohibition trap (`0` full-model clones), bit-exact in-place `down_proj` delta restoration, microbatched (`b = 4`) left/right-padded last-token masked activation & KL collection, and exact 5-component `1B–8B` memory accounting (`base_bf16_weights_mib + all_candidate_v_prot_bases_mib + clean_slice_backup_mib + microbatch_activations_and_152k_fp32_logits_mib + dual_gram_fp64_workspace_mib`).
