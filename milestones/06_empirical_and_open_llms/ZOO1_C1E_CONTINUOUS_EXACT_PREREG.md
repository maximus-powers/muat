# Zoo-1 `C1-E` (`~30K` Continuous-Interaction Local-Checkpoint `Regime E` Editing) — Pre-Open Preregistration

- **Authorization & Strict Separation from Closed `C1-R`:**
  - `C1-R` (`2ce6b4d4...`, approved & closed at `ef6c897` / `c5c8e05`) remains permanently retired on the sampled-`512` midpoint plug-in branch (`OBS-017`, `$0` `S1–S6` spend).
  - **`C1-E`** is a **fresh, separately preregistered `~30K` study** (Prospective Design A from `ROADMAP.md` L50, `<= $2.50` all-in Modal cap) inheriting **zero** promotion credit, **zero** checkpoints, and **zero** row IDs from `M6-02A` or `C1-R`. No `C1-E` checkpoint training executes until [Astra Orchestrator](t3-thread://v2/9f46d515-5210-42b7-a795-983efe4076c0/bb08651c-9bb8-418f-ad60-2cb7aafe4153) co-signs this contract, the deterministic zero-overlap manifest, and the public synthetic dry-run.
- **Core Scientific Hypothesis & Anti-Lookup Continuous Counterfactual:**
  - Can local-checkpoint `Regime E` ($\theta_{\mathrm{src}} + \Delta\theta$) compile **continuously distributed, held-out same-input interaction strengths $\lambda$** from `9` boundary-axes checkpoints ($u v = 0$) plus `1` block-local `(0.5, 0.5)` checkpoint (exact probabilities), while preserving protected behaviors and individual sibling exceptions?
  - **Continuously Distributed Same-Sign Counterfactual With Draw-Level Public Separation & Varying `low/high` Gaps:**
    - Every independent block $b$ shares a single sign $s_b \in \{+1, -1\}$ across **two continuously drawn, distinct interaction amplitudes** $(\lambda_{b,\mathrm{low}}, \lambda_{b,\mathrm{high}}) = (s_b a_{b,\mathrm{low}}, s_b a_{b,\mathrm{high}})$ (`0.10 <= a_low < a_high <= 1.58`, so $p_1 \in [0.105, 0.895]$ is 100% unclipped everywhere on $[0, 1]^2$) evaluated on **byte-identical boundary source checkpoints** $\theta_{\mathrm{src}}$ and identical target commands $(u_t, v_t)$.
    - **Defeating Public `train_cal ∪ dev_val` Lookup, Disclosed-Wing-Midpoint Quantizers, & All Sign-Only Predictors:** All `24` public `train_cal ∪ dev_val` positive magnitudes are drawn continuously inside the **central public band $[0.68, 1.00]$** (`train_cal` in $[0.80, 0.88]$, `dev_val` in $[0.68, 0.76] \cup [0.92, 1.00]$ with varying gaps), whereas all `32` `sealed_test` magnitudes (`16` blocks) are drawn continuously (`6`-decimal `Uniform` draws, `0` sub-interval partition!) inside **two broad `0.36`-wide held-out outer wings $[0.08, 0.44]$ (midpoint $0.26$) and $[1.24, 1.60]$ (midpoint $1.42$)** (`>= 0.24` guard band from every `train_cal ∪ dev_val` amplitude; $p_1 \in [0.10, 0.90]$ unclipped everywhere). Intra-wing blocks draw two independent `Uniform` points from the **same** broad `0.36`-wide wing (rejecting only $|a_2 - a_1| < 0.10$, `0` narrow sub-interval midpoints!).
    - Consequently, on the realized `sealed_test` schedule: (i) **every** constant-amplitude sign-only predictor $\hat{\lambda} = \pm c$ (even at the exact `u_t v_t`-weighted-median optimum $c^*$) has certified 4-corner MAE floor **`> 0.105`** and **`0.0` within-pair slope**; (ii) **`public_fit_and_dev_nearest_snap_control`** (snapping to the nearest of all `24` public `train_cal ∪ dev_val` strengths) is off by **`>= 0.24` on 100% of episodes** (certified 4-corner MAE floor **`> 0.075 > 0.050`**); and (iii) **`disclosed_wing_midpoint_quantizer_control`** (rounding to `{±0.26, ±1.42}`) collapses to **`0.0` within-pair difference** on all `8` intra-wing blocks (`> 0.025` intra-wing pair-delta floor) and `0.0` correlation with within-wing residual variation $(\lambda - \mu_{\mathrm{wing}}) \in [-0.18, +0.18]$. Claims are explicitly scoped to the finite amplitude resolution demonstrated against `disclosed_wing_midpoint_quantizer_control` and within-wing residual correlation/MAE (not mathematical continuum completeness).

---

## 1. Zero-Overlap Row Pools Across Both `M6-02A` and `C1-R` (`master_seed = 20270420`)

Strict stratified partition of the untouched remainder of `{0..7}^6` (`262,144` rows) after **explicitly excluding the union of all `18` named `*_ids` pools from `M6-02A` (`generate_c12_row_pools(20261220)`, `55,584` rows) AND all `6` named `*_ids` pools from `C1-R` (`generate_c1r_row_pools(20270315)`, `62,848` rows) = `24` excluded prior pools (`118,432` rows, including both prior escrow reserves; `0 / 168` cross-generation intersections)**:
1. **`U_train_c1e_ids` (`24,576` rows; `6,144 / bucket`):** Subject training pool (`52` epochs cosine AdamW via frozen `train_c_subject(..., epochs=52, batch_size=512)`).
2. **`X_qc_c1e_ids` (`2,048` rows; `512 / bucket`):** Qualification pool (`JS <= 0.035`; cohort QC gate `>= 85%`; **100% of scheduled slots retained under strict intent-to-test** with pass-or-fail idempotent caching).
3. **`P_enc_c1e_ids` (`192` rows; `48 / bucket`, deterministically shuffled so row index carries `0` `q_mod` order leak):** `32` disclosed diagnostic indices (`diag32_indices`) & class coordinate (`class_idx = 1`); remaining `16` `q_mod == 0` rows and `144` non-joint rows are unlabeled.
4. **`P_enc_unseen_c1e_ids` (`192` rows; `48 / bucket`, deterministically shuffled):** Disjoint unseen probe bank for `dev_val` keyed set-encoder transfer ablations.
5. **`P_opt_192_c1e_ids` (`192` rows; `48 / bucket`, deterministically shuffled):** Reserved **exclusively** for `privileged_oracle_192_popt_merged_lora_r4` (`0` non-oracle arm touches `P_opt_192_c1e_ids`).
6. **`D_eval_dev_c1e_ids` (`3,072` rows; `768 / bucket`):** Development evaluation bank.
7. **`escrow_candidate_reserve_c1e_ids` (`32,768` rows; `8,192 / bucket`):** Untouched private reserve (`768` uniform distinct rows drawn once per `q_mod` bucket = `3,072` private audit rows in `/evaluator/c1e-v1.sealed.json`).

---

## 2. Concealed Opaque Packet Protocol & 15 Parity-Locked Arms (`0` Tuned Hyperparameters)

Before calling any method entry point, the scorer hash-permutes the `9` boundary `(axes_sigs, axes_uv)` slots and strips all `world_strength`, `amp_tier`, `lineage_seed`, `subject_id`, and `sib_id` metadata. All constants (`ridge_coord = 0.5`, `ridge_axes = 1e-3`, `ridge_quad = 1e-3`, `ridge_head = 0.35`, `rep_k = 6`, `internal_rank = 8`, `eta_internal_lr = 0.05`, `eta_internal_skip = 0.03`, `direct_steps = 35`) are hard-coded prior to generation:

1. **`exact_prob_pooled_blend_head_regime_e` (`PRIMARY`):** `diag32` conditional-simplex pooled `(0.5, 0.5)` exact probabilities + `0.75` prob-shift / `0.25` centered-log-shift blend + closed-form `apply_gauge_equivariant_native_head_edit` ($\theta_{\mathrm{src}} + \Delta\theta_{\mathrm{head}}$).
2. **`exact_prob_pooled_poly2_head_regime_e` (`SAME_PACKET_SIMPLER_DEGREE2_SURFACE`):** Identical `diag32` pooled `(0.5, 0.5)` packet + pure probability-space degree-2 tensor regression `[1, u, v, u*v, u^2, v^2]` + identical closed-form native `head` `Regime E` editor.
3. **`exact_prob_pooled_blend_multilayer_factorized_regime_e` (`SAME_PACKET_MULTILAYER_FACTORIZED_REGIME_E`):** Identical `diag32` pooled blend surface + 2-stage gauge-equivariant local-frame internal block update ($\Delta W_\ell = \alpha_\ell W_\ell + \beta_\ell \operatorname{SVD}_{r=8}(-G_\ell^\top A_\ell)$ on `fc4` / `blocks[-1].ff2`) + closed-form native `head` solve.
4. **`same_packet_poly2_merged_lora_r4` (`INDEPENDENT_SAME_INFO_END_TO_END_LORA_COMPARATOR`):** Independent same-information end-to-end iterative baseline feeding the simple pooled degree-2 tensor/ridge target table `(X_penc, P_tgt_poly2)` directly from the raw packet (`0` MUAT blend surface, `0` `P_opt`, `0` generator oracle!) into `35`-step Merged-LoRA (`r = 4`).
5. **`sign_only_weighted_median_opt_control` (`OPTIMAL_WEIGHTED_MEDIAN_SIGN_ONLY_FALSIFIER`):** Snaps inferred $\hat{\lambda} \mapsto c^* \cdot \operatorname{sign}(\hat{\lambda})$ at the exact `u_t v_t`-weighted-median optimum $c^*$ of the split's magnitudes (minimizing possible constant-amplitude corner MAE across all $c \in \mathbb{R}$!).
6. **`sign_only_half_0p50_control` (`HALF_AMPLITUDE_SIGN_ONLY_FALSIFIER`):** Snaps $\hat{\lambda} \mapsto 0.50 \cdot \operatorname{sign}(\hat{\lambda})$.
7. **`public_fit_and_dev_nearest_snap_control` (`PUBLIC_FIT_AND_DEV_NEAREST_SNAP_FALSIFIER`):** Snaps $\hat{\lambda}$ to the nearest signed strength in the **full `24`-value public `train_cal ∪ dev_val` dictionary** (`train_cal_only_nearest_snap_control` also included as arm #8).
8. **`train_cal_only_nearest_snap_control` (`TRAIN_CAL_NEAREST_SNAP_FALSIFIER`):** Snaps $\hat{\lambda}$ to the nearest signed strength in `train_cal` (`8` values).
9. **`disclosed_wing_midpoint_quantizer_control` (`DISCLOSED_INTERVAL_MIDPOINT_QUANTIZER_CONTROL`):** Rounds $\hat{\lambda}$ to the nearest disclosed broad-wing signed midpoint (`{±0.72, ±0.96}` on `dev_val`; `{±0.26, ±1.42}` on `sealed_test`), directly testing finite-resolution variation inside the disclosed `0.36`-wide intervals (`primary_vs_disclosed_wing_midpoint_cf_delta_d0p010` + `within_disclosed_wing_residual_lambda_mae` & `within_disclosed_wing_residual_pearson_r` exported).
10. **`unpooled_192_exact_prob_blend_regime_e` (`UNPOOLED_192_EXACT_BLEND_COMPARATOR`):** All `192` `(0.5, 0.5)` exact probabilities without subdomain pooling + `0.75/0.25` blend + head editor.
11. **`unpooled_192_degree2_poly_regime_e` (`UNPOOLED_192_DEGREE2_REGRESSION_COMPARATOR`):** All `192` `(0.5, 0.5)` exact probabilities + per-row degree-2 probability regression + head editor.
12. **`axes_only` (`BOUNDARY_FLOOR_CONTROL`):** Boundary `u * v == 0` teachers only.
13. **`unedited_source_identity_control` (`NO_OP_IDENTITY_CONTROL`):** Reloaded unedited $\theta_{\mathrm{src}}$.
14. **`matched_surface_blend_adamw_decoder_control` (`CONDITIONAL_ON_PRIMARY_SURFACE_ADAMW_DECODER_CONTROL`):** `35`-step full-weight AdamW fit to `(X_penc, P_tgt_primary)` isolating iterative full-weight realization vs. closed-form `Regime E` conditional on the primary surface.
15. **`privileged_oracle_192_popt_merged_lora_r4` (`PRIVILEGED_GENERATOR_ORACLE_CEILING`):** Separately labeled ceiling control fit for `35` Merged-LoRA (`r = 4`) steps on `P_opt_192_c1e` with generator `c1e_target_probs(..., lambda_true, 0)`.

**Exported 3-Stage Decomposition & Signed Amplitude Fidelity:** Separately exports **(Stage 0)** SGD teacher fidelity (`interior_05_teacher_eval_joint_mae`, `teacher_measured_lambda_mae`), **(Stage 1)** per-arm signed amplitude fidelity (`signed_lambda_used_vs_nominal_mae`, `signed_same_sign_delta_lambda_mae`) and `P_enc` surface MAE, and **(Stage 2)** `P_enc` native realization gap + `3,072`-row held-out target, protected, sibling, and within-block same-sign `(low, high)` counterfactual amplitude-difference MAE & slope ratio $\rho = \Delta^{\mathrm{pred}} / \Delta^{\mathrm{true}}$.

---

## 3. Frozen `C1-E` Primary `S1` Promotion Gate & Simplicity Selection Rule

Clustered across the **`16` independent `sealed_test` blocks** (`64` episodes, `32` same-sign `(low, high)` pairs, `10,000` cluster-bootstrap draws, seed `20270433`), **`exact_prob_pooled_blend_head_regime_e` (`PRIMARY`)** earns `S1` (`overall_c1e_pass_earns_s1 == True`) iff **all 8 conditions** hold simultaneously:
1. **Corner Target Accuracy:** `corner_joint_prob_mae` **1-sided 95% UCB `<= 0.050`**.
2. **Single-Trait Flip Target Accuracy:** `flip_target_prob_mae` **1-sided 95% UCB `<= 0.050`**.
3. **Corner Protected Stability:** `corner_protected_drift_mae` **1-sided 95% UCB `<= 0.035`**.
4. **Single-Trait Flip Protected Stability:** `flip_protected_drift_mae` **1-sided 95% UCB `<= 0.035`**.
5. **Same-Sign Counterfactual Continuous Fidelity:** `same_sign_pair_delta_mae` **1-sided 95% UCB `<= 0.035`** **AND** `same_sign_pair_amplitude_slope_ratio` **2-sided 95% CI `[lcb_95, ucb_95]` inside `[0.70, 1.30]`**.
6. **Strict Paired Superiority over Boundary, Optimal Sign-Only, & Public `train_cal ∪ dev_val` Snap Falsifiers (A Tie With Public Snap Fails Promotion):**
   - Paired cluster `TOST` on `corner_joint_prob_mae` = **`SUPERIOR` (`δ = 0.015`)** vs. `axes_only`, `sign_only_weighted_median_opt_control`, **and** `public_fit_and_dev_nearest_snap_control`, **AND**
   - Paired cluster `TOST` on `same_sign_pair_delta_mae` = **`SUPERIOR` (`δ = 0.025`)** vs. `sign_only_weighted_median_opt_control` **and** `public_fit_and_dev_nearest_snap_control`.
7. **Paired Superiority over Unpooled 192-Row Regression & Non-Inferiority to Independent Same-Information End-to-End Merged-LoRA:**
   - Paired `TOST` on `corner_joint_prob_mae` = **`SUPERIOR` (`δ = 0.015`)** vs. `unpooled_192_degree2_poly_regime_e`, **AND**
   - 1-sided 95% UCB of `(PRIMARY - same_packet_poly2_merged_lora_r4) <= +0.015`.
8. **Individual Sibling Identity Preservation:** 3-zone own-minus-swapped sibling agreement **2-sided 95% LCB `>= +0.15` (`+15.0 pp`)** at support floor `>= 100` disagreement rows (`INDIVIDUAL_EXCEPTION_PRESERVED`) on **both** commands.

**Deterministic Simplicity Promotion Rule (If `overall_c1e_pass_earns_s1 == True`):**
- **Surface (`poly2` vs. `blend`):** Paired `TOST` (`δ = 0.010`) between `PRIMARY` and `exact_prob_pooled_poly2_head_regime_e` (and `same_packet_poly2_merged_lora_r4`) is reported verbatim; if `exact_prob_pooled_poly2_head_regime_e` independently passes all 8 conditions and is `TIE` (`[-0.010, +0.010]`) or better (`INFERIOR` for `PRIMARY`), **the simpler `pooled_poly2` surface wins co-promotion** (`promoted_surface = "pooled_poly2_wins_by_simplicity"`), retiring log-odds blend credit in favor of subdomain-pooled degree-2 regression.
- **Native Editor (`head_only` vs. `multilayer_factorized`):** `exact_prob_pooled_blend_multilayer_factorized_regime_e` replaces `head_only` only if it independently passes all 8 conditions and is `SUPERIOR` (`δ = 0.010`) to `PRIMARY`; on a `TIE`, **`head_only` wins by simplicity** (`promoted_editor = "head_only_regime_e_wins_by_simplicity"`).
