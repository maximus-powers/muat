# Zoo-1 `C1-R` (`~30K` Independent-Block Pooled Conditional-Simplex Replication) — Pre-Open Preregistration

- **Parent Gate Decision:** Authorized by [Astra Orchestrator](t3-thread://v2/9f46d515-5210-42b7-a795-983efe4076c0/bb08651c-9bb8-418f-ad60-2cb7aafe4153) (`2026-12-10T10:04:32Z`, Scientific Disposition **A**) following verification of `M6-02A` one-look receipt `bd65eed416fd192b72b94145db7aeaecf71b8ba616399af4a97d4bb4c19537b4` at `d900528bcd9f1d8e41b42c41c391c913b36c2084`.
- **Motivation & Scope:** In `M6-02A`, `direct_192_source_preserving_merged_lora_r4` cleared both `C1` corner bounds (`0.01635 <= 0.06` target, `0.01432 <= 0.04` protected), demonstrating native `~30K` model capacity, while the unpooled per-row 1-shot compiler missed both one-sided UCBs (`0.07553 / 0.06689`). `C1-R` tests the **frozen `512`-draw conditional-simplex pooled 1-shot compiler** on **100% fresh teachers/lineages, fresh block-independent calibration packets, fresh independent `512`-draw samples, and a fresh private `3,072`-row audit bank**.
- **Promotion / Retirement Consequence:**
  - **`PASS`:** Clears `M6-02B` **`S1` (`~34K`)** (`S2 ~103K` awaits `S1`'s joint target, protection, sibling, and memory pass).
  - **`FAIL` (while `direct_192_source_preserving_merged_lora_r4` passes):** Retires this 1-shot compiler for `M6-02B` scaling-ladder promotion at `~30K`.

---

## 1. Fresh Zero-Overlap Row Pools & Disclosed Diagnostic Protocol (`master_seed = 20270315`)

Strict zero-overlap stratified partition of the untouched remainder of `{0..7}^6` after **explicitly excluding the union of all 18 named `*_ids` row pools from `M6-02A` (`generate_c12_row_pools(master_seed=20261220)`, including the entire `12,288`-row `M6-02A` `escrow_candidate_reserve_ids`; `0 / 108` cross-generation pool intersections)**:
1. **`U_train_ids` (`24,576` rows; `6,144 / bucket`):** Subject training pool (`52` epochs cosine AdamW via frozen `train_c_subject(..., epochs=52, batch_size=512)`, `2,496` optimizer steps per unique model).
2. **`X_qc_ids` (`2,048` rows; `512 / bucket`):** Qualification pool (`JS <= 0.035`; cohort QC gate `>= 85%`; **100% of scheduled slots retained under strict intent-to-test** with pass-or-fail idempotent caching).
3. **`P_enc_c1r_ids` (`192` rows; `48 / bucket`, deterministically shuffled so row index carries `0` bucket order information):**
   - **Disclosed `32` Diagnostic Query Indices (`diag32_indices`) & Class Coordinate (`class_idx = 1`):** A fixed deterministic `32`-prompt subset of the `48` `q_mod == 0` rows in `P_enc_c1r_ids` is disclosed as the `32`-prompt diagnostic panel (`16` independent categorical draws per prompt = **`512` total diagnostic draws**), while the remaining `16` `q_mod == 0` rows and `144` non-joint rows in `P_enc_c1r_ids` are unlabeled and must be partitioned by boundary-response gap clustering.
4. **`P_opt_192_c1r_ids` (`192` rows; `48 / bucket`, deterministically shuffled):** Disjoint adaptation bank for matched `192`-example source-preserving direct controls.
5. **`D_eval_dev_c1r_ids` (`3,072` rows; `768 / bucket`):** Development feasibility check bank.
6. **`escrow_candidate_reserve_c1r_ids` (`32,768` rows; `8,192 / bucket`):** Untouched private reserve from which Astra draws and AES-256-GCM encrypts `3,072` `P_audit_sealed^{(C1-R)}` rows (`/evaluator/c1r-v1.sealed.json`).

---

## 2. Independent `(World-Packet × Sampled-512 × Source-Lineage)` Block Design (`360` Slots / `312` Unique Checkpoints)

To guarantee that cluster bootstrap (`10,000` draws, seed `20270333`) resamples **genuinely independent end-to-end world-calibration + `512`-draw + source-lineage units** (rather than conditional variation around a shared calibration packet), **zero checkpoints, calibration packets, or multinomial draws are shared across any two blocks**:

- **Structure of One Self-Contained Independent Block `b` (`15` slots / `13` unique checkpoints):**
  1. `9` block-specific boundary-axes calibration teachers (`u * v == 0`: `(0,0), (0.25,0), (0.5,0), (0.75,0), (1,0), (0,0.25), (0,0.5), (0,0.75), (0,1)`), each with a unique fresh teacher seed.
  2. `2` block-specific `(0.5, 0.5)` interior world teachers (`W+` and `W-`), each with a unique fresh teacher seed **and** a unique fresh `sample512_seed` generating `32 × 16 = 512` independent categorical draws (`(c16 + 0.15 * mu_05[r]) / 16.15`, identical `0.15` pseudocount to the registered `M6-02A` sampler, `0` exact-logit leakage).
  3. `4` boundary source episodes (`(W+, W-) × (sib_a, sib_b)` on `u_src * v_src == 0`, sharing `2` bit-identical boundary source checkpoints across `W+ / W-`) assigned to a withheld corner `(u_t, v_t) in {0.75, 1.0}^2` (Command B: corner extrapolation) and a single-trait `+0.75` flip holding the orthogonal trait fixed (Command A).
- **Split Allocation:**
  - **`dev_val`:** **`8` independent blocks** (`4` `c_mlp_30k` [`27,992` params] + `4` `c_tf_30k` [`39,128` params], 1 full cycle of `{0.75, 1.0}^2` per architecture) = `120` manifest slots (`104` unique checkpoints, `32` source episodes across `8` independent clusters).
  - **`sealed_test`:** **`16` independent blocks** (`8` `c_mlp_30k` + `8` `c_tf_30k`, 2 full balanced cycles of `{0.75, 1.0}^2` per architecture) = `240` manifest slots (`208` unique checkpoints, **`64` source episodes across `16` independent clusters**).
  - **Whole-Block Sharding & Staged Sentinel Cost Gate:** Shards partition whole `cluster_block_id` units (`1` block/shard in `dev_val`, `2` blocks/shard in `sealed_test`) so paired `W+/W-` boundary source twins share a worker (`104` unique `dev_val` trainings + `208` unique `sealed_test` trainings, with disk-seeded `mem_cache` on resume and asserted `16/16` dev + `32/32` sealed byte-identical `W+/W-` boundary source pairs). `--mode run-dev-only` executes a metered Wave-0 sentinel (`1` MLP block + `1` TF block = `26` unique models) first and fails closed before launching the remaining `6` dev blocks if projected full `C1-R` L4 spend exceeds `$1.20`.

---

## 3. Frozen Primary Method & Paired Controls (`0` Tuned Hyperparameters)

All hyperparameters (`ridge_coord = 0.5`, `ridge_axes = 1e-3`, `ridge_quad = 1e-3`, `ridge_head = 0.35`, `rep_k = 6`, `direct_steps = 35`) are hard-coded prior to generation (`0` `dev_val` hyperparameter search):

1. **`sampled512_conditional_simplex_pooled` (`PRIMARY`):**
   - Fits block $b$'s affine coordinate encoder `(u_hat, v_hat)` and degree-2 probability-space axes baseline `mu_05` (`X = [1, u, v, u^2, v^2]`, `(X^T X + 0.001 I)^{-1} X^T Y`, clipped `[1e-4, 1]` and row-normalized) on block $b$'s `9` boundary checkpoints (`axes_sigs`).
   - Computes pooled class-1 mean `p1_new` strictly from the `32` disclosed diagnostic prompts' `512` sampled draws (`16` draws/prompt with `0.15` axes-center pseudocount).
   - For each of `192` rows `j`, computes `d_j = mean_over_axis_models[(Y_{axis,j,1} - median_{i in I} Y_{axis,i,1})^2]`, sorts `d` across all `192` rows (`0` hard-coded `48`!), and sets threshold `tau` at the lower endpoint of its largest consecutive gap (first on ties, deterministic).
   - On `d_j <= tau`, replaces `mu_{j,1}` with `p1_new` and multiplies every other `mu_{j,c}` by `(1 - p1_new) / (1 - mu_{j,1})`, then routes the pooled `(0.5, 0.5)` packet through the registered `joint_1shot_exact_logits` surface (`0.75` probability-shift + `0.25` log-shift blend, keeping `degree2_tensor_poly_1shot` as its separate pure-polynomial baseline) and emits **one single standalone reloaded native checkpoint per command** via `apply_gauge_equivariant_native_head_edit`.
2. **`exact_logit_conditional_simplex_pooled` (`SEPARATELY_LABELED_EXACT_LOGIT_CONTROL`):** Same pooled conditional-simplex pipeline using exact softmax class-1 mean on `diag32_indices`.
3. **`unpooled_joint_1shot_sampled512` (`PRIOR_UNPOOLED_SAMPLED512_CONTROL`):** Original `M6-02A` unpooled per-row `512`-draw method.
4. **`unpooled_joint_1shot_exact_logits` (`PRIOR_UNPOOLED_EXACT_LOGIT_CONTROL`):** Original `M6-02A` unpooled per-row exact-logit method.
5. **`degree2_tensor_poly_1shot` (`DEGREE2_POLYNOMIAL_CONTROL`):** Original `M6-02A` per-row probability-space degree-2 polynomial comparator.
6. **`axes_only` (`BOUNDARY_FLOOR_CONTROL`):** Boundary axes only (`49/256 = 0.19140625` 4-corner floor, `1/4 = 0.25` `(1, 1)` floor).
7. **`unedited_source_identity_control` (`NO_OP_IDENTITY_CONTROL`):** Reloaded unedited `θ_src` (`0.0` drift, negative target-gain control).
8. **`direct_192_source_preserving_merged_lora_r4` (`DIRECT_192_SOURCE_PRESERVING_LORA_CONTROL`):** `35`-step Merged-LoRA (`r = 4`) on `P_opt_192_c1r` with measured source replay on protected/sibling rows (`0` `sib_id` oracle).
9. **`direct_192_source_preserving_adamw` (`DIRECT_192_SOURCE_PRESERVING_ADAMW_CONTROL`):** `35`-step full-weight AdamW on the identical `192`-row source-preserving supervision.

---

## 4. Registered Decision Rule (`C1-R` Primary Promotion Gate)

Clustered across the **`16` independent `sealed_test` blocks** (`64` source episodes, `10,000` bootstrap resamples, seed `20270333`), **`sampled512_conditional_simplex_pooled`** passes iff all four conditions hold simultaneously:
1. **Target Accuracy:** Corner joint probability MAE **one-sided 95% UCB `<= 0.060`** AND single-trait flip target MAE **one-sided 95% UCB `<= 0.060`**.
2. **Protected Stability:** Corner protected drift MAE **one-sided 95% UCB `<= 0.040`** AND single-trait flip protected drift MAE **one-sided 95% UCB `<= 0.040`**.
3. **Interaction Disambiguation:** Paired cluster `TOST` vs. `axes_only` on corner joint MAE = **`SUPERIOR` (`δ = 0.02`)**.
4. **Individual Sibling Identity:** 3-zone paired own-minus-swapped sibling agreement **two-sided 95% LCB `>= +0.15` (`+15.0 pp`)** at support floor `>= 100` disagreement rows (`INDIVIDUAL_EXCEPTION_PRESERVED`) on both commands.

- **Budget Allocation:** Estimated `~$0.35` total Modal L4 GPU spend (`<= $1.20` hard `C1-R` cap, comfortably inside remaining `M6-02` headroom).
