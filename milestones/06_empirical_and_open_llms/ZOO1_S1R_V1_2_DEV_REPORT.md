# `M6-02B` (`S1-R v1.2`: `~34K`) Development Split (`train_cal` + `dev_val`, `150` Slots / `130` Unique `A6` Weights) Native Behavioral Weight-Editor Report

- **Development Split Disposition (`dev_val`, `6` Independent Cluster Blocks / `24` Source Episodes / `12` Same-Sign Pairs):** **`primary_passes_all_9_gates = False`** (`promoted_complete_arm = NONE_NEXT_RUNG_NOT_EARNED`, `resolution_claim = None`, `method_transfer_scope = NONE_NEXT_RUNG_NOT_EARNED`, `literal_c1e_additive_gap_passes_all_9_gates = False`)
- **Strict Stage Boundary:** **`dev/cal` ONLY (`0` `sealed_test` checkpoints generated, `0` `muat-zoo1-s-c1e-sealed` or `muat-zoo1-v4-evaluator-vault` mounts; sealed generation and one-look escrow evaluation remain strictly separate Astra-gated approvals).**
- **Cryptographic Provenance & Co-Signed Bindings:**
  - **`150`-Slot `train_cal` + `dev_val` Checkpoint Aggregate SHA-256 (`muat-zoo1-s-c1e-dev:/s1r_checkpoints/`):** **`98653f90ac07e59833503aa50b68114052f1b1fccebcfd35d4ff66cf67eabc86`** (`130` distinct `A6` weights, `20 / 20` byte-identical boundary source twin pairs)
  - **Preserved `30`-Slot Sub-Aggregates Verified On-Disk:** `v1.2` pilot `b8a775d56d1458936fd7cf0815b21d7724f21c476ba2671e73e4bda45ec00f95` ([zoo1_s1r_v1_2_sentinel_receipt.json](zoo1_s1r_v1_2_sentinel_receipt.json) `869ad95e9207b0c706b9faafa66c25b25da7116eac13bb59ebe5c156363f90a1`, companion `ab7c53de268d25636622b91388a819fe54adc8d7491f1c039d973e8b46d1a547`) and `v1.1` `blk00` `3a5184f24a7e04b9e84f2011fba91d4579e2226d4f607ac39a4aa2d6b0c2e9dc`
  - **Driver, Scorer, & Manifest Pins:** driver `56324c075fb9d3aa90320fc517f5478f84c00286855b70896735f528f6c307bf`, `v1.2` QC scorer `ba9612a4e5d10310bb2917d140485759108cb6d91d81084e424b4e1679c22a74`, `v1.2` manifest `2df9bf364059058616dae15b4460b1b09c8119bb884a6d189aa41d8915bad67e`, frozen `v1.1` transport module `c9529f3155484a9a157dd9980af8e41902d0c7021a83b1d48edf1cc4757dfe5e`
  - **Stage-0 Locator & Teacher Diagnostics (`dev_val`):** adapted multiplicative-gap inferred `D_joint` group cardinality `min=48, median=48.0, max=48` vs. literal `C1-E` additive-gap `min=96, median=96.0, max=96`; `signed_lambda_hat_vs_nominal_pearson_r = 0.999333` (`MAE vs teacher = 0.0277`).

---

## 1. Cohort `v1.2` Margin-Aware Teacher Qualification Summary (`10` Blocks = `150` Slots / `130` Unique `A6` Weights)

| Split :: Arch | Slots | Unique | X_qc Slots | X_qc Unique | D_eval Slots | D_eval Unique | Cell Gate (>=85%) |
|---|---|---|---|---|---|---|---|
| `dev_val::s1_gru_35k` | 45 | 39 | 45 | 39 | 45 | 39 | PASS |
| `dev_val::s1_tf_34k` | 45 | 39 | 44 | 38 | 44 | 38 | PASS |
| `train_cal::s1_gru_35k` | 30 | 26 | 30 | 26 | 30 | 26 | PASS |
| `train_cal::s1_tf_34k` | 30 | 26 | 30 | 26 | 30 | 26 | PASS |

---

## 2. Primary & Complete-Candidate `9`-Gate Evaluation Table (`dev_val`, `6` Independent Blocks)

| Candidate Arm | g1 | g2 | g3 | g4 | g5 | g6 | g7 | g8 | g9 | NI vs Arm6 UCB95 | All 9 Pass |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `exact_prob_pooled_blend_head_regime_e` | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | PASS | FAIL | 0.066273 | FAIL |
| `literal_c1e_additive_gap_pooled_blend_head_regime_e` | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | PASS | FAIL | 0.084828 | FAIL |
| `exact_prob_pooled_poly2_head_regime_e` | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | PASS | FAIL | 0.077601 | FAIL |
| `exact_prob_pooled_blend_multilayer_factorized_regime_e` | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | PASS | FAIL | 0.065777 | FAIL |
| `exact_prob_pooled_poly2_multilayer_factorized_regime_e` | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | PASS | FAIL | 0.077588 | FAIL |

---

## 3. All `20` Parity-Locked `S1-R` Arms on `dev_val` (JSON-Bound to `zoo1_s1r_v1_2_dev_results.json`)

| # | Arm | Access Class | Corner TV Mean | Corner TV UCB95 | Flip TV Mean | Flip TV UCB95 | Corner Prot UCB95 | Flip Prot UCB95 | CF Slope Mean | g9 Corner Mean | g9 Both Pass | Compile ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `exact_prob_pooled_blend_head_regime_e` | `axes_9x192_plus_exact_diag32` | 0.091074 | 0.133098 | 0.085830 | 0.130332 | 0.162973 | 0.164592 | 0.768444 | 0.416166 | FAIL | 27.721 |
| 2 | `literal_c1e_additive_gap_pooled_blend_head_regime_e` | `axes_9x192_plus_exact_diag32` | 0.117192 | 0.149113 | 0.106017 | 0.139057 | 0.216502 | 0.218147 | 0.958973 | 0.413885 | FAIL | 21.919 |
| 3 | `exact_prob_pooled_poly2_head_regime_e` | `axes_9x192_plus_exact_diag32` | 0.100047 | 0.145306 | 0.092426 | 0.140203 | 0.177705 | 0.182249 | 0.770553 | 0.408572 | FAIL | 21.702 |
| 4 | `exact_prob_pooled_blend_multilayer_factorized_regime_e` | `axes_9x192_plus_exact_diag32` | 0.090755 | 0.132628 | 0.085925 | 0.129423 | 0.161764 | 0.164153 | 0.768232 | 0.415161 | FAIL | 61.231 |
| 5 | `exact_prob_pooled_poly2_multilayer_factorized_regime_e` | `axes_9x192_plus_exact_diag32` | 0.099784 | 0.144818 | 0.092518 | 0.138462 | 0.177426 | 0.181693 | 0.770323 | 0.407980 | FAIL | 56.404 |
| 6 | `same_packet_poly2_merged_lora_r4` | `axes_9x192_plus_exact_diag32` | 0.064921 | 0.073495 | 0.088650 | 0.106872 | 0.109360 | 0.089058 | 0.705130 | 0.453395 | FAIL | 283.618 |
| 7 | `genuinely_sampled_32x16_512_pooled_blend_control` | `axes_9x192_plus_sampled_diag32_16draws` | 0.117058 | 0.149081 | 0.087012 | 0.132626 | 0.164539 | 0.165328 | 3.425496 | 0.416993 | FAIL | 21.272 |
| 8 | `sign_only_weighted_median_opt_control` | `axes_9x192_plus_exact_diag32` | 0.097088 | 0.139400 | 0.086529 | 0.131880 | 0.165162 | 0.164241 | 0.000000 | 0.416855 | FAIL | 22.014 |
| 9 | `sign_only_half_0p50_control` | `axes_9x192_plus_exact_diag32` | 0.116986 | 0.156589 | 0.087587 | 0.134245 | 0.162409 | 0.162893 | 0.000000 | 0.418536 | FAIL | 22.076 |
| 10 | `public_fit_and_dev_nearest_snap_control` | `axes_9x192_plus_exact_diag32` | 0.092760 | 0.134357 | 0.085994 | 0.129598 | 0.163704 | 0.164941 | 0.073958 | 0.416717 | FAIL | 22.247 |
| 11 | `disclosed_wing_midpoint_quantizer_control` | `axes_9x192_plus_exact_diag32` | 0.090887 | 0.133631 | 0.085618 | 0.129925 | 0.164347 | 0.164705 | 0.286006 | 0.416304 | FAIL | 22.402 |
| 12 | `unpooled_192_degree2_poly_regime_e` | `axes_9x192_plus_full_192_exact` | 0.186922 | 0.212275 | 0.139426 | 0.177974 | 0.239619 | 0.242759 | 1.026740 | 0.119940 | FAIL | 19.848 |
| 13 | `axes_only` | `axes_only_9x192` | 0.150489 | 0.168888 | 0.055365 | 0.079410 | 0.088236 | 0.095222 | 0.000000 | 0.576514 | PASS | 19.615 |
| 14 | `ask_subaction_swap_falsifier_control` | `axes_9x192_plus_exact_diag32` | 0.278388 | 0.329179 | 0.230460 | 0.363033 | 0.162983 | 0.343968 | 0.768795 | 0.416166 | FAIL | 22.083 |
| 15 | `complement_factual_perm_falsifier_control` | `axes_9x192_plus_exact_diag32` | 0.340237 | 0.429940 | 0.581645 | 0.779108 | 0.804818 | 0.652217 | 0.768382 | 0.416594 | FAIL | 22.162 |
| 16 | `unedited_source_identity_control` | `no_interior_calibration_packet` | 0.215613 | 0.339126 | 0.510886 | 0.608593 | 0.296001 | 0.000000 | 0.000000 | 1.000000 | PASS | 6.918 |
| 17 | `paired_64plus32_hybrid_replay_merged_lora_r8` | `no_interior_calibration_packet` | 0.104026 | 0.126822 | 0.165090 | 0.201120 | 0.145114 | 0.063385 | 0.895541 | 0.677225 | PASS | 296.863 |
| 18 | `paired_64plus32_source_replay_merged_lora_r8` | `no_interior_calibration_packet` | 0.092329 | 0.120049 | 0.165090 | 0.201577 | 0.303845 | 0.062290 | -0.411393 | 0.830705 | PASS | 282.145 |
| 19 | `paired_64plus32_class_only_merged_lora_r8` | `no_interior_calibration_packet` | 0.101596 | 0.116492 | 0.149231 | 0.178880 | 0.151115 | 0.106303 | -0.242295 | 0.191769 | FAIL | 291.926 |
| 20 | `paired_64plus32_class_only_adamw_full` | `no_interior_calibration_packet` | 0.109273 | 0.130937 | 0.181882 | 0.232806 | 0.210957 | 0.112121 | 0.157931 | 0.408568 | PASS | 238.708 |

---

## 4. Disjoint-Bank (`train_cal -> dev_val`) Coordinate Encoder & Shared-Block Hyperdecoder Paradigm Ablations

| Arch | Subject Params | Shared-Block r8 Params | Shared-Block MiB | Affine Seen MSE | DeepSets Unseen MSE | SetTF Unseen MSE | Shared-Block Dev TV |
|---|---|---|---|---|---|---|---|
| `s1_gru_35k` | 35608 | 201753 | 0.7696 | 0.000013 | 0.004448 | 0.003256 | 0.070397 |
| `s1_tf_34k` | 33976 | 233841 | 0.8920 | 0.000075 | 0.004876 | 0.004245 | 0.333722 |

---

## 5. Descriptive Interior `(u=0.50, v=0.50)` Within-Block `(high - low)` `D_joint` Ask-Mass Pairs (`10` Blocks)

| Split | Block ID | Arch | lam_low | lam_high | Target Delta pAsk | D_eval Delta pAsk | D_eval Sign OK | diag32 Delta pAsk | diag32 Sign OK |
|---|---|---|---|---|---|---|---|---|---|
| `dev_val` | `S1R_dev_val_s1_gru_35k_blk00` | `s1_gru_35k` | 0.737967 | 0.967068 | 0.014319 | 0.015789 | PASS | 0.012285 | PASS |
| `dev_val` | `S1R_dev_val_s1_gru_35k_blk01` | `s1_gru_35k` | -0.685914 | -0.735875 | -0.003122 | -0.005136 | PASS | -0.003872 | PASS |
| `dev_val` | `S1R_dev_val_s1_gru_35k_blk02` | `s1_gru_35k` | 0.964259 | 0.997301 | 0.002065 | 0.002236 | PASS | 0.004256 | PASS |
| `dev_val` | `S1R_dev_val_s1_tf_34k_blk00` | `s1_tf_34k` | 0.706890 | 0.933744 | 0.014178 | 0.011816 | PASS | 0.014131 | PASS |
| `dev_val` | `S1R_dev_val_s1_tf_34k_blk01` | `s1_tf_34k` | -0.713667 | -0.749661 | -0.002250 | -0.001444 | PASS | 0.000253 | FAIL |
| `dev_val` | `S1R_dev_val_s1_tf_34k_blk02` | `s1_tf_34k` | 0.938963 | 0.977410 | 0.002403 | 0.004011 | PASS | 0.000873 | PASS |
| `train_cal` | `S1R_train_cal_s1_gru_35k_blk00` | `s1_gru_35k` | 0.809539 | 0.845690 | 0.002260 | 0.003081 | PASS | 0.003793 | PASS |
| `train_cal` | `S1R_train_cal_s1_gru_35k_blk01` | `s1_gru_35k` | -0.833344 | -0.871816 | -0.002404 | -0.001834 | PASS | -0.000162 | PASS |
| `train_cal` | `S1R_train_cal_s1_tf_34k_blk00` | `s1_tf_34k` | 0.810987 | 0.871634 | 0.003790 | 0.007894 | PASS | 0.006946 | PASS |
| `train_cal` | `S1R_train_cal_s1_tf_34k_blk01` | `s1_tf_34k` | -0.813648 | -0.849764 | -0.002257 | -0.002437 | PASS | -0.001357 | PASS |

---

## 6. Parity-Verified Upstream vs. Realization Decomposition (`OBS-025`, Bound to `zoo1_s1r_v1_2_dev_parity_sidecar.json`) & Clean `dev/cal` Hold Disposition

- **Hash-Bound Reporting Parity Sidecar ([zoo1_s1r_v1_2_dev_parity_sidecar.json](zoo1_s1r_v1_2_dev_parity_sidecar.json), SHA-256 `7bec5a555fa3226da293e9ab82428c3599dd19d8c0bbe13d4ed29704c0c4d988`, Modal L4 `ap-h1osIYvGYA7s5LEOY9bwfx`):** Preserves all five first receipts byte-identical (`zoo1_s1r_v1_2_dev_results.json` `3e744945...`, `zoo1_s1r_v1_2_dev_cal_training_receipt.json` `d6fbf276...`, `zoo1_s1r_v1_2_dev_paradigm_ablations.json` `05782e0b...`, `zoo1_s1r_v1_2_sentinel_receipt.json` `869ad95e...`, `zoo1_s1r_v1_2_sentinel_companion.json` `ab7c53de...`) while aligning the scaling add-on to the frozen gate scorer's canonical coordinate-encoder `ridge = 0.5` on lex-sorted `axes_only_9x192` (`0.00000000` max pooled TV diff across Primary, `Arm 3`, and `Arm 6`; historical `ridge = 0.01` add-on differed per episode by up to `0.000880 / 0.000502` on Primary corner/flip TV and `0.001872 / 0.005311` on `Arm 6`), separating canonical hybrid `g3` protection (`prot_ref_c`: target on `D_pres_nonsib`, actual source on `D_sib`) from raw unshifted-source present diagnostics, equalizing save/reload checks to `1` per command on both sides (`26.48 ms` Primary vs. `278.34 ms` `Arm 6`, **`10.5117x`** ratio; historical `6.2006x` ran `2` vs. `1` reloads), and covering all **`12` distinct boundary source weights (`6` `s1_gru_35k` [median `2x`-clone fixed-`0.35` op-norm drift `0.170206`] + `6` `s1_tf_34k` [median `0.171123`], `<= 2.21e-13` under feature-proportional ridge and `<= 6.31e-13` under isometric `H / sqrt(2)`)**.

1. **Teacher Qualification & `D_joint` Interaction Sensing (`149/150` Slots, `r = 0.999333`, `48`-Row `D_joint` Surface TV `0.036387`):**
   - Across all `10` `train_cal` + `dev_val` blocks ([zoo1_s1r_v1_2_dev_cal_training_receipt.json](zoo1_s1r_v1_2_dev_cal_training_receipt.json), SHA-256 `d6fbf2767f033e431956c9e71c0e178fc93778fffcf8f4c8a7dcd94ee5635e41`, independently replayed in `ap-o2y73vdqIJ12WMuQpnimIu`), **`149 / 150` (`99.33%`) scheduled slots and `129 / 130` (`99.23%`) distinct `A6` weights passed `v1.2` margin-aware QC on BOTH `X_qc_540` and `D_eval_dev_384`** (sole miss: `S1R_dev_val_s1_tf_34k_blk00_ax04`, near-tie regret `0.010397` / `0.011819`), with **`10 / 10` (`100%`)** within-block `(high - low)` interior `D_joint` pairs agreeing in sign on `D_eval_dev_384` (`9 / 10` on `diag32`).
   - Stage-0 adapted multiplicative-gap locator inferred `D_joint` cardinality **`48` (`min=48, median=48.0, max=48`)** on every episode (vs. literal `C1-E` additive-gap `min=96, median=96.0, max=96`), recovered signed interaction strength at **`Pearson r = 0.999333` (`MAE vs teacher = 0.027700`)**, and achieved **`stage1_penc_surface_joint_tv = 0.036387` (`1s-UCB95 = 0.042199 <= 0.055`; `0.030242` GRU / `0.042531` TF)** on the **`48` `D_joint` rows** of `P_enc`.

2. **Joint Upstream Surface + Stage-2 Realization Decomposition (`OBS-025`, `[SCALE-REGIME-FAIL]` — Does Not Isolate Stage 2 Alone):**
   - Inspecting the full `192`-prompt `P_enc` generated corner surface alongside Stage-2 weight realization ([zoo1_s1r_v1_2_dev_parity_sidecar.json](zoo1_s1r_v1_2_dev_parity_sidecar.json)) establishes that **`OBS-025` combines BOTH upstream Stage-1 surface corruption on `D_sib` AND Stage-2 weight-realization error**:
     - **Upstream Stage-1 `D_sib` Surface Error Before Any Weight Solve:** On the `12` lineage-style sibling prompts (`D_sib`) of `P_enc`, Primary's generated corner target surface already differs from the actual unedited source by **`0.245510` mean TV before the head solve (`0.312832` `s1_gru_35k` / `0.178189` `s1_tf_34k`)**, whereas Stage-2 native-to-surface sibling TV is **`0.055154`** (`0.034184` GRU / `0.076124` TF). Across the `144` `D_joint | D_pres_nonsib | D_sib` rows of `P_enc`, surface-to-hybrid-reference TV is **`0.045050`** (`0.046685` GRU / `0.043415` TF), native-to-surface TV is **`0.054673`** (`0.022732` GRU / `0.086615` TF), and end-to-end native-to-hybrid-reference TV is **`0.071405`** (`0.050777` GRU / `0.092034` TF).
     - **Canonical `ridge = 0.5` Per-Architecture Gate-Scorer Outcomes (`12` Episodes / Arch on `D_eval_dev_384`; Note `TF blk01` Corner Shifts `v: 0 -> 1` while Other Blocks Shift `v` Across Scheduled Targets):**
       - **`exact_prob_pooled_blend_head_regime_e` (Primary):** `s1_gru_35k` / `s1_tf_34k` corner target TV **`0.050586` / `0.131562`** (pooled `0.091074`, `UCB95 = 0.133098`), flip target TV **`0.045959` / `0.125701`** (pooled `0.085830`, `UCB95 = 0.130332`), corner target KL **`0.013586` / `0.087529` nats**, flip target KL **`0.015247` / `0.090467` nats**, corner hybrid `g3` protected TV **`0.080385` / `0.149760`** (pooled `0.115072`, `UCB95 = 0.162973`; diagnostic raw unshifted-source present TV `0.280835` / `0.286477`), and flip `g4` protected TV **`0.062855` / `0.169279`** (pooled `0.116067`, `UCB95 = 0.164592`).
       - **`same_packet_poly2_merged_lora_r4` (`Arm 6`) vs. Identical-Surface Head-Only `exact_prob_pooled_poly2_head_regime_e` (`Arm 3`):** `Arm 6` yields `s1_gru_35k` / `s1_tf_34k` corner target TV **`0.054997` / `0.074844`** (pooled `0.064921`, `UCB95 = 0.073495`), flip target TV **`0.083253` / `0.094046`** (pooled `0.088650`, `UCB95 = 0.106872`), corner target KL **`0.020595` / `0.027408` nats**, flip target KL **`0.076198` / `0.046139` nats**, corner hybrid `g3` protected TV **`0.106116` / `0.074667`**, and flip `g4` protected TV **`0.057373` / `0.073313`**. On the **identical `poly2` target surface**, head-only `Arm 3` incurs **`0.105094` nats** `s1_tf_34k` corner target KL (`0.144921` TV) vs. `Arm 6`'s **`0.027408` nats** (`3.83x` same-surface KL reduction on `s1_tf_34k`), while both still miss `<= 0.055 / <= 0.040` and corner `g9` (`Arm 6` corner `g9` mean `0.453395`, `2s-LCB95 = 0.163588 <= 0.20`).
     - **Strict Scientific Scope:** All five complete candidates pass only **`g8` (`SUPERIOR` to both zero-coarse-error group-swap falsifiers by `+0.187314` and `+0.249163` on Primary)** (`1 / 9` gates; Primary corner `g9` `2s-LCB95 = 0.110611`, `T_star = null`). The `dev_val` evidence scopes `OBS-025` strictly to the **tested `S1-R` surface-constructor + unweighted `192`-row `ridge = 0.35` editor pipeline**: it neither isolates Stage 2 alone nor establishes a `44`-dimensional nullspace capacity limit (registered Wave-5 `#63` `AlphaEditNullspaceCapacityWallStmt` has linearly-independent-protected and arbitrary-target assumptions that were not tested on these `44` features).

3. **Budget & Sealed-Escrow Preservation (`DEV HOLD` Approved, `S2 NOT EARNED`, `0` Reserve Looks):**
   - Independently verified and approved in `DEV HOLD` (`S2 NOT EARNED`) at `d5c88444ab5feeed4755938ec0725d3621df7eaf` (`ap-o2y73vdqIJ12WMuQpnimIu`, `ap-HtO6YUIcw2bzIjBITNiXna`). **`sealed_test` checkpoint generation and one-look escrow evaluation are NOT executed**, preserving `100%` of `S1-R`'s disjoint `768`-family (`6,144`-row) withheld reserve (`8091dbe6...`) at `0` looks, with reconciled `S1-R` spend at **`$3.267173 / $4.75`** (including external review apps and read-only parity sidecar `ap-h1osIYvGYA7s5LEOY9bwfx`) and all-time project spend at **`$20.265663 / $50.00`** ([shared_project_billing_registry.json](../shared_project_billing_registry.json)).
