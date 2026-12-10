# Controlled Prior-Art Comparability (`Prior-Inc-1..4`) & `S1-R` `OBS-025` Factorial Diagnosis Report

- **JSON Source of Truth:** [prior_inc_1_to_4_comparability_results.json](prior_inc_1_to_4_comparability_results.json) · **JSON Receipt SHA-256:** `60ffd92dd1594ddc7463953004e9b35f6552a0d487401150ce02b2dab656a4cf`
- **Read-Only Cohort Digest Verified:** `98653f90ac07e59833503aa50b68114052f1b1fccebcfd35d4ff66cf67eabc86` (`150` public slots, `130` distinct `A6` weights, `20` byte-identical boundary source twin pairs)
- **Strict Air-Gap & Volume Isolation:** `dev_volume_mounted_read_only = True`, `sealed_or_vault_volumes_mounted = 0`, `sealed_reserve_looks = 0`
- **Modal L4 Suite Timings:** `total = 225.668s` (`Prior-Inc-1 = 76.149s`, `Prior-Inc-2 = 3.683s`, `Prior-Inc-3 = 127.567s`, `Prior-Inc-4 = 14.142s`)
- **Blind Packet-Only `D_sib` Detector (`pre_penc[:, 6] + pre_penc[:, 7] > 0.50`):** `train_cal` precision `1.0` / recall `1.0` (`TP=192, FP=0, FN=0`); `dev_val` precision `1.0` / recall `1.0` (`TP=288, FP=0, FN=0`)

---

## 1. `Prior-Inc-1` (`M2`): Theta/SANE Weight Chunking Layouts & Empirical `H`-Norm vs. Raw Frobenius MSE

### 1A. Rank-8 Token Bottleneck Across `130` Distinct `S1-R v1.2` Checkpoints (`c in {16, 32, 64}` x 4 Layouts)

| Arch | Chunk c | Layout | Tokens/Ckpt | Fill Ratio | Raw Frob MSE | Full H-Norm MSE | Cross-Chunk Cov | Eval KL (nats) | Eval TV |
|---|---|---|---|---|---|---|---|---|---|
| `s1_gru_35k` | 16 | `row` | 2384.0 | 0.8926 | 0.015023 | 337.900444 | 91.006490 | 1.579823 | 0.549005 |
| `s1_gru_35k` | 16 | `col` | 2256.0 | 0.9433 | 0.016796 | 759.983468 | 342.834731 | 1.599393 | 0.606303 |
| `s1_gru_35k` | 16 | `block_2d` | 2128.0 | 1.0000 | 0.018444 | 667.712075 | 261.301475 | 1.594763 | 0.606474 |
| `s1_gru_35k` | 16 | `balanced_svd` | 2800.0 | 0.9943 | 0.027986 | 1172.514909 | 509.401038 | 1.273660 | 0.609700 |
| `s1_gru_35k` | 32 | `row` | 1192.0 | 0.8926 | 0.021941 | 501.898045 | 80.732395 | 1.573823 | 0.594195 |
| `s1_gru_35k` | 32 | `col` | 1256.0 | 0.8471 | 0.024896 | 1100.011913 | 297.643654 | 1.298880 | 0.597755 |
| `s1_gru_35k` | 32 | `block_2d` | 1064.0 | 1.0000 | 0.027885 | 1089.863874 | 278.971650 | 1.310542 | 0.613208 |
| `s1_gru_35k` | 32 | `balanced_svd` | 1416.0 | 0.9831 | 0.036239 | 1626.340998 | 451.830732 | 1.081423 | 0.606937 |
| `s1_gru_35k` | 64 | `row` | 680.0 | 0.7824 | 0.023121 | 489.671616 | 0.000000 | 1.643287 | 0.603034 |
| `s1_gru_35k` | 64 | `col` | 656.0 | 0.8110 | 0.027597 | 1142.683478 | 0.000000 | 1.094050 | 0.598257 |
| `s1_gru_35k` | 64 | `block_2d` | 532.0 | 1.0000 | 0.032658 | 1410.109623 | 0.000000 | 1.163426 | 0.610722 |
| `s1_gru_35k` | 64 | `balanced_svd` | 808.0 | 0.8614 | 0.038219 | 1773.398325 | 0.000000 | 1.123796 | 0.609195 |
| `s1_tf_34k` | 16 | `row` | 2136.0 | 0.9167 | 0.009598 | 828.895598 | 234.060494 | 1.447603 | 0.577608 |
| `s1_tf_34k` | 16 | `col` | 2156.0 | 0.9082 | 0.010186 | 1426.583049 | 560.938565 | 1.410122 | 0.580229 |
| `s1_tf_34k` | 16 | `block_2d` | 1958.0 | 1.0000 | 0.011694 | 1379.430398 | 474.432607 | 1.244777 | 0.577261 |
| `s1_tf_34k` | 16 | `balanced_svd` | 3112.0 | 0.9415 | 0.017844 | 2619.560461 | 1058.297911 | 1.170291 | 0.589894 |
| `s1_tf_34k` | 32 | `row` | 1336.0 | 0.7328 | 0.013578 | 1314.088794 | 302.371742 | 1.296232 | 0.593259 |
| `s1_tf_34k` | 32 | `col` | 1276.0 | 0.7672 | 0.014963 | 1902.270067 | 459.412768 | 1.218375 | 0.598266 |
| `s1_tf_34k` | 32 | `block_2d` | 1046.0 | 0.9359 | 0.017375 | 2321.466055 | 599.107941 | 1.091785 | 0.587591 |
| `s1_tf_34k` | 32 | `balanced_svd` | 1688.0 | 0.8679 | 0.022980 | 3788.426888 | 1074.415343 | 1.077011 | 0.593838 |
| `s1_tf_34k` | 64 | `row` | 712.0 | 0.6875 | 0.015119 | 1364.186584 | 145.727686 | 1.291716 | 0.597380 |
| `s1_tf_34k` | 64 | `col` | 748.0 | 0.6544 | 0.016712 | 1842.860680 | 71.266151 | 1.081324 | 0.597903 |
| `s1_tf_34k` | 64 | `block_2d` | 546.0 | 0.8965 | 0.020409 | 2970.909196 | 244.743772 | 1.066372 | 0.593629 |
| `s1_tf_34k` | 64 | `balanced_svd` | 976.0 | 0.7505 | 0.024025 | 3747.824898 | 275.380140 | 1.059158 | 0.597996 |

### 1B. Downstream Functional Policy KL Tracking Strength (`H`-Norm vs. Unweighted Frobenius Weight MSE)

| Scope | N Recons | H-Norm Linear R2 | Frob Linear R2 | H-Norm Log10 R2 | Frob Log10 R2 | H-Norm Spearman | Frob Spearman |
|---|---|---|---|---|---|---|---|
| `pooled_all_distinct` | 1560 | 0.163430 | 0.047720 | 0.263520 | 0.047713 | -0.526086 | -0.201939 |
| `s1_gru_35k` | 780 | 0.303555 | 0.270933 | 0.342379 | 0.297140 | -0.621778 | -0.577220 |
| `s1_tf_34k` | 780 | 0.068292 | 0.148223 | 0.087735 | 0.175683 | -0.318025 | -0.425620 |

### 1C. `H`-Norm-Whitened vs. Raw Frobenius `row` Token Subspace at Matched Token Budget

| Arch | Chunk c | Frob Raw MSE | H-Whitened Raw MSE | Frob Eval KL | H-Whitened Eval KL | KL Gain Ratio |
|---|---|---|---|---|---|---|
| `s1_gru_35k` | 16 | 0.015023 | 54.768833 | 1.579823 | 12.096895 | 0.1306x |
| `s1_gru_35k` | 32 | 0.021941 | 41.187851 | 1.573823 | 11.502233 | 0.1368x |
| `s1_gru_35k` | 64 | 0.023121 | 18.073178 | 1.643287 | 8.827050 | 0.1862x |
| `s1_tf_34k` | 16 | 0.009598 | 55.305607 | 1.447603 | 5.816047 | 0.2489x |
| `s1_tf_34k` | 32 | 0.013578 | 50.727871 | 1.296232 | 7.816425 | 0.1658x |
| `s1_tf_34k` | 64 | 0.015119 | 35.424251 | 1.291716 | 9.763527 | 0.1323x |

---

## 2. `Prior-Inc-2` (`M1` + `M3` + `M7`): ProbeX / MVProbe / DSProbe / Keyed Set Charts & `k`-Anchor Procrustes Bridge

### 2A. `(u, v)` Behavioral Coordinate Transfer (`train_cal` `52` Distinct -> `dev_val` `78` Distinct & Cross-Architecture)

| Transfer Regime | Predictor | Train N | Eval N | (u, v) MSE | (u, v) MAE | (u, v) R2 |
|---|---|---|---|---|---|---|
| `same_arch::s1_gru_35k` | `probex_single_view_penc_prob_ridge` | 26 | 39 | 0.000013 | 0.002365 | 0.999895 |
| `same_arch::s1_gru_35k` | `mvprobe_multiview_norm_logits_probs_ridge` | 26 | 39 | 0.004215 | 0.048913 | 0.965547 |
| `same_arch::s1_gru_35k` | `dsprobe_reference_delta_prob_ridge` | 26 | 39 | 0.000013 | 0.002378 | 0.999892 |
| `same_arch::s1_gru_35k` | `m3_keyed_set_whitened_pca_chart` | 26 | 39 | 0.000022 | 0.003133 | 0.999819 |
| `same_arch::s1_gru_35k` | `probex_weight_only_unaligned_head_control` | 26 | 39 | 0.181982 | 0.357270 | -0.450699 |
| `same_arch::s1_tf_34k` | `probex_single_view_penc_prob_ridge` | 26 | 39 | 0.000029 | 0.003283 | 0.999768 |
| `same_arch::s1_tf_34k` | `mvprobe_multiview_norm_logits_probs_ridge` | 26 | 39 | 0.002652 | 0.037343 | 0.979131 |
| `same_arch::s1_tf_34k` | `dsprobe_reference_delta_prob_ridge` | 26 | 39 | 0.000028 | 0.003248 | 0.999770 |
| `same_arch::s1_tf_34k` | `m3_keyed_set_whitened_pca_chart` | 26 | 39 | 0.000028 | 0.003086 | 0.999775 |
| `same_arch::s1_tf_34k` | `probex_weight_only_unaligned_head_control` | 26 | 39 | 0.178411 | 0.346444 | -0.442547 |
| `cross_arch::s1_gru_35k_to_s1_tf_34k` | `probex_single_view_penc_prob_ridge` | 26 | 39 | 0.000024 | 0.002902 | 0.999805 |
| `cross_arch::s1_gru_35k_to_s1_tf_34k` | `mvprobe_multiview_norm_logits_probs_ridge` | 26 | 39 | 0.007051 | 0.061113 | 0.943295 |
| `cross_arch::s1_gru_35k_to_s1_tf_34k` | `dsprobe_reference_delta_prob_ridge` | 26 | 39 | 0.000023 | 0.002867 | 0.999810 |
| `cross_arch::s1_gru_35k_to_s1_tf_34k` | `m3_keyed_set_whitened_pca_chart` | 26 | 39 | 0.000029 | 0.003272 | 0.999761 |
| `cross_arch::s1_tf_34k_to_s1_gru_35k` | `probex_single_view_penc_prob_ridge` | 26 | 39 | 0.000017 | 0.002651 | 0.999864 |
| `cross_arch::s1_tf_34k_to_s1_gru_35k` | `mvprobe_multiview_norm_logits_probs_ridge` | 26 | 39 | 0.003583 | 0.048033 | 0.971519 |
| `cross_arch::s1_tf_34k_to_s1_gru_35k` | `dsprobe_reference_delta_prob_ridge` | 26 | 39 | 0.000016 | 0.002567 | 0.999873 |
| `cross_arch::s1_tf_34k_to_s1_gru_35k` | `m3_keyed_set_whitened_pca_chart` | 26 | 39 | 0.000015 | 0.002469 | 0.999875 |
| `pooled_multi_arch::train_cal_to_dev_val` | `probex_single_view_penc_prob_ridge` | 52 | 78 | 0.000014 | 0.002181 | 0.999890 |
| `pooled_multi_arch::train_cal_to_dev_val` | `mvprobe_multiview_norm_logits_probs_ridge` | 52 | 78 | 0.001567 | 0.028146 | 0.987568 |
| `pooled_multi_arch::train_cal_to_dev_val` | `dsprobe_reference_delta_prob_ridge` | 52 | 78 | 0.000014 | 0.002176 | 0.999890 |
| `pooled_multi_arch::train_cal_to_dev_val` | `m3_keyed_set_whitened_pca_chart` | 52 | 78 | 0.000020 | 0.002464 | 0.999840 |

### 2B. `k`-Anchor Orthogonal Procrustes Alignment Across Independent-Seed `train_cal <-> dev_val` Lineages

| Arch | Width d | Anchors k | Pairs | Anchor Rel Err | Unaligned Cosine | Aligned Cosine | Unaligned Head Dist | Aligned Head Dist |
|---|---|---|---|---|---|---|---|---|
| `s1_gru_35k` | 56 | 4 | 54 | 0.184106 | -0.008033 | 0.413739 | 1.410456 | 1.205614 |
| `s1_gru_35k` | 56 | 8 | 54 | 0.265046 | -0.008033 | 0.558965 | 1.410456 | 1.044269 |
| `s1_gru_35k` | 56 | 16 | 54 | 0.385437 | -0.008033 | 0.663610 | 1.410456 | 1.002226 |
| `s1_gru_35k` | 56 | 32 | 54 | 0.412669 | -0.008033 | 0.770385 | 1.410456 | 0.848281 |
| `s1_gru_35k` | 56 | 44 | 54 | 0.416500 | -0.008033 | 0.768697 | 1.410456 | 0.838183 |
| `s1_gru_35k` | 56 | 56 | 54 | 0.456863 | -0.008033 | 0.779836 | 1.410456 | 0.860726 |
| `s1_gru_35k` | 56 | 192 | 54 | 0.491691 | -0.008033 | 0.814759 | 1.410456 | 0.786049 |
| `s1_tf_34k` | 44 | 4 | 54 | 0.140262 | -0.008368 | 0.586517 | 1.427296 | 1.016726 |
| `s1_tf_34k` | 44 | 8 | 54 | 0.190391 | -0.008368 | 0.799472 | 1.427296 | 0.801046 |
| `s1_tf_34k` | 44 | 16 | 54 | 0.222679 | -0.008368 | 0.853474 | 1.427296 | 0.741763 |
| `s1_tf_34k` | 44 | 32 | 54 | 0.259878 | -0.008368 | 0.920229 | 1.427296 | 0.631715 |
| `s1_tf_34k` | 44 | 44 | 54 | 0.264952 | -0.008368 | 0.916972 | 1.427296 | 0.633730 |
| `s1_tf_34k` | 44 | 56 | 54 | 0.270638 | -0.008368 | 0.921977 | 1.427296 | 0.666480 |
| `s1_tf_34k` | 44 | 192 | 54 | 0.297965 | -0.008368 | 0.939165 | 1.427296 | 0.569702 |

---

## 3. `Prior-Inc-3` (`M3` + `M4` + `M5`): Pre-Edit MRI & One-Factor-at-a-Time `F0..F5` Factorial Diagnosis of `OBS-025`

### 3A. `M4` Pre-Edit Penultimate MRI Across `24` `dev_val` Source Episodes (`12` `s1_gru_35k`, `12` `s1_tf_34k`)

| Scope | Eps | Width d | rk(H_joint 48) | rk(H_pres 84) | rk(H_sib 12) | rk(H_prot 96) | cos(J,Prot96) | null(Prot96) | cos(J,Sib12) | null(Sib12) | df_eff(192) | dY_perp Frob (F1a) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `s1_gru_35k` | 12 | 56.0 | 48.00 | 56.00 | 12.00 | 56.00 | 1.000000 | 0.00 | 1.000000 | 44.00 | 48.5206 | 5.3107 |
| `s1_tf_34k` | 12 | 44.0 | 44.00 | 44.00 | 12.00 | 44.00 | 1.000000 | 0.00 | 1.000000 | 32.00 | 35.9777 | 14.1989 |
| `pooled` | 24 | 50.0 | 46.00 | 50.00 | 12.00 | 50.00 | 1.000000 | 0.00 | 1.000000 | 38.00 | 42.2492 | 9.7548 |

### 3B. `F4` Multi-Step `k in {1, 2, 4}` Local-Frame Tuning Curve on `train_cal` (`X_cal_fit_seqs` `512` Rows Only)

| Arch | Steps k | Selected eta_lr | X_cal_fit Loss | X_cal_fit Corner TV | X_cal_fit Prot TV |
|---|---|---|---|---|---|
| `s1_gru_35k` | 1 | 0.15 | 0.991055 | 0.056384 | 0.034897 |
| `s1_gru_35k` | 2 | 0.15 | 1.037568 | 0.059544 | 0.036971 |
| `s1_gru_35k` | 4 | 0.65 | 1.071956 | 0.056455 | 0.040647 |
| `s1_tf_34k` | 1 | 0.65 | 1.516550 | 0.075123 | 0.035927 |
| `s1_tf_34k` | 2 | 0.65 | 1.373937 | 0.072246 | 0.026729 |
| `s1_tf_34k` | 4 | 0.65 | 1.316683 | 0.072653 | 0.025822 |

### 3C. `train_cal` (`4` Blocks / `16` Episodes) `F0..F5` Factorial Evaluation on `D_eval_dev_seqs`

| Scope | Arm | Corner TV | Flip TV | Corner Prot TV | Flip Prot TV | CF Slope | g9 Corner Mean | g9 Corner LCB95 | g9 Flip LCB95 | Compile ms | Gates (/9) | All 9 Pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `s1_gru_35k` | `F0_frozen_primary_blend_head` | 0.063497 | 0.033680 | 0.053918 | 0.079128 | 0.845285 | 0.547269 | 0.094538 | 0.094538 | 11.403 | 3 | FAIL |
| `s1_gru_35k` | `F1a_blind_style_support_dsib_anchored_blend_head` | 0.062223 | 0.032960 | 0.031856 | 0.029410 | 0.843974 | 0.697479 | 0.394958 | 0.394958 | 10.796 | 6 | FAIL |
| `s1_gru_35k` | `F1b_oracle_dsib_mask_blend_head` | 0.062223 | 0.032960 | 0.031856 | 0.029410 | 0.843974 | 0.697479 | 0.394958 | 0.394958 | 10.831 | 6 | FAIL |
| `s1_gru_35k` | `F2_dsib_anchored_subdomain_weighted_dual_gram_head` | 0.060564 | 0.033020 | 0.031833 | 0.029803 | 0.843761 | 0.701681 | 0.403361 | 0.403361 | 11.472 | 6 | FAIL |
| `s1_gru_35k` | `F3_dsib_anchored_alphaedit_nullspace_head` | 0.053818 | 0.029359 | 0.027158 | 0.025634 | 0.839161 | 0.701681 | 0.403361 | 0.403361 | 13.742 | 6 | FAIL |
| `s1_gru_35k` | `F4_dsib_anchored_multilayer_local_frame` | 0.065788 | 0.033078 | 0.031862 | 0.033332 | 0.844739 | 0.702731 | 0.405462 | 0.405462 | 86.160 | 5 | FAIL |
| `s1_gru_35k` | `F5_dsib_anchored_same_packet_merged_lora_r4` | 0.113239 | 0.070403 | 0.068325 | 0.039673 | 0.868894 | 0.676941 | 0.403361 | 0.402311 | 368.383 | 2 | FAIL |
| `s1_tf_34k` | `F0_frozen_primary_blend_head` | 0.089675 | 0.083558 | 0.080440 | 0.110329 | 1.118395 | 0.606952 | 0.213904 | 0.213904 | 24.125 | 2 | FAIL |
| `s1_tf_34k` | `F1a_blind_style_support_dsib_anchored_blend_head` | 0.089446 | 0.083328 | 0.058212 | 0.075543 | 1.119087 | 0.756684 | 0.513369 | 0.513369 | 24.008 | 2 | FAIL |
| `s1_tf_34k` | `F1b_oracle_dsib_mask_blend_head` | 0.089446 | 0.083328 | 0.058212 | 0.075543 | 1.119087 | 0.756684 | 0.513369 | 0.513369 | 24.399 | 2 | FAIL |
| `s1_tf_34k` | `F2_dsib_anchored_subdomain_weighted_dual_gram_head` | 0.084327 | 0.081378 | 0.062410 | 0.076380 | 1.139928 | 0.756684 | 0.513369 | 0.513369 | 25.033 | 2 | FAIL |
| `s1_tf_34k` | `F3_dsib_anchored_alphaedit_nullspace_head` | 0.080361 | 0.082495 | 0.060546 | 0.075693 | 1.119816 | 0.756684 | 0.513369 | 0.513369 | 27.281 | 2 | FAIL |
| `s1_tf_34k` | `F4_dsib_anchored_multilayer_local_frame` | 0.074417 | 0.047290 | 0.027743 | 0.052058 | 1.172370 | 0.756684 | 0.513369 | 0.513369 | 194.795 | 4 | FAIL |
| `s1_tf_34k` | `F5_dsib_anchored_same_packet_merged_lora_r4` | 0.070982 | 0.058236 | 0.036558 | 0.041640 | 1.199253 | 0.754011 | 0.508021 | 0.505348 | 246.794 | 3 | FAIL |
| `pooled` | `F0_frozen_primary_blend_head` | 0.076586 | 0.058619 | 0.067179 | 0.094728 | 0.981840 | 0.577110 | 0.154221 | 0.124092 | 17.764 | 2 | FAIL |
| `pooled` | `F1a_blind_style_support_dsib_anchored_blend_head` | 0.075834 | 0.058144 | 0.045034 | 0.052477 | 0.981530 | 0.727082 | 0.454163 | 0.454163 | 17.402 | 3 | FAIL |
| `pooled` | `F1b_oracle_dsib_mask_blend_head` | 0.075834 | 0.058144 | 0.045034 | 0.052477 | 0.981530 | 0.727082 | 0.454163 | 0.454163 | 17.615 | 3 | FAIL |
| `pooled` | `F2_dsib_anchored_subdomain_weighted_dual_gram_head` | 0.072445 | 0.057199 | 0.047122 | 0.053091 | 0.991844 | 0.729183 | 0.458365 | 0.458365 | 18.252 | 3 | FAIL |
| `pooled` | `F3_dsib_anchored_alphaedit_nullspace_head` | 0.067089 | 0.055927 | 0.043852 | 0.050664 | 0.979489 | 0.729183 | 0.458365 | 0.458365 | 20.512 | 3 | FAIL |
| `pooled` | `F4_dsib_anchored_multilayer_local_frame` | 0.070103 | 0.040184 | 0.029802 | 0.042695 | 1.008555 | 0.729708 | 0.459416 | 0.459416 | 140.478 | 4 | FAIL |
| `pooled` | `F5_dsib_anchored_same_packet_merged_lora_r4` | 0.092110 | 0.064319 | 0.052442 | 0.040657 | 1.034074 | 0.715476 | 0.455691 | 0.453829 | 307.589 | 3 | FAIL |

### 3D. `dev_val` (`6` Blocks / `24` Episodes) Frozen `F0..F5` Factorial Evaluation on `D_eval_dev_seqs`

| Scope | Arm | Corner TV | Flip TV | Corner Prot TV | Flip Prot TV | CF Slope | g9 Corner Mean | g9 Corner LCB95 | g9 Flip LCB95 | Compile ms | Gates (/9) | All 9 Pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `s1_gru_35k` | `F0_frozen_primary_blend_head` | 0.050586 | 0.045959 | 0.080385 | 0.062855 | 1.221980 | 0.094555 | 0.065289 | 0.065289 | 11.712 | 3 | FAIL |
| `s1_gru_35k` | `F1a_blind_style_support_dsib_anchored_blend_head` | 0.048669 | 0.045175 | 0.037826 | 0.032289 | 1.220916 | 0.548026 | 0.310744 | 0.310744 | 11.427 | 5 | FAIL |
| `s1_gru_35k` | `F1b_oracle_dsib_mask_blend_head` | 0.048669 | 0.045175 | 0.037826 | 0.032289 | 1.220916 | 0.548026 | 0.310744 | 0.310744 | 11.433 | 5 | FAIL |
| `s1_gru_35k` | `F2_dsib_anchored_subdomain_weighted_dual_gram_head` | 0.048179 | 0.047040 | 0.038751 | 0.033752 | 1.232735 | 0.548026 | 0.310744 | 0.310744 | 12.436 | 4 | FAIL |
| `s1_gru_35k` | `F3_dsib_anchored_alphaedit_nullspace_head` | 0.045740 | 0.041205 | 0.034326 | 0.028151 | 1.202609 | 0.550875 | 0.310744 | 0.310744 | 14.668 | 6 | FAIL |
| `s1_gru_35k` | `F4_dsib_anchored_multilayer_local_frame` | 0.050527 | 0.048052 | 0.039783 | 0.036792 | 1.205361 | 0.549139 | 0.310744 | 0.310744 | 89.401 | 4 | FAIL |
| `s1_gru_35k` | `F5_dsib_anchored_same_packet_merged_lora_r4` | 0.051256 | 0.085390 | 0.071238 | 0.029764 | 1.095302 | 0.536543 | 0.271488 | 0.274380 | 153.820 | 4 | FAIL |
| `s1_tf_34k` | `F0_frozen_primary_blend_head` | 0.131562 | 0.125701 | 0.149760 | 0.169279 | 0.314907 | 0.737778 | 0.213333 | 0.000000 | 24.049 | 1 | FAIL |
| `s1_tf_34k` | `F1a_blind_style_support_dsib_anchored_blend_head` | 0.130799 | 0.125577 | 0.132390 | 0.132630 | 0.314792 | 0.837333 | 0.512000 | 0.512000 | 24.210 | 2 | FAIL |
| `s1_tf_34k` | `F1b_oracle_dsib_mask_blend_head` | 0.130799 | 0.125577 | 0.132390 | 0.132630 | 0.314792 | 0.837333 | 0.512000 | 0.512000 | 24.062 | 2 | FAIL |
| `s1_tf_34k` | `F2_dsib_anchored_subdomain_weighted_dual_gram_head` | 0.117924 | 0.114778 | 0.139774 | 0.138628 | 0.329487 | 0.837333 | 0.512000 | 0.512000 | 24.734 | 2 | FAIL |
| `s1_tf_34k` | `F3_dsib_anchored_alphaedit_nullspace_head` | 0.122274 | 0.121194 | 0.133943 | 0.134189 | 0.316476 | 0.837333 | 0.512000 | 0.512000 | 27.648 | 2 | FAIL |
| `s1_tf_34k` | `F4_dsib_anchored_multilayer_local_frame` | 0.101000 | 0.091130 | 0.087563 | 0.084548 | 0.348832 | 0.831111 | 0.493333 | 0.493333 | 202.059 | 2 | FAIL |
| `s1_tf_34k` | `F5_dsib_anchored_same_packet_merged_lora_r4` | 0.069390 | 0.091672 | 0.054467 | 0.038757 | 0.383830 | 0.837333 | 0.512000 | 0.512000 | 250.812 | 3 | FAIL |
| `pooled` | `F0_frozen_primary_blend_head` | 0.091074 | 0.085830 | 0.115072 | 0.116067 | 0.768444 | 0.416166 | 0.110611 | 0.121423 | 17.880 | 1 | FAIL |
| `pooled` | `F1a_blind_style_support_dsib_anchored_blend_head` | 0.089734 | 0.085376 | 0.085108 | 0.082459 | 0.767854 | 0.692680 | 0.440680 | 0.436060 | 17.818 | 2 | FAIL |
| `pooled` | `F1b_oracle_dsib_mask_blend_head` | 0.089734 | 0.085376 | 0.085108 | 0.082459 | 0.767854 | 0.692680 | 0.436915 | 0.439453 | 17.748 | 2 | FAIL |
| `pooled` | `F2_dsib_anchored_subdomain_weighted_dual_gram_head` | 0.083052 | 0.080909 | 0.089263 | 0.086190 | 0.781111 | 0.692680 | 0.440680 | 0.439540 | 18.585 | 2 | FAIL |
| `pooled` | `F3_dsib_anchored_alphaedit_nullspace_head` | 0.084007 | 0.081200 | 0.084134 | 0.081170 | 0.759543 | 0.694104 | 0.451567 | 0.439540 | 21.158 | 2 | FAIL |
| `pooled` | `F4_dsib_anchored_multilayer_local_frame` | 0.075763 | 0.069591 | 0.063673 | 0.060670 | 0.777096 | 0.690125 | 0.445509 | 0.439540 | 145.730 | 2 | FAIL |
| `pooled` | `F5_dsib_anchored_same_packet_merged_lora_r4` | 0.060323 | 0.088531 | 0.062853 | 0.034260 | 0.739566 | 0.686938 | 0.436650 | 0.438896 | 202.316 | 3 | FAIL |

### 3E. `dev_val` Stage-1/Stage-2 Decomposition, 1-Sided UCB95 Bounds, & Individual `g1..g9` Verdicts

| Scope | Arm | Surf D_sib TV | Stage2 P_enc TV | Corner UCB95 | Flip UCB95 | Corner Prot UCB95 | Flip Prot UCB95 | g1 | g2 | g3 | g4 | g5 | g6 | g7 | g8 | g9 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `s1_gru_35k` | `F0_frozen_primary_blend_head` | 0.312832 | 0.022732 | 0.055975 | 0.050808 | 0.090288 | 0.080043 | FAIL | PASS | FAIL | FAIL | FAIL | FAIL | PASS | PASS | FAIL |
| `s1_gru_35k` | `F1a_blind_style_support_dsib_anchored_blend_head` | 0.000000 | 0.020000 | 0.053355 | 0.050125 | 0.050595 | 0.039024 | FAIL | PASS | FAIL | PASS | FAIL | FAIL | PASS | PASS | PASS |
| `s1_gru_35k` | `F1b_oracle_dsib_mask_blend_head` | 0.000000 | 0.020000 | 0.053355 | 0.050125 | 0.050595 | 0.039024 | FAIL | PASS | FAIL | PASS | FAIL | FAIL | PASS | PASS | PASS |
| `s1_gru_35k` | `F2_dsib_anchored_subdomain_weighted_dual_gram_head` | 0.000000 | 0.019581 | 0.052626 | 0.053567 | 0.051762 | 0.040573 | FAIL | PASS | FAIL | FAIL | FAIL | FAIL | PASS | PASS | PASS |
| `s1_gru_35k` | `F3_dsib_anchored_alphaedit_nullspace_head` | 0.000000 | 0.020999 | 0.051157 | 0.047695 | 0.048503 | 0.035327 | PASS | PASS | FAIL | PASS | FAIL | FAIL | PASS | PASS | PASS |
| `s1_gru_35k` | `F4_dsib_anchored_multilayer_local_frame` | 0.000000 | 0.018144 | 0.055340 | 0.054456 | 0.053719 | 0.046225 | FAIL | PASS | FAIL | FAIL | FAIL | FAIL | PASS | PASS | PASS |
| `s1_gru_35k` | `F5_dsib_anchored_same_packet_merged_lora_r4` | 0.000000 | 0.030074 | 0.056090 | 0.100479 | 0.096440 | 0.034297 | FAIL | FAIL | FAIL | PASS | FAIL | FAIL | PASS | PASS | PASS |
| `s1_tf_34k` | `F0_frozen_primary_blend_head` | 0.178189 | 0.086615 | 0.172721 | 0.182251 | 0.209318 | 0.211576 | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | PASS | FAIL |
| `s1_tf_34k` | `F1a_blind_style_support_dsib_anchored_blend_head` | 0.000000 | 0.080816 | 0.172920 | 0.182303 | 0.204930 | 0.192314 | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | PASS | PASS |
| `s1_tf_34k` | `F1b_oracle_dsib_mask_blend_head` | 0.000000 | 0.080816 | 0.172920 | 0.182303 | 0.204930 | 0.192314 | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | PASS | PASS |
| `s1_tf_34k` | `F2_dsib_anchored_subdomain_weighted_dual_gram_head` | 0.000000 | 0.083892 | 0.153326 | 0.163187 | 0.217174 | 0.204733 | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | PASS | PASS |
| `s1_tf_34k` | `F3_dsib_anchored_alphaedit_nullspace_head` | 0.000000 | 0.085505 | 0.163940 | 0.176833 | 0.207164 | 0.194352 | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | PASS | PASS |
| `s1_tf_34k` | `F4_dsib_anchored_multilayer_local_frame` | 0.000000 | 0.054117 | 0.117914 | 0.128524 | 0.125060 | 0.114128 | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | PASS | PASS |
| `s1_tf_34k` | `F5_dsib_anchored_same_packet_merged_lora_r4` | 0.000000 | 0.047071 | 0.071771 | 0.117040 | 0.061871 | 0.048407 | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | PASS | PASS | PASS |
| `pooled` | `F0_frozen_primary_blend_head` | 0.245510 | 0.054673 | 0.133098 | 0.130332 | 0.162973 | 0.164592 | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | PASS | FAIL |
| `pooled` | `F1a_blind_style_support_dsib_anchored_blend_head` | 0.000000 | 0.050408 | 0.132436 | 0.130246 | 0.143081 | 0.142610 | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | PASS | PASS |
| `pooled` | `F1b_oracle_dsib_mask_blend_head` | 0.000000 | 0.050408 | 0.132436 | 0.132721 | 0.143081 | 0.142462 | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | PASS | PASS |
| `pooled` | `F2_dsib_anchored_subdomain_weighted_dual_gram_head` | 0.000000 | 0.051736 | 0.119230 | 0.119210 | 0.149241 | 0.150407 | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | PASS | PASS |
| `pooled` | `F3_dsib_anchored_alphaedit_nullspace_head` | 0.000000 | 0.053252 | 0.125382 | 0.124633 | 0.143089 | 0.140611 | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | PASS | PASS |
| `pooled` | `F4_dsib_anchored_multilayer_local_frame` | 0.000000 | 0.036131 | 0.097163 | 0.097185 | 0.094276 | 0.087792 | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | PASS | PASS |
| `pooled` | `F5_dsib_anchored_same_packet_merged_lora_r4` | 0.000000 | 0.038572 | 0.067089 | 0.106451 | 0.080093 | 0.041501 | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | PASS | PASS | PASS |

---

## 4. `Prior-Inc-4` (`M2` + `M5` + `M6`): Continuous `(D, R)` Gauge Blinding & Balanced LoRA Adapter Merging

### 4A. Continuous ReLU `D ~ LogUniform([0.25, 4.0])` + Multi-Head Attention `Q/K` Orthogonal `R` Gauge Stress (`s1_tf_34k`)

| TF Ckpts | Raw Param Drift | Clean Out TV Max | Canon ReLU Err Max | F2 Edit Drift | F4 Raw Edit Drift | F4 Bal-ReLU Drift |
|---|---|---|---|---|---|---|
| 6 | 0.694201 | 0.00000011 | 0.00000004 | 0.00000017 | 0.049015 | 0.00000012 |

### 4B. Unbalanced Rank-4 LoRA Gauge `B' = B G, A' = G^-1 A` Merging on Real `dev_val` Boundary Sources

| Scope | Merge Method | Sources | Weight Merge Rel Err | Gauge Skew TV Drift | Gauge Skew KL | Corner Target KL | Corner Target TV | Corner Prot TV |
|---|---|---|---|---|---|---|---|---|
| `s1_gru_35k` | `naive_unbalanced_factor_avg` | 6 | 0.611516 | 0.092896 | 0.053891 | 0.018919 | 0.064660 | 0.123365 |
| `s1_gru_35k` | `canonical_balanced_lora_factors` | 6 | 0.000000 | 0.000000 | 0.000000 | 0.021431 | 0.062049 | 0.081910 |
| `s1_gru_35k` | `function_space_logit_composition` | 6 | 0.000000 | 0.000000 | 0.000000 | 0.021431 | 0.062049 | 0.081910 |
| `s1_tf_34k` | `naive_unbalanced_factor_avg` | 6 | 0.653615 | 0.108627 | 0.056010 | 0.070712 | 0.149494 | 0.077710 |
| `s1_tf_34k` | `canonical_balanced_lora_factors` | 6 | 0.000000 | 0.000000 | 0.000000 | 0.034604 | 0.084144 | 0.048463 |
| `s1_tf_34k` | `function_space_logit_composition` | 6 | 0.000000 | 0.000000 | 0.000000 | 0.034604 | 0.084144 | 0.048463 |
| `pooled` | `naive_unbalanced_factor_avg` | 12 | 0.632566 | 0.100761 | 0.054951 | 0.044816 | 0.107077 | 0.100538 |
| `pooled` | `canonical_balanced_lora_factors` | 12 | 0.000000 | 0.000000 | 0.000000 | 0.028017 | 0.073096 | 0.065186 |
| `pooled` | `function_space_logit_composition` | 12 | 0.000000 | 0.000000 | 0.000000 | 0.028017 | 0.073096 | 0.065186 |
