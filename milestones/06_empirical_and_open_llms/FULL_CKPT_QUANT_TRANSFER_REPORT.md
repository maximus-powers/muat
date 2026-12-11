# Lane C (`v1.3`) Empirical Report: True Full-Checkpoint `INT8` / `INT4` Quantized-Subject Training -> Unseen Author-Disjoint `FP32` Transfer

- **Modal App ID:** `ap-6MZAvtu5qlSpMKnfI8FEjP`
- **Manifest (`v1.3`) SHA-256:** `cbd8b7adbabdcafd3de755ebb3f4be85046ba7fd51c1c0ef57dc1c31bae46229`
- **Cohort C1 Fitted Packet SHA-256:** `9f6596d3b978ee9908f1ab9d61b3af6f5330c3925ea1b8c58f289819bee89cc9`
- **Sealed Test Looks Executed:** `0`

## 1. Cohort C1 (`ControlledFullCkptTransformer`, `29,366` Unique Params)

### 1.1 Crossed `3 x 4` + `0.5x` Full-Checkpoint Efficiency & Honest Live-Peak Resource Verdict

| Cap | Train Arm | Meta Prec | FP32 Fwds | Wall ms | Live Peak B | Offline Subj B | Byte Ratio | Edit TV | Edit KL | Ret Top1 | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1p0x_primary | train_FP32_full_subjects | meta_FP32 | 24 | 446.23 | 11237376 | 939712 | 1.0000 | 0.0829 | 0.0258 | 1.0000 | FP32_FULL_CKPT_REFERENCE |
| 1p0x_primary | train_FP32_full_subjects | meta_BF16 | 24 | 447.80 | 11237376 | 939712 | 1.0000 | 0.0829 | 0.0258 | 1.0000 | QUALITY_NON_INFERIOR_NO_RESOURCE_GAIN |
| 1p0x_primary | train_FP32_full_subjects | meta_INT8 | 24 | 450.07 | 11237376 | 939712 | 1.0000 | 0.0829 | 0.0258 | 1.0000 | QUALITY_NON_INFERIOR_NO_RESOURCE_GAIN |
| 1p0x_primary | train_FP32_full_subjects | meta_INT4 | 24 | 448.95 | 11237376 | 939712 | 1.0000 | 0.0831 | 0.0259 | 1.0000 | QUALITY_NON_INFERIOR_NO_RESOURCE_GAIN |
| 1p0x_primary | train_INT8_full_subjects_only | meta_FP32 | 0 | 683.66 | 9054720 | 252736 | 3.7182 | 0.0826 | 0.0257 | 1.0000 | TRAINING_EFFICIENCY_CONFIRMED |
| 1p0x_primary | train_INT8_full_subjects_only | meta_BF16 | 0 | 685.19 | 9054720 | 252736 | 3.7182 | 0.0826 | 0.0257 | 1.0000 | TRAINING_EFFICIENCY_CONFIRMED |
| 1p0x_primary | train_INT8_full_subjects_only | meta_INT8 | 0 | 685.98 | 9054720 | 252736 | 3.7182 | 0.0826 | 0.0257 | 1.0000 | TRAINING_EFFICIENCY_CONFIRMED |
| 1p0x_primary | train_INT8_full_subjects_only | meta_INT4 | 0 | 686.05 | 9054720 | 252736 | 3.7182 | 0.0829 | 0.0259 | 1.0000 | TRAINING_EFFICIENCY_CONFIRMED |
| 1p0x_primary | train_INT4_full_subjects_only | meta_FP32 | 0 | 430.15 | 9361408 | 136160 | 6.9015 | 0.0842 | 0.0268 | 1.0000 | TRAINING_EFFICIENCY_CONFIRMED |
| 1p0x_primary | train_INT4_full_subjects_only | meta_BF16 | 0 | 431.55 | 9361408 | 136160 | 6.9015 | 0.0842 | 0.0268 | 1.0000 | TRAINING_EFFICIENCY_CONFIRMED |
| 1p0x_primary | train_INT4_full_subjects_only | meta_INT8 | 0 | 432.11 | 9361408 | 136160 | 6.9015 | 0.0842 | 0.0268 | 1.0000 | TRAINING_EFFICIENCY_CONFIRMED |
| 1p0x_primary | train_INT4_full_subjects_only | meta_INT4 | 0 | 432.29 | 9361408 | 136160 | 6.9015 | 0.0846 | 0.0269 | 1.0000 | TRAINING_EFFICIENCY_CONFIRMED |
| 0p5x_smaller_meta_capacity | train_FP32_full_subjects | meta_FP32 | 24 | 240.99 | 11237376 | 939712 | 1.0000 | 0.0850 | 0.0274 | 1.0000 | FP32_FULL_CKPT_REFERENCE |
| 0p5x_smaller_meta_capacity | train_FP32_full_subjects | meta_INT8 | 24 | 242.94 | 11237376 | 939712 | 1.0000 | 0.0850 | 0.0274 | 1.0000 | QUALITY_NON_INFERIOR_NO_RESOURCE_GAIN |
| 0p5x_smaller_meta_capacity | train_FP32_full_subjects | meta_INT4 | 24 | 242.98 | 11237376 | 939712 | 1.0000 | 0.0847 | 0.0272 | 1.0000 | QUALITY_NON_INFERIOR_NO_RESOURCE_GAIN |
| 0p5x_smaller_meta_capacity | train_INT8_full_subjects_only | meta_FP32 | 0 | 346.77 | 9054720 | 252736 | 3.7182 | 0.0849 | 0.0273 | 1.0000 | TRAINING_EFFICIENCY_CONFIRMED |
| 0p5x_smaller_meta_capacity | train_INT8_full_subjects_only | meta_INT8 | 0 | 348.71 | 9054720 | 252736 | 3.7182 | 0.0850 | 0.0274 | 1.0000 | TRAINING_EFFICIENCY_CONFIRMED |
| 0p5x_smaller_meta_capacity | train_INT8_full_subjects_only | meta_INT4 | 0 | 348.80 | 9054720 | 252736 | 3.7182 | 0.0847 | 0.0273 | 1.0000 | TRAINING_EFFICIENCY_CONFIRMED |
| 0p5x_smaller_meta_capacity | train_INT4_full_subjects_only | meta_FP32 | 0 | 385.82 | 9361408 | 136160 | 6.9015 | 0.0839 | 0.0268 | 0.8333 | NON_INFERIORITY_FAIL |
| 0p5x_smaller_meta_capacity | train_INT4_full_subjects_only | meta_INT8 | 0 | 387.97 | 9361408 | 136160 | 6.9015 | 0.0838 | 0.0268 | 0.8333 | NON_INFERIORITY_FAIL |
| 0p5x_smaller_meta_capacity | train_INT4_full_subjects_only | meta_INT4 | 0 | 388.05 | 9361408 | 136160 | 6.9015 | 0.0835 | 0.0267 | 0.8333 | NON_INFERIORITY_FAIL |

### 1.2 7-Scheme x 7-Method `FP64 DGEMM` Cross-Precision Retrieval

| Scheme | Byte Ratio | CodeMatch | ProbeX | ProbeX_perm | DSProbe | Theta_Hnorm | MUAT_behav | MUAT_perm |
|---|---|---|---|---|---|---|---|---|
| FP32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.8333 | 0.8333 |
| BF16 | 2.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.8333 | 0.8333 |
| INT8_per_channel_sym | 3.7182 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.8333 | 0.8333 |
| INT8_group64_sym | 3.7625 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.8333 | 0.8333 |
| INT4_group64_sym | 6.9015 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.8333 | 0.8333 |
| NF4_group64 | 6.9015 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.8333 | 0.8333 |
| INT2_group64 | 11.8411 | 1.0000 | 1.0000 | 1.0000 | 0.8333 | 0.6667 | 0.3333 | 0.3333 |

### 1.3 14-Arm (`INT8` + `INT4` x 7-Arm) Multi-Layer (`Trunk + Head`) Post-Edit Stability

| Scheme | Arm | Effect Gap TV | KL vs FP32 | Target Gain TV | Prot Drift TV | Total Bytes |
|---|---|---|---|---|---|---|
| INT8_per_channel_sym | W_plus_Delta32_fp32_reference | 0.000000 | 0.000000 | 0.017610 | 0.082167 | 117464 |
| INT8_per_channel_sym | W_plus_Delta16_cast_only_fp32_base_control | 0.000025 | 0.000000 | 0.017604 | 0.082173 | 124356 |
| INT8_per_channel_sym | Q_W_unedited_quantization_drift_only | 0.087558 | 0.027226 | 0.000265 | 0.001353 | 31592 |
| INT8_per_channel_sym | Q_W_plus_zero_idempotence_control | 0.087558 | 0.027226 | 0.000265 | 0.001353 | 31592 |
| INT8_per_channel_sym | Q_W_plus_Delta16_fixed_scales | 0.092228 | 0.023730 | -0.009151 | 0.123035 | 31592 |
| INT8_per_channel_sym | Q_W_plus_Delta16_probe_refit_scales | 0.001796 | 0.000011 | 0.017428 | 0.082177 | 31592 |
| INT8_per_channel_sym | frozen_Q_W_plus_Delta16_qlora_unmerged_adapter | 0.001078 | 0.000007 | 0.017539 | 0.082294 | 38484 |
| INT4_group64_sym | W_plus_Delta32_fp32_reference | 0.000000 | 0.000000 | 0.017610 | 0.082167 | 117464 |
| INT4_group64_sym | W_plus_Delta16_cast_only_fp32_base_control | 0.000025 | 0.000000 | 0.017604 | 0.082173 | 124356 |
| INT4_group64_sym | Q_W_unedited_quantization_drift_only | 0.087558 | 0.028565 | 0.000025 | 0.020555 | 17020 |
| INT4_group64_sym | Q_W_plus_zero_idempotence_control | 0.087558 | 0.028565 | 0.000025 | 0.020555 | 17020 |
| INT4_group64_sym | Q_W_plus_Delta16_fixed_scales | 0.098240 | 0.028016 | -0.017842 | 0.130613 | 17020 |
| INT4_group64_sym | Q_W_plus_Delta16_probe_refit_scales | 0.038029 | 0.005290 | 0.015059 | 0.101711 | 17020 |
| INT4_group64_sym | frozen_Q_W_plus_Delta16_qlora_unmerged_adapter | 0.011917 | 0.001493 | 0.019687 | 0.084062 | 23912 |

## 2. Cohort C2 (`1M-10M` Real-HF Author-Disjoint Full-Checkpoint Panels)

### panel_c2_t1_same_task_bert_sst2_2way (`SAME_TASK_AUTHOR_DISJOINT_FP32_TRANSFER` · `bootstrap=True`)

#### Crossed `3 x 4` + `0.5x` Transfer Grid

| Cap | Train Arm | Meta Prec | FP32 Fwds | Wall ms | Live Peak B | Offline Subj B | Byte Ratio | Edit TV | Edit KL | Ret Top1 | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1p0x_primary | train_FP32_full_subjects | meta_FP32 | 9 | 200.75 | 123345408 | 52634136 | 1.0000 | 0.3273 | 0.6039 | 1.0000 | FP32_FULL_CKPT_REFERENCE |
| 1p0x_primary | train_FP32_full_subjects | meta_BF16 | 9 | 202.33 | 123345408 | 52634136 | 1.0000 | 0.3277 | 0.6064 | 1.0000 | QUALITY_NON_INFERIOR_NO_RESOURCE_GAIN |
| 1p0x_primary | train_FP32_full_subjects | meta_INT8 | 9 | 202.94 | 123345408 | 52634136 | 1.0000 | 0.3275 | 0.6059 | 1.0000 | QUALITY_NON_INFERIOR_NO_RESOURCE_GAIN |
| 1p0x_primary | train_FP32_full_subjects | meta_INT4 | 9 | 203.17 | 123345408 | 52634136 | 1.0000 | 0.3271 | 0.5991 | 1.0000 | QUALITY_NON_INFERIOR_NO_RESOURCE_GAIN |
| 1p0x_primary | train_INT8_full_subjects_only | meta_FP32 | 0 | 276.32 | 80266752 | 13370496 | 3.9366 | 0.3234 | 0.5845 | 1.0000 | TRAINING_EFFICIENCY_CONFIRMED |
| 1p0x_primary | train_INT8_full_subjects_only | meta_BF16 | 0 | 277.88 | 80266752 | 13370496 | 3.9366 | 0.3236 | 0.5852 | 1.0000 | TRAINING_EFFICIENCY_CONFIRMED |
| 1p0x_primary | train_INT8_full_subjects_only | meta_INT8 | 0 | 278.50 | 80266752 | 13370496 | 3.9366 | 0.3235 | 0.5856 | 1.0000 | TRAINING_EFFICIENCY_CONFIRMED |
| 1p0x_primary | train_INT8_full_subjects_only | meta_INT4 | 0 | 281.64 | 80266752 | 13370496 | 3.9366 | 0.3193 | 0.5589 | 1.0000 | TRAINING_EFFICIENCY_CONFIRMED |
| 1p0x_primary | train_INT4_full_subjects_only | meta_FP32 | 0 | 255.36 | 84356608 | 7006836 | 7.5118 | 0.3587 | 0.9534 | 1.0000 | NON_INFERIORITY_FAIL |
| 1p0x_primary | train_INT4_full_subjects_only | meta_BF16 | 0 | 256.90 | 84356608 | 7006836 | 7.5118 | 0.3587 | 0.9534 | 1.0000 | NON_INFERIORITY_FAIL |
| 1p0x_primary | train_INT4_full_subjects_only | meta_INT8 | 0 | 257.56 | 84356608 | 7006836 | 7.5118 | 0.3587 | 0.9543 | 1.0000 | NON_INFERIORITY_FAIL |
| 1p0x_primary | train_INT4_full_subjects_only | meta_INT4 | 0 | 257.72 | 84356608 | 7006836 | 7.5118 | 0.3585 | 0.9448 | 1.0000 | NON_INFERIORITY_FAIL |
| 0p5x_smaller_meta_capacity | train_FP32_full_subjects | meta_FP32 | 9 | 164.73 | 123345408 | 52634136 | 1.0000 | 0.3459 | 0.7571 | 1.0000 | FP32_FULL_CKPT_REFERENCE |
| 0p5x_smaller_meta_capacity | train_FP32_full_subjects | meta_INT8 | 9 | 166.87 | 123345408 | 52634136 | 1.0000 | 0.3458 | 0.7553 | 1.0000 | QUALITY_NON_INFERIOR_NO_RESOURCE_GAIN |
| 0p5x_smaller_meta_capacity | train_FP32_full_subjects | meta_INT4 | 9 | 166.93 | 123345408 | 52634136 | 1.0000 | 0.3446 | 0.7527 | 1.0000 | QUALITY_NON_INFERIOR_NO_RESOURCE_GAIN |
| 0p5x_smaller_meta_capacity | train_INT8_full_subjects_only | meta_FP32 | 0 | 280.20 | 80266752 | 13370496 | 3.9366 | 0.3525 | 0.8086 | 1.0000 | NON_INFERIORITY_FAIL |
| 0p5x_smaller_meta_capacity | train_INT8_full_subjects_only | meta_INT8 | 0 | 282.36 | 80266752 | 13370496 | 3.9366 | 0.3527 | 0.8116 | 1.0000 | NON_INFERIORITY_FAIL |
| 0p5x_smaller_meta_capacity | train_INT8_full_subjects_only | meta_INT4 | 0 | 282.46 | 80266752 | 13370496 | 3.9366 | 0.3520 | 0.7853 | 1.0000 | NON_INFERIORITY_FAIL |
| 0p5x_smaller_meta_capacity | train_INT4_full_subjects_only | meta_FP32 | 0 | 242.84 | 84356608 | 7006836 | 7.5118 | 0.2867 | 0.4654 | 1.0000 | TRAINING_EFFICIENCY_CONFIRMED |
| 0p5x_smaller_meta_capacity | train_INT4_full_subjects_only | meta_INT8 | 0 | 245.00 | 84356608 | 7006836 | 7.5118 | 0.2867 | 0.4657 | 1.0000 | TRAINING_EFFICIENCY_CONFIRMED |
| 0p5x_smaller_meta_capacity | train_INT4_full_subjects_only | meta_INT4 | 0 | 245.06 | 84356608 | 7006836 | 7.5118 | 0.2903 | 0.4835 | 1.0000 | TRAINING_EFFICIENCY_CONFIRMED |

#### 7-Scheme `FP64 DGEMM` Cross-Precision Retrieval

| Scheme | Byte Ratio | CodeMatch | ProbeX | ProbeX_perm | DSProbe | Theta_Hnorm | MUAT_behav | MUAT_perm |
|---|---|---|---|---|---|---|---|---|
| FP32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| BF16 | 2.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| INT8_per_channel_sym | 3.9366 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| INT8_group64_sym | 3.8757 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| INT4_group64_sym | 7.5118 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| NF4_group64 | 7.5118 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| INT2_group64 | 14.1490 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

#### Multi-Layer (`Trunk + Head`) 7-Arm Post-Edit Stability

| Scheme | Arm | Effect Gap TV | KL vs FP32 | Target Gain TV | Prot Drift TV | Total Bytes |
|---|---|---|---|---|---|---|
| INT8_per_channel_sym | W_plus_Delta32_fp32_reference | 0.000000 | 0.000000 | -0.054183 | 0.144400 | 17612816 |
| INT8_per_channel_sym | W_plus_Delta16_cast_only_fp32_base_control | 0.000124 | 0.000000 | -0.054158 | 0.144414 | 17646100 |
| INT8_per_channel_sym | Q_W_unedited_quantization_drift_only | 0.155839 | 0.081114 | 0.000000 | 0.000000 | 4474504 |
| INT8_per_channel_sym | Q_W_plus_zero_idempotence_control | 0.155839 | 0.081114 | 0.000000 | 0.000000 | 4474504 |
| INT8_per_channel_sym | Q_W_plus_Delta16_fixed_scales | 0.200187 | 0.147874 | -0.064457 | 0.220972 | 4474504 |
| INT8_per_channel_sym | Q_W_plus_Delta16_probe_refit_scales | 0.013817 | 0.000713 | -0.053768 | 0.150697 | 4474504 |
| INT8_per_channel_sym | frozen_Q_W_plus_Delta16_qlora_unmerged_adapter | 0.024344 | 0.001850 | -0.049440 | 0.158018 | 4507788 |
| INT4_group64_sym | W_plus_Delta32_fp32_reference | 0.000000 | 0.000000 | -0.054183 | 0.144400 | 17612816 |
| INT4_group64_sym | W_plus_Delta16_cast_only_fp32_base_control | 0.000124 | 0.000000 | -0.054158 | 0.144414 | 17646100 |
| INT4_group64_sym | Q_W_unedited_quantization_drift_only | 0.155839 | 0.081114 | 0.000000 | 0.000000 | 2345224 |
| INT4_group64_sym | Q_W_plus_zero_idempotence_control | 0.155839 | 0.081114 | 0.000000 | 0.000000 | 2345224 |
| INT4_group64_sym | Q_W_plus_Delta16_fixed_scales | 0.148406 | 0.074418 | 0.021054 | 0.024338 | 2345224 |
| INT4_group64_sym | Q_W_plus_Delta16_probe_refit_scales | 0.149599 | 0.090584 | -0.092843 | 0.190036 | 2345224 |
| INT4_group64_sym | frozen_Q_W_plus_Delta16_qlora_unmerged_adapter | 0.141630 | 0.076905 | -0.078934 | 0.175618 | 2378508 |

### panel_c2_t2_cross_task_bert_representation_and_retrieval (`CROSS_TASK_REPRESENTATION_AND_RETRIEVAL` · `bootstrap=True`)

#### 7-Scheme `FP64 DGEMM` Cross-Precision Retrieval

| Scheme | Byte Ratio | CodeMatch | ProbeX | ProbeX_perm | DSProbe | Theta_Hnorm | MUAT_behav | MUAT_perm |
|---|---|---|---|---|---|---|---|---|
| FP32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| BF16 | 2.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| INT8_per_channel_sym | 3.9353 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| INT8_group64_sym | 3.8734 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| INT4_group64_sym | 7.4989 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| NF4_group64 | 7.4989 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| INT2_group64 | 14.0954 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

#### Multi-Layer (`Trunk + Head`) 7-Arm Post-Edit Stability

| Scheme | Arm | Effect Gap TV | KL vs FP32 | Target Gain TV | Prot Drift TV | Total Bytes |
|---|---|---|---|---|---|---|
| INT8_per_channel_sym | W_plus_Delta32_fp32_reference | 0.000000 | 0.000000 | -0.155223 | 0.552932 | 19199508 |
| INT8_per_channel_sym | W_plus_Delta16_cast_only_fp32_base_control | 0.000558 | 0.000002 | -0.155210 | 0.553066 | 19233050 |
| INT8_per_channel_sym | Q_W_unedited_quantization_drift_only | 0.549852 | 0.805494 | 0.000000 | 0.000000 | 4879116 |
| INT8_per_channel_sym | Q_W_plus_zero_idempotence_control | 0.549852 | 0.805494 | 0.000000 | 0.000000 | 4879116 |
| INT8_per_channel_sym | Q_W_plus_Delta16_fixed_scales | 0.494562 | 0.707921 | -0.015901 | 0.146745 | 4879116 |
| INT8_per_channel_sym | Q_W_plus_Delta16_probe_refit_scales | 0.045058 | 0.018365 | -0.160361 | 0.559609 | 4879116 |
| INT8_per_channel_sym | frozen_Q_W_plus_Delta16_qlora_unmerged_adapter | 0.046355 | 0.020715 | -0.153864 | 0.549138 | 4912658 |
| INT4_group64_sym | W_plus_Delta32_fp32_reference | 0.000000 | 0.000000 | -0.155223 | 0.552932 | 19199508 |
| INT4_group64_sym | W_plus_Delta16_cast_only_fp32_base_control | 0.000558 | 0.000002 | -0.155210 | 0.553066 | 19233050 |
| INT4_group64_sym | Q_W_unedited_quantization_drift_only | 0.549852 | 0.805494 | 0.000000 | 0.000000 | 2560846 |
| INT4_group64_sym | Q_W_plus_zero_idempotence_control | 0.549852 | 0.805494 | 0.000000 | 0.000000 | 2560846 |
| INT4_group64_sym | Q_W_plus_Delta16_fixed_scales | 0.547452 | 0.803134 | -0.005133 | 0.051268 | 2560846 |
| INT4_group64_sym | Q_W_plus_Delta16_probe_refit_scales | 0.444287 | 2.808928 | -0.238177 | 0.558564 | 2560846 |
| INT4_group64_sym | frozen_Q_W_plus_Delta16_qlora_unmerged_adapter | 0.426786 | 2.506095 | -0.205553 | 0.568516 | 2594388 |

### panel_c2_t3_descriptive_gokuls_depth_series_L4_to_L8 (`DESCRIPTIVE_SAME_AUTHOR_DEPTH_SERIES_NEVER_BOOTSTRAPPED` · `bootstrap=False`)

#### 7-Scheme `FP64 DGEMM` Cross-Precision Retrieval

| Scheme | Byte Ratio | CodeMatch | ProbeX | ProbeX_perm | DSProbe | Theta_Hnorm | MUAT_behav | MUAT_perm |
|---|---|---|---|---|---|---|---|---|
| FP32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.5000 | 0.5000 |
| BF16 | 2.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.5000 | 0.5000 |
| INT8_per_channel_sym | 3.9338 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.5000 | 0.5000 |
| INT8_group64_sym | 3.8707 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.5000 | 0.5000 |
| INT4_group64_sym | 7.4833 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.5000 | 0.5000 |
| NF4_group64 | 7.4833 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.5000 | 0.5000 |
| INT2_group64 | 14.0310 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 |

#### Multi-Layer (`Trunk + Head`) 7-Arm Post-Edit Stability

| Scheme | Arm | Effect Gap TV | KL vs FP32 | Target Gain TV | Prot Drift TV | Total Bytes |
|---|---|---|---|---|---|---|
| INT8_per_channel_sym | W_plus_Delta32_fp32_reference | 0.000000 | 0.000000 | 0.066296 | 0.676413 | 20787232 |
| INT8_per_channel_sym | W_plus_Delta16_cast_only_fp32_base_control | 0.001030 | 0.000007 | 0.066232 | 0.676237 | 20821548 |
| INT8_per_channel_sym | Q_W_unedited_quantization_drift_only | 0.652552 | 1.176879 | 0.000000 | 0.000000 | 5283992 |
| INT8_per_channel_sym | Q_W_plus_zero_idempotence_control | 0.652552 | 1.176879 | 0.000000 | 0.000000 | 5283992 |
| INT8_per_channel_sym | Q_W_plus_Delta16_fixed_scales | 0.664491 | 1.376091 | 0.008357 | 0.175624 | 5283992 |
| INT8_per_channel_sym | Q_W_plus_Delta16_probe_refit_scales | 0.108393 | 0.084087 | 0.071093 | 0.686124 | 5283992 |
| INT8_per_channel_sym | frozen_Q_W_plus_Delta16_qlora_unmerged_adapter | 0.128272 | 0.111960 | 0.062976 | 0.682680 | 5318308 |
| INT4_group64_sym | W_plus_Delta32_fp32_reference | 0.000000 | 0.000000 | 0.066296 | 0.676413 | 20787232 |
| INT4_group64_sym | W_plus_Delta16_cast_only_fp32_base_control | 0.001030 | 0.000007 | 0.066232 | 0.676237 | 20821548 |
| INT4_group64_sym | Q_W_unedited_quantization_drift_only | 0.652552 | 1.176879 | 0.000000 | 0.000000 | 2776608 |
| INT4_group64_sym | Q_W_plus_zero_idempotence_control | 0.652552 | 1.176879 | 0.000000 | 0.000000 | 2776608 |
| INT4_group64_sym | Q_W_plus_Delta16_fixed_scales | 0.677363 | 1.320232 | -0.012771 | 0.068762 | 2776608 |
| INT4_group64_sym | Q_W_plus_Delta16_probe_refit_scales | 0.586814 | 6.753954 | -0.019796 | 0.778783 | 2776608 |
| INT4_group64_sym | frozen_Q_W_plus_Delta16_qlora_unmerged_adapter | 0.797722 | 9.565460 | -0.067715 | 0.737755 | 2810924 |

### panel_c2_v1_same_task_food101_101way (`SAME_TASK_AUTHOR_DISJOINT_FP32_TRANSFER` · `bootstrap=True`)

#### Crossed `3 x 4` + `0.5x` Transfer Grid

| Cap | Train Arm | Meta Prec | FP32 Fwds | Wall ms | Live Peak B | Offline Subj B | Byte Ratio | Edit TV | Edit KL | Ret Top1 | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1p0x_primary | train_FP32_full_subjects | meta_FP32 | 9 | 1521.63 | 1607757824 | 28239036 | 1.0000 | 0.7281 | 3.4356 | 0.7500 | FP32_FULL_CKPT_REFERENCE |
| 1p0x_primary | train_FP32_full_subjects | meta_BF16 | 9 | 1529.54 | 1607757824 | 28239036 | 1.0000 | 0.7283 | 3.4390 | 0.7500 | QUALITY_NON_INFERIOR_NO_RESOURCE_GAIN |
| 1p0x_primary | train_FP32_full_subjects | meta_INT8 | 9 | 1532.01 | 1607757824 | 28239036 | 1.0000 | 0.7283 | 3.4426 | 0.7500 | QUALITY_NON_INFERIOR_NO_RESOURCE_GAIN |
| 1p0x_primary | train_FP32_full_subjects | meta_INT4 | 9 | 1529.90 | 1607757824 | 28239036 | 1.0000 | 0.7288 | 3.4578 | 0.7500 | NON_INFERIORITY_FAIL |
| 1p0x_primary | train_INT8_full_subjects_only | meta_FP32 | 0 | 1265.05 | 786145792 | 7265340 | 3.8868 | 0.7219 | 3.4123 | 0.2500 | NON_INFERIORITY_FAIL |
| 1p0x_primary | train_INT8_full_subjects_only | meta_BF16 | 0 | 1271.58 | 786145792 | 7265340 | 3.8868 | 0.7217 | 3.4060 | 0.2500 | NON_INFERIORITY_FAIL |
| 1p0x_primary | train_INT8_full_subjects_only | meta_INT8 | 0 | 1271.68 | 786145792 | 7265340 | 3.8868 | 0.7217 | 3.4076 | 0.2500 | NON_INFERIORITY_FAIL |
| 1p0x_primary | train_INT8_full_subjects_only | meta_INT4 | 0 | 1271.26 | 786145792 | 7265340 | 3.8868 | 0.7219 | 3.4067 | 0.5000 | NON_INFERIORITY_FAIL |
| 1p0x_primary | train_INT4_full_subjects_only | meta_FP32 | 0 | 1212.94 | 790810624 | 3901266 | 7.2384 | 0.7751 | 2.9922 | 1.0000 | NON_INFERIORITY_FAIL |
| 1p0x_primary | train_INT4_full_subjects_only | meta_BF16 | 0 | 1219.71 | 790810624 | 3901266 | 7.2384 | 0.7749 | 2.9886 | 1.0000 | NON_INFERIORITY_FAIL |
| 1p0x_primary | train_INT4_full_subjects_only | meta_INT8 | 0 | 1220.13 | 790810624 | 3901266 | 7.2384 | 0.7748 | 2.9887 | 1.0000 | NON_INFERIORITY_FAIL |
| 1p0x_primary | train_INT4_full_subjects_only | meta_INT4 | 0 | 1219.49 | 790810624 | 3901266 | 7.2384 | 0.7749 | 2.9777 | 1.0000 | NON_INFERIORITY_FAIL |
| 0p5x_smaller_meta_capacity | train_FP32_full_subjects | meta_FP32 | 9 | 1378.15 | 1607757824 | 28239036 | 1.0000 | 0.7276 | 3.4066 | 0.7500 | FP32_FULL_CKPT_REFERENCE |
| 0p5x_smaller_meta_capacity | train_FP32_full_subjects | meta_INT8 | 9 | 1383.32 | 1607757824 | 28239036 | 1.0000 | 0.7276 | 3.4032 | 0.7500 | QUALITY_NON_INFERIOR_NO_RESOURCE_GAIN |
| 0p5x_smaller_meta_capacity | train_FP32_full_subjects | meta_INT4 | 9 | 1382.85 | 1607757824 | 28239036 | 1.0000 | 0.7276 | 3.3956 | 0.7500 | QUALITY_NON_INFERIOR_NO_RESOURCE_GAIN |
| 0p5x_smaller_meta_capacity | train_INT8_full_subjects_only | meta_FP32 | 0 | 1214.87 | 786145792 | 7265340 | 3.8868 | 0.7218 | 3.3923 | 0.5000 | NON_INFERIORITY_FAIL |
| 0p5x_smaller_meta_capacity | train_INT8_full_subjects_only | meta_INT8 | 0 | 1220.31 | 786145792 | 7265340 | 3.8868 | 0.7217 | 3.3866 | 0.5000 | NON_INFERIORITY_FAIL |
| 0p5x_smaller_meta_capacity | train_INT8_full_subjects_only | meta_INT4 | 0 | 1219.90 | 786145792 | 7265340 | 3.8868 | 0.7223 | 3.4197 | 0.7500 | NON_INFERIORITY_FAIL |
| 0p5x_smaller_meta_capacity | train_INT4_full_subjects_only | meta_FP32 | 0 | 1240.24 | 790810624 | 3901266 | 7.2384 | 0.7763 | 2.9902 | 1.0000 | NON_INFERIORITY_FAIL |
| 0p5x_smaller_meta_capacity | train_INT4_full_subjects_only | meta_INT8 | 0 | 1245.29 | 790810624 | 3901266 | 7.2384 | 0.7763 | 2.9888 | 1.0000 | NON_INFERIORITY_FAIL |
| 0p5x_smaller_meta_capacity | train_INT4_full_subjects_only | meta_INT4 | 0 | 1244.83 | 790810624 | 3901266 | 7.2384 | 0.7767 | 3.0038 | 1.0000 | NON_INFERIORITY_FAIL |

#### 7-Scheme `FP64 DGEMM` Cross-Precision Retrieval

| Scheme | Byte Ratio | CodeMatch | ProbeX | ProbeX_perm | DSProbe | Theta_Hnorm | MUAT_behav | MUAT_perm |
|---|---|---|---|---|---|---|---|---|
| FP32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| BF16 | 2.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| INT8_per_channel_sym | 3.9252 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| INT8_group64_sym | 3.8457 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| INT4_group64_sym | 7.3435 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.7500 | 0.7500 |
| NF4_group64 | 7.3435 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| INT2_group64 | 13.4697 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.7500 | 0.2500 | 0.2500 |

#### Multi-Layer (`Trunk + Head`) 7-Arm Post-Edit Stability

| Scheme | Arm | Effect Gap TV | KL vs FP32 | Target Gain TV | Prot Drift TV | Total Bytes |
|---|---|---|---|---|---|---|
| INT8_per_channel_sym | W_plus_Delta32_fp32_reference | 0.000000 | 0.000000 | 0.011899 | 0.155839 | 7886932 |
| INT8_per_channel_sym | W_plus_Delta16_cast_only_fp32_base_control | 0.000060 | 0.000000 | 0.011912 | 0.155821 | 8038430 |
| INT8_per_channel_sym | Q_W_unedited_quantization_drift_only | 0.187415 | 0.430607 | 0.000000 | 0.000000 | 2017972 |
| INT8_per_channel_sym | Q_W_plus_zero_idempotence_control | 0.187415 | 0.430607 | 0.000000 | 0.000000 | 2017972 |
| INT8_per_channel_sym | Q_W_plus_Delta16_fixed_scales | 0.181859 | 0.455657 | -0.000438 | 0.039386 | 2017972 |
| INT8_per_channel_sym | Q_W_plus_Delta16_probe_refit_scales | 0.036014 | 0.009140 | 0.011919 | 0.152578 | 2017972 |
| INT8_per_channel_sym | frozen_Q_W_plus_Delta16_qlora_unmerged_adapter | 0.035749 | 0.009145 | 0.012059 | 0.153861 | 2169470 |
| INT4_group64_sym | W_plus_Delta32_fp32_reference | 0.000000 | 0.000000 | 0.011899 | 0.155839 | 7886932 |
| INT4_group64_sym | W_plus_Delta16_cast_only_fp32_base_control | 0.000060 | 0.000000 | 0.011912 | 0.155821 | 8038430 |
| INT4_group64_sym | Q_W_unedited_quantization_drift_only | 0.187415 | 0.430607 | 0.000000 | 0.000000 | 1078934 |
| INT4_group64_sym | Q_W_plus_zero_idempotence_control | 0.187415 | 0.430607 | 0.000000 | 0.000000 | 1078934 |
| INT4_group64_sym | Q_W_plus_Delta16_fixed_scales | 0.187773 | 0.473371 | -0.003339 | 0.030471 | 1078934 |
| INT4_group64_sym | Q_W_plus_Delta16_probe_refit_scales | 0.644154 | 1.563328 | -0.459661 | 0.609018 | 1078934 |
| INT4_group64_sym | frozen_Q_W_plus_Delta16_qlora_unmerged_adapter | 0.600559 | 1.364436 | -0.414465 | 0.566029 | 1230432 |

### panel_c2_v2_cross_task_vision_representation_and_retrieval (`CROSS_TASK_REPRESENTATION_AND_RETRIEVAL` · `bootstrap=True`)

#### 7-Scheme `FP64 DGEMM` Cross-Precision Retrieval

| Scheme | Byte Ratio | CodeMatch | ProbeX | ProbeX_perm | DSProbe | Theta_Hnorm | MUAT_behav | MUAT_perm |
|---|---|---|---|---|---|---|---|---|
| FP32 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| BF16 | 2.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| INT8_per_channel_sym | 3.9076 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| INT8_group64_sym | 3.8407 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| INT4_group64_sym | 7.3162 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| NF4_group64 | 7.3162 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| INT2_group64 | 13.3615 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 |

#### Multi-Layer (`Trunk + Head`) 7-Arm Post-Edit Stability

| Scheme | Arm | Effect Gap TV | KL vs FP32 | Target Gain TV | Prot Drift TV | Total Bytes |
|---|---|---|---|---|---|---|
| INT8_per_channel_sym | W_plus_Delta32_fp32_reference | 0.000000 | 0.000000 | 0.325026 | 0.408497 | 6083724 |
| INT8_per_channel_sym | W_plus_Delta16_cast_only_fp32_base_control | 0.000043 | 0.000000 | 0.325032 | 0.408495 | 7269522 |
| INT8_per_channel_sym | Q_W_unedited_quantization_drift_only | 0.438384 | 0.517527 | 0.000000 | 0.000000 | 1556900 |
| INT8_per_channel_sym | Q_W_plus_zero_idempotence_control | 0.438384 | 0.517527 | 0.000000 | 0.000000 | 1556900 |
| INT8_per_channel_sym | Q_W_plus_Delta16_fixed_scales | 0.284525 | 0.236900 | 0.134288 | 0.152356 | 1556900 |
| INT8_per_channel_sym | Q_W_plus_Delta16_probe_refit_scales | 0.057998 | 0.015088 | 0.306370 | 0.404770 | 1556900 |
| INT8_per_channel_sym | frozen_Q_W_plus_Delta16_qlora_unmerged_adapter | 0.058612 | 0.015385 | 0.306047 | 0.404635 | 2742698 |
| INT4_group64_sym | W_plus_Delta32_fp32_reference | 0.000000 | 0.000000 | 0.325026 | 0.408497 | 6083724 |
| INT4_group64_sym | W_plus_Delta16_cast_only_fp32_base_control | 0.000043 | 0.000000 | 0.325032 | 0.408495 | 7269522 |
| INT4_group64_sym | Q_W_unedited_quantization_drift_only | 0.438384 | 0.517527 | 0.000000 | 0.000000 | 831544 |
| INT4_group64_sym | Q_W_plus_zero_idempotence_control | 0.438384 | 0.517527 | 0.000000 | 0.000000 | 831544 |
| INT4_group64_sym | Q_W_plus_Delta16_fixed_scales | 0.437714 | 0.516341 | 0.000699 | 0.004330 | 831544 |
| INT4_group64_sym | Q_W_plus_Delta16_probe_refit_scales | 0.433608 | 0.564941 | 0.008482 | 0.189903 | 831544 |
| INT4_group64_sym | frozen_Q_W_plus_Delta16_qlora_unmerged_adapter | 0.433940 | 0.571605 | 0.008332 | 0.195440 | 2017342 |
