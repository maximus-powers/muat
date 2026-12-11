# Real-HF Option A3 Stage 2 Development Pilot Report (`v1.2.4`: `P1 + P2 + P3`)

- **Released Source Commit:** `2b55b22f9dd815355c16e51b8f3a26ba443841d3`
- **Bound Manifest (`v1.2`) SHA-256:** `c7bb824e2e4e4e14e6c15505c51cac7230c9000c657f6c0e7cdf07ed174427a2`
- **Preserved Pre-Scores:** `v1.2.1 = e769fead6db20b27186b1f9851a2263227dfa8890ed51f5b2f3f2dfa92498aad`, `v1.2.2 = 0a1dc0ef66290704ea20c3090444f4eaafed098feff626de35d3a32834d5feb3`, `v1.2.3 = 9456e26345c9a84d569ef707a9f376180e2767ac985bdc2bf72fa31dbb13306b`
- **Active Pre-Score (`v1.2.4`) SHA-256:** `9cbe5ea814e6b26bc586054314adb42f080623860b137eadedcf9b1f884df54a`
- **Canonical Pilot Receipt JSON SHA-256:** `e08409af12aa495344d4452954a53d27702ffc87ec0f529869b2013eda6f27b2` ([real_hf_pilot_v1_2_results.json](real_hf_pilot_v1_2_results.json))
- **Modal App ID:** `ap-oP2K2ZfxzcOJIRSIyazHXY` (Vision L4 `292.164s`, Text L4 `161.715s`)
- **Escrow & Option-A3 Audit:** `sealed_test_looks_executed = 0`, `sub_1m_bucket_gpu_rows_executed = 0`, `quarantined_branch9_forwards_executed = 0`, `hard_unique_param_ceiling = 10,000,000`

## 1. `Sub-Experiment P1`: Scheduled `9`-Branch Author-Disjoint `dev_val` Results & Fixed-Denominator Stage-3 Gate

- **Fixed `9`-Branch Stage-3 Promotion Verdict (`STAGE_3_NOT_EARNED`):** **`0 / 9` (`0.00%`)** qualifying wins at common `P = 256` (`stage3_5m_10m_expansion_earned = False`; descriptive child-fidelity rate across all `7` feasible `dev_val` branches: **`0 / 7` = `0.00%`**). Branch 3 (`omaralshareef/beans-image-classifier`, `261 < 384`) and Branch 9 (`bsu-slim/electra-tiny -> anhleHGF/tiny-electra-sst2-distilled`, `QUARANTINED_PARENT_NATIVE_FULL_MODULE_STRICT_LOAD_FAILED`, `6,341,690 <= 10M` distinct storage elements in `ap-uORKIxlnY9wMaDDNfv41Px`, `0` forwards) are `N/A`; Branch 6 (`xuancoblab2023/tiny-bert-sst2-distilled`, declared `0=negative/1=positive`, observed `25/51` on `D_fit_stop`) is retained for descriptive child fidelity with chance-level native recovery flagged and excluded from qualifying promotion wins.
- **Physical Train/Audit Separation & Disjoint Protection Evaluation:** Stage A (`fit_and_admit_p1_branch_pre_audit`) fits all edits on `P_probe + D_fit + D_prot_fit` (`64` rows) with `0` `D_audit` or `D_prot_eval` inputs and zero empirical Hungarian remapping; Stage B (`score_admitted_p1_branch_on_audit`) scores admitted branches on disjoint `D_audit` and held-out `D_prot_eval` (`64` rows) with verified pre/post tensor SHA-256 invariance.
- **Preserved Aborted L4 Dispatches Disclosure (`ap-eRSzlU0aHCaL6xcQTYgPbN`, `ap-LG7kP9MVB05adGWtrMncEk`, & `ap-I4TeCP8d7QugPqfQ0sYJVO`):** All three `$1.169167` reservations are retained in full (`0` scores emitted/viewed and `0` sealed looks across all three). In `ap-eRSzlU0aHCaL6xcQTYgPbN`, `text` raised `AttributeError: 'BertForPreTrainingOutput' object has no attribute 'ndim'` on `train_cal` `lindeberg` (`~74s`). In `ap-LG7kP9MVB05adGWtrMncEk`, Vision `train_cal` Branch 1 (`evalstate/food101-mobilenet-demo`) forwarded `1,152` combined inputs (including `384` `D_audit` inputs) prior to raising at `D_fit_stop` (`0.0000 <= 0.0099`, `0` Vision `dev_val` branches reached). In `ap-I4TeCP8d7QugPqfQ0sYJVO`, Vision completed `evalstate` (`0` `D_audit` forwards), `rajkr`, `FraunhoferIOSB`, `neghani`, and `Saeid` `P1`/`P3-7arm` before raising `ValueError: P2 requires >= 60 classes for 10x6 groups, got 0` on `Saeid` PEFT sidecar `num_labels=0` (`~238s`; concurrent Text worker reach `UNKNOWN_NO_RETURNED_USAGE_RECORD`).
- **Author-Cluster `95%` Bootstrap KL Gain (`min(ParentCal, HeadOnly) - MUAT` over `7` Feasible Dev Branches):** mean **`-0.2562` nats**, one-sided `95%` LCB **`-0.4043` nats** (cumulative Real-HF spend **`$4.7442`** under `$5.55` pilot / `$12.00` Real-HF allowance).
- **Provenance & Class-Support Disclosure:** Raw behavioral child fidelity (`KL`, `TV`, `Top-1 Agreement`, `Disagreement Acc`) is kept distinct from labeled native task recovery (`NLL`, `Top-1 Acc`). Multi-class children exhibiting concentrated predicted class support on `D_fit` without documented subset training cards carry `OBSERVED_LIMITED_CLASS_SUPPORT` alongside `UNCONFIRMED_UPSTREAM_SPLIT_UNSEALED_FEASIBILITY_ONLY`.

| Idx | Dev Child Repo | Bucket | Child N | Grid Status | ParentCal KL | HeadOnly KL | MUAT-LF KL | BalLoRA KL | AdamLoRA KL | Disagree Acc | Prot KL | Desc Win | Qual Win |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `Saeid/mobilevit-x-small-finetuned-lora-food101` | `1M_to_5M` | 1,971,733 | `ELIGIBLE_PRIMARY_GRID` | 0.6372 | 0.2566 | 0.5397 | 0.6053 | 0.2049 | 0.5768 | 0.3081 | FAIL | FAIL |
| 2 | `lakshyaM/convnextv2_femto_food101` | `1M_to_5M` | 4,887,125 | `ELIGIBLE_PRIMARY_GRID` | 2.6739 | 0.7216 | 1.3518 | 1.5825 | 0.6851 | 0.3683 | 0.0896 | FAIL | FAIL |
| 3 | `omaralshareef/beans-image-classifier` | `1M_to_5M` | 1,520,931 | `N/A_INFEASIBLE_UPSTREAM_SPLIT_261_LT_384_COUNTS_AS_NON_WIN_IN_9_DENOMINATOR` | N/A | N/A | N/A | N/A | N/A | N/A | N/A | FAIL | FAIL |
| 4 | `Tr13/my_awesome_food_model` | `5M_to_10M` | 5,002,373 | `ELIGIBLE_PRIMARY_GRID` | 3.4729 | 0.9701 | 1.4694 | 1.5614 | 0.9689 | 0.4011 | 0.7684 | FAIL | FAIL |
| 5 | `gabrielganan/efficientnet_b1-food101` | `5M_to_10M` | 6,642,565 | `ELIGIBLE_PRIMARY_GRID` | 3.6544 | 0.5321 | 0.8368 | 1.1450 | 0.6058 | 0.5890 | 0.2637 | FAIL | FAIL |
| 6 | `xuancoblab2023/tiny-bert-sst2-distilled` | `1M_to_5M` | 4,386,178 | `DESCRIPTIVE_ONLY_FAILED_ABOVE_CHANCE_DFIT_STOP` | 1.1210 | 0.0255 | 0.0269 | 0.0269 | 0.7325 | 0.7840 | 0.0020 | FAIL | FAIL |
| 7 | `gokulsrinivasagan/bert_uncased_L-4_H-128_A-2_mnli` | `1M_to_5M` | 4,782,851 | `ELIGIBLE_PRIMARY_GRID` | 1.6954 | 1.4255 | 1.4959 | 1.4959 | 1.7547 | 0.2065 | 0.0043 | FAIL | FAIL |
| 8 | `EphAsad/IllaryiaStories-1M` | `1M_to_5M` | 3,745,984 | `ELIGIBLE_PRIMARY_GRID` | 0.1456 | 0.1528 | 0.1686 | 0.1501 | 2.2672 | 0.2969 | 0.0948 | FAIL | FAIL |
| 9 | `anhleHGF/tiny-electra-sst2-distilled` | `5M_to_10M` | 5,741,354 | `QUARANTINED_PARENT_NATIVE_FULL_MODULE_STRICT_LOAD_FAILED` | N/A | N/A | N/A | N/A | N/A | N/A | N/A | FAIL | FAIL |

## 2. `Sub-Experiment P1`: `train_cal` (`6/7` Effective Cohort + `evalstate` Negative Control), Descriptive Series (`0` Sealed Looks), & `Regime W`

- **Effective `train_cal` Cohort:** `6 / 7` active branches (`evalstate/food101-mobilenet-demo` predicted class `6` on all observed `D_fit` rows and is retained strictly as `NEGATIVE_CONTROL_CONSTANT_ON_OBSERVED_DFIT_EXCLUDED_FROM_FIT_AND_AUDIT` with **`0` `D_audit` forwards**).
- `matthieulel` ConvNeXtV2 (`Atto`/`Femto`; `Pico` kept at `0` sealed looks) and `gokuls` BERT (`L-4`/`L-6`/`L-8` + `L-2_H-256`; `L-12_H-128` kept at `0` sealed looks) are reported purely descriptively and excluded from lineage bootstrap.

| Role | Child Repo | Bucket | Child N | ParentCal KL | MUAT-LF KL | Theta-H KL | SVD-Match KL | UQuant KL | Codec Bytes |
|---|---|---|---|---|---|---|---|---|---|
| `train_cal` | `evalstate/food101-mobilenet-demo` | `1M_to_5M` | 1,621,381 | N/A | N/A | N/A | N/A | N/A | N/A |
| `train_cal` | `rajkr/mobilenet-v2-food101` | `1M_to_5M` | 2,353,253 | 3.8215 | 0.7383 | 0.0035 | 0.9315 | 0.3575 | 22,298 |
| `train_cal` | `FraunhoferIOSB/convnextv2-atto-1k-224-finetuned-gtsrb` | `1M_to_5M` | 3,401,203 | 1.9710 | 2.1847 | 1.6459 | 2.1772 | 0.0027 | 5,894 |
| `train_cal` | `neghani/plantvillage-mobilenetv2` | `1M_to_5M` | 2,272,550 | 1.9983 | 1.1518 | 1.3666 | 0.5333 | 0.0001 | 21,164 |
| `train_cal` | `lindeberg/tiny-bert-sst2-distilled` | `1M_to_5M` | 4,386,178 | 0.9469 | 0.8360 | 0.0000 | 0.0000 | 0.0000 | 524 |
| `train_cal` | `marklkelly/bert-tiny-injection-detector` | `1M_to_5M` | 4,386,178 | 0.3773 | 0.5121 | 0.0000 | 0.0000 | 0.0000 | 524 |
| `train_cal` | `SystemAdmin123/TinyLLama-v0` | `1M_to_5M` | 4,621,376 | 0.7994 | 0.3510 | 0.0000 | 0.0001 | 0.0001 | 577,024 |
| `descriptive_series` | `matthieulel/convnextv2-atto-1k-224-galaxy10-decals-full-v2` | `1M_to_5M` | 3,390,610 | 1.4427 | 2.9455 | 0.0145 | 0.0471 | 0.0000 | 5,300 |
| `descriptive_series` | `matthieulel/convnextv2-femto-1k-224-galaxy10-decals-full-v2` | `1M_to_5M` | 4,852,090 | 1.3810 | 2.6513 | 0.0320 | 0.0826 | 0.0000 | 6,324 |
| `descriptive_series` | `gokuls/bert_uncased_L-4_H-128_A-2_emotion` | `1M_to_5M` | 4,783,238 | 1.5584 | 1.9537 | 0.0000 | 0.0000 | 0.0000 | 1,620 |
| `descriptive_series` | `gokuls/bert_uncased_L-6_H-128_A-2_emotion` | `5M_to_10M` | 5,179,782 | 1.6336 | 2.1178 | 0.0000 | 0.0000 | 0.0000 | 1,620 |
| `descriptive_series` | `gokuls/bert_uncased_L-8_H-128_A-2_emotion` | `5M_to_10M` | 5,576,326 | 1.6074 | 2.0798 | 0.0000 | 0.0000 | 0.0000 | 1,620 |
| `descriptive_series` | `gokuls/bert_uncased_L-2_H-256_A-4_emotion` | `5M_to_10M` | 9,592,582 | 2.2501 | 4.9321 | 0.0000 | 0.0000 | 0.0000 | 3,156 |

## 3. `Sub-Experiment P2`: `1M-5M` Ground-Truth-Routed Sparse (`B = 1`) to Zero-Shot Dense (`B in {2, 4, 6, 8, 10}`) Superposition

- **Ground-Truth Group Routing & Stratified Disjoint Banks:** `t = pi_s(y_true)` uses identical frozen signed permutations across roots (`+1` pairwise swap, `-1` cyclic `+2 mod 6`); changed subset is predeclared `t != argmax(p_0)` (gain `0.75*(1 - p_0[t]) >= 0.375`), collisions `t == argmax(p_0)` are recorded without substitute classes, and student/probe inference consumes unlabeled inputs only. Food-101 uses stratified disjoint `D_qual = 192` (`10 x 15 + 42` external), registered `D_eval = 384` (`10 x 30 + 84` external), disjoint `D_prot_fit = 64` (zero `h_evl` nullspace rows), and pinned `D_patch_parents = 96`; `MASSIVE` uses verified `SetFit/amazon_massive_intent_en-US` `60`-intent bijection. Realized-`B` claims apply strictly to `D_qual`-qualified functions.
- **`rajkr/mobilenet-v2-food101` (`N = 2,353,253`, `d = 1280`):** `D_qual` passed **`0/50`** (identity baseline `0.0000`); parent-centered distinct-group principal angle **`82.08` deg** (`95%` CI `[80.6633, 83.4239]`, isotropic null `77.55` deg); `50/50` patch-conflict nonadditivity TV **`0.1212`** (compiled zero-shot TV **`0.1523`**).
- **`Saeid/mobilevit-x-small-finetuned-lora-food101` (`N = 1,971,733`, `d = 384`):** `D_qual` passed **`0/50`** (identity baseline `0.0000`); parent-centered distinct-group principal angle **`80.19` deg** (`95%` CI `[78.5455, 81.6918]`, isotropic null `77.55` deg); `50/50` patch-conflict nonadditivity TV **`0.0923`** (compiled zero-shot TV **`0.0157`**).
- **`gokuls/bert_uncased_L-4_H-128_A-2_massive` (`N = 4,790,204`, `d = 128`):** `D_qual` passed **`18/50`** (identity baseline `0.0000`); parent-centered distinct-group principal angle **`82.88` deg** (`95%` CI `[82.1455, 83.554]`, isotropic null `77.55` deg); `50/50` patch-conflict nonadditivity TV **`0.1332`** (compiled zero-shot TV **`0.0811`**).

| 1M-5M Root | d_act | B | Subsets | Funcs | D_qual Pass | dz=4 P160 TV | dz=16 P160 TV | dz=16 P32B TV | Qual dz=16 P32B TV | dsub=8 TV | dsub=16 TV | dsub=32 TV |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `rajkr/mobilenet-v2-food101` | 1280 | 1 | 10 | 20 | 0 | 0.0393 | 0.0233 | 0.0255 | N/A | 0.0376 | 0.0373 | 0.0369 |
| `rajkr/mobilenet-v2-food101` | 1280 | 2 | 6 | 6 | 0 | 0.0627 | 0.0588 | 0.1069 | N/A | 0.0654 | 0.0652 | 0.0651 |
| `rajkr/mobilenet-v2-food101` | 1280 | 4 | 6 | 6 | 0 | 0.1250 | 0.1389 | 0.1209 | N/A | 0.1037 | 0.1037 | 0.1044 |
| `rajkr/mobilenet-v2-food101` | 1280 | 6 | 6 | 6 | 0 | 0.1325 | 0.1384 | 0.1245 | N/A | 0.1451 | 0.1438 | 0.1446 |
| `rajkr/mobilenet-v2-food101` | 1280 | 8 | 6 | 6 | 0 | 0.1795 | 0.1731 | 0.1646 | N/A | 0.1748 | 0.1743 | 0.1735 |
| `rajkr/mobilenet-v2-food101` | 1280 | 10 | 1 | 6 | 0 | 0.1962 | 0.2171 | 0.1835 | N/A | 0.2015 | 0.1996 | 0.2007 |
| `Saeid/mobilevit-x-small-finetuned-lora-food101` | 384 | 1 | 10 | 20 | 0 | 0.0414 | 0.0110 | 0.0117 | N/A | 0.0423 | 0.0405 | 0.0390 |
| `Saeid/mobilevit-x-small-finetuned-lora-food101` | 384 | 2 | 6 | 6 | 0 | 0.0504 | 0.0312 | 0.0330 | N/A | 0.0531 | 0.0509 | 0.0489 |
| `Saeid/mobilevit-x-small-finetuned-lora-food101` | 384 | 4 | 6 | 6 | 0 | 0.0326 | 0.0269 | 0.0270 | N/A | 0.0345 | 0.0301 | 0.0284 |
| `Saeid/mobilevit-x-small-finetuned-lora-food101` | 384 | 6 | 6 | 6 | 0 | 0.0407 | 0.0349 | 0.0350 | N/A | 0.0475 | 0.0430 | 0.0414 |
| `Saeid/mobilevit-x-small-finetuned-lora-food101` | 384 | 8 | 6 | 6 | 0 | 0.0703 | 0.0578 | 0.0576 | N/A | 0.0775 | 0.0711 | 0.0692 |
| `Saeid/mobilevit-x-small-finetuned-lora-food101` | 384 | 10 | 1 | 6 | 0 | 0.1043 | 0.0834 | 0.0831 | N/A | 0.1116 | 0.1056 | 0.1021 |
| `gokuls/bert_uncased_L-4_H-128_A-2_massive` | 128 | 1 | 10 | 20 | 15 | 0.0758 | 0.0293 | 0.0294 | 0.0293 | 0.0800 | 0.0779 | 0.0588 |
| `gokuls/bert_uncased_L-4_H-128_A-2_massive` | 128 | 2 | 6 | 6 | 3 | 0.1237 | 0.0602 | 0.0603 | 0.0696 | 0.1165 | 0.1104 | 0.0768 |
| `gokuls/bert_uncased_L-4_H-128_A-2_massive` | 128 | 4 | 6 | 6 | 0 | 0.1669 | 0.1011 | 0.1017 | N/A | 0.1701 | 0.1630 | 0.1250 |
| `gokuls/bert_uncased_L-4_H-128_A-2_massive` | 128 | 6 | 6 | 6 | 0 | 0.1680 | 0.1352 | 0.1359 | N/A | 0.1690 | 0.1640 | 0.1249 |
| `gokuls/bert_uncased_L-4_H-128_A-2_massive` | 128 | 8 | 6 | 6 | 0 | 0.2506 | 0.1869 | 0.1875 | N/A | 0.2530 | 0.2445 | 0.1822 |
| `gokuls/bert_uncased_L-4_H-128_A-2_massive` | 128 | 10 | 1 | 6 | 0 | 0.3642 | 0.2333 | 0.2358 | N/A | 0.3683 | 0.3506 | 0.2553 |

## 4. `Sub-Experiment P3`: Scoped Head-Only Within-Root Quantization Diagnostic (`3 x 4` Grid) & Tie-Aware Multi-Candidate Galleries

- **Diagnostic Scope Boundary:** The `3 x 4` grid quantizes constructed head deltas over shared root trunk activations within a root (`endpoint_scope = HEAD_ONLY_WITHIN_ROOT_CONSTRUCTED_DELTA_DIAGNOSTIC`; **`registered_author_heldout_full_subject_efficiency_endpoint = UNMEASURED_IN_STAGE2_DIAGNOSTIC`**; `TRAINING_EFFICIENCY_CONFIRMED` is suppressed). `train_INT8_subjects_only` and `train_INT4_subjects_only` execute `0` `FP32` head forwards/targets during meta-training.
- **Disjoint Probe Views & All-Candidate Tie-Aware Lookup:** Gallery behavioral signatures (`96` probe rows) and query behavioral signatures (`96` disjoint probe rows) share zero identical signature tensors, and known-quantizer code-match / cosine retrieval evaluate all gallery candidates with `1 / k` collision/tie credit.

| Gallery | Train Arm | Meta Prec | FP32 Fwds | Wall ms | Byte Ratio | Unseen TV | TV UCB95 | KL UCB95 | Ret Top1 | Ret LCB95 | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `G3_p2_mobilenet_v2_50ckpt_identical_shape_101way` | `train_FP32_subjects` | `meta_FP32` | 20 | 448.7 | 1.00x | 0.1368 | 0.0000 | 0.0000 | 0.3333 | 0.0000 | `FP32_HEAD_DIAGNOSTIC_REFERENCE` |
| `G3_p2_mobilenet_v2_50ckpt_identical_shape_101way` | `train_FP32_subjects` | `meta_BF16` | 20 | 448.7 | 1.00x | 0.1368 | 0.0000 | -0.0000 | 0.3333 | 0.0000 | `HEAD_ONLY_WITHIN_ROOT_NON_INFERIOR_DIAGNOSTIC` |
| `G3_p2_mobilenet_v2_50ckpt_identical_shape_101way` | `train_FP32_subjects` | `meta_INT8_per_channel` | 20 | 448.7 | 1.00x | 0.1368 | 0.0000 | -0.0001 | 0.3333 | 0.0000 | `HEAD_ONLY_WITHIN_ROOT_NON_INFERIOR_DIAGNOSTIC` |
| `G3_p2_mobilenet_v2_50ckpt_identical_shape_101way` | `train_FP32_subjects` | `meta_INT4_group64` | 20 | 448.7 | 1.00x | 0.1374 | 0.0008 | -0.0001 | 0.3000 | -0.1000 | `HEAD_ONLY_NON_INFERIORITY_FAIL` |
| `G3_p2_mobilenet_v2_50ckpt_identical_shape_101way` | `train_INT8_subjects_only` | `meta_FP32` | 0 | 487.2 | 3.99x | 0.1370 | 0.0006 | 0.0025 | 0.2667 | -0.1667 | `HEAD_ONLY_NON_INFERIORITY_FAIL` |
| `G3_p2_mobilenet_v2_50ckpt_identical_shape_101way` | `train_INT8_subjects_only` | `meta_BF16` | 0 | 487.2 | 3.99x | 0.1370 | 0.0006 | 0.0025 | 0.2667 | -0.1667 | `HEAD_ONLY_NON_INFERIORITY_FAIL` |
| `G3_p2_mobilenet_v2_50ckpt_identical_shape_101way` | `train_INT8_subjects_only` | `meta_INT8_per_channel` | 0 | 487.2 | 3.99x | 0.1370 | 0.0006 | 0.0025 | 0.2667 | -0.1667 | `HEAD_ONLY_NON_INFERIORITY_FAIL` |
| `G3_p2_mobilenet_v2_50ckpt_identical_shape_101way` | `train_INT8_subjects_only` | `meta_INT4_group64` | 0 | 487.2 | 3.99x | 0.1386 | 0.0022 | 0.0033 | 0.2667 | -0.1667 | `HEAD_ONLY_NON_INFERIORITY_FAIL` |
| `G3_p2_mobilenet_v2_50ckpt_identical_shape_101way` | `train_INT4_subjects_only` | `meta_FP32` | 0 | 267.2 | 7.51x | 0.1352 | 0.0005 | 0.0016 | 0.2667 | -0.1667 | `HEAD_ONLY_NON_INFERIORITY_FAIL` |
| `G3_p2_mobilenet_v2_50ckpt_identical_shape_101way` | `train_INT4_subjects_only` | `meta_BF16` | 0 | 267.2 | 7.51x | 0.1352 | 0.0005 | 0.0016 | 0.2667 | -0.1667 | `HEAD_ONLY_NON_INFERIORITY_FAIL` |
| `G3_p2_mobilenet_v2_50ckpt_identical_shape_101way` | `train_INT4_subjects_only` | `meta_INT8_per_channel` | 0 | 267.2 | 7.51x | 0.1352 | 0.0005 | 0.0016 | 0.2667 | -0.1667 | `HEAD_ONLY_NON_INFERIORITY_FAIL` |
| `G3_p2_mobilenet_v2_50ckpt_identical_shape_101way` | `train_INT4_subjects_only` | `meta_INT4_group64` | 0 | 267.2 | 7.51x | 0.1354 | 0.0006 | -0.0008 | 0.3000 | -0.1667 | `HEAD_ONLY_NON_INFERIORITY_FAIL` |
| `G2_p2_mobilevit_xs_50ckpt_identical_shape_101way` | `train_FP32_subjects` | `meta_FP32` | 20 | 131.1 | 1.00x | 0.0488 | 0.0000 | 0.0000 | 0.5667 | 0.0000 | `FP32_HEAD_DIAGNOSTIC_REFERENCE` |
| `G2_p2_mobilevit_xs_50ckpt_identical_shape_101way` | `train_FP32_subjects` | `meta_BF16` | 20 | 131.1 | 1.00x | 0.0488 | 0.0000 | 0.0000 | 0.5667 | 0.0000 | `HEAD_ONLY_WITHIN_ROOT_NON_INFERIOR_DIAGNOSTIC` |
| `G2_p2_mobilevit_xs_50ckpt_identical_shape_101way` | `train_FP32_subjects` | `meta_INT8_per_channel` | 20 | 131.1 | 1.00x | 0.0488 | 0.0000 | 0.0000 | 0.5667 | 0.0000 | `HEAD_ONLY_WITHIN_ROOT_NON_INFERIOR_DIAGNOSTIC` |
| `G2_p2_mobilevit_xs_50ckpt_identical_shape_101way` | `train_FP32_subjects` | `meta_INT4_group64` | 20 | 131.1 | 1.00x | 0.0497 | 0.0014 | 0.0002 | 0.5667 | 0.0000 | `HEAD_ONLY_WITHIN_ROOT_NON_INFERIOR_DIAGNOSTIC` |
| `G2_p2_mobilevit_xs_50ckpt_identical_shape_101way` | `train_INT8_subjects_only` | `meta_FP32` | 0 | 137.1 | 3.97x | 0.0489 | 0.0001 | -0.0000 | 0.5000 | -0.1333 | `HEAD_ONLY_NON_INFERIORITY_FAIL` |
| `G2_p2_mobilevit_xs_50ckpt_identical_shape_101way` | `train_INT8_subjects_only` | `meta_BF16` | 0 | 137.1 | 3.97x | 0.0489 | 0.0001 | -0.0000 | 0.5000 | -0.1333 | `HEAD_ONLY_NON_INFERIORITY_FAIL` |
| `G2_p2_mobilevit_xs_50ckpt_identical_shape_101way` | `train_INT8_subjects_only` | `meta_INT8_per_channel` | 0 | 137.1 | 3.97x | 0.0488 | 0.0001 | -0.0000 | 0.5000 | -0.1333 | `HEAD_ONLY_NON_INFERIORITY_FAIL` |
| `G2_p2_mobilevit_xs_50ckpt_identical_shape_101way` | `train_INT8_subjects_only` | `meta_INT4_group64` | 0 | 137.1 | 3.97x | 0.0495 | 0.0011 | 0.0002 | 0.5000 | -0.1333 | `HEAD_ONLY_NON_INFERIORITY_FAIL` |
| `G2_p2_mobilevit_xs_50ckpt_identical_shape_101way` | `train_INT4_subjects_only` | `meta_FP32` | 0 | 142.4 | 7.48x | 0.0499 | 0.0015 | 0.0049 | 0.6667 | -0.0333 | `HEAD_ONLY_NON_INFERIORITY_FAIL` |
| `G2_p2_mobilevit_xs_50ckpt_identical_shape_101way` | `train_INT4_subjects_only` | `meta_BF16` | 0 | 142.4 | 7.48x | 0.0499 | 0.0015 | 0.0049 | 0.6667 | -0.0333 | `HEAD_ONLY_NON_INFERIORITY_FAIL` |
| `G2_p2_mobilevit_xs_50ckpt_identical_shape_101way` | `train_INT4_subjects_only` | `meta_INT8_per_channel` | 0 | 142.4 | 7.48x | 0.0499 | 0.0015 | 0.0049 | 0.6667 | -0.0333 | `HEAD_ONLY_NON_INFERIORITY_FAIL` |
| `G2_p2_mobilevit_xs_50ckpt_identical_shape_101way` | `train_INT4_subjects_only` | `meta_INT4_group64` | 0 | 142.4 | 7.48x | 0.0506 | 0.0023 | 0.0050 | 0.6667 | -0.0333 | `HEAD_ONLY_NON_INFERIORITY_FAIL` |
| `G_text_massive_50ckpt_identical_shape_60way` | `train_FP32_subjects` | `meta_FP32` | 20 | 185.8 | 1.00x | 0.2082 | 0.0000 | 0.0000 | 0.8000 | 0.0000 | `FP32_HEAD_DIAGNOSTIC_REFERENCE` |
| `G_text_massive_50ckpt_identical_shape_60way` | `train_FP32_subjects` | `meta_BF16` | 20 | 185.8 | 1.00x | 0.2083 | 0.0001 | 0.0001 | 0.8000 | 0.0000 | `HEAD_ONLY_WITHIN_ROOT_NON_INFERIOR_DIAGNOSTIC` |
| `G_text_massive_50ckpt_identical_shape_60way` | `train_FP32_subjects` | `meta_INT8_per_channel` | 20 | 185.8 | 1.00x | 0.2082 | 0.0000 | 0.0001 | 0.8000 | 0.0000 | `HEAD_ONLY_WITHIN_ROOT_NON_INFERIOR_DIAGNOSTIC` |
| `G_text_massive_50ckpt_identical_shape_60way` | `train_FP32_subjects` | `meta_INT4_group64` | 20 | 185.8 | 1.00x | 0.2143 | 0.0069 | 0.0042 | 0.8000 | 0.0000 | `HEAD_ONLY_WITHIN_ROOT_NON_INFERIOR_DIAGNOSTIC` |
| `G_text_massive_50ckpt_identical_shape_60way` | `train_INT8_subjects_only` | `meta_FP32` | 0 | 358.0 | 3.91x | 0.2085 | 0.0008 | 0.0031 | 0.8000 | 0.0000 | `HEAD_ONLY_STORAGE_COMPRESSION_DIAGNOSTIC` |
| `G_text_massive_50ckpt_identical_shape_60way` | `train_INT8_subjects_only` | `meta_BF16` | 0 | 358.0 | 3.91x | 0.2085 | 0.0007 | 0.0031 | 0.8000 | 0.0000 | `HEAD_ONLY_STORAGE_COMPRESSION_DIAGNOSTIC` |
| `G_text_massive_50ckpt_identical_shape_60way` | `train_INT8_subjects_only` | `meta_INT8_per_channel` | 0 | 358.0 | 3.91x | 0.2084 | 0.0007 | 0.0031 | 0.8000 | 0.0000 | `HEAD_ONLY_STORAGE_COMPRESSION_DIAGNOSTIC` |
| `G_text_massive_50ckpt_identical_shape_60way` | `train_INT8_subjects_only` | `meta_INT4_group64` | 0 | 358.0 | 3.91x | 0.2117 | 0.0048 | 0.0065 | 0.8000 | 0.0000 | `HEAD_ONLY_STORAGE_COMPRESSION_DIAGNOSTIC` |
| `G_text_massive_50ckpt_identical_shape_60way` | `train_INT4_subjects_only` | `meta_FP32` | 0 | 134.0 | 7.37x | 0.2142 | 0.0104 | 0.0412 | 0.8000 | -0.1000 | `HEAD_ONLY_NON_INFERIORITY_FAIL` |
| `G_text_massive_50ckpt_identical_shape_60way` | `train_INT4_subjects_only` | `meta_BF16` | 0 | 134.0 | 7.37x | 0.2142 | 0.0103 | 0.0411 | 0.8000 | -0.1000 | `HEAD_ONLY_NON_INFERIORITY_FAIL` |
| `G_text_massive_50ckpt_identical_shape_60way` | `train_INT4_subjects_only` | `meta_INT8_per_channel` | 0 | 134.0 | 7.37x | 0.2143 | 0.0104 | 0.0412 | 0.8000 | -0.1000 | `HEAD_ONLY_NON_INFERIORITY_FAIL` |
| `G_text_massive_50ckpt_identical_shape_60way` | `train_INT4_subjects_only` | `meta_INT4_group64` | 0 | 134.0 | 7.37x | 0.2182 | 0.0144 | 0.0495 | 0.7667 | -0.1667 | `HEAD_ONLY_NON_INFERIORITY_FAIL` |

### Multi-Candidate Cross-Precision Retrieval & Known-Quantizer Code-Match Baseline (`Wave-7 #75`)

| Gallery | Scheme | Chance | Code-Match Top1 | ProbeX Top1 | MUAT Probe Top1 | kNN-3 Overlap | Func TV |
|---|---|---|---|---|---|---|---|
| `G3_p2_mobilenet_v2_50ckpt_identical_shape_101way` | `FP32` | 0.0200 | 1.0000 | 1.0000 | 0.2000 | 0.3333 | 0.0000 |
| `G3_p2_mobilenet_v2_50ckpt_identical_shape_101way` | `BF16` | 0.0200 | 1.0000 | 1.0000 | 0.2000 | 0.3333 | 0.0008 |
| `G3_p2_mobilenet_v2_50ckpt_identical_shape_101way` | `INT8_per_channel_sym` | 0.0200 | 1.0000 | 1.0000 | 0.2000 | 0.3333 | 0.0046 |
| `G3_p2_mobilenet_v2_50ckpt_identical_shape_101way` | `INT8_group64_sym` | 0.0200 | 1.0000 | 1.0000 | 0.2333 | 0.3111 | 0.0034 |
| `G3_p2_mobilenet_v2_50ckpt_identical_shape_101way` | `INT4_group64_sym` | 0.0200 | 1.0000 | 1.0000 | 0.1000 | 0.2000 | 0.0628 |
| `G3_p2_mobilenet_v2_50ckpt_identical_shape_101way` | `NF4_group64` | 0.0200 | 1.0000 | 1.0000 | 0.1667 | 0.2778 | 0.0509 |
| `G3_p2_mobilenet_v2_50ckpt_identical_shape_101way` | `INT2_group64` | 0.0200 | 1.0000 | 1.0000 | 0.1000 | 0.2111 | 0.5916 |
| `G2_p2_mobilevit_xs_50ckpt_identical_shape_101way` | `FP32` | 0.0200 | 1.0000 | 1.0000 | 0.6000 | 0.5111 | 0.0000 |
| `G2_p2_mobilevit_xs_50ckpt_identical_shape_101way` | `BF16` | 0.0200 | 1.0000 | 1.0000 | 0.6000 | 0.5111 | 0.0005 |
| `G2_p2_mobilevit_xs_50ckpt_identical_shape_101way` | `INT8_per_channel_sym` | 0.0200 | 1.0000 | 1.0000 | 0.6000 | 0.5222 | 0.0055 |
| `G2_p2_mobilevit_xs_50ckpt_identical_shape_101way` | `INT8_group64_sym` | 0.0200 | 1.0000 | 1.0000 | 0.5667 | 0.4889 | 0.0038 |
| `G2_p2_mobilevit_xs_50ckpt_identical_shape_101way` | `INT4_group64_sym` | 0.0200 | 1.0000 | 1.0000 | 0.4333 | 0.5222 | 0.0666 |
| `G2_p2_mobilevit_xs_50ckpt_identical_shape_101way` | `NF4_group64` | 0.0200 | 1.0000 | 1.0000 | 0.4333 | 0.3556 | 0.0441 |
| `G2_p2_mobilevit_xs_50ckpt_identical_shape_101way` | `INT2_group64` | 0.0200 | 1.0000 | 1.0000 | 0.2333 | 0.4333 | 0.2243 |
| `G_text_massive_50ckpt_identical_shape_60way` | `FP32` | 0.0200 | 1.0000 | 1.0000 | 0.8000 | 0.5111 | 0.0000 |
| `G_text_massive_50ckpt_identical_shape_60way` | `BF16` | 0.0200 | 1.0000 | 1.0000 | 0.8000 | 0.5111 | 0.0010 |
| `G_text_massive_50ckpt_identical_shape_60way` | `INT8_per_channel_sym` | 0.0200 | 1.0000 | 1.0000 | 0.8000 | 0.5111 | 0.0057 |
| `G_text_massive_50ckpt_identical_shape_60way` | `INT8_group64_sym` | 0.0200 | 1.0000 | 1.0000 | 0.8000 | 0.5111 | 0.0051 |
| `G_text_massive_50ckpt_identical_shape_60way` | `INT4_group64_sym` | 0.0200 | 1.0000 | 1.0000 | 0.8000 | 0.5778 | 0.0920 |
| `G_text_massive_50ckpt_identical_shape_60way` | `NF4_group64` | 0.0200 | 1.0000 | 1.0000 | 0.8333 | 0.5222 | 0.0655 |
| `G_text_massive_50ckpt_identical_shape_60way` | `INT2_group64` | 0.0200 | 1.0000 | 1.0000 | 0.1667 | 0.1889 | 0.4498 |
