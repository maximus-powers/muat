# Lane-B Multi-Scale `B = 1..10` Behavioral Complexity Report (`v1.1`)

- **Results JSON (`v1.1`):** [multiscale_b10_results_v1_1.json](multiscale_b10_results_v1_1.json) · **SHA-256:** `343fe65f0353f3c766ff38e024540505f0690a1afa841e0e113d03f46731934a`
- **Bound Frozen Manifest (`v1.1`):** [multiscale_b10_complexity_manifest_v1_1.json](multiscale_b10_complexity_manifest_v1_1.json) · **SHA-256:** `9a21fc8ffc01528dbc19ac223934242beecd39b22ad614e8e2b7fc1e1c854aa8`
- **Modal App ID:** `ap-0TJ6eMZL96zr4r9MbQl6CZ` · **Sealed Test Looks:** `0`
- **Basis Rank Note:** `max_b1_basis_rank = 20` (`dz_32` status: `CLAMPED_AT_MAX_B1_BASIS_RANK_20`)

## 1. Nine-Root Multi-Scale Summary (`<= 34K` -> `1M-5M` -> `5M-10M`)

| Subject ID | Scale Rung | Dataset | Unique Params | d_act | D_qual Pass / 50 | Unsigned Angle Distinct (deg) | Signed Cos Opp-Sign | kNN Jaccard (k=1) | Conflict MUAT Adv TV |
|---|---|---|---|---|---|---|---|---|---|
| scale1_tf_34k_101way | Scale_1_LE_34K_Controlled_Anchor | synthetic_101class_relational_seq16 | 33917 | 40 | 50 | 84.28 | 0.8237 | 0.7079 | -0.0003 |
| Saeid__mobilevit-x-small-finetuned-lora-food101 | Scale_2_1M_to_5M_Real_HF | ethz/food101 | 1971733 | 384 | 0 | 80.13 | 0.3018 | 0.4901 | 0.0186 |
| rajkr__mobilenet-v2-food101 | Scale_2_1M_to_5M_Real_HF | ethz/food101 | 2353253 | 1280 | 0 | 79.23 | 0.3661 | 0.4321 | 0.1035 |
| gokuls__bert_uncased_L-4_H-128_A-2_massive | Scale_2_1M_to_5M_Real_HF | massive_en_60way | 4790204 | 128 | 2 | 74.24 | 0.6494 | 0.6626 | 0.0455 |
| Tr13__my_awesome_food_model | Scale_3_5M_to_10M_Real_HF | ethz/food101 | 5002373 | 640 | 0 | 78.30 | 0.2503 | 0.4002 | 0.0900 |
| gabrielganan__efficientnet_b1-food101 | Scale_3_5M_to_10M_Real_HF | ethz/food101 | 6642565 | 1280 | 0 | 81.67 | 0.3744 | 0.4911 | 0.0630 |
| gokuls__bert_uncased_L-6_H-128_A-2_massive | Scale_3_5M_to_10M_Real_HF | massive_en_60way | 5186748 | 128 | 3 | 74.07 | 0.7262 | 0.6957 | 0.0344 |
| gokuls__bert_uncased_L-8_H-128_A-2_massive | Scale_3_5M_to_10M_Real_HF | massive_en_60way | 5583292 | 128 | 7 | 80.82 | 0.6983 | 0.7108 | 0.0344 |
| gokuls__bert_uncased_L-2_H-256_A-4_massive | Scale_3_5M_to_10M_Real_HF | massive_en_60way | 9606460 | 256 | 19 | 84.86 | 0.6734 | 0.6833 | 0.0347 |

## 2. `B = 10` Latent Dimension & Fixed-Root `d_sub in (8, 12, 16, 24, 32)` Nullspace Ladder

| Subject ID | B=10 Qual / 6 | dz=4 Scaled TV | dz=10 Scaled TV | dz=16 Scaled TV | dz=20 Scaled TV | d_sub=8 Control TV | d_sub=12 TV | d_sub=16 TV | d_sub=24 TV | d_sub=32 TV |
|---|---|---|---|---|---|---|---|---|---|---|
| scale1_tf_34k_101way | 6 | 0.6607 | 0.4612 | 0.1968 | 0.0166 | 0.7740 | 0.6911 | 0.5773 | 0.3449 | 0.1968 |
| Saeid__mobilevit-x-small-finetuned-lora-food101 | 0 | 0.0401 | 0.0374 | 0.0353 | 0.0346 | 0.0419 | 0.0403 | 0.0390 | 0.0372 | 0.0360 |
| rajkr__mobilenet-v2-food101 | 0 | 0.0322 | 0.0322 | 0.0322 | 0.0321 | 0.0321 | 0.0320 | 0.0318 | 0.0309 | 0.0301 |
| gokuls__bert_uncased_L-4_H-128_A-2_massive | 0 | 0.5596 | 0.4392 | 0.2703 | 0.1489 | 0.5785 | 0.4908 | 0.4280 | 0.3368 | 0.2798 |
| Tr13__my_awesome_food_model | 0 | 0.0361 | 0.0387 | 0.0401 | 0.0414 | 0.0350 | 0.0345 | 0.0347 | 0.0346 | 0.0331 |
| gabrielganan__efficientnet_b1-food101 | 0 | 0.0333 | 0.0336 | 0.0335 | 0.0331 | 0.0334 | 0.0316 | 0.0315 | 0.0304 | 0.0295 |
| gokuls__bert_uncased_L-6_H-128_A-2_massive | 0 | 0.6207 | 0.4147 | 0.1710 | 0.0340 | 0.6851 | 0.5994 | 0.4927 | 0.3692 | 0.2877 |
| gokuls__bert_uncased_L-8_H-128_A-2_massive | 0 | 0.5636 | 0.4106 | 0.2574 | 0.1317 | 0.6126 | 0.5249 | 0.4661 | 0.3545 | 0.2794 |
| gokuls__bert_uncased_L-2_H-256_A-4_massive | 0 | 0.7798 | 0.5769 | 0.2332 | 0.0416 | 0.8870 | 0.8003 | 0.6485 | 0.4487 | 0.3474 |
