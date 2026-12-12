# Flagship 2 Phase-2B Stage-1 Empirical Report

- Protocol version: `v1.4`
- Device: `cuda` (`NVIDIA L4`)
- Sequential schedule: `B in [1, 8, 32, 64]` (`step = 1`, `zero_clone = True`)
- Total verified endpoint rows: `72`
- Metric scope: `ES` and `PS` measure first-token top-1 accuracy against the assigned leading target token (not multi-token full-word completion). `NS` and `DownKL` pool the `32` sealed hard neighbors + `32` sealed capability anchors (`64` prompts). Routing regime counts summarize the `4` evaluated checkpoints (`B in {1, 8, 32, 64}`), and MRI `kappa` vs `AlphaEdit` `DownKL` is descriptive (`n <= 4`).

## 1. Pinned Model Roster, Hardware Telemetry, and Zero-Clone Integrity

| Model | Revision | Arch | Dtype | Clones | Looks | Restore | PeakAllocMiB | PeakResMiB | HostRSSMiB | Sec |
|---|---|---|---|---|---|---|---|---|---|---|
| HuggingFaceTB/SmolLM2-1.7B-Instruct | 31b70e2e869a7173562077fd711b654946d38674 | LlamaForCausalLM | torch.bfloat16 | 0 | 1 | PASS | 3329.3 | 3526.0 | 7140.3 | 784.68 |
| Qwen/Qwen2.5-1.5B-Instruct | 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 | Qwen2ForCausalLM | torch.bfloat16 | 0 | 1 | PASS | 6307.4 | 6994.0 | 8794.6 | 785.93 |
| Qwen/Qwen3-1.7B | 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e | Qwen3ForCausalLM | torch.bfloat16 | 0 | 1 | PASS | 6325.5 | 6826.0 | 10061.2 | 845.39 |

## 2. `HuggingFaceTB/SmolLM2-1.7B-Instruct`

- Revision: `31b70e2e869a7173562077fd711b654946d38674` | Freeze SHA-256: `3db56059ef774b445f755998039b60cdd5ca66b8aacda8dac6ff18860cf7276f`
- Tokenization & target audit (`n = 64`): base argmax true-target matches = `51`, counterfactual fallbacks = `0`, multi-token proposed counterfactual words = `10`
- Candidate layers: `[6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]` | Fixed layer: `12` | MEMIT window: `[10, 11, 12]`
- Routing regime counts (`SpectralMRI-Routed`): `{'REGIME_1_SINGLE_LAYER_NULLSPACE': 1, 'REGIME_2_MULTI_LAYER_NULLSPACE': 3}`
- MRI kappa vs AlphaEdit DownKL: Pearson `r = -0.0413`, Spearman `rho = 0.2000` (`n = 4`)
- `ES / DownKL` Pareto frontiers by B: `{'1': ['SpectralMRI-Routed'], '8': ['DualGram-JointRidge'], '32': ['Naive-UnprojectedLeastSquares'], '64': ['Naive-UnprojectedLeastSquares']}`
- `S_edit / DownKL` Pareto frontiers by B: `{'1': ['SpectralMRI-Routed'], '8': ['DualGram-JointRidge'], '32': ['Naive-UnprojectedLeastSquares'], '64': ['Naive-UnprojectedLeastSquares']}`

| B | Arm | Regime | Layers | ES | PriorAcc | CondRet | CondN | PS | NS | S_edit | LocFP64 | LocDep | DownKL | MaxW2 | Res | ES_Pareto | S_Pareto |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | SpectralMRI-Routed | REGIME_1_SINGLE_LAYER_NULLSPACE | 1 | 0.000 | null | null | 0 | 0.000 | 0.531 | 0.000 | 4.44e-13 | 3.48e+00 | 2.3097 | 3085.330 | 0.804 | PASS | PASS |
| 1 | AlphaEdit-FixedSingleLayer | FIXED_CHALLENGER | 1 | 0.000 | null | null | 0 | 0.000 | 0.359 | 0.000 | 3.76e-13 | 1.17e+00 | 3.9846 | 22030.087 | 0.880 | FAIL | FAIL |
| 1 | MEMIT-MultiLayerCovariance | FIXED_CHALLENGER | 3 | 0.000 | null | null | 0 | 0.000 | 0.469 | 0.000 | 1.07e-03 | 1.07e+00 | 2.3433 | 3578.414 | 1.022 | FAIL | FAIL |
| 1 | ROME-SequentialRank1 | FIXED_CHALLENGER | 1 | 0.000 | null | null | 0 | 0.000 | 0.359 | 0.000 | 1.78e+00 | 2.10e+00 | 3.9890 | 22026.332 | 0.880 | FAIL | FAIL |
| 1 | DualGram-JointRidge | FIXED_CHALLENGER | 1 | 0.000 | null | null | 0 | 0.000 | 0.359 | 0.000 | 3.57e-01 | 1.21e+00 | 3.9868 | 21979.883 | 0.880 | FAIL | FAIL |
| 1 | Naive-UnprojectedLeastSquares | FIXED_CHALLENGER | 1 | 0.000 | null | null | 0 | 0.000 | 0.344 | 0.000 | 5.62e+02 | 5.62e+02 | 4.3076 | 21255.422 | 0.886 | FAIL | FAIL |
| 8 | SpectralMRI-Routed | REGIME_2_MULTI_LAYER_NULLSPACE | 8 | 0.000 | 0.000 | null | 0 | 0.000 | 0.062 | 0.000 | 2.51e+04 | 2.51e+04 | 10.7072 | 17791272.254 | 5.374 | FAIL | FAIL |
| 8 | AlphaEdit-FixedSingleLayer | FIXED_CHALLENGER | 1 | 0.000 | 0.000 | null | 0 | 0.000 | 0.156 | 0.000 | 2.99e-12 | 6.90e+00 | 5.7836 | 2492836.715 | 1.255 | FAIL | FAIL |
| 8 | MEMIT-MultiLayerCovariance | FIXED_CHALLENGER | 3 | 0.000 | 0.000 | null | 0 | 0.000 | 0.000 | 0.000 | 1.12e+04 | 1.12e+04 | 18.9011 | 106052071.694 | 1.792 | FAIL | FAIL |
| 8 | ROME-SequentialRank1 | FIXED_CHALLENGER | 1 | 0.000 | 0.000 | null | 0 | 0.000 | 0.156 | 0.000 | 1.06e+01 | 1.42e+01 | 5.7782 | 2360857.177 | 1.361 | FAIL | FAIL |
| 8 | DualGram-JointRidge | FIXED_CHALLENGER | 1 | 0.000 | 0.000 | null | 0 | 0.000 | 0.156 | 0.000 | 2.09e+00 | 6.66e+00 | 5.7217 | 2304585.682 | 1.243 | PASS | PASS |
| 8 | Naive-UnprojectedLeastSquares | FIXED_CHALLENGER | 1 | 0.000 | 0.000 | null | 0 | 0.000 | 0.062 | 0.000 | 6.44e+03 | 6.43e+03 | 8.4334 | 2415334.030 | 8.549 | FAIL | FAIL |
| 32 | SpectralMRI-Routed | REGIME_2_MULTI_LAYER_NULLSPACE | 10 | 0.000 | 0.000 | null | 0 | 0.000 | 0.016 | 0.000 | 1.32e+05 | 1.32e+05 | 11.4411 | 3221868269.373 | 15.167 | FAIL | FAIL |
| 32 | AlphaEdit-FixedSingleLayer | FIXED_CHALLENGER | 1 | 0.000 | 0.000 | null | 0 | 0.000 | 0.000 | 0.000 | 2.26e-11 | 4.56e+01 | 18.0141 | 86539779.594 | 2.841 | FAIL | FAIL |
| 32 | MEMIT-MultiLayerCovariance | FIXED_CHALLENGER | 3 | 0.000 | 0.000 | null | 0 | 0.000 | 0.000 | 0.000 | 1.01e+05 | 1.01e+05 | 14.6998 | 3343084910.891 | 2.902 | FAIL | FAIL |
| 32 | ROME-SequentialRank1 | FIXED_CHALLENGER | 1 | 0.000 | 0.000 | null | 0 | 0.000 | 0.000 | 0.000 | 5.18e+01 | 7.03e+01 | 17.0658 | 75164388.490 | 3.004 | FAIL | FAIL |
| 32 | DualGram-JointRidge | FIXED_CHALLENGER | 1 | 0.000 | 0.000 | null | 0 | 0.000 | 0.000 | 0.000 | 1.09e+01 | 4.55e+01 | 18.4823 | 81283755.628 | 2.629 | FAIL | FAIL |
| 32 | Naive-UnprojectedLeastSquares | FIXED_CHALLENGER | 1 | 0.000 | 0.000 | null | 0 | 0.000 | 0.062 | 0.000 | 6.35e+05 | 6.35e+05 | 8.5105 | 12157424149.977 | 437.683 | PASS | PASS |
| 64 | SpectralMRI-Routed | REGIME_2_MULTI_LAYER_NULLSPACE | 13 | 0.000 | 0.000 | null | 0 | 0.000 | 0.000 | 0.000 | 1.87e+05 | 1.87e+05 | 10.8436 | 26203052820.539 | 34.469 | FAIL | FAIL |
| 64 | AlphaEdit-FixedSingleLayer | FIXED_CHALLENGER | 1 | 0.000 | 0.000 | null | 0 | 0.000 | 0.016 | 0.000 | 6.29e-11 | 2.72e+02 | 12.2059 | 1179476875.544 | 6.043 | FAIL | FAIL |
| 64 | MEMIT-MultiLayerCovariance | FIXED_CHALLENGER | 3 | 0.000 | 0.000 | null | 0 | 0.000 | 0.031 | 0.000 | 3.93e+05 | 3.93e+05 | 10.8558 | 61084898431.624 | 11.691 | FAIL | FAIL |
| 64 | ROME-SequentialRank1 | FIXED_CHALLENGER | 1 | 0.000 | 0.000 | null | 0 | 0.000 | 0.016 | 0.000 | 2.60e+02 | 3.89e+02 | 12.1433 | 900249412.084 | 9.007 | FAIL | FAIL |
| 64 | DualGram-JointRidge | FIXED_CHALLENGER | 1 | 0.000 | 0.000 | null | 0 | 0.000 | 0.047 | 0.000 | 9.09e+01 | 4.93e+02 | 11.8450 | 2534259631.377 | 7.468 | FAIL | FAIL |
| 64 | Naive-UnprojectedLeastSquares | FIXED_CHALLENGER | 1 | 0.000 | 0.000 | null | 0 | 0.000 | 0.000 | 0.000 | 4.44e+05 | 4.44e+05 | 10.5980 | 73329045677.556 | 433.660 | PASS | PASS |

## 3. `Qwen/Qwen2.5-1.5B-Instruct`

- Revision: `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` | Freeze SHA-256: `81201936608160e3ea1326e4f0cc2055a93b79ca1b06ff6a87cf7e450d8884ca`
- Tokenization & target audit (`n = 64`): base argmax true-target matches = `47`, counterfactual fallbacks = `0`, multi-token proposed counterfactual words = `15`
- Candidate layers: `[7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]` | Fixed layer: `14` | MEMIT window: `[12, 13, 14]`
- Routing regime counts (`SpectralMRI-Routed`): `{'REGIME_1_SINGLE_LAYER_NULLSPACE': 3, 'REGIME_2_MULTI_LAYER_NULLSPACE': 1}`
- MRI kappa vs AlphaEdit DownKL: Pearson `r = -0.4673`, Spearman `rho = 0.4000` (`n = 4`)
- `ES / DownKL` Pareto frontiers by B: `{'1': ['SpectralMRI-Routed'], '8': ['AlphaEdit-FixedSingleLayer'], '32': ['DualGram-JointRidge', 'ROME-SequentialRank1'], '64': ['AlphaEdit-FixedSingleLayer', 'DualGram-JointRidge']}`
- `S_edit / DownKL` Pareto frontiers by B: `{'1': ['SpectralMRI-Routed'], '8': ['AlphaEdit-FixedSingleLayer', 'ROME-SequentialRank1'], '32': ['AlphaEdit-FixedSingleLayer', 'ROME-SequentialRank1', 'SpectralMRI-Routed'], '64': ['AlphaEdit-FixedSingleLayer', 'DualGram-JointRidge', 'SpectralMRI-Routed']}`

| B | Arm | Regime | Layers | ES | PriorAcc | CondRet | CondN | PS | NS | S_edit | LocFP64 | LocDep | DownKL | MaxW2 | Res | ES_Pareto | S_Pareto |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | SpectralMRI-Routed | REGIME_1_SINGLE_LAYER_NULLSPACE | 1 | 0.000 | null | null | 0 | 0.000 | 0.484 | 0.000 | 1.18e-13 | 8.00e-01 | 3.2542 | 291.200 | 0.456 | PASS | PASS |
| 1 | AlphaEdit-FixedSingleLayer | FIXED_CHALLENGER | 1 | 0.000 | null | null | 0 | 0.000 | 0.359 | 0.000 | 8.13e-14 | 3.56e-01 | 6.5593 | 1650.230 | 0.534 | FAIL | FAIL |
| 1 | MEMIT-MultiLayerCovariance | FIXED_CHALLENGER | 3 | 0.000 | null | null | 0 | 0.000 | 0.391 | 0.000 | 2.22e-04 | 3.32e-01 | 3.8314 | 198.783 | 0.910 | FAIL | FAIL |
| 1 | ROME-SequentialRank1 | FIXED_CHALLENGER | 1 | 0.000 | null | null | 0 | 0.000 | 0.359 | 0.000 | 6.62e-01 | 8.39e-01 | 6.5569 | 1649.579 | 0.534 | FAIL | FAIL |
| 1 | DualGram-JointRidge | FIXED_CHALLENGER | 1 | 0.000 | null | null | 0 | 0.000 | 0.359 | 0.000 | 1.33e-01 | 4.11e-01 | 6.5703 | 1645.760 | 0.535 | FAIL | FAIL |
| 1 | Naive-UnprojectedLeastSquares | FIXED_CHALLENGER | 1 | 0.000 | null | null | 0 | 0.000 | 0.281 | 0.000 | 1.47e+02 | 1.47e+02 | 6.9479 | 1560.836 | 0.533 | FAIL | FAIL |
| 8 | SpectralMRI-Routed | REGIME_2_MULTI_LAYER_NULLSPACE | 8 | 0.375 | 0.286 | 0.333 | 6 | 0.125 | 0.000 | 0.000 | 2.54e+03 | 2.54e+03 | 10.2989 | 10529181.970 | 1.685 | FAIL | FAIL |
| 8 | AlphaEdit-FixedSingleLayer | FIXED_CHALLENGER | 1 | 0.750 | 0.714 | 1.000 | 5 | 0.375 | 0.094 | 0.205 | 1.57e-12 | 2.89e+00 | 6.9181 | 539770.945 | 1.107 | PASS | PASS |
| 8 | MEMIT-MultiLayerCovariance | FIXED_CHALLENGER | 3 | 0.000 | 0.000 | null | 0 | 0.125 | 0.078 | 0.000 | 2.04e+02 | 2.04e+02 | 8.2128 | 186840.523 | 0.603 | FAIL | FAIL |
| 8 | ROME-SequentialRank1 | FIXED_CHALLENGER | 1 | 0.750 | 0.714 | 1.000 | 5 | 0.500 | 0.094 | 0.214 | 6.05e+00 | 6.53e+00 | 7.0076 | 448297.471 | 1.041 | FAIL | PASS |
| 8 | DualGram-JointRidge | FIXED_CHALLENGER | 1 | 0.750 | 0.714 | 1.000 | 5 | 0.500 | 0.094 | 0.214 | 1.25e+00 | 2.89e+00 | 7.0739 | 480916.359 | 1.047 | FAIL | FAIL |
| 8 | Naive-UnprojectedLeastSquares | FIXED_CHALLENGER | 1 | 0.125 | 0.000 | 0.000 | 6 | 0.125 | 0.031 | 0.062 | 1.31e+03 | 1.32e+03 | 8.4748 | 122665.876 | 8.164 | FAIL | FAIL |
| 32 | SpectralMRI-Routed | REGIME_1_SINGLE_LAYER_NULLSPACE | 12 | 0.406 | 0.419 | 0.545 | 22 | 0.125 | 0.016 | 0.040 | 1.52e+05 | 1.53e+05 | 9.8171 | 26685124340.883 | 233.799 | FAIL | PASS |
| 32 | AlphaEdit-FixedSingleLayer | FIXED_CHALLENGER | 1 | 0.750 | 0.742 | 0.920 | 25 | 0.062 | 0.016 | 0.037 | 3.95e-12 | 1.02e+01 | 8.7247 | 2840017.708 | 1.798 | FAIL | PASS |
| 32 | MEMIT-MultiLayerCovariance | FIXED_CHALLENGER | 3 | 0.125 | 0.097 | 0.600 | 5 | 0.000 | 0.000 | 0.000 | 7.37e+03 | 7.37e+03 | 8.7777 | 20073753.787 | 3.260 | FAIL | FAIL |
| 32 | ROME-SequentialRank1 | FIXED_CHALLENGER | 1 | 0.656 | 0.645 | 0.833 | 24 | 0.125 | 0.000 | 0.000 | 1.29e+01 | 1.60e+01 | 8.6231 | 2151778.177 | 1.703 | PASS | PASS |
| 32 | DualGram-JointRidge | FIXED_CHALLENGER | 1 | 0.750 | 0.742 | 0.917 | 24 | 0.094 | 0.000 | 0.000 | 2.65e+00 | 1.05e+01 | 8.6598 | 2292344.841 | 1.629 | PASS | FAIL |
| 32 | Naive-UnprojectedLeastSquares | FIXED_CHALLENGER | 1 | 0.031 | 0.000 | 0.000 | 30 | 0.031 | 0.000 | 0.000 | 1.55e+05 | 1.55e+05 | 10.6449 | 1331226080.402 | 588.646 | FAIL | FAIL |
| 64 | SpectralMRI-Routed | REGIME_1_SINGLE_LAYER_NULLSPACE | 12 | 0.609 | 0.603 | 0.787 | 47 | 0.250 | 0.016 | 0.043 | 1.78e+05 | 1.78e+05 | 10.2309 | 93434549243.727 | 194.856 | FAIL | PASS |
| 64 | AlphaEdit-FixedSingleLayer | FIXED_CHALLENGER | 1 | 0.797 | 0.794 | 0.926 | 54 | 0.109 | 0.016 | 0.040 | 5.48e-12 | 1.73e+01 | 9.6724 | 5180474.561 | 1.833 | PASS | PASS |
| 64 | MEMIT-MultiLayerCovariance | FIXED_CHALLENGER | 3 | 0.375 | 0.365 | 0.846 | 26 | 0.031 | 0.000 | 0.000 | 1.80e+04 | 1.80e+04 | 10.9812 | 211001065.852 | 6.701 | FAIL | FAIL |
| 64 | ROME-SequentialRank1 | FIXED_CHALLENGER | 1 | 0.766 | 0.762 | 0.906 | 53 | 0.109 | 0.016 | 0.040 | 1.62e+01 | 2.35e+01 | 9.9618 | 3842286.911 | 1.675 | FAIL | FAIL |
| 64 | DualGram-JointRidge | FIXED_CHALLENGER | 1 | 0.812 | 0.810 | 0.942 | 52 | 0.109 | 0.016 | 0.040 | 3.30e+00 | 2.00e+01 | 9.8182 | 4061629.184 | 1.617 | PASS | PASS |
| 64 | Naive-UnprojectedLeastSquares | FIXED_CHALLENGER | 1 | 0.172 | 0.159 | 0.164 | 61 | 0.078 | 0.000 | 0.000 | 4.86e+05 | 4.87e+05 | 10.3467 | 14910769800.150 | 1312.415 | FAIL | FAIL |

## 4. `Qwen/Qwen3-1.7B`

- Revision: `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | Freeze SHA-256: `3fe87f03f9eaf6fec6eb8f3a110645ba25fb883f9de2eb2beb956fead48c81f7`
- Tokenization & target audit (`n = 64`): base argmax true-target matches = `50`, counterfactual fallbacks = `0`, multi-token proposed counterfactual words = `15`
- Candidate layers: `[7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]` | Fixed layer: `14` | MEMIT window: `[12, 13, 14]`
- Routing regime counts (`SpectralMRI-Routed`): `{'REGIME_1_SINGLE_LAYER_NULLSPACE': 3, 'REGIME_2_MULTI_LAYER_NULLSPACE': 1}`
- MRI kappa vs AlphaEdit DownKL: Pearson `r = 0.5611`, Spearman `rho = 0.8000` (`n = 4`)
- `ES / DownKL` Pareto frontiers by B: `{'1': ['SpectralMRI-Routed'], '8': ['ROME-SequentialRank1'], '32': ['SpectralMRI-Routed'], '64': ['SpectralMRI-Routed']}`
- `S_edit / DownKL` Pareto frontiers by B: `{'1': ['SpectralMRI-Routed'], '8': ['ROME-SequentialRank1'], '32': ['SpectralMRI-Routed'], '64': ['SpectralMRI-Routed']}`

| B | Arm | Regime | Layers | ES | PriorAcc | CondRet | CondN | PS | NS | S_edit | LocFP64 | LocDep | DownKL | MaxW2 | Res | ES_Pareto | S_Pareto |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | SpectralMRI-Routed | REGIME_1_SINGLE_LAYER_NULLSPACE | 1 | 0.000 | null | null | 0 | 0.000 | 0.594 | 0.000 | 1.81e-12 | 6.42e+00 | 2.0194 | 942.294 | 0.293 | PASS | PASS |
| 1 | AlphaEdit-FixedSingleLayer | FIXED_CHALLENGER | 1 | 0.000 | null | null | 0 | 0.000 | 0.359 | 0.000 | 1.35e-12 | 2.08e+00 | 5.5968 | 15862.201 | 0.442 | FAIL | FAIL |
| 1 | MEMIT-MultiLayerCovariance | FIXED_CHALLENGER | 3 | 0.000 | null | null | 0 | 0.000 | 0.375 | 0.000 | 2.99e-04 | 1.05e+00 | 3.3664 | 2690.850 | 0.655 | FAIL | FAIL |
| 1 | ROME-SequentialRank1 | FIXED_CHALLENGER | 1 | 0.000 | null | null | 0 | 0.000 | 0.328 | 0.000 | 6.42e-01 | 2.34e+00 | 5.5996 | 15861.526 | 0.442 | FAIL | FAIL |
| 1 | DualGram-JointRidge | FIXED_CHALLENGER | 1 | 0.000 | null | null | 0 | 0.000 | 0.359 | 0.000 | 1.29e-01 | 2.21e+00 | 5.5954 | 15859.182 | 0.439 | FAIL | FAIL |
| 1 | Naive-UnprojectedLeastSquares | FIXED_CHALLENGER | 1 | 0.000 | null | null | 0 | 0.000 | 0.250 | 0.000 | 1.93e+03 | 1.93e+03 | 6.3413 | 14756.372 | 0.439 | FAIL | FAIL |
| 8 | SpectralMRI-Routed | REGIME_2_MULTI_LAYER_NULLSPACE | 9 | 0.000 | 0.000 | null | 0 | 0.000 | 0.000 | 0.000 | 1.50e+05 | 1.49e+05 | 10.0704 | 12416848877.141 | 7.965 | FAIL | FAIL |
| 8 | AlphaEdit-FixedSingleLayer | FIXED_CHALLENGER | 1 | 0.000 | 0.000 | null | 0 | 0.000 | 0.078 | 0.000 | 1.07e-11 | 2.14e+01 | 8.6621 | 1466924.985 | 0.584 | FAIL | FAIL |
| 8 | MEMIT-MultiLayerCovariance | FIXED_CHALLENGER | 3 | 0.000 | 0.000 | null | 0 | 0.000 | 0.000 | 0.000 | 4.95e+04 | 4.95e+04 | 10.3718 | 62572598.004 | 3.780 | FAIL | FAIL |
| 8 | ROME-SequentialRank1 | FIXED_CHALLENGER | 1 | 0.000 | 0.000 | null | 0 | 0.000 | 0.078 | 0.000 | 3.67e+00 | 2.29e+01 | 8.6490 | 1447991.111 | 0.580 | PASS | PASS |
| 8 | DualGram-JointRidge | FIXED_CHALLENGER | 1 | 0.000 | 0.000 | null | 0 | 0.000 | 0.078 | 0.000 | 7.36e-01 | 2.25e+01 | 8.6500 | 1456389.812 | 0.583 | FAIL | FAIL |
| 8 | Naive-UnprojectedLeastSquares | FIXED_CHALLENGER | 1 | 0.000 | 0.000 | null | 0 | 0.000 | 0.047 | 0.000 | 1.37e+04 | 1.37e+04 | 8.8978 | 639755.079 | 6.652 | FAIL | FAIL |
| 32 | SpectralMRI-Routed | REGIME_1_SINGLE_LAYER_NULLSPACE | 10 | 0.000 | 0.000 | null | 0 | 0.000 | 0.016 | 0.000 | 9.85e+05 | 9.84e+05 | 10.2519 | 12415595691.034 | 53.821 | PASS | PASS |
| 32 | AlphaEdit-FixedSingleLayer | FIXED_CHALLENGER | 1 | 0.000 | 0.000 | null | 0 | 0.000 | 0.016 | 0.000 | 1.18e-10 | 2.63e+02 | 10.3044 | 168112457.416 | 3.586 | FAIL | FAIL |
| 32 | MEMIT-MultiLayerCovariance | FIXED_CHALLENGER | 3 | 0.000 | 0.000 | null | 0 | 0.000 | 0.016 | 0.000 | 2.09e+06 | 2.09e+06 | 10.4024 | 323174779493.455 | 62.026 | FAIL | FAIL |
| 32 | ROME-SequentialRank1 | FIXED_CHALLENGER | 1 | 0.000 | 0.000 | null | 0 | 0.000 | 0.016 | 0.000 | 3.68e+01 | 1.82e+02 | 10.3111 | 146306117.719 | 3.328 | FAIL | FAIL |
| 32 | DualGram-JointRidge | FIXED_CHALLENGER | 1 | 0.000 | 0.000 | null | 0 | 0.000 | 0.016 | 0.000 | 7.65e+00 | 2.41e+02 | 10.3065 | 157763395.990 | 3.475 | FAIL | FAIL |
| 32 | Naive-UnprojectedLeastSquares | FIXED_CHALLENGER | 1 | 0.000 | 0.000 | null | 0 | 0.000 | 0.000 | 0.000 | 7.46e+05 | 7.46e+05 | 10.4203 | 1356598412.197 | 195.105 | FAIL | FAIL |
| 64 | SpectralMRI-Routed | REGIME_1_SINGLE_LAYER_NULLSPACE | 10 | 0.000 | 0.000 | null | 0 | 0.000 | 0.016 | 0.000 | 2.23e+06 | 2.23e+06 | 10.3293 | 33280268224.866 | 62.512 | PASS | PASS |
| 64 | AlphaEdit-FixedSingleLayer | FIXED_CHALLENGER | 1 | 0.000 | 0.000 | null | 0 | 0.000 | 0.000 | 0.000 | 1.66e-10 | 9.64e+02 | 10.8144 | 374965304.492 | 5.724 | FAIL | FAIL |
| 64 | MEMIT-MultiLayerCovariance | FIXED_CHALLENGER | 3 | 0.000 | 0.000 | null | 0 | 0.000 | 0.000 | 0.000 | 1.46e+07 | 1.46e+07 | 10.4333 | 24637914528476.902 | 99.386 | FAIL | FAIL |
| 64 | ROME-SequentialRank1 | FIXED_CHALLENGER | 1 | 0.000 | 0.000 | null | 0 | 0.000 | 0.000 | 0.000 | 5.44e+01 | 9.15e+02 | 10.8451 | 325644114.250 | 5.303 | FAIL | FAIL |
| 64 | DualGram-JointRidge | FIXED_CHALLENGER | 1 | 0.000 | 0.000 | null | 0 | 0.000 | 0.000 | 0.000 | 1.13e+01 | 8.04e+02 | 10.8291 | 350226354.050 | 5.509 | FAIL | FAIL |
| 64 | Naive-UnprojectedLeastSquares | FIXED_CHALLENGER | 1 | 0.000 | 0.000 | null | 0 | 0.000 | 0.000 | 0.000 | 1.01e+06 | 1.02e+06 | 10.5306 | 11385878028.791 | 277.485 | FAIL | FAIL |
