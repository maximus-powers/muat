# Open results

336 of 336 open task cells have complete item outcomes.

**Stage 2 remains sealed.** No confirmation outcomes entered model selection.

## Part A. Protected edit headroom

No stock family reached a natural stop at 128 tokens. The table reports the exploratory 512-token repeat. Before and after columns give perplexity, EOS percent and repeated four-gram percent over 128 prompts.

| Family | B | Nullity / width | Headroom | Load | Residual | Before | After | Clean gain / B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen2 | 3.086 | 10944/11008 | 0.999793 | 112.27 | 0.7039 | 73.43 / 95.31 / 0.824 | 73.76 / 97.66 / 0.653 | 0.09595 |
| llama | 3.213 | 8128/8192 | 0.999633 | 85.17 | 0.5104 | 94.49 / 81.25 / 3.790 | 95.36 / 78.91 / 4.043 | veto |
| mistral | 7.248 | 14272/14336 | 0.999812 | 95.13 | 0.7543 | 48.31 / 57.03 / 3.007 | 48.52 / 60.16 / 3.450 | veto |

Qwen was the only receiver to pass every retention gate. Llama had the smallest raw residual and failed all three gates. Mistral had the most spectral headroom and failed repetition. There are no two clean families to compare, so rank concordance is undefined.

## Part B. Paired open questions

Cells give successes. The denominator appears in each header. A24 and A25 are the two AIME panels. HE+ and MB+ require the complete EvalPlus tests. Hard is BigCodeBench-Hard. Min, Pro and IFE denote Minerva-Math, MMLU-Pro and strict IFEval. Compare with stock within a receiver size.

| Checkpoint | MATH / 24 | A24 / 10 | A25 / 10 | Min / 21 | LCB / 24 | HE+ / 24 | MB+ / 24 | Hard / 24 | BBH / 24 | Pro / 24 | MuSR / 24 | IFE / 24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | 16 | 0 | 0 | 12 | 6 | 12 | 15 | 4 | 15 | 8 | 13 | 17 |
| 3B-A | 16 | 0 | 0 | 12 | 6 | 12 | 15 | 4 | 15 | 8 | 13 | 17 |
| 3B-B1 | 14 | 0 | 0 | 14 | 6 | 14 | 16 | 5 | 15 | 10 | 13 | 16 |
| 3B-B2 | 16 | 0 | 0 | 12 | 6 | 12 | 15 | 4 | 15 | 8 | 13 | 17 |
| 3B-B3 | 14 | 0 | 0 | 12 | 6 | 16 | 17 | 4 | 15 | 9 | 14 | 17 |
| 3B-C64x256 | 13 | 0 | 0 | 11 | 6 | 13 | 17 | 4 | 15 | 8 | 14 | 17 |
| 3B-C64x512 | 14 | 0 | 1 | 12 | 6 | 13 | 15 | 5 | 15 | 11 | 13 | 16 |
| 3B-C1024x256 | 12 | 0 | 1 | 14 | 6 | 13 | 15 | 5 | 15 | 9 | 14 | 15 |
| 3B-ties | 14 | 0 | 1 | 14 | 6 | 11 | 17 | 5 | 15 | 10 | 14 | 15 |
| 3B-slerp | 13 | 0 | 1 | 12 | 6 | 13 | 15 | 5 | 15 | 9 | 13 | 18 |
| 3B-model_stock | 15 | 1 | 0 | 12 | 6 | 14 | 15 | 5 | 15 | 10 | 13 | 15 |
| 3B-dare_ties | 13 | 0 | 1 | 13 | 6 | 13 | 16 | 4 | 15 | 8 | 13 | 17 |
| 3B-della | 15 | 1 | 0 | 13 | 6 | 12 | 16 | 5 | 15 | 12 | 14 | 16 |
| 3B-moe | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5 | 0 | 12 | 4 |

| Checkpoint | MATH / 24 | A24 / 10 | A25 / 10 | Min / 21 | LCB / 24 | HE+ / 24 | MB+ / 24 | Hard / 24 | BBH / 24 | Pro / 24 | MuSR / 24 | IFE / 24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7B | 19 | 1 | 0 | 14 | 4 | 17 | 18 | 3 | 16 | 13 | 12 | 20 |
| 7B-A | 19 | 1 | 0 | 14 | 4 | 17 | 18 | 3 | 16 | 13 | 12 | 20 |
| 7B-B1 | 18 | 1 | 0 | 13 | 5 | 16 | 18 | 4 | 16 | 13 | 11 | 21 |
| 7B-B2 | 19 | 1 | 0 | 14 | 4 | 17 | 18 | 3 | 16 | 13 | 12 | 20 |
| 7B-B3 | 17 | 1 | 2 | 13 | 6 | 17 | 18 | 4 | 15 | 10 | 9 | 19 |
| 7B-C64x256 | 20 | 1 | 0 | 15 | 4 | 17 | 17 | 4 | 16 | 12 | 11 | 21 |
| 7B-C64x512 | 17 | 1 | 0 | 14 | 4 | 16 | 18 | 3 | 16 | 13 | 11 | 20 |
| 7B-C1024x256 | 17 | 2 | 2 | 12 | 4 | 16 | 19 | 3 | 16 | 10 | 11 | 20 |
| 7B-ties | 3 | 0 | 0 | 0 | 0 | 1 | 3 | 0 | 6 | 3 | 11 | 1 |
| 7B-slerp | 12 | 0 | 1 | 6 | 0 | 2 | 7 | 0 | 5 | 5 | 12 | 3 |
| 7B-model_stock | 14 | 1 | 1 | 5 | 0 | 2 | 6 | 0 | 5 | 5 | 11 | 3 |
| 7B-dare_ties | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 9 | 0 | 8 | 1 |
| 7B-della | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 6 | 0 | 8 | 2 |
| 7B-moe | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 8 | 0 | 7 | 2 |

## Resource and retention measurements

GFLOPs cover active matrix products per token. GiB counts resident BF16 parameter storage. EOS and repetition are percentages on 128 common greedy vLLM continuations. Sweeps count accepted dense updates. Zero means the controller retained the starting state. Drift lists exceedances when the sweep thresholds are reapplied to the common vLLM measurements. All arms remain in the table.

| Checkpoint | B | GiB | GFLOPs | Sweeps | PPL | EOS % | Rep % | Drift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | 3.086 | 5.748 | 6.171 |  | 73.349 | 93.75 | 0.806 | clear |
| 3B-A | 3.086 | 5.748 | 6.171 | 0 | 73.349 | 93.75 | 0.806 | clear |
| 3B-B1 | 3.199 | 5.959 | 6.398 | 0 | 74.642 | 92.97 | 0.910 | PPL, Rep |
| 3B-B2 | 3.240 | 6.035 | 6.480 | 0 | 73.349 | 93.75 | 0.806 | clear |
| 3B-B3 | 3.221 | 6.000 | 6.442 | 0 | 71.030 | 98.44 | 0.987 | EOS, Rep |
| 3B-C64x256 | 3.313 | 6.170 | 6.222 |  | 73.612 | 93.75 | 0.785 | clear |
| 3B-C64x512 | 3.539 | 6.592 | 6.273 |  | 73.318 | 92.19 | 0.888 | EOS, Rep |
| 3B-C1024x256 | 6.337 | 11.803 | 6.230 |  | 73.003 | 95.31 | 0.843 | EOS, Rep |
| 3B-ties | 3.086 | 5.748 | 6.171 |  | 72.708 | 97.66 | 1.159 | EOS, Rep |
| 3B-slerp | 3.086 | 5.748 | 6.171 |  | 73.784 | 95.31 | 0.967 | PPL, EOS, Rep |
| 3B-model_stock | 3.086 | 5.748 | 6.171 |  | 73.332 | 94.53 | 0.972 | Rep |
| 3B-dare_ties | 3.086 | 5.748 | 6.171 |  | 73.491 | 96.09 | 1.137 | EOS, Rep |
| 3B-della | 3.086 | 5.748 | 6.171 |  | 72.691 | 98.44 | 1.073 | EOS, Rep |
| 3B-moe | 7.956 | 14.819 | 11.041 |  | 593.365 | 21.09 | 0.057 | PPL, EOS |
| 7B | 7.616 | 14.185 | 14.141 |  | 68.250 | 99.22 | 0.636 | clear |
| 7B-A | 7.616 | 14.185 | 14.141 | 0 | 68.250 | 99.22 | 0.636 | clear |
| 7B-B1 | 7.770 | 14.472 | 14.449 | 2 | 67.509 | 99.22 | 0.545 | clear |
| 7B-B2 | 8.082 | 15.053 | 15.073 | 0 | 68.250 | 99.22 | 0.636 | clear |
| 7B-B3 | 7.928 | 14.768 | 14.766 | 0 | 91.084 | 100.00 | 0.511 | PPL |
| 7B-C64x256 | 8.013 | 14.924 | 14.230 |  | 68.189 | 99.22 | 0.711 | Rep |
| 7B-C64x512 | 8.409 | 15.663 | 14.318 |  | 68.103 | 100.00 | 0.681 | Rep |
| 7B-C1024x256 | 13.304 | 24.781 | 14.243 |  | 67.405 | 100.00 | 0.602 | clear |
| 7B-ties | 7.616 | 14.185 | 14.141 |  | 363.404 | 60.16 | 29.291 | PPL, EOS, Rep |
| 7B-slerp | 7.616 | 14.185 | 14.141 |  | 225.301 | 92.19 | 3.928 | PPL, EOS, Rep |
| 7B-model_stock | 7.616 | 14.185 | 14.141 |  | 199.700 | 87.50 | 7.130 | PPL, EOS, Rep |
| 7B-dare_ties | 7.616 | 14.185 | 14.141 |  | 96614.793 | 0.00 | 5.163 | PPL, EOS, Rep |
| 7B-della | 7.616 | 14.185 | 14.141 |  | 1162988.428 | 2.34 | 2.441 | PPL, EOS, Rep |
| 7B-moe | 19.022 | 35.432 | 25.548 |  | 453814.574 | 0.00 | 5.733 | PPL, EOS, Rep |

## Exploratory paired comparison

Weight each suite equally. Each AIME year contributes half a suite. The paired standard error uses the empirical variance of item differences within each task and treats tasks as independent. It excludes selection and backend uncertainty.

| Checkpoint | Macro % | Change in pp | Paired SE in pp |
| --- | ---: | ---: | ---: |
| 3B | 45.35 | +0.00 | 0.00 |
| 3B-A | 45.35 | +0.00 | 0.00 |
| 3B-B1 | 47.35 | +2.00 | 1.61 |
| 3B-B2 | 45.35 | +0.00 | 0.00 |
| 3B-B3 | 47.62 | +2.27 | 1.49 |
| 3B-C64x256 | 45.29 | -0.05 | 1.07 |
| 3B-C64x512 | 46.56 | +1.21 | 1.30 |
| 3B-C1024x256 | 45.91 | +0.56 | 1.58 |
| 3B-ties | 47.05 | +1.70 | 1.84 |
| 3B-slerp | 46.18 | +0.83 | 1.66 |
| 3B-model_stock | 46.56 | +1.21 | 1.42 |
| 3B-dare_ties | 45.85 | +0.51 | 1.63 |
| 3B-della | 48.13 | +2.78 | 1.79 |
| 3B-moe | 7.95 | -37.39 | 2.89 |
| 7B | 52.73 | +0.00 | 0.00 |
| 7B-A | 52.73 | +0.00 | 0.00 |
| 7B-B1 | 52.29 | -0.43 | 1.62 |
| 7B-B2 | 52.73 | +0.00 | 0.00 |
| 7B-B3 | 50.55 | -2.18 | 2.05 |
| 7B-C64x256 | 53.16 | +0.43 | 1.02 |
| 7B-C64x512 | 51.21 | -1.52 | 1.12 |
| 7B-C1024x256 | 50.95 | -1.77 | 1.62 |
| 7B-ties | 10.61 | -42.12 | 2.96 |
| 7B-slerp | 20.48 | -32.25 | 3.14 |
| 7B-model_stock | 20.50 | -32.23 | 3.07 |
| 7B-dare_ties | 7.25 | -45.48 | 3.00 |
| 7B-della | 6.49 | -46.23 | 2.99 |
| 7B-moe | 6.44 | -46.29 | 2.86 |

Both resident bytes and active matrix FLOPs must fit the same multiple of stock. The three ceilings cover equal cost, modest growth and the full set. These descriptive ceilings were chosen after some open outcomes were available. The best observed score is subject to selection bias.

| Tier | Ceiling | Eligible | Highest open macro | Macro % | Change in pp | Paired SE in pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | 1.00 | 7 | 3B-della | 48.13 | +2.78 | 1.79 |
| 3B | 1.15 | 12 | 3B-della | 48.13 | +2.78 | 1.79 |
| 3B | 2.60 | 14 | 3B-della | 48.13 | +2.78 | 1.79 |
| 7B | 1.00 | 7 | 7B | 52.73 | +0.00 | 0.00 |
| 7B | 1.15 | 12 | 7B-C64x256 | 53.16 | +0.43 | 1.02 |
| 7B | 2.60 | 14 | 7B-C64x256 | 53.16 | +0.43 | 1.02 |

## Interpretation limits

At 3B, DELLA improved on stock by 2.78 percentage points with a paired standard error of 1.79 points. At 7B, the width-256 circuit with 64 atoms improved by 0.43 points with a paired standard error of 1.02 points. Both increased four-gram repetition in the common rollout comparison. Neither supplies a decisive advantage on these panels.

The 7B merge controls lost substantial accuracy with the selected donor pair. Their results describe these checkpoints and configurations. They do not estimate the performance of an independently optimized donor search.

The 1,032-row product-key gates required a newer inference runtime and the native Transformers backend for LightEval. Backend variation is a possible confound.

The 7B width expansion accepted two updates at 0.7 and 0.25. Its selection residual fell from 0.98034 to 0.70581. The seven remaining dense controllers retained their starting states. The two same-shape controls therefore measure reproducibility after serialization. Architecture growth can still change the expanded initial states.

Every fitted sparse layer selected eight real slots on 256 fit endpoints and zero real slots on 64 boilerplate examples. These are in-sample diagnostics. They do not establish out-of-sample routing accuracy or reduced runtime. Native Qwen2MoE dispatches eight slots and scores all gate rows.

All 24 open hard-code references passed. The initial Hugging Face smoke run passed one item at each scale. The main comparison uses batched vLLM prompts across all arms. Differences between the two paths limit cross-engine interpretation.

The fixed open panels are small. A single item changes an AIME year by ten percentage points. Report raw counts and avoid using these exploratory differences as confirmation.
