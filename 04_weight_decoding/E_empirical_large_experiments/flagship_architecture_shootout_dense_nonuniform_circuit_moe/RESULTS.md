# Open results

50 of 336 open task cells have complete item outcomes. Evaluation is in progress. A blank cell has no accepted measurement.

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
| 3B-A |  |  |  |  |  |  |  |  | 15 |  | 13 |  |
| 3B-B1 |  |  |  |  |  |  |  |  |  |  |  |  |
| 3B-B2 |  |  |  |  |  |  |  |  |  |  |  |  |
| 3B-B3 |  |  |  |  |  |  |  |  |  |  |  |  |
| 3B-C64x256 | 13 | 0 | 0 | 11 | 6 |  |  |  | 15 | 8 | 14 | 17 |
| 3B-C64x512 |  |  |  |  |  |  |  |  |  |  |  |  |
| 3B-C1024x256 |  |  |  |  |  |  |  |  |  |  |  |  |
| 3B-ties |  |  |  | 14 |  |  |  |  | 15 | 10 | 14 | 15 |
| 3B-slerp |  |  |  |  |  |  |  |  |  |  |  |  |
| 3B-model_stock |  |  |  |  |  |  |  |  |  |  |  |  |
| 3B-dare_ties |  |  |  |  |  |  |  |  |  |  |  |  |
| 3B-della |  |  |  |  |  |  |  |  |  |  |  |  |
| 3B-moe |  |  |  |  |  |  |  |  |  |  |  |  |

| Checkpoint | MATH / 24 | A24 / 10 | A25 / 10 | Min / 21 | LCB / 24 | HE+ / 24 | MB+ / 24 | Hard / 24 | BBH / 24 | Pro / 24 | MuSR / 24 | IFE / 24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7B | 19 | 1 | 0 | 14 | 4 | 17 | 18 | 3 | 16 | 13 | 12 | 20 |
| 7B-A |  |  |  |  |  |  |  |  |  |  |  |  |
| 7B-B1 |  |  |  |  |  |  |  |  |  |  |  |  |
| 7B-B2 |  |  |  |  |  |  |  |  |  |  |  |  |
| 7B-B3 |  |  |  |  |  |  |  |  |  |  |  |  |
| 7B-C64x256 |  |  |  | 15 |  |  |  |  | 16 | 12 | 11 | 21 |
| 7B-C64x512 |  |  |  |  |  |  |  |  |  |  |  |  |
| 7B-C1024x256 |  |  |  |  |  |  |  |  |  |  |  |  |
| 7B-ties |  |  |  | 0 |  |  |  |  | 6 | 3 | 11 | 1 |
| 7B-slerp |  |  |  |  |  |  |  |  |  |  |  |  |
| 7B-model_stock |  |  |  |  |  |  |  |  |  |  |  |  |
| 7B-dare_ties |  |  |  |  |  |  |  |  |  |  |  |  |
| 7B-della |  |  |  |  |  |  |  |  |  |  |  |  |
| 7B-moe |  |  |  |  |  |  |  |  |  |  |  |  |

## Resource and retention measurements

GFLOPs cover active matrix products per token. GiB counts resident BF16 parameter storage. EOS and repetition are percentages on 128 common greedy vLLM continuations. Sweeps count accepted dense updates. Zero means the controller retained the starting state.

| Checkpoint | B | GiB | GFLOPs | Sweeps | PPL | EOS % | Rep % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | 3.086 | 5.748 | 6.171 |  | 73.349 | 93.75 | 0.806 |
| 3B-A | 3.086 | 5.748 | 6.171 | 0 |  |  |  |
| 3B-B1 | 3.199 | 5.959 | 6.398 | 0 |  |  |  |
| 3B-B2 | 3.240 | 6.035 | 6.480 | 0 |  |  |  |
| 3B-B3 | 3.221 | 6.000 | 6.442 | 0 |  |  |  |
| 3B-C64x256 | 3.313 | 6.170 | 6.222 |  | 73.612 | 93.75 | 0.785 |
| 3B-C64x512 | 3.539 | 6.592 | 6.273 |  |  |  |  |
| 3B-C1024x256 | 6.337 | 11.803 | 6.230 |  |  |  |  |
| 3B-ties | 3.086 | 5.748 | 6.171 |  |  |  |  |
| 3B-slerp | 3.086 | 5.748 | 6.171 |  |  |  |  |
| 3B-model_stock | 3.086 | 5.748 | 6.171 |  |  |  |  |
| 3B-dare_ties | 3.086 | 5.748 | 6.171 |  |  |  |  |
| 3B-della | 3.086 | 5.748 | 6.171 |  |  |  |  |
| 3B-moe | 7.956 | 14.819 | 11.041 |  |  |  |  |
| 7B | 7.616 | 14.185 | 14.141 |  | 68.250 | 99.22 | 0.636 |
| 7B-A | 7.616 | 14.185 | 14.141 | 0 |  |  |  |
| 7B-B1 | 7.770 | 14.472 | 14.449 | 2 |  |  |  |
| 7B-B2 | 8.082 | 15.053 | 15.073 | 0 |  |  |  |
| 7B-B3 | 7.928 | 14.768 | 14.766 | 0 |  |  |  |
| 7B-C64x256 | 8.013 | 14.924 | 14.230 |  |  |  |  |
| 7B-C64x512 | 8.409 | 15.663 | 14.318 |  |  |  |  |
| 7B-C1024x256 | 13.304 | 24.781 | 14.243 |  |  |  |  |
| 7B-ties | 7.616 | 14.185 | 14.141 |  |  |  |  |
| 7B-slerp | 7.616 | 14.185 | 14.141 |  |  |  |  |
| 7B-model_stock | 7.616 | 14.185 | 14.141 |  |  |  |  |
| 7B-dare_ties | 7.616 | 14.185 | 14.141 |  |  |  |  |
| 7B-della | 7.616 | 14.185 | 14.141 |  |  |  |  |
| 7B-moe | 19.022 | 35.432 | 25.548 |  |  |  |  |

## Interpretation limits

The 7B width expansion accepted two updates at 0.7 and 0.25. Its selection residual fell from 0.98034 to 0.70581. The seven remaining dense controllers retained their starting states. The two same-shape controls therefore measure reproducibility after serialization. Architecture growth can still change the expanded initial states.

Every fitted sparse layer selected eight real slots on 256 fit endpoints and zero real slots on 64 boilerplate examples. These are in-sample diagnostics. They do not establish out-of-sample routing accuracy or reduced runtime. Native Qwen2MoE dispatches eight slots and scores all gate rows.

All 24 open hard-code references passed. The initial Hugging Face smoke run passed one item at each scale. The main comparison uses batched vLLM prompts across all arms. Differences between the two paths limit cross-engine interpretation.

The fixed open panels are small. A single item changes an AIME year by ten percentage points. Report raw counts and avoid using these exploratory differences as confirmation.
