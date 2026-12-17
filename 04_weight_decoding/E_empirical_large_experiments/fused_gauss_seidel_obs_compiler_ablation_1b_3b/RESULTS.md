# Open validation

The 36 checkpoints produced 180 open evaluations across GSM8K, MATH-500, IFEval, MBPP+ and ARC-Challenge. Counts are correct answers out of eight for MBPP+ and 16 for each other task. The cold split changes initialization and also disables OBS curvature protection. Its difference from the fused edit combines both changes.

EOS counts natural stops in 64 greedy rollouts. Repeat is the mean percentage of repeated token four-grams before EOS. Perplexity uses seven common passages. The open run saved aggregate retention summaries only. The individual continuations and passage losses cannot be recovered from those summaries.

The active development banks passed the [original screen](historical/development/overlap.json) for exact text, word eight-grams, 50-character windows, Python and math syntax trees, token ten-grams in four tokenizers and semantic cosine below 0.50. The [reserved screen](confirmation/overlap.json) also covers prior banks and uses token eight-grams. It left 16 questions each for GSM8K, MATH-500, IFEval and ARC-Challenge, and one for MBPP+. That single coding question can yield only a pass or a fail.

Reserved scoring will save token IDs for each of 64 fresh continuations and the negative log likelihood sum, token count and perplexity of each of seven separate passages. The tables below contain open results only.

## Qwen2.5-1.5B-Instruct

| Arm | GSM8K | MATH-500 | IFEval | MBPP+ | ARC-Challenge | EOS | Repeat % | PPL | Retained |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Stock | 9 | 10 | 3 | 1 | 7 | 64 | 19.533 | 65.1699 | yes |
| Fused | 9 | 10 | 2 | 1 | 7 | 64 | 20.520 | 65.4908 | yes |
| Parallel | 10 | 9 | 3 | 1 | 7 | 64 | 20.462 | 65.4023 | yes |
| One sweep | 8 | 9 | 2 | 1 | 7 | 64 | 20.497 | 65.1292 | yes |
| Greedy | 10 | 9 | 3 | 1 | 7 | 64 | 20.992 | 65.4327 | no |
| Last two blocks | 10 | 9 | 3 | 1 | 7 | 64 | 20.070 | 65.2831 | yes |
| Cold split | 9 | 9 | 2 | 1 | 7 | 64 | 20.606 | 66.1951 | no |
| Global donor average | 8 | 9 | 2 | 1 | 7 | 64 | 20.317 | 65.7266 | yes |
| Mamba donor | 10 | 9 | 2 | 1 | 7 | 64 | 20.258 | 65.9039 | no |
| Without OBS and AlphaEdit | 9 | 9 | 3 | 1 | 7 | 64 | 20.262 | 66.6678 | no |
| Without QR | 8 | 11 | 2 | 1 | 7 | 64 | 20.298 | 65.6377 | yes |
| Expansion only | 9 | 10 | 2 | 1 | 7 | 64 | 20.225 | 65.1571 | yes |
| DELLA | 10 | 10 | 3 | 1 | 7 | 64 | 20.386 | 65.5699 | yes |
| Task arithmetic | 9 | 9 | 3 | 1 | 7 | 64 | 20.582 | 65.7415 | no |
| TIES | 10 | 10 | 1 | 1 | 7 | 64 | 20.472 | 65.4024 | yes |
| DARE-TIES | 9 | 10 | 2 | 1 | 7 | 64 | 19.567 | 65.4823 | yes |
| Model Stock | 9 | 9 | 1 | 1 | 7 | 64 | 20.376 | 65.6931 | yes |
| Linear | 9 | 9 | 3 | 1 | 7 | 64 | 20.346 | 65.5002 | yes |

## Qwen2.5-3B-Instruct

| Arm | GSM8K | MATH-500 | IFEval | MBPP+ | ARC-Challenge | EOS | Repeat % | PPL | Retained |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Stock | 13 | 11 | 9 | 2 | 9 | 64 | 21.855 | 53.9746 | yes |
| Fused | 13 | 12 | 11 | 2 | 9 | 64 | 22.456 | 53.6300 | yes |
| Parallel | 13 | 12 | 9 | 3 | 9 | 64 | 21.975 | 53.8299 | yes |
| One sweep | 13 | 12 | 9 | 2 | 9 | 64 | 22.161 | 53.7719 | yes |
| Greedy | 13 | 12 | 8 | 2 | 9 | 64 | 21.634 | 54.2844 | yes |
| Last two blocks | 13 | 11 | 8 | 3 | 9 | 64 | 22.108 | 54.0829 | yes |
| Cold split | 12 | 12 | 9 | 3 | 9 | 64 | 21.908 | 53.0524 | yes |
| Global donor average | 12 | 12 | 9 | 2 | 9 | 64 | 21.957 | 53.6448 | yes |
| Mamba donor | 13 | 12 | 10 | 2 | 9 | 64 | 22.105 | 54.2455 | yes |
| Without OBS and AlphaEdit | 12 | 12 | 8 | 2 | 9 | 64 | 21.793 | 52.8604 | yes |
| Without QR | 13 | 12 | 7 | 2 | 9 | 64 | 22.157 | 53.8048 | yes |
| Expansion only | 13 | 11 | 8 | 3 | 9 | 64 | 21.784 | 54.0069 | yes |
| DELLA | 12 | 12 | 8 | 2 | 9 | 64 | 21.775 | 53.8215 | yes |
| Task arithmetic | 13 | 12 | 9 | 2 | 9 | 64 | 22.259 | 53.7501 | yes |
| TIES | 13 | 12 | 9 | 2 | 9 | 64 | 22.166 | 53.8497 | yes |
| DARE-TIES | 12 | 11 | 8 | 3 | 9 | 64 | 21.645 | 53.8156 | yes |
| Model Stock | 13 | 12 | 9 | 2 | 9 | 64 | 22.145 | 53.7897 | yes |
| Linear | 12 | 12 | 8 | 2 | 9 | 64 | 21.686 | 53.9957 | yes |

## Paired comparisons

The [development manifest](dev_freeze_manifest.json) contains the per-task differences from stock, one-sided 99% bootstrap lower bounds and two-sided exact sign probabilities. Each [result record](results/) includes binary outcomes keyed by question ID. The open panels are small and comparisons are exploratory.
