# Can a blockwise edit improve multi-step reasoning?

Compare Qwen2.5-1.5B-Instruct and Qwen2.5-3B-Instruct with their own descendants. The [checkpoint inventory](models.json) pins both receivers and the additional SmolLM2 and Mamba donors. The [earlier stock failure](historical/stock_abort.json) is preserved with its original panel.

## Development panel

The [original split](historical/development/splits.json) fixes 72 open questions across GSM8K, MATH-500, IFEval, MBPP+ and ARC-Challenge. The selection, covariance and calibration sets precede the 256 worked GSM8K training examples. Each fit example contains at most 920 characters including the question and supplies two intermediate observations and one final observation.

The open, selection, covariance, calibration, fit and [prose](prose.txt) banks are unchanged. Across these active banks the [audit](results/overlap.json) found no exact matches, shared word eight-grams, 50-character windows, matching Python or mathematical syntax trees, or shared token ten-grams in any of the four checkpoint tokenizers. The maximum MiniLM cosine on normalized text was below 0.50. This development check used ten-token windows and covered only the active banks.

## Reserved panel

The [reserved draw](splits.json) uses question text alone. It excludes every active development bank, the unused 144-question panel from the original split and all banks in the [earlier study](historical/splits.json), including MuSR and Minerva Math. Fit and selection enter both as questions and as worked examples. The earlier study used its calibration questions for perplexity. The screen includes the [eight passages used for the initial stock measurements](historical/development/prose.txt) and the seven retained for open validation.

Shuffle the pinned pools with seed 132971 in source order. For GSM8K and MATH-500, try odd row indices first, then even indices if needed. Take up to 16 eligible items per task. Use the same screen for 64 additional GSM8K training questions for greedy rollouts and [seven new prose passages](reserved_prose.txt) for perplexity. None of the 136 reserved texts shares an identifier, normalized text, word eight-gram, token eight-gram in any of the four tokenizers, 50-character window or syntax tree with the exclusion banks.

Require cosine below 0.50 for the hashed lexical projection, the earlier word-pair representation and MiniLM on normalized text. Also encode the original text with the [pinned encoder](results/screen.json), all-MiniLM-L6-v2, using up to 256 tokens, mean pooling and unit normalization. Require cosine below 0.85 against benchmark questions and below 0.50 against the other banks. These checks cannot rule out pretraining exposure.

GSM8K, MATH-500, IFEval and ARC-Challenge each supplied 16 questions. Only one of 378 MBPP+ candidates passed all checks. Its binary result cannot support a reliable comparison of coding ability. Score MBPP+ by the fraction of items that pass both test suites. Check EvalPlus's three-decimal display separately.

## Stock qualification

The [Qwen2.5 Technical Report](https://arxiv.org/pdf/2412.15115), Tables 9 and 10, reports GSM8K accuracies of 73.2% and 86.7% for the 1.5B and 3B instruction models. The panels and scoring protocols here differ, particularly for MBPP+ and MATH-500.

Use each receiver's native chat template. These small-panel floors are prespecified checks for collapse. They are study choices and should not be interpreted as published full-benchmark scores.

| Task | Upstream measure | Minimum correct |
| --- | --- | ---: |
| GSM8K CoT | lm-eval flexible exact match | 4/16 |
| MATH-500 | LightEval pass at one | 2/16 |
| IFEval | lm-eval strict prompt accuracy | 3/16 |
| ARC-Challenge | lm-eval normalized accuracy | 4/16 |
| MBPP+ | EvalPlus extended tests | 1/8 |

For open validation, both stocks must finish and pass before any edit. For every arm, measure 64 greedy rollouts with a 1,536-token cap. Require natural EOS on at least half, with at most a one percentage point drop against stock. Repeated token four-grams may increase by at most one percentage point. Measure perplexity on [seven separate prose passages](prose.txt) and require a ratio of at most 1.010. Retain failed arms.

The open run saved aggregate retention summaries. The reserved worker records each continuation through its first native EOS, or through the cap if no EOS occurs. Exclude EOS and padding, count duplicate four-grams after their first occurrence, and average the fractions across rollouts. A continuation shorter than four tokens contributes zero. For each passage, save the summed negative log likelihood, predicted token count and perplexity. Exclude padding and the first token. Corpus perplexity is the exponential of total negative log likelihood divided by total predicted tokens.

## Interventions

Select 32 SwiGLU channels per layer. Compare four live Gauss-Seidel sweeps with stale updates, one sweep, greedy scale selection, the last two layers, cold initialization, a global donor average, a Mamba target, removal of OBS and covariance protection, a direct logit-space solve, and an unedited expansion. The cold control also disables OBS curvature protection. Its comparison with the fused edit measures the joint effect of changing initialization and removing OBS. The direct solve lifts the result by a pseudoinverse. Record donor Min-K gaps on development text, the zero-increment identity check and FP32 split reconstruction error.

Merge the fused and one-sweep exports with mergekit-yaml. Use the unedited expansion as the common reference for TIES, DARE-TIES, DELLA, Model Stock and task arithmetic. Linear averaging uses the two edited exports alone.

## Replay and custody

Run from this directory with the three domain packages on the Python path and an authenticated Modal client. Keep the archived upstream modules intact because another experiment binds their hashes.

```sh
python stage2_cli.py preflight
python develop.py screen
python develop.py develop
python develop.py freeze
python -S score_frozen.py
```

The freeze requires all 36 exports and their item-level results. For each comparison with the matching stock, resample question pairs 10,000 times with a fixed seed and report the one-sided 99% lower bound and exact two-sided sign probability. These comparisons are exploratory.

Reserved evaluation requires separate approval bound to the scorer, an atomic claim, an exclusive durable lock and a complete checkpoint rehash after volume reload. A failed reservation stays spent. Offline replay of reserved results requires an independent registry commitment.

## Reserved stock checks

Use each task's actual reserved count, including one for MBPP+. Both MBPP+ floors are zero because neither stock exceeded two open successes. Freeze a separate floor for each receiver and task from its open accuracy p and reserved sample count n. Set the floor to zero if at most two open items were correct. Otherwise subtract 3.5 binomial standard errors, using sqrt(p(1-p)/n), then bound the floor below by one reserved item and above by 0.65p. A completely zero stock panel still fails. These checks allow sampling variation and do not guarantee a particular false alarm rate.

Verify the mounted checkpoint inventory again after lock reload. Each reserved evaluation uses a temporary copy of the bound checkpoint files so no development generation cache is reused. The independent registry records a commitment to the complete export. Commit its verified digest in `results/heldout_commitment.sha256` alongside the authorized result for default offline replay. Either `--registry-commitment` or `--claim-commitment` supplies the same digest independently. A conflict with the saved digest fails verification.
