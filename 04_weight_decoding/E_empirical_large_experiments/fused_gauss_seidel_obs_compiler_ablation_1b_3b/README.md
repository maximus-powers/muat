# Can a blockwise edit improve multi-step reasoning?

Compare Qwen2.5-1.5B-Instruct and Qwen2.5-3B-Instruct with their own descendants. The [checkpoint inventory](models.json) pins both receivers and the additional SmolLM2 and Mamba donors. The [earlier stock failure](historical/stock_abort.json) is preserved with its original panel.

## Development panel

The [original split](historical/development/splits.json) fixes 72 open questions across GSM8K, MATH-500, IFEval, MBPP+ and ARC-Challenge. The selection, covariance and calibration sets precede the 256 worked GSM8K training examples. Each fit example contains at most 920 characters including the question and supplies two intermediate observations and one final observation.

The open, selection, covariance, calibration, fit and [prose](prose.txt) banks are unchanged. Across these active banks the [audit](results/overlap.json) found no exact matches, shared word eight-grams, 50-character windows, matching Python or mathematical syntax trees, or shared token ten-grams in any of the four checkpoint tokenizers. The maximum MiniLM cosine on normalized text was below 0.50. This development check used ten-token windows and covered only the active banks.

## Reserved panel

The previous confirmation stopped before it finished. Its [questions and rollout IDs](historical/prior_confirmation/splits.json) and [prose](historical/prior_confirmation/reserved_prose.txt) are retired. The [fresh draw](splits.json) excludes them, every active development bank, the unused 144 questions in the [original split](historical/development/splits.json), and the [earlier banks](historical/splits.json), including MuSR and Minerva Math. Fit and selection enter as questions and as worked examples. The screen includes both the seven open passages and the original eight.

The [CPU audit](confirmation/overlap.json) found no shared IDs, normalized text, word eight-grams, token eight-grams in four tokenizers, 50-character windows or Python or mathematical syntax trees across the 136 new texts and those banks. Hashed lexical and word-pair cosines must stay below 0.50 everywhere. The [pinned MiniLM encoder](confirmation/screen.json) scores original and normalized text using mean pooling over at most 256 tokens. Both cosines must stay below 0.50 against worked examples, probes, fit, calibration, covariance, prose and rollout banks. Screening cannot rule out pretraining exposure.

Shuffle each pool with seed 132971 in source order. Prefer odd indices for GSM8K and MATH-500. MATH-500, IFEval and ARC-Challenge each supplied 16 questions below 0.50 against every bank. Only 15 of 1,319 GSM8K questions passed that rule. The sixteenth had the lowest remaining benchmark cosine, 0.50633, below a benchmark-only limit of 0.51. Of 378 MBPP+ tasks, zero qualified below 0.50 and one qualified below 0.85 against benchmark questions (maximum 0.56151). Its joint base and extended test result is binary. Check the three-decimal EvalPlus display separately. This one item cannot support a reliable comparison of coding ability.

All 64 rollout prompts and [seven passages](reserved_prose.txt) stayed below 0.50 against every bank. Only 26 GSM8K training questions qualified. The other 38 come from the pinned MATH prealgebra training split, with IDs starting at 7,473. Screen rollouts against the new benchmark and prose panels too. Take the first seven eligible [passages](confirmation/passages.txt). The change in rollout sources limits direct comparison with open retention rates.

## Open stock qualification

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
python -S score_frozen.py
```

The freeze requires all 36 exports and their item-level results. For each comparison with the matching stock, resample question pairs 10,000 times with a fixed seed and report the one-sided 99% lower bound and exact two-sided sign probability. These comparisons are exploratory.

The coordinator checks external approval bound to the scorer. It claims `fused_gauss_seidel_obs_compiler_ablation_1b_3b:isolated_l40s:stage2` once, commits an exclusive lock under `isolated_l40s`, then reloads and verifies all checkpoints and open records under `upstream_v1`. A failure leaves the reservation spent. Earlier locks and outputs are outside the new reservation.

Both stocks must pass before the other 34 arms run. At most ten single-use L40S workers run concurrently, without retries. Each reloads the read-only volume and checks the coordinator call, claim, lock, arm authorization and absence of a final result before reading reserved inputs. Upstream evaluation uses a temporary checkpoint copy. Retention runs in a separate Python process that releases its CUDA allocations on exit.

The coordinator records worker calls, item scores, paired comparisons, 2,304 continuations and 252 passage losses. It commits the complete export and records its digest independently in the registry. Offline replay verifies both the digest and the measurements.

## Reserved stock checks

For each receiver and task, use open stock accuracy p and the actual reserved count n. Set the floor to zero for at most two open successes. Otherwise use the smaller of 0.65p and max(0, p - 3.5 sqrt(p(1-p)/n)). This gives zero for both MBPP+ stocks and for 1.5B IFEval (3/16). An entirely zero stock panel still fails. The margin allows for sampling variability without guaranteeing a particular false alarm rate.

Save the independent registry digest in `results/heldout_commitment.sha256` alongside the authorized export. Either `--registry-commitment` or `--claim-commitment` supplies the digest independently. A conflict with the saved digest fails verification.
