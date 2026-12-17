# Can a blockwise edit improve multi-step reasoning?

Compare Qwen2.5-1.5B-Instruct and Qwen2.5-3B-Instruct with their own descendants. The [checkpoint inventory](models.json) pins both receivers and the additional SmolLM2 and Mamba donors. The [earlier stock failure](historical/stock_abort.json) is preserved with its original panel. Replay that run at commit 77b7a7e07201d7efea2ae2ffaeaaa24b1bc02fc1.

## Development panel

The [split plan](splits.json) fixes 72 open questions and twice as many reserved questions. Allocate the selection, covariance and calibration sets before the 256 worked GSM8K training examples. The fit pool includes training solutions up to 920 characters including the question. Each trajectory supplies two intermediate observations and one final observation.

Screen across panels before inference. Exact text, word eight-grams, tokenizer ten-grams, 50-character windows and syntax must have zero matches. Any matching longer n-gram contains a matching minimum-length prefix. Screen the four checkpoint tokenizers independently. The semantic test uses cosine similarity of mean-pooled all-MiniLM-L6-v2 representations truncated at 256 tokens. Reject similarities at or above 0.50. The [screen receipt](results/screen.json) binds the plan. None of these checks excludes pretraining contamination.

## Stock qualification

The [Qwen2.5 Technical Report](https://arxiv.org/pdf/2412.15115), Tables 9 and 10, reports GSM8K accuracies of 73.2% and 86.7% for the 1.5B and 3B instruction models. The panels and scoring protocols here differ, particularly for MBPP+ and MATH-500.

Use each receiver's native chat template. These small-panel floors are prespecified checks for collapse. They are study choices and should not be interpreted as published full-benchmark scores.

| Task | Upstream measure | Minimum correct |
| --- | --- | ---: |
| GSM8K CoT | lm-eval flexible exact match | 4/16 |
| MATH-500 | LightEval pass at one | 2/16 |
| IFEval | lm-eval strict prompt accuracy | 3/16 |
| ARC Challenge | lm-eval normalized accuracy | 4/16 |
| MBPP+ | EvalPlus extended tests | 1/8 |

Both stocks must finish and pass before any edit. For every arm, measure 64 greedy rollouts with a 1,536-token cap. Require natural EOS on at least half, with at most a one percentage point drop against stock. Repeated token four-grams may increase by at most one percentage point. Measure perplexity on [seven separate prose passages](prose.txt) and require a ratio of at most 1.010. Retain failed arms.

## Interventions

Select 32 SwiGLU channels per layer. Compare four live Gauss-Seidel sweeps with stale updates, one sweep, greedy scale selection, the last two layers, cold initialization, a global donor average, a Mamba target, removal of OBS and covariance protection, a direct logit-space solve, and an unedited expansion. The direct solve lifts the result by a pseudoinverse. Record donor Min-K gaps on development text, the zero-increment identity check and FP32 split reconstruction error.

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

Freeze a separate floor for each receiver and task from its open accuracy p and reserved sample count n. Set the floor to zero if at most two open items were correct. Otherwise subtract 3.5 binomial standard errors, using sqrt(p(1-p)/n), then bound the floor below by one reserved item and above by 0.65p. A completely zero stock panel still fails. These checks allow sampling variation and do not guarantee a particular false alarm rate.

Verify the mounted checkpoint inventory again after lock reload. Each reserved evaluation uses a temporary copy of the bound checkpoint files so no development generation cache is reused. The independent registry records a commitment to the complete export. Commit its verified digest in `results/heldout_commitment.sha256` alongside the authorized result for default offline replay. Either `--registry-commitment` or `--claim-commitment` supplies the same digest independently. A conflict with the saved digest fails verification.
