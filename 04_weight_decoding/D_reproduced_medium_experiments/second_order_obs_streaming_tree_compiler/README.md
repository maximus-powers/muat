# Second-order streaming edits

This study compares two frozen [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) checkpoints. The streaming edit updates two causal down-projections. Each of 256 SmolTalk exchanges contributes a mean feature vector and a mean residual toward the next-token readout. Each pass covers 56,211 response tokens. The second-order solver uses the fit covariance and an EOS penalty. This comparison cannot isolate the benefit of tree search.

## Open comparison

| Checkpoint | ARC-Challenge | ARC-Easy | ARC mean | Natural EOS | Repeated 4-grams | Response PPL | HumanEval+ | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| stock | 37/144 | 118/288 | 33.33% | 85.94% | 26.31% | 2.52119 | 17/164 | Reference |
| stream | 39/144 | 119/288 | 34.20% | 85.94% | 26.35% | 2.52074 | 18/164 | Pass |

The edit gained two correct Challenge answers and one Easy answer. Both checkpoints ended 55 of 64 responses naturally. Repetition rose by 0.04 percentage points, within the 0.5-point allowance. The calibration perplexity ratio was 1.00004. These open differences do not establish a general advantage.

ARC uses zero-shot length-normalized accuracy from lm-eval 0.4.13. The mean weights the two tasks equally. The dialogue columns describe 64 open continuations, with a separate 64-example calibration panel. HumanEval+ uses EvalPlus 0.3.1 on the same 164 public tasks as before. It is an open diagnostic only.

[Measurements](results/development.json) | [Code evaluation](results/transfer.json) | [Compute](results/compute.json) | [Protocol](protocol.md)

## Stock preflight

The previous evaluation (`upstream_v1`) stopped at stock preflight. Its 37.30% floor omitted a sampling margin. For scale, 37.5% on 144 items has a binomial standard error of 4.03 percentage points. The measured means were 41.32% open and 34.72% reserved across two tasks. No edited checkpoint was evaluated on the old reserved panel. The original claim, lock and stock logs remain read-only.

The new comparison (`upstream_v2`) uses the identical [checkpoint inventory](source.json). The [open and reserved panels](splits.json) share no indices with each other or either earlier panel. Screening against fitting, calibration and both prior panels gave a maximum lexical cosine of 0.499959 for open. For reserved, adding the new open panel gave 0.499894. Neither screen found any exact, word-span, token-span, 50-character or syntax matches.

Only 51 Challenge and 243 Easy questions remained eligible for reserved use. The reserved panel uses 48 and 192 respectively, reducing statistical power. A single Challenge answer shifts its mean by 1.04 percentage points. With an open stock mean of 33.33%, the conservative standard error is 6.8041 percentage points. The stock floor is 9.518850%, 3.5 standard errors below the mean. The [protocol](protocol.md) gives the formula and screening limits.

## Verification

From this directory, run `python -S score_frozen.py` and `sha256sum -c SHA256SUMS.txt`. The [manifest](results/dev_freeze_manifest.json) binds the measurements, [shared runtime](../../../03_behavioral_algebra/E_empirical_large_experiments/generalist_manifold_denoising_and_fusion/upstream) and package sources. The [binding](stage2_scorer/scorer_binding.json) identifies the single-use scorer. Historical validation records here describe earlier models and do not enter this freeze.

Run `pytest -q` for the offline checks. To include the full cross-version regression, set `MUAT_QUESTION_CACHE` to the directory of blinded inputs used by [the panel generator](panels.py). The following commands populate the cache separately and run the full suite from this directory.

```sh
export MUAT_QUESTION_CACHE="$(mktemp -d)"
python - <<'PYTHON'
import os
from pathlib import Path
from stage2_cli import configure

configure()
import screen

screen.cache_questions(Path(os.environ["MUAT_QUESTION_CACHE"]))
PYTHON
pytest -q
```

With Python 3.13 and Modal access, `python stage1.py` repeats only the open measurements against read-only exports. Stage 2 remains sealed under `second_order_obs_streaming_tree_compiler:upstream_v2:stage2`. Scoring requires separate human approval. After authorized export, commit both `results/heldout_receipt.json` and `results/heldout_commitment.sha256`. Run `python -S score_frozen.py` for local replay or `python -S score_frozen.py --claim-commitment "$COMMITMENT"` with the independently recorded digest.
