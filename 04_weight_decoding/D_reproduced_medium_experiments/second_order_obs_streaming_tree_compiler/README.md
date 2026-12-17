# Second-order streaming edits

This study compares two frozen [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) checkpoints. The streaming edit updates two causal down-projections. Each of 256 SmolTalk exchanges contributes a mean feature vector and a mean residual toward the next-token readout. Each pass covers 56,211 response tokens. The second-order solver uses the fit covariance and an EOS penalty. This comparison cannot isolate the benefit of tree search.

## Open comparison

| Checkpoint | ARC-Challenge | ARC-Easy | ARC mean | Natural EOS | Repeated 4-grams | Response PPL | HumanEval+ | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| stock | 38/144 | 120/288 | 34.03% | 82.81% | 28.62% | 2.36570 | 17/164 | Reference |
| stream | 40/144 | 120/288 | 34.72% | 85.94% | 25.91% | 2.36538 | 18/164 | Pass |

The edit gained two Challenge answers and tied on Easy. Natural completion rose by two responses and repetition fell by 2.72 percentage points. The calibration perplexity ratio was 1.00004. These open differences do not establish a general advantage.

ARC uses zero-shot length-normalized accuracy from lm-eval 0.4.13. The mean weights the two tasks equally. The dialogue columns describe 64 fresh open continuations, with a separate 64-example calibration panel. HumanEval+ uses EvalPlus 0.3.1 on the same 164 public tasks as before. It is an open diagnostic only.

[Measurements](results/development.json) | [Code evaluation](results/transfer.json) | [Compute](results/compute.json) | [Protocol](protocol.md)

## Stock preflight

The previous evaluation (`upstream_v1`) stopped at stock preflight. Its 37.30% floor omitted a sampling margin. For scale, 37.5% on 144 items has a binomial standard error of 4.03 percentage points. The measured means were 41.32% open and 34.72% reserved across two tasks. No edited checkpoint was evaluated on the old reserved panel. The original claim, lock and stock logs remain read-only.

The new comparison (`upstream_v2`) uses the identical [checkpoint inventory](source.json). The [open and reserved panels](splits.json) are disjoint from one another and from both earlier panels. With an open mean of 34.03%, the conservative standard error is 3.9484 percentage points. The stock floor is 20.208538%, 3.500 standard errors below the mean. The [protocol](protocol.md) defines the exact formula and screening limits.

## Verification

From this directory, run `python -S score_frozen.py` and `sha256sum -c SHA256SUMS.txt`. The [manifest](results/dev_freeze_manifest.json) binds the measurements, [shared runtime](../../../03_behavioral_algebra/E_empirical_large_experiments/generalist_manifold_denoising_and_fusion/upstream) and package sources. The [binding](stage2_scorer/scorer_binding.json) identifies the single-use scorer. Historical validation records here describe earlier models and do not enter this freeze.

With Python 3.13 and Modal access, `python stage1.py` repeats only the open measurements against read-only exports. Stage 2 remains sealed under `second_order_obs_streaming_tree_compiler:upstream_v2:stage2`. Scoring requires separate human approval. After authorized export, commit both `results/heldout_receipt.json` and `results/heldout_commitment.sha256`. Run `python -S score_frozen.py` for local replay or `python -S score_frozen.py --claim-commitment "$COMMITMENT"` with the independently recorded digest.
