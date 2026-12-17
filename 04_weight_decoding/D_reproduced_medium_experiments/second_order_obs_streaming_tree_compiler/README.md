# Second-order streaming edits

Fit two causal down-projection updates on 256 complete SmolTalk exchanges. The 56,211 response tokens contribute to each pass. Each response supplies one mean feature vector and one mean residual toward the next-token readout. The second-order solver uses the fit covariance and an EOS penalty. This arm measures a two-block streaming edit. It does not estimate the benefit of tree search.

## Open results

The streaming arm gained one correct answer on ARC-Challenge and two on ARC-Easy. It lost one natural completion and increased open repetition by more than 0.5 percentage points. The retention gate rejected it. The stock mean of the two length-normalized ARC scores was 41.32%, above the [model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/blob/12fd25f77366fa6b3b4b768ec3050bf629380bac/README.md) reference of 37.3%. Differences in harness and item selection limit this sanity check.

| Checkpoint | ARC-Challenge | ARC-Easy | Natural EOS | Repeated 4-grams | Calibration PPL ratio | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| stock | 36.81% | 45.83% | 87.50% | 20.30% | 1.00000 | Reference |
| stream | 37.50% | 46.53% | 85.94% | 21.17% | 1.00004 | Veto |

Each partition has 144 ARC-Challenge and 288 ARC-Easy questions. lm-eval 0.4.13 computes length-normalized accuracy using the checkpoint chat template. ARC scores candidate likelihoods. A separate generation test measures 64 calibration and 64 open dialogue continuations up to the first EOS or 1,536 new tokens. The table reports open generation metrics.

A candidate needs at least 50% natural completion on each panel and may lose at most one percentage point relative to stock. The calibration perplexity ratio must be at most 1.005 with no increase in repeated token four-grams. The comparison panel permits 1.010 and a 0.5 percentage point increase. Any failure vetoes the candidate.

The [split record](splits.json) binds the model and dataset revisions, item IDs and blinded screening report. The open and reserved panels passed exact, word and tokenizer n-gram, syntax, 50-character and similarity checks. These checks cannot rule out pretraining exposure. Selection removes similar examples, so the scores do not estimate full benchmark performance.

## Additional open benchmarks

EvalPlus 0.3.1 graded all 164 HumanEval+ tasks in isolated workers with networking disabled. Greedy generation used a 1,536-token ceiling. Instruct models used the native chat template. These descriptive checks are outside the reserved comparison.

- stock scored 0.104 on HumanEval+.
- stream scored 0.110 on HumanEval+.

## Verification

The [compute record](results/compute.json) includes unsuccessful runs. Run `python stage1.py` with Modal access to repeat the primary open tasks against the stored exports. The shared runtime in [the fusion directory](../../../03_behavioral_algebra/E_empirical_large_experiments/generalist_manifold_denoising_and_fusion/upstream) supplies the worker and the split checks. The manifest binds its Python files and the imported packages.

[Open measurements](results/development.json) | [Development manifest](results/dev_freeze_manifest.json) | [Scorer binding](stage2_scorer/scorer_binding.json)

Run `python -S score_frozen.py` and `sha256sum -c SHA256SUMS` here for offline verification. The open measurements use the hashes of reloaded model exports. Earlier validation artifacts and [the previous protocol](https://github.com/maximus-powers/muat/tree/17a6179465d3b91e15715950adb2d8c3308815c8/04_weight_decoding/D_reproduced_medium_experiments/second_order_obs_streaming_tree_compiler) document the history of the fits. They contribute no scores to this comparison.

Stage 2 is sealed. The immutable claim key is `second_order_obs_streaming_tree_compiler:upstream_v1:stage2`. Only a separately approved score invocation can reserve it. The worker commits and reloads the lock, then verifies the checkpoint inventory before processing the reserved panel. The read-only export requires the stored commitment. After an authorized export, run `python -S score_frozen.py --claim-commitment "$COMMITMENT"` with the digest returned by the scoring call.

## Stock checks

For SmolLM2-135M-Instruct, require a stock mean of at least 37.3% across the two normalized ARC accuracies. Apply these checks to both panels before evaluating edited checkpoints and during offline verification.
