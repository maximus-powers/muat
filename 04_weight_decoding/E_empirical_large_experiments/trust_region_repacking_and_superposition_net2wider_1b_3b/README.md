# Trust-region repacking and superposition widening

Compare the fitted trusted repack and Superposition-Net2Wider against SmolLM2-1.7B-Instruct. The two outgoing columns for a split are half the parent plus and minus the learned deviation. Layers without an active split receive zero padding. This export can differ from the training graph through BF16 rounding.

## Open results

Both edits exceeded the calibration perplexity limit. Lower repetition on the open panel did not rescue either edit.

| Checkpoint | ARC-Challenge | ARC-Easy | Natural EOS | Repeated 4-grams | Calibration PPL ratio | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| stock | 37.50% | 57.99% | 96.88% | 14.47% | 1.00000 | Reference |
| Superposition-Net2Wider | 38.19% | 59.72% | 98.44% | 8.78% | 1.01399 | Veto |
| TrustRegion-Repack-24L | 37.50% | 58.33% | 100.00% | 9.25% | 1.00793 | Veto |

Each partition has 144 ARC-Challenge and 288 ARC-Easy questions. lm-eval 0.4.13 computes length-normalized accuracy using the checkpoint chat template. ARC scores candidate likelihoods. A separate generation test measures 64 calibration and 64 open dialogue continuations up to the first EOS or 1,536 new tokens. The table reports open generation metrics.

A candidate needs at least 50% natural completion on each panel and may lose at most one percentage point relative to stock. The calibration perplexity ratio must be at most 1.005 with no increase in repeated token four-grams. The comparison panel permits 1.010 and a 0.5 percentage point increase. Any failure vetoes the candidate.

The [split record](splits.json) binds the model and dataset revisions, item IDs and blinded screening report. The open and reserved panels passed exact, word and tokenizer n-gram, syntax, 50-character and similarity checks. These checks cannot rule out pretraining exposure. Selection removes similar examples, so the scores do not estimate full benchmark performance.

## Additional open benchmarks

EvalPlus 0.3.1 graded all 164 HumanEval+ tasks in isolated workers with networking disabled. Greedy generation used a 1,536-token ceiling. Instruct models used the native chat template. These descriptive checks are outside the reserved comparison.

- stock scored 0.293 on HumanEval+.
- Superposition-Net2Wider scored 0.287 on HumanEval+.
- TrustRegion-Repack-24L scored 0.293 on HumanEval+.

LightEval 0.13.0 ran the same 64 MATH-500 problems on each checkpoint with the model chat template and a 1,536-token ceiling. The [transfer receipts](results/transfer.json) contain the upstream results for each checkpoint. The successful environment used vLLM 0.10.1.1 and xxhash 3.5.0. The two 1.7B studies share identical stock transfer measurements, verified against every checkpoint file.

- stock scored 15.62% on the MATH-500 subset.
- Superposition-Net2Wider scored 18.75% on the MATH-500 subset.
- TrustRegion-Repack-24L scored 10.94% on the MATH-500 subset.

## Verification

The [compute record](results/compute.json) includes unsuccessful runs. Run `python stage1.py` with Modal access to repeat the primary open tasks against the stored exports. The shared runtime in [the fusion directory](../../../03_behavioral_algebra/E_empirical_large_experiments/generalist_manifold_denoising_and_fusion/upstream) supplies the worker and the split checks. The manifest binds its Python files and the imported packages.

[Open measurements](results/development.json) | [Development manifest](results/dev_freeze_manifest.json) | [Scorer binding](stage2_scorer/scorer_binding.json)

Run `python -S score_frozen.py` and `sha256sum -c SHA256SUMS` here for offline verification. The open measurements use the hashes of reloaded model exports. Earlier validation artifacts and [the previous protocol](https://github.com/maximus-powers/muat/tree/17a6179465d3b91e15715950adb2d8c3308815c8/04_weight_decoding/E_empirical_large_experiments/trust_region_repacking_and_superposition_net2wider_1b_3b) document the history of the fits. They contribute no scores to this comparison.

Stage 2 is sealed. The immutable claim key is `trust_region_repacking_and_superposition_net2wider_1b_3b:upstream_v1:stage2`. Only a separately approved score invocation can reserve it. The worker commits and reloads the lock, then verifies the checkpoint inventory before processing the reserved panel. The read-only export requires the stored commitment. After an authorized export, run `python -S score_frozen.py --claim-commitment "$COMMITMENT"` with the digest returned by the scoring call.

## Stock checks

For SmolLM2-1.7B-Instruct, require normalized stock accuracy of at least 30% on ARC-Challenge and 50% on ARC-Easy. These are study sanity thresholds. Apply these checks to both panels before evaluating edited checkpoints and during offline verification.
