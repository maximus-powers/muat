# Clean-slate dense transformer synthesis

The graph generator reconstructs the trunk from 48 active probes. The prior arm removes the input-conditioned factors. Both arms retain only the fixed tied vocabulary from SmolLM2-135M. The stock model has a pretrained trunk. The comparison uses the unpolished outputs of the 135M graph, without a new readout fit or model selection.

## Open results

Both generated trunks scored zero on GSM8K. There is no evidence here that conditioning improved transfer over the learned prior.

| Checkpoint | GSM8K strict match |
| --- | ---: |
| stock | 3/256 (1.17%) |
| conditioned | 0/256 (0.00%) |
| prior | 0/256 (0.00%) |

The base-model task uses the five demonstrations specified by upstream GSM8K and a generation ceiling of 1,536 tokens. Each partition has 256 problems. The primary outcome is strict match from lm-eval 0.4.13. Both upstream filters must contain all 256 requested IDs exactly once.

The [split record](splits.json) binds the model and dataset revisions, item IDs and blinded screening report. The open and reserved panels passed exact, word and tokenizer n-gram, syntax, 50-character and similarity checks. These checks cannot rule out pretraining exposure. Selection removes similar examples, so the scores do not estimate full benchmark performance.

## Additional open benchmarks

EvalPlus 0.3.1 graded all 164 HumanEval+ tasks in isolated workers with networking disabled. Greedy generation used a 1,536-token ceiling. The base model completed function prefixes directly. These descriptive checks are outside the reserved comparison.

- stock scored 0.000 on HumanEval+.
- conditioned scored 0.000 on HumanEval+.
- prior scored 0.000 on HumanEval+.

## Verification

The [compute record](results/compute.json) includes unsuccessful runs. Run `python stage1.py` with Modal access to repeat the primary open tasks against the stored exports. The shared runtime in [the fusion directory](../../../03_behavioral_algebra/E_empirical_large_experiments/generalist_manifold_denoising_and_fusion/upstream) supplies the worker and the split checks. The manifest binds its Python files and the imported packages.

[Open measurements](results/development.json) | [Development manifest](results/dev_freeze_manifest.json) | [Scorer binding](stage2_scorer/scorer_binding.json)

Run `python -S score_frozen.py` and `sha256sum -c SHA256SUMS` here for offline verification. The open measurements use the hashes of reloaded model exports. Earlier validation artifacts and [the previous protocol](https://github.com/maximus-powers/muat/tree/17a6179465d3b91e15715950adb2d8c3308815c8/04_weight_decoding/E_empirical_large_experiments/clean_slate_dense_transformer_synthesis) document the history of the fits. They contribute no scores to this comparison.

Stage 2 is sealed. The immutable claim key is `clean_slate_dense_transformer_synthesis:upstream_v1:stage2`. Only a separately approved score invocation can reserve it. The worker commits and reloads the lock, then verifies the checkpoint inventory before processing the reserved panel. The read-only export requires the stored commitment. After an authorized export, run `python -S score_frozen.py --claim-commitment "$COMMITMENT"` with the digest returned by the scoring call.

## Stock checks

The [SmolLM2-135M model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) reports 1.4% on five-shot GSM8K. Require at least one strict match in 256 and at least 128 nonblank stock responses. All 256 open strict-match responses contained text. This guards against immediate EOS collapse. The hashed lm-eval samples omit token IDs and stop reasons, so the natural EOS completion rate is unknown. Apply these checks to both panels before evaluating edited checkpoints and during offline verification.
