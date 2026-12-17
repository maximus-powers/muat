# Generalist manifold denoising and fusion

Compare two specialists from the same SmolLM2-135M initialization with their stock model and two weight merges. The Python and fraction checkpoints both come from seed 101 at update 88. MergeKit 0.1.4 ran its linear and spherical interpolation recipes at equal weight. The original specialist training data remain a limitation. This comparison tests transfer of the fitted weights, without refitting a router or a denoiser.

## Open results

Neither merge beat the stronger donor. Both scored one fewer correct response than stock. The small number of successes limits precision.

| Checkpoint | GSM8K strict match |
| --- | ---: |
| stock | 6/256 (2.34%) |
| fraction | 1/256 (0.39%) |
| linear | 5/256 (1.95%) |
| python | 5/256 (1.95%) |
| slerp | 5/256 (1.95%) |

The base-model task uses the five demonstrations specified by upstream GSM8K and a generation ceiling of 1,536 tokens. Each partition has 256 problems. The primary outcome is strict match from lm-eval 0.4.13. Both upstream filters must contain all 256 requested IDs exactly once.

The [split record](splits.json) binds the model and dataset revisions, item IDs and blinded screening report. The open and reserved panels passed exact, word and tokenizer n-gram, syntax, 50-character and similarity checks. These checks cannot rule out pretraining exposure. Selection removes similar examples, so the scores do not estimate full benchmark performance.

## Verification

The [compute record](results/compute.json) includes unsuccessful runs. Run `python stage1.py` with Modal access to repeat the primary open tasks against the stored exports. The shared runtime in [the fusion directory](../../../03_behavioral_algebra/E_empirical_large_experiments/generalist_manifold_denoising_and_fusion/upstream) supplies the worker and the split checks. The manifest binds its Python files and the imported packages.

[Open measurements](results/development.json) | [Development manifest](results/dev_freeze_manifest.json) | [Scorer binding](stage2_scorer/scorer_binding.json)

Run `python -S score_frozen.py` and `sha256sum -c SHA256SUMS` here for offline verification. The open measurements use the hashes of reloaded model exports. Earlier validation artifacts and [the previous protocol](https://github.com/maximus-powers/muat/tree/17a6179465d3b91e15715950adb2d8c3308815c8/03_behavioral_algebra/E_empirical_large_experiments/generalist_manifold_denoising_and_fusion) document the history of the fits. They contribute no scores to this comparison.

Stage 2 is sealed. The immutable claim key is `generalist_manifold_denoising_and_fusion:upstream_v1:stage2`. Only a separately approved score invocation can reserve it. The worker commits and reloads the lock, then verifies the checkpoint inventory before processing the reserved panel. The read-only export requires the stored commitment. After an authorized export, run `python -S score_frozen.py --claim-commitment "$COMMITMENT"` with the digest returned by the scoring call.

## Stock checks

The [SmolLM2-135M model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) reports 1.4% on five-shot GSM8K. Require at least one strict match in 256 and at least 128 nonblank stock responses. All 256 open strict-match responses contained text. This guards against immediate EOS collapse. The hashed lm-eval samples omit token IDs and stop reasons, so the natural EOS completion rate is unknown. Apply these checks to both panels before evaluating edited checkpoints and during offline verification.
