# Compact anchors and verifier purification

This development study tests whether subtracting a smaller base helps transfer a
specialist's predictions, whether a calibrated pool beats its strongest member,
and whether a single small model can absorb execution feedback. The setting is
synthetic four-choice prediction. It cannot establish general coding ability,
a scale law or a theorem.

## Validation findings

The [complete tables](results/validation.md) show little separation in accuracy.
SmolLM2 chose digit 1 on 190 of 192 items. The combined orbit and verifier
readout chose it on 191. Both scored 33.33%. A constant answer can produce
perfect agreement across phrasings even when it is wrong on most problems.
See the [answer counts](results/validation_digit_counts.json) for this limitation.
The validation panel gives no basis to claim general self-improvement.

## Evaluation panel

Each problem has four equivalent prompts. The Python functions rename an
argument and change a docstring. SQLite queries change the table alias. Linear
equations change the unknown and wording. Logic problems rename predicates and
ask for a satisfying assignment count. The continuation is the actual integer
answer, one of 0, 1, 2 or 3. There are no letter keys or option permutations.

An independent hash ordering per domain reserves 16 screen, 32 probe, 64 fit,
48 validation and 64 sealed orbits across the four domains. Each domain contributes
one quarter of each split. The package's hashed split check groups screen and
probe in the calibration partition and binds integer IDs before rendering.
The generator blocks sealed prompts before construction. Only development inputs
enter the captures. The fit partition has no supplied labels. Programs provide
its execution feedback. All phrasings of an orbit stay together.

Across seven pinned tokenizers, decode one non-special token after a colon,
discard nonprintable or replacement text and intersect the exact suffixes.
Of 18,178 common strings, keep the four digits and the 4,092 remaining strings
with smallest worst native token index, breaking ties by text. Center each
4,096-vector of logits by its mean. This is the centered log-ratio of the
conditional shared softmax. Report NLL in nats conditional on the four digits,
item accuracy, the fraction of orbits with four correct predictions and the
fraction with four identical predictions. Agreement can include consistent errors.

## Fixed comparisons

* **Transport.** Add half the coder or math specialist's centered difference
  from the compact or same-scale Qwen base to either receiver. Controls copy
  the specialist, negate the compact difference or shuffle it within split.
  All ten SmolLM2 targets also train native readouts. The dense reconstruction
  error is the root mean square difference from the corresponding target.
* **Pooling.** Cluster hashed prompt character trigrams by spherical k-means
  on screen and probe, using four farthest-first centers and twelve iterations.
  Divide smoothed inverse cluster Brier loss by current four-choice entropy
  floored at 0.05, then normalize over coder, math, SmolLM2 Instruct and
  TinyLlama. Only text and model emissions enter routing. The hard comparator
  maximizes a smoothed accuracy lower bound. The uniform pool averages logits.
  Best single is a retrospective per-metric envelope across the four models.
* **Purification.** Average aligned fit targets over each orbit and repeat that
  mean for its four rows. Compare purified compact transport with its unaveraged
  native counterpart. For self-training use only SmolLM2 emissions. Execute
  each fit problem against 256 distinct integer proposals using Python, SQLite,
  exact fractions or exhaustive truth assignments. Of 65,536 checks, 1,024 are
  in the four-choice alphabet. The others are out-of-range counterfactuals.
  These are synthetic proposals, not sampled generations. Add four log units to
  the verified answer. Compare averaging alone, clamping alone and both.
  Execution supplies supervision, so this does not test unsupervised improvement.

## Native readout

Fit the 4,096 output rows by dual ridge regression on 256 last-token hidden
states. The penalty is 0.01 times the mean diagonal of the training Gram matrix.
Select the largest power-of-two step from 1 through 1/64 passing the 1.01
perplexity ratio on 64 general passages. Abort if none passes. This panel
combines eight settings with eight actions. It is a calibration constraint and
does not measure broad retention.

The decoder unties the SmolLM2 output from its input embedding, rounds the
merged rows to BF16 and leaves every other parameter unchanged. Local row
files contain final values. Installing them once gives a native one-pass model
without donors, verifiers, prompt sets or adapters at inference. Projection uses
FP32 accumulation. The fit check caches the exact log partition outside the
selected rows and updates affected reference logits. The native audit reloads
the model and installs each readout, reusing unchanged body outputs to check
validation logits and all 49,152 vocabulary entries for anchor perplexity.

## Freeze and replay

The manifest records model revisions, environment, development captures and
local tensor digests. Run from this directory on the shared Mac with the
editable behavioral-algebra package. Set OMP_NUM_THREADS, MKL_NUM_THREADS and
VECLIB_MAXIMUM_THREADS to 4 before starting Python. The scripts use four Torch
threads and the shared blocking MPS lock. They require the study's local state
and pinned checkpoint access. Only the checksum verification of tracked files
can run without local receipts.

```sh
python3 resources.py
python3 verify_fit.py
python3 capture.py
python3 analysis_run.py
python3 audit_native.py
python3 freeze.py
python3 score_frozen.py
shasum -a 256 -c SHA256SUMS
(cd stage2_scorer && shasum -a 256 -c SHA256SUMS_STAGE2)
```

For the primary comparisons use 10,000 paired whole-orbit bootstrap draws,
one-sided percentile bounds and alpha 0.025/3. A uses mean compiled accuracy
gain over the four receiver and donor pairs. B uses best single NLL minus pool
NLL with the best model reselected in each draw. Accuracy gain is secondary.
C uses the combined native self-training accuracy gain over unchanged SmolLM2
subject to the anchor gate. Require a strictly positive lower bound. Validation
contrasts are descriptive. The separate release scorer remains sealed.
