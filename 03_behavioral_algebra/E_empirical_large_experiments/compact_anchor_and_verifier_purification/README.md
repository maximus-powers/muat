# Compact anchors and verifier purification

This development study tests whether subtracting a smaller base helps transfer a
specialist's predictions, whether a calibrated pool beats its strongest member,
and whether a single small model can absorb execution feedback. The setting is
synthetic four-choice prediction. It cannot establish general coding ability,
a scale law or a theorem.

## Validation findings

See the [complete comparison tables](results/validation.md) and
[per-domain prediction counts](results/validation.json). Across 192 validation
items the base SmolLM2 predicted 0, 1, 2 and 3 respectively 39, 106, 35 and 12
times. Its prediction entropy was 1.638 bits out of 2. The broader distribution
comes from Python (32, 5, 2, 9) and SQL (7, 5, 33, 3). Math and logic still
predicted 1 on all 48 items each. Diversity alone provides no evidence of
reasoning or self-improvement.

The pure scale target reached 35.94% on SmolLM2 and 31.25% on TinyLlama.
Compact transport beat same-scale transport by 2.21 percentage points on
average, with a lower bound of -5.21 points. The precision pool had higher
choice NLL than the best single model. The base, combined clamp, unfiltered
and LoRA readouts all scored 31.25%. None of the three primary comparisons
cleared its lower-bound rule. All 18 edits passed the anchor gate.

## Pilot diagnostic

The [archived pilot](results/pilot_digit_index_diagnostic.json) preserves the
original metrics, counts and freeze identity at commit `a71762dde4f9`. That
prompt explicitly listed 0 through 3 and scored one literal answer digit
immediately after `Answer:`. These were answer values, not options 1 through 4.
SmolLM2 chose 1 on 190/192 items (98.96%) and scored 33.33%. A base language
model can favor a familiar list or answer prefix independently of the task.
The pilot cannot distinguish that explanation from other token priors. Its
agreement across phrasings includes repeated errors. It is excluded from
selection and from the new comparison tables.

## Evaluation panel

Each problem has four equivalent prompts. Python functions rename an argument
and change a docstring. SQLite queries change the table alias. Linear equations
change the unknown and wording. Logic problems rename predicates. Each prompt
has four complete continuations in fixed answer order 0 through 3. These are
Python assertions, equivalent one-row SQL queries, integer congruence forms or
statements of the satisfying assignment count. No option labels are scored.

An independent hash ordering within domain reserves 16 screen, 32 probe, 64 fit,
48 validation and 64 sealed orbits in total. Each domain contributes one quarter
of each split. Only opaque IDs participate in the split check. All four phrasings
stay together. The generator checks the seal before construction. Fixed
hand-transcribed calibration and validation keys live outside the model input.
The validation key reproduces the pilot NLLs from its saved emissions. Execution
is confined to fit. After a separate release, the [scorer](stage2_scorer/README.md)
consumes an independently supplied answer key after predictions are frozen.

## Content and shared coordinates

Tokenize each complete prompt and continuation together. Require an unchanged
prompt token prefix and exact decoded text for all seven tokenizers. In one
causal pass per candidate, sum the full-vocabulary log probabilities of every
continuation token, including spaces and punctuation. Divide by the number of
UTF-8 bytes in that continuation. Native byte NLL is the negative score for the
correct continuation. Choice NLL applies a softmax to the four scores. Synthetic
targets and pools have only conditional choice probabilities.

Separately intersect exact printable one-token UTF-8 suffixes after a colon.
Keep the four digits and the 4,092 other strings with smallest worst native
token index, breaking ties by text. Center the 4,096 prompt logits and the four
byte scores separately. This gives dense shared log-ratios plus aligned content
scores without comparing native token indices across families.

## Fixed comparisons

* **Transport.** Add half a Qwen difference to each receiver, SmolLM2-360M or
  TinyLlama. Compact transport uses the coder or math specialist minus the
  0.5B base. Same-scale transport subtracts the general 1.5B base instead.
  Pure scale uses general 1.5B minus 0.5B without either specialist. Thus the
  two control deltas sum to the compact delta before projection. The identical
  pure scale rows under both donor headings are a single control. Other rows
  copy the donor, negate the compact delta or shuffle it within split.
* **Pooling.** Fit four spherical clusters of hashed prompt character trigrams
  on screen and probe using farthest-first centers and twelve iterations.
  Weight coder, math, SmolLM2 Instruct and TinyLlama by smoothed inverse cluster
  Brier loss divided by choice entropy floored at 0.05. Compare with a smoothed
  accuracy lower-bound winner, uniform log pool and retrospective per-metric
  best single. Routing uses only prompt text and model emissions at inference.
* **Purification.** Average aligned targets over four phrasings. For transport
  compare the averaged and unchanged compact targets after compilation. For
  self-training, exhaustively rank the same four constrained branches with
  SmolLM2 alone. These are template completions, not free samples. Deterministic
  fit checks use Python, SQLite, fractions or truth tables. Of 1,024 candidate
  continuations, 256 pass. Add four log units to the verified branch and
  recenter before orbit averaging. Compare clamping alone, averaging alone
  (`unfiltered_self_distillation`, no verifier clamp), and their combination.
  LoRA trains on the identical 256 passing prompt and continuation pairs.
  Execution supplies supervision. No larger teacher participates in these rows.

## Native readouts and budget

Fit only the output head on the 256 fit prompts. Use 4,096 shared rows plus
21 additional native rows for the fit continuation alphabet. Ridge regresses
the dense residual at the prompt and distributes each branch residual equally
over its token positions on the corresponding output rows. Use a penalty of
0.01 times the mean feature Gram diagonal. Truncate the update to rank 16 by
its leading right singular vectors. LoRA uses the same rows and rank, Kaiming
input and zero output initialization, unit multiplier, and one full-batch AdamW
step at 0.001 without weight decay. The loss is ordinary full-vocabulary
cross-entropy on accepted continuation tokens, with the frozen complement
represented by its exact log partition.

Both methods have one full-batch update with a ten-second cap on four CPU
threads after shared feature capture. The [budget receipt](results/validation.json)
records actual times including optimizer initialization. The common cap does
not imply equal elapsed time or FLOPs. This is a one-step RFT comparison.
For every method, select the largest power-of-two step from 1 through 1/64
passing the 1.01 perplexity ratio on the same 64 general passages. Abort if
none passes. The passages combine eight settings and eight actions. This gate
does not measure broad retention.

Untie the output head, merge once into BF16 rows and preserve all input
embeddings. The backbone and rotary buffers use BF16 with FP32 projection.
A standalone readout needs no teacher, adapter or verifier. The native audit
reloads SmolLM2, installs each patch and reuses unchanged hidden states to
check full-vocabulary continuation scores and anchor perplexity. CLR RMSE
compares dense shared prompt coordinates.

## Freeze and replay

The manifest records model revisions, environment, development captures and
local tensor digests. Run from this directory on the shared Mac with the
editable behavioral-algebra package. Set OMP_NUM_THREADS, MKL_NUM_THREADS and
VECLIB_MAXIMUM_THREADS to 4 before starting Python. The scripts use four Torch
threads and the shared blocking MPS lock. Pinned checkpoint bytes stream into
memory, are checked against the LFS digest and never enter the disk cache.
Replay requires the local receipts and pinned checkpoint access. The tracked
checksums can be verified separately.

```sh
python3 resources.py
python3 capture.py
python3 verify_fit.py
python3 training.py
python3 analysis_run.py
python3 audit_native.py
python3 freeze.py
python3 score_frozen.py
sha256sum -c SHA256SUMS
sha256sum -c stage2_scorer/SHA256SUMS_STAGE2
```

For the primary comparisons use 10,000 paired whole-orbit bootstrap draws,
one-sided percentile bounds and alpha 0.025/3. A averages compact minus same-scale
target accuracy over the four receiver and donor pairs. B uses best single NLL minus pool
NLL with the best model reselected in each draw. Accuracy gain is secondary.
C uses the combined native self-training accuracy gain over unchanged SmolLM2
subject to the anchor gate. Require a strictly positive lower bound. Validation
contrasts are descriptive. The separate release scorer remains sealed.
