# Does a reasoning trajectory transfer across scales?

The intervention changes two output rows of a 1.5B or 3B Qwen2.5 receiver. It asks whether the geometry of a larger model's reasoning traces changes downstream performance. The traces are teacher-forced solutions, so these observations cannot establish how the model would reason by itself.

## Measurements

The [checkpoint list](models.json) and [weight digests](metadata.json) pin the snapshots. Indices 2 through 13 cover the base ladder from 1.5B to 32B, the corresponding instruction or reasoning models and two code models. The two smaller entries are historical metadata. A single-layer streamer verifies every weight shard before use. The limit of 1,100,000,000 active CUDA bytes applies to activation capture, distinct from full-model generation by the upstream evaluators.

For each of 64 open GSM8K training problems, measure the final normalized hidden state after the question, two intermediate steps and the completed solution. Instruction and reasoning models use their own generation templates. Base models continue the raw question. A newline versus period log-probability difference records a local continuation preference. It is never used for benchmark credit.

Remove the rank-two scale span of the five base models from the reasoning-minus-base 32B contrast. Orient 32 receiver directions by the corresponding instruction contrast. Project by nonnegative least squares and constrain the RMS shift on the fit panel to 0.25. The two updates are opposite. Untying the output head preserves input embeddings. [Projection measurements](results/projection.json) describe the fitted updates. The code checkpoints and intermediate reasoning checkpoint provide descriptive captures outside the fit.

## Evaluation

The [screened indices](splits.json) select 16 open and 32 reserved items per task. Review raw continuation against its own unedited checkpoint. Report the instruction model separately. GSM8K-CoT uses the upstream eight examples and flexible extraction. MATH-500 uses the upstream LightEval problem prompt and pass-at-one metric. Both commands request 1,536 tokens. The [protocol](protocol.md) explains how the exported generation settings affect this limit. A small sample can detect a broken pipeline but cannot support broad capability claims.

## Screening before reservation

**Stage 2 remains sealed for upstream_v2.** The [protocol](protocol.md)
describes the earlier interruption. LightEval 0.13.0 raised a TypeError
while combining list and tuple stop sequences in
`TransformersModel._padded_greedy_until` on the four-shot 1.5B base
MATH-500 prompt. The `upstream_v1` run stopped before evaluating any
edited model. Its partial record remains read-only. Both new panels
exclude all prior open and reserved indices. We reused the identical
[verified checkpoints](results/reuse.json) without fitting new edits.

The [CPU screen](results/semantic.json) found zero overlaps. The largest
dense cosine was 0.6178 between open and reserved examples and 0.7059
across all bank pairs, below 0.85. Each lexical comparison passed at
0.50. The [cross-version screen](results/cross_version.json) also passed
for all 6,144 comparisons of new reserved questions with previous open
and reserved questions. The [Min-K% certificate](results/mink.json) measures the gap in
mean log probability over the least likely fifth of tokens between
a fixed public question and its renamed counterpart.

| Checkpoint | GSM8K-CoT gap | MATH-500 gap |
| --- | ---: | ---: |
| 1.5B base | -1.9199 | -0.3411 |
| 1.5B cone | -1.9194 | -0.3411 |
| 1.5B Instruct | -1.3889 | -0.0671 |
| 3B base | 0.0716 | 0.6167 |
| 3B cone | 0.0967 | 0.6166 |
| 3B Instruct | 0.1389 | 0.4173 |
| 32B base | 0.1753 | 2.1327 |
| 32B R1-Distill | -0.3138 | 0.0093 |

Fifteen of sixteen cells passed. The 32B base MATH-500 gap exceeded the
strict cutoff of 2.0. Since both edits depend on this checkpoint, neither
is eligible for MATH-500. The four references remain eligible. All six
GSM8K-CoT cells passed. A single canary pair per task cannot establish
whether a model saw the benchmark during training.

## Open results

| Qwen2.5 receiver | GSM8K-CoT | MATH-500 |
| --- | ---: | ---: |
| [1.5B base](results/2_base.json) | 13/16 | 3/16 |
| [1.5B cone](results/2_cone.json) | 13/16 | Quarantined |
| [1.5B Instruct](results/3_base.json) | 11/16 | 7/16 |
| [3B base](results/4_base.json) | 13/16 | 3/16 |
| [3B cone](results/4_cone.json) | 13/16 | Quarantined |
| [3B Instruct](results/5_base.json) | 15/16 | 11/16 |

Both edits tied their corresponding base on GSM8K-CoT. Equal totals
on 16 questions do not establish equivalence. MATH-500 reports stock
and instruction references only. The [reloaded evidence](results/open_reload.json)
covers all ten eligible cells, including four demonstrations on each
of the 16 items for each MATH-500 base checkpoint.

## Reproduction

Use the installed behavioral-fingerprinting and behavioral-algebra
packages and an authenticated Modal client. The worker isolates LightEval
and vLLM in Python 3.12. The original volume is required. Run the
following commands from the study directory in a clean copy. Development
skips existing receipts. The offline check uses only the standard library.

```sh
python stage2_cli.py preflight
python develop.py screen
python develop.py canaries
python develop.py develop
python develop.py freeze
python -S score_frozen.py
```

The reserved key is
`frontier_scale_deltas_and_cot_trajectory_cones:upstream_v2:stage2`.
Reservation requires a separate human authorization bound to the exact
scorer digest. A spent claim cannot be reused. For offline replay with
a reserved export, use `--registry-commitment` with the independently
retrieved 64-digit digest from the claim registry's `:commitment` entry,
or commit that digest in `results/heldout_commitment.sha256`. A digest
computed from the submitted output cannot establish its provenance.
