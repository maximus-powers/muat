# Streaming edit evaluation protocol

## Why the panel changed

The first evaluation used SmolLM2-135M-Instruct. Its open
length-normalized scores were 53/144 on ARC-Challenge and 132/288 on ARC-Easy.
The equally weighted mean was 41.32%. The fixed 37.30% stock floor came from a
model-card reference and omitted a sampling margin. For example, a proportion
of 37.5% on 144 items has binomial standard error 4.03 percentage points.
That example describes a single proportion. The actual mean combines two
different sample sizes.

On the original reserved panel, stock scored 37/144 and 126/288,
a mean of 34.72%. The scorer stopped at stock preflight before evaluating
the edited checkpoint. The claim and lock remain in place, with stock logs
and no commitment. All prior artifacts remain read-only.

## Fixed inputs and exclusions

The new comparison reuses the original stock and streaming exports.
The worker checks all 18 SHA-256 digests against [the source inventory](source.json)
after volume reload and again after copying to local storage. The 256 fitting
exchanges, 64 calibration exchanges, compiler settings and retention criteria
stay fixed.

[Panel construction](panels.py) reads questions and dialogue text at the
pinned revisions. Verify the text digests of the [original fitting, calibration,
open and reserved sets](splits_v1.json), the [earlier development run](earlier_open.json)
and the [measured development run](measured_open.json). The earlier run also
records normalized text in task index order. The two development runs share
102 Challenge items, 179 Easy items and 50 dialogues. Assess the measured
development panel against the four original sets for disclosure only.
Its MiniLM maximum exceeds the confirmation threshold.

For confirmation, exclude every index in these six sets within each task.
Also exclude [all recorded indices](other_panel_ids.json) from the two other
ARC studies. Those studies contribute index exclusions only. The measured
development panel excluded their reserved indices.

Check every candidate against all six sets across tasks. Reject normalized
exact matches, shared 8- or 13-word spans, shared tokenizer 8-grams, verbatim
50-character matches and matching canonical syntax trees. For example,
ARC-Easy items 317 and 1201 have identical text. Excluding the first by
index alone would leave the second eligible.

Require hashed lexical cosine below 0.50. Separately encode normalized
text with [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
at the revision in [the split record](splits.json). Use Unicode NFKC, case
folding and collapsed whitespace. Truncate at 256 tokens, mean pool the
nonpadding token states and normalize each vector to unit length. Require
dense cosine below 0.50 against fitting and calibration and below 0.85
against each other panel. Apply limits before rounding diagnostic cosines
to nine decimal places.

The lexical and index screens left 38 Challenge and 162 Easy questions.
Two Easy questions failed the dense screen. Keep every surviving question
and the first 64 eligible two-turn dialogues in ascending order of the
SHA-256 digest of study name, version, phase, task and index. Store indices
in numeric order. No confirmation answers enter selection.

The smaller reserved panel reduces statistical power. One more correct
Challenge answer changes the reserved mean by 1.32 percentage points,
compared with 0.35 points on the open panel. Screening can change the mix
of questions. The results need not represent the full benchmark, and the
checks cannot rule out pretraining exposure or all semantic duplicates.

## Stock and retention rules

Let p be the mean of the two open stock accuracies. Require both reserved
accuracies to be positive and their mean to be at least
`max(0, p - 3.5 * sqrt(p * (1 - p) / 38))`. Using the smaller reserved task size
gives a conservative margin. For independent binomial tasks, the plug-in
standard error of the mean is
`sqrt(p_C * (1 - p_C) / 38 + p_E * (1 - p_E) / 160) / 2`.
The margin is a diagnostic for collapse. It gives no guarantee against
sampling fluctuations or distribution shift. A stock failure stops the run
before the streaming checkpoint is evaluated.

Use lm-eval 0.4.13 with zero demonstrations, native chat formatting and
length-normalized likelihood. Generate greedily through natural EOS or
1,536 new tokens. For each of calibration and comparison, require stock
and candidate EOS rates of at least 50% and a decline of at most one
percentage point. Cap the response perplexity ratio at 1.005 on calibration
and 1.010 on comparison. Permit no increase in repeated token four-grams on
calibration and at most 0.5 percentage points on comparison. Any failure
vetoes the edit.

All 164 HumanEval+ tasks were public in the first comparison. Repeat this
open diagnostic with greedy decoding and EvalPlus 0.3.1 in isolated grading
workers without network access. Require stock pass@1 above 2% and check
that 2% is at least 3.5 binomial standard errors below the open rate for
164 tasks. There are no unseen HumanEval+ tasks for a reserved comparison.

## Open run history

The earlier open comparison took two attempts. The first stopped before
code generation because the dialogue process retained GPU memory. The
second separated those processes. A later question-only audit found
overlap with the previous panels, including two word-span matches in the
open draw and an exact match in the reserved draw. Both panels were
replaced before any claim. The replacement reserved draw
still contained 10 Challenge questions, 44 Easy questions and one dialogue
from the earlier development run. We replaced that draw before scoring,
keeping the measured open panel and both checkpoint exports fixed.
The [compute record](results/compute.json) includes all attempts.
The open worker retained aggregate scores and output digests. Its temporary
sample logs and individual dialogue rollouts were unavailable for paired analysis.

## Custody

The [scorer binding](stage2_scorer/scorer_binding.json) identifies the single-use key.
A separately authorized invocation must verify the binding and read back the
committed lock before scoring. Only the new key and directory receive writes.
The stock check precedes edited scoring. A completed result is committed by
SHA-256. The read-only export checks the lock and registry, then writes the
canonical receipt and its digest. A local digest can verify file consistency.
Use the independently recorded registry commitment to authenticate an export.
