# Streaming edit evaluation protocol

## Why the panel changed

The first evaluation (`upstream_v1`) used SmolLM2-135M-Instruct. Its open
length-normalized scores were 53/144 on ARC-Challenge and 132/288 on ARC-Easy.
The equally weighted mean was 41.32%. The fixed 37.30% stock floor came from a
model-card reference and omitted a sampling margin. For example, a proportion
of 37.5% on 144 items has binomial standard error 4.03 percentage points.
That example describes a single proportion. The actual mean combines two
different sample sizes.

In call `fc-01MA1EPAMVQSWWP62FDE8Z5SNR`, stock scored 37/144 and 126/288,
a mean of 34.72%. The scorer stopped at stock preflight before evaluating
the edited checkpoint. The claim and lock remain in place, with stock logs
and no commitment. All prior artifacts remain read-only. The
[original freeze](https://github.com/maximus-powers/muat/tree/39d374d9b891aa9f769f93fb61ecdd97a6c73d36/04_weight_decoding/D_reproduced_medium_experiments/second_order_obs_streaming_tree_compiler)
retains the open results and model provenance.

## Fixed inputs and exclusions

The new comparison (`upstream_v2`) reads the original stock and streaming
exports from call `fc-01MA190XKY2DD4T8G34K2QS8RC`. The worker checks all 18
SHA-256 digests against [the source inventory](source.json) after volume
reload and again after copying to local storage. The 256 fitting exchanges,
64 calibration exchanges, compiler settings and retention criteria stay fixed.

[Panel construction](panels.py) uses only questions and dialogue text at
the pinned revisions. It removes all indices from the [previous panels](splits_v1.json)
within each task. [Additional exclusions](other_panel_ids.json) record the
union of the two other ARC studies' indices at the original freeze. The
reserved draw excludes their entire panels. The open draw excludes their
reserved indices and can reuse public examples. Candidates are ordered by
SHA-256 of the study name, version, phase, task and index. Draw the reserved
panel first, then the open panel. Each includes 144 Challenge questions,
288 Easy questions and 64 two-turn exchanges.

Before any claim, screen across panels for normalized exact matches,
8- and 13-word spans, 8-token spans, 50-character matches, canonical syntax
trees and projected similarity at or above 0.50. The final blinded check
compares the reserved panel with fitting, calibration and open text together.
These checks cannot establish absence of pretraining exposure or all semantic
duplicates. The selected items need not represent full benchmark performance.

## Stock and retention rules

Let p be the mean of the two open stock accuracies. Require both reserved
accuracies to be positive and their mean to be at least
`min(0.25, p - 3.5 * sqrt(p * (1 - p) / 144))`. Using the smaller task size
gives a conservative margin. For independent binomial tasks, the plug-in
standard error of the mean is
`sqrt(p_C * (1 - p_C) / 144 + p_E * (1 - p_E) / 288) / 2`.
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

The first open attempt completed ARC and dialogue evaluation but retained
GPU memory when the code engine started. The engine stopped before
generating code. The complete run uses the same inputs and starts the
dialogue evaluation in its own process so that it releases GPU memory on
exit. Both attempts returned identical ARC scores for each checkpoint.
The compute record includes both attempts.

## Custody

The single-use key is `second_order_obs_streaming_tree_compiler:upstream_v2:stage2`.
A separately authorized invocation must verify the binding and read back the
committed lock before scoring. Only the new key and directory receive writes.
The stock check precedes edited scoring. A completed result is committed by
SHA-256. The read-only export checks the lock and registry, then writes the
canonical receipt and its digest. A local digest can verify file consistency.
Use the independently recorded registry commitment to authenticate an export.
