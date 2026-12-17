# Targeted block growth on Qwen2.5

**Stage 2 ended before scoring.** The coordinator consumed the single-use
reservation, then halted permanently during the preregistered contamination
check. No L4 worker launched, GPU cost was $0.00, and there were no retries.
The run evaluated and saved zero held-out item scores.

## Why confirmation stopped

The expanded reserved ARC-Challenge slice (`arc_challenge`, 32 items)
triggered the 8-character n-gram guard. In four pairs, a probe and a
reserved text shared at least one short English sequence of eight
characters. The screen checks both 8-grams and 13-grams and counts each
matching pair once. Four overlaps do not establish that four questions
leaked.

There were no exact matches or abstract syntax tree matches. Maximum
cosine similarity was 0.342311, below the 0.50 threshold. Each check had
to pass independently, and the rule allowed zero n-gram overlaps.

The [abort receipt](heldout_abort_receipt.json) records one claim, one
matching lock and zero outputs. The coordinator stopped before it could
write a score file, so `results/confirmation.json` remains absent. All
Stage 2 rows are unmeasured. The reservation cannot be reused.

## Stage 1 open validation

The unmodified lm-eval 0.4.13 harness scored 13 arms on the same 24 open
items, four per task. The 2.013B blueprint used two specialists, Math and
Coder, with complete-answer routing. It answered one more item correctly
than stock 3B (3.086B parameters, 1.533x the blueprint's size) and one
fewer than stock 1.5B or uniform cloning.

| Arm | Correct |
| --- | ---: |
| Two specialists, complete-answer routing | 5/24 |
| First-token routing | 4/24 |
| Stock 1.5B | 6/24 |
| Stock 3B | 4/24 |
| Stock 7B | 6/24 |
| Uniform cloning | 6/24 |
| Cold widening | 3/24 |
| Uncompensated slicing and growth | 3/24 |
| Identity depth only | 6/24 |
| Convex weight average | 2/24 |
| TIES | 1/24 |
| Model Stock | 3/24 |
| DARE | 4/24 |

The one-item lead over stock 3B was uncertain. The fifth percentile of
10,000 paired bootstrap samples stratified by task was -2 items. The
[decision rule](../dev_freeze_manifest.json) required a positive lower
bound and both fluency checks to pass.

Relative to stock 1.5B, blueprint perplexity was 0.99476x baseline,
within the 1.010x limit. The change in repeated four-grams was +2.77
percentage points, above the +1.00 point limit. The [open results](../validation.json)
therefore did not support replacing stock 3B with the blueprint.
