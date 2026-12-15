# Do different relation endings improve paraphrase transfer?

At 32 edits, changing five post-subject verbs reduced paraphrase flips
from 8 to 5 of 64 on Pythia-70M and from 15 to 11 of 64 on SmolLM2-135M.
Study 0.5.2 is a paired exploratory reuse of the 4C evaluation split.
It tests these five substitutions together. It provides no independent
source-blind replication or general conclusion about context diversity.

## Source access at the development freeze

**Source exposure.** Source inspection displayed the first line of evaluation
subject names and the 32 control names before fitting. This breaks strict
source blindness. No evaluation panel was constructed or scored, no evaluation
anchors were inspected and no historical evaluation results were read.
The manifest distinguishes these program-level access flags from source
exposure. The original evaluation split is reused from an earlier study.

## Frozen evaluation

The primary contrast is SuffixDiverse-6Frame minus PrefixOnly-1Frame at
32 edits, separately for each model. A flip requires a Base miss followed
by a target top-1 prediction. Each subject contributes two paraphrases.
Intervals are percentile 95% confidence intervals from 10,000 paired
bootstrap draws, resampling subjects with both paraphrases together.
Rate differences are in percentage points (pp). Exact two-sided McNemar
tests use binary raw hits per subject on either or both paraphrases.
Wins and losses count subjects for whom only one arm meets that criterion,
with SuffixDiverse wins first.

| Model | Flip difference, pp [95% CI] | Any hit, wins/losses (p) | Both hit, wins/losses (p) |
| --- | ---: | ---: | ---: |
| Pythia-70M | -4.6875 [-10.9375, 1.5625] | 1/4 (0.375) | 0/0 (1) |
| SmolLM2-135M | -6.25 [-12.5, -1.5625] | 0/4 (0.125) | 0/0 (1) |

Pythia's interval includes zero. SmolLM2's interval is below zero, with
only four discordant subjects on the any-hit endpoint. The exact tests
address different binary outcomes from the flip rate. Neither model had
a discordant both-hit subject at 32 edits.

Each batch uses different subjects. The 8 and 16 edit results are
secondary and stay separate. Each arm used a full fit and a complete
refit for every single omission. Exact counts are full-fit exact-prompt
flips. Omitted counts are target hits on the omitted subjects. Strict
leave-one-edit-out (LOEO) flips require the full-fit flip to disappear
on omission. All 12 fits met the frozen feasibility thresholds.

Anchor perplexity (PPL) uses 64 held-out windows, weighted by token count.
Base PPL was 138.868 for Pythia and 55.192 for SmolLM2. The PPL intervals
resample paired windows separately. Bleed counts new top-1 predictions of
the omitted edit's color on another subject when that edit is restored,
excluding equal-target pairs. The last three columns measure top-1
preservation, new edited-color intrusions and mean predictive KL from Base
to the edited model on 32 held-out unedited controls.

### 32 edits (primary)

| Model | Arm | Paraphrase flips | Exact | Omitted | Strict LOEO | Anchor PPL | Bleed | Preserved | Intrusions | Mean KL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pythia-70M | PrefixOnly | 8/64 | 31/32 | 2/32 | 29/32 | 142.617 | 0/896 | 32/32 | 0/32 | 0.103028 |
| Pythia-70M | SuffixDiverse | 5/64 | 32/32 | 4/32 | 28/32 | 142.527 | 0/896 | 32/32 | 0/32 | 0.061769 |
| SmolLM2-135M | PrefixOnly | 15/64 | 31/32 | 2/32 | 29/32 | 54.981 | 0/896 | 32/32 | 0/32 | 0.006692 |
| SmolLM2-135M | SuffixDiverse | 11/64 | 27/32 | 2/32 | 25/32 | 55.217 | 0/896 | 32/32 | 0/32 | 0.017520 |

| SuffixDiverse minus PrefixOnly | Flips, pp [95% CI] | Strict LOEO, pp [95% CI] | PPL difference [95% CI] | Any p | Both p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pythia-70M | -4.6875 [-10.9375, 1.5625] | -3.125 [-15.625, 9.375] | -0.090 [-3.384, 3.270] | 0.375 | 1 |
| SmolLM2-135M | -6.25 [-12.5, -1.5625] | -12.5 [-28.125, 0] | 0.236 [-0.093, 0.559] | 0.125 | 1 |

### 8 edits (secondary)

| Model | Arm | Paraphrase flips | Exact | Omitted | Strict LOEO | Anchor PPL | Bleed | Preserved | Intrusions | Mean KL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pythia-70M | PrefixOnly | 8/16 | 8/8 | 0/8 | 8/8 | 142.568 | 0/56 | 32/32 | 0/32 | 0.207046 |
| Pythia-70M | SuffixDiverse | 7/16 | 8/8 | 0/8 | 8/8 | 139.989 | 0/56 | 32/32 | 0/32 | 0.077571 |
| SmolLM2-135M | PrefixOnly | 3/16 | 7/8 | 1/8 | 7/8 | 55.112 | 0/56 | 32/32 | 0/32 | 0.001375 |
| SmolLM2-135M | SuffixDiverse | 4/16 | 7/8 | 1/8 | 7/8 | 54.993 | 0/56 | 32/32 | 0/32 | 0.001558 |

| SuffixDiverse minus PrefixOnly | Flips, pp [95% CI] | Strict LOEO, pp [95% CI] | PPL difference [95% CI] | Any p | Both p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pythia-70M | -6.25 [-18.75, 0] | 0 [0, 0] | -2.579 [-4.856, -0.733] | 1 | 1 |
| SmolLM2-135M | 6.25 [0, 18.75] | 0 [0, 0] | -0.119 [-0.256, 0.007] | 1 | 1 |

### 16 edits (secondary)

| Model | Arm | Paraphrase flips | Exact | Omitted | Strict LOEO | Anchor PPL | Bleed | Preserved | Intrusions | Mean KL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pythia-70M | PrefixOnly | 8/32 | 15/16 | 1/16 | 14/16 | 143.801 | 0/224 | 30/32 | 0/32 | 0.191781 |
| Pythia-70M | SuffixDiverse | 9/32 | 15/16 | 3/16 | 12/16 | 142.270 | 1/224 | 30/32 | 1/32 | 0.213549 |
| SmolLM2-135M | PrefixOnly | 6/32 | 15/16 | 0/16 | 15/16 | 54.998 | 0/224 | 32/32 | 0/32 | 0.006270 |
| SmolLM2-135M | SuffixDiverse | 5/32 | 13/16 | 0/16 | 13/16 | 55.044 | 0/224 | 32/32 | 0/32 | 0.015409 |

| SuffixDiverse minus PrefixOnly | Flips, pp [95% CI] | Strict LOEO, pp [95% CI] | PPL difference [95% CI] | Any p | Both p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pythia-70M | 3.125 [-6.25, 12.5] | -12.5 [-37.5, 12.5] | -1.531 [-4.228, 0.844] | 1 | 0.5 |
| SmolLM2-135M | -3.125 [-9.375, 0] | -12.5 [-31.25, 0] | 0.047 [-0.215, 0.353] | 1 | 1 |

Only Pythia at 16 edits showed an incremental cross-edit intrusion
(1/224) or a new control intrusion (1/32), both under SuffixDiverse.
At 32 edits both arms preserved all control top-1 predictions, although
the predictive distributions shifted. Mean KL fell on Pythia and rose
on SmolLM2 under SuffixDiverse. The [summary](results/eval_4d_summary.json)
includes mean cross-edit log probability and rank shifts and PPL ratios.

### Historical replay

For all six model and batch combinations, PrefixOnly matched all 22 saved
fields of 4C `early_opt` at `7357b3450b585b4b2c59931bb1040557c9e3d903`
exactly, including optimization, refits, anchor losses, cross-edit pairs
and control KL values. The only added arm field was the derived
`feasible` flag. Base losses and hit counts also matched. No retuning
was performed. Every SuffixDiverse contrast against that historical arm
equals the corresponding contrast against PrefixOnly.

## Development results

| Model | Arm | Strict LOEO | Paraphrase flips | Anchor PPL | Preserved | Control intrusions | Cross-edit intrusions |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pythia-70M | PrefixOnly-1Frame | 12/12 | 15/24 | 148.448 | 16/16 | 0/16 | 0/124 |
| Pythia-70M | SuffixDiverse-6Frame | 11/12 | 14/24 | 146.683 | 16/16 | 0/16 | 0/124 |
| SmolLM2-135M | PrefixOnly-1Frame | 12/12 | 12/24 | 72.456 | 16/16 | 0/16 | 0/124 |
| SmolLM2-135M | SuffixDiverse-6Frame | 10/12 | 10/24 | 72.349 | 16/16 | 0/16 | 0/124 |

Base perplexity on 32 development anchors was 147.727 and 72.855,
respectively. A strict leave-one-edit-out (LOEO) flip requires a Base miss,
a full-fit hit and a miss when the corresponding edit is omitted and the
weights are refit. A paraphrase flip requires a Base miss and a full-fit hit.
Cross-edit intrusions count new hits on another edit's prompt relative to
the omission fit, excluding pairs with the same target.

## Intervention and checks

The shared exact prompt ends in ` is`. In prefix order, the other five
endings become ` looks`, ` appears`, ` seems`, ` stays` and ` remains`.
All stems retain the original prefixes, article, relation and subject.
The unchanged exact template already shares "the official color" with a
paraphrase. The screen checks only newly introduced text, including spans
that cross into the first new letter. Unchanged letters plus the separating
space are part of the common scaffold. The five endings introduce no shared
content words or character or word trigrams. The intervention changes the
choice of linking verb as well as its diversity. This comparison cannot
separate the effect of any individual verb.

Both runs used the original 4C bounded optimizer, all-token covariance
(1,024 windows, 11,520 tokens), live sequential fits and 25% layer weight
cap. Pythia used blocks 3 and 4 with damping 0.001. SmolLM2 used blocks
5 through 12 with damping 0.1. The budget was 1.25 times each item's mean
Base subject activation norm across contexts. Every saved control field
matched the 4C development record. No hyperparameters were selected here.

Each arm used 12,960 unpadded Pythia tokens or 12,600 SmolLM2 tokens over
20 updates. The final best-iterate check brings those counts to 13,608 and
13,230. Every routed Base key, per-context budget and mean budget matched
exactly. The token traces cover 12 edits and three generic multi-word
placeholders on each tokenizer.

## Verification

The [freeze](results/dev_4d_freeze_manifest.json) records development
status before scoring. The [single-use receipt](results/unseal_4d_start_receipt.json)
records the start of the completed evaluation. Development and scoring
are closed. The post-scoring test checks the original list of pinned
inputs directly because the freeze builder discovers every Python file,
including tests added after scoring.

From this directory, with the repository and weight-editing sources on
the Python path and the historical commit available locally, verify the
records without downloading checkpoints or fitting models.

```sh
python -B -m pytest -q tests
shasum -a 256 -c SHA256SUMS
```
