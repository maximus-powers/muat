# Causal subject routing | 0.5.1

**Development freeze only.** The 56 reused evaluation subjects, 64 evaluation
anchor windows and 32 evaluation controls remain sealed for this study. All
numbers here come from the same 12 development edits used for selection.
They describe the search and cannot establish a general routing advantage.

## Frozen choices

| Model | EarlyMidRoute | LateRoute | Activation rho | Damping lambda | Feasible |
| --- | --- | --- | ---: | ---: | --- |
| Pythia-70M | 3, 4 | 3, 5 | 1.25 | 0.001 | Yes |
| SmolLM2-135M | 5 through 12 | 22 through 29 | 1.25 | 0.1 | Yes |

The selected bounded arms both achieved 12/12 strict leave-one-edit-out
(LOEO) successes. Both preserved all 16 control predictions, with zero new
edited-color intrusions on those controls or the 124 eligible cross-edit pairs.
The controls are city-to-country completion prompts. Top-1 agreement alone
can hide distribution changes, particularly on Pythia.

| Model | Route | Target | Strict LOEO /12 | Paraphrase flips /24 | Anchor PPL | Cross intrusions /124 | Mean control KL |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Pythia | EarlyMid | Direct | 0 | 1 | 149.511 | 4 | 0.00648 |
| Pythia | Late | Direct | 0 | 1 | 149.485 | 4 | 0.00645 |
| Pythia | EarlyMid | Bounded | 12 | 15 | 148.448 | 0 | 0.26008 |
| Pythia | Late | Bounded | 12 | 15 | 148.427 | 0 | 0.25930 |
| Pythia | EarlyMid | Uncapped | 12 | 15 | 148.623 | 0 | 0.26316 |
| SmolLM2 | EarlyMid | Direct | 0 | 0 | 72.878 | 0 | 0.00192 |
| SmolLM2 | Late | Direct | 0 | 1 | 72.563 | 0 | 0.00328 |
| SmolLM2 | EarlyMid | Bounded | 12 | 12 | 72.456 | 0 | 0.00344 |
| SmolLM2 | Late | Bounded | 5 | 2 | 72.456 | 2 | 0.03821 |
| SmolLM2 | EarlyMid | Uncapped | 12 | 12 | 72.455 | 0 | 0.00358 |

Base perplexities on the 32 development anchors were 147.727 and 72.855,
respectively. On the selected routes projection occurred on 21 and 29 of
240 item-steps. Removing the activation cap left LOEO and paraphrase counts
unchanged. Pythia's selected route shares block 3 with its late comparator.
The two bounded routes tied on both counts. SmolLM2 had two candidates with
12 paraphrase flips, zero direct flips and 12 LOEO successes. Mean sensitivity
broke the tie in favor of blocks 5 through 12 over blocks 8 through 15.

## What can affect a later token?

Let s be the final subject token and t the last prompt token, with s < t.
In both frozen architectures the final block's MLP output enters the residual
stream after the last possible cross-token mixing. The remaining residual
addition, normalization and vocabulary projection operate separately at each
position. Adding a vector at s to that output leaves the logits at t unchanged
for every vector. Hence the derivative of final-token target cross-entropy
with respect to that vector is exactly zero. A shared projection weight edit
also acts at t, where the derivative can be nonzero. Earlier MLP outputs can
reach t through subsequent self-attention.

For each unprefixed development prompt we differentiate final-token loss with
respect to the MLP output. Its gradient at a site equals the derivative for an
additive perturbation confined to that site. We sum independent row losses to
obtain per-row derivatives in one backward pass. The checks below use all 12
subjects. The positive controls give the smallest L2 norm observed.

| Model | Terminal subject, largest absolute component | Terminal final token | Penultimate subject |
| --- | ---: | ---: | ---: |
| Pythia | 0 | 1.668391 | 0.012963 |
| SmolLM2 | 0 | 0.070684 | 0.001318 |

Sensitivity at block l is the mean over subjects of the product of the subject
gradient norm and the subject MLP output norm. Values below follow zero-based
block order. [Per-subject measurements](results/dev_4c_sensitivity_profile.json)
include both factors and token positions.

| Model | Blocks | Normalized sensitivity |
| --- | --- | --- |
| Pythia | 0-5 | 4.8350, 2.3339, 1.8020, 1.3274, 0.8502, 0 |
| SmolLM2 | 0-5 | 10.4034, 2.7631, 2.4960, 2.5371, 2.1869, 2.0792 |
| SmolLM2 | 6-11 | 2.0039, 2.2398, 1.8843, 1.9200, 1.8611, 1.5121 |
| SmolLM2 | 12-17 | 1.4440, 2.3723, 1.4627, 1.6335, 1.0829, 0.8391 |
| SmolLM2 | 18-23 | 1.4282, 1.3062, 1.8521, 0.9861, 1.2670, 0.7642 |
| SmolLM2 | 24-29 | 0.7439, 0.4311, 0.3262, 0.4478, 0.4784, 0 |

## Matched interventions

The 0.5.0 Prefix and Combined arms already optimized subject interventions at
the first selected block (3 or 22) for 20 steps over six contexts. That study
changed the write site along with the target solver. Here every arm takes
the last subject token identified by tokenizer offsets and averages its six
live prefix keys. The two routes use equal block counts within a model.

At the first selected block each item's budget equals rho times the mean of
its six Base subject MLP output norms. The exact template and five prefixed
variants supply all optimization data. Neither paraphrase enters optimization.

- **DirectSubjectTarget** normalizes the unembedding direction
  `W_U^T (one_hot(target) - p0)` to the budget. Here p0 averages the six
  Base final-token probability vectors. Only subject keys enter the write.
- **BoundedSubjectOptimization** starts at zero and minimizes mean final-token
  target cross-entropy over the six contexts using one vector per item.
  The normalized gradient step starts at 0.15 times the Base norm and decays
  linearly for 20 steps. We project after every step and keep each item's
  lowest-loss iterate, including the initial point.
- **UncappedSubjectOptimization** repeats the same optimization on EarlyMidRoute
  without activation projection. All five arms retain the layer-weight cap.

For each block we use the 0.5.0 uncentered second moment C of all 11,520
unpadded tokens in 1,024 synthetic windows. The inverse metric is
`Q = (C / mean(diag(C)) + lambda I)^(-1)`. The edit ridge is the historical
multiplier (0.01 or 0.25) times `max(trace(K^T Q K) / 12, 1e-10)` using the
frozen Base exact-prompt development calibration keys. Each live fit uses
subject keys. We bound the realized weight change by 25% of the Base layer
Frobenius norm, subtract the realized float32 change times the live keys from
the residual, and recompute subsequent keys under all preceding replacements.

## Selection and specificity

The [grid](results/dev_4c_grid_results.json) crosses seven Pythia or eight
SmolLM2 nonterminal routes with rho in {0.5, 1.25}. We replayed the historical
development selection for lambda and checked the other value on the selected
bounded route as a diagnostic only. Direct paraphrase flips supply the grid
tie-break. All five selected cells receive complete omission replay.

A strict success requires a Base miss, a full edit hit and a miss when only
that edit is omitted. Every omission starts from Base, removes all six prefix
rows, retains the other item-local targets and refits every block. For each
other subject with a different target, we count a new top-1 intrusion when
the omitted color wins only in the full fit. We retain paired predictions,
log probabilities and ranks, with shifts computed as full minus omission.
Rank one is best. Control intrusion means a change from outside to inside
the active color set. Control KL uses Base as its first argument.

A bounded candidate must reach 6/12 LOEO, stay within 1.20 times Base anchor
PPL, keep both intrusion rates at or below 0.10 and preserve at least 0.85 of
control predictions. Among feasible candidates we prefer more bounded flips,
more combined bounded and direct flips, higher LOEO, higher route mean
sensitivity, lower PPL, then smaller first block. Remaining ties retain grid
order. If none qualify, mark infeasibility and prefer higher LOEO then more
bounded flips among candidates within the PPL limit.

## Reproduction and sealed scoring

Run `python -B develop.py` then `python -B freeze.py` from this directory with
the repository root, weight-editing source and domain on PYTHONPATH. Use
the [frozen environment and checkpoint hashes](results/dev_4c_freeze_manifest.json).
The runner checks disk space, uses four CPU threads and float32 safetensors,
and removes the isolated download cache on exit. Existing differing records
are protected against overwrite. The package version remains unchanged.

Only after separate approval, the scoring command is
`python -B score_frozen_4c.py --unseal-confirmed --manifest-sha256 APPROVED_DIGEST`.
Supply the independently approved digest. The gate verifies the manifest,
source inventory, development evidence, dependencies and historical inputs.
An exclusive start receipt precedes evaluation imports. A failed attempt
consumes the receipt.

Scoring keeps the original 8, 16 and 32 edit batches separate (56, 224 and
896 eligible ordered pairs). The 32-edit contrasts are primary. They compare
routes under each solver, solvers on each route, the bounded route effect
minus the direct route effect, uncapped minus bounded on EarlyMidRoute, and
EarlyMid bounded minus the external 0.5.0 Combined arm. The latter is pinned
in the two historical per-model JSON files. If a Base paraphrase already hits,
the scorer recovers raw hit counts by replaying Combined and verifying the
archived flip fractions.

Each contrast uses 10,000 paired draws with seed 119 plus batch size.
Subjects carry both paraphrases together. A separate draw resamples the 64
paired anchor windows, recomputing token-weighted perplexity differences and
ratios. Interactions use the difference of differences and ratio of ratios.
Intervals are percentile 95% intervals. Two-sided exact McNemar tests apply
only to pairwise subject-level indicators for both or either paraphrase hitting.
