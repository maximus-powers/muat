# Held-out evaluation of the behavioral decoder

This report is derived from the [frozen summary](heldout_summary.json) and [paired vectors](heldout_paired_vectors.json). The [receipt](heldout_receipt.json) covers those two JSON files. The four decisions below use the frozen criteria. The assignment sensitivity analysis is descriptive.

The panel pairs 32 new users with 32 foreign donors. The distance contrast uses 16 disjoint same-rule user pairs. The compilation tests use the same 192 task prompts, with new query IDs and recurring rules. The transfer test covers one unseen structure (7, 144, 400, 6, 3, 576) in this synthetic transformer family. All transfer arms receive true-target polish. Lower KL and NLL are better. Bounds use 10,000 paired bootstrap resamples at one-sided alpha 0.0025.

None of the four gates passed. Pooled matching recovered 20 of 32 donors, tying the shape prior. Only four correct donors were strict row minima. No pooled rollout passed the screen. Aligned edits improved donor KL and accuracy over the unedited user, but the comparison with raw edits was inconclusive.

| Gate | Decision | What limited the result |
|---|---|---|
| 1. Canonical coordinates | Fail | Three of 64 models exceeded the storage error limit. |
| 2. Scarce output | Fail | No pooled KL contrast had an upper bound below zero. |
| 3. Unseen output | Fail | Matching and KL did not beat all controls. Prose and rollout requirements also failed. |
| 4. Native editing | Fail | The raw edit comparison, original-rule retention and prose comparison with replacement failed. |

## Canonical coordinates

The initial study limit for FP32 execution was 1e-5, and the broader objective was 1e-6. After open diagnostics, the frozen gate used 5e-5 for FP32 execution and 2e-6 for FP32 weights executed in FP64. FP64 execution and inverse error must each stay below 1e-12.

Of the 64 models, 0 met the 1e-6 execution objective, 45 met the 1e-5 limit and all 64 met the revised 5e-5 limit.

Mean raw distance 90.480867 and canonical distance 87.880841. Upper bound on the change -2.374898.

| Maximum | Value |
|---|---:|
| collateral_fp32 | 0 |
| collateral_fp64 | 0 |
| fp32 | 4.196167e-05 |
| fp64 | 1.2789769e-13 |
| identity_fp32 | 0 |
| identity_fp64 | 0 |
| inverse | 1.1168325e-13 |
| rounded_weights | 3.8606035e-06 |

## Scarce output

The raw control also changes the matching loss.

| Method | Forward KL | Pooled minus method | Upper bound |
|---|---:|---:|---:|
| native | 0.723357 | 0.281534 | 0.341163 |
| pooled | 1.004892 | - | - |
| prior | 1.002630 | 0.002262 | 0.004463 |
| raw | 0.851171 | 0.153720 | 0.189074 |
| shuffled | 1.005238 | -0.000346 | 0.003651 |

## Unseen output

| Method | Forward KL | Difference upper bound | Correct / 32 | Exact p | Paired p | Prose nats/byte | Valid rollouts / 32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| mean | 1.163149 | 0.016392 | 20 | 1.58753e-19 | 1 | 5.954851 | 0 |
| nearest | 1.185405 | 0.146170 | 16 | 1.86776e-14 | 0.227249 | 6.418511 | 25 |
| pooled | 1.163789 | - | 20 | 1.58753e-19 | - | 5.962483 | 0 |
| random | 3.114435 | -1.006441 | 6 | 0.000594185 | 0.000656128 | 6.003372 | 4 |

Donors averaged 3.389727 nats per byte. The upper bound for the pooled prose NLL ratio was 1.848449. Each row of the full student-by-donor KL matrices is under transfer in [the paired vectors](heldout_paired_vectors.json). The [summary](heldout_summary.json) gives all assignment permutations.

The mean arm uses the shape prior with zero fingerprint deviation. The pooled arm produced 15 distinct token sequences from one fixed prefix. The rollout screen checks printability and token diversity. It cannot establish fluency.

## Native editing

This comparison measures edits in the user's coordinates. Zero edits bypass the computation. Their exact identity gives no guarantee of gauge invariance for a nonzero edit polished in native coordinates.

Zero edits preserved identity with no collateral change in either precision. Donor task accuracy averaged 0.8626.

| Method | Donor KL | Donor task accuracy | Original task NLL | Prose nats/byte |
|---|---:|---:|---:|---:|
| aligned | 1.838370 | 0.338867 | 0.266234 | 3.034888 |
| raw | 1.846056 | 0.333008 | 0.266542 | 3.034036 |
| replacement | 1.808518 | 0.323893 | 2.242131 | 2.539954 |
| user | 1.873678 | 0.326172 | 0.267698 | 3.036913 |

Retention entries are NLL ratios minus one. The accuracy comparison subtracts aligned accuracy from user accuracy.

| Contrast | Mean | Upper bound | Limit |
|---|---:|---:|---:|
| accuracy_gain | -0.012695 | -0.001953 | 0.0 |
| donor_vs_raw | -0.007686 | 0.007006 | 0.0 |
| donor_vs_user | -0.035308 | -0.012146 | 0.0 |
| original_retention | 0.035350 | 0.082680 | 0.02 |
| original_vs_replacement | -1.975897 | -1.368431 | 0.0 |
| prose_retention | -0.000654 | -0.000173 | 0.02 |
| prose_vs_replacement | 0.494934 | 0.560275 | 0.0 |

## Assignment sensitivity

An independent assignment solver matched all six minimum costs using the same 1e-12 units. The gap is the smallest increase in total KL after forbidding any one selected edge, so a positive gap establishes uniqueness. A strict row win requires the correct donor to have lower cost than every other donor in that row, without a one-to-one constraint.

The within-rule p-value is the exact upper tail for the observed match count under all (4!)^8 permutations of donor labels within the eight rules. The frozen fixed-point test permutes labels across rules. The paired tests assume exchangeable outcomes on discordant rows, although one-to-one matching couples rows.

| Method | Global matches | Strict row wins | Gap in total KL | Within-rule p |
|---|---:|---:|---:|---:|
| pooled | 20 | 4 | 0.002092123032 | 1.6396047e-07 |
| random | 6 | 1 | 0.028357505799 | 0.010955811 |
| nearest | 16 | 5 | 0.002540349960 | 2.0931124e-08 |
| mean | 20 | 3 | 0.001254558564 | 1.6396047e-07 |
| weights | 13 | 2 | 0.006050974131 | 5.7005915e-05 |
| same_shape | 15 | 3 | 0.002282559871 | 1.2602281e-05 |

## Exploratory ablations

The first two rows use 1,648 updates. Refinement adds 1,648 updates to the same-shape generator. All rows use identical panels and polish. Changes are exploratory and combine training budget, parameterization and objectives.

| Method | Scarce KL | Unseen KL | Matches | Exact p | Prose | Valid rollouts | Edited donor KL | Original NLL | Retained prose |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| weights | 1.234122 | 1.189435 | 13 | 6.35978e-11 | 5.617142 | 1 | 1.840826 | 0.267334 | 3.035300 |
| same_shape | 1.209350 | 1.163202 | 15 | 3.00001e-13 | 3.466457 | 0 | 1.841661 | 0.267401 | 3.033328 |
| pooled | 1.004892 | 1.163789 | 20 | 1.58753e-19 | 5.962483 | 0 | 1.838370 | 0.266234 | 3.034888 |

## Fingerprint intervention

Only the conditioning fingerprint changes. The target distribution, architecture, test prompts and polish responses stay fixed. These diagnostics are exploratory.

| Structure and polish | Matched KL | Shuffled KL | Difference | Upper bound |
|---|---:|---:|---:|---:|
| scarce_after | 1.004892 | 1.005238 | -0.000346 | 0.003651 |
| scarce_before | 0.921739 | 1.015976 | -0.094237 | -0.040101 |
| unseen_after | 1.163789 | 1.158515 | 0.005275 | 0.031003 |
| unseen_before | 2.511092 | 2.601050 | -0.089958 | 0.125237 |
