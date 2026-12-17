# Open validation

Each task uses one of 16 independent user and foreign donor pairs. Only the eight disjoint same-domain pairs enter the distance contrast. Lower KL and NLL are better. Bounds use 10,000 paired bootstrap draws at one-sided alpha 0.0025. Confirmation remains sealed.

| Gate | All conditions met |
|---|---|
| 1 | True |
| 2 | False |
| 3 | False |
| 4 | False |

## Canonical coordinates

Mean raw distance 90.501600 and canonical distance 88.010732. Upper bound on the change -2.044350.

| Maximum | Value |
|---|---:|
| collateral_fp32 | 0 |
| collateral_fp64 | 0 |
| fp32 | 2.0027161e-05 |
| fp64 | 5.2846616e-14 |
| identity_fp32 | 0 |
| identity_fp64 | 0 |
| inverse | 1.1421853e-13 |
| rounded_weights | 1.8273757e-06 |

## Scarce output

| Method | Forward KL | Pooled minus method | Upper bound |
|---|---:|---:|---:|
| pooled | 1.017695 | - | - |
| native | 2.565031 | -1.547336 | -1.306311 |
| raw | 0.567035 | 0.450660 | 0.536645 |
| prior | 1.014904 | 0.002792 | 0.010798 |
| shuffled | 1.017475 | 0.000220 | 0.014093 |

## Unseen output

| Method | Forward KL | Difference upper bound | Correct / 16 | Exact p | Paired p | Prose nats/byte | Valid rollouts / 16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| pooled | 1.883996 | - | 5 | 0.00365985 | - | 4.595291 | 16 |
| random | 1.318947 | 1.020646 | 13 | 5.93133e-11 | 0.999023 | 5.953777 | 2 |
| nearest | 1.318845 | 0.978776 | 13 | 5.93133e-11 | 1 | 5.911729 | 10 |
| mean | 1.915157 | 0.034522 | 4 | 0.0189882 | 0.5 | 4.587489 | 16 |

Donors averaged 3.505453 nats per byte. The upper bound for the pooled prose NLL ratio was 1.423765. Each row of the full student-by-donor KL matrices is under transfer in [the paired vectors](validation_paired_vectors.json). The [summary](validation_summary.json) gives all assignment permutations.

## Native editing

Zero-edit identity held across both precisions = True. Donor task accuracy averaged 0.8763.

| Method | Donor KL | Donor task accuracy | Original task NLL | Prose nats/byte |
|---|---:|---:|---:|---:|
| user | 1.461263 | 0.352865 | 0.443216 | 3.260640 |
| aligned | 1.431185 | 0.361979 | 0.440249 | 3.257102 |
| raw | 1.448139 | 0.354167 | 0.442250 | 3.256813 |
| replacement | 1.894215 | 0.309245 | 2.355570 | 2.585005 |

Retention entries are NLL ratios minus one. The accuracy comparison subtracts aligned accuracy from user accuracy.

| Contrast | Mean | Upper bound | Limit |
|---|---:|---:|---:|
| donor_vs_user | -0.030078 | -0.013235 | 0.0 |
| donor_vs_raw | -0.016955 | -0.003042 | 0.0 |
| accuracy_gain | -0.009115 | 0.008464 | 0.0 |
| original_retention | 0.018596 | 0.083413 | 0.02 |
| original_vs_replacement | -1.915321 | -1.025222 | 0.0 |
| prose_retention | -0.001080 | -0.000511 | 0.02 |
| prose_vs_replacement | 0.672097 | 0.780576 | 0.0 |

## Open ablations

The first two rows use 1,648 updates. Refinement adds 1,648 updates to the same-shape generator. All rows use identical panels and polish. Changes are exploratory and combine training budget, parameterization and objectives.

| Method | Scarce KL | Unseen KL | Matches | Exact p | Prose | Valid rollouts | Edited donor KL | Original NLL | Retained prose |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| weights | 0.991990 | 1.112617 | 12 | 8.42192e-10 | 5.590946 | 0 | 1.446971 | 0.441057 | 3.256201 |
| same_shape | 0.965868 | 1.101266 | 9 | 1.12517e-06 | 3.677893 | 0 | 1.444970 | 0.441644 | 3.254934 |
| pooled | 1.017695 | 1.883996 | 5 | 0.00365985 | 4.595291 | 16 | 1.431185 | 0.440249 | 3.257102 |

## Fingerprint intervention

Only the conditioning fingerprint changes. The target distribution, architecture, test prompts and polish responses stay fixed. These diagnostics are exploratory.

| Structure and polish | Matched KL | Shuffled KL | Difference | Upper bound |
|---|---:|---:|---:|---:|
| scarce_before | 0.774433 | 0.855354 | -0.080922 | -0.030128 |
| scarce_after | 1.017695 | 1.017475 | 0.000220 | 0.014093 |
| unseen_before | 1.583693 | 1.640220 | -0.056528 | 0.068487 |
| unseen_after | 1.883996 | 1.873553 | 0.010443 | 0.111873 |
