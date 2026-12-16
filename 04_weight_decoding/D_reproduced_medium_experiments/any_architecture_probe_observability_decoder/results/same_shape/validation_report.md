# Open validation

Each task uses one of 16 independent user and foreign donor pairs. Only the eight disjoint same-domain pairs enter the distance contrast. Lower KL and NLL are better. Bounds use 10,000 paired bootstrap draws at one-sided alpha 0.0025. Confirmation remains sealed.

| Gate | All conditions met |
|---|---|
| 1 | False |
| 2 | False |
| 3 | False |
| 4 | False |

## Canonical coordinates

Mean raw distance 90.501600 and canonical distance 88.010732. Upper bound on the change -2.044350.

| Maximum | Value |
|---|---:|
| collateral_fp32 | 0 |
| collateral_fp64 | 0 |
| fp32 | 4.9710274e-05 |
| fp64 | 5.2846616e-14 |
| identity_fp32 | 0 |
| identity_fp64 | 0 |
| inverse | 1.1421853e-13 |

## Scarce output

| Method | Forward KL | Pooled minus method | Upper bound |
|---|---:|---:|---:|
| pooled | 0.965868 | - | - |
| native | 0.965128 | 0.000740 | 0.007028 |
| raw | 0.957646 | 0.008222 | 0.019910 |
| prior | 0.970702 | -0.004834 | -0.000053 |
| shuffled | 0.967714 | -0.001846 | 0.005558 |

## Unseen output

| Method | Forward KL | Difference upper bound | Correct / 16 | Exact p | Paired p | Prose nats/byte | Valid rollouts / 16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| pooled | 1.101266 | - | 9 | 1.12517e-06 | - | 3.677893 | 0 |
| random | 1.318947 | 0.231970 | 13 | 5.93133e-11 | 0.964844 | 5.953777 | 2 |
| nearest | 1.318845 | 0.173197 | 13 | 5.93133e-11 | 0.964844 | 5.911729 | 10 |
| mean | 1.101265 | 0.000439 | 9 | 1.12517e-06 | 1 | 3.633777 | 0 |

Donors averaged 3.505453 nats per byte. The upper bound for the pooled prose NLL ratio was 1.145112. Each row of the full student-by-donor KL matrices is under transfer in [the paired vectors](validation_paired_vectors.json). The [summary](validation_summary.json) gives all assignment permutations.

## Native editing

Zero-edit identity held across both precisions = True. Donor task accuracy averaged 0.8763.

| Method | Donor KL | Donor task accuracy | Original task NLL | Prose nats/byte |
|---|---:|---:|---:|---:|
| user | 1.461263 | 0.352865 | 0.443216 | 3.260640 |
| aligned | 1.444970 | 0.354167 | 0.441644 | 3.254934 |
| raw | 1.445287 | 0.358073 | 0.441554 | 3.254453 |
| replacement | 1.933265 | 0.268229 | 2.278833 | 3.412992 |

Retention entries are NLL ratios minus one. The accuracy comparison subtracts aligned accuracy from user accuracy.

| Contrast | Mean | Upper bound | Limit |
|---|---:|---:|---:|
| donor_vs_user | -0.016293 | -0.008169 | 0.0 |
| donor_vs_raw | -0.000317 | 0.001818 | 0.0 |
| accuracy_gain | -0.001302 | 0.013021 | 0.0 |
| original_retention | 0.027497 | 0.077643 | 0.02 |
| original_vs_replacement | -1.837190 | -1.148115 | 0.0 |
| prose_retention | -0.001780 | -0.000343 | 0.02 |
| prose_vs_replacement | -0.158059 | -0.054130 | 0.0 |
