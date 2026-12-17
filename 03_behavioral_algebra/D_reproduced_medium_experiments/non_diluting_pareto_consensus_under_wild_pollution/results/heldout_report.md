# Reserved evaluation

Synthetic four-choice accuracy on 120 independent families. Lower bounds are paired full-minus-comparator differences in percentage points. The oracle is reselected on every draw.

| Method | A (%) | A lower | B (%) | B lower |
|---|---:|---:|---:|---:|
| NonDiluting-ParetoLCB | 67.639 | 0.000 | 81.667 | 0.000 |
| Prior-ClusterLCB | 62.500 | 3.333 | 81.667 | 0.000 |
| No-Quotient-ParetoLCB | 67.639 | 0.000 | 81.667 | 0.000 |
| No-Fallback-Simplex | 67.361 | -0.556 | 81.667 | 0.000 |
| Inverse-Entropy-Pool | 0.000 | 63.472 | 0.000 | 77.778 |
| Uniform-Pool | 30.000 | 32.778 | 28.056 | 48.472 |
| Fit-selected | 67.639 | 0.000 | 45.694 | 29.861 |
| Best-Single-Donor | 67.639 | 0.000 | 45.694 | 29.861 |

| Index | Recall@10 | Query lower | Median ms |
|---|---:|---:|---:|
| Quotient-HNSW | 0.9927 | 0.9891 | 2.567 |
| Unrescaled-ANN | 0.9866 | 0.9823 | 2.975 |

Power-law skew 13.136. Isotropic Gaussian skew 4.019.

Gate outcomes on this panel only. A pass, B pass, C pass.
