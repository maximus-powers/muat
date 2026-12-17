# Open validation

Synthetic four-choice accuracy on 120 independent families. Lower bounds are paired full-minus-comparator differences in percentage points. The oracle is reselected on every draw.

| Method | A (%) | A lower | B (%) | B lower |
|---|---:|---:|---:|---:|
| NonDiluting-ParetoLCB | 68.889 | 0.000 | 80.972 | 0.000 |
| Prior-ClusterLCB | 66.667 | 0.972 | 80.972 | 0.000 |
| No-Quotient-ParetoLCB | 68.889 | 0.000 | 80.972 | 0.000 |
| No-Fallback-Simplex | 67.778 | 0.139 | 80.972 | 0.000 |
| Inverse-Entropy-Pool | 0.000 | 64.861 | 0.000 | 77.500 |
| Uniform-Pool | 34.306 | 28.889 | 27.083 | 49.583 |
| Fit-selected | 68.889 | 0.000 | 44.028 | 32.083 |
| Best-Single-Donor | 68.889 | 0.000 | 44.028 | 32.083 |

| Index | Recall@10 | Query lower | Median ms |
|---|---:|---:|---:|
| Quotient-HNSW | 0.9927 | 0.9890 | 2.518 |
| Unrescaled-ANN | 0.9871 | 0.9827 | 2.070 |

Power-law skew 13.572. Isotropic Gaussian skew 4.038.

Gate outcomes on this panel only. A pass, B pass, C pass.
