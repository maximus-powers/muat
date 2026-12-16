# Validation results

Selected on validation - Superposition-Net2Wider.

Overall accuracy pools 576 choices. First and final each cover 288 items. Both requires two correct predictions. Solve counts exact answers in 48 problem rollouts. Repeat drift is in percentage points over all 54 rollouts.

| Arm | Overall | First | Final | Both | Solve | General PPL ratio | Technical ratio | Repeat | Drift (pp) | Distinct trigrams |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 46.35% | 55.21% | 37.50% | 78 | 25/48 | 1.000000 | 1.000000 | 37.28% | +0.000 | 56.87% |
| Untrusted-Repack-24L | 76.22% | 74.65% | 77.78% | 195 | 17/48 | 1.080592 | 1.060590 | 69.93% | +32.653 | 26.60% |
| TrustRegion-Repack-24L | 53.12% | 60.07% | 46.18% | 97 | 27/48 | 1.004272 | 0.993893 | 48.99% | +11.711 | 46.04% |
| Superposition-Net2Wider | 58.85% | 64.58% | 53.12% | 119 | 25/48 | 1.005996 | 0.998757 | 53.84% | +16.564 | 41.43% |
| Uniform-Net2Wider | 57.29% | 62.50% | 52.08% | 112 | 30/48 | 1.005876 | 0.995265 | 51.19% | +13.915 | 44.05% |
| LowestLoad-Net2Wider | 57.81% | 63.89% | 51.74% | 112 | 26/48 | 1.005725 | 0.998679 | 52.49% | +15.210 | 42.61% |
| ColdZero-Widening | 55.73% | 61.11% | 50.35% | 103 | 27/48 | 1.006472 | 0.999646 | 48.94% | +11.660 | 46.04% |

| Contrast | Gain | Paired 95% interval | One-sided 99% lower bound |
|---|---:|---:|---:|
| A | +6.77% | [+3.30%, +10.07%] | +2.78% |
| B.cold | +3.12% | [+0.35%, +5.90%] | -0.17% |
| B.low | +1.04% | [-0.69%, +2.78%] | -1.04% |
| C.solve | +0.00% | [-14.58%, +14.58%] | -18.75% |
| C.final | +15.62% | [+9.03%, +21.88%] | +7.99% |

These estimates are descriptive. Calibration prose was used to set step sizes. The reserved retention test remains sealed.
