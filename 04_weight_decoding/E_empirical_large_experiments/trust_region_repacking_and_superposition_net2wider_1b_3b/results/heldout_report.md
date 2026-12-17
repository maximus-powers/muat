# Heldout results

Selected on validation - Superposition-Net2Wider.

Overall accuracy pools 960 choices. First and final each cover 480 items. Both requires two correct predictions. Solve counts exact answers in 48 problem rollouts. Repeat drift is in percentage points over all 54 rollouts.

| Arm | Overall | First | Final | Both | Solve | General PPL ratio | Technical ratio | Repeat | Drift (pp) | Distinct trigrams |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 42.50% | 53.33% | 31.67% | 110 | 27/48 | 1.000000 | 1.000000 | 44.67% | +0.000 | 49.83% |
| Untrusted-Repack-24L | 75.31% | 75.21% | 75.42% | 316 | 24/48 | 1.076965 | 0.942510 | 72.11% | +27.434 | 24.45% |
| TrustRegion-Repack-24L | 49.48% | 58.96% | 40.00% | 145 | 32/48 | 0.980097 | 0.973244 | 50.76% | +6.090 | 44.02% |
| Superposition-Net2Wider | 55.52% | 61.25% | 49.79% | 185 | 34/48 | 0.979793 | 0.970456 | 54.78% | +10.108 | 40.47% |
| Uniform-Net2Wider | 53.44% | 59.79% | 47.08% | 173 | 36/48 | 0.980504 | 0.975064 | 50.91% | +6.244 | 43.89% |
| LowestLoad-Net2Wider | 55.00% | 60.42% | 49.58% | 181 | 38/48 | 0.976309 | 0.972844 | 54.58% | +9.911 | 40.74% |
| ColdZero-Widening | 51.35% | 59.58% | 43.12% | 160 | 33/48 | 0.988943 | 0.959737 | 50.46% | +5.790 | 44.04% |

| Contrast | Gain | Paired 95% interval | One-sided 99% lower bound |
|---|---:|---:|---:|
| A | +6.98% | [+4.17%, +10.00%] | +3.65% |
| B.cold | +4.17% | [+1.88%, +6.46%] | +1.56% |
| B.low | +0.52% | [-1.04%, +2.19%] | -1.35% |
| C.solve | +14.58% | [+0.00%, +29.17%] | -2.08% |
| C.final | +18.12% | [+12.71%, +23.54%] | +11.67% |
