# Held-out comparison

Single-pass choice is ClusterLCB-CrossSeed-OrbitConsensus. Accuracy in percent.

| Method | All | Single | Composite |
|---|---:|---:|---:|
| BehavioralManifoldAutoencoder | 43.52 | 56.88 | 26.82 |
| ClusterLCB-CrossSeed-OrbitConsensus | 45.37 | 59.79 | 27.34 |
| MidRollout-MultiSpecialist-Handoff | 49.42 | 59.79 | 36.46 |
| Shuffled-Handoff-Control | 46.88 | 59.79 | 30.73 |
| Uniform-LogPool | 32.29 | 38.33 | 24.74 |
| Linear-Logit-Secant | 32.18 | 35.62 | 27.86 |
| Two-point secant | 31.94 | 36.88 | 25.78 |
| Cluster only | 43.75 | 58.75 | 25.00 |
| Best-Single-Specialist | 34.38 | 41.88 | 27.60 |
| Same donor both hops | 36.11 | 41.88 | 29.17 |

Best rows maximize each column separately. Handoff rows use consensus on single-hop tasks.

| Contrast | Estimate | Lower | Upper |
|---|---:|---:|---:|
| A | 0.109954 | 0.049769 | 0.152778 |
| B | 0.057292 | -0.033854 | 0.125000 |
| C | 0.071885 | 0.029123 | 0.122923 |

A and B use accuracy fractions. C uses forward KL reduction in nats. Intervals use 10,000 paired family resamples with Bonferroni correction.

Mean forward KL in nats

- BehavioralManifoldAutoencoder 0.100989
- Linear-Logit-Secant 0.336201
- Unchanged-Mid-Checkpoint 0.172874
