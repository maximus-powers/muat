# Development validation

Single-pass choice is ClusterLCB-CrossSeed-OrbitConsensus. Accuracy in percent.

| Method | All | Single | Composite |
|---|---:|---:|---:|
| BehavioralManifoldAutoencoder | 50.31 | 67.71 | 24.22 |
| ClusterLCB-CrossSeed-OrbitConsensus | 50.94 | 69.27 | 23.44 |
| MidRollout-MultiSpecialist-Handoff | 59.69 | 69.27 | 45.31 |
| Shuffled-Handoff-Control | 54.06 | 69.27 | 31.25 |
| Uniform-LogPool | 38.12 | 47.40 | 24.22 |
| Linear-Logit-Secant | 37.81 | 46.88 | 24.22 |
| Two-point secant | 39.69 | 49.48 | 25.00 |
| Cluster only | 50.94 | 69.79 | 22.66 |
| Best-Single-Specialist | 40.31 | 51.04 | 28.12 |
| Same donor both hops | 42.81 | 51.04 | 31.25 |

Best rows maximize each column separately. Handoff rows use consensus on single-hop tasks.

| Contrast | Estimate | Lower | Upper |
|---|---:|---:|---:|
| A | 0.106250 | -0.031250 | 0.209375 |
| B | 0.140625 | -0.054688 | 0.304688 |
| C | 0.052252 | -0.014740 | 0.150896 |

A and B use accuracy fractions. C uses forward KL reduction in nats. Intervals use 10,000 paired family resamples with Bonferroni correction.

Mean forward KL in nats

- BehavioralManifoldAutoencoder 0.117849
- Linear-Logit-Secant 0.366554
- Unchanged-Mid-Checkpoint 0.170101
