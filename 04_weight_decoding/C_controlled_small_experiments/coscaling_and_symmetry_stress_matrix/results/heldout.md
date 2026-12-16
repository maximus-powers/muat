# Held-out co-scaling and gauge symmetry

The allocation chosen on validation had lower mean squared error (MSE) than
either equal-cost control. Under the combined gauge change, the raw decoder
had lower MSE than the behavioral decoder. Only Contrast A met its frozen rule.

Each of 32 held-out teachers supplied 4,096 fresh queries shared across
comparisons. The estimates are mean paired differences in per-coordinate MSE.
Negative differences favor the nominated behavioral allocation in both tests.

## Primary results

| Contrast | Mean difference | Supplementary 95% CI | One-sided upper bound | Decision |
| --- | ---: | ---: | ---: | --- |
| A. Chosen allocation minus control mean | -0.0155140283 | [-0.0170724141, -0.0139747192] | -0.0137454414 | Met |
| B. Behavioral minus raw, combined gauge | 0.0332605844 | [0.0283363303, 0.0381490242] | 0.0389947738 | Missed |

The [frozen protocol](../stage2_scorer/README.md) divides the one-sided
error budget of 0.025 equally between the two tests. Each test uses the
98.75th percentile of 10,000 paired bootstrap means. The resampling unit
is the teacher. Both contrasts use the same draws with seed 17893.

- **A** requires a one-sided upper bound below zero at alpha 0.0125.
  The bound was -0.013745441427453032, below zero.
- **B** requires a one-sided upper bound below zero at alpha 0.0125.
  The bound was 0.03899477377077152, above zero. The observed difference
  favored the raw decoder. The protocol specified no reverse-direction test.

The [scorer output](heldout/contrasts.json) records the 1.25th and 98.75th
percentiles. The [supplementary two-sided 95% intervals](heldout/intervals_95.json)
use the 2.5th and 97.5th percentiles of the same bootstrap means. They play
no role in either decision.

## A. Trading probes for rank

All three canonical coupled fits cost 96,778,240 modeled FLOPs apiece.
The control mean weights the two alternatives equally within each teacher.
Forward KL in nats is descriptive throughout.

| Allocation (probes, rank) | Mean MSE | Mean forward KL |
| --- | ---: | ---: |
| Validation choice (77, 64) | 0.230375554 | 0.111810237 |
| Fewer probes (53, 110) | 0.247860579 | 0.120105435 |
| Lower rank (101, 18) | 0.243918585 | 0.118318886 |
| Equal mean of controls | 0.245889582 | 0.119212161 |

Only the difference from the control mean was tested. These three allocations
cannot establish global optimality or a general scaling law.

## B. Combined gauge at (77, 64)

The combined action permuted hidden channels, changed the LoRA basis and
rescaled RMSNorm. The coupled behavioral decoder used 77 probes at rank 64.
The trained raw ridge hypernetwork used rank 64 and no deployment probes.

| Decoder | Mean MSE | Mean forward KL |
| --- | ---: | ---: |
| Coupled behavioral | 0.230375554 | 0.111810237 |
| Raw weight ridge | 0.197114970 | 0.094939380 |

Contrast B compares behavioral and raw decoders operating on different input
representations. One reads query responses and the other reads teacher
weights. The comparison does not isolate noncompact scaling alone.

## Individual gauge regimes

For comparison with the [validation table](../README.md), the following
descriptive means use 16,384 probes and rank 128. The raw decoder uses no
probes. This grid point differs from the primary allocation.

| Parameterization | Coupled MSE | One-shot MSE | Raw ridge MSE | Active MSE |
| --- | ---: | ---: | ---: | ---: |
| Canonical | 0.045868 | 0.048898 | 0.050693 | 0.045659 |
| Hidden permutation | 0.045868 | 0.048898 | 0.187158 | 0.045659 |
| LoRA basis change | 0.045868 | 0.048898 | 0.051082 | 0.045659 |
| RMSNorm rescaling | 0.045868 | 0.048898 | 0.048728 | 0.045659 |

Hidden permutation produced the largest change in raw ridge MSE at this
grid point. The two noncompact actions individually left it close to the
canonical value. Across the grid, maximum absolute drift was 7.11e-15 for
teacher outputs and 7.81e-13 for coupled and active predictions. Both were
below the 1e-11 tolerance.

## Evaluation record

The single evaluation ran in FP64 on an Apple M5 Pro with three CPU threads
and no MPS use. The [start receipt](heldout/unseal_start_receipt.json)
identifies the [scorer binding](../stage2_scorer/scorer_binding.json).
The [paired observations](heldout/paired_components.json) reproduce both
primary contrasts using the scorer's replay function. The [teacher matrix](heldout/matrix.csv)
contains 32,256 rows. Its [1,008 cell summaries](heldout/summary.csv)
include MSE and forward KL decompositions. The [checksums](heldout/SHA256SUMS)
cover this report and the held-out records.
