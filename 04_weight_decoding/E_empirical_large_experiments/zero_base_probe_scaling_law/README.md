# How many probes can replace a trained starting point?

With 65,536 active probes at the 35M rung, scratch distillation reached
0.1213 nats of validation KL and 94.92% structured accuracy. A closed-form
readout on fixed Transformer features reached 1.1486 nats and 25.15%.
The probes contain information this readout did not recover. These are
single-seed development measurements on small tasks.

## Forward KL at 65,536 sequences

All columns use the same 4,096 validation prompts at each scale. Lower is
better. The closed-form columns use the full output space.

| Nominal size | Scalar closed | Random dense closed | Active closed | Scalar distilled | Random dense distilled | Active distilled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1M | 4.7735 | 1.1459 | 1.1636 | 2.1720 | 0.2627 | 0.2926 |
| 10M | 4.7571 | 1.1475 | 1.1578 | 3.0445 | 0.2273 | 0.2085 |
| 35M | 4.6381 | 1.1018 | 1.1486 | 3.8324 | 0.1564 | 0.1213 |

At 35M the active closed-form fit beat shuffled responses (2.7801), the
probe marginal (2.7153) and uniform output (5.1748). The scalar closed-form
fit lost to its marginal (3.5288). At that same scale active distillation
gave byte NLL 2.4183 on technical prose, compared with 2.3112 for the
teacher. Random dense probes beat active probes for every full-rank
closed-form fit at the largest budget. Activation participation ranks at
35M were 25.79 and 26.29 respectively. There is no consistent evidence
that tree selection saves probes.

## Does the proposed law extrapolate?

The pooled fit has R-squared 0.6732, with 0.6728 when each open scale is
omitted in turn. Within scalar, random dense and active probes the respective
R-squared values are -37.06, -19.64 and -38.29. Most of the pooled signal
comes from the difference between channels. A constant per channel beats
the curve within each channel. The fitted rank exponents hit their bounds.
Consequently the following inversions are unreliable as capacity plans.

The [development manifest](results/dev_freeze_manifest.json) freezes every
coefficient, threshold, interval, budget frontier and prediction. Here N is
measured in millions. The fitted values are c0 about zero, A = 12.15668,
alpha = 0.004923, beta = 0.13572, B = 170.876, gamma = -3 and delta = 3.
The paired active bandwidth multiplier is 0.5183, giving an inferred
active/random probe-cost ratio of 1.9296. A sensitivity fit that optimizes
the multiplier jointly with the other parameters drives it to the upper
bound of 8. The two estimators disagree even on direction.

| Target | Scalar at KL 1 | Dense random at KL 1 | Active at KL 1 | Scalar at KL 2 | Active at KL 2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 72M | 38,308,414 | 57,007 | 109,998 | 231,883 | 666 |
| 100M | 38,767,582 | 57,690 | 111,316 | 234,662 | 674 |
| 1B | 42,144,278 | 62,715 | 121,012 | 255,102 | 733 |
| 7B | 45,226,215 | 67,301 | 129,861 | 273,757 | 787 |

All entries are full-rank model projections. The requested comparison to a
pretrained receiver lacks a matched trained-base arm here. The extrapolation
cannot establish a necessary probe count or a cost ratio to such a receiver.

At the sealed rung the frozen active minus scalar prediction is -1.30136 nats
at full rank and 65,536 probes. The point forecasts are 1.07281 and 2.37417,
with descriptive intervals [0, 2.35613] and [0, 4.82915]. Only the
[confirmation scorer](stage2_scorer/README.md) can test that prediction.

## Reproduce development

See the [protocol](PROTOCOL.md) for architecture, training, splits, error
interpretation and hardware. From this directory, use the pinned environment.
The first two commands regenerate training records and validation results
in a fresh reproduction checkout. Skip them to verify the recorded freeze.

```sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
python teacher.py
python run.py
ruff check .
ruff format --check .
mypy --strict .
pytest -q
python score_frozen.py
sha256sum -c SHA256SUMS
(cd stage2_scorer && sha256sum -c SHA256SUMS_STAGE2)
```

The replay checks the saved metrics and recomputes the law. Full split
tests use the L40S. The per-scale records include bank digests, checkpoint
digests, training gates, task-level scores, control scores, incremental
timings and peak allocated bytes. Timings and memory can vary across runs.
