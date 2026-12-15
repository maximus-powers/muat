# Wave-0 retrospective scorecard

Source revision `2f55e32047bd8a7cd679f78378daa5ca8f84c63b`.
These retrospective checks leave the original study decisions unchanged.

| Study | Gate | Evidence | Decision |
| --- | --- | --- | --- |
| B1 full | LOFO transfer | R² -0.07911, p 0.95305 | BLOCK |
| B1 deduplicated | LOFO transfer | R² -0.09581, p 0.91808 | BLOCK |
| A1 | Split 2 calibration | KL 2.09561 vs 1.68192 | BLOCK |

## Transfer at 512 probes

Leave-one-family-out (LOFO) requires grouped R² > 0 and p < 0.01.
Both cohorts lost to the training-fold mean. The study's saturation
verdict was inconclusive in both cohorts. The reported p
values use one representative per parent and 1,000 within-tercile
permutations. The full cohort's representative R² was -0.09119.

## Calibration on the unseen residual layout

Validation selected SANE-ChunkParallel. On Split 1 its KL was
1.15885 against 1.47993 for zero weights.
On Split 2 with unseen classes, the selected decoder had to beat
zero weights. Its excess KL was +0.41369 nats per image.
Of the six functional arms, 0 beat zero weights.
The separate weight-regression arm scored 1.67706.
KL measures distribution mismatch. It does not isolate its cause.

## Resource backtest

Five synthetic runs predicted the sixth at 256 million parameters.
Predicted RSS was 6256.49 MiB against 4856.47 MiB observed.
Throughput 0.9604 predicted and 0.9415 observed steps/s.
No hardware budget was specified for this comparison.

## Scope

The finite diagnostics draw on Paper 1 (6676e5fe), Proposition 1 and
Section 6, Theorem 2. Neither result certifies these empirical checks.
Unscored gates remain open. The JSON report records input hashes.
