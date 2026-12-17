# Held-out wire decoder results

Four sequential sweeps gave the lowest mean forward KL in every task.
Live wire feedback (S1) improved on weights with QR and on the polished
prior in all four tasks. Teacher forcing did slightly better than S1 in
each case. The 16 synthetic donor families recur across tasks, so the
four comparisons are dependent.

## Prediction and identification

The table gives mean forward KL from donor to student in millionths of
a nat per token. Lower is better. The last three rows are compilation
tasks. The unseen target mixes two recurrence blocks, two attention
blocks and a final recurrence block.

| Task | Weights + QR | Teacher forcing | Prior + polish | S1 | S2 | Four sweeps | Best of four |
|---|---:|---:|---:|---:|---:|---:|---:|
| Edit | 135.074 | 126.887 | 135.182 | 127.121 | 125.518 | 108.598 | 123.678 |
| Attention + SwiGLU | 203.837 | 191.743 | 203.244 | 192.100 | 186.936 | 166.169 | 185.547 |
| SSM | 207.503 | 180.762 | 207.035 | 182.050 | 179.258 | 152.247 | 179.587 |
| Unseen mix | 274.645 | 223.755 | 267.785 | 227.510 | 231.558 | 187.754 | 231.490 |

Every S1 row had a strict diagonal minimum. Each panel also had a unique
identity assignment and positive gaps in both parity strata. Weights
with QR, teacher forcing and prior with polish each scored 16/16 per
panel as well. All 12 paired hit lower bounds were zero using the
frozen 10,000 family resamples. The gate requires strictly positive
bounds against all three controls, so no panel passed.

S1 assignment gaps below use integer costs rounded after scaling by
10^9. The parity column gives the smaller within-stratum gap. KL
differences use the units above and were calculated before rounding.
Negative values favor prefix search (S2).

| Task | S1 hits | Global gap | Parity gap | S2 minus S1 | S2 minus four sweeps | S2 minus best of four |
|---|---:|---:|---:|---:|---:|---:|
| Edit | 16/16 | 1279225 | 1279225 | -1.603 | +16.920 | +1.841 |
| Attention + SwiGLU | 16/16 | 1208208 | 1208208 | -5.163 | +20.767 | +1.389 |
| SSM | 16/16 | 1231520 | 1231520 | -2.792 | +27.011 | -0.329 |
| Unseen mix | 16/16 | 1249907 | 1249907 | +4.048 | +43.804 | +0.068 |

S2 lowered KL relative to S1 on three tasks. It beat best of four only
on SSM and lost to four sweeps everywhere. The gate requiring a win
over both controls passed on 0/4 tasks. All three search procedures
matched expansion counts and measured matrix FLOPs within each task.
The gain schedules differ and these counts exclude some operations,
so this comparison cannot isolate pruning or establish equal runtime.

## Numerical checks

The zero edit preserved every parameter exactly. For each of the 16
editing cases, the polished S1 wire decoder used the positive-diagonal
QR factorization of the transposed nonsingular embedding to choose
coordinates. The twin applied one orthogonal residual basis change
from the first block's QR factor. Editing the twin and rotating the
edited original agreed to a maximum absolute parameter difference of
6.55651e-7 in FP32 and 1.44329e-15 in FP64, below 1e-6 and 1e-12.
This check covers those orthogonal twins of the edit model only.
It gives no guarantee for arbitrary invertible changes of basis,
singular embeddings, compilation or other schedules.

Across all arms, the largest calibration and reserved retention ratios
were 1.00091867 and 1.00086736, below 1.007 and 1.010 respectively.
Peak active GPU allocation was 40,437,760 bytes.

## Offline replay

The [paired vectors](heldout_paired_vectors.json) preserve the exact
bytes recorded as `heldout_vectors.json` in the [receipt](heldout_receipt.json).
The scorer verifies those bytes and recomputes the [summary](heldout_summary.json).
This report is derived separately. Run the following from the experiment
directory to restore the receipt filename in a temporary directory.

```sh
replay=$(mktemp -d)
cp results/heldout_paired_vectors.json "$replay/heldout_vectors.json"
cp results/heldout_summary.json results/heldout_receipt.json "$replay/"
approval=$(python -S -c 'import json; print(json.load(open("results/heldout_receipt.json"))["authorization"])')
python -S score_frozen.py replay --directory "$replay" --human-authorization "$approval"
```
