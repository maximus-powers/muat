# Track 3: Cross-Donor Seam Transport Synthesis (Category B)

## Objective

Interleave heterogeneous blocks and sublayers across `>= 3` verifier-scrambled
donors by solving low-distortion orthogonal seam transport maps between
adjacent donor residual spaces using neutral probe responses.

## Constraints

- Minimum `3` distinct scrambled donors with `max_single_donor_weight <= 0.40`.
- Gauge-invariant Procrustes similarity `< 0.88` to every individual donor
  layer across depth.
- Rung 2 promotion requires `--lodo-degradation-verified` showing measurable
  degradation when any contributing donor is removed.

## Receipts

Immutable evaluation receipts are written to `receipts/round_<NNN>_<run_id>.json`
by `verifier/verify_from_scratch_external.py`.
