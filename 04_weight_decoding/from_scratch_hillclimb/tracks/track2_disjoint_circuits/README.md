# Track 2: Disjoint Subcircuit Extraction and Reassembly (Category B)

## Objective

Decompose verifier-scrambled causal LM donors into functional attention-head and
SwiGLU MLP subcircuits, transport them into a shared orthogonal residual frame
via probe covariance / Procrustes alignment, and assemble a balanced multi-donor
model without dominant single-donor copying.

## Constraints

- Minimum `3` distinct scrambled donors with `max_single_donor_weight <= 0.40`.
- Gauge-invariant Procrustes similarity `< 0.88` against every individual donor
  layer and embedding matrix.
- Ephemeral evaluation checkpoints must reside under
  `/private/tmp/muat-fs-hillclimb/eval_slot/track2/` and use
  `--delete-checkpoint-after-eval`.

## Receipts

Immutable evaluation receipts are written to `receipts/round_<NNN>_<run_id>.json`
by `verifier/verify_from_scratch_external.py`.
