# Track 1: Multi-Donor Residual Block Booster (Category B)

## Objective

Compile a coherent causal Transformer from `>= 3` verifier-scrambled donor
checkpoints by aligning per-layer residual gauges `Q_{m,l} in O(d)` and internal
GQA head / SwiGLU neuron permutations `Pi_{m,l}` using only neutral conditioning
probe interfaces in `/private/tmp/muat-fs-hillclimb/scrambled_donors/`.

## Constraints

- Minimum `3` distinct scrambled donors with `max_single_donor_weight <= 0.40`.
- Empirical gauge-invariant orthogonal Procrustes similarity to every individual
  donor layer must remain `< 0.88` (normalize per-donor tensor Frobenius norms
  before weighted averaging so early high-LR checkpoints do not dominate layer
  energy).
- Conditioning probes must remain strictly disjoint from
  `/private/tmp/muat-fs-hillclimb/verifier_eval_data/`.
- Rung 2 capability promotion requires leave-one-donor-out ablation proof
  (`--lodo-degradation-verified`), and any post-compilation gradient refinement
  requires a wall-clock-matched random-initialization receipt.

## Receipts

Immutable evaluation receipts are written to `receipts/round_<NNN>_<run_id>.json`
by `verifier/verify_from_scratch_external.py`.
