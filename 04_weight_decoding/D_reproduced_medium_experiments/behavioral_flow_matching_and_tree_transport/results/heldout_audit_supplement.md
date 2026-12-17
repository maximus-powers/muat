# Held-out tree transport audit

**0/5 settings passed the joint confirmation gate.** Only the closed tree for attention compilation beat both controls on agreement. Its paired lower bound was -12. Every closed tree exceeded the 1.010 retention limit and failed strict assignment identity.

Agreement counts cover 256 choices per setting (eight subjects with 32 choices each). The lower bound compares closed minus open tree counts using the frozen paired bootstrap. Max retention is the largest closed-tree perplexity ratio across subjects.

| Setting | Open tree | Closed tree | 4x S1 | Best of four | Lower bound | Max retention | Strict identity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Edit attention | 178 | 178 | 186 | 178 | 0 | 1.012790 | Fail |
| Edit SSM | 131 | 138 | 138 | 141 | -36 | 1.030929 | Fail |
| Compile attention | 245 | 242 | 229 | 230 | -12 | 1.018317 | Fail |
| Compile SSM | 160 | 151 | 143 | 160 | -50 | 1.023709 | Fail |
| Compile hybrid | 199 | 199 | 199 | 199 | 0 | 1.051689 | Fail |

Separate FP32 and FP64 checks returned the original receiver for Delta_z == 0 with zero decoder calls. Strict assignment identity instead requires exact permutation recovery with positive global and within-pair gaps.

## Recovery record

Attempt 1 stopped before persistence because the assignment checker compared a tuple of block gaps with a list. The [abort ledger](../stage2_recovery/attempt1_abort_ledger.json) records zero exported outputs. The original reservation and lock remain spent and unchanged.

A separate human authorization allowed one recovery on an L4 ($0.0048). The [runner](../stage2_recovery/run_recovery.py) enforces `retries=0` and converts the evidence through JSON before the original checks.

- Recovery authorization `human:recovery:e230a08f-0612-4739-a20c-ce46274303d4`
- Modal Function call `fc-01MA0X9R3SMWRCVP61KNMFPA2T`
- [Recovery binding](../stage2_recovery/recovery_binding.json) SHA-256 `3b2d6024bcddaa4b11db747b0a797d2cd168e2a94dff570223d1bf20e45ea98a`

The [machine-readable audit](heldout_audit_supplement.json) records the four original export digests. The table uses the [paired vectors](heldout_paired_vectors.json) and [summary](heldout_summary.json). The [receipt](heldout_receipt.json) binds the recovery to the original reservation.
