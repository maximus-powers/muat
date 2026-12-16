# Single-use paired evaluation

Stage 2 is sealed. The verifier and synthetic tests run without scoring.
They do not authorize a run. Independently review the binding digest and
confirm the human authorization record before any future evaluation.

The module `stage2_scorer.evaluate_heldout` runs from the study root with
`--binding-sha256` and `--human-authorization-ref human:<session-id>`.
The reference identifies an external approval and cannot authenticate it.
After checking the development freeze, runtime, binding and scorer, the
scorer exclusively creates and syncs the permanent claim at
`/Users/max/muat/.local_agent_state/refinement_state/unseal_claims/coscaling_and_symmetry_stress_matrix.lock`.
It then writes an exclusive start receipt under the sibling directory
`coscaling_and_symmetry_stress_matrix/` before generating teachers or queries.
Use one authoritative filesystem. Any interruption after claiming consumes
the attempt. Never delete, replace or retry a claim.

There are 32 paired teachers with 4,096 fresh evaluation queries apiece.
The canonical optimum minus the mean of the low-probe and low-rank controls
is contrast A. Coupled minus raw under the combined permutation, LoRA and
RMSNorm action at the optimum is contrast B. Both use MSE. Negative values
favor the nominated behavioral allocation. Both controls remain individually
visible. No metric or allocation is selected during evaluation.

Each teacher contributes five MSEs and five forward KLs to
`paired_components.json`. The separate matrix and summary CSVs contain all
four single-gauge regimes and the diagnostic decomposition. Replay reads
the complete ordered JSON array with `replay(rows)` in the scorer module.
It uses 10,000 common paired teacher resamples with seed 17893, recording
the mean and percentile endpoints at 0.0125 and 0.9875 in `contrasts.json`.
For each primary hypothesis, the one-sided upper bound must be below zero
at Bonferroni alpha 0.025 / 2. All KL and matrix analyses are descriptive.
Replay requires neither a new claim nor regeneration of any teacher.
