# Single-use evaluation

Stage 2 remains sealed. Tests use fabricated scores and temporary files.
No test needs real held-out responses. Neither verification nor a successful
preflight authorizes scoring.

A future operator must have independent human approval and a separately
reviewed SHA-256 of `scorer_binding.json`. From the study root, the module
`stage2_scorer.evaluate_heldout` requires `--claim-binding-sha256` and
`--human-authorization` with a reference of the form `human:<approval-id>`.
This is an audit reference. The program cannot authenticate human consent.
Use the authoritative Mac and CPU settings in the parent README.

The scorer verifies both checksum inventories, the validation choice,
package code, runtime and local checkpoint before claiming. It requires
at least 16,106,127,360 free bytes. It exclusively creates and syncs

```text
/Users/max/muat/.local_agent_state/refinement_state/unseal_claims/hypernet_prior_plus_analytic_readout_polish.lock
```

before constructing any scoring teacher. No retries are allowed. An
interruption consumes the attempt. Keep the claim permanently, including
after failure. Never run against a second claim directory.

The ordered paired panel contains 16 new noise draws on seen combinations
and 16 draws on the four diagonal combinations absent from development.
These test recombination of familiar skills. Each teacher contributes one
mean over 512 fresh sequences. All arms share that teacher's evaluation set.

The validation choice minimizes mean MSE among conditioned analytic arms
with median update time below 50 ms, then modeled FLOPs, then pool and sweep
count in lexicographic order. Freeze it for both contrasts. A subtracts raw
MSE from selected MSE and requires median update time strictly below 50 ms
again. B subtracts the mean-response counterpart with the identical pool
and sweep count. Negative favors conditioning. No choice uses scoring data.

Draw 16 paired teachers with replacement within each stratum, 10,000 times
with Python Random seed 85113, using the same indices for both contrasts.
Average the 32 differences in each draw. Apply Bonferroni to family alpha
0.05. Each one-sided test requires the 9,750th ordered bootstrap value
strictly below zero. Inference conditions on this trained generator and
fixed skill library. KL, individual strata and other arms are descriptive.

The scorer writes `heldout_paired_vectors.json`, `heldout_summary.json`,
`heldout_report.md` and finally `heldout_receipt.json` in `results/`.
The receipt contains the claim record and hashes of the three artifacts.
After a future run, `python -S score_frozen.py replay --verify` checks
the receipt and regenerates the summary and report from vectors without
Git, packages, model weights or a new claim. Replay checks consistency,
not the provenance of the measurements.
