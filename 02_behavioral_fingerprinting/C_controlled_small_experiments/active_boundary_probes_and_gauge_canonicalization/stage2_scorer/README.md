# Single-use confirmation

Stage 2 remains sealed. Development tests use fabricated vectors and
temporary paths. Neither verification nor replay authorizes scoring.

Future evaluation requires separate human approval, the externally checked
SHA-256 of `scorer_binding.json` via `--claim-binding-sha256` and a reference
of the form `human:<approval-id>` via `--human-authorization` for
`evaluate_heldout.py`. The reference records approval and cannot authenticate
it. Use the authoritative filesystem and the CPU environment in the parent
README. Check the independently recorded digest before running any code.

The scorer verifies both inventories, development replay, binding, absence
of outputs, runtime and regenerated fit panels. It requires at least
16,106,127,360 bytes (15.0 GiB) free. It exclusively creates and syncs

`/Users/max/muat/.local_agent_state/refinement_state/unseal_claims/active_boundary_probes_and_gauge_canonicalization.lock`

before constructing any confirmation teacher or evaluation input. An
interruption consumes the attempt. Retries = 0. Never remove or replace the
claim. Seeds 100000 through 100031 are reported as ordinal IDs 0 through 31.

The frozen estimands use the same 32 teachers across all comparisons.
For each teacher subtract each baseline from the locked A method and
subtract uncanonicalized from behavioral for B on the boundary panel.
Resample teachers jointly with replacement 10,000 times using Python
Random seed 81357. The upper bound is order statistic 9,875 of the
sorted paired bootstrap means. The one-sided family budget of 0.025 is
split equally across A and B. A is an intersection test requiring both
upper bounds strictly below zero. B requires its bound strictly below
zero. Report all three differences even if a decision fails.

Exclusive outputs under `results/` are `heldout_paired_vectors.json`,
`heldout_summary.json`, `heldout_report.md` and finally
`heldout_receipt.json`. The development inventory excludes them. In a
plain archive, `python -S score_frozen.py replay --verify` checks the full
ordered matrix, recomputes means, contrasts, decisions, report and receipt
digests and compares exact bytes. Replay cannot prove the origin of the
vectors or authorize another attempt.
