# Single-use evaluation

Stage 2 remains sealed. From the study root, `python -S score_frozen.py`
checks both checksum inventories and reconstructs validation selection.
Run `python -m pytest -q` for synthetic preflight. The tests use a temporary
claim and generated scores, exercise an interrupted attempt, detect
tampering and replay in a copy without Git. The local validation test
reloads fitted states when present. No test constructs reserved examples.

A future operator needs independent human approval for the exact SHA-256
of [scorer_binding.json](scorer_binding.json). The module
`stage2_scorer.evaluate_heldout` requires both `--claim-binding-sha256`
and `--human-authorization human:<approval-reference>`. Verify the external
record separately. The argument records a reference and cannot authenticate
the person. Use the original checkout and authoritative local state.

The scorer checks the binding, inventories, package sources, runtime,
15 GiB free-space floor, state hashes and exact validation replay. It
exclusively creates and syncs the permanent claim at
`/Users/max/muat/.local_agent_state/refinement_state/unseal_claims/shared_dense_growth_vs_compartmentalized_experts.lock`
before constructing any reserved inputs. An interruption consumes the
attempt. Retries are zero. Never remove or replace the claim.

Each arm has one ordered vector of [correct, forward KL, answer NLL, fired]
rows aligned with the shared group list. The scorer exclusively writes
`results/heldout_paired_vectors.json`, `results/heldout_summary.json`,
`results/heldout_report.md` and `results/heldout_receipt.json`. These files
are outside the development inventory. After an authorized run only,
`python -S score_frozen.py replay --verify` checks receipt digests and
recomputes the contrasts, intervals and report without weights or Git.
The receipt supports consistency checks. Authenticity depends on the
independently retained binding and claim.
