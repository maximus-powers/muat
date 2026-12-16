# Bridge confirmation recovery

Stage 2 remains sealed. The first invocation reserved its claim and failed at
the mounted volume commit, before prompt loading or endpoint download. Both
original claim records must remain intact. Scientific review grants no
execution authority.

From the study parent, use Python 3.12 and Modal 1.7.0 in environment
`main`. These CPU checks run in separate apps. Only the probe mounts the
volume. It writes one random JSON marker outside the study, verifies its
bytes from another container, removes it and commits the removal.

```sh
python -m bridge_stage2_function_runner.run_recovery --prove-volume-commit-cpu
python -m bridge_stage2_function_runner.run_recovery --synthetic-cpu
```

The synthetic test uses manifest identifiers with invented answers, tensors,
a local ledger and a disposable study copy. It never renders a prompt.
An empty checkout can verify both checksum lists and replay the three
paired contrasts with the original scorer after a successful export.

## Authorized operation only

Check `SHA256SUMS_RECOVERY` from this directory. Obtain the independently
recorded recovery binding digest and a separate explicit human authorization.
Only then, from the study parent in a clean checkout, invoke once.

```sh
python -m bridge_stage2_function_runner.run_recovery execute \
  --recovery-binding-sha256 "$RECOVERY_SHA256" \
  --human-authorization "$HUMAN_AUTHORIZATION"
```

The authorization must begin with `human:` and identify the decision.
It is recorded verbatim in the receipt. Never supply credentials there.
The worker uses the existing volume and ledger, one L40S and zero retries.
Modal 1.7 calls the one-input setting `single_use_containers=True`.
Any reservation, including an uncertain commit, spends the attempt.
Stop on any failure. Never clear a key or lock, retry or resume scoring.

The runner checks the frozen statement trees, loads the original helpers
and keeps the scorer binding in the summary. The frozen replay uses seed
513071, 10,000 family draws, tails of 0.025/3 and new comparators each draw.
Gate C stays inactive. A fresh reader verifies the three committed JSONs
in the study's `heldout_exports` directory. The launcher writes those exact
bytes exclusively into `results`, checks both frozen inventories and replays
in a temporary copy without Git.
