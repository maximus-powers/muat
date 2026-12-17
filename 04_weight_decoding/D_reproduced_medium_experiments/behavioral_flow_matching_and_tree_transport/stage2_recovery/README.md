# Behavioral flow confirmation recovery

**Confirmation is on hold.** A human must review this binding and explicitly
authorize this recovery with a fresh `human:recovery:<canonical-lowercase-nonzero-uuid>`
reference. The reference is public audit metadata. A format check cannot
establish that approval was granted. The runner rejects a general
`human:<uuid>` and reuse of the Attempt 1 UUID.

## Attempt 1

The [abort ledger](attempt1_abort_ledger.json) records the freeze at
`cbbc6c6d0ee8bee4a4a5f3decf2b088dedb6c79a`. CPU preflight
`fc-01MA0SBMJ62J3B0AQZCSV4F249` passed. Confirmation
`fc-01MA0SCRARYA8BMDKB009R23X9` ran once with zero retries on one L4
for 28.54 seconds ($0.0062). Evaluation finished in memory. Before any
result write, `reporting.py:60` raised `ValueError: Invalid paired evidence`.
The assignment helper returned a tuple for `block_gaps`. The checker compared
it to a list. Open validation had already passed through JSON, which converts
tuples to lists. Read-only export `fc-01MA0SEQB9XPNHAD8JV84FX2J4` found zero
outputs. No held-out metrics, accuracy values or log probabilities were
persisted, logged, viewed or used in decisions.

The original Dict entry and lock remain spent. Checkpoint
`00f8c34f8bbacb695c3cd4a35ba66d958de51417d0be6c0f98e48900127808a3`
is unchanged. Recovery retains the frozen model, seeds, prompts, schedules,
controls and decision rules. A source comparison checks the computation
after the lease check. The runner passes the full payload through JSON before
the frozen reporting checks. This preserves the numerical evidence.

## Read-only checks

Use Python 3.12, Modal 1.7.0 and the editable packages from the repository.
From the parent study directory, supply the independently reviewed digest
of `stage2_recovery/recovery_binding.json` as `RECOVERY_SHA256`.

```sh
python -S score_frozen.py
sha256sum -c stage2_recovery/SHA256SUMS_RECOVERY
python -m pytest -q test_freeze.py stage2_recovery/test_recovery.py
python stage2_recovery/run_recovery.py preflight --binding "$RECOVERY_SHA256"
```

Preflight uses a read-only CPU mount. The 24 checks cover 21 original study
files (including both checksum lists), checkpoint bytes, canonical Dict entry
and exact lock bytes. Package and configuration digests are checked separately.
Any recovery record or prior output blocks confirmation.

## Only after separate human approval

Replace the placeholder below with the reference to that decision.

```sh
python stage2_recovery/run_recovery.py confirm --binding "$RECOVERY_SHA256" \
  --human-authorization "human:recovery:<canonical-lowercase-nonzero-uuid>"
```

One L4 input with zero retries reserves a distinct key and creates
`stage2.recovery.lock` exclusively. It commits, unconditionally reloads and
checks both records and the current input before constructing the panel.
Treat an uncertain reservation as spent. Never remove or replace either
claim or lock. Never repeat confirmation.

A fresh read-only CPU worker checks the four committed files. If transfer
was interrupted, use `export` in a clean checkout with the same arguments.
The frozen three-file replay requires the original binding and claim name
and a bare UUID authorization field. The receipt presents the recovery UUID
in that legacy format for replay only. Its nested `record.recovery` retains
the actual claim, binding, scoped approval and worker input. The recovery
reader also verifies the Markdown report digest and regenerates the report.
Run `python -S score_frozen.py` again after export to replay the paired
vectors and summary without Git or Torch.
