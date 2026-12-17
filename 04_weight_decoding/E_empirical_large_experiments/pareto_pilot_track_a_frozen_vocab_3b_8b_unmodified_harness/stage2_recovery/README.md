# Recovering the interrupted Track A confirmation

**Confirmation remains sealed.** Assembly requires independent review and
a distinct human authorization. It uses CPU only, spends $0.00 on GPUs and
runs no benchmark, model, grader or generation job.

## What survived

On 2026-12-17 the coordinator collected eight stock receipts and 38
candidate receipts before a cloud preemption at 16:37:57 UTC. At 16:38:05 UTC
the restarted input encountered the original execution marker and stopped
with `FileExistsError: Execution already consumed`. The
[incident ledger](incident_ledger.json) identifies the original reservation,
frozen revision, inputs and execution record. That reservation remains spent.

All 26 checkpoints have four successful worker calls each. The
[transfer manifest](worker_transfer_manifest.json) orders them by arm, group
and call ID. Each row binds the original handle, ticket digest, input ID,
execution metadata, byte length and two independent observations of the
transfer hash. Modal's call graph supplied the status and input ID. The
attempts list records the inputs visible in the function call history.
The retry setting comes from the frozen launcher.

Each returned SHA-256 matched the raw bytes in the transfer Volume. The hash
of the canonical call ID to digest map is
`fbaa08ed0ca7e7a303e09e2e40638e5124cba1da09df16e3eb7b453cca5bca21`.
These checks establish transfer identity only. They disclose no scores.

The first recovery attempt stopped before reservation. The path check
rejected Modal's links at the two Volume roots. The attempt wrote no claim,
execution marker, lock, output or commitment. Its binding is retired. The
approval remains in the registry for audit.

## Read-only review

Run from the parent study with Python 3.12, Modal 1.7.0 and the workspace
packages installed. The tests use synthetic transfers and temporary stores.

```sh
sha256sum -c stage2_recovery/SHA256SUMS_RECOVERY
env -u PYTHONPATH -u GITHUB_TOKEN python -S score_frozen.py
pytest -q
python stage2_recovery/run_recovery.py preflight
```

Preflight runs in a CPU function with `/cache` and `/spool` mounted read-only.
Each platform link must point directly to the directory for the named
Volume ID. Both preflight and assembly reject links below either root.
Preflight checks the frozen scorer, recovery files, original Dict records,
four state files, five inputs, 104 handles and the raw SHA-256 and length
of all 104 transfers. It never opens the artifact tree or decodes a transfer.

Before approval the original approval, claim, execution and lock counts
must each be one. The active binding must have zero approvals. The separate
`retired_approvals` count must be one. Recovery claims, executions, locks and
commitments must all be zero. Both output files must be absent.

## Independent authorization

An independent referee must review and approve the revised
[recovery_binding.json](recovery_binding.json) by its exact SHA-256.
Only then may a distinct post-freeze human directive token (`human:<uuidv4>`)
authorize a single CPU-only assembly. A standing human execution authorization
issued after the original Stage 2 completion may supply that directive.
Bind its token digest to the reviewed file before assembly.

The external approval registry is `muat-frozen-vocabulary-track-a-approvals`.
Its key is a Python tuple of two strings.

```python
RECOVERY_KEY = "pareto_pilot_track_a_frozen_vocab_3b_8b_unmodified_harness:modern_11suite_v1:stage2:cpu_assembly_recovery"
approval_key = (RECOVERY_KEY, recovery_binding_sha256)
```

The value must be the lowercase hexadecimal SHA-256 of the entire ASCII
token `human:<lowercase-rfc4122-uuidv4>`, without a trailing newline. The
runner rejects both the original Stage 2 digest and the retired recovery
digest. It never provisions approvals. Keep the token out of command lines,
files and logs.

## After approval only

Set `RECOVERY_SHA256` to the independently reviewed binding digest. Enter
the fresh token at the hidden prompt. Run finalization once.

```sh
python stage2_recovery/run_recovery.py finalize --binding "$RECOVERY_SHA256"
```

A detached, nonpreemptible CPU function with zero retries checks all source
hashes and approval records before reserving the recovery. It creates the
claim and execution entries separately with conditional inserts in
`muat-frozen-vocabulary-track-a-claims`. It creates `recovery_lock.json`
exclusively under `/cache/modern_11suite_v1/stage2`, commits, reloads and
rechecks custody before decoding. Each insert is single-use. Treat any
uncertain or partial reservation as spent. Stop for review after a failure.
Never delete a marker, rerun the original coordinator or replace a worker.

The transfer mount is read-only. Assembly validates paths and receipts in
temporary storage. It applies the frozen stock floors and 0.50 minimum EOS
rate before decoding candidates. It reconstructs paired comparisons and
retention from the recorded observations. Every existing artifact must be
byte-identical. Unexpected entries, links and conflicting bytes stop recovery.
Missing files are published with exclusive Linux rename. After commit and
reload, the function verifies the complete tree and records the checksum at
`(RECOVERY_KEY, "commitment")`. The original claim and lock remain unchanged.

Use a clean, sealed checkout for export. Supply the same recovery approval.

```sh
python stage2_recovery/run_recovery.py export --binding "$RECOVERY_SHA256"
env -u PYTHONPATH -u GITHUB_TOKEN python -S score_frozen.py
```

Export checks the registry, receipt and committed bytes, then copies only
`results/stage2/{claim,lock,measurements}.json` and the study root
`heldout_commitment.sha256`. It requires `Held-out replay verified.` from
the unchanged offline scorer. The recovery lock and receipt remain on the
study Volume outside the export.
