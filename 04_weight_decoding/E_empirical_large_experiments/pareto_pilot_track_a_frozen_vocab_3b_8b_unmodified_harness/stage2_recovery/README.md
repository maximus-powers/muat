# Recovering the interrupted Track A confirmation

**Confirmation remains sealed.** Independent review of the exact recovery
binding must precede registration. Assembly runs on CPU only. It runs no
model, benchmark, grader or generation job and spends $0.00 on GPUs.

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

The first recovery attempt stopped before reservation. The path check
rejected Modal's links at the two Volume roots. The attempt wrote no claim,
execution marker, lock, output or commitment. Its approval remains in the
registry under the retired binding.

The next recovery call, `fc-01MA2T1YZDQJ42AC9VV1SMC7PP`, reserved
`cpu_assembly_recovery` and assembled the transfers. Publication stopped
at the first missing artifact. The mounted Volume rejected
`renameat2(RENAME_NOREPLACE)` with `EINVAL` (errno 22). The read-only
inspection found 676 files and 309 directories under `artifacts/`. Of 47
worker directories, 46 contained receipts. The only empty directory was
`fc-01MA2BD7E6GHZMTX6ZQ5541MAC/bigcodebench/`. There were no links,
no separate staging tree at the state root, no recovery receipt and no
measurement or commitment. The original lock and the spent v1 recovery
lock remain in place. Never remove, replace or reuse either reservation.

## Read-only review

Run from the parent study with Python 3.12, Modal 1.7.0 and the workspace
packages installed.

```sh
sha256sum -c stage2_recovery/SHA256SUMS_RECOVERY
env -u PYTHONPATH -u GITHUB_TOKEN python -S score_frozen.py
pytest -q
python -m stage2_recovery.smoke
python stage2_recovery/run_recovery.py preflight
```

The smoke test uses an ephemeral Volume v2 and an ephemeral claims Dict.
Its approvals exist in memory only. The CPU function seeds synthetic inputs,
one matching file and an empty directory. It tests exclusive creation,
reservation, assembly, publication, commit, reload and offline replay.
It mounts neither study Volume.

Preflight mounts both `/cache` and `/spool` read-only. Each platform link
must point directly to the directory for the named Volume ID. Links below
either root fail validation. Preflight checks the source bindings, Dict
records, original state files, v1 lock, five inputs, 104 handles and the
length and SHA-256 of all 104 raw transfers. It never decodes a transfer
or reads an artifact body. The canonical call ID to transfer digest map
must hash to
`fbaa08ed0ca7e7a303e09e2e40638e5124cba1da09df16e3eb7b453cca5bca21`.
These checks establish transfer identity only.

Before registration, require the following counts and one separate retired
approval under the v1 key. Both output files must be absent.

| Reservation | Approvals | Claims | Executions | Locks | Commitments |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 1 | 1 | 1 | 1 | 0 |
| Recovery v1 | 1 | 1 | 1 | 1 | 0 |
| Recovery v2 | 0 | 0 | 0 | 0 | 0 |

## Independent authorization

Require an independent referee's `# RECOVERY DESIGN PASS` on the exact
SHA-256 of [recovery_binding.json](recovery_binding.json) before registering
any approval. The runner never registers approvals. Authorization covers
one deterministic assembly of the fixed 104 transfers through the frozen
scorer binding
`500b9f42222da9ad52dc9d13382ca7835ffc1790da2e49de8b202dbcc05dda2f`.
There is no choice of checkpoints, workers, splits, thresholds, exclusions,
scoring rules or replacement runs.

The standing directive came from the user in thread
`5f0b6a20-8cfb-4584-b33e-66e904e8587d`, message
`88988207-ed6b-428e-923a-8d3985c20ef1`, at 2026-12-17T19:28:47.320Z.

> you don't need to wait for me to approve, I want to move fast on this so just go for it

Use either a fresh `human:<uuidv4>` or a scoped
`human:<uuidv4>:cpu_assembly_recovery_v2`. The UUID must be canonical
lowercase RFC 4122 version 4. For the standing directive use the message
UUID with that exact scope. Its bare token is spent. Both earlier directives
are ineligible even with a scope. Both prior recovery bindings are retired.

The approval registry is `muat-frozen-vocabulary-track-a-approvals`.
Use a Python tuple of two strings as its key.

```python
RECOVERY_KEY = "pareto_pilot_track_a_frozen_vocab_3b_8b_unmodified_harness:modern_11suite_v1:stage2:cpu_assembly_recovery_v2"
approval_key = (RECOVERY_KEY, recovery_binding_sha256)
```

The value is the lowercase hexadecimal SHA-256 of the entire ASCII token
including any scope, without a trailing newline. Keep the token out of
command lines, files and logs.

## After approval only

Set `RECOVERY_SHA256` to the independently reviewed binding digest.
Enter the authorized token at the hidden prompt. Run finalization once.

```sh
python stage2_recovery/run_recovery.py finalize --binding "$RECOVERY_SHA256"
```

A detached, nonpreemptible CPU function with zero retries checks custody
and source hashes. It conditionally inserts the claim and execution into
`muat-frozen-vocabulary-track-a-claims`. It creates a fresh directory
`cpu_assembly_recovery_v2/` under `/cache/modern_11suite_v1/stage2/`,
writes its lock, commits, reloads and rechecks custody before decoding.
Any uncertain or partial reservation is spent. Stop for review on failure.

The transfer mount stays read-only. Assembly validates paths and receipts
in container-local `/tmp`. It applies the frozen stock floors and 0.50
minimum EOS rate before decoding candidates. It reconstructs paired
comparisons and retention from the recorded observations. Before adding
any artifact, it checks the entire existing tree against the reconstruction.
Expected empty directories and files with matching lengths and SHA-256
digests are preserved. Extra entries, links and conflicting bytes stop
recovery.

Each missing file, lock, measurement, checksum and receipt uses exclusive
creation. The writer completes all writes, syncs and closes the file, then
rereads its length and SHA-256. An interrupted write can leave a partial
file. Never truncate or delete it. After commit and reload the function
checks the full tree, inputs, custody and outputs before conditionally
recording the checksum at `(RECOVERY_KEY, "commitment")`.

Use a clean, sealed checkout for export with the same recovery approval.

```sh
python stage2_recovery/run_recovery.py export --binding "$RECOVERY_SHA256"
env -u PYTHONPATH -u GITHUB_TOKEN python -S score_frozen.py
```

Export checks the registry, receipt and committed bytes, then copies only
`results/stage2/{claim,lock,measurements}.json` and the study root
`heldout_commitment.sha256`. It requires `Held-out replay verified.` from
the unchanged offline scorer. The recovery locks and v2 receipt stay on
the study Volume outside the export.
