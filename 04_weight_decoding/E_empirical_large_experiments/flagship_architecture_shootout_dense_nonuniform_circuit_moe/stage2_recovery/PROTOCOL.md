# One hardware substitution for the sealed architecture shootout

Confirmation remains sealed. Require an independent `# RECOVERY DESIGN PASS`
on the exact [binding](recovery_binding.json) before provisioning a receipt
or starting recovery. Run the commands below from the parent study directory
with Python 3.13, Modal 1.7.0 and the three locked workspace packages installed.

## What can be recovered

The v2 coordinator `fc-01MA3TMFFP290NQ6CKQCFTTS9T` dispatched 196 workers
with zero retries. The [frozen protocol](../PROTOCOL.md) still governs all
model, data, generation, grading and admission decisions. Exactly one worker
failed. At index 178, `7B-moe/live` on L40S, vLLM reported room for 672 KV
tokens against a required sequence length of 32768. The capacity check stopped
the worker before it generated or scored any of its 45 items.

Only this worker may run again, once on A100-80GB. It uses the same `live`
image, frozen launcher, read-only study mount, claim, offline assets and
`/cache/stage1/frozen_v2/shard.py`. The original failed call stays in the
ledger. The other 195 workers can only be reattached. Losing a result,
another capacity failure, a preemption, an unresolved dispatch or any
verification failure stops recovery. Never resubmit or remove a reservation.
GPU capacity and result availability remain untested until execution.

## Read-only review

```sh
sha256sum -c SHA256SUMS
sha256sum -c stage2_recovery/SHA256SUMS
python3.13 -S score_frozen.py
python3.13 -m pytest -q stage2_recovery tests
mypy --strict .
ruff check .
python3.13 -m stage2_recovery.run_recovery --check-registration
python3.13 -m stage2_recovery.run_recovery --smoke-ephemeral
python3.13 -m stage2_recovery.run_recovery --preflight
```

Registration creates two function definitions against empty ephemeral volumes
and submits no inputs. Each CPU smoke test uses three fresh ephemeral Volume v2
mounts, an ephemeral Dict, fabricated outcomes and mock handles. The first
interrupts the launcher and redelivers the same call. Require one launcher
entry, zero original results opened and no commitment. The second checks
the complete v2 schema, real stock floors and rejection of a one-byte change.
The fixtures bypass the large input inventory and discard the temporary export.

Preflight reads frozen sources and custody metadata on
`muat-study45-flagship-shootout-vol`. It never requests a worker result.
Require tokens, bindings, claims, plans and commitments in this order.

| Reservation | Tokens | Bindings | Claims | Plans | Commitments |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 1 | 1 | 1 | 1 | 0 |
| v2 | 1 | 1 | 1 | 1 | 0 |
| Recovery | 0 | 0 | 0 | 0 | 0 |

Compare the ordered worker table with `terminal_ledger.json` on
`muat-study45-stage2-v2-diagnostics-01ma3tmffp290nq6ckqcftts9t`.
Its SHA-256 is
`53d6388559f797d6bbf37d89c8050dbf962e3d4c76b0ea2408123e6d6e0253eb`.
The verifier reconstructs those exact diagnostic bytes by removing the
added policy fields. It checks all 196 intent and receipt pairs against
the v2 plan and both recorded digests.

## Independent referee only

After passing review, set `PIN` and `AUDIT_SHA` to the independently
verified SHA-256 values for the recovery binding and canonical receipt.
Only the referee should run the following command. It refuses an existing
volume. The recovery runner has no approval registration action.

```sh
python3.13 - "$PIN" "$AUDIT_SHA" <<'PY'
import io, sys, modal
from stage2_recovery.records import AUDIT, REFEREE, STUDY, Plan, sha
body = Plan.load(STUDY, sys.argv[1]).audit
if sha(body) != sys.argv[2]:
    raise ValueError("Unexpected receipt")
modal.Volume.objects.create(REFEREE, version=2, allow_existing=False)
volume = modal.Volume.from_name(REFEREE)
with volume.batch_upload(force=False) as upload:
    upload.put_file(io.BytesIO(body), "/" + AUDIT)
if b"".join(volume.read_file(AUDIT)) != body:
    raise ValueError("Receipt read-back failed")
print(REFEREE, AUDIT, sha(body))
PY
```

The sole file is `/recovery_audit.json` on
`muat-study45-independent-audit-v2-recovery`. Its compact sorted JSON ends
in one newline. It records independent approval of this recovery scope,
binding, original claim and terminal ledger with `synthetic=false`.
The coordinator mounts the volume read-only. The v2 approval cannot
authorize recovery.

## Single authorized execution

After the referee has verified the uploaded receipt, use the approved
binding digest and enter the scoped human token at the hidden prompt.
The exact token is `human:<directive>:<scope>`, using the original
directive `88988207-ed6b-428e-923a-8d3985c20ef1` and scope
`flagship_architecture_shootout_dense_nonuniform_circuit_moe_stage2_v2_recovery`.
This command incurs GPU cost.

```sh
python3.13 -m stage2_recovery.run_recovery --register-and-recover --binding "$PIN"
```

The detached CPU coordinator is nonpreemptible with a 14400 second timeout.
The worker is preemptible, network-blocked, restricted from Modal access and
single-use with a 7200 second timeout. Each role has a one-container limit
and zero retries. A call ID can survive the loss of a worker container.
Keep the printed app and coordinator call IDs. If the client disconnects,
consult the existing call and custody records. Do not launch again.

Before any reservation the coordinator checks both historical ledgers,
the separate receipt, human authorization, 108 workspace files, checkpoint
inventories and original prepared inputs. It conditionally reserves the
scope in `muat-study45-stage2-v2-recovery-claims` to exclude racing
coordinators. On the study volume it writes only under `stage2_v2_recovery/`.
The worker always mounts this volume read-only at `/cache`.

Both roles mount a separate Volume v2, `muat-study45-v2-recovery-spool`,
at `/spool`. The coordinator requires an empty spool before reserving and
again before issuing `dispatch.json`, an exact copy of the recovery plan.
It saves the intent and commits the authorization before dispatch, then saves
the new call ID before waiting. Each publication uses exclusive creation,
fsync, length and SHA-256 read-back, commit, reload and verification.

The worker reloads the spool and checks the authorization, intent and frozen
launcher. Before running the shard, it exclusively creates
`worker_entry/<binding>.json` with a fresh UUID, binding, call ID and
authorization digest. It also stores the entry digest as `<uuid>.sha256`
so overlapping writes to the same marker leave distinct files. A prior
entry, a second digest or a failed persistence check stops execution.
Retain all spool records even after interruption. Never clear or reuse them.

The worker returns its UUID with the unchanged payload. The coordinator
reloads the spool and checks the sole entry, UUID, call ID and digests
before opening any of the 195 original results. It checks again before
publication. The frozen scorer must accept all 196 payloads in a temporary
export. The provenance receipt binds the attempt UUID, every actual call
ID and every payload digest to the held-out commitment.
The coordinator writes the commitment last and records the receipt SHA-256
in the Dict after durable verification. Retain this digest independently.

## Export and replay

The original v2 scope and claim bytes are required by the frozen worker and
scorer. Only `claim.json`, `scores.json` and `commitment.sha256` belong in
`heldout/`. The audit, recovery receipt and dispatch records sit beside it.
The standard-library scorer checks the v2 replay. The additional verifier
checks the recovery provenance against the separately retained receipt
digest. Use a new destination for each export.

```sh
python3.13 -m stage2_recovery.run_recovery --export /tmp/study45-confirmed --binding "$PIN"
(cd /tmp/study45-confirmed && python3.13 -S score_frozen.py)
python3.13 -m stage2_recovery.run_recovery --verify /tmp/study45-confirmed \
  --binding "$PIN" --receipt-sha256 "$RECEIPT_SHA"
```

Require `Held-out replay verified.` from both checks. Preserve every
completed or partial record, including a failed stock floor or null result.
