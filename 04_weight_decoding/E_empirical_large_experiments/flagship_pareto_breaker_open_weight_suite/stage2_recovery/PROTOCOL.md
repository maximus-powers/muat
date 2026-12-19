# Study 47. CPU recovery from completed evaluation records

## Evidence and scope

At revision `be867e089340781da84dd548a6ff422ff4a46bfe`, app
`ap-GF52e7XrajSGuGXCcF33gd` and call `fc-01MA5F11KB8PG4FFVV067QS7ZP`
completed 119 jobs. The scorer stopped after outputs and before
commitment. Never resubmit the evaluation. See the
[retention amendment](../PROTOCOL.md#post-claim-amendment-for-the-completed-evaluation)
for the exact 512-token case. Recovery changes witness validation only.

Keep `muat-study47-stage2-prod-vol` read-only at `1/1/1/1/0`. The
[recovery binding](recovery_binding.json) lists the four original file
digests, the 119 path and digest pairs from `outputs.json`, the historical
review and both volume inventories. Require no `commitment.json`.
Before the recovery claim, check the worker files only by hashing raw
bytes. Never parse, summarize or print their contents during review.

The original decision on `muat-study47-independent-audit:/referee.json`
has SHA-256
`491164a7c22cb8be6340b773cdf05cdd8e5a74776a8b9bbf0711ec066d36e9cc`.
The scorer reconstructs the old checksum list from the unmodified
development manifest and scorer binding. Its SHA-256 must be
`52f7d446f493ac8878937059eba03f22c5427b94b36d6f1092301c166606d0f1`.
The new binding covers all study sources and data except itself, the
outer checksum list and the additive export pair. The outer list includes
the binding. The separate decision covers both final digests.

## Independent review

Use the reviewed checkout, Python 3.12 and Modal 1.7.0. Run from the
parent study directory. Compare the diff with the historical revision,
check the worker source and inventories on read-only mounts, and verify
the original file hashes before approving the amendment.

```sh
sha256sum -c SHA256SUMS
python3 -S score_frozen.py --verify
pytest -q
mypy --strict .
ruff check .
ruff format --check .
```

The following offline calculation writes nothing. Compare the printed
digests to the reviewed files and independently checked custody records.
The package digest covers 111 Python sources across the three distributions.

```sh
python3 -S - <<'PY'
import development
import score_frozen as score
from metrics import sha
from stage2_recovery import records

development.packages(score.ROOT, score.ROOT.parents[2])
_, pin = score.inspect(score.ROOT)
print("workspace", pin["workspace_sha256"])
print("binding", pin["recovery_binding_sha256"])
print("checksums", pin["checksums"])
print("decision", sha(records.review(pin)))
PY
```

Only the independent reviewer may provision
`muat-study47-independent-audit-recovery:/recovery_audit.json` after
approval. It must be the sole file. Use compact JSON with sorted keys
and one final newline, exactly the bytes from `records.review(pin)`.
The four fields are `scope` equal to
`flagship_pareto_breaker_open_weight_suite_stage2_recovery`,
`status` equal to `independent-pass`, `synthetic` equal to false and
`binding` equal to the entire verified pin. That pin contains the binding
document plus `recovery_binding_sha256` and `checksums`. Verify the
uploaded bytes against the independently calculated decision digest.
The runner has no command to provide a decision.

## Authorized execution

Only after approval, set `PIN` to the reviewed recovery binding SHA-256.
Supply the human token at the hidden prompt. Its directive is
`88988207-ed6b-428e-923a-8d3985c20ef1` and its form is
`human:<directive>:<recovery scope>`. The original authorization cannot
start recovery.

```sh
python3 -m stage2_recovery.run_recovery --recover --binding "$PIN"
```

The coordinator mounts both audit volumes, production,
`muat-study47-clean-flagship-vol` and `muat-study47-stage1-muat-vol`
read-only. Only `muat-study47-stage2-recovery-vol` is writable. Both
functions run on CPU with zero retries. No model, dataset download or
GPU allocation is required. Preserve the printed app and call IDs.

1. Require an empty recovery volume, matching study and package files,
   both decisions, the original evaluator and the entire production
   inventory. Reserve the recovery scope once by conditional insertion
   in `muat-study47-stage2-recovery-once`.
2. Create `claim.json`, `reservation.json` and `run.json` exclusively,
   committing, reloading and checking each transition. Only then parse
   the original workers through `confirmation.assemble` and replay the
   unchanged comparisons and retention rules.
3. Write `outputs.json` and the export pair. A separate CPU function
   reads the committed bytes through a read-only mount and replays the
   chain and scores before the coordinator writes `commitment.json`.
   Require `1/1/1/1/1` and retain the commitment digest in the registry.
   Any interruption consumes the reservation. Keep all partial files
   and inspect the existing call. Never retry or remove a reservation.

## Export and replay

Use the same reviewed directory without an existing export pair. The
exporter checks the independent decision, registry, five custody files,
compressed bytes and scoring replay before adding the two files.

```sh
python3 -m stage2_recovery.run_recovery --export --binding "$PIN"
sha256sum -c SHA256SUMS
sha256sum -c heldout.sha256
python3 -S score_frozen.py --verify
```

No tracked file changes. Compare the compressed digest to the independent
commitment before interpreting results. The export preserves the original
binding, execution, referee, inputs and worker records. Its recovery
section carries the second decision, execution, authorization digest and
required export state. Offline replay reconstructs the original custody
bytes and all worker digests, then computes the comparisons from the
records. The separate commitment authenticates the final compressed file.
Neither the file nor its local checksum alone proves publication.
