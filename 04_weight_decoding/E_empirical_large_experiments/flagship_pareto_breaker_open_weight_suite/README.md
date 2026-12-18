# Study 47. Open-weight capability and retention

Can a compiled edit improve a Qwen2.5-Instruct receiver while preserving
natural stopping, repetition and prose likelihood? Stage 1 records 19
development arms. The registered comparison has eight primary candidates,
two router ablations, three unmodified receivers and four external controls.
No confirmation result enters model selection.

Read the [protocol](PROTOCOL.md), [development results](RESULTS.md) and
[checkpoint comparison](comparison.md). The [scoreboard](scoreboard.json)
keeps exact per-panel counts. The [compressed evidence](development.json.gz)
contains original receipt text keyed by relative path, checkpoint
inventories, traces, structural audits and matched token recaptures.
The two volume checksum lists bind the source files. All weights stay
outside Git.

## Reproduce the analysis

Run from this directory with Python 3.12. The scorer uses only the
standard library and works in a plain directory without Git or network
access. It checks frozen files and replays development metrics first.

```sh
sha256sum -c SHA256SUMS
env -u PYTHONPATH python3 -S score_frozen.py --verify
```

The sealed state prints one line. After confirmation, add only
`heldout.json.gz` and `heldout.sha256` from the committed recovery
volume. The same command emits JSON with paired results, vetoes, floors
and family-wise decisions. A missing half, mismatched digest or malformed
record fails verification. For tests, the only accepted simulation is
the exact deterministic fixture labeled synthetic. It cannot satisfy a
production claim. An external reader should compare the freeze hashes
to the reviewed Git commit before running the scorer.

For the study tests install Modal 1.7.0, pytest, mypy, Ruff 0.14.9 and
the Hugging Face Hub client. The tests run without a live Modal session.

```sh
pytest -q
mypy --strict .
ruff check .
ruff format --check .
```

## Confirmation status

All 119 evaluation jobs finished. The scorer stopped before commitment
when it checked a continuation at the token limit. The original claim is
spent. Leave the production volume at `1/1/1/1/0` and never relaunch
`confirmation.py`. No held-out result is reported here.

The [recovery protocol](stage2_recovery/PROTOCOL.md) describes the
independent review and the single authorized CPU replay. It reuses the
original records without generating any new answers. The recovery review,
claim and commitment are separate from the original evaluation. Only the
two export files may be added to this directory. Preserve the historical
manifests, the [recovery binding](stage2_recovery/recovery_binding.json)
and `SHA256SUMS` unchanged after export.
