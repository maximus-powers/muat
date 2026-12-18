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
`heldout.json.gz` and `heldout.sha256` from the committed production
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

## Single-use confirmation

Only an independent reviewer may provide the audit decision. Use the
exact reviewed checkout with the three workspace packages installed.
The coordinator needs Modal credentials and the scoped Hub secret.
The review file must be the JSON object described in the
[protocol](PROTOCOL.md). With that decision and the standing human token
available, the authorized operator can launch once.

```sh
python confirmation.py --token "$STUDY47_AUTHORIZATION"
```

The detached call ID identifies the invocation. Read its result and the
commitment before copying the two exports. Never resubmit to recover a
partial execution. Failed jobs retain their custody records. A separately
reviewed recovery decision is required if a claim has been consumed.
