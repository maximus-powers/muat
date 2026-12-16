# Elastic expansion recovery

**Scoring remains on hold.** A separate review of the bound commit and a
human decision explicitly covering this recovery are required. A successful
CPU check grants no authority to score.

## What happened

Attempt 1 was a **pre-inference abort after panel construction**. In
`evaluate.py` lines 55-66, `collect` constructed 1,200 primary and 2,400
branch rows with gold indices in memory before the first call to `load`
at line 62. At `capture.py` line 29 the pinned Qwen/Qwen2.5-0.5B tokenizer
constructor ran with local files only and remote code disabled. Under
Transformers 4.57.3 and `HF_HUB_OFFLINE=1`, the Mistral regex check at
lines 2395, 2438 and 2432 requested Hub model metadata despite the local
cache. `OfflineModeIsEnabled` stopped construction before the loader
returned a tokenizer, loaded weights or executed a forward pass.

The driver transcript `exec-45ecdc34-48a8-44b9-966f-35b3c74e4dbd` shows
only the following identifier and Python exception trace from the container.

```text
Modal function ap-YpvuY5J9xSNYiLiR8lSPCf fu-QPfkYLqF5P6qg95LTQ0FfS
```

The local driver also reported an exception deserialization failure.
[The evidence record](attempt1_abort_evidence.json) preserves the exact
remote traceback, scratch and preflight calls, failed call, input ID from
Modal's call graph and read-only follow-up. The transcript, frozen execution
path and post-abort inspection together support the exposure assessment.
Zero reserved prompts, prose strings or gold indices were logged, printed,
serialized, written to /vol, viewed by any agent or human, or used for a
decision. All 36 fits, frozen files and estimands remain unchanged.

Attempt 2 stopped **before reservation**. Call `fc-01MA09QT55H1S5YMC4BMHVADRS`
rejected the stream suffix on the Modal 1.7.0 input ID before writing the
Dict, creating a recovery lock or constructing the panel. Read-only call
`fc-01MA09S1FDGAM1PJNQHM7GKY9X` confirmed zero recovery claims, recovery
locks, reserved prompts, held-out outputs and partial outputs. The evidence
record includes both attempts and the binding used for Attempt 2.

## Verification

Use Python 3.11 from this directory in a clean checkout. The offline checks
need the sibling study and the three package trees. They work without Git.
Only a maintainer preparing a new review runs `python -S freeze_recovery.py`.
Any change to a bound file requires a fresh review.

```sh
sha256sum -c SHA256SUMS_RECOVERY
python -S verify_recovery.py --approved-recovery-binding "$RECOVERY_SHA256"
ruff check .
ruff format --check .
mypy --strict .
pytest -q
```

Use Modal 1.7.0 in environment `main` for the mounted check. Supply the
original digest and an independently recorded sibling digest.

```sh
ORIGINAL_SHA256=73116c096c3fbd2a29409df7706c830694a8154003fad422fb4eba1305e79fb5
python run_recovery.py preflight \
  --approved-original-binding "$ORIGINAL_SHA256" \
  --approved-recovery-binding "$RECOVERY_SHA256"
```

The CPU app mounts the volume read-only. It checks the live task, call and
input IDs with the same validator used before reservation and reports the
IDs and runtime version. Input IDs may include a numeric `:timestamp-sequence`
suffix. The full ID is retained for claim checks and replay.

The app verifies both original claim records and rejects any existing
recovery record or partial output. It hashes
the fitted checkpoints and checks all ten offline configs, tokenizers and
shard inventories. The reference IDs in [tokenizers.json](tokenizers.json)
come from read-only CPU call `fc-01MA07ZY57ZVBCBZF3QRK18EFX` using the same
pinned snapshots and frozen suffix rule. Each digest covers JSON-encoded
token lists for 1,000 synthetic three-digit suffixes. Restoring TinyLlama's
logical name keeps the first token at 29871 instead of 259.

## After separate approval only

The `score` action requires both digest arguments and
`--human-authorization human:recovery:<reference>` identifying the human
decision. The reference is public audit metadata. Never put credentials
there. Operators must verify its scope before dispatch. The runner checks
the syntax and records the reference verbatim.

A single L40S input with zero retries reserves a new Dict entry and creates
an exclusive recovery lock. Any reservation or uncertain commit spends the
attempt. Stop on failure. Never clear, replace or retry either claim. The
original task stays `ta-01MA073PANJN3BNQQ7RM8YG8NR`. After commit and
reload, the guard checks both pairs against live task, call and input IDs
on each protected render. The loader and guard are restored on exit.

A fresh CPU reader verifies the committed bytes and replays the original
scorer. The `read-only` action accepts the same three arguments for export
to a clean tree if transfer was interrupted. The study receives only its
four frozen outputs. The sibling receives `results/heldout_recovery_receipt.json`.
Verify both with `python -S verify_recovery.py` and the same three arguments,
then run `python -S score_frozen.py replay --verify` in the original study.
