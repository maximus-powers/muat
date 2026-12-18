# Architecture shootout with dense and routed edits

[Protocol](PROTOCOL.md) | [Analysis plan](ANALYSIS_PLAN.md) | [Results](RESULTS.md)

This study measures protected edit capacity on three public model families
and compares 14 output choices at each of two receiver sizes. It separates
an exploratory open comparison from a sealed confirmation panel.

## Reproduction

The study imports only workspace packages and external dependencies. The three frontier gap records and public canary definitions come from an earlier pinned pilot.
Use the workspace packages at the source lock verified by `freeze.py`.
The study volume is `muat-study45-flagship-shootout-vol`. Its `stage1`
directory contains download inventories, fit banks, captures, models and
native evaluation artifacts. The repository contains no model weights.

To reproduce from scratch, use an empty volume with the same layout.
Stage the three package source trees under `/cache/lib` and this directory
under `/cache/stage1`. Run the scripts from the latter directory with
`PYTHONPATH=/cache/lib`. The Modal image specifications in `modal_runs.py`
separate incompatible upstream dependencies. Use a CPU sandbox for data
preparation and detached functions for accelerator jobs.

1. Download each non-frontier model in `models.json` with `weights.py KEY`.
   Prepare the canaries and screening texts with `banks.py` and
   `instances.py`. Run `semantic.py` on L4, then `screen.py`,
   `partition.py`, `upstream_ids.py`, `code_inputs.py` and `preparation.py` on CPU.
   Keep both panels in `split.json` fixed. The partition script checks the
   sealed prose and records the maxima in `screen.json` without redrawing
   questions.
2. Run `donors.py KEY` for every new candidate, then `capture.py` to
   verify the full roster. Run `capture.py KEY` for the six specialists
   and both receivers. Run `headroom.py KEY CAP` for 3B, llama and mistral
   with both caps. Keep the initial and follow-up measurements.
3. Execute `dense.py SIZE TRACK`, `circuits.py SIZE COUNT WIDTH` and
   `merge.py SIZE METHOD` for the configurations in the protocol.
   Use L40S for all 7B work, CLI merges and serving. The 3B dense and
   circuit builders also fit on L4. Never overwrite an inventory.
4. Run `python modal_runs.py GROUP ARM ...` with the mounted volume
   from a Modal client. The open groups are likelihood, generate, math,
   livecodebench, batch and retention. Validate the stock arms before
   interpreting any differences. Execute generated code only on
   disconnected, single-use workers with read-only input.
5. After a volume reload run `collect.py` inside the study directory
   in the CPU sandbox. Run `report.py`, `pytest -q`, `mypy --strict .` and both Ruff versions there.
   `freeze.py` checks the source lock and rejects incomplete evidence.
   Verify the portable export with `python -S score_frozen.py`.

## Confirmation

The first confirmation attempt stopped when LightEval tried to download
`tinyBenchmarks.pkl` during task discovery. The workers had no network
access. The attempt produced zero commitments. No held-out scores
were inspected during the repair. The original reservation and files
remain in place. The second freeze uses a separate scope, ledger and
output directory.
Models, splits, prompts, token limits and metrics are unchanged.

Use Python 3.13 with the locked workspace packages and Modal 1.7.0.
Run from this study directory. Rebuilding inputs uses datasets 4.8.5,
xxhash 3.5.0, pyarrow 26.0.1 and pandas 3.1.2. The full collision test
uses the three mounted tokenizers and six frozen banks under
`/cache/stage1` plus the pinned public question files and MiniLM
revision in `semantic.py`. The original open evaluation evidence stays fixed.

Before signing a freeze, run `python confirmation.py --check-registration`.
It creates the actual function definitions with two empty ephemeral volumes
and submits no inputs. The CPU coordinator is nonpreemptible. All L40S
workers are preemptible. Both roles use zero retries.

Before freezing, run `python smoke_workers.py` from the checkout with
the dependencies above. It tests generation or likelihood and native
grading on disconnected L4 workers. It uses a pinned Qwen2.5-0.5B-Instruct
model, synthetic language and retention examples and a single verified
open code item per call. Only the disposable input volume is mounted.
The [offline checks](offline_smoke.json) cover all 13 confirmation
routes, both additional MBPP cases and the standalone code image.
No study checkpoint or sealed item is scored. LiveCodeBench rewrites
the command line during grading. Both LiveCodeBench cases were rerun
after the smoke check began saving the case name before grading.

The following CPU checks do not reserve a token or score a checkpoint.

```sh
python worker_checks.py
python confirmation.py --preflight
python confirmation.py --smoke-ephemeral
```

The first checks the native executables, disconnected dataset loading
and the 64 canonical hard code references in both serving images. The
second checks the original reservation, requires empty active custody
and rebuilds the signed input set read-only. It compares the checkout
with `/cache/stage1/frozen_v2`. Keep `/cache/stage1/frozen` intact.
The last exercises preparation failure, interruption and recovery on
an ephemeral volume.

Only after the [independent review](PROTOCOL.md#single-use-custody),
set `TOKEN` to the authorized scope and `REFEREE_VOLUME` to the existing
audit volume containing `audit.json`. The following command starts the
single production confirmation and incurs GPU cost.

```sh
python confirmation.py --register-and-confirm --token "$TOKEN" --referee-volume "$REFEREE_VOLUME"
```

Use the same command and binding for recovery. Never retry an unresolved
intent. After completion, copy to a new directory and verify offline.

```sh
python confirmation.py --export /tmp/confirmation
(cd /tmp/confirmation && python -S score_frozen.py)
```
