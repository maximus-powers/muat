# Can an untrained printer produce a usable language model?

**Development controls only. Stage 1 is incomplete and Stage 2 is closed.**
Twenty prints contain 504 million to 1.51 billion parameters with no base
checkpoint. The generator has random parameters. The measurements describe
that initial state. They cannot establish a scaling law for a fitted printer.

The 16-layer blank dense model had perplexity 199733.14 on 13854 prose
tokens. The corresponding circuit model had perplexity 199762.41. Neither
stopped naturally on any of 128 prompts. Both answered 4 of 12 BBH items
and met 2 of 12 IFEval instructions at prompt level. Each scored zero on
the other six open tasks. These counts illustrate why the random baseline
needs to be measured even on forced-choice tasks.

Across the 20 prints, 0 of 2560 generations ended naturally and 0 of
640 induction trials recovered the next token. The four target contrasts
changed checkpoint bytes but produced no specialization flip. Every one
scored 0/12 on HumanEval+, MBPP+, MATH-500 and GSM8K and 0/14 on Minerva.
The recurrent controls had mean absolute next-token entropy errors of
6.041 and 3.783 nats for the 1.4B and 2.8B targets.

[Results](RESULTS.md) lists item counts, perplexity, EOS, repetition,
induction recall, two recurrent fingerprint comparisons and lexical
coverage. [Protocol](PROTOCOL.md) describes which measurements are
comparable and how each control was generated. Raw item scores, token
witnesses, input hashes, installed file checks, print receipts and log
identities are in [development.json.gz](development.json.gz).

## Why certification remains open

The atlas contains 160000 records, of which 115060 belong to fit. The
number of admissible lineages is an upper bound before requiring matched
tensor layouts. GSM8K has no screen. MBPP has one eligible lineage, BBH
four and MATH-500 eight. None meets the required ten. The catalogue also
lacks a complete inventory of configuration tuples. No tensor-similarity
peak, anti-copy certificate, lineage attribution or trained comparison
is reported. Checkpoint hashes establish file identity only.

The exported bfloat16 tensor names, shapes, offsets, storage lengths and
parameter totals were checked independently of the model constructors.
All 15589 recorded lm_eval files, 284 LightEval files and 52 EvalPlus
files with installation hashes matched their respective records in the
pinned images. The checks also cover unrecorded Python and YAML files.
This is an installation integrity check. It assumes the image and its
distribution records are trusted.

## Verify a copy of this directory

Run with Python 3.11 or newer. The replay uses the standard library,
reads no Git history and requires no network access.

```sh
python3 -S score_frozen.py --verify
python3 -S report.py | diff -u RESULTS.md -
pytest -q
mypy --strict .
ruff check .
ruff format --check .
```

Replay verifies the study file inventory, the locked package manifest,
the alignment of open IDs, engine and checkpoint bindings, stopping
conditions, four-gram counts, perplexities and score totals. It does
not execute the benchmark suites again. The checkout test separately
hashes the 115 source files when they are present.

## Development execution

Use an isolated Modal workspace with the pinned images in
[dispatch.py](dispatch.py). Keep model artifacts on Modal. [volume.sha256](volume.sha256) identifies the 857-entry volume inventory.
The output volume `muat-study51-from-scratch-truth-test-vol` contains the models,
print receipts, native harness artifacts, logs, evidence and its own
`SHA256SUMS`. Use a new output volume for a new run. The collector rejects
ambiguous successful runs for one model and task.

1. Mount the atlas volume `muat-study46-omnimodal-160k-atlas-vol`
   subdirectory `/bundle` read-only at `/atlas` and the development volume
   at `/out`. Mount only the open selection subdirectory
   `/prestage_v1/offline/selection` of `muat-study47-clean-flagship-vol`
   read-only at `/open`. Run `prepare.py` to fetch pinned public inputs and
   copy open files. In a separate sandbox mount the same source volume's
   `/prestage_v1/weights/3B` read-only at `/token` and call
   `prepare.tokenizer()`. Only the four tokenizer files are copied.
2. Run `atlas.py` and `conditioning.py` with the three package source
   roots on `PYTHONPATH`. Run `installation.py PACKAGE` in the corresponding
   evaluator image for each of `lm_eval`, `lighteval` and `evalplus`.
   Use the interpreter at `/opt/upstream/bin/python`.
3. The launcher accepts a Modal sandbox ID for a checkout under
   `/workspace/repo`, followed by up to 24 different `task:model`
   arguments. Dispatch `print:dense-16` and the rest of the print roster
   before dispatching any measurements. Task names are `retention`,
   `induction` or the upstream keys in [metrics.py](metrics.py).
   Run `lexical.py` on CPU after the dense 16-layer export.
4. After all jobs finish, run `collect.py` on the development volume to
   rehash the native outputs. Copy only the three records under
   `evidence/` here. Generate `RESULTS.md` with `report.py` and compute
   the study inventory with `score_frozen.sums` before independent replay.

The initial 16 print requests ran sequentially. Across all batches the
workspace capped concurrency at ten GPUs. The recorded maximum counts
overlapping successful processes, including export and loading time.
