# Where should an expert circuit run?

This experiment asks whether scarce expert parameters help most at
high-superposition depths, whether a layer should adapt to earlier
routing decisions, and whether a router can spare general dialogue
while engaging specialists on reasoning tokens.

[Protocol](PROTOCOL.md) defines the factorial and the custody boundary.
[Open results](RESULTS.md) contains all completely graded rows and the
stock sanity check. **Stage 2 is sealed.** The initial 1.5B IFEval
reference missed its floor. All comparisons remain exploratory.

## Verify a downloaded directory

Run in this directory with Python 3.11 or later. Neither command needs
Git history, installed project packages, a network connection or a GPU.

```sh
sha256sum -c SHA256SUMS
python -S score_frozen.py
```

Compare both SHA-256 digests in the results with the independently
reviewed copy. The replay verifies the bound source files, donor gates,
input identities, masks, checkpoint inventories, code task outcomes,
active work and counts. A partial comparison is marked incomplete and
has no dispatchable held-out workers. A valid development freeze requires
all 218 rows. The offline check cannot reread the remote weights or
recreate text generations. It cannot authenticate a self-consistent
replacement of the entire directory without an external digest.

## Reproduce the development run

Set `MUAT_CIRCUIT_VOLUME` to a separate empty Modal volume for replication.
The original volume holds private caches, outputs and checkpoints under
their SHA-256 inventories. Preserve it when running a replication. Keep generated code execution in
isolated, network-disabled containers with no mounts or credentials.

1. Install the workspace distributions, including weight-decoding
   1.0.0rc4. The 108 Python sources under the three package source
   directories must match the digest in [collect.py](collect.py).
   The pinned development runtime and detached jobs are in
   [stage1.py](stage1.py). Use CPU PyTorch 2.8.0 with Transformers
   4.57.6 for construction, plus scikit-learn and PyArrow for screening.
2. Mount the empty cache at `/cache`. Run `assets.py`, `pools.py` and
   `screen.py` before any model comparison. Keep the resulting bank hashes.
   Run `mink.py DONOR` once per donor in [assets.py](assets.py) on L4.
   Copy the resulting JSON records into `evidence/` and check the gates.
3. Run `capture.py NAME` for each receiver and eligible specialist on L4.
   Save inventories of model, capture and benchmark files. Run
   `circuits.py INDEX` once per zero-based index from 0 through 71 on CPU.
   Each build writes a native checkpoint under `matrix/` and rejects a
   pre-existing destination. The original run re-exported the first 38
   builds after a package update. For those indices in the sorted initial
   inventory run `verify_export.py INDEX` from 0 through 37. It compares
   complete file inventories including the rotary and stop settings.
   Run `inspect_weights.py NAME...` for one receiver at a time. This
   reads every tensor, checks the stock and shared projections, verifies
   the zero sinks and counts the bytes and nonzero experts per layer.
4. Bundle the study Python sources and split JSON files as `native.tar`
   and the grading inputs (plus.py, pools.py, assets.py) as `grade.tar`.
   Use `verified-source.tar` containing the package trees with their
   repository-relative paths and place wheels in `verified-wheels/`.
   Select the replication volume in the launcher. Run
   `python stage1.py open 1.5B 3B`, followed by the two stock grades
   using `python stage1.py grade 1.5B 3B`. Run `validation.py` once to
   draw the diagnostic and then with each scale as its argument to score it.
5. Pass checkpoint names from [the inventory](evidence/checkpoints.json)
   to `stage1.py open`. Pass each completed name with the suffix
   `-sink`, `-fixed` or `-random` to `stage1.py grade`. Generation uses
   vLLM 0.13.0 in bfloat16 on L40S or L4. The harness calls upstream
   LightEval 0.13.0 task and metric functions and lm-eval 0.4.13 request
   and result functions. A shared generation loop supplies the selected
   items. EvalPlus 0.3.1 runs its upstream evaluation CLI. Only exact task
   outcomes enter the table. Greedy decoding may vary with GPU and batch.
   Keep the original diagnostic fixed. After completing the open runs,
   run `python reservation.py` once on the initial draw from step 2.
   Run `python reservation.py --verify` to check the resulting panels
   against all exposures without redrawing them.
6. From this directory in the workspace, run `python collect.py` and
   `python report.py`. Recompute the checksum file after verification.
   For tests run `python -m pytest -q`, `mypy --strict .` and `ruff check .`.
   With Modal 1.7.0, run `python3.12 stage2.py smoke` for a synthetic
   FUSE replay and pre-dispatch failure test. Run
   `python3.12 stage2.py preflight` to register the real coordinator,
   judge and evaluator on temporary volumes without invoking them.

Source revisions, license files where distributed by the model authors,
data digests and selected public IDs are recorded in [assets.py](assets.py),
[evidence](evidence/) and [the screening report](screen.json).
Weights, generated code, raw completions and future evaluation inputs stay
off Git. The original models and benchmark releases retain their own terms.

## Confirmation after independent approval

Use Python 3.12 on the driver and workers. The development runtime
retains its original Python 3.11 default. The command below starts
paid evaluation and consumes the single-use authorization. Run it only
after the independent registry contains a passing `referee.json` bound
to the two current digests. Provide the standing token through
`MUAT_CIRCUIT_TOKEN`. Set `SPOOL` and `AUDIT` to distinct existing
Modal volume names for worker outputs and the read-only registry.
Use one persistent `EXECUTION` identifier for the approved run.

```sh
python3.12 stage2.py launch --cache "$MUAT_CIRCUIT_VOLUME" \
  --spool "$SPOOL" --audit "$AUDIT" --execution "$EXECUTION"
```

Set `MUAT_CIRCUIT_VOLUME` to the approved cache. Preserve the app
and call IDs. Reattach to the original call if disconnected. Do not
retry an unresolved dispatch.
