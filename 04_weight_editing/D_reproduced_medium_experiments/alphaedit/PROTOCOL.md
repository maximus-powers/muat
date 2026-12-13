# Sequential AlphaEdit on MultiCounterFact

The [study report](muat/README.md) gives the measurements, input hashes and
run history. The [upstream README](README.md) documents the original solver.
[Source provenance](UPSTREAM_ORIGIN.md) identifies the unmodified files.

## Design

Use the [GPT-2 XL settings](hparams/AlphaEdit/gpt2-xl.json) for MLP output
projections in layers 13–17. Keep the upstream solver, case order, batch size,
context templates and batch seeds fixed across the compared arms. Each arm
starts from the same clean model and carries edited weights and accumulated
keys forward.

Reserve the first 1,000 valid MultiCounterFact rows in dataset order for
confirmation. Their case IDs span 0–1054 with gaps. From the remaining rows,
take the first 400 whose normalized subjects are absent from the reserved
prefix (IDs 1055–1474). Reject duplicate IDs and any subject overlap across
splits. Development uses only split metadata from confirmation. Fit and score
each trial on four successive batches of 100 development cases. Freeze both
selected settings before evaluating ten confirmation batches of 100 cases.

## Wikipedia samples

Use the pinned English Wikipedia stream and model revisions in the report.
Deduplicate articles by stripped text. Reserve separate 256-document slices
for confirmation and development perplexity. Each contributes the first
128 tokens of each eligible document. Keep these samples separate from the
windows used to estimate activation moments.

Build an ordered bank of 1,536 packed windows of 128 tokens, screening out
development targets. Insert a behavioral prompt every sixteenth window.
Estimate clean input second moments in FP32 on the next 100,000 eligible
articles using upstream tokenization and length collation. Preserve the
original bank and extend it with unique windows from beyond those articles
to reach 8,192 candidates. On a cold extension, replay the stream and verify
the original banks before continuing.

At each batch, exclude windows containing either original or replacement
targets from the edit prefix through that batch. Match whole words and
phrases. Take the first 1,024 survivors in order and stop if too few remain.
Record the selected tensor digest for every batch. Generate context templates
once at clean weights and reset random seeds for each batch.

## Projectors and selection

Here covariance denotes the uncentered second moment of a projection's
inputs. For hard projection, retain directions with singular value below
0.02. The mixing weight β multiplies the large-corpus clean moment, with
the remaining weight on the selected windows.

- **AlphaEdit** keeps the original large-corpus projector fixed.
- **AlphaEdit-StaticAnchor** measures each batch's selected windows at
  clean weights $W_0$, restores the edited weights and solves. Cache the
  projectors by bank digest and β.
- **AlphaEdit-CascadeCov** measures the same windows immediately before
  each layer solve, incorporating earlier weight writes. Give StaticAnchor
  the selected CascadeCov β so that only the measurement weights differ.

Try β in {0.0, 0.25} for CascadeCov. For AlphaEdit-SpectralCascade, fix
β at 0.25 and weight singular directions by $1/(1+(s/γ)^p)$ for γ in
{0.01, 0.02} and powers in {1, 2}. Maximize final development
`S − max(0, anchor_ppl_ratio − 1.05)` within each family, breaking ties
in grid order. The [selection code](muat/data_splits.py) defines the grid.

The project compute cap limited confirmation to the three arms above.
The wider configuration includes Origin (clean weights), MEMIT_seq
(accumulated keys), NSE (precomputed clean targets), AlphaEdit-InterBatchCov
(one refresh before each later batch), AlphaEdit-SpectralCascade and
AlphaEdit-RandomNullControl (random subspaces matched to CascadeCov ranks).
None of these six received confirmation scores.

## Measurements

Score every accumulated case after batches 1, 2, 5 and 10. The primary
score S is the harmonic mean of rewrite, paraphrase and neighborhood
preference rates under mean token negative log likelihood. Neighborhood
prompts favor the original target. Report exact greedy completion accuracy
separately. Early retention covers the first 200 rewrites, or the available
100 at the first checkpoint. For generation, take the midpoint of each
equal-width stratum in edit order, up to 200 cases. Measure fluency by
n-gram entropy and consistency by TF-IDF similarity to reference snippets.

Compare post-edit moments with clean moments on the same windows to measure
paired drift. Also report drift from the large-corpus moments, relative
weight change and leakage for the original, freshly thresholded and
last-used projectors. See [metrics](muat/metrics.py) and
[diagnostics](muat/nullspace.py) for the estimators.

## Running and resuming

Run from this directory. Preflight uses CPU. GPU commands require approval.
Use the run ID printed by the development command for confirmation. Timing
uses a separate run and stops after a single development batch per arm.

```sh
modal run modal_app.py --mode preflight
modal run modal_app.py --mode dev-timing --confirm-gpu-approved
modal run modal_app.py --mode hillclimb --stop-before-test --confirm-gpu-approved
modal run modal_app.py --mode hillclimb --resume-run RUN_ID --confirm-gpu-approved \
  --arms AlphaEdit,AlphaEdit-StaticAnchor,AlphaEdit-CascadeCov
```

The current entry point uses one L40S with a 7,200 s execution limit,
a 300 s startup limit and an internal 6,900 s budget. A cold cache or
long trajectory may require multiple invocations. If a run pauses, repeat
its command with `--resume-run` and its ID. Keep `--stop-before-test`
until the development receipt says `frozen`. Supply the explicit arm list
during confirmation because omitting it selects the full roster.

Use one writer per run on the `muat-alphaedit-cache` volume. Shared caches
live under `/vol/cache`. Each completed batch saves weights, accumulated
keys, settings, seed, ranks, bank digests and scores under
`/vol/RUN_ID/state/`. The runner atomically replaces the state file and
the JSON and Markdown summaries, then commits the volume. Before starting
another batch, it checks the remaining budget and can return `paused`.
A timeout can lose unsaved work. Resume with the same data, tree and
experiment settings. Completed arms are reused and each unfinished arm
continues from its last saved batch.

## Yoneda.edit extension to 3,000 edits

Keep the original development and first 1,000 confirmation rows unchanged.
Continue in dataset order after the last development row. Skip IDs in
either original split and normalized subjects in development. Validate all
IDs and cross-split subjects again. Score at batches 1, 2, 5, 10, 15, 20,
25 and 30. The archived 1,000-edit findings do not cover this extension.

Prepare 16,384 candidate windows on CPU. This requires a v5 cache hit and
checks the development digest, original 8,192-window prefix, Batch 10
selection and at least 2,048 survivors through Batch 30. Each edit batch
still uses the first 1,024 eligible windows. CPU preparation never loads
model weights. The GPU run checks all saved causal selections before
restoring an arm. Use the following commands after compute approval.

```sh
modal run modal_app.py --mode extend-anchor-pool
arms=Origin,AlphaEdit,AlphaEdit-StaticAnchor,AlphaEdit-CascadeCov
arms=$arms,AlphaEdit-SpectralCascade,Yoneda-AdaptiveCascade
modal run modal_app.py --mode hillclimb --num-batches 30 --arms "$arms" \
  --fork-from-run d4353680f80f49bb9ba00b7bcea0cbd5 --skip-dev --confirm-gpu-approved
modal run modal_app.py --mode hillclimb --num-batches 30 --arms "$arms" \
  --resume-run NEW_RUN_ID --confirm-gpu-approved
```

Fork once. The new run copies the frozen settings, development history,
completed trajectories, test tensor states and paired clean moments. Use
its new ID for all later invocations. A fresh run can omit both fork and
skip flags. A fork reuses completed selection and calibrates only a missing
adaptive threshold when the adaptive arm is selected.

### Adaptive rule

Measure the fixed 64 prompts before and after each of four 100-edit
development batches of static AlphaEdit. Each probe has four complete
continuations. Sum causal token losses and divide by continuation bytes.
Center the final prompt-token hidden vectors across prompts, take their
Gram and normalize by its Frobenius norm. Drift is the Frobenius distance
between normalized Grams plus half the RMS change in byte-normalized
losses. Freeze the threshold at 1.5 times mean single-batch development
drift. Reject target overlap in probes and continuations. Confirmation
targets never determine a threshold or a probe choice.

Batch 1 uses the original clean projector. Before each later batch, compare
the observation with the pre-batch state at the most recent build. Strict
exceedance triggers layer-by-layer refresh with the frozen spectral settings
(β 0.25, γ 0.01, power 2 in the archived grid). Otherwise reuse the exact
saved matrices. Save the build observation, projectors, count and drift.
Report probe time separately from covariance and SVD time.

### Inverse diagnostic and exports

For AlphaEdit variants, take the first 64 coordinates of the first edited
layer's final key pass. Start with the clean principal block plus identity
and any inherited accumulated key Gram. Track the inverse in float64.
Compare with a direct solve against identity after each update. Also
compare against the actual float32 cache to separate accumulation error.
The diagnostic leaves the published edit solve unchanged.

Each run with supported trajectories exports `yoneda_edit_summary.json`
beside the full receipt. Leakage averages the last-used projector leakage
across layers, using the clean projector for Origin. Historical batches
without monitoring retain their scores and have no inferred parity or
refresh costs. Only complete timing prefixes enter cumulative cost curves.
