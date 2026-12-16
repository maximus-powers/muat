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
splits. In the initial 1,000-edit study, development inspects only confirmation case IDs and normalized subjects; the 3,000-edit extension additionally inspects confirmation target strings strictly for Rosetta prompt decontamination screening (opening zero confirmation edits, forward passes or scores). Fit and score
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
Dataset indices and case IDs have distinct gaps. Continue at the larger of
zero-based index 1475 and the cursor after the last development row. Require
case IDs above 1474, exclude the original IDs and skip development subjects.
Validate cross-split disjointness again. Score only at batches 1, 2, 5, 10,
15, 20, 25 and 30. The historical findings cover the first ten batches.

### Preparation and admission

The CPU worker requires a v5 statistics cache hit. It certifies the original
8,192-window prefix, Batch 10 selection, and at least 2,048 survivors from
16,384 candidates at every batch. It records the ordered panel, test ID and
30-selection digests. These use SHA-256 of compact JSON arrays in order.
Each batch takes the first 1,024 eligible windows.

The development gate uses one L40S for up to 660 seconds, with 300 seconds
of startup overhead. The reservation is $0.733867 per invocation. It reads
confirmation metadata for contamination screening, discards the records,
and opens zero confirmation scores. It checks four development key updates
and reloads the final checkpoint. A passing run writes `micro_gate.json`.
A pause needs a new reservation. Each invocation has one caller-assigned
run ID and an absolute deadline that survives worker restarts. A missing
shared billing registry blocks launch.

After approval, replace the placeholder IDs with the IDs printed by each
preceding invocation. Resume a paused invocation with `--resume-run` in
place of the fork option. Retain the arm list and batch count.

```sh
modal run modal_app.py --mode extend-anchor-pool
modal run modal_app.py --mode micro-gate --confirm-gpu-approved

# Stage 1: fork the 10-batch triad and advance Origin, SpectralCascade, AdaptiveCascade to Batch 10
stage1_arms=Origin,AlphaEdit-SpectralCascade,Yoneda-AdaptiveCascade
modal run modal_app.py --mode hillclimb --num-batches 10 --arms "$stage1_arms" \
  --fork-from-run d4353680f80f49bb9ba00b7bcea0cbd5 --calibration-run GATE_ID \
  --skip-dev --confirm-gpu-approved
# If Stage 1 pauses at the worker budget check, resume the same TEN_BATCH_ID:
modal run modal_app.py --mode hillclimb --num-batches 10 --arms "$stage1_arms" \
  --resume-run TEN_BATCH_ID --calibration-run GATE_ID \
  --skip-dev --confirm-gpu-approved

# Stage 2: four independent sequential 30-batch forks from TEN_BATCH_ID (omit --calibration-run)
for group in "Origin,AlphaEdit" "Yoneda-AdaptiveCascade" \
  "AlphaEdit-CascadeCov" "AlphaEdit-SpectralCascade"; do
  modal run modal_app.py --mode hillclimb --num-batches 30 --arms "$group" \
    --fork-from-run TEN_BATCH_ID --skip-dev --confirm-gpu-approved
done
```

Join the completed viewer summary (`yoneda_edit_summary.json`) via
`muat.summary.space_summary` after verifying identical `tree`, `dev_hash`,
`trunk_sha256`, `test_ids_sha256`, `pool_sha256` and 30-batch `anchor_digests`,
taking only each 30-batch fork's advanced trajectories (`Origin` and `AlphaEdit`;
`Yoneda-AdaptiveCascade`; `AlphaEdit-CascadeCov`; `AlphaEdit-SpectralCascade`)
and retaining Stage 1's `AlphaEdit-StaticAnchor` trajectory through Batch 10.

The longer run requires a ten-batch source with ten anchor digests and
finite preference, harmonic accuracy, retention and perplexity at all four
checkpoints for each selected edited arm. Instrumented arms require ten
ordered sketch errors below 1e-6. If present, the adaptive arm must both
refresh and reuse across batches 2–10. The mandatory clean first batch
cannot satisfy the reuse criterion. Forks copy test states and clean
moments to a new directory. Resume checks every inherited anchor digest.

### Adaptive rule

Use the frozen shared encoder at
`/vol_yoneda/atlas_v1/trunk/yoneda_trunk_v1.safetensors`. Screen the 128
Rosetta diagnostics against development and all 3,000 confirmation targets.
Retain every surviving prompt and its four continuations in ID order.
Require at least 32 rows. Pin the exact panel, bank version, checkpoint
SHA-256 and `last_build` reference rule in the run and batch states.
A missing or incompatible trunk stops the run.

For each prompt, take the final non-padding hidden state and score complete
continuations in nats per UTF-8 byte. Recompute dual-channel tokens on
the active Gram. The encoder returns a 128-dimensional code. Measure
adjacent code distances across four 100-edit static AlphaEdit development
batches. Freeze the threshold at 1.5 times their arithmetic mean.

Batch 1 seeds the reference at clean weights. A strictly greater Euclidean
distance to the last build triggers a spectral refresh and resets the
reference to the current pre-edit code. Use the frozen spectral parameters
(β 0.25, γ 0.01, power 2 in the archived grid). Otherwise reuse the saved
projectors at zero refresh and SVD cost. Log distance from clean weights
separately. The companion 64-probe raw heuristic sums normalized Gram
distance and half the RMS change in byte loss. It has no role in calibration
or triggering and provides no evidence about the shared encoder.

### Inverse diagnostic and exports

`KeySketch` checks `WoodburyGramAccumulator` on the first 64 coordinates
of the first edited layer (GPT-2 XL layer 13). Start with the clean
principal block plus identity and any inherited key Gram. Compare float64
inverse updates with a direct solve against identity. A separate comparison
uses the actual float32 cache. This check does not verify the full projected
solver or change its weight updates.

Each run with supported trajectories exports `yoneda_edit_summary.json`
beside the full receipt. Leakage averages the last-used projector leakage
across layers, using the clean projector for Origin. Historical batches
without monitoring retain their scores and have no inferred parity or
refresh costs. Only complete timing prefixes enter cumulative cost curves.
