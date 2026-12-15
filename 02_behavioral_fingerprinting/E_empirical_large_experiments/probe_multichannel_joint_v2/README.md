# Paired multichannel follow-up

The four families were reserved for this paired follow-up. B1 evaluated
all 16 families, so this is not a fresh cohort. No result here establishes a
theorem.

## Running the study

Run from the repository root. Set `EXTRACTION` to the directory containing the
finished `complete_2b.json`. The scripts use the original study loader and the
installed behavioral fingerprinting package. They never call model extraction.

```sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
export OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$PWD/02_behavioral_fingerprinting/behavioral-fingerprinting/src"
study=02_behavioral_fingerprinting/E_empirical_large_experiments
joint=$study/probe_multichannel_joint_v2
python "$joint/dev_2b_analyzer.py" "${EXTRACTION:?}"
```

Inspect the development report and SHA-256 sidecar before starting the paired
evaluation. The verifier is read-only and repeatable. Run the scorer only once. The original 2A scorer has
a separate gate and should stay unused.

```sh
python "$joint/joint_unseal_verifier.py" --verify-only "$EXTRACTION"
python "$joint/score_reserved_families.py" "$EXTRACTION"
```

The verifier authenticates the pinned panel, source versions, ledger, receipt
chain, embedded identities and array headers. It compares the recorded tensor
hashes with B1. It does not download checkpoints to recompute those hashes.
The second freeze binds each analysis Python file separately from the two
extraction source epochs. Its analysis digest hashes the sorted, compact JSON
map of filenames to SHA-256 digests. Both freezes and all 200 archives are
bound into one exclusive start record.
The scorer checks the bindings again and claims the run before decoding any
reserved response. Preserve the start and claim even if scoring fails.
All outputs live beside the scripts. A changed freeze or a repeat run fails
closed. File hashes detect changes relative to the retained records. They do
not establish the provenance of a replacement set of files.

## Recovery and eligibility

The original 28 accepted indices below 30 retain their schema 1 source
identities and files. The amendment authenticates both maps of file hashes,
the archived stop records and the original 29 charges. The next 28 charges
cover only pinned tokenizer and configuration files. The remaining 172
charges start at index 30, the sole repeated model attempt. The entire
schedule costs 64,179,731,572 bytes against a cap of 80,530,636,800 bytes.
A missing charged output stops recovery. There are no automatic retries.
For files pinned by Git blob ID, the downloader checks that ID and size,
checks the saved bytes against the stream SHA-256 and records the latter.
Where available it checks the roster SHA-256 directly.

Schema 2 starts at index 30. Before inference, test every unchanged string
for a usable prefix, vocabulary and position bounds, absence of unknown
tokens, and exact UTF-8 recovery with decoding cleanup disabled. A missing
digit only affects replay. An argmax outside the input embeddings invalidates
that greedy path. Neither changes outcome eligibility.

## Analysis

The analyzer requests B1 outcomes and opens individual archives only for the
163 pinned development indices. The parent cohort is the frozen 100-row subset.
The 32 held-out texts supply byte NLL targets only. Each domain contributes
four items. The relative profile subtracts the model's eight-domain mean.
All four original B1 targets remain in the report. For the three new targets,
the frozen 2A comparators transfer the relative domain, uncentered domain and
item contrast winners respectively to the corresponding open-text outcomes.

Each new arm uses ridge. Internal features contain both pools, four quantile
Grams, pairwise centered kernel alignment, log effective ranks and drift.
Mask all derived features with their source availability. Fit each coordinate
mean on valid training rows only and drop columns with no such rows.
Append varying predictor availability indicators, deduplicated on training
rows. The separate `MaskOnly-AvailabilityControl` ridge fit uses indicators
alone and cannot win the channel search. No design includes target masks,
failure reasons, epoch, prefix mode or tokenizer and checkpoint identifiers. Greedy, fixed
and replay each use 32 roots by 16 steps. The two-path comparison holds replay
constant and substitutes fixed for greedy. The combined arm uses observations,
internal features, greedy and replay.

Leave one family out. Within each outer training set, choose penalties by
inner family validation SSE. Repeat probe ordering, imputation, scaling and
kernel fitting on the corresponding training rows. Select the 2B winner by
pooled development R2 among new arms, breaking ties in declaration order.
The final penalty per arm minimizes summed development out-of-fold SSE on
the fixed grid. The nested estimate independently selects both arm and
penalty inside each outer fold. The winner's development score is subject
to selection bias.

B1 retains all 163 and 100 development rows and 37 and 20 reserved rows.
For each open outcome, `verified_primary` requires all 32 target strings
to pass, including tokenizer verification for legacy rows. If reconstruction
fails, `legacy_inclusive_sensitivity` also includes those unverified original
outcomes. Their unavailable predictors remain masked. Never impute outcomes.
All arms share the same eligible rows. The freeze reports exclusions, reasons,
family and parent counts, and the lowest eligible index per parent. Rebuild
size terciles after filtering. Mark groups with fewer than two families
unavailable. Nested development fitting requires at least three families.

Use 1,000 label permutations within size terciles of eligible parent
representatives (122 and 100 for B1). Recompute every inner minimum, nested arm choice
and maximum over new arms per draw. Only label-independent operators are
shared. The 2A comparators are conditional on the earlier freeze.

For the 37 and 20 reserved rows, use the corresponding development target
mean as the R2 reference. Report pooled and equally weighted family means,
elementwise MAE, RMSE and mean row cosine. A zero norm makes the slice
cosine undefined. A zero reference SSE makes R2 and its permutation test
undefined. Empty slices have zero rows and null metrics. If any family lacks
R2, report a null macro R2, the family counts and a separate partial mean.

A development target has no winner when support is empty
(`empty_eligible_support`), nested fitting lacks three families
(`insufficient_eligible_families`) or pooled development R2 is undefined
(`undefined_pooled_dev_objective`). Other targets retain their own fits.
Reserved scoring requires two eligible families.

Conditional on the frozen fits, shuffle reserved target profiles within
parameter terciles of the lowest-index representative per reserved parent.
The one-sided representative R2 test counts ties and uses the plus-one
correction. The pooled diagnostic uses those same draws and holds all
other rows fixed. It can remain defined when representative R2 is null.
