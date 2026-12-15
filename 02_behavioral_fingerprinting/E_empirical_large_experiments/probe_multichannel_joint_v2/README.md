# Paired multichannel follow-up

The four families were reserved for this paired follow-up. Wave-0 B1 evaluated
all 16 families, so this is not a fresh cohort. No result here establishes a
theorem.

## Running the study

Run from the repository root. Set `EXTRACTION` to the directory containing the
finished `complete_2b.json`. The scripts use the original study loader and the
installed behavioral fingerprinting package. They never call model extraction.

```sh
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3
export OPENBLAS_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$PWD/02_behavioral_fingerprinting/behavioral-fingerprinting/src"
study=02_behavioral_fingerprinting/E_empirical_large_experiments
joint=$study/probe_multichannel_joint_v2
python "$joint/dev_2b_analyzer.py" "${EXTRACTION:?}"
```

Inspect the development report and SHA-256 sidecar before starting the paired
evaluation. Use the following two commands once. The original 2A scorer has
a separate gate and should stay unused.

```sh
python "$joint/joint_unseal_verifier.py" "$EXTRACTION"
python "$joint/score_reserved_families.py" "$EXTRACTION"
```

The verifier authenticates the pinned panel, source versions, ledger, receipt
chain, embedded identities and array headers. It compares the recorded tensor
hashes with B1. It does not download checkpoints to recompute those hashes.
Both freezes and all 200 archives are bound into one exclusive start record.
The scorer checks the bindings again and claims the run before decoding any
reserved response. Preserve the start and claim even if scoring fails.
All outputs live beside the scripts. A changed freeze or a repeat run fails
closed. File hashes detect changes relative to the retained records. They do
not establish the provenance of a replacement set of files.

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
Invalid drift uses the valid training mean per coordinate, or zero if none is
valid, plus mask indicators. Token IDs never enter a design. Greedy, fixed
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

Use the pinned size terciles for 1,000 label permutations of 122 and 100
parent representatives. Recompute every inner minimum, nested arm choice
and maximum over new arms per draw. Only label-independent operators are
shared. The 2A comparators are conditional on the earlier freeze.

For the 37 and 20 reserved rows, use the corresponding development target
mean as the R2 reference. Report pooled and equally weighted family means,
elementwise MAE and mean row cosine (zero for a zero vector). Conditional on
the frozen fits, shuffle reserved target profiles within parameter terciles
of the lowest-index representative per reserved parent. The one-sided pooled
representative R2 test counts ties and uses the plus-one correction.
