# Paired multichannel follow-up

The four families were reserved for this paired follow-up. B1 evaluated
all 16 families, so this is not a fresh cohort. No result here establishes a
theorem.

## Development freeze

The [manifest](dev_2b_freeze_manifest.json) and [SHA-256 sidecar](dev_2b_freeze_manifest.sha256)
record the development fits before joint scoring. Read-only verification
authenticated the 200 receipts and archives, the transfer ledger, the
eligibility masks and both freezes. No reserved outcomes entered these fits.
The four reserved families are `gemma3_text`, `gpt_neox`, `lfm2` and `qwen3`.

Open-text observations predicted the **level of text loss** across development
families. On the full eligible cohort, nested R² was 0.9250 for uncentered
domain NLL and 0.8686 for individual texts. Subtracting each model's mean left
a much weaker relative profile (0.0310 pooled). Its family mean was 0.6743.
The two summaries weight families differently, so that mean alone would
overstate performance on the pooled task. The 32 item outcomes are byte NLL
values. Only B1 T3 uses choice contrasts (256 items, three coordinates each).

For B1, the raw ridge baseline retained a large advantage on T3. Its pooled
R² was 0.8665 against 0.0706 for the best new arm. None of the eight candidate arms
beat the training mean on four-choice accuracy in either cohort. The
availability control slightly exceeded the best new arm on full-cohort T2.
Nested T3 R² fell to -13.6831 when refit on the 122 representatives.
The result is sensitive to which checkpoints enter the fit. These
comparisons do not establish transfer to the four reserved families.

### Development support

| Cohort | B1 rows | B1 parent representatives | Open rows | Open parent representatives | Families, B1 / open |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full | 163 | 122 | 149 | 111 | 12 / 11 |
| Parent-deduplicated | 100 | 100 | 92 | 92 | 12 / 11 |

The 100-row cohort is a frozen subset of the 163 rows. All 24 legacy
development tokenizers were verified, so neither cohort needed a separate
legacy-inclusive analysis. Verification can still identify invalid texts.
All 32 target strings failed the indicated pre-forward check for each
checkpoint below. These exclusions removed the only `openai-gpt` row.
Every B1 target kept the entire development cohort.

<details>
<summary>Open-text exclusions by original panel index</summary>

| Index | Checkpoint | Reason | In 100-row cohort |
| ---: | --- | --- | --- |
| 12 | `episod/tt-tnt` | `roundtrip_utf8_mismatch` | Yes |
| 13 | `P1ayer-1/TinyStories` | `roundtrip_utf8_mismatch` | Yes |
| 32 | `GiangSon-5/c4-gpt-mini-causallm` | `roundtrip_utf8_mismatch` | Yes |
| 43 | `maxgfr/poucet-demo` | `roundtrip_utf8_mismatch` | No |
| 59 | `LongshenOu/m2m_arranger` | `contains_unk_token` | No |
| 69 | `AI4PD/ProtGPT3-112M` | `roundtrip_utf8_mismatch` | Yes |
| 70 | `AI4PD/ProtGPT3-MSA` | `contains_unk_token` | Yes |
| 75 | `episod/tt-tnt-1024` | `roundtrip_utf8_mismatch` | No |
| 121 | `aariciah/gpt2-japanese-20k-lc` | `roundtrip_utf8_mismatch` | Yes |
| 166 | `aariciah/gpt2-japanese-dutch-routed` | `roundtrip_utf8_mismatch` | No |
| 167 | `colinglab/CLASS_IT-140M` | `roundtrip_utf8_mismatch` | No |
| 169 | `openai-community/openai-gpt` | `roundtrip_utf8_mismatch` | Yes |
| 209 | `CLAUSE-Bielefeld/communicative-baby-dpo` | `roundtrip_utf8_mismatch` | Yes |
| 210 | `CLAUSE-Bielefeld/communicative-baby-dpo-synthetic` | `roundtrip_utf8_mismatch` | No |

</details>

### Development comparisons

Each row compares pooled leave-one-family-out R² for Col 0 (raw ridge),
the frozen 2A feature and readout choice, the availability-only control
and the selected 2B arm. The 2B column names the ridge features and final
penalty. Selection used the same development folds, so the selected score
can be optimistic. Nested R² repeats arm and penalty selection inside each fold.
Macro R² averages those nested family scores equally. All family denominators
were defined.

Representative R² and its one-sided p-value use the nested procedure refit
on one checkpoint per parent, with 1,000 permutations within size terciles.
The last column tests the best representative score across the eight new
arms, repeating the search on each draw. Neither test compares two arms
directly or adjusts across targets. A small p-value can accompany negative
R² when permuted fits perform even worse.

#### Full development cohort

| Target | Col 0 | 2A | Mask only | 2B arm (penalty) | Selected R² | Nested R² | Macro R² | Rep. R² | Nested p | Search p |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 accuracy | -0.0623 | -0.0011 | 0.0007 | `fixed` (1000) | -0.0573 | -0.1891 | -3.1459 | -0.0436 | 0.0400 | 0.1129 |
| T2 relative NLL | -0.1888 | 0.0011 | 0.0119 | `fixed` (1000) | 0.0082 | -0.1387 | -0.0689 | -21.6756 | 0.9720 | 0.6673 |
| T3 contrasts | 0.8665 | 0.8665 | -0.0197 | `internal` (1000) | 0.0706 | 0.0706 | 0.0830 | -13.6831 | 0.9700 | 0.0040 |
| B1 uncentered NLL | -0.3133 | 0.5229 | -0.0190 | `control` (100) | 0.4304 | 0.3617 | 0.0867 | 0.3200 | 0.0010 | 0.0010 |
| Open relative NLL | -0.3358 | 0.0003 | 0.0008 | `combined` (1000) | 0.0098 | 0.0310 | 0.6743 | 0.0153 | 0.0050 | 0.0070 |
| Open uncentered NLL | -0.3566 | -0.2251 | 0.0020 | `open` (0.001) | 0.9250 | 0.9250 | 0.9890 | 0.7957 | 0.0010 | 0.0060 |
| Open item NLL | -0.3575 | -0.3575 | 0.0020 | `open` (0.001) | 0.8686 | 0.8686 | 0.9818 | 0.7168 | 0.0010 | 0.0060 |

#### Parent-deduplicated development cohort

| Target | Col 0 | 2A | Mask only | 2B arm (penalty) | Selected R² | Nested R² | Macro R² | Rep. R² | Nested p | Search p |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 accuracy | -0.1030 | -0.0005 | -0.0007 | `greedy` (1000) | -0.0398 | -0.0531 | -3.4215 | -0.0531 | 0.0979 | 0.1399 |
| T2 relative NLL | -0.0642 | -0.0094 | 0.0046 | `fixed` (1000) | -0.0623 | -13.4420 | -3.0362 | -13.4420 | 0.9610 | 0.4745 |
| T3 contrasts | 0.8768 | 0.8768 | -0.0420 | `greedy` (1000) | 0.0100 | -11.2631 | -2.1117 | -11.2631 | 0.9690 | 0.0260 |
| B1 uncentered NLL | -0.5900 | 0.2695 | -0.0734 | `control` (1000) | 0.3220 | 0.2311 | 0.2133 | 0.2311 | 0.0010 | 0.0010 |
| Open relative NLL | -0.1758 | -0.0029 | 0.0002 | `combined` (0.0001) | 0.0914 | 0.0150 | 0.3766 | 0.0150 | 0.0040 | 0.0010 |
| Open uncentered NLL | -0.1654 | -0.0003 | 0.0015 | `open` (1) | 0.8406 | 0.8406 | 0.9730 | 0.8406 | 0.0010 | 0.0010 |
| Open item NLL | -0.1657 | -0.1657 | 0.0015 | `open` (1) | 0.7974 | 0.7974 | 0.9671 | 0.7974 | 0.0010 | 0.0010 |

The manifest includes each arm's penalty grid losses, family metrics, MAE,
RMSE, cosine, representative fits and permutation counts under
`cohorts.<cohort>.targets.<target>`. The separate 2A freeze identifies the
transferred comparators. For T3 and open item NLL, 2A and Col 0 coincide.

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
