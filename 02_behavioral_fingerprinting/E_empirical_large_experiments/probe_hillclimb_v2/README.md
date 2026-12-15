# Which behaviors transfer across language model families?

On the 12 development families, four-choice losses predicted how models
would contrast answer labels on new questions. They gave little evidence
of which domains the models would answer correctly. This is a **paired
follow-up on the Wave-0 cohort** from [Study B1](../probe_saturation/).
All results here are development estimates. The four test families
remain sealed for a joint evaluation with the multichannel study.

## Development split

We verified the response manifest, all 224 receipts and the 200 accepted
NPZ hashes. Only development matrices were decoded. The original 24
exclusions stand. We chose the four-family subset nearest 50 models by
count, shuffling combinations with seed 20261215 to break ties. The
closest subset contains 37 models in gemma3_text, gpt_neox, lfm2 and qwen3.
Removing them leaves 163 of 200 models and 100 of the original 120 parents.
No declared lineage crosses families.

Llama and GPT-2 contribute 147/200 rows. Ten of the 16 families have just
one declared parent each. We report pooled R² and an equal-weight mean
of the 12 family R² values. Each compares squared error with predicting
the training-family mean. A small denominator can make an individual
family score very negative. Model-level results can overweight relatives.

## Targets and reliability

The 64 observation templates and 32 target templates share no instances
or templates. Each template supplies eight questions. T1 is accuracy in
each of eight domains, using minimum byte-NLL to pick a label. T2 averages
correct-choice byte-NLL by domain and subtracts the model's mean over all
256 targets. This removes additive shifts only. Scale and other calibration
effects can remain. The uncentered version is a separate control. T3 keeps
three signed byte-NLL differences per item, first label minus each other
label, in the original question order.

| Development rows | T1 mean | Above 0.25 | Split-half Pearson r |
| --- | ---: | ---: | ---: |
| 163 models | 0.25036 | 0.00036 | 0.06860 |
| 100 parents | 0.25051 | 0.00051 | 0.14877 |

Each half uses two whole target templates per domain. We correlate
model-level accuracies across the two halves. The [freeze](dev_2a_freeze_manifest.json)
also reports all eight domain correlations. The low agreement limits what
a prediction failure can tell us about underlying skill.

## Fully nested estimates

For each outer training set we chose the feature family, panel method, K,
readout and regularization or rank together by minimum inner validation
squared error. Only that choice predicted the outer family. Each null
draw makes those decisions afresh. The freeze includes the chosen arm by
family and the per-fold frequencies across the 1,000 draws.

The first two score columns use all development rows in that cohort.
The permutation statistic in the final two columns uses one row per
parent. The 163-model and 122-representative scores therefore differ.

| Rows | Target | Nested pooled R² | Nested macro R² | Representatives | Nested representative R² | p |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 163 | T1 | -0.0084 | 0.0167 | 122 | -0.0120 | 0.7213 |
| 163 | T2 | -0.0338 | -0.0073 | 122 | -0.0637 | 0.9441 |
| 163 | T3 | 0.8664 | 0.8023 | 122 | 0.8812 | 0.0010 |
| 163 | Uncentered | 0.3381 | 0.5395 | 122 | 0.3144 | 0.0010 |
| 100 | T1 | -0.0094 | 0.0093 | 100 | -0.0094 | 0.6114 |
| 100 | T2 | -0.1583 | -0.4263 | 100 | -0.1583 | 0.9810 |
| 100 | T3 | 0.8776 | 0.8062 | 100 | 0.8776 | 0.0010 |
| 100 | Uncentered | -0.2828 | -0.2028 | 100 | -0.2828 | 0.9181 |

The item contrast result survives nested selection in both cohorts.
Uncentered loss transfers in the larger development cohort but fails
on the 100-parent subset. This sensitivity matters because the best
fixed arms below look promising for both cohorts.

## Fixed arms and future lockbox choices

Column 0 refits the original 512-item raw ridge control on exactly the
development rows used by each alternative. The selected arm maximizes
pooled development R² among answer-blind designs. Each pair below gives
**pooled / macro-family R²**. Selection makes these maxima optimistic.

| Rows | Target | Column 0 | Selected arm | Selected |
| --- | --- | ---: | --- | ---: |
| 163 | T1 accuracy | -0.0623 / -0.8102 | Blind RBF | -0.0011 / 0.0188 |
| 163 | T2 relative loss | -0.1888 / -0.1139 | Raw cosine | 0.0011 / -0.0618 |
| 163 | T3 item contrasts | 0.8665 / 0.8024 | Raw ridge | 0.8665 / 0.8024 |
| 163 | Uncentered loss | -0.3133 / -0.3509 | Blind ridge | 0.5229 / 0.5772 |
| 100 | T1 accuracy | -0.1030 / -0.3709 | Raw cosine | -0.0005 / 0.0080 |
| 100 | T2 relative loss | -0.0642 / -0.0950 | Separation, K=16 | -0.0094 / -0.0818 |
| 100 | T3 item contrasts | 0.8768 / 0.8060 | Raw ridge | 0.8768 / 0.8060 |
| 100 | Uncentered loss | -0.5900 / -0.6498 | Blind RBF | 0.2695 / 0.5183 |

For T3 we matched predictions by cosine similarity against every true
target profile in the same cohort, including training distractors. Both
sides use the training target mean. Stable cohort order breaks ties.
Lineage recall accepts any candidate with the same declared parent.

| Rows | Readout | Model R@1 | Model R@5 | Lineage R@1 | Lineage R@5 |
| --- | --- | ---: | ---: | ---: | ---: |
| 163 | Raw ridge | 0.4785 | 0.7423 | 0.4908 | 0.7669 |
| 163 | Fully nested | 0.4540 | 0.7117 | 0.4601 | 0.7423 |
| 100 | Raw ridge | 0.6000 | 0.8100 | 0.6000 | 0.8100 |
| 100 | Fully nested | 0.5900 | 0.8000 | 0.5900 | 0.8000 |

The loss-level control and item retrieval can reflect stable label,
format or tokenizer preferences. Neither establishes domain specialization.
The two cohorts overlap and do not provide independent replications.

### Answer-key diagnostic only

Here ridge receives the blind design plus per-domain observation accuracy
and the mean best-wrong loss minus correct loss. This arm was ineligible
for selection. Giving the readout answer polarity did little for T1.

| Rows | T1 blind ridge | T1 with keys | T2 with keys | T3 with keys | Uncentered with keys |
| --- | ---: | ---: | ---: | ---: | ---: |
| 163 | -0.2740 | -0.2709 | -0.1086 | -0.6678 | 0.5202 |
| 100 | -0.2710 | -0.2682 | -0.0414 | -0.5967 | 0.2177 |

### Parent-representative permutation tests

We kept the first accepted checkpoint per development parent, ordered by
original index, and froze parameter-count terciles. Within each tercile
we shuffled whole target profiles 1,000 times. Each draw repeats the
inner regularization and rank search, including global PLS fitting, and
the maximum over all eligible probe panels, features and readouts.
Training-only panel orders and fixed linear operators are independent of
target labels and can be reused. The Gram calculation contracts squared
residual operators with the permuted target Gram. Tests compare this with
separate fits. The upper-tail p is (1 + draws at least as large) / 1,001.

| Representatives | Endpoint | Column 0 R² | p | Best blind R² | Search p |
| --- | --- | ---: | ---: | ---: | ---: |
| 122 | T1 | -0.0841 | 0.7303 | -0.0004 | 0.7393 |
| 122 | T2 | -0.1537 | 0.9760 | -0.0115 | 0.9920 |
| 122 | T3 | 0.8821 | 0.0010 | 0.8821 | 0.0010 |
| 122 | Uncentered | -0.4047 | 0.9720 | 0.4247 | 0.0010 |
| 100 | T1 | -0.1030 | 0.8082 | -0.0005 | 0.7812 |
| 100 | T2 | -0.0642 | 0.3956 | -0.0094 | 0.9820 |
| 100 | T3 | 0.8768 | 0.0010 | 0.8768 | 0.0010 |
| 100 | Uncentered | -0.5900 | 0.9710 | 0.2695 | 0.0010 |

The 122-representative statistics are distinct from the 163-row estimates.
Tests assume exchangeability within size strata. Search p accounts for arm
selection within an endpoint. There is no adjustment across endpoints or
cohorts. The primary reference is T1 raw ridge at K=512 on the development
part of the 120-parent cohort. This follow-up used existing observations.

## Readout and panel design

Outer and inner folds each hold out one complete architecture family.
Scaling, kernel centering, RBF median squared distance, SVD, PLS and
adaptive panel selection use the current training fold. Raw contrasts
use three columns per active item. The blind design uses all 512 items,
double-centers each model's item-by-choice matrix and adds the entropy
of softmax over negative byte losses, the lowest-two loss gap, and seven
overall moments or quantiles. The smaller panels use only their active
raw contrasts. The original first randomized order supplies nested
prefixes. Farthest-first separation starts from the origin on centered
probe profiles. Ridge leverage sums the three regularized column scores
per probe. At K=512 the orders differ only by a column permutation and
count once in selection.

Ridge penalties range from 0.0001 through 1,000 by powers of ten. The
truncated SVD and global multiresponse PLS searches use 4, 8, 16, 32 or
64 components or iterations. Raw SVD chose rank 4 in every T1 fold and
at least 16 in every T3 fold. The [full ladder](ablations.md) lists all
panel sizes and readouts. Per-fold parameters and scores are in the freeze.

## Reproduction and seal

Run from this directory with the package importable and the original
read-only local study records available. Set OMP_NUM_THREADS,
MKL_NUM_THREADS, VECLIB_MAXIMUM_THREADS and OPENBLAS_NUM_THREADS to 4.
Use a fresh output directory for an independent development replay.

```sh
shasum -a 256 -c dev_2a_freeze_manifest.sha256
python diagnostic.py develop --output "$REPLAY"
python extract_multichannel_mps.py
```

The last command checks the roster offline. The separate scoring phase
requires the explicit `score --unseal-after-2b-freeze` arguments and
matching checksummed development freezes in the same output directory.
The second file must be named `dev_2b_freeze_manifest.json`, have a
`.sha256` sidecar, matching protocol development and lockbox lists,
the same response digest, and nonempty cohort choices. The scorer checks
the first freeze's source hashes and creates an exclusive start record.
The lockbox uses the arm frozen on the 12 development families. The
separate future 16-family LOFO follows the fully nested procedure, including
a fresh arm and K search in every training fold and permutation. Neither
evaluation was run here.

## Multichannel extraction protocol

The [extractor](extract_multichannel_mps.py) needs an explicit
`--download-and-run` to contact the Hub. The accepted revisions would cost
59.63 GiB (64,024,546,246 bytes) of repeat transfer before retries. The
largest checkpoint requires 651,423,878 bytes. The runner takes both the
shared Metal lock and a local extraction lock without waiting. An atomic
ledger charges the full checkpoint size before each attempt, including
failures and retries, up to 75 GiB (80,530,636,800 bytes). It checks
aggregate local storage and the 25 GiB free-space floor, verifies file
and canonical tensor digests, loads native FP32 SafeTensors locally and
removes each isolated download in a finally block.

Each NPZ has a 600,000-byte cap. Its receipt binds the schema, model,
revision, tensor identity, source files, prompt bank and NPZ digest.
Resume checks existing records before any transfer. It stops on a
partial or corrupt pair. The runner issues `complete_2b.json` only after
all 200 records and charges verify. Only synthetic CPU
models have exercised these channels. Native Metal support and tokenizer
coverage across all 200 checkpoints remain unverified.

- Each domain has 12 observation texts and four held-out texts. We score
  every text token after a BOS or fixed fallback context and record nats
  per UTF-8 byte, mean predictive entropy and mean top-two logit gap.
  Targets are scored separately after all observation channels.
- The first eight observations per domain supply 64 activation rows.
  At quarter depths we pool the last token and mean over text tokens.
  We subtract the mean vector across texts, normalize each row and form
  a 64 by 64 Gram. Subtracting the coordinate mean within each row
  would break rotation invariance. Rank exponentiates the entropy of
  normalized singular values. Adjacent drift divides the norm of the
  state difference by the current norm, only in a common hidden-size
  residual frame. The validity mask marks unavailable pairs.
- The final four observations per domain give 32 roots. Each path has
  16 steps with entropy, top-two logit gap and conditional log probability.
  Greedy generation feeds back each argmax. Replay uses a frozen bank of
  digit strings mapped one symbol at a time to avoid tokenizer merges.
  Fixed teacher forcing cycles tokens of the first four observations per
  domain and takes 16. The scored token budgets match. The content and
  forward-pass costs differ.
