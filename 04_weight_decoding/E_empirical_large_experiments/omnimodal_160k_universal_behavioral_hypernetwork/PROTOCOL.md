# Study 49 development protocol

## Population and endpoints

Study 46 supplies the fixed Fit and Validation partitions. Match both
repository and revision, require identical eligibility row order and reject
a shared component. Never select development examples from the 22,550
reserved identities. Separate the following estimands.

1. Primary endpoint. Predict the two destination principal coordinates on
   Study 46's 22 directed Validation pairs from the source coordinates.
   Reconstruct the basis on the 47 Fit bridges using the original 256
   pivots. Require numerical agreement with the registered development
   targets. Compare the nonlinear model against rank two, shuffled tags
   and analytical retrieval. Require positive pooled R squared and lower
   MSE than all three for evidence of transfer. The nine checkpoints
   supply correlated observations. Do not interpret pair count as
   independent sample size.
2. Predict 128 alternating log odds contrasts from the other 128 for each
   of 23 measured Validation checkpoints across six modalities. Use the
   original paired representations and prototype difference. Report
   destination-specific and pooled fidelity.
3. Predict the 64 by 16 local first-block response map of Qwen2.5-14B
   from the source contrasts. This one unseen receiver gives an error
   and cosine, with no between-receiver R squared.
4. Secondary population check. Predict two Atlas coordinates from log
   parameter count and family on all 22,390 Validation rows. Header
   estimates, aliases and surrogates are included only in this endpoint.
   The response is an Atlas estimate for most rows.
5. Compare native, ablated and compiled first blocks on new upstream
   development prompts for two Fit receivers. Keep prompt generalization
   separate from unseen-lineage transfer. Report mean example log
   probability per reference token and change from the native model,
   choice accuracy on MMLU-Pro, teacher-forced exact token match on
   ChartQA and reference continuation retention. A gain requires a
   positive log score difference on both panels without a retention loss.
   This is a subset likelihood experiment. It does not estimate official
   leaderboard scores.

Do not tune or discard runs based on Validation scores. Take the
arithmetic mean of the three predeclared seed predictions before scoring.
Use the same model in confirmation regardless of the development result.
Compute coordinate-pooled MSE, R squared about the target column means
and mean row cosine with a zero for either zero vector. Leave R squared
undefined for a single row or zero variance. Preserve negative results.

## Inputs

Use the 48 Fit donors and only the extra pinned 0.5B, 1.5B and 14B
Qwen2.5 development entries. No 32B Qwen2.5 model is in these development
splits. Two 72B donors are included. Each receiver sweeps 152,064 row
addresses. The tokenizer assigns 151,665 IDs. Padding addresses are
probes of the embedding table. Reduce addresses modulo the checkpoint
table size on narrower vocabularies. Such addresses do not transfer
lexical meaning across tokenizers.

Screen each distinct Qwen sequence against all four registered prompt
variants per suite in the 15 Study 46 public panels. Position changes
leave strings unchanged. Check normalized equality, eight consecutive
words or token IDs (every longer match contains one), 50 characters,
renamed syntax trees and cosine below 0.50 with frozen MiniLM mean
pooling. Scope the screen to these excerpts and this tokenizer.
It cannot establish absence of training overlap or coverage of every
benchmark item.

The 1,048,576 rows include a 262,144-row systematic subpanel (stride
four). Use a single shared prefix KV cache on compatible attention
blocks, positions 64 through 8,192 for repeated tokens and contrasting
operation orders or inert footer text. Recurrent models consume ordered
inputs without a rotary position. Use the native first decoder layer
and a pooled, non-benchmark chart embedding for both Qwen2.5-VL models.
Other multimodal donors supply language blocks. Stream FP64 Gram and
cross moments of RMS-scaled input and residual coordinates. Solve
with damping 0.1. Workspace excludes resident model parameters. Compare
quarter and full sketches before discarding probe activations.

## Learners

Use 92 first-party Qwen and Llama causal rows, all 84,071 text rows,
10,000 rows stratified by modality with all live anchors retained, or
115,060 Fit rows. The small subset holds observed supervision constant
to isolate population scale. Both full learned controls use the full
Fit cohort. The causal-only arm has no paired target charts. Substitute
within-chart prediction of two subsequent source contrasts in those
slots. All arms share the preexisting Atlas labels and pivot selection.
The labels themselves were estimated jointly in Study 46.

Each of seeds 49, 149 and 249 uses 384 AdamW steps at 0.002 with norm
clipping at one. Each update uses 320 population, 32 response, 16 bridge
and 16 operator examples. Cycle the shuffled population without dropping
its tail. Sample auxiliary examples with replacement. Use equal task
loss weights in fixed units specified by learn.py. Use a 128-wide
four-head hypernetwork with a 2 by 2 key grid and rank-eight atoms.
Only the source memory carries the continuous fingerprint. The query
specifies task and destination. The batch implementation checks the
package readout before optimization. For rank two, remove the individual
memory residuals. Shuffle tags independently of operator values for the
alignment control. Count parameters with actual gradients after backward
and compare PyTorch counted training FLOPs per step, excluding the
optimizer and preprocessing. The analytical control has no trainable
parameters or optimizer. Use the truncated normal-equation SVD for
coordinates and response, and direct SVD retrieval of OBS-constrained
donor maps for the local operator.

Assign three contiguous addresses per donor in a 12 by 12 routing table.
Mask before aggregating by chart. A missing eligible set yields zero
retrieval. Cycle suite names during training and by batch during general
Validation. Use the corresponding suite for each behavioral endpoint.
The exclusion statistic measures direct retrieval mass. Shared gradient
updates across suites are outside that statistic.

## Behavioral evaluation

Replace the 16 equally spaced residual channels of decoder layer zero
with the predicted map applied to 64 normalized input channels, scaled
by the native residual RMS. Set the same channels to zero update for
the ablation. Keep every other parameter unchanged. Score Qwen2.5-0.5B
on the 70-row MMLU-Pro validation file and Qwen2.5-VL-3B-Instruct on
the first 35 ChartQA validation rows, excluding each panel's three
screening indices. Use original options, images and answers. Retain
12 fixed ordinary continuations per receiver. The latter receiver is
also a Fit donor. No model or downstream benchmark payload belongs in
the private sketch vault.

## Confirmation

The independent reviewer verifies the sealed archive and the source
volumes before recording a decision. The sole file on
`muat-study49-independent-audit` is `/referee.json`. Use the complete
JSON object printed by `python3 -S score_frozen.py --verify` in a sealed
archive as `binding`. The receipt has exactly three fields. Its bytes are
given by this expression, with one final line feed.

```python
(json.dumps(
    {"binding": binding, "scope": binding["scope"], "status": "independent-pass"},
    sort_keys=True, separators=(",", ":"), allow_nan=False
) + "\n").encode("utf-8")
```

The scope is `omnimodal_160k_universal_behavioral_hypernetwork_stage2`.
The other fields in the binding are lowercase hexadecimal SHA-256
digests of the following bytes.

| Field | Input |
| --- | --- |
| inventory | SHA256SUMS |
| protocol | PROTOCOL.md |
| scorer | score_frozen.py |
| confirmation | confirmation.py |
| development | development.json.gz |
| split | splits_manifest.json |
| packages_file | packages.json |
| packages | Canonical JSON of the files object in packages.json |
| volume | volume.sha256, identical to the trained volume's SHA256SUMS |

Omit that final line feed when hashing the files object and repository lists.
The inventory covers the worker, analysis code and tests. It excludes
itself and the two eventual output files. The coordinator requires
`--authorization` from the caller and matches its UTF-8 digest to the
scoped human grant. It mounts the independent decision, Study 46 Atlas
and trained models read-only. It never supplies a decision.

After both approvals, validate the entire inventory, split and numeric
inputs on the coordinator before the atomic reservation or any production
write. No predictions are made in this check. The production records
are claim, reservation, run, outputs and commitment, in order. Start
with all five absent. A subsequent interruption requires separate review.
Twelve workers receive disjoint interleaved rows. No retries are allowed.
The portable outputs are `heldout.json.gz` and `heldout.sha256`. Add both
beside the unchanged archive to replay the measurements and decisions.

### Measurement population

Read the 160,000 Atlas records in the Study 46 manifest. Match the
137,450 development identities, revisions, components and split labels
in order. Require disjoint components and repository sets. In the
confirmation section of the split manifest, repository_sha256 and
development_sha256 describe the two sorted lists of distinct repository
names in their original case. Number the 22,550 reserved names from
zero in Python string order. Score every index exactly once for the
population endpoint. Recheck both lists and all row indices at replay.

For each of 24 measured receivers, use its primary chart and the same
alternating 256 pivots as in development. The response records give
repository index, component digest and primary chart. Verify each live
file by its Study 46 digest and revision. The 28 directed bridge rows
give repository index, source chart and destination chart. Read their
principal coordinates from the Study 46 heldout_input.json.gz file.
Repeated directions on one lineage are correlated. Only the population
endpoint covers every repository. None of these measurements supplies
a new first-block map or native and edited reference-token likelihoods
on reserved receivers. Report those endpoints as unmeasured.

### Paired inference

Use the full nonlinear model fixed above. On the bridges, form each
control's squared error minus the full model's squared error. Average
over coordinates and then over directed pairs within each lineage.
Compare with rank two, shuffled tags and analytical retrieval. Report
the same paired estimates on alternating responses as secondary
descriptive evidence. For each of MMLU-Pro and ChartQA use the recorded
difference in mean reference log probability per token between the full
and native model within each example. Those two comparisons and their
12 continuation pairs per receiver describe development only.

Report the mean difference and a paired percentile 95% interval.
Resample whole paired units with replacement 4,000 times, using
Python Random(49) separately for each contrast, in partition order for
lineages and recorded order for prompts. Use sorted ranks 100 and 3,900
starting at one. The exact one-sided sign test uses the upper binomial
tail at probability one half among nonzero differences. All ties give
p equal to one. This tests direction, with limited precision for a
small number of independent lineages.

Apply Holm-Bonferroni jointly to the three bridge and two likelihood
comparisons. In ascending order multiply by the number remaining, take
the running maximum and cap at one. Keep all five even if retention
declines. Require a positive mean and adjusted p strictly below 0.05
for each relevant contrast. Transfer also requires positive pooled R
squared and lower pooled MSE than all three controls. Joint behavioral
gain requires both likelihood contrasts to pass and each receiver's
mean continuation difference to be at least zero nats per token.
Report this measured criterion separately from independent confirmation.
Development observations alone cannot confirm a held-out behavioral gain.
