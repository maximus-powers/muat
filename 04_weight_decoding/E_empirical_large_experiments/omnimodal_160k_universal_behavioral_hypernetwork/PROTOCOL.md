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

Keep the five production entries absent at development freeze. Require
the independent audit and a human grant bound to the frozen digest set.
Consume a single atomic reservation before reading any reserved examples.
Use 12 isolated GPU partitions from the locked scorer and disjoint
functional targets. Never retry a spent production claim. An interrupted
claim requires separate review. No development result authorizes launch.
