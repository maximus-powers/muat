# Whole-model printing protocol

## Width 1,536 teacher prerequisite

Before combining families, require **every** projected teacher to score
below 25 perplexity on the same 128 open WikiText-2 suffixes. Keep
failed projections. Do not replace a teacher after observing scores.
The independent blank has no teacher inputs and can be scored separately.
The width-64 and width-1,024 data, including all 342 evaluator receipts,
remain in the earlier cohort.

### Sources and controls

Use SmolLM-1.7B, Falcon3-1B-Base, Qwen2.5-3B and Phi-3.5-mini-instruct.
These are four distinct Fit components. Check the Atlas catalogue,
direct screens, exact revisions, configuration hashes and safetensor
shards before loading any weights. Disable remote code. The four
share direct clearance on MMLU-Pro, Minerva and HumanEval+. Clearance
is suite-specific. No benchmark item is a calibration target.
The earlier two small Qwen anchors have no clean donor designation.

Initialize the blank from seed 51 with 16 dense layers. Use 24 attention
heads of width 64, 11,008 SwiGLU channels, unit RMSNorm and untied
152,064-row lexical matrices. Run the original ten open tasks with
the pinned images, evaluator CLIs, item IDs and scoring rules. A context
window of 16,384 accommodates the longest induction prompt.

### What the projection preserves

Keep the source depth for each health check. Map shared vocabulary
pieces with equal decodings directly. Otherwise average the source
segmentation of the decoded piece. Leave absent padding zero.
Use the screened Study 49 bank. With seed 5101536 sample 4,096 lexical,
512 induction and 512 counterfactual or null queries without replacement
within stratum, preserving prefixes, repeats and rotary positions.

Accumulate the uncentered Gram of unit-length residuals at the query
positions before each source layer. Use its top 1,536 eigenvectors
and a common seeded Haar rotation from sign-corrected Gaussian QR.
This is the leading right singular subspace of those activation rows.
The resulting map has orthonormal columns. A projection from 2,048 or
3,072 dimensions cannot preserve every vector's length. Report the
measured fraction of calibration energy retained. No raw residual
coordinates are selected.

Fold the input and post-attention gains into the incoming projections
and the final gain into the vocabulary readout. Verify all saved gains
are one. Expand grouped keys and values to query heads. Resample heads
and rotary pair indices by normalized interval overlap with matching
maps on both halves. Use rotary base 10,000. Zero-pad narrower SwiGLU
banks. These changes need not preserve source attention, particularly
for long-context scaling or different head sizes. This single-model
conversion precedes any cross-family optimal transport.

With the live projected prefix, refit attention output and then
feed-forward output to the projected native residual deltas. Solve
the smaller primal or dual normal equations by Cholesky. The objective
is squared error plus a squared Frobenius penalty around the transported
weight. Damping is 0.1 times the mean diagonal of the feature Gram.
For the final logit solve, factor out the fixed gain-folded lexical
matrix on the right. The recorded readout residual is measured before
that multiplication. No target gradient or benchmark label enters
the solves. Export bfloat16 weights and reload before scoring.

Use Transformers 4.55.4 for the native baseline with the source
tokenizer and for a separate projected check. Use vLLM 0.10.1.1
prompt log probabilities on the saved projection for the decision.
Sum log probabilities after the first token of each independent suffix,
divide by the total scored tokens, negate and exponentiate. Only the
common-tokenizer measurements share the same token denominator.

### Conditional design and stop rule

Use the live Validation charts of Qwen2.5-Coder-14B-Instruct and
DeepSeek-R1-Distill-Qwen-14B as the code and math inputs. The second
is a reasoning proxy. Both share a Validation component outside Fit.
Pool each 33,408-coordinate chart into 128 means and scale by the
per-coordinate RMS of 36 causal-text Fit charts. Form the midpoint
and the constant Fit mean in these units. Use the two frozen held-out
Mamba entropy sketches without target attention tensors. Check the
seed-49 nonlinear hypernetwork and retain all six encoded inputs.
Verify the package router over all 256 addresses for each suite.
A mask check does not establish positive lineage influence.

If any projected teacher fails, stop before averaging, static rotary
alignment or the four closed-loop sweeps. The specialization and blind
prints inherit this stop. A future synthesis needs four distinct
families, each with weight at most 0.40, and complete checkpoint
ancestry. Require raw, aligned and gauge similarities below 0.95 for
two-dimensional operators and below 0.9999 for all learned tensors.
Fixed unit gains carry no learned parameters. Require an actual package
certificate, at least ten clean Fit lineages with positive deletion
shares, zero excluded mass and zero target overlap. Absent evidence
cannot pass. A candidate must also produce fluent prose with natural
stops and beat the blank, naive average and mean. None of these
conditions can be inferred from single-teacher perplexity.

## Original calibration

This is a development record. The experiment asks whether the output of
a weight generator can stand alone when there is no base checkpoint.
A randomly initialized generator provides a measurable floor. Scores on
a forced-choice task can exceed zero even when generation degenerates.
There is one seed per design. The small open panels support diagnostics
only. No model was selected for confirmation.

The code uses weight-decoding 1.1.0 at commit
`759a208a08e502a9473e563265b8e640ea4248f8`. The canonical JSON map of
115 source paths to SHA-256 values is in [packages.json](packages.json).
The original 20 controls have no fitted hypernetwork. No language
model optimization or reinforcement learning was run. The tokenizer
artifacts are from the 3B Qwen development cache. Model weights are
generated independently of that checkpoint. Padded vocabulary size
is 152064. Some output IDs need not have a printable string.

## Controls

- The blank control uses the package's `blank_init_floor` initialization.
  It emits a model from a fresh random decoder and a zero latent. This is
  a structured random initialization. Different depths do not share all
  random draws.
- The dense and circuit controls use 16, 24, 32, 48, 64, 80 or 96 layers,
  width 1024, 16 query heads, four key/value groups, SwiGLU width 3072
  and rotary base 10000. Dense export converts interleaved rotary pairs to
  split halves, transposes output projection weights, zeros the three
  absent projection biases, checks relative logit error on six tokens
  before bfloat16 conversion and calls Hugging Face `save_pretrained`.
  The circuit export uses the package's native tensor layout, a saved
  configuration and safetensors. Even layers are dense. Odd layers use
  16 experts of rank 16, two selected addresses and zero momentum.
- The four fingerprint contrasts hold printer seed 51, geometry and the
  empty retrieval bank fixed. [conditioning.py](conditioning.py) pools
  each measured fit coordinate vector into 128 contiguous means and
  scales each coordinate by its root mean square over 36 causal text
  donors. The two target vectors are the 7B instruction-tuned Qwen2.5
  Coder and Math fingerprints. The balanced vector is their arithmetic
  midpoint. The constant control replaces the midpoint with the fit mean.
  A midpoint has no guarantee of Pareto optimality. These are input
  contrasts in an untrained printer. A distinct output hash alone cannot
  establish functional specialization.
- The recurrent targets are state-spaces/mamba-1.4b-hf and
  state-spaces/mamba-2.8b-hf, pinned and checked against atlas shard hashes.
  Both belong to held-out atlas components absent from fit. The model
  type and tensor names are checked for attention. On each of 128
  synthetic archive prompts the target returns next-token entropy in
  nats. The standardized entropy vector is the only behavioral input
  to the same randomly initialized circuit printer. Source weights
  are never passed to the printer. The target and printer run in the
  same process, so isolation is by interface. Raw entropy comparison
  uses the in-memory float32 print before export and different vocabulary
  sizes. It cannot establish distributional equivalence or task transfer.

## Common measurements

All benchmark inputs are open development rows. [splits_manifest.json](splits_manifest.json)
lists the explicit item IDs. Seven suites reuse the existing selection
panel with its Arrow projections and task IDs. GSM8K uses test indices
0 through 11 at revision `740312add88f781978c0658806c59bc2815b9866`.
The complete GSM8K dataset is cached for native few-shot selection.
No confirmation split was drawn or scored.

| Package | Native statistic |
| --- | --- |
| lm_eval 0.4.13 | MMLU-Pro exact match, BBH normalized accuracy, Minerva math verification, GSM8K strict exact match, IFEval strict prompt accuracy |
| LightEval 0.13.0 | MATH-500 pass at one using the existing question filter, upstream task and metric |
| EvalPlus 0.3.1 | Greedy HumanEval+ and MBPP+ pass at one requiring both native test statuses to pass |

All three run via vLLM 0.10.1.1 in pinned offline images. The evaluation
packages are used as installed. The only plugin supplied is the package
model registration. The recorded command, image ID, installed package
manifest digest, item scores and artifact hashes accompany each result.
Aggregates count individual selected items. No missing task is imputed.
Among the original controls, the eight 16-layer prints have the eight-task development panel. The
other depths have BBH, retention and induction only. BBH was added to
the deeper controls after inspecting the 16-layer floor. This is an
exploratory comparison.

For each model, 128 WikiText-2 raw validation passages are selected in
source order at revision `b08601e04326c79dfdd32d625aee71d232d685c3`.
Admit 85 to 160 words, excluding equals signs and unknown placeholders.
Give the first 30 words as a continuation prompt. Score the remaining
text independently, skipping its first token. Pool all suffix token
log probabilities before exponentiating the negative mean. Greedy
generation uses a 512-token cap and stop IDs 151645 and 151643. Validate
the full token witness with the package. An EOS at the cap with a length
finish counts as a length stop. Remove any terminal EOS before calculating
one minus distinct over total four-grams. Average over passages, using zero
for fewer than four tokens.

Induction trials draw distinct token IDs without replacement from
[1000, 140000), append the initial pair, and test the next greedy token
against the original third token. Four trials per offset share the same
deterministic prompt stream across models. The offsets double from 64 to
8192. These are mechanistic probes, outside the benchmark aggregates.

The lexical diagnostic samples IDs uniformly with replacement from the
padded vocabulary of the fixed 16-layer dense print. It accumulates a
float64 embedding Gram matrix and the cross moment against the matched
input-output dot product. Participation ratio is squared trace divided
by squared Frobenius norm. Token budgets are nested. Process peak RSS
includes libraries, weight access and workspace. This diagnostic does
not change weights or measure the effect of more printing probes.

## Training inputs and separation

Study 46 contributes 115,060 Fit, 22,390 Validation and 22,550 held-out
records. The 160,000 count denotes the complete catalogue. Only the
115,060 Fit identities enter the largest fit. An identity is a repository,
revision and Atlas component. A component can contain several families.
The partition corresponds to the existing Atlas and inherits its labels,
which include header estimates and aliases. A large number of Fit records
does not imply as many observed whole-model behaviors.

The source volumes are `muat-study46-omnimodal-160k-atlas-vol` and
`muat-study49-omnimodal-160k-hypernet-vol`. Check the source manifest,
all 51 sketch receipts, 18 learned checkpoints, probe records, assignments
and split identities. Study 49 trained a 110,224-parameter operator
learner. It predicts local response maps and behavioral coordinates.
Its first two arms use 92 and 84,071 examples. Neither is a 24-example
Fit. Use its seed-49 10,000 and 115,060 nonlinear checkpoints. Run the
same learner for 384 AdamW updates on each smaller subset. Include four
supervision anchors, a live identity from each chart and then clean
donors, other live rows and remaining identities in the original
10,000 subset, dropping duplicate indices. Use prefixes of length 24
and 1,000. Preserve the auxiliary example counts. They vary at 24,
so that contrast also changes the live supervision available.

The weight regression targets are pinned SmolLM-1.7B, Falcon3-1B-Base,
Qwen2.5-0.5B and Qwen2.5-1.5B checkpoints from Fit. Check every shard
digest against the Atlas before taking the first 64 residual coordinates,
one 64-coordinate head and 192 SwiGLU coordinates. Restore interleaved
rotary pairs from split halves. Match vocabulary pieces by token string,
use the mean of the source tokenization of unmatched decoded strings
and zero absent padded rows. This projection loses information. It
does not preserve each source model's full operator or rotary spectrum.

Use the package RoPEOptimalTransportSynthesizer to align the projected
teachers with the SmolLM chart. The shared lexical frame uses positive
QR, residual basis changes fold normalization gains and planar rotations
commute with the chosen rotary frequencies. With a single common head
there is no nontrivial group permutation to identify. This setup tests
planar alignment and depth resampling. It does not isolate a causal
effect of multi-head matching.

For each corpus fit, freeze the operator learner. Pass each standardized
anchor sketch through its causal text readout. Fit a 96-position
ClosedLoopFromScratchModelPrinter on projected rows with AdamW for
768 steps at 0.003, seed 51 and norm clip one. Match parameter families
in fixed RMS units as specified in [train.py](train.py). Each step
samples 4,096 vocabulary rows. The objective also supervises attention,
gains, SwiGLU, cyclic atom rows, routing keys and sinks. It never uses
benchmark outcomes. The task is regression on weights. No target
pretraining, reinforcement learning or target gradient steps occur.
Each lower depth takes cell centers in the shared depth embedding.

## Development matrix

[design.py](design.py) fixes the roster. The common reference uses 16
layers, 1,048,576 print observations and 115,060 Fit identities. Change
one axis at a time. Share the reference across series. Use 256, 4,096,
65,536, 262,144 and 1,048,576 observations, 16, 32, 48, 64, 80 and 96
layers, and 24, 1,000, 10,000 and 115,060 Fit identities. The hardware
diagnostic at each depth measures residual variance over 128 distinct
tokens before export. Report the start, midpoint and final values.
A positive variance alone cannot establish stable propagation.

All generated circuits have width 64, one query head and one KV head,
SwiGLU width 192, 256 rank-eight addresses, top two with null sinks,
zero momentum and even-numbered dense layers. Export bfloat16 and
the same tokenizer and generation limits as the original open controls.
The matched blank uses the package's fresh decoder. The neural
bottleneck accepts only the requested fingerprint and fitted networks
at inference. Reuse the original code, math, midpoint and Fit mean
inputs. The constant mean substitutes the average fingerprint before
the nonlinear readout. Require the code target to win strictly on
pooled HumanEval+ and MBPP+ and the math target to win strictly on pooled
MATH-500 and Minerva to register a specialization flip. The blind prints
use only the original 128 measured entropies of each recurrent target.
The held-out target components do not occur in Fit or the operator bank.

The two comparison learners adapt upstream modules to the full dense
16-layer parameter layout and common projected teachers. Preserve
the upstream modules byte for byte in private storage. Verify
[upstream.py](upstream.py) before loading them.

- [GHN-3](https://github.com/SamsungSAILMontreal/ghn3/tree/b3289ac20dc151da49913d638b56656002cab213)
  uses the MIT-licensed Graphormer implementation, two transformer
  layers with directed shortest-path distances and a row-coordinate
  head. Train for 768 regression updates.
- [P-Diff](https://github.com/NUS-HPC-AI-Lab/Neural-Network-Diffusion/tree/0ecca89fe6cdf4faaecad7d563c5e70d7c2a3d36)
  uses the upstream one-dimensional autoencoder, denoiser and DDPM
  sampler on 512-parameter tiles, with 384 reconstruction updates and
  384 diffusion updates. The source checkout has no top-level license
  file. No upstream code is redistributed here.

Both use AdamW at 0.001, seed 51 and population mean and scale per
tensor. These are transfers of model components. Neither repeats the
published vision experiment or establishes parity in compute. The
naive average uses the four raw projected teachers at matching
depth centers without the residual frame alignment. It shares
the lexical mapping and projection. A difference from the circuit
cannot identify the effect of rotary phase alone.

## Streaming and retrieval

Study 49 supplies 152,064 lexical, 445,440 induction and 451,072
counterfactual or null-sink rows. Stride by the full length divided
by the requested length. Reuse the source decontamination screen
for those exact sequences and its 15 public reference panels.
That screen cannot rule out all pretraining contamination. Use the
source token IDs, prefix indices, repeated induction token and rotary
positions. No query attends to another query. Keep the live residual
and attention features in a disk-backed file. Work in chunks of at
most 16,384 queries. The Gram and cross moments have width 64 and
use float64. GPU work space is bounded per chunk. Host-side bank
metadata, file storage and mapped page cache scale with observation
count. Report the measured CUDA allocation separately from process RSS.

The common highway first uses the fitted midpoint and the aligned
code and math decoder predictions. For each of four causal sweeps,
fit the attention output projection to the mean aligned teacher's
local attention response under the live prefix. Use damping 0.1
and an OBS zero constraint on the least energetic coordinate. Re-emit
sparse factors from the layer moments and advance the prefix before
solving the next layer. Refit the EOS row to the teacher readout.
This is teacher response fitting, without a forced stop bonus.
The same local objective can reach an identical solution on repeated
passes. The open-loop control reads 256 initial embedding rows once
and uses their summary at all depths.

Apply retrieved operators **after** the common solves to avoid
cross-suite leakage through the highway. This places retrieval outside
the feedback loop. Solve each donor's own 64 by 16 chart response
with damping and OBS, condition the frozen learner separately on
its 4 by 4 leading block, chart and summary, and emit only its assigned
rows. No retrieved value updates a shared key, gain, sink or lexical
row. The original Study 49 sketches always span the full bank.
The probe axis changes the number of observations in the new printer.
It does not vary the evidence used to train Study 49.

## Eligibility and audit boundary

Use the 48 verified Fit donors from 20 components. Assign contiguous
address intervals and validate every address with the package
DomainScopedCleanDonorRouter. Use the active suite in the vLLM
configuration. Some runtime views coalesce adjacent allowed intervals
after checking exact address equality. Excluded mass is a deterministic
check on the mask for every address. It is not a profiler trace of
native token activations. Retention and induction use the unscoped print.

MMLU-Pro and IFEval admit 19 lineages each, Minerva 17, HumanEval+ 18,
MATH-500 eight and BBH four. Pool their 74 primary items. MBPP+ has
one eligible lineage and is auxiliary. GSM8K has no eligible donor.
Exclude it from retrieved prints and score it for neural inference.
The score describes a retrieval screen. The code and math fingerprints
are from a Fit component represented in the bank. The midpoint is not
an unseen lineage. The learned parameters are shared across domains.

[Inventory](inventory.json) joins the 158 live records to pinned Hub
configuration files, using the language subconfiguration where present.
No other catalogue record supplies an explicit triple. Compare against
the 40 unique observed tuples. Absence of an observed clone does not
establish absence across the remaining catalogue.

Call AntiCopyLineageAuditor.certify on every new print. Use the exported
bfloat16 values expanded to float32 and four projected raw teachers.
If ancestry is incomplete, preserve rejection and compute the three
projected peaks with the same tensor comparisons and orientations.
Record all operator-block deletions with the common highway, keys
and sinks held fixed. Zero every gate, up and down row of a lineage.
The normalized Frobenius change across tensors is its attribution share.
The resulting hashes and shares cannot replace missing source tensors
in the package certificate. Require each empirical peak strictly below
0.9999 even when the package's centered gain check permits a high raw
score. No re-selection follows a failed threshold.

Preserve the initial projected-tensor screen with its synthetic target
label on non-Mamba prints. The two recurrent inputs use the actual
held-out components. Separately check each print conditioned on code,
math or their midpoint using their common Atlas component as the
target. This check includes every retrieval arm. Record teacher and
operator overlaps independently of the similarity values. A passing
synthetic-label comparison cannot override an actual lineage conflict.

## Native score verification

At collection time, read the original logged samples, evaluation
Parquets and code results again. Compare each score with its receipt.
Use the source question hash on MATH-500 after checking the prompt
template. For lm-eval, join the document ID through the original row
map and keep the document, prompt and target hashes. The offline replay
checks the resulting per-item commitments across prints and checks each
native output digest against the frozen file manifest. The portable
archive omits benchmark questions and model weights.

## Confirmation custody

[confirmation.py](confirmation.py) requires a frozen eligible study,
an independently approved binding and sealed panel commitment at
`muat-study51-independent-audit:/referee.json`, and the named human
authorization in [splits_manifest.json](splits_manifest.json).
A single conditional registry claim and exclusive, ordered writes on
`muat-study51-stage2-prod-vol` bind claim, dispatch, read, evaluation
and export. Interruption after a claim consumes the attempt. The
worker window is six. Use the same installed evaluators and token
witness rules, reject overlapping IDs and accept all nine combinations
of pass, fail and timeout on EvalPlus. Only two passes earn credit.
The synthetic export test has no Modal access. The failed eligibility
gate prevents a live confirmation launch. All five production counters
in the development manifest remain zero.


After authorization, the coordinator creates the dedicated
`muat-study51-confirmation-transport` volume. The worker receives
only mount specifications and primitive settings. It commits the
canonical evaluator record under its SHA-256 digest and returns only
the 64 ASCII digest bytes. The coordinator verifies the digest, task,
panel and checkpoint before export. Synthetic tests exercise the
transport with no production access.
