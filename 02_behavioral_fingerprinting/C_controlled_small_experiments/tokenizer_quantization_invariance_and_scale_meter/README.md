# Tokenizer boundaries, quantization and a scale-normalized load meter

Moving a shared prefix between prompt and answer changed naive scores by
2.89 times the cross-model median. Healing reduced that discrepancy to zero
on 12 development revisions. The same procedure did not improve paraphrase
stability or base-to-instruct retrieval over the naive score. Both ranked
the matching chat model first on two of three pairs.

**Quantization failed the joint target.** The median twin distances for
FP16, int8 and NF4 were 2.13%, 4.94% and 25.74% of the BF16 cross-model
median. Only int8 retrieved all parents. The final Pythia checkpoint missed
retrieval in FP16 and NF4. No checkpoint was excluded.

The [validation report](results/validation_report.md) gives the full ladder.
The [paired measurements](results/validation_paired_vectors.json) include
precision twins, raw ID probabilities, per-block sensitivities, synchronized
timings and Modal call IDs. [Summary statistics](results/validation_summary.json)
retain the individual retrieval outcomes.

## What crosses the split

The six topics each have two questions, completion and User/Assistant frames,
two splits and four answers. The second split moves the space and first two
answer letters into the prompt. All candidates share those bytes. A common
text chat template keeps the frame identical across tokenizers.

Encode both complete strings without automatic special tokens. Search backwards
for a prefix that retokenizes identically on both paths, decodes to the exact
UTF-8 prefix and leaves at least 16 prompt bytes to rescore. Reject failed
round trips. From this common state, subtract the native prompt-path log
likelihood from the native joint-path log likelihood. Center the four log
ratios per question, frame and split. The denominator cancels under centering,
so split agreement on fixed completed strings is an algebraic check.
This ratio can exceed one. It does not sum over every possible segmentation.

The [finite pilot](results/pilot.json) also sums all compatible token paths,
including supertokens crossing the prefix end, under a shared finite byte
source with terminal masses 1, 1, 4, 2 and 1. It compares multi-merge BPE
with the SentencePiece unigram algorithm on literal characters including
an accented word. Both recover the planted centered log ratios to 12 decimal
places. Open checkpoints use the exact canonical-path contrast only.
Naive scoring drops the prompt token count from the joint path. The raw
control compares top-16 probabilities by numeric token ID with missing values
set to zero. ID meanings need not match between vocabularies.

Distances are root mean squared Euclidean distances across probe groups.
Normalize each method by its own median over BF16 parents from distinct
repositories. For lineage, rank the matching instruct chat profile among
all other checkpoint chat profiles using the base completion as query.
For precision, require strict nearest-parent retrieval against all 12 BF16
revisions and every relative distance below 5%. FP16 and BF16 use separate
casts of the source weights. Quantize transformer linear weights from BF16
with symmetric row maxima and 127 positive levels or a 16-level NormalFloat
codebook with absolute maxima per 64 values. Dequantize to BF16 for inference.
Embeddings, output heads, biases and norms stay in BF16 for these two twins.
This tests rounding sensitivity and makes no claim about compressed runtime.

## What the meter measures

Each planted teacher has M gated channels at width d. Gaussian input, value
and readout rows scale as one over the square root of d. A SiLU gate multiplies
the linear value. Rescale value rows by powers of two and inversely rescale
readout rows. The nonlinear gate stays fixed. Each of 12 anchors gives a
central-difference Jacobian with step 0.01. For singular values normalized
to unit sum and entropy H, average exp(H)/k, H/log(k) and the participation
ratio of squared singular values divided by k, where k is the smaller matrix
dimension. Fit log2(M/d) on these features and fixed polynomial terms by
ridge with penalty 0.0001 and an unpenalized intercept.

Fit 12 matched seeds per width at 16 and 64 across loads 0.5, 1, 2, 4 and 8.
Validation at width 128 uses eight fresh matched seeds. R-squared was 0.9982
against a target of 0.80. Maximum Jacobian and prediction drift were zero.
These random teachers isolate load under one specified distribution.

On real models, flip each of 16 A/B fields at six anchors and center 16
single-token label logits. The spectrum uses these finite differences.
Per block, divide the Frobenius norm of the MLP response changes by that of
the incoming residual changes over all positions. These ratios suggest
candidate blocks for widening. Pythia uses GELU, the other families use SwiGLU.
A last-position-only diagnostic had a zero denominator in the first block.
The complete panel was rerun with the full sequence.

L40S timing covers a synchronized warm forward, hooks, readout and spectrum.
Report the median of five after one warmup. Loading, tokenization and the
separate likelihood experiment are excluded. All medians were below 3 seconds.
No prediction was clipped or outside the training target range. Both estimated
load and rank fraction increased from Pythia step 1000 to 72000 to final.
One trajectory cannot establish general ordering or identify real channel counts.

## Reproduction and custody

Use Python 3.12, Modal 1.7.0, the workspace packages and the versions in
[runtime.py](runtime.py). In a fresh study checkout, run the following on a
Modal CPU driver. Snapshot preparation and validation launch remote functions.

```sh
python healing.py
OPENBLAS_NUM_THREADS=1 python ladder.py
python snapshots.py
python snapshots.py scratch
python validate.py
python freeze.py
python -S score_frozen.py
python stage2_scorer/evaluate_heldout.py preflight
python -m pytest -q
```

Use [pinned revisions](checkpoints.json) and local safetensors snapshots under
`/vol/refinement_state/tokenizer_quantization_invariance_and_scale_meter/`.
The CPU preflight checks mounted package hashes, development snapshot contents,
tokenizer round trips and absence of a claim, lock or exports. The independent
[scratch receipt](results/durability.json) records two writes and two fresh reads.

Stage 2 is sealed. A separate human approval reference and exact scorer binding
digest are required. An atomic dictionary claim and exclusive volume lock
precede the new cohort, reserved downloads and questions. A failed attempt
consumes the claim. The reference records approval and cannot authenticate
a person. The reserved panel comprises Pythia 410M, Qwen 1.5B base and instruct,
SmolLM2 360M Instruct and six new question families. Width 256 uses 40 teachers
in eight unseen matched clusters with the same loads, coefficients and targets.
After an authorized export, place the four files in results for
`python -S score_frozen.py replay --verify`. Replay checks exact file hashes,
recomputes statistics from the bound coefficients and compares floating
values within 1e-12. Tests create synthetic exports only in a temporary copy.
