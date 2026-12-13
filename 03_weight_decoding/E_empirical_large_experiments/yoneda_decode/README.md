# Yoneda.decode

Can a fixed bank of behavioral responses identify a useful full student state
for a new specialist? These are study protocols. Accuracy, speed, memory use
and accuracy changes under hidden permutations require measured runs.

## Running

From this directory, run the following in order. GPU modes require prior
approval. Each command reserves its execution and startup budget against
the shared study cap. Failure retains the full reservation.

```sh
modal run modal_app.py --mode preflight
modal run modal_app.py --mode micro-gate --confirm-gpu-approved
modal run modal_app.py --mode run-vision --confirm-gpu-approved
modal run modal_app.py --mode run-pythia --confirm-gpu-approved
```

The micro gate compares gradients on GPU, trains both architectures on four
training tasks (`0..3`) and two validation tasks (`32..33`) with zero
confirmatory holdout tasks (`40..47`) opened, checks every specialist exceeds
50% accuracy, and verifies pilot cross-architecture (`ViT -> ResNet-18`)
validation decoding beats the constant mean-probe-code baseline (`> 15%`). Both
large studies require a matching source digest in `/vol_yoneda/decode_v1/micro_gate.json`.
The volume stores teacher records under the digest and reuses completed
teachers. Run the two studies sequentially so the last writer can include both
sets of metrics in `yoneda_decode_summary.json`.

## Estimator

The encoder pools probe features from two normalized centered Gram matrices
(logit contrasts and probabilities), their alignment, entropy and margin.
Fixed probe order carries image or prompt identity. A shared function maps
each choice column to its own code. The vision head starts with identical
zero rows. Its rows commute with permutations of the teacher's output slots.

For each student tensor, the decoder scales output channels and applies a
task-gated matrix product along the original operator axes. Norm affine
parameters have channel-wise residuals. For an exact coupled step the student
first supplies all parameter adjoints from one temperature-2 KL. The decoder
replays one tensor at a time into detached code leaves. A final backward pass
propagates the summed code gradients through the encoder. Full student
activations, parameter values, adjoints and optimizer state still occupy memory.

The independent block control partitions all student parameters into five
disjoint architectural blocks and evaluates all five independent block windows
on every step while holding the remaining blocks fixed. Thus every decoder
parameter receives the exact same number of gradient updates (`36` epochs with
AdamW and cosine annealing) as the coupled arm while dropping inter-block mixed
terms. For hidden vision windows a frozen ridge readout on training probes
avoids the blank head blocking the gradient. The quadratic identity in
`ChunkSplittingCovarianceLossStmt` motivates checking mixed terms. The
nonlinear KL comparison alone establishes no theorem.

## Vision

Seed 20260413 selects one held-out fine class per CIFAR-100 superclass. All
256 shared probes come from seen training classes. The class partition, probe
indices and ordered task tuples are saved with the scores. Both backbones
pretrain on the same 40,000 seen images. The ViT uses 60 epochs and ResNet-18
uses 50. Both fine-tune all layers for 12 epochs per task. The test teachers
can use the training split of their unseen classes. Teacher scores use only
the official test split.

The rank-16 decoder fits the first 32 ResNet-18 teachers. Validation compares
all 28 pairs of ViT response matrices, symmetric student KL on the probe bank
and absolute accuracy gaps. The final eight tasks use either ResNet-18 or ViT
responses with the same decoder. Direct distillation records cumulative update
time excluding evaluation. Add the recorded decode time to the five-step
warm start for total adaptation latency. The permutation check reverses
attention heads, MLP units or internal convolution channels before re-querying
the teachers. A changed decoded accuracy produces a failure record.

## Language

The 32 ordered families in [reasoning.py](reasoning.py) pair 16 arithmetic,
bitwise and polynomial base functions with two `c`-axis maps (`20` training,
`6` validation and `6` test rules across disjoint base functions) over the
`8^3 = 512` input cube (`64` probe, `320` fit and `128` held-out triples,
100% disjoint and class-balanced `128` per label `0..3`). The teacher scores
each continuation by summed causal log probability divided by UTF-8 byte length.
The score normalizes over the full vocabulary at every continuation position.
Distillation is exact for the resulting four-choice distributions.

Each full Pythia-70M specialist trains for 8 epochs (`160` AdamW steps) and
caches all 64 probe distributions for both behavioral encoding and distillation
targets alongside held-out accuracy. The decoder emits every named parameter,
including vocabulary matrices. Choice slots vary by prompt, so a projection
pools them into the language code. Ranks 16, 64 and 512 cover all six blocks
and both vocabulary matrices. Rank 512 permits full matrix rank (`min(rows,
cols) = 512` on every matrix in Pythia-70M). Learned updates may have lower
numerical rank.

## Reading results

`vision_metrics.json` and `pythia_metrics.json` report fractional accuracies.
Chance is 0.10 and 0.25 respectively. Control scores are measured. Each
assignment matrix has evaluation tasks in rows and conditioning teachers in
columns. The one-sided randomization test enumerates every permutation,
including ties. A separate seeded 10,000-draw estimate uses a plus-one correction.

Scaling rows report generated parameters, trainable translator parameters
divided by student parameters, peak allocated GPU MB during fitting and
synchronized milliseconds per full emission. The [SANE 0.2.0 reference](../../D_reproduced_medium_experiments/sane/README.md)
counts 10,853 decoded weights and biases in CNN3. Its ratio uses the whole
autoencoder and its accuracy difference uses the published reconstructed
and constant-code rows. Timing and coupled memory are unavailable. The three
targets differ in data, controls and metrics, limiting scaling comparisons.
