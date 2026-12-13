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

The micro gate first verifies GPU `Translator` adjoint parity (`T = 2.0`, both
slot-head and choice-pool paths) and commits a finite failure receipt before
loading data if parity fails. Next it selects rows strictly from label metadata
before decoding images (decoding zero unseen-class images), trains both
architectures on four training tasks (`0..3`) and two validation tasks (`32..33`),
checks every specialist exceeds 50% accuracy, and verifies pilot
cross-architecture (`ViT -> ResNet-18`) validation decoding beats the constant
mean-probe-code baseline (`> 15%`). Both large studies require a matching source
digest in `/vol_yoneda/decode_v1/micro_gate.json`. The volume stores teacher
records under the digest and reuses completed teachers. Run the two studies
sequentially so the last writer can include both sets of metrics in
`yoneda_decode_summary.json`.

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
disjoint architectural blocks and backpropagates the per-block mean temperature-2
KL across all five block windows on every step before gradient clipping while
holding the remaining blocks fixed. Thus every decoder parameter receives the
exact same number of gradient updates (`36` epochs with AdamW and cosine
annealing) as the coupled arm. Because hidden vision windows use a fixed
teacher-specific ridge readout on the reserved probes and each block evaluates
around a fixed reference network, this comparison tests a step-matched
block-decoupled surrogate rather than isolating the quadratic cross term in
`ChunkSplittingCovarianceLossStmt` alone. The nonlinear KL comparison alone
establishes no theorem.

## Vision

Seed 20260413 selects one held-out fine class per CIFAR-100 superclass (`20`
unseen classes). Before any fitting, 256 shared probe indices are reserved from
seen classes and excluded from both backbone pretraining (`39,744` seen fit
images, zero probe index overlap) and every seen specialist fit pool (`5,000`
minus that task's actual probe overlap). Unseen specialists (`40..47`) have zero
overlap with seen probes (`5,000` fit images). The decoder's meta-training
objective is functional KL distillation on the reserved unlabeled 256-probe bank.
Teacher and decoded scores use only the official test split.

The `r = 16` decoder fits the first 32 ResNet-18 teachers. Validation compares
all 28 pairs of ViT response matrices, symmetric student KL on the probe bank
and absolute accuracy gaps. The final eight unseen-class tasks use either
ResNet-18 or ViT responses with the same decoder; their $8!$ randomization test
is conditional on these sampled unseen-class sets and ordered output slots.
Direct distillation records cumulative update time excluding evaluation. Add the
recorded decode time to the five-step warm start for total adaptation latency.
The permutation check reverses attention heads, MLP units or internal
convolution channels before re-querying the teachers.

## Language

The 32 ordered rules in [reasoning.py](reasoning.py) pair 16 arithmetic,
bitwise and polynomial base functions with two `c`-axis maps (`20` training =
`10` bases, `6` validation = `3` bases, and `6` test = `3` held-out bases × `2`
`c`-maps) over the `8^3 = 512` input cube (`64` probe, `320` fit and `128`
held-out triples, disjoint across splits). The `128`-per-label balance is exact
over all `512` cube inputs; `pythia_metrics.json` records the actual `probe`,
`fit` and `test` label histograms per rule. Because the six test tasks come from
three held-out base functions × two `c`-maps, `pythia_metrics.json` reports both
the $6! = 720$ descriptive row-assignment diagnostic and the $3! = 6$ whole-base
permutation test preserving `(+c, reflect_c)` slot pairs (minimum family
$p = 1/6$). The teacher scores each continuation by summed causal log probability
divided by UTF-8 byte length over the full vocabulary.

Each full Pythia-70M specialist trains for 8 epochs (`160` AdamW steps) and
caches all 64 probe distributions for both behavioral encoding and distillation
targets alongside held-out accuracy. The decoder emits every named parameter,
including vocabulary matrices. Choice slots vary by prompt, so `choice_pool`
pools them into the language code. Ranks `16`, `64` and `512` are reported as a
descriptive three-rank ladder with no single predeclared primary rank. Here
`rank` bounds the `u @ v^T` multiplicative factor width (`min(rows, cols) = 512`
on every Pythia-70M matrix), while per-row base scaling `base * (1 + scale)` can
already yield full-rank deltas relative to nonzero `base` even at `r = 16`.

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
