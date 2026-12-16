# Can an adapter decoder abstain or combine familiar skills?

**Abstention reduced the cost of forcing a full mixture.** It still left
mean loss above the frozen base on both panels. The primary comparison,
checked logit ridge minus base, was **+1.42652** nats per byte on disjoint
domains and **+0.59160** on opposite skill pairs. Ridge improved on the
base in one of four units on each panel. On the skill pairs the conditional
prefix improved on the base in three of four pairs, by 0.09155 nats per
byte on average. No method got a whole answer exactly right.

## Matched CPU comparisons

Lower byte NLL and higher token accuracy are better. Each column averages
two initializations within a domain or pair, then gives equal weight to the
four domains or pairs. The two panels use separate banks and decoders.

| Method | Disjoint NLL | Token accuracy | Pair NLL | Token accuracy |
| --- | ---: | ---: | ---: | ---: |
| BaseModel-ZeroLoRA | 2.51969 | 37.24% | 2.81516 | 18.72% |
| UnconstrainedSoftmax-16Op | 40.75490 | 0.00% | 5.51724 | 24.50% |
| OldBank+ZeroGate | 2.65354 | 36.98% | 2.94971 | 23.17% |
| ProjectedBank-SameMixture | 2.64259 | 36.98% | 2.89498 | 23.62% |
| SharedChart-FreeCore | 3.98134 | 7.16% | 4.50457 | 16.84% |
| LinearizedProbeLogitRidge+ProbeKLCheck | 3.94621 | 34.94% | 3.40676 | 22.54% |
| ConditionalPrefix-Emulator | 2.54151 | 31.47% | 2.72361 | 26.45% |
| Constant-MeanProbe | 2.64874 | 36.98% | 12.74063 | 4.91% |
| Shuffled-Probe | 3.61068 | 36.13% | 5.25789 | 9.56% |

The gate returned zero on four of eight subjects in each panel. On disjoint
domains the other four received 1/16 strength. All eight ungated predictions
placed their largest weight on the first Python typing teacher, seven with
at least 0.99999 weight. Distinct hashes can mask nearly identical mixtures.

The actual probe check bounds the chosen candidate's **probe KL only**.
On disjoint domains ridge reduced mean KL from 0.67963 to 0.11980 while
increasing answer loss. Shuffling improved ridge byte NLL there. On skill
pairs ridge reduced mean KL from 0.73628 to 0.18426 and beat both assignment
controls on byte NLL. Four pairs and zero exact answers give limited evidence
for composition. This panel establishes no transfer to disjoint domains.

## Original disjoint results, version 0.5.0

The [original scores](../transformer_lora_synthesis/study_summary.json)
remain separate. The CPU follow-up reuses the 24 variants, 28 fit datasets,
initialization seed numbers, probes, model files and scoring examples.
New fits and grouped KL can change the learned weights. In particular the
original functional decoders trained with full-vocabulary KL. The new
softmax score cannot isolate the effect of hardware or the loss change.

| Original method | Byte NLL | Token accuracy |
| --- | ---: | ---: |
| BaseModel-ZeroLoRA | 2.51971 | 37.24% |
| WeightMSE-UnalignedLoRA | 2.93964 | 34.41% |
| SVDCanonical-OperatorBasis-LoRA | 7.00689 | 28.78% |
| ConditionalPrefix-Emulator | 2.17539 | 40.07% |
| Constant-MeanProbe | 6.78575 | 11.07% |
| Shuffled-Probe | 7.00689 | 28.78% |

The original bank reconstructed each scaled BA before mixing. Paired SVD
signs cancel, as do invertible inner changes of basis. Softmax gave
nonnegative coefficients with sum one and Euclidean norm at most one.
Four of eight original emissions shared a digest. The full simplex required
unit total teacher mass without an explicit abstention option. Cancellation
between operators was still possible. The new comparison varies the gate
with the same fitted bank and predictor.

## Eight structured skills

Each [skill](skills.py) has a distinct input tag and deterministic output
rule. Their task indicators have disjoint support. The model can share
tokens, features and operator directions. A pair interleaves the two tasks
equally in each batch. It tests whether a single adapter can serve both.
There is no assumption that the fitted pair operator equals the sum of two
singletons. Each fit uses 48 examples. Each evaluation uses 32 fresh examples
with a separate template and number range. The 64 unlabeled prompts use
another template with eight examples of each tag.

Training uses eight singletons and the eight edges of the cycle in index
order. Validation uses (0,2), (1,3), (4,6), (5,7). The table gives seed means
for each held-out pair and both of its components, in nats per byte.

| Pair or component | Base | Checked ridge | Prefix |
| --- | ---: | ---: | ---: |
| S0 + S4 | 2.8948 | 5.2271 | 2.7638 |
| S0 brackets | 2.5331 | 5.9770 | 2.2451 |
| S4 reversed CSV | 3.1662 | 4.6648 | 3.1529 |
| S1 + S5 | 2.7124 | 2.9161 | 2.6242 |
| S1 parentheses | 2.3782 | 2.9000 | 2.2490 |
| S5 path | 2.9351 | 2.9268 | 2.8743 |
| S2 + S6 | 3.0332 | 2.6305 | 3.0532 |
| S2 quoted value | 2.7192 | 2.2563 | 2.6292 |
| S6 assignment | 3.3473 | 3.0048 | 3.4772 |
| S3 + S7 | 2.6202 | 2.8533 | 2.4532 |
| S3 XML | 2.5034 | 2.7204 | 2.3782 |
| S7 fraction | 2.7808 | 3.0360 | 2.5562 |

NLL sums natural log losses over answer tokens and divides by UTF-8 answer
bytes including the leading space. Token accuracy counts teacher-forced
argmax matches. Exact accuracy requires every answer token to match, with
no end-of-sequence test. Pair NLL pools bytes across the two components
before averaging seeds. The [pair results](compositional_results.json) and
[disjoint results](part1_results.json) include every seed and method.

## What the decoders see

The frozen EleutherAI/pythia-70m checkpoint uses revision
`a39f36b100fe8a5377810d56c3f4789b9c53ac42`. Each rank-eight teacher
updates the final block's Q, V and MLP output with scale 16/8 for 24 AdamW
steps at 0.003, batch size eight. The decoder receives log probability
changes at the base's top 32 tokens per prompt. KL groups the remaining
mass into a single bin. Only 16 training teachers supply factors and
normalization statistics. Other teachers are discarded after observation.

- The softmax predictor has 264,336 trainable parameters. Its 16 weights
  still lie on the simplex. The gate tests a fixed grid from zero to one,
  taking the smallest minimizer of actual grouped KL. Projection reuses
  those exact gated coefficients without choosing a second step.
- The [shared chart](../../weight-decoding/src/weight_decoding/lora_shared_chart.py)
  retains the leading 16 eigenvectors of each training operator sum of
  left and right Gram matrices. The coordinates are U transpose times
  the scaled operator times V. Mean relative reconstruction errors for Q,
  V and MLP are 26.2%, 48.3%, 26.3% on disjoint training teachers and
  52.4%, 51.8%, 48.2% on skill teachers. The manifests include cutoff
  singular values and per-teacher spectral and Frobenius norms.
- The free decoder predicts three 16 by 16 cores with training RMS scales
  and three signed tanh gates. It has 361,731 trainable parameters. Initial
  zero gates with nonzero readouts reproduced the exact base logits. First
  gate gradient norms were 5.403 and 18.179. The four-token prefix predictor
  has 526,464 trainable parameters.
- Ridge uses 16 Jacobian-vector products at zero. Centering each prompt's
  observed log probabilities removes the log partition function. The
  float64 solve uses (J transpose J + lambda I) w = J transpose delta,
  then caps the coefficient norm at one. Damping chooses among 0, 1/8,
  1/4, 1/2 and 1 by actual nonlinear probe KL, with zero winning ties.
  The linear solve approximates logit changes. The two controls apply this
  same rule to the training mean or the next test unit at the same seed.
  Their reported probe KL uses the original recipient's signature.

Learned predictors took 96 AdamW steps at 0.001. Four validation variants
selected the lowest mean byte NLL at steps 32, 64 or 96, earlier on ties.
The selected softmax, free and prefix steps were 32, 96, 64 for disjoint
domains and 32, 32, 32 for skill pairs. Both panels selected ridge penalty
1 from 1, 100 and 10000. No held-out label or adapter coordinate determined
a decoder, checkpoint or hyperparameter.

## Provenance and replay

The [disjoint](frozen_3bv2_part1_manifest.json) and
[skill](frozen_3bv2_compositional_manifest.json) manifests precede their
test observations. The [disjoint](part1_commitment.json) and
[skill](compositional_commitment.json) commitments bind those manifests,
the emission archives and every reconstructed update by SHA-256. The logs
include entropy of normalized absolute coefficients, maximum magnitude,
clipping, grid losses and Frobenius norms. Prefix norms measure embeddings.
Each Base64 SafeTensors archive stores the training factors and bases once,
plus the weights, cores or prefix for each emission. Scoring checks the Git
commit and reconstructed tensors before using the scoring examples.

From the repository root, use the recorded Torch and Transformers versions
with the package source on PYTHONPATH. In a separate copy without the
generated manifests, commitments, archives and results, run the commands
below. Commit the two manifests, two commitments and two archives between
commands. For scoring alone, retain the original Git history and committed
artifacts in a copy without the two result files.

```sh
study=03_weight_decoding/C_controlled_small_experiments/transformer_lora_hillclimb_v2
export PYTHONPATH="$PWD:$PWD/03_weight_decoding/weight-decoding/src"
python "$study/run_study.py" emit
# Commit the frozen artifacts before scoring.
python "$study/run_study.py" score
```

Each stage runs on four CPU threads, checks aggregate disk headroom,
verifies all four pinned download hashes and removes its private scratch
directory on exit. Numerical replay can depend on the local linear algebra
backend. The scorer rejects a reconstructed digest mismatch.
