# Decoding complete CIFAR-100 classifiers from 256 responses

The validation-selected generator reached **36.54% accuracy and 0.83521 KL**
on new classes in familiar layouts. Compared with the earlier validation
winner SANE, the paired change was -0.32364 KL (95% task bootstrap interval
-0.35499 to -0.29302) and +12.43 accuracy points. The direct emulator reached
43.65%, leaving a 7.11 point diagnostic gap. The generator's correct probe
assignment had lower KL than all 40,319 alternatives (exact p = 1/40,320).

On unseen residual tasks, the strict zero gate scored 1.24865 KL. The
augmented gate scored 1.25013, below both zero weights (1.68192) and the
earlier weight regression arm (1.67706). The augmented minus strict difference
was +0.00148 KL (95% interval -0.00401 to +0.00604). The learned gate was
0.000356. These results leave the benefit of stochastic augmentation
unresolved. Ridge alone also beat both comparisons on that panel.

Entries give KL in nats per image / label accuracy. Teachers A and B scored
64.96% / 65.68%, 63.15% / 62.60% and 67.15% / 65.54% in column order.
The second table averages within-task and within-layout agreement rates
over 7,539, 2,728 and 2,705 disagreements. A student can choose a third slot.

| Method | Split 1 | Residual seen | Residual unseen |
| --- | ---: | ---: | ---: |
| Wave0-PDiff-FunctionalFlow | 1.13813 / 24.81% | 2.94875 / 7.88% | 2.72937 / 7.66% |
| Wave0-SANE-ChunkParallel | 1.15885 / 24.11% | 2.09062 / 12.71% | 2.09561 / 13.14% |
| Wave0-OperatorBasis-Parallel | 1.19285 / 23.38% | 2.05366 / 13.29% | 2.09779 / 13.24% |
| Wave0-PDiff-WeightMSEFlow | 1.47296 / 10.18% | 1.66469 / 9.74% | 1.67706 / 10.29% |
| Wave0-Origin-ZeroBase | 1.47993 / 10.00% | 1.66779 / 10.00% | 1.68192 / 10.00% |
| ConditionalEmulator-Direct | 0.66592 / 43.65% | 0.84327 / 46.50% | 0.90360 / 42.55% |
| UnpooledProbe-CrossAttn | 0.90263 / 33.18% | 1.99860 / 20.19% | 2.24001 / 16.14% |
| CanonicalRoot-FactorizedBasis | 0.97193 / 31.19% | 1.92650 / 17.85% | 1.90215 / 16.06% |
| HybridTrunk-ClosedFormProbeRidge | 0.83655 / 36.45% | 1.24765 / 30.79% | 1.25847 / 28.94% |
| ReZero-StrictUnseenSkip | 0.83655 / 36.45% | 1.21298 / 32.29% | 1.24865 / 29.69% |
| ReZero-SkipAugmented | 0.83521 / 36.54% | 1.21051 / 31.86% | 1.25013 / 30.15% |
| Constant-MeanProbe | 1.53643 / 8.88% | 1.71677 / 10.63% | 1.73896 / 8.80% |
| Shuffled-Probe | 2.87514 / 10.08% | 2.99084 / 10.38% | 2.95981 / 9.88% |

| Agreement with A / B when teachers disagree | Split 1 | Residual seen | Residual unseen |
| --- | ---: | ---: | ---: |
| CanonicalRoot-FactorizedBasis | 35.86% / 20.91% | 16.90% / 11.69% | 20.22% / 13.81% |
| ConditionalEmulator-Direct | 43.30% / 23.38% | 38.71% / 20.50% | 41.81% / 18.30% |
| Constant-MeanProbe | 9.07% / 8.09% | 11.13% / 10.64% | 8.27% / 9.22% |
| HybridTrunk-ClosedFormProbeRidge | 41.76% / 19.77% | 32.88% / 15.57% | 38.03% / 14.28% |
| ReZero-SkipAugmented | 41.58% / 20.04% | 31.11% / 17.73% | 36.46% / 14.46% |
| ReZero-StrictUnseenSkip | 41.76% / 19.77% | 31.57% / 17.29% | 36.18% / 13.67% |
| Shuffled-Probe | 10.42% / 9.75% | 9.91% / 10.90% | 10.98% / 8.92% |
| UnpooledProbe-CrossAttn | 37.14% / 19.53% | 21.56% / 14.96% | 24.29% / 16.34% |

## Selection and solve latency

| Method | Parameters | Learning rate | Step | Validation KL |
| --- | ---: | ---: | ---: | ---: |
| Direct | 4,078,016 | 0.001 | 1,200 | 0.57335 |
| Cross-attention | 4,038,529 | 0.001 | 1,200 | 0.78167 |
| Canonical root | 4,190,097 | 0.0003 | 1,000 | 0.81868 |
| Probe ridge | 4,009,296 | 0.001 | 800 | 0.70418 |
| Skip augmented | 4,009,297 | 0.001 | 800 | 0.70190 |

Both ridge fits selected penalty 10. The fit record calls the augmented
condition `ReZero-TopologyAugmented-Hybrid`. Its score row is
`ReZero-SkipAugmented`. The strict condition shares the non-augmented
ridge fit. This explains the identical Split 1 results.

The frozen run missed the 1 ms target. Its single-head median was **1.604 ms**
(p95 1.712 ms, 10 warmups and 100 samples). A [supplementary benchmark](ridge_latency.py)
after scoring used the same frozen penalty, a cached regularizer and two
triangular solves after Cholesky factorization. Across the 24 validation
teachers the maximum absolute head difference was 0.00000334. The
[median was 0.515 ms](ridge_latency.json) (p95 0.611 ms, 24 warmups and
120 samples). Both measurements synchronize Metal before and after each
head and exclude trunk evaluation. No test score used the faster code.

## Paired follow-up design

This study reuses the [original benchmark](../from_scratch_bakeoff/README.md).
The earlier test results were public when these mechanisms were designed.
The paired comparisons measure changes on those same eight tasks per stratum.
They do not establish performance on a fresh benchmark. The three familiar
layouts are averaged within task before inference. Residual seen and residual
unseen are separate eight-task panels. The unseen tasks also appear in Split 1.

[Development](development.py) checks both pinned manifests first. Of 440
teacher files it verifies and reads only 96 training and 24 validation files,
all seed A. It reconstructs the 256 common probes and 4,000 reserved validation
rows by the original split algorithm and checks the row hashes. Each validation
teacher sees the 500 rows for its ten classes in the original slot order.
No image labels enter the training loss.

[Training](fit.py) uses eight tasks per step, one familiar graph, the original
batch sequence and seed, and 1,200 cosine-decayed AdamW updates per rate
(0.0003 and 0.001). The objective is four times mean teacher-to-student
KL at temperature two on the 256 images. Every 200 steps, mean temperature-one
KL across the 24 validation teachers selects checkpoints. Ties prefer lower
learning rate, then earlier step and listed arm order. The direct reference
is ineligible for generator selection.

All generators start without a pretrained base. The parameter counts include
the parameters shared across tasks. Each emits a complete classifier in the
original GroupNorm layout. None updates weights by gradient descent at test time.

- **Direct** scores a query against each response slot with a shared image
  encoder and a context-dependent bilinear score. Its gap from a generator
  is diagnostic. Architecture, optimization and inductive bias also differ,
  so this comparison cannot identify an information ceiling.
- **Cross-attention** uses four heads over 256 learned probe positions paired
  with sorted response vectors. Slot-specific attention and shared slot maps
  retain the association between each column and the corresponding response.
- **Canonical root** learns nested shared filters and sums of coefficient-weighted
  rank-one operators. The shared coordinates give the students a common
  parameterization. There is no claim of a unique gauge.
- **Probe ridge** learns the shared trunk through a differentiable Cholesky
  solve. Centering the 64 features across probes eliminates the unpenalized
  intercept. Targets are twice the slot-centered temperature-two log
  probabilities. Fitting uses penalty 1. Validation compares 0.1, 1 and 10
  on the same learned trunk at every checkpoint.
- **Strict unseen skip** inserts a zero gate into the selected non-augmented
  generator. With no virtual edges its gate would receive no gradients.
  **Skip augmented** trains that same mechanism from scratch with probability
  0.5 of adding a projected stage-one to stage-three edge per training batch.
  The projection reuses the bottleneck's pointwise emitter. A zero-initialized
  scalar passed through tanh gates the branch. Neither arm fits residual teachers.
  The two arms select checkpoints independently.

[Scoring](score.py) checks the training digests, binds the actual imported
source hashes, evaluation code, controls, model states and endpoints into the
[final manifest](frozen_v2_manifest.json), and hashes it before reading any
held-out checkpoint or official test image. It then verifies all 440 receipts
and checkpoint hashes. The evaluation uses the original temperature-one
metrics, test row order and teacher A as the KL target. Accuracy is against
the labels. The [results](study_summary.json) retain all task rows, emitted
student hashes, both seed agreements on disagreements, paired differences,
1,000-draw task bootstrap intervals and the full assignment matrix.

The mean control uses mean training log probabilities. The shuffled control
uses the next task within each layout and stratum. The exact one-sided test
applies each permutation of eight assignments coherently across the three
Split 1 layouts and includes ties. The primary contrast is the selected
generator minus the earlier validation-selected SANE arm in Split 1 KL.
Other comparisons are descriptive.

## Replay

Use a separate copy with the generated manifest and summary absent and an
empty private scratch directory. From the repository root, use the environment
below, then run the two commands in order. The original data directory must
contain the pinned parquet files, release, split, teachers and prior score CSV.
Checkpoints remain in private scratch. No pretrained weights are downloaded.

```sh
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3
export PYTHONPATH="$PWD:$PWD/03_weight_decoding/weight-decoding/src"
export HF_HOME="$PWD/.local_agent_state/overnight/track3/hf_scratch"
export HF_HUB_CACHE="$HF_HOME/hub" HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export HF_XET_CACHE="$HF_HOME/xet" TMPDIR="$HF_HOME"
mkdir -p "$HF_HOME"
study=03_weight_decoding/E_empirical_large_experiments/from_scratch_hillclimb_v2
python "$study/fit.py"
python "$study/score.py"
```
