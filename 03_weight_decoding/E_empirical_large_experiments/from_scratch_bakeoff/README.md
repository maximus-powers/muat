# Weight decoding from a common image panel

Can a decoder build a classifier from a teacher's answers to 256 images?
On new CIFAR-100 classes with familiar network layouts, the best observed
student accuracy was **24.81%**, against **10%** for zero weights and
**64.96%** for the teacher. The advantage in distribution matching did
not carry over to a new residual layout. All six decoders trained on
functional loss had higher test KL than zero weights on that layout.

The seven decoders adapt [parameter generation methods](../../A_related_works/README.md#parameter-generation-architectures-and-rematerialized-synthesis)
to the same behavioral input. Each generates every classifier weight
without a pretrained base. These results concern the adaptations under
a matched budget. They do not reproduce the original papers' baselines.

## What transferred

Each task assigns ten classes to ten output slots in random order. Split 1
holds out the classes and uses the three training layouts. Split 2 holds
out the residual layout and separates new tasks on familiar classes from
tasks on unseen classes. The projection in the new skip uses a 1 by 1
kernel shape seen in training. Its branch and addition are new.

Lower KL means closer agreement with teacher A's probability distribution,
in nats per image at temperature one. Accuracy uses the true labels.
Each column averages eight task means, with the three layouts averaged
within task on Split 1. The last three rows are controls.

| Decoder or control | Split 1 KL | Accuracy | Residual seen KL | Accuracy | Residual unseen KL | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SANE-ChunkParallel | 1.15885 | 24.11% | 2.09062 | 12.71% | 2.09561 | 13.14% |
| RPG-LayerAutoregressive | 1.16251 | 23.48% | 2.59786 | 12.68% | 2.54670 | 12.36% |
| RPG-RecurrentStateOnly | 1.15747 | 24.47% | 4.84894 | 10.23% | 4.30955 | 9.46% |
| GHN3-GraphConditioned | 1.18576 | 23.60% | 2.79263 | 10.97% | 2.58836 | 11.30% |
| OperatorBasis-Parallel | 1.19285 | 23.38% | 2.05366 | 13.29% | 2.09779 | 13.24% |
| PDiff-FunctionalFlow | 1.13813 | 24.81% | 2.94875 | 7.88% | 2.72937 | 7.66% |
| PDiff-WeightMSEFlow | 1.47296 | 10.18% | 1.66469 | 9.74% | 1.67706 | 10.29% |
| Origin-ZeroBase | 1.47993 | 10.00% | 1.66779 | 10.00% | 1.68192 | 10.00% |
| Constant-MeanProbe | 1.51598 | 9.60% | 1.69390 | 9.29% | 1.70883 | 11.04% |
| Shuffled-Probe | 2.41374 | 9.60% | 2.35430 | 8.79% | 2.49083 | 11.73% |

**The probe assignment mattered.** Validation selected SANE-ChunkParallel
for the controls. Its correct assignment gave 1.15885 KL, compared with
1.51598 for a constant mean panel and 2.41374 for the cyclic shuffle.
The correct assignment beat all 40,319 alternatives when the same task
permutation was applied across the three layouts (exact p = 1/40,320).
PDiff-FunctionalFlow had the lowest observed Split 1 KL. That ranking
is descriptive, since the planned pairwise test concerned the recurrent arms.

**The benefit of live activations remains unresolved.** The two recurrent
decoders differ in whether the generator sees intermediate activations
on the first 64 probes. Live minus state-only test KL was +0.00505
(95% task bootstrap interval -0.00170 to +0.01342, exact two-sided
sign-flip p = 0.2891). Eight task pairs give limited precision. The
test establishes neither a gain nor equivalence.

**The loss matters on the residual layout.** On its unseen classes the
six functional arms scored 2.09561 to 4.30955 KL. The weight-regression
arm scored 1.67706, close to the zero-weight control's 1.68192, with
10.29% accuracy. This arm alternated two independently trained replicas.
In a [constructed GroupNorm example](gauge.py), permuting channels
changed logits by at most 5.33e-15, yet averaging the two weight vectors
reduced logit standard deviation from 2.732 to zero. The example illustrates
a possible failure of weight averaging. It cannot identify the cause of
the measured performance gap.

### Fidelity to individual teachers

Teacher A supplied the evaluation responses. Teacher B learned the same
tasks from the same fitting rows with a different seed. Their accuracies
were 64.96% and 65.68% on Split 1, 63.15% and 62.60% on residual seen,
and 67.15% and 65.54% on residual unseen. Each pair below gives percent
agreement with A **overall / where A and B disagree**. The second number
averages within-task, within-layout rates over 7,539, 2,728 and 2,705
disagreement cases respectively.

| Decoder or control | Split 1 | Residual seen | Residual unseen |
| --- | ---: | ---: | ---: |
| SANE-ChunkParallel | 31.50 / 34.03 | 13.86 / 14.69 | 17.50 / 25.03 |
| RPG-LayerAutoregressive | 30.88 / 33.45 | 13.73 / 11.98 | 13.49 / 12.86 |
| RPG-RecurrentStateOnly | 31.96 / 34.32 | 11.01 / 10.51 | 11.80 / 12.07 |
| GHN3-GraphConditioned | 30.89 / 32.88 | 11.94 / 10.26 | 15.14 / 22.02 |
| OperatorBasis-Parallel | 30.70 / 32.86 | 16.46 / 17.87 | 18.79 / 28.60 |
| PDiff-FunctionalFlow | 32.52 / 34.36 | 8.54 / 10.59 | 10.13 / 14.51 |
| PDiff-WeightMSEFlow | 12.78 / 17.13 | 12.26 / 18.71 | 11.92 / 13.98 |
| Origin-ZeroBase | 9.22 / 9.09 | 10.96 / 10.94 | 10.13 / 8.98 |
| Constant-MeanProbe | 9.60 / 9.34 | 8.80 / 8.27 | 10.40 / 9.56 |
| Shuffled-Probe | 9.70 / 9.95 | 7.96 / 8.51 | 11.26 / 9.00 |

## Can a small fit predict larger runs?

We varied the operator-basis decoder's capacity and training set size.
The 20 interior cells crossed 0.25M, 1M, 4M, 16M and 64M parameters
with 12, 24, 48 and 96 training subjects. We fit an intercept plus
two inverse powers, one for each variable, by nonnegative least squares
on 900 exponent pairs. We committed the [eight predictions](a3_interior_fit_and_frontier_predictions.json)
before scoring any frontier cell or the fresh tasks. Split 1B uses eight
new class sets from the same unseen class pool.

| Capacity | Subjects | Predicted KL | Split 1 KL | Fresh Split 1B KL |
| ---: | ---: | ---: | ---: | ---: |
| 0.25M | 192 | 1.37494 | 1.46607 | 1.37181 |
| 1M | 192 | 1.35912 | 1.46350 | 1.37582 |
| 4M | 192 | 1.35715 | 1.37614 | 1.27806 |
| 16M | 192 | 1.35690 | 1.47950 | 1.39724 |
| 64M | 192 | 1.35687 | 1.21284 | 1.11526 |
| 256M | 48 | 1.35686 | 1.43268 | 1.34849 |
| 256M | 96 | 1.35686 | 1.22859 | 1.13419 |
| 256M | 192 | 1.35686 | 1.62378 | 1.53777 |

Frontier RMSE and MAE were 0.13637 and 0.11902 on Split 1, then 0.13644
and 0.09910 on Split 1B. The fitted intercept **1.35686 is not a measured
floor**. The capacity exponent reached the grid maximum of 1.50. The
subject term had zero coefficient, leaving its exponent unidentified.
The 64M/192 and 256M/96 cells both beat the intercept, while 256M/192
performed worse. One seed per cell and this nonmonotone surface leave
capacity saturation unestablished.

A separate 64M/96 run rounded the basis bank through FP16 between FP32
updates. Its KL was 1.62448 versus 1.44532 on Split 1, and 1.53456 versus
1.35073 on Split 1B. This run used a different seed, so the difference
cannot be attributed solely to storage precision. It did not enter the fit.

## Replay and memory

On the residual graph, [reverse replay](replay_gate.py) and ordinary
autograd produced a maximum absolute difference of zero for all 106
checked tensors per device, including gradients and the AdamW update.
All 106 were also byte-identical on each device. Comparisons were within
device in CPU FP64 and Metal FP32, with a batch of eight.

The [synthetic benchmark](memory.py) used Conv5-Wide and the operator-basis
decoder on an Apple M5 Pro. Each process ran 10 warmups and 30 synchronized
timed steps. Times are medians. All memory columns use binary MiB. RSS,
Metal driver and live Metal allocations are sampled peaks and may overlap.
Boundary storage, host-resident shards and optimizer moments are separate
accounting measures. Host-staged layer-sharded streaming has no measured
transfer-overlap claim.

| Parameters | FP32 | ms/step | RSS | Driver | Metal tensors | Boundaries | Host shards | Moments |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 249,985 | 0.95 | 84.04 | 469.92 | 1094.17 | 271.72 | 142.20 | 0.17 | 1.91 |
| 999,937 | 3.81 | 85.39 | 488.48 | 1097.03 | 230.05 | 142.20 | 3.04 | 7.63 |
| 4,000,001 | 15.26 | 97.20 | 566.36 | 1116.45 | 287.83 | 142.20 | 14.48 | 30.52 |
| 16,000,001 | 61.04 | 142.98 | 875.17 | 1164.25 | 293.67 | 142.20 | 60.26 | 122.07 |
| 64,000,001 | 244.14 | 322.05 | 1913.88 | 1229.97 | 526.41 | 142.20 | 243.36 | 488.28 |
| 256,000,001 | 976.56 | 1062.17 | 4856.47 | 2259.97 | 1369.52 | 142.20 | 975.78 | 1953.13 |

## Design and records

The [study summary](study_summary.json) includes the 46 condition digests,
teacher manifest hash, exact budgets, validation selections, task scores,
assignment costs, all 28 scaling cells on both panels, the sensitivity
run, and per-tensor replay and timing records. The [changelog](CHANGELOG.md)
identifies the execution and prediction revisions.

Fit teachers only on the pinned CIFAR-100 training parquet in [the split specification](design.py).
Average nonoverlapping two by two RGB blocks and divide by 255. Reserve 256
unlabeled probes and 50 validation images per seen class before teacher fitting.
Each teacher uses the remaining rows of its own classes, a batch of 128, a seeded
shuffle each epoch, and 15 epochs of AdamW at 0.002. Save only weights and
temperature-two probe log probabilities. Replicate all evaluation teachers and
the first 32 training tasks for the weight-loss comparison.

Compare the seven [decoder architectures](../../weight-decoding/src/weight_decoding/from_scratch_heads.py)
at four million parameters, within five percent. Train on the first 32 tasks
crossed with three topologies. In each of 1,200 steps choose one seen topology
uniformly and sample eight tasks uniformly with replacement. Use identical
batches and initialization seeds for both learning rates and matched recurrent
arms. Use seed 20261215, AdamW with default weight decay, and cosine decay from
0.0003 or 0.001 to zero. Minimize four times the teacher to student KL at
temperature two, averaged over tasks and probes. The weight regression arm
alternates paired training seeds and minimizes mean squared parameter error.
Compare checkpoints every 200 steps on the mean unscaled temperature-one KL
of the 24 validation teachers on their reserved images. Break ties by lower
initial rate, earlier step, then listed arm order.

Use zero weights as the origin control. Feed the validation winner either the
mean log probabilities over the 96 training subjects or the next task's probes
in a cyclic shift within each eight-task stratum and topology. Keep the true
assignment for the exact assignment test. Evaluate its full matrix of costs
using a shared task permutation across topologies. The primary difference is
live handoff minus state only on eight unseen tasks, averaging over topologies
first. Report the two-sided sign-flip test with ties included and 1,000 seeded
percentile bootstrap samples. Report accuracy, KL, agreement and agreement on
teacher disagreements. Show both residual strata separately.

Training used classes 0 to 79 for the 64 training tasks, eight validation
tasks and eight residual seen tasks. Their shared pool contained 35,744
fit images, 4,000 validation images and 256 probes, with no row overlap.
Teachers for classes 80 to 99 used their own training rows. Task class
sets were distinct, but individual classes recurred. All seven selected
rates were 0.001. Weight regression selected step 200 and the other arms
selected step 1,200. The scaling runs used 1,000 steps, the same batch
size and rate, and the final step in every cell.

The first decoder process stopped for low disk space before completing
a condition. The successful process restarted from the frozen seeds and
reused the 440 teachers. The process kept emitted students in memory
and verified their hashes before each scoring stage. All training choices
were sealed before opening the official test split. Only the 20 interior
cells were scored before the prediction commit. All other test comparisons
followed that commit.
