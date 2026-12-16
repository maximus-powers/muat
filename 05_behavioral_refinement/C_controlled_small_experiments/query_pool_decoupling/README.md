# Do fresh fit queries improve behavioral transfer?

This controlled follow-up reuses CIFAR-100. At 256 fixed probes, does supervising a receiver on 256 different unlabeled images improve all-image forward KL relative to reusing the probes? The primary contrast is disjoint minus reuse for the depth-eight dual decoder. Lower favors fresh queries. This is a controlled study on one dataset with one training seed.

## Held-out comparison

The prespecified depth-eight dual contrast at 256 probes was **+0.009295 nats** of all-image forward KL for 256 disjoint fit images minus reusing the probes. The descriptive 95% paired task bootstrap interval **[-0.003424, 0.022270]** spans zero. These eight tasks share images and classes. The result gives no clear evidence of a benefit. Separately, validation chose 1,024 probes, 256 disjoint fit queries and k = 4. Its all-image KL was 0.539774.

Each held-out ten-way task has **1,000** in-task official test images for `task_accuracy`, `task_kl` and `task_agreement`. Their union contains **2,000 unique official IDs** from classes 80 to 99. Each task uses **10,000** official rows for `all_kl` and `all_agreement`, including out-of-task images. These are equal task means. KL runs from teacher to receiver.

| Dual | Task accuracy % | Task KL | Task agreement % | All KL | All agreement % |
| --- | --- | --- | --- | --- | --- |
| Disjoint k=8 | 53.475 | 0.774033 | 56.213 | 0.554394 | 49.010 |
| Reuse k=8 | 54.788 | 0.757594 | 57.300 | 0.545099 | 49.741 |
| Selected k=4 | 54.375 | 0.760712 | 57.188 | 0.539774 | 50.206 |

### Fitted versus untrained task accuracy

At depth eight, both fitted decoders beat the untrained covariance initialization in the three 64-probe cells and trailed it in all seven larger-panel cells. Teacher accuracy averaged 85.288%. Training used a traced explicit rollout. [Full tables](results/heldout.md) include every prefix, control, paired difference and exploratory panel. The [start receipt](results/unseal_start_receipt.json) binds the [held-out summary](results/heldout_summary.json) to the [development freeze](results/dev_freeze_manifest.json).

| P | Fit | Initial % | Dual % | Parallel % | Dual all KL |
| --- | --- | --- | --- | --- | --- |
| 64 | 256 | 46.988 | 48.963 | 48.775 | 0.630067 |
| 64 | 4096 | 46.988 | 49.438 | 49.275 | 0.640758 |
| 64 | 24000 | 46.988 | 48.638 | 48.713 | 0.643718 |
| 256 | 256 | 56.350 | 53.475 | 52.900 | 0.554394 |
| 256 | 4096 | 56.350 | 54.663 | 54.713 | 0.546387 |
| 256 | 24000 | 56.350 | 53.688 | 54.038 | 0.549257 |
| 1024 | 256 | 57.575 | 54.488 | 53.963 | 0.539536 |
| 1024 | 4096 | 57.575 | 55.325 | 55.563 | 0.528685 |
| 1024 | 24000 | 57.575 | 56.175 | 55.813 | 0.528803 |
| 256 | 256 reuse | 56.350 | 54.788 | 54.650 | 0.545099 |

## What the first validation run caught

The frozen random `ProbeSetProjector` gave **8.86%-11.04%** depth-eight task accuracy across the original grid. Shuffling the readings barely changed predictions. Uniform chance was 10%. The 256 visual coordinates occupied 96.2% of the 266 inputs. To first order, averaging an additive projection of features and logits retains their separate means. Permuting logits preserves that term. Nonlinear terms can still encode pairing, but the controls found little evidence that the decoder used it. That run also used rank four and just 24 fixed slot assignments. The [original validation report](https://github.com/maximus-powers/muat/blob/1f70a8a80d4034f1325bfd1b30c09092029c3cd8/05_behavioral_refinement/C_controlled_small_experiments/query_pool_decoupling/results/validation.md) remains in Git.

In a development pilot, even the new covariance representation with random decoder initialization and learning rate 0.001 gave 10.70% versus 10.83% shuffled at 1,024 probes and 24,000 fit queries. We therefore initialized both decoders to read corresponding slots and lowered the learning rate to 0.0001. The pilot informed this choice. We report the untrained initialization alongside the fitted models. Multiple changes and repeated validation prevent attributing a gain to any single change.

## Cross-covariance validation

The depth-eight dual model scored 30.42% to 44.51% on the eight unseen validation tasks. Shuffling or swapping readings brought accuracy near 10%. On validation, the untrained covariance initialization scored higher than the trained dual model in every cell (on held-out data, the fitted dual model beat initialization in the three 64-probe cells and trailed in the other seven). The pairing carries signal, while validation gave no evidence that training improved task accuracy over that initialization.

At 256 probes, using 256 fresh fit images changed all-image KL by +0.000148 nats relative to reuse. The descriptive 95% paired task interval was [-0.012067, 0.013353]. We found no clear benefit from fresh queries on this contrast. Selection by lowest disjoint dual all-image KL chose 1,024 probes, 256 fit images and depth four (0.599929 nats).

The table shows depth-eight task accuracy in percent and dual all-image KL in nats. Uniform chance is 10%. The teachers averaged 77.91% validation task accuracy. Their independent screen scores ranged from 71.33% to 80.33%.

| Probes | Fit | Initial | Dual | Parallel | Shuffled | Sibling | Dual all KL |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 256 | 33.87 | 33.26 | 33.32 | 9.14 | 8.34 | 0.735451 |
| 64 | 4096 | 33.87 | 30.42 | 30.52 | 9.13 | 9.19 | 0.738072 |
| 64 | 24000 | 33.87 | 32.20 | 31.61 | 9.80 | 7.95 | 0.733035 |
| 256 | 256 | 40.69 | 39.50 | 40.70 | 7.27 | 8.75 | 0.625301 |
| 256 | 4096 | 40.69 | 39.40 | 39.25 | 7.68 | 10.11 | 0.628820 |
| 256 | 24000 | 40.69 | 39.89 | 39.35 | 7.86 | 9.98 | 0.625849 |
| 1024 | 256 | 46.99 | 44.51 | 43.42 | 10.14 | 9.56 | 0.599964 |
| 1024 | 4096 | 46.99 | 44.43 | 44.44 | 10.45 | 10.57 | 0.601705 |
| 1024 | 24000 | 46.99 | 43.62 | 43.06 | 11.54 | 10.25 | 0.601303 |
| 256 | 256 reuse | 40.69 | 38.33 | 38.55 | 7.28 | 8.90 | 0.625153 |

The [validation tables](results/validation.md) give all prefixes, controls and panel diagnostics. At 256 selected probes the exploratory uniform panel reached 39.89%, committee variance 38.23% and subject prefix KL 36.85%. The last method required 1,024 subject reads.

## Reservation and seal

The runner verifies the original partition digest, rechecks raw development images against its SHA-256 records and preserves every existing task in output-slot order. The 192 training tasks draw on classes 0 through 59, each appearing 32 times. Validation uses eight unseen specialist tasks on classes 60 to 79. Each class appears four times. The unlabeled P and X_fit pools can include pixels from those classes. Development fitting excluded classes 80 to 99. All training rows of classes 80 through 99 stay in the specialist reservation, including inactive duplicates. Their eight tasks were reserved for scoring.

| Allocation | IDs | Use |
| --- | ---: | --- |
| Specialist reservation | 22,976 | 19,952 fit, 3,000 competence, 24 inactive |
| Candidate probes | 1,024 | Ordered prefixes of one shuffled panel |
| Unlabeled fit | 24,000 | Ordered prefixes of a separate shuffled pool |
| Validation | 2,000 | Unseen tasks, all-image and in-task metrics |
| Official test | 10,000 | Raw pixel duplicate hashing with no held-out prediction or selection during development |

The original archive has repeated content. A globally unique 60,000-row hash spec would fail. We prioritize official rows, exclude 10 train copies matching test and 14 later train copies matching earlier train images, and never fit or score with those 24 copies. Two repeated official rows have their own hash spec checked against every usable train row. All official IDs remain. The package hashes raw uint8 CHW rows with its dtype and shape header. Train IDs are zero-based, and official IDs start at 50,000. The ordered reservation lives in `partition.json` on the volume. The manifest binds it by digest.

The shared convolutional stem sees only specialist fit images of classes 0 through 59. Frozen multiscale features feed independently trained ten-way MLPs. The MLPs keep the full standardized multiscale input. The receiver and kernel diagnostic use the top 64 whitened principal components. We fit the mean, eigenvectors and scales only on specialist fit rows with labels below 60 and save them with the stem. Each specialist must score at least 55% on 30 reserved examples per class. Any failure stops the study.

## Comparisons

For each panel, the projector computes `X.T @ (softmax(Y) - 0.1) / len(X)`. Flattening the 64 by 10 matrix gives 640 coordinates and costs zero parameters at every panel size. A slot permutation permutes its columns exactly. Shuffling rows of Y breaks the pairing, though finite samples and nonzero panel means can leave a residual.

Both generators write eight rank-ten residual blocks at width 64 with 128 hidden units. Each has 419,969 active parameters and a 4,810-parameter receiver. At initialization 120 hidden coordinates relay the first twelve PCA rows across ten slots. The block reads these coordinates and writes each slot to its own stream channel. Both arms can learn from all 640 coordinates. The dual model recomputes the current covariance on the probe panel and uses normalized probe states as anchors. The traced rollout checks its loss against the package implementation before training. All eight prefixes receive equal forward KL weight. The ten target logits use zero padding only for the package's width check.

Each arm takes 3,072 AdamW steps, with 16 shuffled passes over 192 teachers. Each step applies the same random ten-slot permutation to both probe and fit logits. Both arms use the same 128 query indices, totaling 393,216 draws per cell. Task and slot schedules match across all ten cells. Query schedules match at each pool size and cover the entire pool by shuffled traversals. Only the reuse control indexes the 256 probe rows directly.

We report task means. In-task accuracy uses ground truth. Agreement uses the teacher's top choice. KL is teacher to receiver in nats. Uniform uses expected random tie breaking. Shuffling breaks feature-logit pairing. The sibling swap supplies the next competent specialist cyclically, with a different task, so it tests dependence on the supplied subject across tasks. The eight tasks share classes and queries. We resample their paired differences 10,000 times. The 95% bootstrap range describes sensitivity to task composition only.

For exploration, one fixed depth-eight decoder trained with 256 probes and 24,000 queries takes panels of size 32 to 256. Uniform and committee panels cost one read per selected probe. The committee uses only the first 24 training specialists. Subject-specific prefix KL compares depths one and four after conditioning on all 1,024 candidates, charged in full. The kernel norm restricts the evaluation feature matrix to the null space of the panel feature matrix. Float64 SVD uses machine epsilon times the larger panel matrix dimension times its largest singular value. A zero norm for a full-rank panel says nothing about nonlinear fidelity.

## Replay and review

To verify the intact scored tree without model weights or datasets, run the offline replay and study checks while preserving all original receipts and summaries:

```sh
python -m tooling.prescale_readiness replay --verify
ruff check 05_behavioral_refinement/C_controlled_small_experiments/query_pool_decoupling
ruff format --check 05_behavioral_refinement/C_controlled_small_experiments/query_pool_decoupling
mypy --strict 05_behavioral_refinement/C_controlled_small_experiments/query_pool_decoupling
pytest -q -p no:cacheprovider 05_behavioral_refinement/C_controlled_small_experiments/query_pool_decoupling
(cd 05_behavioral_refinement/C_controlled_small_experiments/query_pool_decoupling && sha256sum -c SHA256SUMS)
```

For optional development reproduction, extract an isolated pre-score `402b43b12a1aee7d482b8cc1176181c376559117` source archive with an empty `results/` output directory, mount a separate volume containing only the pinned `partition.json` reservation alongside the cached CIFAR-100 train archive on an NVIDIA L4 with the pinned editable package, and run `PYTHONPATH=05_behavioral_refinement/C_controlled_small_experiments python -m query_pool_decoupling.dev_freeze`. Preserve all original receipts, manifests and scored results in the main tree.

The [manifest](results/dev_freeze_manifest.json) records the validation selection, task-level results, provenance, training budgets and artifact digests. The single approved evaluation has been consumed. It writes an exclusive receipt before any held-out fitting and refuses a second attempt in the same checkout. Keep that receipt with the original checkout. Each held-out task has 1,000 official in-task examples drawn from a 2,000-image class union. All-image KL and agreement use 10,000 official rows. No scoring or depth selection on official data occurs in development.
