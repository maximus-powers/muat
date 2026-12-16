# Do fresh fit queries improve behavioral transfer?

This controlled follow-up reuses CIFAR-100. At 256 fixed probes, does supervising a receiver on 256 different unlabeled images improve validation KL relative to reusing the probes? The primary contrast is disjoint minus reuse for the depth-eight dual decoder. Lower favors fresh queries. This is a development study on one dataset with one training seed.

## What the first validation run caught

The frozen random `ProbeSetProjector` gave **8.86%-11.04%** depth-eight task accuracy across the original grid. Shuffling the readings barely changed predictions. Uniform chance was 10%. The 256 visual coordinates occupied 96.2% of the 266 inputs. To first order, averaging an additive projection of features and logits retains their separate means. Permuting logits preserves that term. Nonlinear terms can still encode pairing, but the controls found little evidence that the decoder used it. That run also used rank four and just 24 fixed slot assignments. The [original validation report](https://github.com/maximus-powers/muat/blob/1f70a8a80d4034f1325bfd1b30c09092029c3cd8/05_behavioral_refinement/C_controlled_small_experiments/query_pool_decoupling/results/validation.md) remains in Git.

In a development pilot, even the new covariance representation with random decoder initialization and learning rate 0.001 gave 10.70% versus 10.83% shuffled at 1,024 probes and 24,000 fit queries. We therefore initialized both decoders to read corresponding slots and lowered the learning rate to 0.0001. The pilot informed this choice. We report the untrained initialization alongside the fitted models. Multiple changes and repeated validation prevent attributing a gain to any single change.

## Cross-covariance validation

The depth-eight dual model scored 30.42% to 44.51% on the eight unseen validation tasks. Shuffling or swapping readings brought accuracy near 10%. The untrained covariance initialization scored higher than the trained dual model in every cell. The pairing carries signal, but this study gives no evidence that training improved task accuracy over that initialization.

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

The runner verifies the original partition digest, rechecks raw development images against its SHA-256 records and preserves every existing task in output-slot order. The 192 training tasks draw on classes 0 through 59, each appearing 32 times. Eight validation tasks draw on 60 through 79, each appearing four times. All training rows of classes 80 through 99 stay in the specialist reservation, including inactive duplicates. Their eight tasks remain sealed.

| Allocation | IDs | Use |
| --- | ---: | --- |
| Specialist reservation | 22,976 | 19,952 fit, 3,000 competence, 24 inactive |
| Candidate probes | 1,024 | Ordered prefixes of one shuffled panel |
| Unlabeled fit | 24,000 | Ordered prefixes of a separate shuffled pool |
| Validation | 2,000 | Unseen tasks, all-image and in-task metrics |
| Official test | 10,000 | Original hash binding reused without opening the test file |

The original archive has repeated content. A globally unique 60,000-row hash spec would fail. We prioritize official rows, exclude 10 train copies matching test and 14 later train copies matching earlier train images, and never fit or score with those 24 copies. Two repeated official rows have their own hash spec checked against every usable train row. All official IDs remain. The package hashes raw uint8 CHW rows with its dtype and shape header. Train IDs are zero-based, and official IDs start at 50,000. The ordered reservation lives in `partition.json` on the volume. The manifest binds it by digest.

The shared convolutional stem sees only specialist fit images of classes 0 through 59. Frozen multiscale features feed independently trained ten-way MLPs. The MLPs keep the full standardized multiscale input. The receiver and kernel diagnostic use the top 64 whitened principal components. We fit the mean, eigenvectors and scales only on specialist fit rows with labels below 60 and save them with the stem. Each specialist must score at least 55% on 30 reserved examples per class. Any failure stops the study.

## Comparisons

For each panel, the projector computes `X.T @ (softmax(Y) - 0.1) / len(X)`. Flattening the 64 by 10 matrix gives 640 coordinates and costs zero parameters at every panel size. A slot permutation permutes its columns exactly. Shuffling rows of Y breaks the pairing, though finite samples and nonzero panel means can leave a residual.

Both generators write eight rank-ten residual blocks at width 64 with 128 hidden units. Each has 419,969 active parameters and a 4,810-parameter receiver. At initialization 120 hidden coordinates relay the first twelve PCA rows across ten slots. The block reads these coordinates and writes each slot to its own stream channel. Both arms can learn from all 640 coordinates. The dual model recomputes the current covariance on the probe panel and uses normalized probe states as anchors. The traced rollout checks its loss against the package implementation before training. All eight prefixes receive equal forward KL weight. The ten target logits use zero padding only for the package's width check.

Each arm takes 3,072 AdamW steps, with 16 shuffled passes over 192 teachers. Each step applies the same random ten-slot permutation to both probe and fit logits. Both arms use the same 128 query indices, totaling 393,216 draws per cell. Task and slot schedules match across all ten cells. Query schedules match at each pool size and cover the entire pool by shuffled traversals. Only the reuse control indexes the 256 probe rows directly.

We report task means. In-task accuracy uses ground truth. Agreement uses the teacher's top choice. KL is teacher to receiver in nats. Uniform uses expected random tie breaking. Shuffling breaks feature-logit pairing. The sibling swap supplies the next competent specialist cyclically, with a different task, so it tests dependence on the supplied subject across tasks. The eight tasks share classes and queries. We resample their paired differences 10,000 times. The 95% bootstrap range describes sensitivity to task composition only.

For exploration, one fixed depth-eight decoder trained with 256 probes and 24,000 queries takes panels of size 32 to 256. Uniform and committee panels cost one read per selected probe. The committee uses only the first 24 training specialists. Subject-specific prefix KL compares depths one and four after conditioning on all 1,024 candidates, charged in full. The kernel norm restricts the evaluation feature matrix to the null space of the panel feature matrix. Float64 SVD uses machine epsilon times the larger panel matrix dimension times its largest singular value. A zero norm for a full-rank panel says nothing about nonlinear fidelity.

## Replay and review

Use the pinned editable package, cached CIFAR train archive and an L4. Run from the parent experiment directory in a disposable checkout with the prior reservation mounted at `/vol/refinement_state/query_pool_decoupling/partition.json`. Use a separate volume for replay. The new checkpoints and expanded task list live under `cross_covariance/` beside the original reservation. Preserve the frozen results and volume. For a replay, omit only the copied development manifest from the disposable checkout. Never remove a scoring receipt.

```sh
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PATH=/workspace/.venv/bin:/usr/local/bin:$PATH
python -m query_pool_decoupling.dev_freeze
ruff check query_pool_decoupling
ruff format --check query_pool_decoupling
mypy --strict query_pool_decoupling
pytest -q -p no:cacheprovider query_pool_decoupling
(cd query_pool_decoupling && sha256sum -c SHA256SUMS)
```

The [manifest](results/dev_freeze_manifest.json) records the validation selection, task-level results, provenance, training budgets and artifact digests. Only after independent approval may the separate scorer accept the approved digest. It writes an exclusive receipt before any held-out fitting and refuses a second attempt in the same checkout. Keep that receipt with the original checkout. Each held-out task has 1,000 official in-task examples drawn from a 2,000-image class union. All-image KL and agreement use 10,000 official rows. No scoring or depth selection on official data occurs in development.
