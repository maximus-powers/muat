# Do fresh fit queries improve behavioral transfer?

This controlled follow-up reuses CIFAR-100. At 256 fixed probes, does supervising a receiver on 256 different unlabeled images improve validation KL relative to reusing the probes? The primary contrast is disjoint minus reuse for the depth-eight dual decoder. Lower favors fresh queries. This is a development study on one dataset with one training seed.

## Validation finding

At 256 probes and depth eight, disjoint supervision reduced all-image KL from 0.971378 to 0.964042 nats. The paired change was -0.007336, with a descriptive task bootstrap range of [-0.015292, -0.001128]. In-task accuracy fell from 10.59% to 9.87%. Shuffling the probe readings gave 0.964089 nats in the disjoint arm, and another competent specialist gave 0.964021.

Validation selected 1,024 probes, 24,000 fit queries and depth eight. Its all-image KL of 0.956005 exceeded the uniform baseline of 0.954962. Its task accuracy was 10.66% versus 78.11% for the teachers. The paired KL improvement provides little evidence of useful subject-specific transfer. See [all validation rows](results/validation.md) for both decoder arms, all prefixes, controls and panel diagnostics.

## Reservation and seal

Before any fitting, the runner saves a deterministic partition, global image IDs, raw SHA-256 hashes and class lists in output-slot order. Each class appears in four tasks. The 24 training tasks draw on classes 0 through 59. Eight validation tasks draw on 60 through 79. All training rows of classes 80 through 99 stay in the specialist reservation, including inactive duplicates. Their eight tasks remain sealed.

| Allocation | IDs | Use |
| --- | ---: | --- |
| Specialist reservation | 22,976 | 19,952 fit, 3,000 competence, 24 inactive |
| Candidate probes | 1,024 | Ordered prefixes of one shuffled panel |
| Unlabeled fit | 24,000 | Ordered prefixes of a separate shuffled pool |
| Validation | 2,000 | Unseen tasks, all-image and in-task metrics |
| Official test | 10,000 | Raw pixel hash binding only during development |

The original archive has repeated content. A globally unique 60,000-row hash spec would fail. We prioritize official rows, exclude 10 train copies matching test and 14 later train copies matching earlier train images, and never fit or score with those 24 copies. Two repeated official rows have their own hash spec checked against every usable train row. All official IDs remain. The package hashes raw uint8 CHW rows with its dtype and shape header. Train IDs are zero-based, and official IDs start at 50,000. The ordered reservation lives in `partition.json` on the volume. The manifest binds it by digest.

The shared convolutional stem sees only specialist fit images of classes 0 through 59. Frozen multiscale features feed independently trained ten-way MLPs. The receiver and kernel diagnostic use the first 256 coordinates, standardized using only the stem training set. Each specialist must score at least 55% on 30 reserved examples per class. Any failure stops the study.

## Comparisons

Both generators write eight rank-four residual blocks at width 32. Each receives a 256-dimensional mean of a frozen two-layer SiLU projection of feature and logit pairs. The dual model recomputes the current summary on every panel row with that same projector and uses normalized probe states as anchors. A panel adapter exposes a single pooled observation to the package while retaining individual rows for the recurrence. Padded fit targets carry ten logits, with only those ten columns used for KL. All eight prefixes receive equal forward KL weight in both arms.

Each arm sees the same 120 episodes, five shuffled passes over the 24 teachers and 512 draws per episode. Shuffled pool traversals cover every image at least once. A preliminary sampling check with replacement missed some images in the largest pool. We switched to full traversals before validation. The sole reuse control indexes the real 256 probe rows directly and trains on an explicit rollout outside the disjoint API.

We report task means. In-task accuracy uses ground truth. Agreement uses the teacher's top choice. KL is teacher to receiver in nats. Uniform uses expected random tie breaking. Shuffling breaks feature-logit pairing. The sibling swap supplies the next competent specialist cyclically, with a different task, so it tests dependence on the supplied subject across tasks. The eight tasks share classes and queries. We resample their paired differences 10,000 times. The 95% bootstrap range describes sensitivity to task composition only.

For exploration, one fixed depth-eight decoder trained with 256 probes and 24,000 queries takes panels of size 32 to 256. Uniform and committee panels cost one read per selected probe. The committee uses only the 24 training specialists. Subject-specific prefix KL compares depths one and four after conditioning on all 1,024 candidates, charged in full. The kernel norm restricts the evaluation feature matrix to the null space of the panel feature matrix. Float64 SVD uses machine epsilon times the larger panel matrix dimension times its largest singular value. A zero norm for a full-rank panel says nothing about nonlinear fidelity.

## Replay and review

Use the pinned editable package, cached CIFAR archive and an L4. Run from the parent experiment directory in a fresh checkout with a separate, empty state volume. The original volume at `/vol/refinement_state/query_pool_decoupling/` holds the reservation, development features, response tables and paired model checkpoints. Preserve it for the approved scoring run.

```sh
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 PATH=/workspace/.venv/bin:/usr/local/bin:$PATH
python -m query_pool_decoupling.dev_freeze
ruff check query_pool_decoupling
ruff format --check query_pool_decoupling
mypy --strict query_pool_decoupling
pytest -q -p no:cacheprovider query_pool_decoupling
(cd query_pool_decoupling && sha256sum -c SHA256SUMS)
```

The [manifest](results/dev_freeze_manifest.json) records the validation selection, task-level results, provenance, training budgets and artifact digests. Only after independent approval may the separate scorer accept the approved digest. It writes an exclusive receipt before any held-out fitting and refuses a second attempt in the same checkout. Keep that receipt with the original checkout. Each held-out task has 1,000 official in-task examples drawn from a 2,000-image class union. All-image KL and agreement use 10,000 official rows. No scoring or depth selection on official data occurs in development.
