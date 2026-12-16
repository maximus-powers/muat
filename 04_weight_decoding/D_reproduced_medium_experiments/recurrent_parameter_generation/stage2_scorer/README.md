# Recurrent parameter generation on held-out tasks

Behavioral supervision increased forward KL on all eight canonical tasks. Over the 10,000 official test images, the adapted RPG model scored **1.559581 nats with behavioral KL and 1.108823 with noise MSE**. The paired difference was **+0.450758 nats** with a descriptive 95% interval of **[+0.414482, +0.492653]**. Lower is better. Both models scored worse than uniform predictions (0.955433 nats). This result concerns the [adapted CIFAR-100 study](../README.md), which reuses the C2 CIFAR-100 benchmark partition.

The [full tables](../results/heldout.md) cover all 177 rows, including sibling swaps and shuffled probes. The [JSON summary](../results/heldout_summary.json) preserves each task and draw. The [start receipt](../results/unseal_start_receipt.json) records the human plan authorization separately from scientific review. The single scoring attempt is complete. Do not run the scorer again.

## Held-out forward KL in nats

These means use original observations and all 10,000 images. The permuted RPG rows use refitted generators. The full tables also show unchanged canonical generators on the permuted teachers.

| Method | Canonical | Permuted | Cross-architecture |
|---|---:|---:|---:|
| RPG noise MSE | 1.108823 | 1.104280 | 1.096085 |
| RPG behavioral KL | 1.559581 | 1.792630 | 1.539743 |
| Uniform | 0.955433 | 0.955433 | 0.945177 |
| One-shot parallel | 0.659033 | 0.659033 | 0.684692 |
| Untrained covariance | 0.522516 | 0.522516 | 0.568781 |
| Probe AdamW, 128 steps | 0.213318 | 0.213318 | 0.402615 |
| Ridge refiner, depth 2 | 0.205630 | 0.205634 | 0.347978 |
| Ridge with dual correction, depth 2 | 0.206000 | 0.205541 | 0.347581 |
| One-step ridge | 0.177657 | 0.177657 | 0.326593 |

One-step ridge had the lowest mean KL in each regime. Both depth-two refiners beat 128-step AdamW in all three regimes. These comparisons are secondary. Development validation fixed the budgets before scoring. On canonical validation, 128-step AdamW had beaten both depth-two refiners.

## Verify the recorded results

Run these checks from the parent experiment directory with the editable package installed on the pinned L4. The original standalone freeze check rejects any scored checkout. For development replay the test presents the frozen verifier with a temporary view of the 28 original files. The recorded-score test checks the receipt, all denominators and the exact paired statistic directly from the saved draws.

```sh
export PYTHONPATH="$PWD/..:$PWD/../../C_controlled_small_experiments"
export OMP_NUM_THREADS=1
sha256sum -c SHA256SUMS
(cd stage2_scorer && sha256sum -c SHA256SUMS_STAGE2)
ruff check .
ruff format --check .
mypy --strict .
pytest -q
```

The live test seeks directly to the audited development images in the train file, verifies their row hashes and reconstructs the frozen class blocks. The held-out archive reader and claim writer are disabled for that test. It checks both screen statistics, the four restored RPG models and their normalization statistics, and the saved control networks. The manifest stores draw-by-task validation KL and prediction metrics. It contains no raw logits. Teacher weights must be bit-identical. Development prediction metrics replay within tolerance (`rtol=1e-5, atol=1e-6`) across every regime and control. Integer disagreement counts must match exactly. Timing and cost records are excluded. Synthetic tests use temporary directories, Gaussian features and synthetic task maps.

## Authorization and failure behavior

The operator verified the existing human decision before dispatch. The scorer checked the format of the reference and recorded it alongside the checkout, freeze, binding and scorer digests.

The scorer checks the frozen files, [binding](scorer_binding.json), committed scorer, runtime, selections and both published torchvision MD5 values before claiming. It verifies the train file digest and replays development before taking the exclusive lock. The official test file stays closed until both receipts exist and all specialist screens pass. Its actual MD5 is checked immediately before decoding, followed by all 10,000 row hashes.

Use the same mounted claim directory across checkouts. Under an exclusive lock, the scorer creates and syncs the durable claim in `/vol/refinement_state/unseal_claims/` first, then the checkout receipt in `../results/unseal_start_receipt.json`. Each creation is exclusive. A failure between writes consumes the attempt. Preserve every partial file. There are no retries or substitute teachers.

## Reading the results

The partition names the eight test maps `heldout`. Their slot order is preserved. Each specialist uses the first 115 reserved fit rows and 30 disjoint screen rows per class. Seeds 312 and 842 share tasks and rows. Both architectures must reach at least 55% accuracy and 1.9 nats of predicted-slot entropy on every task. The permuted regime compares refits with unchanged canonical generators on the same function-preserving permutations.

The JSON summary retains every arm under original, sibling-swap and shuffled observations. Each metric has two ordered rows for seeds 171 and 247 and eight columns for tasks. Deterministic values repeat across rows with zero stochastic draws. Follow rates condition on in-task sibling disagreements.

A ten-way classifier has a slot for each of its ten task labels. Classification accuracy is defined only on the 1,000 in-task official test images per task. Half the labels in the 2,000-ID unseen-class union and 90% of labels across all 10,000 images have no output slot for that task. Forward KL and top-1 agreement compare predictions with the teacher in the same ten slots on every image.

| Official test images | Classification accuracy | Forward KL | Top-1 teacher agreement |
|---|---|---|---|
| 1,000 in task | Reported | Reported | Reported |
| 2,000 unseen-class union | N/A | Reported | Reported |
| 10,000 all images | N/A | Reported | Reported |

Uniform ties use expected chance. Profile R squared standardizes maximum softmax confidence across all images separately for each subject and draw using population standard deviation. Rows at or below 1e-8 standard deviation and empty disagreement sets are flagged with nulls and omitted from means.

The sole primary contrast is canonical behavioral minus noise KL over all 10,000 images with original observations. Negative favors behavioral loss. The frozen statistic averages paired draws within task, then tasks equally. The 10,000-draw paired bootstrap resamples tasks with seed 181. Its percentile interval is descriptive because the tasks overlap in classes and images. The Markdown report summarizes the JSON without selecting any new budget.
