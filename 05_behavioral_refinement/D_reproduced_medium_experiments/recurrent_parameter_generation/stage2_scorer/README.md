# Single-use scoring for recurrent parameter generation

This directory adds a separately pinned scorer to the [development study](../README.md). The development freeze remains sealed. Scientific review and explicit human permission to score are separate decisions.

Canonical validation ranked one-step ridge (0.227575), 128-step AdamW (0.239529), then the depth-two ridge refiners (0.254406 and 0.254598); both depth-two refiners beat 128-step AdamW on cross-architecture validation (0.416847 and 0.416800 versus 0.466313) only. Validation and held-out claims remain separate.

## Safe preflight

From the parent experiment directory with the editable package installed on the pinned L4, run

```sh
export PYTHONPATH="$PWD/..:$PWD/../../C_controlled_small_experiments"
export OMP_NUM_THREADS=1
sha256sum -c SHA256SUMS
(cd stage2_scorer && sha256sum -c SHA256SUMS_STAGE2)
python -m recurrent_parameter_generation.score_frozen
ruff check .
ruff format --check .
mypy --strict .
pytest -q
```

The live test seeks directly to the audited development images in the train file, verifies their row hashes and reconstructs the frozen class blocks. The held-out archive reader and claim writer are disabled for that test. It checks teacher weights bit for bit, both screen statistics, the four restored RPG models and their normalization statistics, and the saved control networks. The manifest stores draw-by-task validation KL and prediction metrics. It contains no raw logits. Replay compares every saved prediction metric and disagreement count across all regimes and controls with relative tolerance 1e-5 and absolute tolerance 1e-6. Timing and cost records are excluded. Synthetic tests use temporary directories, Gaussian features and synthetic task maps.

## Authorization and failure behavior

The scoring entry point is `recurrent_parameter_generation.stage2_scorer.evaluate_heldout`. It requires both `--freeze-sha256 0ef375ceb3fb384e39918a7e0e1de35d91a5266fab0c9cdcbc01a7cbea5d1850` and `--human-authorization-ref human:<session-reference>`. The operator must verify that the reference identifies an existing human decision explicitly authorizing this freeze. The argument records the reference and checks its form. It cannot authenticate a session.

The scorer checks the frozen files, [binding](scorer_binding.json), committed scorer, runtime, selections and both published torchvision MD5 values before claiming. It verifies the train file digest and replays development before taking the exclusive lock. The official test file stays closed until both receipts exist and all specialist screens pass. Its actual MD5 is checked immediately before decoding, followed by all 10,000 row hashes.

Use the same mounted claim directory across checkouts. Under an exclusive lock, the scorer creates and syncs the durable claim in `/vol/refinement_state/unseal_claims/` first, then the checkout receipt in `../results/unseal_start_receipt.json`. Each creation is exclusive. A failure between writes consumes the attempt. Preserve every partial file. There are no retries or substitute teachers.

## Reading the results

The partition names the eight test maps `heldout`. Their slot order is preserved. Each specialist uses the first 115 reserved fit rows and 30 disjoint screen rows per class. Seeds 312 and 842 share tasks and rows. Both architectures must reach at least 55% accuracy and 1.9 nats of predicted-slot entropy on every task. The permuted regime compares refits with unchanged canonical generators on the same function-preserving permutations.

The JSON summary retains every arm under original, sibling-swap and shuffled observations. Each metric has two ordered rows for seeds 171 and 247 and eight columns for tasks. Deterministic values repeat across rows with zero stochastic draws. In-task accuracy, forward KL and agreement cover 1,000 images per task. Follow rates condition on in-task sibling disagreements. KL and agreement also cover the 2,000 unseen-class IDs and all 10,000 official IDs separately. Uniform ties use expected chance. Profile R squared standardizes maximum softmax confidence across all images separately for each subject and draw using population standard deviation. Rows at or below 1e-8 standard deviation and empty disagreement sets are flagged with nulls and omitted from means.

The sole primary contrast is canonical behavioral minus noise KL over all 10,000 images with original observations. Negative favors behavioral loss. The frozen statistic averages paired draws within task, then tasks equally. Its percentile interval uses 10,000 task resamples with seed 181. Shared classes and images make the interval descriptive. The Markdown report summarizes the JSON without selecting any new budget.
