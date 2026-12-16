# Trust-region repacking and targeted SwiGLU widening

The [open validation report](results/validation_report.md) shows a tradeoff. Repacking all 24 blocks of SmolLM2-1.7B-Instruct without a trust region improved four-choice accuracy by 29.86 percentage points and raised calibration perplexity by 8.06%. Projecting the update reduced that increase to 0.43% and retained a 6.77 point gain. Every fitted arm exceeded the repetition limit. The accuracy selection rule advances Superposition-Net2Wider for contrast C. It solved 25 of 48 problems, the same count as Base. None of these observations supports a confirmatory claim. Stage 2 remains sealed.

## Design

This is a controlled adaptation of the adjacent elastic expansion study at MUAT commit `a9aedb83f3997bebfce64ea65a6f3dd9d82ae387`. It uses the same receiver and a 24-block slice replacement control with a new panel, target bank and optimizer. Its task scores are not directly comparable with that study. The [manifest](results/dev_freeze_manifest.json) pins the full revisions and tensor hashes. SmolLM2 and the Qwen2.5 Math and Coder 7B Instruct teachers are used under their Apache-2.0 model licenses. No weights are distributed here.

The 48 paired families cross eight first operations with six downstream rules and item types. Each has its own seeded draws and nonoverlapping operand slots for 2 probe, 4 fit, 6 validation and 10 reserved pairs. Each pair contributes one single and one downstream decision. Score all four three-digit continuations by causal log probability per UTF-8 byte. The predicted first count enters the second prompt. Report final accuracy even after an incorrect first step, and count both correct separately. These are new instances of familiar arithmetic templates. Shared operations limit the generality of family-level inference.

For each probe prompt, differentiate the gap between the two most likely next-token logits with respect to multiplicative SwiGLU channel masks. Rank a block by the norm of its mean absolute channel sensitivities. This operational proxy measures local sensitivity, without identifying a unique latent feature or proving superposition. The zero-based top six were 23, 19, 11, 10, 12 and 15. The bottom six were 4, 3, 5, 2, 1 and 21. See the [full ordering and update scales](results/training.json).

### Splitting a channel

Let h be SiLU(g x) times (u x), with output column d. Duplicate g and u. Project the least-aligned coordinate axis onto the orthogonal complement of d, normalize and multiply by 0.02 times the norm of d to obtain delta. Store d and delta in sum and difference coordinates. The outgoing columns are d/2 + delta and d/2 - delta. Their joint output is

```text
d (h1 + h2)/2 + delta (h1 - h2) = d h  when h1 = h2 = h.
```

For upstream derivative r, each read gradient is the corresponding derivative of h times the inner product of r with d/2 plus or minus delta. The two deviations from half the parent gradient have opposite signs. They are nonzero for generic inputs and upstream gradients. They can vanish for a zero derivative or an orthogonal r. A zero new output column gives zero new read gradients for every r.

An initial GPU pilot found maximum logit drift 0.4375 when separate matrix shapes rounded identical projections differently. The final implementation reuses the parent preactivation and adds the projection of the row difference. It evaluates the output in the coordinates above. All six modified arms had zero initial drift on the receiver probe. The CPU tests also compare the explicit FP64 columns.

### Fit and projection

Average the two teachers' distributions over four multi-token calculations per fit problem, using 80 times the byte-normalized log likelihood. Math and Coder ranked the correct continuation first on 187 and 188 of 192 fit problems. Minimize consensus KL plus half the gold calculation token CE and the mean single-step and downstream answer CE. Accumulate 12 batches of four problems per update for four updates. Use a matrix-wise RMS normalized step of 0.00012 with FP32 masters.

The 256 most sensitive existing channels per layer are replaceable. Every fit executes the same masked 256 extra channels in each block, including inactive paths and both damped and undamped computations. The 117,568 padded token positions, batch shapes, backward passes and training matrix FLOPs match. This accounting excludes setup, evaluation and line search. Deployment counts BF16 tensor payload after folding replacement rows into the existing slots. Training masters, indices for reconstruction and temporary working memory are excluded. Each growth arm adds 1,536 channels times three 2,048-element BF16 vectors, or 18,874,368 bytes. Uniform uses 64 per block. The other growth arms use 256 per targeted block. Cold zero targets the same blocks as the high-load arm.

For each layer form the uncentered second moment C of general covariance inputs, scaled to unit mean diagonal. In row coordinates, including transposed output columns, solve the local quadratic with metric I + 0.5 C. This damps directions of high energy. For each trusted arm project the proposed step onto the calibration constraint. The scalar primal variable is alpha in [0,1]. Equivalently the shrinkage multiplier is (1-alpha)/alpha for positive alpha. Test the full step, otherwise bisect ten times and retain the measured feasible endpoint with general PPL ratio at most 1.007. The bisection assumes local monotonicity. Quantization can violate it, so recheck the accepted step and the reloaded checkpoint. There is no guarantee on unseen prose.

General prose and technical audits have disjoint covariance, calibration and reserved sources. Calibration general text sets only the projection scale. Technical ratios are descriptive. The small prose panels reuse sentence orderings from one source per condition and cannot establish broad retention. Tests check circular eight-word windows on open sources and bound possible cross-source runs from reserved fragment vocabularies without assembling the reserved passages.

### Frozen decision rules

Use one problem per family and six prose prefixes for greedy generation. Suppress early EOS to measure exactly 256 new tokens per sample. This stress test can induce repetition after a natural stopping point. Score the first explicit integer following the answer marker. For each rollout compute one minus unique four-grams divided by 253, and unique trigrams divided by 254. Average over 54 rollouts. Select the highest overall validation accuracy among the five projected arms, breaking ties by solve rate and then listed order. Selection alone does not pass a gate.

The confirmatory panel has 960 choices in 48 paired families. Resample whole families with replacement 10,000 times with seed 34881, preserving all pairs and arms. Report percentile intervals and require a strictly positive one-sided 99% lower bound for each of five comparisons (Bonferroni at 5%). Each candidate must also retain general PPL at most 1.010 times Base and increase four-gram repetition by at most 0.010. Require both component comparisons for B and for C.

- A compares projected repacking with Base on pooled choice accuracy.
- B compares high-load splitting with cold zero and low-load splitting on pooled choice accuracy.
- C compares the frozen selection with Base on free-form solve rate and downstream final accuracy.

### Verification

Use Python 3.11. From this directory in a clean checkout run

```sh
python -S score_frozen.py
sha256sum -c SHA256SUMS
sha256sum -c stage2_scorer/SHA256SUMS_STAGE2
ruff check .
ruff format --check .
mypy --strict .
pytest -q
```

The synthetic replay test uses a temporary directory without Git or the volume. Development used Modal 1.7.0 in environment `main`. The original sequence on empty study storage was `python develop.py cache`, then `teachers` and `validate` with the same driver. The frozen run used teacher call `fc-01MA0JZC0GXZS4Y36NER4HNQC4` and validation call `fc-01MA0K5QNAQYREZ6MM6WHCBB1C`. Existing fits are protected from replacement. The durability script performs a separate scratch write, fresh read, deletion and fresh absence check. Only a new review should rebuild the binding with `python freeze.py`.

For the CPU check supply the independently recorded binding digest.

```sh
python -m stage2_scorer.evaluate_heldout preflight --approved-binding "$BINDING_SHA256"
```

The CPU function mounts the volume read-only. It checks the source trees, checkpoint hashes, tensor shapes and all offline tokenizers and configs. This grants no scoring authority. Scoring requires separate human approval covering the binding and a public authorization reference. The reference format records the decision and cannot authenticate it. A single L40S input reserves a Dict entry and an exclusive lock before any protected rendering. Any attempted reservation spends the run. Never clear or retry claims. Only the read-only export path may recover a completed transfer. Verify an authorized export with `python -S score_frozen.py replay --verify`.
