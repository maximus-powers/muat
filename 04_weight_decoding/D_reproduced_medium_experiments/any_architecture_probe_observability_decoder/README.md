# Can one behavioral decoder compile and edit different transformers?

**Stage 2 is sealed.** The [first same-shape fit](results/same_shape/validation_report.md) recovered 9 of 16 source identities in the unseen shape. Random weights with the same analytic readout recovered 13. All 16 pooled continuations collapsed. We then tested one fit-only refinement on the same validation split. This is a controlled synthetic study of Meta Universal Approximation Theory. It establishes no theorem or general fluency claim.

Only the revised numerical and distance gate passed. All 16 refined rollouts cleared the diversity screen, but the unseen assignment dropped to 5 of 16. Matched fingerprints reduced scarce KL from 0.855354 to 0.774433 before polish. The upper bound on the paired difference was -0.030128. After polish, matched and cycled KL were 1.017695 and 1.017475. The effect did not survive the solve. Gauge transport reduced donor KL relative to the raw edit with an upper bound of -0.003042. Original-domain retention remained uncertain. These results support an effect of conditioning and transport on specific open measures. They do not demonstrate a successful general compiler.

See the [validation table](results/validation_report.md), [per-subject records and cost matrices](results/validation_paired_vectors.json), [decision summary](results/validation_summary.json) and [development manifest](results/dev_freeze_manifest.json). This is an original experiment. The controls were trained here and there is no published score for this protocol.

## Subjects and observations

A structure lists layers, residual width, feed-forward width, query heads, KV heads and vocabulary size. All subjects are causal bias-free transformers with interleaved RoPE, pre-RMSNorm, SwiGLU and untied readout. Each inventory starts with the 256 bytes. Larger inventories add distinct seeded lists of ranked lowercase letter pairs. No merge can cross the final equals sign of a query. Summing next-token mass by first byte gives the exact next-byte distribution there. This boundary construction does not solve healing inside an arbitrary merge.

| Population | Structures | Fit | Open evaluation |
|---|---|---:|---:|
| Pooled | (2,64,192,2,2,256), (3,96,256,4,2,384), (4,128,384,4,4,512), (6,96,288,3,1,256), (4,160,480,4,2,640) | 40 each | 16 foreign donors total |
| Scarce | (5,128,320,4,2,448) | 6 | 16 users |
| Open output | (3,112,304,7,1,416) | 0 | 16 compilations, no native teachers |
| Reserved output | (7,144,400,6,3,576) | 0 | 0 |

Each seed gets 420 AdamW updates from scratch. A batch pairs 32 prose prefixes with 24 specialist and eight mixed tasks. The task loss has coefficient 0.45. The eight verifiable rules are sum and product modulo ten, larger and smaller digit, absolute difference, parity, greater than and equality. The scarce fit set covers the first six. Roles 1-3 train teachers, 4 supplies 128 fingerprint queries, 5 estimates general covariance, 6-7 supervise decoder behavior, 8 supplies 128 disjoint polish queries, 10-11 score open tasks and prose. Roles 20-21 are reserved. Query IDs and seed blocks separate the panels. The underlying rules and templates recur. Prose uses short procedural English sentences and the NLL audit evaluates longer continuations than the 32-token training horizon. Full prompt texts differ across training and open prose evaluation.

## Exact coordinates in real arithmetic

Fold every RMS gain into its consumers. Materialize the effective final head separately even if the original head is tied. At the last position of 384 common byte probes, average the residual states from the embedding and both sublayers of every block. Multiply the transpose by the first d columns of a fixed row-shuffled orthonormal cosine basis. The columns tie in incremental log determinant, with order fixed by frequency. Left rotation of this square observation matrix follows residual rotation exactly. No identity regularizer enters it. A positive-diagonal QR removes reflections as well as rotations.

Within each KV group, the value-response QR rotates all associated output blocks. Every adjacent key plane uses the same angle and reciprocal scale as its query group, with opposite scale exponents. SwiGLU up and down norms are balanced and probe signs fixed. Gate rows receive no scale. We order neurons, KV groups and queries by invariant probe energies. The inverse stores frames, gains, angles, scales and permutations. The chart requires full rank, nonzero anchors and gains, and distinct sorting energies for a unique order. Finite precision and near ties can break numerical invariance.

The original FP32 computation on trained models exceeded the 1e-5 limit at 4.971e-5. A [separate precision diagnostic](results/precision.json) computed the section in FP64 and rounded the weights once to FP32. The maximum was 2.003e-5 under FP32 execution and 1.827e-6 when both rounded models ran in FP64. All 32 original teacher samples passed the simple rollout check. The revised section uses FP64 throughout the transform and inverse. The two FP32 checks below separate storage error from execution error. This change to the decision rule followed the open diagnostic. We preserve the original threshold and result in the first report.

## Compiler and controls

The input averages byte probabilities over 16 probes per rule. A learned deviation from the fit mean conditions a six-coordinate architecture embedding. The byte GRU can emit embedding and head rows from arbitrary nonempty token byte strings. Width uses the first d of 192 modes. A Fourier depth MLP conditions each midpoint and output projections scale by inverse depth. Sobol directions and quantiles index neurons, KV groups, query slots and head coordinates. The generator requires integral KV groups and even head width.

Three networks share initialization, 1,648 updates, AdamW and cosine decay. The pooled and six-subject fits use canonical targets, ten log-Sinkhorn iterations on neuron and grouped head sets, normalized state transport, direct row losses and byte KL. The raw arm uses native targets and index-wise loss. The shared prior sets the fingerprint deviation to zero. The shuffled arm cycles fingerprints by one subject. The unseen controls use independent random weights, the closest fit shape by relative squared coordinate distance with closest fingerprint and byte-matched padding, or the learned shape prior at zero fingerprint deviation. The first study used an empirical average over fit fingerprints for the latter control. Every comparison uses true target polish. The solve lifts byte log residuals to token rows and uses the package DampedMetric with general covariance damping 0.1 and ridge 12.

The weight-only ablation omits all KL and state losses. The first pooled fit already included same-structure KL. The refined generator freezes its unconditioned output, adds trainable depth-interpolated matrices and byte endpoint rows, and adds a centered, width-scaled fingerprint residual with zero-initialized output projection. At initialization this exactly matches the unconditioned shape prior. The pooled and raw refinements each take 1,648 further updates across different fit structures. The scarce control takes the same budget within its sole shape. The ablations separate weight regression from the same-shape objective. The refinement also changes capacity and compute, so the total difference cannot isolate the cross-shape loss.

For each donor, draw a different fit structure uniformly and a base in a different domain. Use 64 task contexts, 24 prose prefixes aligned at a trailing space and 24 native prose sequences. The loss adds task KL, native next-token cross entropy, 0.25 times prose KL, 0.05 times particle matching and 0.2 times edit loss. Edit loss adds donor-rule KL to three times the sum of retained task and prose KL. Gradients pass through gauge inversion during fitting. The raw control uses native coordinates and index-wise matching. The [pairs](results/cross.json) identify every base and donor. The correct-versus-cycled fingerprint intervention holds polish inputs fixed and reports both before and after KL. This is a development diagnostic, separate from the four gates.

For editing, subtract the two unpolished decoder outputs at the user's shape and cap each matrix change at 1.5 percent of its Frobenius norm. Keep gains fixed. Invert the user's gauge and apply covariance polish with ridge 80 and a 2.5 percent head cap. Zero differential bypasses all arithmetic. The raw edit uses the same caps without transport. Replacement compiles the donor directly at the user's shape. Nonzero tied-model edits remain exploratory because retying also changes the embedding.

## Frozen decisions

Every condition in each gate must hold. Confirmation pairs 32 new scarce users with 32 foreign teachers from the five pooled structures, rotated by three domains. No reserved output teacher is fit. The single-use scorer constructs this panel only after authorization and an atomic claim. There are no retries or replacements.

1. Maximum logit change on the first 16 test prompts must be below 5e-5 for FP32 execution, 2e-6 for FP32 weights executed in FP64, and 1e-12 for FP64 weights and execution. FP64 inverse error must be below 1e-12. Compare full canonical and raw weight distances on disjoint same-domain scarce seed pairs.
2. On 192 new prompts, pooled forward byte KL must beat native, raw, prior and shuffled controls.
3. On the same prompts, unseen pooled KL and Hungarian identity recovery must beat all three controls. Require significant fixed-point enrichment, prose NLL ratio below 1.02 relative to donors, and printable 32-token greedy continuations with at least eight distinct tokens for every subject.
4. Require exact zero-edit identity and no collateral drift. Aligned donor KL must beat the user and raw edit on 96 donor-rule queries. Correct answer accuracy must improve over the user. General and original-rule NLL ratios must each stay below 1.02 and both NLLs must beat replacement.

Use 10,000 paired percentile resamples with seed 87971 and one-sided family alpha 0.05 divided by 20. The 16 bounded contrasts require strict upper bounds below zero or the stated tolerance. Four assignment tests use the same 0.0025 cutoff. The fixed-point tail counts all permutations by derangements. Paired comparisons enumerate the binomial tail under exchangeable correctness on discordant rows. Subjects share prompts, and one-to-one matching couples correctness across rows. Interpret those paired p-values conditional on the exchangeability assumption. Assignment and bootstrap sums use integer units of 1e-12 to avoid platform-dependent numerical libraries. The full assignment costs are archived by student row, in donor order.

## Reproduction and verification

Use Python 3.12 and Modal 1.7.0 with the repository's three packages installed. Run the teachers and fit jobs of `develop.py`, then the weights and transfer jobs of `refine.py`, then the validate job of `develop.py`. The earlier same-shape evaluation is preserved as a separate record. Run these only with isolated empty storage. Existing checkpoints are exclusive writes. The precision job is a separate open diagnostic. The scratch job uses four fresh CPU calls and removes its unique file. The freeze binds 238 teacher and seven generator checkpoints under the study directory on muat-refinement-vol. No weights are in Git.

Run the following from this directory. The replay test constructs disposable synthetic records in a Git-free copy. The mounted preflight imports and hashes all four package trees, checks every checkpoint and reads the claim, lock and output status. It creates no confirmation subjects.

```sh
python -S score_frozen.py
sha256sum -c SHA256SUMS
sha256sum -c stage2_scorer/SHA256SUMS_STAGE2
ruff check .
ruff format --check .
mypy --strict .
pytest -q
python -m modal run stage2_scorer/evaluate_heldout.py --job preflight
```

A separately authorized export can be verified offline with `python -S score_frozen.py replay --verify`. Checksums establish consistency with the bound sources and archived measurements. They cannot authenticate an independently fabricated export.
