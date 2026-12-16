# Can a standalone receiver combine specialists or extrapolate to a deeper teacher?

[Development tables](results/validation.md) give every validation comparison. The [freeze manifest](results/dev_freeze_manifest.json) binds the source, [configuration](configs/study_config.json), canonical splits, choices and checkpoint hashes. The one-use evaluation is complete.

The eight-block receiver had higher validation loss than its one-block prefix and the probability mixture in both cohorts. It regressed against all four home specialists. Fresh-query distillation helped, but lost most of the reversal behavior. Passing the uniform gate alone is weak evidence for algorithmic competence. Addition and parity losses were close to uniform over the valid answer alphabets. These observations concern this training budget and this fixed encoder.

## Held-out results

The [start receipt](results/unseal_start_receipt.json) binds the [held-out summary](results/heldout_summary.json) to the [development freeze](results/dev_freeze_manifest.json). The [complete tables](results/heldout.md) include all baselines, prefixes and individual depth seeds. Before scoring, the run at `402b43b12a1aee7d482b8cc1176181c376559117` reported `112 passed in 14.81s` with receipts verified absent. Tests now verify the recorded bindings.

### A. Specialist synthesis

All four S_test cohorts passed the validation gate. A loss below ln(64) - 0.25 = 3.909 can pass near valid-alphabet chance for modular_addition (ln(10) = 2.303) and parity_chain (ln(2) = 0.693). Home losses on those domains stayed close to those values. Validation chose each home specialist for its own domain.

Depth-eight dual macro byte NLL averaged **2.400765** versus **2.426416** for parallel and **1.653866** for the probability mixture. Dual at depth one averaged 2.337370. The depth-eight dual receiver regressed on all 16 domain-cohort pairs. It achieved no Pareto gain. Direct distillation with extra queries reached 1.606332 but still regressed on all 16.

Each domain cell shows byte NLL / four-byte exact accuracy (%) / regret against its home specialist. Positive regret counts as a regression. Sum and macro refer to the four losses.

| Seed | Arm | Addition | Dyck | Reversal | Parity | Sum | Macro | Regressions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 73 | dual_k8 | 2.687562 / 0.000 / +0.378259 | 1.980422 / 0.000 / +1.759392 | 3.592683 / 0.000 / +3.588878 | 1.335135 / 7.812 / +0.641074 | 9.595801 | 2.398950 | 4 |
| 73 | parallel_k8 | 2.524347 / 0.000 / +0.215044 | 2.023609 / 4.688 / +1.802580 | 3.476030 / 0.000 / +3.472226 | 1.703040 / 7.812 / +1.008979 | 9.727028 | 2.431757 | 4 |
| 73 | uniform_prob_mixture | 2.912861 / 0.000 / +0.603558 | 1.241659 / 75.781 / +1.020630 | 1.235638 / 1.562 / +1.231834 | 1.171628 / 5.859 / +0.477567 | 6.561787 | 1.640447 | 4 |
| 89 | dual_k8 | 2.698853 / 0.000 / +0.383470 | 1.960110 / 0.000 / +1.556293 | 3.617649 / 0.000 / +3.613938 | 1.342127 / 9.375 / +0.648282 | 9.618740 | 2.404685 | 4 |
| 89 | parallel_k8 | 2.527317 / 0.000 / +0.211933 | 2.040742 / 0.000 / +1.636925 | 3.501741 / 0.000 / +3.498030 | 1.651476 / 8.203 / +0.957631 | 9.721275 | 2.430319 | 4 |
| 89 | uniform_prob_mixture | 2.904612 / 0.000 / +0.589228 | 1.324164 / 0.000 / +0.920347 | 1.229510 / 2.344 / +1.225799 | 1.302180 / 4.688 / +0.608335 | 6.760466 | 1.690116 | 4 |
| 107 | dual_k8 | 2.698669 / 0.000 / +0.392439 | 1.981451 / 0.000 / +1.959597 | 3.616707 / 0.000 / +3.613091 | 1.312523 / 9.766 / +0.609354 | 9.609349 | 2.402337 | 4 |
| 107 | parallel_k8 | 2.537837 / 0.000 / +0.231607 | 2.007579 / 5.469 / +1.985726 | 3.492513 / 0.000 / +3.488898 | 1.639435 / 7.812 / +0.936266 | 9.677363 | 2.419341 | 4 |
| 107 | uniform_prob_mixture | 2.965070 / 0.000 / +0.658840 | 1.141234 / 99.219 / +1.119380 | 1.231451 / 0.000 / +1.227836 | 1.185485 / 7.031 / +0.482317 | 6.523240 | 1.630810 | 4 |
| 127 | dual_k8 | 2.692329 / 0.000 / +0.388747 | 1.991235 / 0.000 / +1.920792 | 3.608608 / 0.000 / +3.604844 | 1.296180 / 9.375 / +0.597972 | 9.588353 | 2.397088 | 4 |
| 127 | parallel_k8 | 2.542432 / 0.000 / +0.238850 | 2.016332 / 6.641 / +1.945888 | 3.499067 / 0.000 / +3.495303 | 1.639156 / 7.812 / +0.940947 | 9.696987 | 2.424247 | 4 |
| 127 | uniform_prob_mixture | 2.916647 / 0.000 / +0.613065 | 1.184926 / 73.438 / +1.114482 | 1.229727 / 6.250 / +1.225962 | 1.285071 / 4.688 / +0.586862 | 6.616371 | 1.654093 | 4 |

### B. Depth extrapolation on X_test

On the log2-depth axis, gamma = 2.0 extends the 2L to 4L step to 8L. Raw 1.25, 1.5 and 3.0 are sensitivity checks. The four clamped requests produced one distinct target per seed. These are means across seeds 191, 211, 223 and 239. The dual generator trained with `checkpointed=False`. Each standalone student was fitted to a compiled target before scoring.

Chart squared is squared Euclidean distance in the centered log-probability linear chart, summed over 64 coordinates and averaged over answer positions. Forward KL is KL(8L || prediction). Both compare with the held-out 8L reference. Byte NLL and exact accuracy use the correct answers. The scorer did not save 8L's own task scores.

| Prediction | Target | Chart squared | KL from 8L | Byte NLL | Exact % |
| --- | --- | --- | --- | --- | --- |
| compiled | unchanged | 55.459697 | 0.183378 | 0.975514 | 33.496 |
| compiled | temperature | 81.562011 | 0.204852 | 0.964693 | 33.496 |
| compiled | raw_2.0 | 189.087810 | 0.851343 | 1.663988 | 19.800 |
| compiled | clamped_2.0 | 66.392275 | 0.248432 | 1.043064 | 31.982 |
| compiled | raw_1.25 | 75.893779 | 0.297490 | 1.094753 | 30.859 |
| compiled | raw_1.5 | 104.976493 | 0.445523 | 1.247913 | 28.540 |
| compiled | raw_3.0 | 461.094010 | 2.149393 | 2.982548 | 3.979 |
| students | unchanged | 106.747575 | 0.731904 | 1.638014 | 8.960 |
| students | temperature | 140.092079 | 0.733502 | 1.637804 | 8.887 |
| students | raw_2.0 | 118.812491 | 0.878182 | 1.792868 | 5.127 |
| students | clamped_2.0 | 105.748728 | 0.747510 | 1.653487 | 7.910 |
| students | raw_1.25 | 106.262024 | 0.759832 | 1.661211 | 7.251 |
| students | raw_1.5 | 107.485933 | 0.793644 | 1.698475 | 6.567 |
| students | raw_3.0 | 165.944761 | 1.134589 | 2.063014 | 3.003 |

For compiled targets, clamping reduced both errors versus raw gamma = 2, while unchanged 4L retained lower mean chart error and KL. For students, clamping lowered mean chart error from 106.747575 to 105.748728 versus the unchanged-target student, while mean KL rose from 0.731904 to 0.747510. Temperature scaling improved compiled task NLL at unchanged exact accuracy while increasing KL from 8L. Student task accuracy was low across all targets.

### C. Probe-only development diagnostic

Part C is a P-only development diagnostic copied verbatim from `frozen["C"]`. It supplies no new clean X_test orbit evidence and no probe-panel 8L KL.

### D. Exploratory transfer

Both analogy and subtraction are exploratory. Analogy improved over the target base but remained worse than the donor on NLL. The full teacher already had perfect exact accuracy with misleading hints. The subtraction student retained only 0.391% exact accuracy.

| Exploratory task | Arm or coefficient | Byte NLL | Exact % | First byte % |
| --- | --- | --- | --- | --- |
| analogy | 1.5 | 0.026698 | 99.219 | 100.000 |
| analogy | donor_spec | 0.006612 | 99.219 | 100.000 |
| analogy | target_base | 0.239510 | 62.891 | 100.000 |
| subtraction | 0.25 | 0.003668 | 100.000 | 100.000 |
| subtraction | full | 0.003867 | 100.000 | 100.000 |
| subtraction | spurious | 3.405845 | 0.000 | 0.000 |
| subtraction | student | 1.985685 | 0.391 | 32.031 |

## Measurement and split

Each token is one byte from the fixed 64-character printable ASCII alphabet in the configuration. The 28 positions are a two-byte frame, one hint byte, one domain digit, a 20-byte right-padded payload and four answer slots. Padding and the neutral hint use Z. The slots contain WXYZ as fixed queries. Only these slots are scored. The causal model predicts a product of four categorical distributions conditional on the prompt, with no previous gold answers as inputs. Mean negative natural log probability is exact nats per answer byte for this factorization. Exact accuracy requires four correct argmax bytes.

In domain order, the tasks add two four-digit strings positionwise modulo ten, read the balance of a ten-pair Dyck word after 5, 10, 15 and 18 symbols, reverse four hexadecimal digits, or return cumulative parity after 4, 8, 12 and 16 bits.

Split canonical domain and payload pairs before adding framing or computing answers. The package checks IDs and content hashes. Sampling without replacement also separates 16,000 labeled teacher-training problems. All sets are balanced over domains.

| Split | Instances | Per domain | Role |
|---|---:|---:|---|
| P | 256 | 64 | Four distinct frames give 1,024 forward calls per orbit panel |
| X_fit | 4,096 | 1,024 | Unlabeled fresh responses, disjoint from P |
| X_val | 512 | 128 | Screening, selection and development tables |
| X_test | 1,024 | 256 | Canonical hashes only during development |

A call counts one prompt, including all four slots, independent of accelerator batching. Outside the orbit control, compilation and scoring use the first frame. Teacher training samples all four. The default 64-wide, four-head causal teachers receive 120 updates of 128 examples each. The depth ladder uses the same sampling seed at every depth within a replicate.

## Frozen comparisons

**A. Specialist synthesis, confirmatory.** Each cohort starts four specialists from one identical random checkpoint. Require each home loss below ln(64) minus 0.25. Choose the minimum validation macro loss for the single baseline. Fix one winner per domain by validation loss, with first-index tie breaking. Apply the same winners on P and fresh fit queries. The known-domain reference alone routes at evaluation. All standalone students see the same serialized input with its domain byte.

The meta-training bank alternates between the two development cohorts by mixture index. It contains four single-specialist targets and 20 global convex probability mixtures. No target switches specialists by domain. The fixed causal prefix features combine a seeded position-byte projection, domain and slot. The two generators each have 2,104,177 active parameters. They train on identical batches and average soft cross entropy across all eight prefixes. Both receive centered log-probabilities on P. Only the iterative generator receives feedback from the partial receiver.

One probe rollout writes the standalone weights. The separate direct distillation comparison starts there and fits a copy of the stream and its eight blocks for 80 updates on fresh responses. It is an empirical reference with extra queries. The primary comparison is macro byte loss at depth eight against the matched parallel decoder and probability mixture. Count any strictly positive home regret as a regression. A Pareto gain requires no regressions and at least one strict improvement. Report all four new seed cohorts individually.

**B. Depth extrapolation, confirmatory.** Depths 1, 2, 4 and 8 are equally spaced on the base-two log scale. Estimate curvature with the validation triple on even rows. Choose the budget minimizing squared centered log-probability error when predicting the four-layer odd rows from depths one and two at requested gamma two. Break ties in grid order. Recompute the final ceiling with the full validation triple. All four seeds selected a curvature budget of 0.15. Tune temperature on four-layer validation logits and answer bytes; fitted temperatures varied from 0.73916 to 1.00233. Each seed produced one distinct clamped target across the four requests. Duplicate targets share students.

Each endpoint pair supplies both probe initialization and pointwise fit responses for separate eight-block students. Compare each compiled and standalone prediction with unchanged and temperature-scaled controls. Report mean squared Euclidean distance in centered log-probabilities per answer position, forward KL from the eight-layer reference, task loss and exact accuracy separately. The chart metric sums over vocabulary coordinates. The curvature diagnostic provides no guarantee for unknown depths.

**C. Orbit denoising, P-only development diagnostic.** Estimate the clean four-frame mean logit vector on P. Pair independent Gaussian draws across methods for each replicate and slot. Compare one observation (256 calls), four independent noisy observations of frame zero (1,024 calls) and four noisy distinct frames (1,024 calls). Cache clean forward passes and draw 16 noise trials per level. The equal-budget comparison isolates frame bias against this chosen mean. Zero clean orbit error follows by construction. This measures estimation error only.

**D. Transfer, exploratory.** Add the Dyck specialization shift of a causal convolutional donor to a transformer in centered log-probabilities. For reversal, plant a prefix hint matching the first answer in exactly 90 percent of training instances. The shortcut-only teacher sees the hint alone. Subtract its shift relative to its uniform-hint marginal. Tune both coefficients by validation byte loss with grid-order ties. Validation and fit hints are independent of answers. Held-out hints are always wrong. The full teacher already attained perfect unbiased validation accuracy, so this pilot gives little evidence of shortcut reliance. The student lost substantial accuracy.

## Reproduction and seal

Use the editable behavioral-refinement 0.1.1 package at the revision in the configuration. From this directory, verify with the following commands.

```sh
ruff check .
ruff format --check .
mypy --strict .
pytest -q -p no:cacheprovider
sha256sum -c results/dev_freeze_manifest.sha256
sha256sum -c SHA256SUMS
```

For a fresh development run use an isolated empty results directory and empty checkpoint location. From the parent directory run `python -m specialist_pareto_and_secant.dev_freeze`. Checkpoints live under `/vol/refinement_state/specialist_pareto_and_secant/` outside Git. Keep the original volume for scoring.

Only the separately authorized scoring module accepts an externally pinned freeze digest. It verifies sources, environment, splits and all checkpoints before creating a single-use receipt. Only then does it frame held-out prompts, evaluate four new specialist cohorts and train the eight-layer references. Do not run it as a development check.
