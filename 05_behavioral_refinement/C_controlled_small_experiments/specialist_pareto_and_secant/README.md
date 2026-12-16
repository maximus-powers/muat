# Can a standalone receiver combine specialists or extrapolate to a deeper teacher?

[Development tables](results/validation.md) give every validation comparison. The [freeze manifest](results/dev_freeze_manifest.json) binds the source, [configuration](configs/study_config.json), canonical splits, choices and checkpoint hashes. The held-out comparisons are pending.

The eight-block receiver had higher validation loss than its one-block prefix and the probability mixture in both cohorts. It regressed against all four home specialists. Fresh-query distillation helped, but lost most of the reversal behavior. Passing the uniform gate alone is weak evidence for algorithmic competence. Addition and parity losses were close to uniform over the valid answer alphabets. These observations concern this training budget and this fixed encoder.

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

**B. Depth extrapolation, confirmatory.** Depths 1, 2, 4 and 8 are equally spaced on the base-two log scale. Estimate curvature with the validation triple on even rows. Choose the budget minimizing squared centered log-probability error when predicting the four-layer odd rows from depths one and two at requested gamma two. Break ties in grid order. Recompute the final ceiling with the full validation triple. Tune temperature on four-layer validation logits and answer bytes. All seeds selected 0.15. Each seed produced one distinct clamped target across the four requests. Duplicate targets share students.

Each endpoint pair supplies both probe initialization and pointwise fit responses for separate eight-block students. Compare each compiled and standalone prediction with unchanged and temperature-scaled controls. Report mean squared Euclidean distance in centered log-probabilities per answer position, forward KL from the eight-layer reference, task loss and exact accuracy separately. The chart metric sums over vocabulary coordinates. The curvature diagnostic provides no guarantee for unknown depths.

**C. Orbit denoising, confirmatory.** Estimate the clean four-frame mean logit vector on P. Pair independent Gaussian draws across methods for each replicate and slot. Compare one observation (256 calls), four independent noisy observations of frame zero (1,024 calls) and four noisy distinct frames (1,024 calls). Cache clean forward passes and draw 16 noise trials per level. The equal-budget comparison isolates frame bias against this chosen mean. Zero clean orbit error follows by construction. This measures estimation error only.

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
