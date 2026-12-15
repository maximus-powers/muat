# Finite probe panels across language models

Can a larger panel of four-choice questions predict how a language model
from a new architecture family will perform on other questions?
**The preregistered result was inconclusive in both cohorts.** From 256
to 512 observations, the effective rank increased by less than 0.3% in
each cohort. Yet ridge regression predicted eight held-out domain
accuracies less accurately than the training-fold mean at every panel
size. Slow rank growth alone cannot establish useful saturation.

## What the probes measured

The [question bank](prompts.py) covers arithmetic, algebra, time, geometry,
counting, sequences, units and programming. Each domain contributed eight
observation templates and four separate target templates, each with eight
instances. This gave 512 observation questions and 256 target questions.
The score for each answer was negative log likelihood in nats per byte.
We subtracted the other three losses from the first to give three
contrasts per question. The lowest loss determined the predicted answer.
The prediction targets were the eight fractions correct on separate
templates, each based on 32 questions.

The [model panel](panel.json) contains the 224 ordered decisions needed
to reach 200 models with different tensor digests. The frozen roster held
200 primary repositories and 60 ordered substitutes. Eligibility required
a pinned revision, a single native SafeTensors file, a local tokenizer and
no remote code. We ran one model at a time in FP32 on Metal. We used
technical eligibility and exact weight identity for substitution, without
examining task performance. Public metadata can miss shared ancestry or
misstate training history.

Of the 24 exclusions, 13 had ambiguous choice tokens or prompt boundaries,
five had unreadable tokenizer files, two had loader key errors, two had
inconsistent tensor counts and one had an invalid attention configuration.
One further entry duplicated the weights at index 51. The [changelog](CHANGELOG.md)
records two interrupted loads. All 226 transfer attempts counted toward the
85 GiB limit, including the two repeated loads, for 71,851,288,189 bytes.

Both cohorts passed coverage. The full panel contained 142 declared parent
lineages and 16 architecture families grouped by model type. No lineage
crossed families or contributed more than eight models. We also took the
first accepted representative per lineage and selected 120 by a seeded
family-stratified order. This subset retained all 16 families. The minimum
was eight families, 120 parents and two exchangeable representatives in
each parameter-count tercile.

## Rank and prediction

Each rank below is the geometric mean over five nested model orders and
five nested question orders at the largest cohort size. Each R² is the
mean across the five question orders for the first model order. For each
outer fold we held out one entire family, fit transformations and chose
the ridge penalty within the training data, then pooled prediction errors
across folds. Negative R² means the training-fold mean was more accurate.

| Observations | Entropy rank, 200 models | Entropy rank, 120 parents | R², 200 models | R², 120 parents |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 4.49473 | 3.90772 | -0.02831 | -0.03191 |
| 32 | 4.80411 | 4.13242 | -0.03793 | -0.04467 |
| 64 | 4.96180 | 4.26146 | -0.04719 | -0.05559 |
| 128 | 5.00687 | 4.27347 | -0.05700 | -0.06544 |
| 256 | 5.04254 | 4.28336 | -0.06557 | -0.07620 |
| 512 | 5.05742 | 4.28407 | -0.07911 | -0.09581 |

Entropy rank is the exponential of the entropy of the normalized squared
singular values. It measures how strongly the response variation concentrates
in a few directions. At 512 observations the centered matrices had numerical
ranks **197 of 199** and **119 of 119**. Their participation ratios were
2.42 and 2.30, and 18 and 11 directions captured 95% of the energy. An
entropy rank near five says nothing about the names or number of underlying
skills. Low-variance directions can still carry information.

A check after scoring found 199 distinct response files and 198 distinct
observation contrast rows among the 200 weight digests. Indices 141 and
206 had identical response files. Indices 85 and 142 matched on observation
contrasts but differed on target responses. Each pair shared a declared
parent. Both pairs remained in the full analysis under the frozen rule.

### Decision thresholds

We estimated the log rank slope in model count at 512 probes using
25, 50, 100, 150 and 200 models, or 25, 50, 75, 100 and 120 parents.
We estimated the slope in probe count at the largest cohort size using
128, 256 and 512 observations. Both fits used mean log ranks.

| Measure | 200 models | 120 parents | Required for saturation |
| --- | ---: | ---: | ---: |
| Model count slope | 0.33246 | 0.21114 | < 0.50 |
| Probe count slope | 0.00725 | 0.00179 | < 0.50 |
| Rank growth from 256 to 512 | 0.29509% | 0.01660% | < 15% |
| R² at 512 | -0.07911 | -0.09581 | > 0 |
| R² change from 256 to 512 | -0.013546 | -0.019607 | absolute value < 0.02 |
| Permutation p | 0.95305 | 0.91808 | < 0.01 |

For the permutation test we used one representative per parent, giving
142 and 120 models, with observed R² of -0.09119 and -0.09581. We
permuted target rows within parameter-count terciles 1,000 times, using
the same draws across question orders. Counting ties and adding one to
each numerator and denominator gave 954/1,001 and 919/1,001.

The [ordered rules](../../behavioral-fingerprinting/src/behavioral_fingerprinting/probe_saturation.py)
would reject saturation for a model slope of at least 0.70, a probe slope
of at least 0.50 or an R² gain of at least 0.02. Neither cohort crossed
these thresholds. Neither reached the degradation cutoff of -0.02 before
rounding. Both failed the positive R² and permutation criteria for
saturation. The two decisions therefore agree. This experiment concerned
four-choice output losses on small models. It did not test hidden
activations, isolate the effect of model size or measure general language
ability.

## What the width calculation means

[Exact sizing on a ball, Section 6](https://github.com/maximus-powers/muat/blob/6676e5fe6d032ef2833d8040226e1f5b98159300/05_papers/paper1_muat/sizing.tex#L30)
in the [Paper 1 draft](https://github.com/maximus-powers/muat/pull/47)
considers signed mixtures with coefficients in the Euclidean unit ball.
Here the observation matrix A and target matrix B both contain contrasts.
We centered each column over models and divided each matrix by the square
root of its column count. The calculation uses the larger of the norm of
B projected onto the orthogonal complement of the column space of A
and the (r + 1)st singular value of B for width r. We divided by the
largest singular value of B to report a relative error bound.

At width 128 the mean relative bound went from 0.08261 at 16 observations
to 0.00728 at 512 in the full cohort, and from 0.06419 to numerical zero
in the parent subset. Discarding observation singular values at or below
10% of the largest gave 0.10265 and 0.10345 at 512. These last values
apply only to the truncated observations. None of the bounds predicts an
individual model's accuracy or measures generalization to new families.

## Independent reference and records

The bundled Atlas supplied 63 language models with 64 observation and
64 reference questions. Entropy ranks were 3.025, 3.635, 4.297 and 4.491
at 8, 16, 32 and 64 observations. At width 128 the relative bounds for
the reference contrasts were 0.14943, 0.03709, then numerical zero for
both larger panels. For the scalar accuracy target they were 0.71883,
0.38299, then numerical zero twice. The separate spectrum of 131
supervised-target embeddings had leading singular values 1.915, 0.311
and 0.202. These diagnostics played no part in either decision.

The [study summary](study_summary.json) gives all 30 grid cells per
cohort, width results for 0, 8, 16, 32, 64 and 128, three truncation
checks, model orders, fold-pooled scores by question order, version
information and source digests. The [analysis](analyze.py) used the
same scoring and decision rules through both collection interruptions.
