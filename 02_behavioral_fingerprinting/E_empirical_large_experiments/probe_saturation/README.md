# Finite probe panels across language models

Freeze 200 primary repositories and 60 ordered substitutes from public metadata
before scoring. Exclude known test fixtures and unsupported formats. Use the
recorded revisions, single native SafeTensors files, local tokenizer files and
FP32 execution without remote code. Hash actual tensors and reject exact
duplicates. Metadata may omit ancestry or mislabel training. Retain the full
exclusion log. Only technical eligibility failures can trigger substitution.

The [question bank](prompts.py) covers eight quantitative domains. It measures
constrained four-choice numeracy and programming tasks. General language
ability lies outside its scope. Each domain has eight observation templates,
four separate reference templates and eight instances per template. Score
continuations in nats per byte. Predict with the lowest loss and subtract each
alternative's loss from the first choice's loss for the three contrasts.

## Fixed analysis

Use the first accepted representative per lineage. Build five seeded nested
family-stratified orders for each cohort and five nested observation orders.
Use 25, 50, 100, 150 and 200 full models or 25, 50, 75, 100 and 120 distinct
parents. Double the observation count from 16 through 512. Compute centered
entropy rank, participation ratio, 95 percent energy rank and the centered
rank ceiling, then average log entropy ranks before fitting the slopes.

[Exact sizing on a ball, Section 6](https://github.com/maximus-powers/muat/blob/6676e5fe6d032ef2833d8040226e1f5b98159300/05_papers/paper1_muat/sizing.tex#L30)
is a written result for signed unit-ball mixtures. Apply the numerical
kernel and width bounds to centered observation and target contrast matrices
in the same units with widths 0, 8, 16, 32, 64 and 128. Positive relative
cutoffs describe truncated observations only. No individual-model prediction
bound follows. Keep the separate 63-model Atlas check with 64 observation
and 64 reference probes, and spectra of 131 supervised-target embeddings,
outside the decision.

Use the first seeded model order at the largest cohort size for prediction.
Average pooled leave-one-family-out scores over five probe orders, fitting
all transforms and inner ridge selection only on training folds. Preserve
lineages. Use the training-fold mean baseline and compare 512 with 256 probes.
Test the 512-probe score on one representative per parent with 1,000 target
permutations within parameter-count terciles. Use the same permutation across
orders. Count ties as hits and add one to numerator and denominator. Require
at least eight families, 120 parents, two exchangeable representatives per
tercile and at most eight checkpoints per parent. A failed coverage check
is inconclusive. Apply the [ordered decision thresholds](../../behavioral-fingerprinting/src/behavioral_fingerprinting/probe_saturation.py)
separately and require concordance for a headline verdict. Report discordance
as mixed across full and parent-deduplicated cohorts.
