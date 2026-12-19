# Analysis plan

## Falsification

A matched pair should transfer better than a randomly reassigned pair.
The primary comparison is lower mean squared error for the stitched
atlas than both shuffled pairing and independent variance truncation.
Treat a tie or reversal on either comparison as failure of this prediction.
Check absolute R squared against a constant prediction. A rank-deficient
chart or weak retrieval restricts the scope of even a positive result.
Report all arms without selecting a winner for confirmation.

The earlier 10,000-upload survey measured only 558 open fingerprints.
Its cross-modal examples used separate controls. This study changes
the unit of cross-modal evaluation to two actual observations of the
same checkpoint. There is no comparable published 160,000-row accuracy
number. The empirical comparison concerns live bridges only.

## What observations identify

Two objects with identical tensors' shapes and different entries can have
opposite logits on the same input. Every header-only predictor returns
the same prediction for both. If their scalar targets are +1 and -1,
average squared error at any common prediction t is 1 + t squared.
Even on real responses, invertible alignment can interpolate narrow
samples. [Kornblith et al.](https://proceedings.mlr.press/v97/kornblith19a.html)
explain the high-dimensional invariance problem. To expose it, withhold
entire ancestry components and include a control with the same chart
marginals and different pairings. The synthetic test places signal under
two high-variance nuisance directions and changes a reserved observation
while holding the fitted transforms fixed.

## Observation and projection

Render 288 left-right count comparisons and their reversals as bar charts,
assignment text, speech and reasoning questions. A separate 99 versus 1
pair sets a normalized prototype difference u for each checkpoint and
view. Each reading is the cosine-based logit u dot h divided by the norm
of h. Use the paired log-odds difference and a binary logistic readout.
These probabilities describe the prototype comparison. Suite screening
uses the checkpoint's own token distribution.

Collect the native representations in `live.py`. A text chart denotes the
reasoning prompt readout. SSM and bidirectional checkpoints read both assignment text and reasoning
prompts. On bidirectional checkpoints both views use mean pooling. VLMs
provide image-token, joint-prompt and text-only readings. Audio models
pair sound and decoder text. Dual encoders pair image and text towers.
Chart names describe tasks. CLIP's text tower uses causal attention, and
Whisper decoder-only readings omit encoder cross-attention. Universal
access to four sensors on every model is unnecessary.

Center gaps over fit checkpoints within each chart, divide by the square
root of chart sample size and concatenate. Select a single common set of
256 LogDet pivots with the package panel on all six charts. Use centered
cosine Gram entries and within-probe contrasts. Compute the exact
Jacobian of each difference with respect to an equal additive perturbation
of both final representations. Its rows subtract the two derivatives
(u minus h_unit times its dot product with u) divided by the hidden norm.
Report singular values, entropy rank and 256 divided by rank. This is
local readout geometry. No inference about weight interference follows.

Fit the full supported subspace model with two reference dimensions on
fit bridges only. Repeat with nonreference rows shuffled at seed 46,
and with every chart restricted to its first two fit principal directions.
For the independent baseline transfer those two coordinates directly.
For the random control draw a deterministic fit observation of the
destination chart. For each ordered pair predict the same destination
fit principal coordinates via a fit-only ridge decoder. Score pooled
coordinate MSE, R squared relative to the pooled target mean and mean
cosine, assigning zero to zero-norm comparisons. For cycles, regress
predicted coordinates back to the common frame and decode the source.
The independent identity has no learned return map. Its cycle statistic
is undefined. Report directed pair counts, without treating pairs as
independent replications.

Average observed latent views per live row. Regress those targets on
fit-only standardized log header summaries, family and adapter and
quantization indicators with ridge penalty one. Use exact aliases or
explicit NF4 parents when supported. The rest are header estimates.
Never use estimated rows to increase the bridge evaluation sample size.

## Screening and donor utility

For each public suite use the first three distinct prompt excerpts longer
than 25 characters, capped at 240 characters and 128 tokens. Pin exact
dataset revisions, fields and offsets. Use the first excerpt and a
deterministic word or symbol substitution for the lowest 20 percent
token log-probability gap. Reject gaps above two nats and any exact,
8- or 13-token, 50-character or syntax-tree collision with the panel.
Masked encoders use one-token-at-a-time pseudo-likelihood. Record the
method separately and exclude them from the causal donor ranking.
These diagnostics can flag unusual familiarity. Substitution difficulty,
tokenization and short strings can change them without training overlap.
The AIME canary samples 2024, the Minerva format uses Hendrycks algebra,
and the four visual suites use question text only.

On a validation bridge query, retain eligible fit donors only. Rank by
distance, keep strict improvements in selection quality and take up to
three distinct lineages. Random retrieval uses a seed-46 hash of the
query, chart, suite and lineage. Require within-chart availability for
every compared query. The second prompt's log probability per source
byte is selection quality. The third gives the separately measured utility
in nats per byte, larger being better. Average over selected donors, then
over available query views. No answer keys or held-out query outcomes
enter this diagnostic. It measures prediction of prompt text, with
possible truncation and template effects. It cannot establish task
accuracy, visual reasoning performance or downstream editing gains.
