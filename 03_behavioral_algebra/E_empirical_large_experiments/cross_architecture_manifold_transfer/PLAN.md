# Confirmatory analysis plan

Freeze the three open Transformer families, 24 probe indices, model weights, raw books, generator code, native model revisions, scoring code and whole-family decision rule before any reserved construction. Neither Mamba size enters panel selection, development or fitting. Scores describe these particular models and tasks. They cannot establish a general approximation theorem.

## Reservation and sampling

Require the binding digest and a human authorization record. Reserve the study key atomically in the shared dictionary, write the exclusive lock, commit, reload and compare the record. Only then may the same input render reserved prompts or load a foreign model. Zero retries. Any failure after reservation consumes the attempt.

Use forms 8 through 15 for each of six domains with 12 items per form. Each domain-form pair is one independently seeded cluster. Reject duplicate prefixes across all splits, unequal byte lengths, repeated alternatives, missing clusters or incomplete donor groups. Distinct generator families are the assumed resampling units. Independence of their errors is an assumption. This is a fixed sample size with no guarantee of power at a particular effect size.

Each Mamba size contributes six specializations and three seeds each. Average equally over the 36 foreign trajectories for prediction and reconstruction. Pool all 90 late donors for consensus. All models see identical strings. Use the same four-way softmax of byte-normalized scores as in development.

## Three directional gains

1. Forecasting uses forward KL from each late distribution to the prediction from early and middle behavior. Compare to the smallest aggregate KL among unchanged middle, temperature-scaled middle and twice middle minus early in centered span logits. The temperature grid is 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4 and 8. Minimize labeled cross entropy on the selected probe items only, with first-minimum ties. Subtract prediction KL from the winning control.
2. Reconstruction uses forward KL from the inclusive three-seed mean probability vector at each size, specialization and observation to that seed's raw or reconstructed distribution. Average early and middle equally. Subtract reconstruction KL from single-seed KL. Seed variability supplies the evaluation noise.
3. Consensus fits cluster lower bounds on open fit items by task domain. For a query, combine these weights with seed agreement and stability across two answer prefixes using orbit consensus. Labels enter only after query prediction. Subtract the largest individual late donor accuracy on the same items from pooled accuracy. A donor is one checkpoint of one size, specialization and seed.

## Error control

Record one paired row per cluster with its six mean KL values and all raw correct counts. Give each cluster equal weight. For each of 10,000 draws, sample 48 entire rows with replacement using Python Random seed 93431. Keep every contrast and donor paired. Recompute the best aggregate forecast control and strongest individual donor in each draw. Report two-sided Bonferroni percentile intervals at tail probability 0.05 / 6 by linear interpolation on sorted draws, rounding bounds to 12 decimal places. A positive finding requires a strictly positive lower bound. Preserve null and negative findings. The bootstrap is an approximate sampling procedure conditional on the fixed donor bank.
