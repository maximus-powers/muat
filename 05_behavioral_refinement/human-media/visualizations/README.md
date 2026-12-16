# Reading the refinement figures

These are specifications for the [behavioral refinement studies](../../README.md). Each figure should name the subjects, input split, metric, budget and uncertainty estimate. Keep the plotting script beside its SVG or PNG and link the underlying results. The examples below describe how to interpret a comparison before any scores are available.

## Does feedback help beyond the panel?

Plot error against prefix depth for the sequential receiver and the parameter-matched parallel control. Put probe error and disjoint test error on separate axes with the same scale. Mark the depth chosen on validation. A widening gap between the panels can expose overfitting. For a compression claim, show the fidelity threshold, missed thresholds and sensitivity to input perturbations.

## Was search worth the extra work?

Plot test error against cumulative FLOPs, including rejected candidate blocks and scoring. Mark the deeper greedy run at the same cost. Show disagreement-driven probe selection separately against random probes at equal subject query counts. Extra queries change the information available to the generator.

## Whose preferences survived?

Pair each competent subject with its receiver and with the receiver after a sibling swap. Keep the same item order in every row. Show raw scores, within-model standardized profile $R^2$ and agreement on sibling disagreements. Label constant profiles and empty disagreement sets as undefined.

## Can one receiver retain several specialties?

For each task, show the standalone Super-Subject, the best validation-selected single subject, a same-backbone merge and an aligned logit ensemble. Mark the competence floor and report inference costs. For scale extrapolation, show the larger subject, its temperature-scaled predictions and the curvature-clamped secant. Separate changes in ranking from changes in confidence.

[How the blocks work](../README.md) · [Mathematical context](../../A_related_works/README.md)
