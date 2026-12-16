# Changelog

## 0.8.0

- Generate chunks from a learned shared prior and graph-conditioned low-rank
  updates in `weight_decoding.generation`. Evaluate assignment on independent
  logits and withhold accuracy when the best matching is ambiguous.
- Refine a frozen trunk's output map or sweep over block readouts with
  disjoint fit and acceptance probes. Support reduced-rank variable projection.
- Widen pointwise networks, add zero-write residual capacity and route
  sequences using contrastive keys calibrated against background probes.

## 0.7.0

Add online inducing attention, Fisher-to-anchor subspaces, coupled reduced-rank regression with anchor checks and centroid routing.

## 0.6.0

Unify one-shot decoding, multi-resolution residual streams and base-anchored editing. The three distributions now cover fingerprinting, behavioral algebra and weight decoding. `AutoregressiveWeightRefiner` names the dual-state refiner. Existing `weight_editing` and `behavioral_refinement` imports remain available. Install `behavioral-algebra==0.2.0` for target construction.


## 0.5.1

- Added two-sided training subspaces, a zero-initialized conditional core,
  linearized probe-logit ridge and an explicit abstention check.
- Compared these methods on [disjoint domains and mixtures of eight skills](../C_controlled_small_experiments/transformer_lora_hillclimb_v2/).

## 0.5.0

- Added slot-equivariant image decoders, a differentiable probe ridge head,
  residual gate controls and a direct conditional emulator. See the
  [paired CIFAR-100 study](../E_empirical_large_experiments/from_scratch_hillclimb_v2/).
- Added scaled LoRA operators, raw factor regression, a gauge witness and
  a [Pythia synthesis study](../C_controlled_small_experiments/transformer_lora_synthesis/).

## Previously unreleased

- Added decoder heads that generate complete classifiers from behavioral
  observations and layer-sharded reverse replay. The [CIFAR-100 study](../E_empirical_large_experiments/from_scratch_bakeoff/)
  reports transfer, update checks and measured memory use.

## 0.3.0

- Added a slot-equivariant behavioral encoder, channel-aligned operator decoder,
  coupled functional adjoint replay and independent window control.

## 0.2.0

- Added stratified CIFAR training probes, train-only behavioral calibration
  and conditioned full-network sampling and reconstruction.
- Added differentiable SANE unpacking, whole-classifier and classifier-head
  distillation, and optional penultimate feature capture.
- Added frozen causal language model suffix contrasts, a passive control
  with a matched forward schedule and the train-only
  `SubspaceConsistentProjector` for Text-to-LoRA. The two recipes condition
  on descriptions alone or include support examples.

## 0.1.0

First standalone packaging of existing research methods. Study revisions and results are recorded in the corresponding experiment changelogs.

## Earlier editing releases



## 0.4.0

Add development-calibrated block selection, sequential residual ridge
updates, leave-one-edit-out attribution and reciprocal anchor protection
for two specialist deltas. The multiblock configuration includes matched
controls and development grids for task arithmetic and TIES merging.

## 0.2.0

Add the Yoneda behavioral sensor, adaptive refresh policy and float64
Woodbury inverse diagnostics for sequential edits.

## 0.1.0

First standalone packaging of existing research methods. Study revisions and results are recorded in the corresponding experiment changelogs.

## 0.5.0

Add prefix-averaged editing keys, token-normalized covariance damping,
relative weight caps and residuals computed from the realized weights.
Add reciprocal soft ridge protection after TIES sign election and a
norm-matched scalar control. Include the paired follow-up configuration.

## Earlier refinement releases



## 0.2.0

- On the query-pool tasks, both trained decoders trailed the untrained
  covariance initialization in all seven larger-panel cells at depth eight.
  `ClosedLoopRidgeResidualRefiner` fits an operator directly on live states
  without the 128-unit hidden layer. The comparison did not isolate width
  as the cause. A zero-initialized network can learn additive corrections.
- Planted dual-state MSE rose from 0.045427 at depth eight to 0.050272 at
  depth 24. `fit_monotone_step_gate` rejects non-improving probe updates.
  Its guarantee applies only to the chosen probe loss.
- The specialist receiver regressed on all 16 home-domain comparisons.
  Optional anchor-weighted local solves reserve rank per subspace.
  `summarize_target_vs_weight_realization` separates the gain in the
  compiled target from the loss incurred by realizing it in weights.
- Addition and parity specialists passed a 64-way screen near chance on
  their valid answer sets. `verify_valid_alphabet_competence` checks both
  the baseline and valid-answer chance before selection.

These observations describe the frozen 0.1.1 studies. No study was rescored.

## 0.1.1

- Separate anchor context, residual scaling and position from the four feedback masks. Report active and allocated parameters.
- Generate blocks from probe and weight states while checkpointing prefix losses on disjoint fit inputs.
- Project reads on normalized states. Count retained atom updates and report both greedy comparisons.
- Compare raw and clamped secants, screen individual specialists and bind split identities to raw row hashes.

## 0.1.0

- Evaluate and supervise any prefix of a low-rank residual stream. Cache probe boundaries and recompute emitted weights during training.
- Compare four feedback masks, autonomous and depth-indexed generation, and a parallel decoder with the same parameter count.
- Regularize anchor responses and compare candidate search with deeper greedy decoding on disjoint inputs.
- Compose domain, secant, orbit, analogy and subtraction targets. Fit a validation temperature control.
- Measure probe disagreement, unobserved operator norm, prefix fidelity and perturbation sensitivity.
