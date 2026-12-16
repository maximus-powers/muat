# Changelog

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
