# Changelog

## 1.1.0

- Fit [counterfactual subspaces](src/behavioral_fingerprinting/mib_featurizer.py) on training pairs. Compare positive-diagonal QR and curvature whitening with random frames and permuted pairs.
- Compare [nested circuit rankings](src/behavioral_fingerprinting/matryoshka_circuit_attributor.py) from compensated second-order elimination, randomized mask learning and three controls. Block elimination drops cross-block curvature.

## 1.0.0

- Select four-view counterfactual probes and compare centered responses across six model families. Split by lineage and propagate suite-specific contamination through the parent graph.
- [Study 46](../../tooling/prescale_readiness/EXPERIMENTS.md#study-46-do-paired-views-predict-another-chart) recorded 158 live checkpoints among 160,000 pinned repositories. Suite-specific screens admitted 48 fit donors from 20 lineages.

## 0.9.1

- Screen word shingles, verbatim windows, syntax and dense projections before claiming a split. Evaluate paired canaries per benchmark. Fit low-rank Ridge-CCA on bridge probes and format prompts with the tokenizer template.

## 0.9.0

- [Isotropic Rosetta whitening](src/behavioral_fingerprinting/isotropic_rosetta_whitening.py). Fit ZCA whitening on bridge rows, remove dominant directions and check whether the best chart assignment is unique. Add [atlas search and sizing](src/behavioral_fingerprinting/wild_10k_atlas_cartographer.py).
- On the [open atlas](../E_empirical_large_experiments/wild_hub_10k_atlas_and_isotropic_rosetta/results/open.json), active probes recovered 209/384 directed matches in the top five against 148/384 for uniform ZCA. A disconnect after the claim left no held-out outputs.

## 0.8.0

- Fit a separate regularized whitening transform and empirical mid-quantiles per chart using calibration rows only. Exclude NF4 as a parent surrogate. Only FP16 and int8 with unique retrieval and drift below 5% qualify. See [configuration](configs/chart_calibration.json).
- NF4 met the 5% drift limit on 0/4 parents. The multimodal comparison failed all three gates, including two uniqueness checks. Calibration needs independent evaluation. See the [comparison records](../../tooling/prescale_readiness/EXPERIMENTS.md#comparisons-and-open-validation).

## 0.7.0

- Add [precision](src/behavioral_fingerprinting/precision.py) for token-healed UTF-8 path contrasts, centered base/chat scores, dimensionless probe spectra and strict twin retrieval. See the [precision ablations](configs/precision.json).
- In the [held-out comparison](../C_controlled_small_experiments/tokenizer_quantization_invariance_and_scale_meter/results/heldout_report.md), split discrepancy was 0.0 for fixed completed strings after algebraic centering. Width-256 planted log2-load R^2 was 0.9962 with 0.0 gauge drift. The four L40S medians were below 50 ms warm. Real load remains unvalidated.
- FP16 and int8 retrieved 4/4 parents (100%) but only 3/4 distances fell below 5%. Pythia-410M reached 6.04% and 5.92%. NF4 had 0/4 below 5%, median 29.40% and 3/4 retrieval (75%).

## 0.6.0

- Select nested LogDet probe panels from centered fit-teacher responses with
  `behavioral_fingerprinting.active.logdet_panel`.
- Recover positive SiLU gate scales from paired boundary probes or by
  profiling unknown linear coefficients on unpaired probes. The profile
  assumes full-rank gated contexts and scales between 0.25 and 4.

## 0.5.0

- Stream FP64 normal equations, anchor moments and randomized Nystrom spectra.
- Share causal prefix caches across branches and schedule three probe budgets.

## 0.4.0

- Added open text, relational activation and matched trajectory probes. The
  packaged text bank separates 96 observations from 32 targets.
- Added fold-local readouts and probe ordering for the
  [development study](../E_empirical_large_experiments/probe_hillclimb%5Fv2/).
  The four test families remain sealed pending a second development freeze.
- Added four-choice loss contrasts, spectral diagnostics, grouped ridge
  prediction and lineage-preserving permutation tests for the
  [finite panel study](../E_empirical_large_experiments/probe_saturation/).

## 0.2.0

Added the Yoneda anchor bank, independent capability panel, byte scoring,
dual-channel tokens, training and SafeTensors interfaces. Added frozen
training-fold probe designs and panel coverage diagnostics. The
[Yoneda study](../E_empirical_large_experiments/yoneda_atlas/) reports
the measured atlas and family-held-out results for this version.

## 0.1.0

First standalone packaging of existing research methods. Study revisions and
results are recorded in the corresponding experiment changelogs.
