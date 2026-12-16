# Changelog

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
  [development study](../E_empirical_large_experiments/probe_hillclimb_v2/).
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
