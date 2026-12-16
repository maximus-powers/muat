# Changelog

## 0.4.0

- Add `behavioral_algebra.fusion` for cluster confidence scores, cross-seed
  orbit consensus and two-hop routing conditioned on the predicted answer.
- Train a nonlinear trajectory denoiser with seed-mean reconstruction and
  forecast the next checkpoint from early and middle observations.

## 0.3.0

Add prompt-only trigram clustering, paired lower confidence routing and competence-gated log-scale forecasts. Preserve the 0.2.0 target and diagnostic APIs. See configs/cluster_and_flow.json for the study grid.

## 0.2.0

Extract aligned targets, competence gates, split commitments and realization diagnostics into a standalone distribution. The package depends only on NumPy and PyTorch. The original refinement imports remain available through `weight-decoding`.
