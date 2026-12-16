# Changelog

## 0.3.0

Add prompt-only trigram clustering, paired lower confidence routing and competence-gated log-scale forecasts. Preserve the 0.2.0 target and diagnostic APIs. See configs/cluster_and_flow.json for the study grid.

## 0.2.0

Extract aligned targets, competence gates, split commitments and realization diagnostics into a standalone distribution. The package depends only on NumPy and PyTorch. The original refinement imports remain available through `weight-decoding`.
