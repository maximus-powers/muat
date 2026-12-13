# Changelog

## 0.2.0

The 0.1.0 diagnosis found training-mean action errors of 3298.92 on train
and 900.35 on development. The four gated decoders had development errors
of 13.34 to 42.59 against 1.00 for no edit. None reached the test panel.

- Fit unit action targets with equal total lineage weight and freeze a
  single gain from out-of-fold training predictions. Choose the ridge and
  protected strength by calibrated loss with cosine as the tie-breaker.
- Report four direction and scale combinations, changes in the full cosine
  matrix, training-only rowwise rescaling bounds and fold projection errors.
- Reject zero edits, carry the gain into refinement and require a passing
  primary gate before generalist evaluation.
- Mark validation as reused development data. Add a diagnostic lock and
  opt-in cache reuse with SHA-256 input checks. Return JSON-compatible
  Modal receipts and disable gradient tracking during reconstruction.

## 0.1.0

The initial decoder fit raw projected targets with unweighted ridge,
selected the penalty by training-fold cosine and applied unit gain.
