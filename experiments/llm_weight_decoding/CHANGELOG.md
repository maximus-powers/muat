# Changelog

## 0.2.1

- Restore the protected grid to 0.5, 1.0 and 2.0. Keep successful original
  Cholesky solves unchanged. Record the layer, tensor, domain, failed minor
  and ridge for each bounded fallback during bank assembly.
- Separate regularized projection error from the geometric span residual.
  Compare target normalization and lineage weighting separately at four
  fixed penalties in training folds and on development rows.
- Version the solver in cache identities and check SHA-256 content hashes
  on reuse. Read legacy banks from a read-only CPU worker and record
  first-read hashes alongside the original input hashes and byte counts.
- Add partial development replay with optional comparisons to 0.1.0.
  Only dense and protected strengths 0.5 and 1.0 survived the source run.
  This replay cannot validate the fallback or select over the full grid.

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
