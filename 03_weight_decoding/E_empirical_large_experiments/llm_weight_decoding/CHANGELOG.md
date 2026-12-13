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

### Partial development results

- Source run `qwen15b_fullweight_5698c6e_dev` loaded benchmark rows for
  reservation and deduplication, dropped `test` before bank assembly and
  ran zero benchmark forward passes, judgments or scores. Cholesky failed
  at τ = 0.1 (leading minor 5715) before τ = 2.0 was generated.
- Read-only CPU replay `b0a948df` invoked zero dataset or benchmark loaders.
  It used only training and reused development rows. Selection covered
  the two surviving protected banks. Full-grid τ selection and revised
  solver validation remain open.
- At λ = 0.1, normalizing targets alone changed lineage-mean cosine by
  −0.048119 / +0.012626 for dense and −0.047138 / +0.013990 at τ = 0.5
  (training LOLO / reused development). The positive development shift
  reversed on training folds. Dense projection captured only **6.0461%**
  of normalized squared action across held-out training lineages under
  this metric and dictionary (`1 − 0.939539`).
- Training-fold calibration brought unit errors to 1.00012–1.00019.
  All six evaluated fits failed. The three full dictionaries gave
  p = 0.1375–0.1569 and the three teacher subsets gave p = 0.7306–0.7639.
  All nine `gate_passed` flags were
  false. Three `*_refined` flags inherit parent eligibility in
  [development.py](development.py#L64-L66). No refinement or Study B ran.
- Raw ridge selections matched 0.1.0 exactly. Numerical parity failed the
  prespecified `1e-10` tolerance. Maximum absolute differences follow.
  Cross-run FP32 regeneration is a plausible explanation. The comparison
  did not isolate the cause.

| Bank | Raw λ in both | Inner CV Mᵢᵢ | Val M | Val error |
| --- | ---: | ---: | ---: | ---: |
| Dense | 0.001 | 2.0529080457798443e-07 | 3.645708640141396e-08 | 4.786745314788732e-05 |
| τ = 0.5 | 0.01 | 2.1063267979792855e-07 | 3.6993453841893675e-08 | 2.96624969209347e-05 |
| τ = 1.0 | 0.01 | 2.090805013565955e-07 | unavailable | unavailable |

See [Empirical Results](README.md#empirical-results) for the full tables
and eight first-read SHA-256 pins.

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

Run `7a661398` retained 30 full-weight checkpoints from 33 non-anchor
chat candidates among 45 admitted repositories. Three failed the low-rank
screen. Study A used eight of 32 development items per benchmark for
labels (80 total). On five held-out checkpoints, all capability R² values
were negative. Norm features led reconstruction (mean cosine +0.08130
versus +0.01373 for behavior). Dense error rose from 0.000152 in sample to
42.59 on six validation lineages (cosine +0.0049, p = 0.128). No decoder
passed. The 640-item Study B panel remained unscored.
