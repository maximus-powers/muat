# Changelog

## 0.3.0

- Froze both FP32 fits before opening the test splits. The first run stopped
  on a 200-versus-201 row guard before downloading or scoring any holdout
  checkpoint. With the count corrected, the run evaluated 80 new subjects
  per tree. Offline checks found zero ID or weight-digest overlap with the
  320 prior subjects or 240 fitting subjects. See [run provenance](README.md#run-provenance).
- Compared 12 arms, including fixed and validation-selected paper-width
  ProbeX. For the headline FP32 membership contrast, Concept-Targeted scored
  0.9311 versus 0.5046 from ResNet to DINO (Δ +0.4265, 95% CI [0.3969, 0.4530])
  and 0.9099 versus 0.4998 in reverse (Δ +0.4102, 95% CI [0.3935, 0.4251]).
  Reverse accuracy ranking remained strong (ρ = +0.9024, R² = −1.1821).
- Added [paired checkpoint intervals](README.md#paired-bootstrap) for four
  metrics in all 16 evaluations. The 2,000 draws (seed 32) give pointwise
  intervals conditional on the frozen fits.
- Evaluated [FP32, BF16, INT8 and NF4](README.md#scores-by-precision) with
  FP32 inference and original labels. Concept-Targeted NF4 ROC-AUC held at
  0.9445 within DINO and 0.9310 from ResNet. ResNet INT8 scored 0.9318
  within-tree and 0.9038 from DINO, with predicted membership ROC-AUC
  dropping to 0.5353 and 0.5228 under uncalibrated NF4 (quantized subject
  accuracy and BatchNorm recalibration were not separately measured).
- Limited the upstream patch to code and documented the redistribution caveat.

## 0.2.0

- Added class-indexed fingerprints, a shared 9,098-parameter classifier
  excluding Ridge, and 400 training-image queries per subject. Exploratory
  transfer reached 0.9543 macro ROC-AUC from ResNet to DINO and 0.9067 in
  reverse on reused test folds. Reverse accuracy prediction preserved rank
  despite poor calibration. Concept permutation leaves Task 1 unchanged.
- Completed the same protocol after a disconnect during fitting, before
  test scoring. Upstream supplies no repository license file.

## 0.1.0

- Compared generic noise, QR selection and weight-based predictors on the
  paired slice. Noise-based membership decisions stayed near chance.

See the [tables and receipt pins](README.md#run-provenance).
