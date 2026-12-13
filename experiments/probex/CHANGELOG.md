# Changelog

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
