# Changelog

## 2026-12-15

- Recorded the [matched decoder comparison](README.md) on CIFAR-100,
  including the residual layout, teacher disagreements, exact assignment
  test and the uncertainty in the recurrent comparison.
- Preserved the 20-cell fit and eight [frontier predictions](a3_interior_fit_and_frontier_predictions.json)
  made before the second scoring stage. Two frontier cells beat the fitted
  intercept. The measurements do not establish a capacity floor.
- Added [verification records](study_summary.json) for the 440 teachers,
  46 conditions, both scoring stages, replay checks and six memory budgets.
  The interrupted decoder attempt completed no condition. Its replacement
  reused the teachers and the same seeds.
- Training used `d9b2fc12488b008f216152b2e6efb079dc65e6a8`.
  The prediction file alone changed in
  `5516cea9b7f79ded764b126fc3ebd13f87e96fbb`.
