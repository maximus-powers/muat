# Changelog

## 0.2.0

- Added an opt-in functional decoding comparison with real CIFAR training
  probes, train-only calibration, direct reconstruction metrics and an
  atomic progress receipt after each arm. Results are pending.

- Completed the bounded upstream SANE evaluation on 64 CIFAR-100 ResNet-18
  trajectories (44 / 9 / 11). Two KDE draws per arm were scored after
  BatchNorm refresh and again after one SGD epoch. Train-Fold Mean fixes
  the training-mean probe code with live checkpoint weight tokens. Its 0.1926
  warm start exceeded Pullback, MUAT and upstream, so this slice establishes
  no benefit from checkpoint-specific conditioning over the mean code.
- The selector-only completion used the unchanged protocol. No in-memory
  ResNet scores from the disconnected run were saved, returned or used.

## 0.1.0

- Preserved the sole primary CIFAR-10 CNN record. MUAT improved ranking,
  gap prediction and warm starts over upstream while reducing sampled accuracy.

See the [tables and receipt pins](README.md#run-provenance).
