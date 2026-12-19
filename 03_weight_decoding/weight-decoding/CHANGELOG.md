# Changelog

## 0.5.1

- Added two-sided training subspaces, a zero-initialized conditional core,
  linearized probe-logit ridge and an explicit abstention check.
- Compared these methods on [disjoint domains and mixtures of eight skills](../C_controlled_small_experiments/transformer_lora_hillclimb_v2/).

## 0.5.0

- Added slot-equivariant image decoders, a differentiable probe ridge head,
  residual gate controls and a direct conditional emulator. See the
  [paired CIFAR-100 study](../E_empirical_large_experiments/from_scratch_hillclimb_v2/).
- Added scaled LoRA operators, raw factor regression, a gauge witness and
  a [Pythia synthesis study](../C_controlled_small_experiments/transformer_lora_synthesis/).

## Previously unreleased

- Added decoder heads that generate complete classifiers from behavioral
  observations and layer-sharded reverse replay. The [CIFAR-100 study](../E_empirical_large_experiments/from_scratch_bakeoff/)
  reports transfer, update checks and measured memory use.

## 0.3.0

- Added a slot-equivariant behavioral encoder, channel-aligned operator decoder,
  coupled functional adjoint replay and independent window control.

## 0.2.0

- Added stratified CIFAR training probes, train-only behavioral calibration
  and conditioned full-network sampling and reconstruction.
- Added differentiable SANE unpacking, whole-classifier and classifier-head
  distillation, and optional penultimate feature capture.
- Added frozen causal language model suffix contrasts, a passive control
  with a matched forward schedule and the train-only
  `SubspaceConsistentProjector` for Text-to-LoRA. The two recipes condition
  on descriptions alone or include support examples.

## 0.1.0

First standalone packaging of existing research methods. Study revisions and results are recorded in the corresponding experiment changelogs.
