# weight-decoding

Fit a weighted ridge map, condition a weight autoencoder, or evaluate low-rank adapter reconstruction errors. See `regression.ridge_dual`, `conditioning.condition` and `adapter_losses.effective_update_mse_lowrank`.

Install with `python -m pip install -e .` from this directory. Run `python -m pytest -q tests`. Run `python ../C_controlled_small_experiments/adapter_reconstruction.py` for the reference condition. Pass `--config configs/adapter_reconstruction_rank.json` to change only `rank`.

## Full-weight decoding

Use `build_stratified_cifar_probe_bank` with a CIFAR training dataset and a
deterministic tensor transform. It returns images, labels and a SHA-256
digest over indices, labels and image values. Fit
`TrainOnlyBehavioralCodeProjector` once on training-network logits shaped
`[subjects, probes, classes]`. Call `transform` on each later fold with the
same probe order. The projector standardizes features using training statistics,
retains observed singular directions and pads unused coordinates with zeros.
Class confidence averages winning probabilities by predicted class, with zero
for a class the subject never predicts.
Each nonzero code has a target RMS of 0.25.

`differentiable_tokens_to_params` inverts normalized SANE tokens using the
reference state layout and training layer statistics.
`functional_kl_distillation_loss` evaluates complete classifiers with dropout
disabled. `classifier_head_functional_kl_loss` evaluates decoded classifier rows
on cached penultimate features. Both average temperature-scaled KL over
subjects and images.

Pass **unconditioned** training anchors and their corresponding codes to
`conditioned_sample_models` with the upstream joint sampler. For direct
evaluation use `reconstruct_subject_weights` with an encoded subject dataset.

The [CNN](configs/sane_v02_functional_cnn.json) and
[ResNet](configs/sane_v02_functional_resnet.json) settings drive the
[SANE comparison](../D_reproduced_medium_experiments/sane/README.md).
Its preflight runs the integration test against the pinned CNN3 and tokenizer.
