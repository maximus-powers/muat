# SANE source and reproduction protocol

Source [HSG-AIML/SANE](https://github.com/HSG-AIML/SANE) at
[888543c3edccd97c3e113907f4988abe6efb1a83](https://github.com/HSG-AIML/SANE/tree/888543c3edccd97c3e113907f4988abe6efb1a83).
The original README and package metadata declare MIT. The archive contains no
standalone LICENSE.txt. All supplied copyright and attribution notices remain.
The original README follows the local introduction. The source snapshot omits
assets, notebooks including outputs, packaging metadata and Git internals.

[muat.patch](muat.patch) records the exact code diff applied to the vendored
Python files and scripts at this revision. [README.md](README.md) is project
documentation with the upstream README appended. The patch excludes that
documentation and all new project files.

The two pretraining scripts dispatch before Ray imports when given `--mode`.
The tokenizer drops unused Ray imports. Bare notebook cell markers in the
property examples are comments. The original numerical kernels are unchanged.
New code lives in [muat](muat/) and [muat_dropin.py](muat_dropin.py).
The package initializer exposes the original `src/SANE` imports.

## Commands

From the repository root, the shared driver runs both CPU test directories.

```bash
modal run experiments/sane/modal_app.py --mode preflight
modal run experiments/sane/modal_app.py --experiment sane --mode reproduce --confirm-gpu-approved
modal run experiments/sane/modal_app.py --experiment sane --mode muat --confirm-gpu-approved
modal run experiments/sane/modal_app.py --experiment sane --mode ablations --confirm-gpu-approved
```

On a provisioned GPU worker with the dependencies in [modal_app.py](modal_app.py),
the following commands exercise the same baseline and conditioning hooks for one
zoo. The upstream Ray examples remain accessible by omitting `--mode` in the
original environment with preprocessed data and upstream dependencies.

```bash
export PYTHONPATH="$PWD:$PWD/experiments/sane/src"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python experiments/sane/experiments/cnn-cifar10/pretrain_sane_cifar10_cnn.py --mode reproduce --confirm-gpu-approved
python experiments/sane/experiments/cnn-cifar10/pretrain_sane_cifar10_cnn.py --mode muat --confirm-gpu-approved
python experiments/sane/experiments/resnet18-cifar100/pretrain_sane_cifar100_resnet18.py --mode reproduce --confirm-gpu-approved
python experiments/sane/experiments/resnet18-cifar100/pretrain_sane_cifar100_resnet18.py --mode muat --confirm-gpu-approved
```

## Design

Use independent full networks from the [CNN sample](https://zenodo.org/records/13144018/files/cifar10_cnn_sample_ep21-25.zip),
[CNN seed zoo](https://zenodo.org/records/6620869/files/cifar_large_seed.zip)
and [ResNet-18 zoo](https://zenodo.org/records/6977382/files/cifar100_resnet18_epoch60.zip).
Verify Zenodo record checksums and read checkpoints in place from each ZIP.
Archives above 1 GiB stream only the central directory and sampled members via
retry-backed HTTP Range reads (~2.9 GB for 64 ResNet-18 checkpoints, verified by
ZIP CRC-32) with no volume staging. Keep CNN epochs 21–25 together
and ResNet epoch 60. Sort trajectory paths before the upstream seed-42 shuffle,
take up to 64 trajectories per zoo and split 70/15/15 with integer truncation.
The sample is an optional diagnostic and may overlap the CNN seed zoo.

Use upstream weight matching to a training reference, train-only layer statistics,
289-wide CNN tokens or 288-wide ResNet tokens, and learned three-axis positions.
Call `AEModule.train_step` directly for 50 epochs with masked reconstruction,
SimCLR weight 0.05, two views with multiplicative noise, and AdamW with OneCycleLR.
Keep the original eight blocks per stack, 128 latent channels, batch 32 and
1024/2048 hidden widths. All arms use one sampled window per checkpoint per
epoch, cyclic batch padding and a fixed permuted first view. This bounds the
work compared with offline supersampling. Use activation checkpointing on GPU.

For MUAT, add a keyed projection of 16 procedural RGB probe responses at the
encoder bottleneck. No dataset images enter this panel. M2 balances adjacent
homogeneous channels, including internal residual BN paths. Pullback evaluates
the empirical second moment from up to 32 activation patches per layer on the
canonical view. Join all chunks in a row before multiplying by the input factor.
Partial boundary rows retain the ordinary masked loss. Compare shuffled
trajectories, constant code, training-fold mean and hyperparameter conditioning.

Mean-pool every encoded token and choose the vendored ridge regularizer on
validation separately for test accuracy and train-minus-test gap. Score R²,
MAE, Kendall τ and Spearman ρ. Generate two whole states with upstream joint
KDE and halo decoding from up to eight training anchors. Restore layer scales,
refresh BN on training images, and measure CIFAR test accuracy before and after
one epoch of SGD. The published column uses [Tables 1–4](https://arxiv.org/pdf/2406.09997),
including KDE30 at epochs zero and one, as context. The bounded cohort, inference
windows, anchor count and sampling protocol limit direct numerical comparison.
