# ProbeX source and reproduction protocol

Source [eliahuhorwitz/ProbeX](https://github.com/eliahuhorwitz/ProbeX) at
[e0b29aa590a04a2443040a2704b7fdbfdcd06a68](https://github.com/eliahuhorwitz/ProbeX/tree/e0b29aa590a04a2443040a2704b7fdbfdcd06a68).
GitHub records no repository license file at this pin, and the upstream
README contains no license grant. Preserve the original notices. Before any
external public release, confirm redistribution permission or switch to
fetching the upstream source and applying the patch at runtime.
The original README follows the local introduction. The snapshot omits
`imgs/`, posters, requirements metadata, Git internals and CSV files.
[layer_names.py](layer_names.py) records the original discriminative CSV rows
in order, with only the column header removed.

[muat.patch](muat.patch) records the exact code diff applied to the vendored
Python files and scripts at this revision. [README.md](README.md) is project
documentation with the upstream README appended. The patch excludes that
documentation and all new project files.

Package imports coexist with script imports. The discriminative entry point
loads the Python layer lists and dispatches to [muat](muat/) for `--mode`.
[muat_dropin.py](muat_dropin.py) transforms inputs. The original
`ProbeXClassification`, optimizer schedule and `run_train` loop are retained.
Only full discriminative models enter the comparison.

## Commands

From the repository root, use the shared driver for the official slice.
Confirmatory mode requires `--experiment probex`. For the other GPU modes,
`--experiment both` includes the SANE CNN and ResNet-18 zoos.

```bash
modal run experiments/sane/modal_app.py --mode preflight
modal run experiments/sane/modal_app.py --experiment probex --mode reproduce --confirm-gpu-approved
modal run experiments/sane/modal_app.py --experiment probex --mode muat --confirm-gpu-approved
modal run experiments/sane/modal_app.py --experiment probex --mode ablations --confirm-gpu-approved
modal run experiments/sane/modal_app.py --experiment probex --mode confirmatory --confirm-gpu-approved
```

On a provisioned GPU worker with the dependencies in
[modal_app.py](/04_weight_decoding/D_reproduced_medium_experiments/sane/modal_app.py), the first command below runs the original
trainer on an existing complete ResNet cache. The last two stream the comparison
cohort and save results under `runs/probex/`.

```bash
export PYTHONPATH="$PWD"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python experiments/probex/train_discriminative_probex.py --input_path "$HOME/.cache/huggingface/assets/ProbeX/ModelJ/default/models/ResNet" --output_path runs/probex --is_resnet True --start_layer 59 --n_layers 1
python experiments/probex/train_discriminative_probex.py --mode reproduce --confirm-gpu-approved
python experiments/probex/train_discriminative_probex.py --mode muat --confirm-gpu-approved
```

## Confirmatory evaluation (0.3.0)

The [confirmatory results](README.md#confirmatory-results) describe the
96/24/80 split, four-layer search, frozen comparators and weight round trips.
The driver writes `probex-confirmatory.json` and `probex-confirmatory.md`.
The JSON includes per-checkpoint manifests, validation losses and paired
bootstrap intervals. The Markdown report contains per-arm scores.

## Exploratory design (0.1.0)

Use [Model-J](https://huggingface.co/datasets/ProbeX/Model-J/tree/2fcce061f5da34b7edcf2b38770287cde4b23bd3)
at the linked revision. Within each ResNet and DINO stratum, order repository
IDs by SHA-256 of the revision and ID. Take 96 train, 24 validation and 40 test
subjects per tree, 320 total. Resolve each repository revision before fetching
its config and weights using authenticated Hub requests with retry and
`Retry-After` backoff. Verify its LFS SHA-256 and length, load the full state
strictly and extract both views before deleting the single temporary checkpoint.
The JSON report includes the ordered IDs, revisions and digests. Repositories
can advance independently of the parquet revision. Compare manifests before
combining runs. No model cache accumulates on disk.

Use layer 59 and the upstream convolution reshape. DSProbe feeds the difference
from the training-fold mean into the same learned right probes. For MUAT, sort
the logits per procedural RGB image to remove arbitrary class order. Select 64
images from a fixed panel of 96 and resize the response matrix to the input
shape of the original classifier. All learned arms use 128 probes, projection
width 128, representation width 512, Adam and 500 epochs. The classification
loss is binary cross-entropy. Select the checkpoint by validation accuracy.
Fit a ridge readout on frozen training representations for the official
`best_checkpoint_test_accuracy` property.

Report category accuracy, macro ROC-AUC and mAP over classes with both outcomes,
plus regression R², MAE and rank correlations. Undefined values remain empty.
[Table 1](https://arxiv.org/pdf/2410.13569) reports category accuracy on the
full benchmark. The other metrics and DSProbe are additional comparisons.
The ablations compare training-only column-pivoted QR against random selection
at 16, 32 and 64 images, a matched additive hybrid, shuffled responses and
training priors. Apply frozen ResNet predictors to the DINO test fold. Resize
raw matrices into ResNet coordinates for that control. Transfer is an empirical
test of invariance, with no assumption that either representation wins.
