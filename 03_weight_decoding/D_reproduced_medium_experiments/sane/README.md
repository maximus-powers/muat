# SANE on CIFAR model zoos

On CIFAR-10, checkpoint-specific responses to real images improved accuracy
ranking and generalization-gap prediction. The auxiliary distillation loss
alone recovered the one-epoch warm-start gain. On CIFAR-100, a constant code
gave the best accuracy ranking, while full ResNet-18 reconstructions remained
near chance. These are exploratory results from version 0.2.0.

## Functional decoding protocol (0.2.0)

The exploratory `functional` runs reused the frozen 0.1.0 folds. Each zoo has
64 unique trajectories split 44 / 9 / 11 for training, validation and test.
Each arm was trained and scored once per zoo. The runner checked the split
digest for each zoo and the autoencoder parameter count for each arm.

SANE ran first (Upstream Code Repro). The primary arm, MUAT-Functional,
combined real-image conditioning with an auxiliary objective.
MUAT-RealProbes used conditioning alone and Functional-Only used the auxiliary
objective alone. Three controls kept the objective and changed the code.
Task-Shuffled took the code from another trajectory at the same epoch
within each fold. Constant-Code used ones. Train-Fold Mean used the mean
code across training checkpoints.

The [package settings](../../weight-decoding/configs/) fix a bank of 100
normalized CIFAR training images, ten per class for CNN3 and one per class
for ResNet-18. The projector fits only training-network logits. It combines
standardized logits, entropy, probability margins and classwise mean confidence.
The learned codes have 128 coordinates, zero padding beyond the observed rank
and a target RMS of 0.25 (`code_scale = 0.25`). Constant-Code has RMS 1.0,
so it changes both the scale and the information in the code.

In 0.1.0, `summarize` already saved the output of `embedding()` with the
encoder conditioning hook active for conditioned arms. Version 0.2.0 makes
the same single additive shift explicit by adding each paired code to its
raw anchor before fitting the joint KDE. The first eight CNN anchors span
only two training trajectories. Each arm generates two KDE draws per zoo.

All arms retain the two-view schedule and contrastive head with 64-token
CNN or 256-token ResNet windows. Arms with the auxiliary objective use the
same encoder and decoder for an extra pass with KL distillation at
temperature 2 and weight 0.1. This adds computation without adding trainable
parameters.

- **CNN3.** The KL pass decodes all 93 tokens (10,853 weights and biases)
  and runs the reconstructed classifier in evaluation mode on the probes.
- **ResNet-18.** The full sequence has 53,704 tokens including BatchNorm
  state, within the 55,000-position limit. The final 200 tokens encode 100
  classifier rows of 512 weights and one bias each, in two chunks per row.
  KL trains only this separate 200-token window on the teacher's pooled
  features. The loss also includes activation-weighted mean squared error
  on complete rows in sampled windows, using up to 32 real input patches
  per layer.

Direct reconstruction decodes the whole network. For ResNet-18 it combines
overlapping windows across all 53,704 tokens and refreshes BatchNorm on
training images. After each arm the runner replaces
`sane-functional-<zoo>.partial.json` and commits the volume.

From the repository root, run the CPU checks first. Each GPU command
requires approval.

```sh
modal run experiments/sane/modal_app.py --experiment sane --mode preflight
modal run experiments/sane/modal_app.py --experiment sane --mode functional --zoo cnn --confirm-gpu-approved
modal run experiments/sane/modal_app.py --experiment sane --mode functional --zoo resnet --confirm-gpu-approved
```

## Reading the results

This bounded comparison uses the [upstream SANE kernels](UPSTREAM_ORIGIN.md)
and the shared [driver](modal_app.py). Paper Published gives context from the
full study, which used a different training and sampling budget.

The first four metrics measure prediction of test accuracy and the next four
measure prediction of the train-minus-test accuracy gap. Each group reports
R², MAE, Kendall τ and Spearman ρ across all held-out checkpoints. CNN
epochs 21–25 stay together within each trajectory. ResNet-18 contributes
only epoch 60.

Sampled and Warm-start give mean CIFAR test accuracy on the two KDE draws,
after refreshing BatchNorm where applicable and again after one SGD epoch.
In 0.2.0, Reconstructed and Teacher agreement use the final checkpoint from
each of the 11 held-out trajectories. They report mean test accuracy and
top-1 agreement with the original network before any SGD on the reconstruction.

Dashes mark missing metrics. Version 0.2.0 rounds `Decimal(str(value))` half
up to four decimal places. Version 0.1.0 removed floating-point noise first.
The same upstream CNN warm-start mean (`0.47324999999999995`) therefore
appears as 0.4732 in 0.2.0 and 0.4733 in 0.1.0.

**Train-Fold Mean** fixes only the behavioral code. Each checkpoint's weights
still pass through the autoencoder and its embedding enters the ridge readout,
so predictions and ranks can vary. The same applies to Constant-Code.

## CIFAR-10 CNN (0.2.0 functional decoding)

Each of the seven arms has 202,539,421 autoencoder parameters.

| Arm | Accuracy R² | MAE | τ | ρ | Gap R² | MAE | τ | ρ | Sampled | Warm-start | Reconstructed | Teacher agreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paper Published | 0.8850 | — | — | — | 0.7720 | — | — | — | 0.5630 | 0.5820 | — | — |
| Upstream Code Repro | -2.8045 | 0.0100 | -0.0270 | -0.0484 | -0.5454 | 0.0057 | 0.0088 | 0.0216 | 0.3301 | 0.4732 | 0.2899 | 0.4857 |
| MUAT-Functional | -0.7093 | 0.0069 | 0.3796 | 0.5427 | 0.4488 | 0.0035 | 0.4640 | 0.6472 | 0.1748 | 0.5502 | 0.2249 | 0.3505 |
| MUAT-RealProbes | -0.8125 | 0.0076 | 0.3580 | 0.5184 | 0.4393 | 0.0035 | 0.4478 | 0.6376 | 0.1913 | 0.5197 | 0.3182 | 0.5210 |
| Functional-Only | -1.5678 | 0.0088 | 0.1094 | 0.1551 | 0.0637 | 0.0044 | 0.2040 | 0.2867 | 0.3265 | 0.5543 | 0.2751 | 0.4169 |
| Task-Shuffled | -1.8586 | 0.0094 | 0.2148 | 0.2793 | 0.2512 | 0.0039 | 0.3374 | 0.4944 | 0.3467 | 0.5716 | 0.3558 | 0.5156 |
| Constant-Code | -0.0998 | 0.0053 | 0.2553 | 0.3737 | -0.0596 | 0.0046 | -0.1529 | -0.2198 | 0.1100 | 0.2767 | 0.1000 | 0.2131 |
| Train-Fold Mean | -0.2698 | 0.0061 | -0.2580 | -0.3699 | -0.0065 | 0.0045 | 0.0088 | -0.0002 | 0.1046 | 0.1757 | 0.1063 | 0.1356 |

**Property prediction.** Both checkpoint-specific arms ranked accuracy
better than Functional-Only and Task-Shuffled. Accuracy τ reached 0.3796
with MUAT-Functional and 0.3580 with MUAT-RealProbes, versus 0.1094 and
0.2148 for those controls. Gap R² followed the same pattern (0.4488 and
0.4393 versus 0.0637 and 0.2512). The gains persisted without KL and
weakened when codes were shuffled, implicating checkpoint-specific probe
responses. Accuracy R² remained negative for every arm, including
Constant-Code (−0.0998).

**Reconstruction.** MUAT-RealProbes raised direct accuracy from 0.2899
upstream to 0.3182 and top-1 teacher agreement from 0.4857 to 0.5210,
the highest agreement, just ahead of Task-Shuffled (0.5156). Adding KL in
MUAT-Functional reduced direct accuracy to 0.2249 and agreement to 0.3505.
Task-Shuffled had the best sampled and reconstructed accuracies (0.3467
and 0.3558). Functional-Only also exceeded MUAT-Functional on both measures.

**Warm starts.** After one SGD epoch, MUAT-Functional reached 0.5502 and
MUAT-RealProbes 0.5197, versus 0.4732 upstream. Functional-Only (0.5543)
and Task-Shuffled (0.5716) both exceeded MUAT-Functional. With only two
draws per arm, the results suggest that the extra 93-token KL pass accounts
for most of the gain. They cannot separate the effect of distillation from
the additional computation.

## CIFAR-100 ResNet-18 (0.2.0 functional decoding)

Each of the seven arms has 865,050,012 autoencoder parameters.

| Arm | Accuracy R² | MAE | τ | ρ | Gap R² | MAE | τ | ρ | Sampled | Warm-start | Reconstructed | Teacher agreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paper Published | 0.9220 | — | — | — | 0.8790 | — | — | — | 0.1980 | 0.5900 | — | — |
| Upstream Code Repro | -0.0616 | 0.0030 | -0.0545 | 0.0091 | -0.0018 | 0.0029 | 0.0545 | 0.0364 | 0.0101 | 0.1268 | 0.0101 | 0.0097 |
| MUAT-Functional | 0.0833 | 0.0028 | 0.3091 | 0.4091 | -0.1463 | 0.0032 | -0.1273 | -0.2000 | 0.0100 | 0.0622 | 0.0100 | 0.0095 |
| MUAT-RealProbes | -0.3205 | 0.0035 | 0.2727 | 0.3364 | -0.2869 | 0.0033 | -0.2000 | -0.2364 | 0.0100 | 0.0964 | 0.0098 | 0.0101 |
| Functional-Only | 0.1627 | 0.0026 | 0.3818 | 0.4727 | -0.2006 | 0.0032 | -0.2727 | -0.4091 | 0.0111 | 0.1597 | 0.0107 | 0.0106 |
| Task-Shuffled | -0.7236 | 0.0038 | -0.0909 | -0.2455 | 0.0586 | 0.0027 | 0.0909 | 0.1909 | 0.0100 | 0.1138 | 0.0105 | 0.0103 |
| Constant-Code | 0.4098 | 0.0022 | 0.5636 | 0.7273 | 0.2465 | 0.0023 | 0.4545 | 0.5636 | 0.0118 | 0.1673 | 0.0106 | 0.0109 |
| Train-Fold Mean | -0.2210 | 0.0028 | 0.1636 | 0.2636 | -0.0208 | 0.0029 | 0.0182 | -0.0182 | 0.0100 | 0.0538 | 0.0097 | 0.0098 |

MUAT-Functional and MUAT-RealProbes improved accuracy ranking over
Task-Shuffled and upstream. Yet Functional-Only exceeded MUAT-Functional
in accuracy R² (0.1627 versus 0.0833), τ (0.3818 versus 0.3091), ρ
(0.4727 versus 0.4091) and warm-start accuracy (0.1597 versus 0.0622).
Constant-Code led in accuracy R² (0.4098), τ (0.5636), gap R² (0.2465)
and warm-start accuracy (0.1673). Its all-ones code has four times the
target RMS of the learned codes, so these results leave code scale and
checkpoint specificity confounded.

Across all arms, sampled accuracy (0.0100–0.0118), direct reconstructed
accuracy (0.0097–0.0107) and top-1 teacher agreement (0.0095–0.0109)
remained near 100-class chance (1%). The classifier-only KL pass uses
teacher features. The full decoded network must produce its own features,
and these scores show little evidence that it recovered the teacher's
predictions.

## CIFAR-10 CNN (0.1.0)

Each arm has 202,539,421 parameters. M2 was skipped because GELU is
non-homogeneous.

| Arm | Accuracy R² | MAE | τ | ρ | Gap R² | MAE | τ | ρ | Sampled | Warm-start |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paper Published | 0.8850 | — | — | — | 0.7720 | — | — | — | 0.5630 | 0.5820 |
| Upstream Code Repro | -2.8045 | 0.0100 | -0.0270 | -0.0484 | -0.5454 | 0.0057 | 0.0088 | 0.0216 | 0.3301 | 0.4733 |
| MUAT | -9.5739 | 0.0163 | 0.2661 | 0.3640 | 0.2717 | 0.0038 | 0.3562 | 0.5191 | 0.1804 | 0.5113 |
| Pullback | -6.1297 | 0.0137 | 0.1094 | 0.1640 | 0.2208 | 0.0039 | 0.3374 | 0.4925 | 0.1574 | 0.4652 |
| Task-Shuffled | -23.6615 | 0.0264 | -0.0865 | -0.1484 | -0.0195 | 0.0047 | 0.0559 | 0.0934 | 0.2664 | 0.4848 |
| Constant-Code | -0.9860 | 0.0079 | 0.1472 | 0.2103 | -0.0798 | 0.0047 | -0.1044 | -0.1700 | 0.2911 | 0.5095 |
| Train-Fold Mean | -1.4513 | 0.0080 | -0.0243 | -0.0401 | -0.5374 | 0.0055 | 0.0007 | -0.0123 | 0.3444 | 0.5585 |
| Hyperparameter Metadata | -3.5157 | 0.0108 | -0.0540 | -0.0603 | -0.2466 | 0.0049 | 0.0923 | 0.1128 | 0.3203 | 0.4449 |

MUAT raised accuracy Kendall τ from −0.0270 to +0.2661 and Spearman ρ from
−0.0484 to +0.3640, even as accuracy R² fell from −2.8045 to −9.5739.
Gap R² rose from −0.5454 to +0.2717 and gap τ from +0.0088 to +0.3562.
Warm-start accuracy rose from 0.4733 to 0.5113. The KDE trade-off was a
drop in sampled accuracy from 0.3301 to 0.1804.

## CIFAR-100 ResNet-18 (0.1.0)

Each arm has 865,050,012 parameters. Hyperparameter metadata was constant
across the seed zoo and was skipped.

| Arm | Accuracy R² | MAE | τ | ρ | Gap R² | MAE | τ | ρ | Sampled | Warm-start |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paper Published | 0.9220 | — | — | — | 0.8790 | — | — | — | 0.1980 | 0.5900 |
| Upstream Code Repro | -0.0616 | 0.0030 | -0.0545 | 0.0091 | -0.0018 | 0.0029 | 0.0545 | 0.0364 | 0.0101 | 0.1268 |
| MUAT | -2.2226 | 0.0046 | 0.0545 | 0.0727 | -0.5243 | 0.0036 | -0.0909 | -0.1727 | 0.0101 | 0.1598 |
| M2 | -1.7482 | 0.0049 | 0.0545 | 0.1273 | -0.5199 | 0.0037 | -0.0909 | -0.1000 | 0.0100 | 0.1359 |
| Pullback | -0.9406 | 0.0034 | 0.0909 | 0.1364 | -0.4215 | 0.0036 | -0.0182 | 0.0364 | 0.0091 | 0.1868 |
| Task-Shuffled | -1.1777 | 0.0044 | -0.0909 | -0.0727 | -0.0529 | 0.0030 | 0.0909 | 0.1091 | 0.0100 | 0.0753 |
| Constant-Code | -0.0754 | 0.0031 | -0.3091 | -0.4364 | 0.0096 | 0.0029 | 0.2727 | 0.4091 | 0.0110 | 0.1365 |
| Train-Fold Mean | -0.0922 | 0.0030 | -0.0545 | -0.1273 | 0.0123 | 0.0029 | -0.0545 | 0.0091 | 0.0101 | 0.1926 |

The published full-trajectory, multi-epoch setup is context only. It reports
accuracy R² of 0.922, gap R² of 0.879, sampled accuracy of 0.198 and warm-start
accuracy of 0.590. Here the converged checkpoints have little test-accuracy
spread. Train-Fold Mean has accuracy MAE of just 0.00299. All measured
accuracy R² values are negative and Train-Fold Mean has the best gap R²
(+0.0123). The upstream
arm has accuracy R² of −0.0616 and τ of −0.0545. Its sampled accuracy of
0.0101 is near 100-class chance (1%), as are all other arms.

Pullback (0.1868) and MUAT (0.1598) exceed Upstream Code Repro (0.1268)
and Task-Shuffled (0.0753) after one epoch. Train-Fold Mean leads at 0.1926.
These two samples per arm do not establish a warm-start benefit from
checkpoint-specific behavioral conditioning over constant training-mean
probe conditioning on this slice.

## Run provenance

### 0.2.0 functional decoding

Both L4 runs wrote `sane-functional.json` at execution commit
`07df4be96371f5ce4368b76d9aed7759fcd63d6d`. The post-run commit changes
only the documentation and the `BUNDLES["sane"]` source-bundle digest.
Receipt and split digests are SHA-256.

- **CIFAR-10 CNN** — `/vol/f7ad0c6254344cb79124a95bf23b163f`
  (Modal app `ap-KNIk1K07gXDr3SZ5cL87Zp`).
  Receipt `a97984312678b5ec1480802ababe68ae148553c9d739a936d981e68664139a6e`.
  Split `3cd2cea28183cf848ed6daf3c4853f04471fb263608511ef9c8cee7acce67052`.
- **CIFAR-100 ResNet-18** — `/vol/59b92ec5cf664cd28a0c48a2fde8f1b0`
  (Modal app `ap-EB7KUP04swZRdIjVrphdIT`).
  Receipt `631196b600fca118a998a156adfa1359b9acdadffbaa18960b9776c69fb54652`.
  Split `bd1f5106224313751982d34e2cfd8619e8747bcea0e758b2e313acee07fcdb5b`.

### 0.1.0 ablations

Both receipts are named `sane-ablations.json`. Each digest below is SHA-256.

- **CNN, sole primary record** — `/vol/7bc0657695c14c9ebbbca042a4db958c`
  (`ap-lOdG2sAriSEkng7F0Ie3q3`, commit `0c0763d36668c5de8acd5221ec3cd3d975098bd1`).
  Receipt `f04c67504b21c2be5da5cd6f947b86267ef28a8a4f65ddb4968c191a9ae7d7e7`.
  Split `3cd2cea28183cf848ed6daf3c4853f04471fb263608511ef9c8cee7acce67052`.
- **ResNet-18, technical completion** — `/vol/1e8ba8af3d39484ea86d919e5c650d9c`
  (`ap-0MpJW9WLXTdUIiag6iPwoD`, commit `335ddc383a39cb999bc691410d0b7b358b8fa167`).
  Receipt `f98f11252da94b0beaba9c72e2b4f06cd53779abbbb37e6140a2469af6045c6a`.
  Split `bd1f5106224313751982d34e2cfd8619e8747bcea0e758b2e313acee07fcdb5b`.

Before the first client disconnected, in-memory ResNet test scoring had begun
for at least SANE, MUAT, M2 and Pullback. No ResNet results from that invocation
were persisted, returned or used. For the second invocation, commit
`335ddc38` added the `--zoo` CLI selector and raised the Modal worker timeout
(`GPU_SECONDS`) from 7,200 to 12,600 seconds. All scientific settings, splits,
arms and seeds stayed unchanged.

---

![Overview of the SANE approach](assets/approach_overview.png)

# SANE: Scalable and Versatile Weight Space Learning

This repository contains the code for the paper "Towards Scalable and Versatile Weight Space Learning," presented at ICML 2024. This work introduces SANE*, a novel approach for learning task-agnostic representations of neural networks that are scalable to larger models and applicable to various tasks. The paper can be found here: [ICML proceedings](https://proceedings.mlr.press/v235/schurholt24a.html) | [arxiv](http://arxiv.org/abs/2406.09997).

<sup>*Sequential Autoencoder for Neural Embeddings</sub>

## Summary
Learning representations of well-trained neural network models holds the promise to provide an understanding of the inner workings of those models. However, previous work has faced limitations when processing larger networks or was task-specific to either discriminative or generative tasks. This paper introduces the SANE approach to weight-space learning. SANE overcomes previous limitations by learning task-agnostic representations of neural networks that are scalable to larger models of varying architectures and show capabilities beyond a single task. Our method extends the idea of hyper-representations towards sequential processing of subsets of neural network weights, allowing one to embed larger neural networks as a set of tokens into the learned representation space. SANE reveals global model information from layer-wise embeddings and can sequentially generate unseen neural network models, which was unattainable with previous hyper-representation learning methods. As the figure below shows, extensive empirical evaluation demonstrates that SANE (light blue) matches or exceeds state-of-the-art performance on several weight representation learning benchmarks, particularly in initialization for new tasks and larger ResNet architectures. 

![Performance overview of SANE](assets/radar.png)

### Key Methods

- **Sequential Decomposition**: Breaking down neural network weights into smaller, manageable token sequences.
- **Self-Supervised Pretraining**: Using a self-supervised approach to pretrain the SANE model on a variety of tasks and architectures on **subsequences of models**.
- **Model Analysis**: Analysing models by their embedding sequences.
- **Model Sampling**: Generating new neural network models by sampling from the learned representation space.

### Results

- **Model Property Prediction**: SANE embeddings demonstrate high predictive performance for model properties such as test accuracy, epoch, and generalization gap across various datasets and architectures.
- **Generative Capabilities**: SANE can generate high-performing neural network models from scratch or fine-tune them with significantly less computational effort compared to training from scratch.
- **Scalability**: The method scales to large models like ResNet-18, preserving meaningful information across long sequences of tokens.

## Code Structure

- **data/**: Scripts for data preprocessing and loading.
- **experiments/**: Example experiments to pre-train SANE on a CIFAR100-ResNet18 zoo, predict propeties and sample models
- **src/**: contains the SANE package to preprocess model checkpoint datasets, pre-train SANE, and perform discriminative and generative downstream tasks.

## Running Experiments
We include code to run example experiments and showcase how to use our code. 

### Download Model Zoo Datasets
We have made several model zoos available at [modelzoos.cc](https://modelzoos.cc/). Any of these zoos can be used in our pipeline, with minor adjustments.  

To get started with a small experiment, navigate to `./data/` and run 
```bash
bash download_cifar10_cnn_sample.sh
```
This will download and unzip a small model zoo example with CNN models trained on CIFAR-10. 
Training on large model zoos requires preprocessing for training efficiency. We provide code to preprocess training samples. To compile those datasets, run
```bash
python3 preprocess_dataset_cnn_cifar10_sample.py
```
in `./data/`. in the same directory, we provide download and preprocessing scripts for other zoos as well. 
The preprocessed datasets have no specific dependency requirements, other than regular numpy and pytorch.

Please note that this is not the exact models used in the paper and will therefore produce different results. The full zoos can be downloaded from [modelzoos.cc](https://modelzoos.cc/) and used in the same way as the zoo sample.  

### Pretraining SANE
Code to pretrain SANE on the sample zoo is contained in `experiments/pretrain_sane_cifar100_resnet18.py`. The code relies on ray.tune to manage resources, but currently only runs a single config. 
To vary any of the configurations, exchange the value with `tune.grid_search([value_1, ..., value_n])`. To run the experiment, run
```
python3 pretrain_sane_cifar100_resnet18.py
```
in `experiments/`

### Using SANE embeddings to predict properties
SANE embeddings preserve the sequential decomposition of models. This enables a more fine-granual analysis of models compared to global model embeddings. The figure below shows a comparison between SANE embeddings (right) and features used in the WeightWatcher library (left), which are based on the eigendecomposition of the weight matrices. Both show similar trends of layer properties in ResNet models, but SANE appears to pick up on additional signals in the middle layers.
![Analysis of models: comparing weight matrix eigendecomposition features (left) to SANE embeddings (right)](assets/analysis_layers.png)

We provide code to use SANE embeddings to predict such model properties in `experiments/property_prediction_cifar100_resnet18.py`. It assumes downloaded dataset and pre-trained SANE as described above. Within `property_prediction_cifar100_resnet18.py`, set the path to the pretrained SANE model and epoch. then run
```bash
python3 property_prediction_cifar100_resnet18.py
```
within `experiments`. This will compute the property prediction results from both SANE embeddings and weight-statistic baselines and save them in a `json`.

### Generating Models
Generating models can provide initializations even for new tasks and architectures that give an advantage over random initializations, see the Figure below.
![SANE weight generation comparison. Models initialized with SANE outperform random initialization on new models or tasks](assets/sample_models.png)

In `experiments`, there is also code to generate and evaluate models. 
`cnn-cifar10_exploration.ipynb` is a quick-start notebook to explore the datasets, SANE models, training loop, as well as encoding and de-coding models. 
We further provide experiment code for the sample dataset of cnns and a larger resnet dataset. For the latter, `sample_finetune_cifar100_resnet18.py` contains an example for model sampling. As above, set the path to a pretrained SANE model and epoch. Then, run
```bash
python3 sample_finetune_cifar100_resnet18.py
```
within `experiments`. Generating models requires a pre-processed CIFAR100 dataset that can be generated by running
```bash
python3 prepare_cifar100_dataset.py
```
The small cnn sample experiment code is structured correspondingly.

## Contact
Feel free to get in touch with us with any questions on the project or to request access to data and / or pretrained models. Reach out to `konstantin.schuerholt@unisg.ch`.

## Citation
If you use this code in your research, please cite our paper:
```
@inproceedings{schuerholt2024sane,
    title={Towards Scalable and Versatile Weight Space Learning},
    author={Konstantin Sch{"u}rholt and Michael W. Mahoney and Damian Borth},
    booktitle={Proceedings of the 41st International Conference on Machine Learning (ICML)},
    year={2024},
    organization={PMLR}
}
```

## License
This project is licensed under the MIT License.
