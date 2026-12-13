# SANE on CIFAR model zoos

On CIFAR-10, MUAT improved accuracy ranking and generalization-gap prediction
over the upstream arm. It also improved one-epoch warm starts, although freshly
sampled networks performed worse. On CIFAR-100, the training-mean probe code
gave the highest warm-start accuracy.

## Functional decoding protocol (0.2.0)

The tables below describe the previous comparison. The new `functional`
mode has no reported results yet. It checks the same split digests and
autoencoder parameter counts before accepting scores.

Each zoo runs SANE first, then MUAT-Functional, MUAT-RealProbes,
Functional-Only, Task-Shuffled, Constant-Code and Train-Fold Mean.
MUAT-Functional is the primary comparison. MUAT-RealProbes keeps the
conditioning alone. Functional-Only keeps the additional objective alone.
The final three controls retain the objective while replacing the code with
a different trajectory's code at the same epoch, ones or the training mean.

The [package settings](../../weight-decoding/configs/) fix a bank of 100
normalized CIFAR training images, ten per class for CNN3 and one per class
for ResNet-18. The projector fits only training-network logits. It combines
standardized logits, entropy, probability margins and classwise mean confidence.
The 128 coordinates have a target RMS of 0.25 and zero padding beyond the
observed rank. Joint KDE receives the paired training codes once, before
sampling. The sampler decodes directly, so an encoder hook alone cannot
change its draws.

All arms keep the original two-view training schedule and contrastive head.
The head requires 64 CNN tokens or 256 ResNet tokens. An auxiliary pass
through the same encoder and decoder adds KL at temperature 2 with weight
0.1. For CNN3 this pass decodes all 93 tokens (10,853 weights and biases)
and executes the reconstructed classifier in evaluation mode. For ResNet-18
it decodes all 200 classifier tokens and uses the teacher's pooled features.
The ResNet loss also measures activation-weighted error on complete rows
in the sampled window, using up to 32 real input patches per layer.
These passes add computation without adding trainable parameters.

Property prediction still uses all held-out checkpoints. Direct reconstruction
scores one final checkpoint per held-out trajectory (11 networks, epoch 25
or 60). After training-image BatchNorm refresh where applicable, the runner
reports mean CIFAR test accuracy and top-1 agreement with the original
network before any SGD on the reconstruction. Each completed arm replaces
`sane-functional-<zoo>.partial.json` in the run directory and commits the volume.

From the repository root, run the CPU checks first. Each GPU command
requires approval.

```sh
modal run experiments/sane/modal_app.py --experiment sane --mode preflight
modal run experiments/sane/modal_app.py --experiment sane --mode functional --zoo cnn --confirm-gpu-approved
modal run experiments/sane/modal_app.py --experiment sane --mode functional --zoo resnet --confirm-gpu-approved
```

## Reading the results

This is an adapted bounded-slice use of upstream SANE kernels. Each zoo has
64 trajectories split 44 / 9 / 11 for training, validation and test. CNN
epochs 21–25 stay together. ResNet-18 contributes only epoch 60. The
[protocol](UPSTREAM_ORIGIN.md) describes training and the [driver](modal_app.py).

The first four columns score test accuracy prediction. The next four score
the train-minus-test gap. Each group reports R², MAE, Kendall τ and Spearman ρ.
The final columns average two KDE-sampled networks per arm. The runner refreshes
BatchNorm buffers where present on training images, measures sampled accuracy,
then measures warm-start accuracy after one epoch of SGD. Dashes mark missing
metrics. Decimal ties round half up after removing floating-point noise.

**Train-Fold Mean** means training-mean probe code with live checkpoint weight
tokens. Only the behavioral code is fixed. Each checkpoint's weights still
pass through the autoencoder and its embedding enters the ridge readout,
so predictions and ranks can vary. Constant-Code uses ones instead.

## CIFAR-10 CNN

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

## CIFAR-100 ResNet-18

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
