# ProbeX on Model-J

See [the full-weight experiment protocol](UPSTREAM_ORIGIN.md) for the pinned
source, setup, commands and interpretation of published results. The shared
[driver](../sane/modal_app.py) writes Markdown tables and JSON manifests to
the experiment volume. Use the protocol for this source-only snapshot.

## Confirmatory evaluation (0.3.0)

Run the shared driver with `--experiment probex --mode confirmatory` and
`--confirm-gpu-approved` for an approved run. The JSON report contains the
manifests, validation choices and paired intervals for all 16 evaluations.
The Markdown report gives the per-arm metrics.

At Model-J revision `2fcce061f5da34b7edcf2b38770287cde4b23bd3`, each tree
keeps the original 96 training and 24 validation checkpoints. Both trees
finish fitting before reading either test parquet. Within each official
201-row test split, rank by the SHA-256 digest of the JSON pair
`[revision, hf_model_id]`. Quarantine the exploratory prefix `[0:40]` and
use only `[40:120]` for confirmation. All 160 IDs must be distinct and absent
from the 320 prior IDs. Each download must match the LFS byte count and
SHA-256. Before scoring, reject duplicate holdout digests and collisions with
either tree's training or validation weights. Quarantined weights stay closed.

- `ProbeX` uses the upstream CLI defaults (128 probes, projection 128,
  representation 512) at layer 59. `ProbeX-Paper128` uses the dimensions
  from [Table 1 and Appendix H.1](https://arxiv.org/abs/2410.13569v3)
  ($r_U = r_V = r_T = 128$) at the same layer.
- `ProbeX-Paper128-ValLayer` selects the lowest validation BCE among
  ResNet indices (29, 59, 89, 101) or DINO indices (19, 39, 59, 73).
  Epoch selection retains upstream validation accuracy. Transfer uses the
  same list position in the target tree and resizes the target matrix to
  the source shape. List positions are a fixed correspondence, with no
  claim of equivalent architectural depth.
- Every arm is fit once in FP32. For each holdout model, start separately
  from its original weights for FP32, BF16 rounding, symmetric per-output
  INT8 (±127), and 64-element absmax NF4 blocks. Only convolution and linear
  weights change. Inference runs in FP32 after dequantization. Task 1 always
  predicts the original Model-J accuracy label.
- Task 2 category accuracy averages binary membership decisions (logit > 0)
  over checkpoints and classes. It does not measure exact 50-class set
  recovery. ROC-AUC averages over classes with both labels.
- The comparator with lowest source validation BCE among the three ProbeX
  variants is fixed across both targets, precisions and metrics. Ties keep
  the first listed choice. For Concept-Probes minus that comparator, report
  percentile 95% intervals from 2,000 paired checkpoint resamples (seed 32)
  for macro ROC-AUC, category accuracy, R² and Spearman ρ. Undefined draws
  are excluded per metric and the valid counts are recorded.

## Exploratory behavioral probes (0.2.0)

Every Model-J subject is fine-tuned on 50 of the 100 CIFAR-100 classes and has
a 50-way head whose outputs list those classes in an arbitrary order. Two kinds
of behavioral probe are run side by side on the same 320 checkpoints, and each
checkpoint is downloaded once for all of them.

**Generic noise probes (baseline).** The original panel of 96 smoothly
upsampled noise images. Sorted logits from a random or QR-selected subset of
the panel are resized into the shape of the probed weight matrix and fed to the
upstream ProbeX classifier (`Generic-Noise-64`, `Generic-Hybrid`,
`Generic-Shuffled`, `qr-16` to `qr-64`, `random-16` to `random-64`). Noise
images carry little information about which classes a subject has learned.

**Concept-targeted fingerprints.** The probe bank holds four images of each
CIFAR-100 class, chosen by a fixed hash ranking from the official training
split only; the test split, which defines each subject's reported accuracy, is
never opened. Both trees use the same direct antialiased bicubic resize
to 224 × 224 and ImageNet normalization (400 training images, zero test images). For each class the subject's logits on its four images are
reduced to eight statistics that do not depend on output order: maximum logit,
centred maximum logit, top-two margin, maximum probability, negative entropy,
centred free energy, and the peak and negative entropy of the class-averaged
prediction. The last two are high only when all four images land on the same
output. Each statistic is also z-scored across the 100 classes within the same
checkpoint, giving a `[100, 16]` fingerprint. These features are invariant
to output permutation. Across-concept standardization does not guarantee
invariance to the nonlinear effects of logit temperature scaling.

- `Concept-Probes` scores membership of every class with one small network
  shared across classes (under 15,000 parameters), and predicts accuracy with
  a ridge regression on 40 order-free summaries of the fingerprint. Validation
  data choose the checkpoint and the ridge penalty.
- `Concept-Hybrid` blends `Concept-Probes` with `DSProbe`; both blend weights
  are chosen on validation data.
- Because the shared network never sees weight shapes or output order, it
  transfers without retraining. Ablation runs report `ResNet → DINO` and
  `DINO → ResNet` next to the within-tree results.

Negative controls: `Concept-Shuffled` pairs each subject with another
subject's fingerprint; `Concept-Permuted` reorders the 100 classes with a fixed
derangement at evaluation, which keeps the accuracy features unchanged and
should remove category information; `Noise-Concept-Stats` applies the same
pipeline to 400 noise images grouped like the concept bank; `Train-Mean`
predicts training averages. All predictors and blend weights for both trees are
frozen before any test fold is read.

---

# Learning on Model Weights using Tree Experts
Official PyTorch Implementation for the "Learning on Model Weights using Tree Experts" paper (CVPR 2025).  
<p align="center">
    🌐 <a href="https://horwitz.ai/probex" target="_blank">Project</a> | 📃 <a href="https://arxiv.org/abs/2410.13569" target="_blank">Paper</a> | 🤗 <a href="https://huggingface.co/ProbeX" target="_blank">Dataset</a> <br>
</p>

![](imgs/poster.png)

___

> **Learning on Model Weights using Tree Experts**<br>
> Eliahu Horwitz*, Bar Cavia*, Jonathan Kahana*, Yedid Hoshen<br>
> <a href="https://arxiv.org/abs/2410.13569" target="_blank">https://arxiv.org/abs/2410.13569 </a> <br>
>
>**Abstract:** The number of publicly available models is rapidly increasing, yet most remain undocumented. 
> Users looking for suitable models for their tasks must first determine what each model does. 
> Training machine learning models to infer missing documentation directly from model weights is challenging, 
> as these weights often contain significant variation unrelated to model functionality (denoted nuisance). 
> Here, we identify a key property of real-world models: most public models belong to a small set of *Model Trees*, 
> where all models within a tree are fine-tuned from a common ancestor (e.g., a foundation model). 
> Importantly, we find that within each tree there is less nuisance variation between models. 
> Concretely, while learning across Model Trees requires complex architectures, even a linear classifier trained 
> on a single model layer often works within trees. While effective, these linear classifiers are computationally 
> expensive, especially when dealing with larger models that have many parameters. To address this, we introduce
> *Probing Experts* (ProbeX), a theoretically motivated and lightweight method. Notably, ProbeX is the first 
> probing method specifically designed to learn from the weights of a single hidden model layer.
> We demonstrate the effectiveness of ProbeX by predicting the categories in a model's training dataset based only
> on its weights. Excitingly, ProbeX can map the weights of Stable Diffusion into a weight-language embedding
> space, enabling model search via text, i.e., zero-shot model classification.


___



## Project Structure
This project consists of:
- `download_datasets.py` - script for downloading the Model-J dataset from Hugging Face.
- `train_discriminative_probex.py` - training ProbeX on the discriminative splits of the Model-J dataset.
- `train_generative_probex.py` - training ProbeX on the generative (LoRA) splits using CLIP-based zero-shot classification.
- `downstream_generative.py` - downstream evaluation tasks (OCC, kNN, retrieval) for generative models.



## Installation 
1.  Clone the repo:
```bash
git clone https://github.com/eliahuhorwitz/ProbeX.git
cd ProbeX
```
2. Create a new environment and install the libraries:
```bash
python3 -m venv ProbeX_venv
source ProbeX_venv/bin/activate
pip install -r requirements.txt
```

## Download the Model-J dataset
The Model-J dataset contains different subsets of discriminative and generative models, to download a subset of models run:
```bash
python download_datasets.py --dataset_subset=SUBSET_NAME
```
Where `SUBSET_NAME` can be one of the following:
- Discriminative: "SupViT", "DINO", "MAE", "ResNet"
- Generative: "SD_1k", "SD_200"

Each discriminative model is stored as a separate Hugging Face model repository. The generative models (SD_1k, SD_200) are each stored as a single Hugging Face model repository containing all LoRA weights. The download script handles both formats automatically, with built-in retry logic and resumable downloads — re-running the same command will skip already-downloaded files.

Each of the discriminative subsets is about 350GB and each generative subset is about 70GB, so we recommend starting with a single subset.

All model hyperparameters are available both as metadata inside each safetensor file and on the [Model-J dataset page](https://huggingface.co/datasets/ProbeX/Model-J).

## Running ProbeX
Below are examples for running ProbeX on the Model-J dataset subsets.   

### Discriminative Splits
ProbeX can be trained on the discriminative splits of the Model-J dataset to predict the categories in a model's training dataset. The training is done using the `train_discriminative_probex.py` script.
ProbeX trains an individual model per layer, to choose the best layer we use the validation set. 
The training script trains layers sequentially, the script supports specifying the start layer and the number of layers to train, allowing this to be distributed across multiple GPUs.

Below is an example of training a single layer, see `sbatch_run_discriminative_probex.sh` for an example of distributing the training of multiple layers across multiple GPUs.

#### ViT
```bash
python train_discriminative_probex.py --input_path="~/.cache/huggingface/assets/ProbeX/ModelJ/default/models/SupViT/" 
--output_path="ProbeX_outputs/SupViT" --is_resnet="False" --start_layer=59 --n_layers=1 
```

> [!TIP] 
> Different subsets may have different layers which work best. Based on our findings, these are the best layers for classifying the training categories:
> - SupViT: 59
> - DINO: 59
> - MAE: 64
> - ResNet: 59


> [!TIP] 
> Different tasks will likely have different best layers. If trying to classify different attributes (e.g., augmentation use, specific biases, optimization parameters) you should experiment with **all** layers and choose the best ones. 
 
### Generative Splits
ProbeX can be trained on the generative splits of the Model-J dataset to classify LoRA models using CLIP-based zero-shot classification. The training is done using the `train_generative_probex.py` script.

Similar to the discriminative setting, ProbeX trains an individual model per layer. See `sbatch_run_generative_probex.sh` for an example of distributing the training across multiple GPUs.

```bash
python train_generative_probex.py --input_path="~/.cache/huggingface/assets/ProbeX/ModelJ/default/models/SD_200/" 
--output_path="ProbeX_outputs/SD_200/results" --subset=SD_200 --start_layer=46 --n_layers=1
```

> [!TIP] 
> Based on our findings, the best layer for classifying the training categories in the generative splits is layer **46**.

#### Downstream Tasks
After training, the learned representations can be evaluated on downstream tasks using `downstream_generative.py`:
```bash
python downstream_generative.py --task=all --input_path="~/.cache/huggingface/assets/ProbeX/ModelJ/default/models/SD_200/" 
--checkpoint_path="<PATH_TO_CHECKPOINT>" --subset=SD_200 --layer_idx=46 
```
Supported tasks: `occ` (one-class classification), `occ_ledoit`, `knn`, `retrieval`, `all`.

___

## Citation
If you find this useful for your research, please use the following.

```
@InProceedings{Horwitz_2025_CVPR,
    author    = {Horwitz, Eliahu and Cavia, Bar and Kahana, Jonathan and Hoshen, Yedid},
    title     = {Learning on Model Weights using Tree Experts},
    booktitle = {Proceedings of the Computer Vision and Pattern Recognition Conference (CVPR)},
    month     = {June},
    year      = {2025},
    pages     = {20468-20478}
}
```


## Acknowledgments
- The project makes extensive use of the different Hugging Face libraries (e.g. [Diffusers](https://huggingface.co/docs/diffusers/en/index), [PEFT](https://huggingface.co/docs/peft/en/index), [Transformers](https://huggingface.co/docs/transformers/en/index)).
- The [Model-J dataset](https://huggingface.co/ProbeX) is hosted on Hugging Face.


