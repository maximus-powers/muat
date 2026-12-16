# ProbeX on Model-J

On 160 fresh checkpoints, **Concept-Targeted** predicted class membership
across architectures with FP32 macro ROC-AUC of **0.9311** from ResNet-101
to DINO ViT-B and **0.9099** in reverse. The corresponding weight-based
comparators scored **0.5046** and **0.4998**. The advantage depended on the
target and precision. With NF4 weights, behavioral probes fell close to
chance on ResNet-101 but retained nearly all their ROC-AUC on DINO ViT-B.

## Confirmatory results

**0.3.0** tests the exploratory transfer finding on new subjects. The headline
contrast is FP32 macro class-membership ROC-AUC for Concept-Targeted minus
the ProbeX comparator selected on source validation (alongside paired category
accuracy, R² and Spearman ρ). Each direction has 80
target checkpoints. The two directions are reported separately.

| Transfer | Concept-Targeted | Comparator | Comparator AUC | Δ AUC [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| ResNet → DINO | 0.9311 | ProbeX-Paper128 | 0.5046 | 0.4265 [0.3969, 0.4530] |
| DINO → ResNet | 0.9099 | ProbeX-Paper128-ValLayer | 0.4998 | 0.4102 [0.3935, 0.4251] |

[Selection](#validation-and-layer-transfer) · [All scores](#scores-by-precision) ·
[Paired intervals](#paired-bootstrap) · [Run provenance](#run-provenance) ·
[Source and commands](UPSTREAM_ORIGIN.md)

### What the probes measure

**Concept-Targeted** is `Concept-Probes` in the code and
`Upstream + MUAT Behavioral Probes` in the receipt. Each checkpoint processes
400 class-indexed CIFAR-100 training images, four per class. These images
can overlap subject training data. Zero test images were deserialized.
Both trees use the same antialiased bicubic resize to 224 × 224 and ImageNet
normalization in place of their native resize and crop pipelines.

For membership (Task 2), a shared 9,098-parameter MLP uses eight logit-derived
statistics standardized across concepts within each checkpoint, then scaled
using training-fold statistics. Permuting output columns preserves these
features. Changing logit temperature can change them. Category accuracy is
the fraction of correct binary decisions (`logit > 0`) across 100 classes and
all subjects. Exact recovery of a subject's 50-class set is a different task.
Macro ROC-AUC and mAP average over classes with both outcomes.

For subject accuracy (Task 1), Ridge fits 40 coefficients and an intercept
to sorted summaries of the raw statistics. Sorting makes this prediction
invariant to Concept-Permuted by construction. On DINO → ResNet FP32, the
strong ranking (Spearman ρ = +0.9024) coexists with poor calibration
(R² = -1.1821), consistent with a mean offset between trees.

### Validation and layer transfer

Each tree uses 96 training and 24 validation subjects. Upstream Code Repro
(`ProbeX`) uses layer 59 and representation width 512. ProbeX-Paper128 uses
layer 59 with paper widths `r_U = r_V = r_T = 128`. ProbeX-Paper128-ValLayer
uses those widths and searches four layers by validation binary cross-entropy
(BCE), retaining upstream epoch selection by validation accuracy. This bounded
search covers only a subset of the [Appendix H.1](https://arxiv.org/pdf/2410.13569)
protocol, which searches all layers on a 70/10/20 split (1,000 models per tree).

**Layer validation BCE** (`layer_validation_bce`) lists the four candidates in
order. Transfer takes the winning list position in the target tree and resizes
its tensor to the source shape. The positions need not have comparable depth.

| Source | Layer 1 | BCE | Layer 2 | BCE | Layer 3 | BCE | Layer 4 | BCE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet | 29 | 0.75456828 | 59 | 0.72473907 | 89 | 0.74373090 | 101 | 0.81697023 |
| DINO | 19 | 1.46210170 | 39 | 1.85288739 | 59 | 2.68530226 | 73 | 0.79235822 |

**Comparator validation BCE** (`comparator_validation_bce`) selects the
lowest-loss ProbeX variant, with ties resolved in column order. The same
choice applies to every target, metric and precision for that source.

| Source | Upstream Code Repro | ProbeX-Paper128 | ProbeX-Paper128-ValLayer | Selected comparator |
| --- | ---: | ---: | ---: | ---: |
| ResNet | 0.74872136 | 0.72473907 | 0.72473907 | ProbeX-Paper128 |
| DINO | 1.94174910 | 2.68530226 | 0.79235822 | ProbeX-Paper128-ValLayer |

The `source_selected_layer` and `target_selected_layer` fields describe
ValLayer only. The fixed-layer arms always read layer 59, even when the
mapped ValLayer index differs.

| FP32 evaluation | Source selected layer | Target selected layer | Selected comparator |
| --- | ---: | ---: | ---: |
| ResNet | 59 | 59 | ProbeX-Paper128 |
| DINO | 73 | 73 | ProbeX-Paper128-ValLayer |
| ResNet → DINO | 59 | 39 | ProbeX-Paper128 |
| DINO → ResNet | 73 | 101 | ProbeX-Paper128-ValLayer |

### What changes with precision

Every predictor was fit once in FP32. For each precision the subject starts
from its clean FP32 state dictionary. Only `Conv2d` and `Linear` weights
change. BF16 rounds the weights, symmetric INT8 uses a scale per output
channel, and 4-bit NormalFloat (NF4) uses absolute maxima in blocks of 64.
All forward inference runs in FP32 after the round trip. Weight-based arms
read dequantized tensors. The targets remain the original Model-J FP32
accuracy and class-subset labels throughout.

- **DINO ViT-B** retained nearly all Concept-Targeted ROC-AUC from FP32 to
  NF4, going from 0.9450 to 0.9445 within-tree and 0.9311 to 0.9310 from
  ResNet.
- **ResNet-101** remained close to FP32 under INT8, going from 0.9376 to
  0.9318 within-tree and 0.9099 to 0.9038 from DINO. Under NF4, predicted
  membership ROC-AUC dropped to **0.5353** and **0.5228**, respectively. Task 1
  retained some rank information (ρ = 0.6970 and 0.6069).
- Uncalibrated block-64 NF4 affects every convolution of the 101-layer
  ResNet while BatchNorm keeps its original running statistics. The drop in
  predicted membership AUC is consistent with corruption of the subject's
  forward activations, though the study did not directly measure quantized
  subject accuracy, recalibrate BatchNorm or separately isolate the causal
  contribution of that mismatch. ProbeX-Paper128 bypasses the forward pass
  and reads one dequantized layer-59 tensor against the original labels.
  Its NF4 ROC-AUC was 0.6553 within ResNet, 0.5099 from ResNet to DINO
  (ValLayer 0.4965) and 0.5031 from DINO to ResNet.

### Scores by precision

Each table reports 12 arms on the same 80 checkpoints for a given target.
The first four metrics concern class membership and the last four concern
subject accuracy. A dash marks an undefined correlation. Values use four
decimal places with decimal ties rounded half up.

#### ResNet FP32

| Method | Category accuracy | Macro ROC-AUC | mAP | Eligible classes | R² | Spearman ρ | MAE | Kendall τ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Upstream Code Repro | 0.6304 | 0.6917 | 0.6899 | 100 | 0.6142 | 0.5953 | 0.0374 | 0.4379 |
| ProbeX-Paper128 | 0.6058 | 0.6685 | 0.6680 | 100 | 0.6180 | 0.6525 | 0.0367 | 0.4885 |
| ProbeX-Paper128-ValLayer | 0.6058 | 0.6685 | 0.6680 | 100 | 0.6180 | 0.6525 | 0.0367 | 0.4885 |
| DSProbe | 0.6346 | 0.6879 | 0.6859 | 100 | 0.6436 | 0.5629 | 0.0353 | 0.4068 |
| Concept-Targeted | 0.8633 | 0.9376 | 0.9332 | 100 | 0.9394 | 0.9022 | 0.0136 | 0.7450 |
| Concept-Hybrid | 0.8678 | 0.9432 | 0.9404 | 100 | 0.9392 | 0.8965 | 0.0137 | 0.7342 |
| Generic-Noise-64 | 0.4971 | 0.4996 | 0.5286 | 100 | 0.1225 | 0.5485 | 0.0528 | 0.3973 |
| qr-64 | 0.5013 | 0.5062 | 0.5318 | 100 | -0.0692 | 0.5825 | 0.0560 | 0.4315 |
| Concept-Shuffled | 0.4934 | 0.4855 | 0.5183 | 100 | -0.2776 | -0.0343 | 0.0621 | -0.0282 |
| Concept-Permuted | 0.4925 | 0.4866 | 0.5158 | 100 | 0.9394 | 0.9022 | 0.0136 | 0.7450 |
| Noise-Concept-Stats | 0.5011 | 0.5017 | 0.5266 | 100 | 0.7917 | 0.7202 | 0.0266 | 0.5436 |
| Train-Mean | 0.4953 | 0.5000 | 0.5000 | 100 | -0.0509 | - | 0.0547 | - |

#### DINO FP32

| Method | Category accuracy | Macro ROC-AUC | mAP | Eligible classes | R² | Spearman ρ | MAE | Kendall τ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Upstream Code Repro | 0.5719 | 0.5844 | 0.5888 | 100 | 0.5251 | 0.7654 | 0.0842 | 0.5803 |
| ProbeX-Paper128 | 0.5565 | 0.5669 | 0.5728 | 100 | 0.4286 | 0.7634 | 0.0917 | 0.5708 |
| ProbeX-Paper128-ValLayer | 0.5135 | 0.5247 | 0.5437 | 100 | 0.6666 | 0.7705 | 0.0823 | 0.5854 |
| DSProbe | 0.5680 | 0.5856 | 0.5919 | 100 | 0.7195 | 0.7798 | 0.0690 | 0.5974 |
| Concept-Targeted | 0.8574 | 0.9450 | 0.9414 | 100 | 0.9933 | 0.9283 | 0.0145 | 0.7849 |
| Concept-Hybrid | 0.8594 | 0.9441 | 0.9411 | 100 | 0.9933 | 0.9283 | 0.0145 | 0.7849 |
| Generic-Noise-64 | 0.5080 | 0.5035 | 0.5294 | 100 | 0.5299 | 0.5374 | 0.1289 | 0.3467 |
| qr-64 | 0.5065 | 0.5078 | 0.5322 | 100 | 0.5285 | 0.5315 | 0.1299 | 0.3378 |
| Concept-Shuffled | 0.5081 | 0.5006 | 0.5224 | 100 | -0.0461 | -0.1086 | 0.1870 | -0.0681 |
| Concept-Permuted | 0.5009 | 0.5006 | 0.5240 | 100 | 0.9933 | 0.9283 | 0.0145 | 0.7849 |
| Noise-Concept-Stats | 0.4963 | 0.5009 | 0.5249 | 100 | 0.6883 | 0.5089 | 0.1114 | 0.3454 |
| Train-Mean | 0.4978 | 0.5000 | 0.5000 | 100 | -0.0350 | - | 0.1856 | - |

#### ResNet → DINO FP32

| Method | Category accuracy | Macro ROC-AUC | mAP | Eligible classes | R² | Spearman ρ | MAE | Kendall τ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Upstream Code Repro | 0.4959 | 0.5102 | 0.5339 | 100 | -0.0020 | -0.0660 | 0.2152 | -0.0681 |
| ProbeX-Paper128 | 0.4940 | 0.5046 | 0.5273 | 100 | -0.0255 | 0.0467 | 0.2287 | 0.0130 |
| ProbeX-Paper128-ValLayer | 0.4989 | 0.4896 | 0.5186 | 100 | -0.0012 | 0.2757 | 0.2195 | 0.1814 |
| DSProbe | 0.4935 | 0.5045 | 0.5320 | 100 | -4.0436 | -0.0613 | 0.4915 | -0.0415 |
| Concept-Targeted | 0.8488 | 0.9311 | 0.9211 | 100 | 0.4319 | 0.8247 | 0.1691 | 0.6525 |
| Concept-Hybrid | 0.6116 | 0.9310 | 0.9210 | 100 | 0.3822 | 0.8253 | 0.1833 | 0.6525 |
| Generic-Noise-64 | 0.5031 | 0.5149 | 0.5343 | 100 | -0.9059 | 0.1171 | 0.3160 | 0.0655 |
| qr-64 | 0.5011 | 0.5011 | 0.5266 | 100 | -0.2860 | 0.1349 | 0.2684 | 0.0750 |
| Concept-Shuffled | 0.5053 | 0.5009 | 0.5254 | 100 | -2.2015 | 0.1253 | 0.3444 | 0.0795 |
| Concept-Permuted | 0.5000 | 0.4973 | 0.5233 | 100 | 0.4319 | 0.8247 | 0.1691 | 0.6525 |
| Noise-Concept-Stats | 0.5028 | 0.5032 | 0.5240 | 100 | 0.0217 | 0.4259 | 0.2233 | 0.2682 |
| Train-Mean | 0.5023 | 0.5000 | 0.5000 | 100 | -0.0910 | - | 0.1730 | - |

#### DINO → ResNet FP32

| Method | Category accuracy | Macro ROC-AUC | mAP | Eligible classes | R² | Spearman ρ | MAE | Kendall τ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Upstream Code Repro | 0.4909 | 0.4972 | 0.5195 | 100 | -1.0242 | 0.0388 | 0.0958 | 0.0332 |
| ProbeX-Paper128 | 0.4978 | 0.4961 | 0.5222 | 100 | -7.5928 | -0.1486 | 0.2152 | -0.1073 |
| ProbeX-Paper128-ValLayer | 0.4898 | 0.4998 | 0.5258 | 100 | -30.6212 | -0.4041 | 0.4069 | -0.2929 |
| DSProbe | 0.5021 | 0.4972 | 0.5191 | 100 | -115.1424 | -0.3624 | 0.8089 | -0.2555 |
| Concept-Targeted | 0.8370 | 0.9099 | 0.8991 | 100 | -1.1821 | 0.9024 | 0.0613 | 0.7507 |
| Concept-Hybrid | 0.7759 | 0.9102 | 0.8991 | 100 | -1.1821 | 0.9024 | 0.0613 | 0.7507 |
| Generic-Noise-64 | 0.5056 | 0.5154 | 0.5368 | 100 | -173.5173 | -0.4161 | 0.9436 | -0.3017 |
| qr-64 | 0.4958 | 0.5056 | 0.5290 | 100 | -342.4707 | -0.5059 | 1.3288 | -0.3625 |
| Concept-Shuffled | 0.5003 | 0.4970 | 0.5246 | 100 | -0.1520 | -0.0211 | 0.0615 | -0.0073 |
| Concept-Permuted | 0.4973 | 0.4891 | 0.5174 | 100 | -1.1821 | 0.9024 | 0.0613 | 0.7507 |
| Noise-Concept-Stats | 0.4956 | 0.4926 | 0.5226 | 100 | -56.5692 | 0.2683 | 0.5401 | 0.1896 |
| Train-Mean | 0.4988 | 0.5000 | 0.5000 | 100 | -0.3563 | - | 0.0720 | - |

<details>
<summary>BF16 results for both trees and transfer directions</summary>

#### ResNet BF16

| Method | Category accuracy | Macro ROC-AUC | mAP | Eligible classes | R² | Spearman ρ | MAE | Kendall τ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Upstream Code Repro | 0.6298 | 0.6915 | 0.6898 | 100 | 0.6153 | 0.5963 | 0.0373 | 0.4391 |
| ProbeX-Paper128 | 0.6066 | 0.6686 | 0.6680 | 100 | 0.6192 | 0.6511 | 0.0366 | 0.4879 |
| ProbeX-Paper128-ValLayer | 0.6066 | 0.6686 | 0.6680 | 100 | 0.6192 | 0.6511 | 0.0366 | 0.4879 |
| DSProbe | 0.6345 | 0.6879 | 0.6856 | 100 | 0.6436 | 0.5618 | 0.0353 | 0.4075 |
| Concept-Targeted | 0.8629 | 0.9368 | 0.9329 | 100 | 0.9395 | 0.9053 | 0.0138 | 0.7481 |
| Concept-Hybrid | 0.8665 | 0.9423 | 0.9400 | 100 | 0.9393 | 0.8975 | 0.0138 | 0.7348 |
| Generic-Noise-64 | 0.5011 | 0.5024 | 0.5296 | 100 | 0.1105 | 0.5408 | 0.0532 | 0.3942 |
| qr-64 | 0.5020 | 0.5084 | 0.5334 | 100 | -0.0933 | 0.5795 | 0.0563 | 0.4328 |
| Concept-Shuffled | 0.4915 | 0.4839 | 0.5175 | 100 | -0.2842 | -0.0411 | 0.0623 | -0.0282 |
| Concept-Permuted | 0.4936 | 0.4884 | 0.5164 | 100 | 0.9395 | 0.9053 | 0.0138 | 0.7481 |
| Noise-Concept-Stats | 0.4990 | 0.5034 | 0.5290 | 100 | 0.7914 | 0.7191 | 0.0266 | 0.5423 |
| Train-Mean | 0.4953 | 0.5000 | 0.5000 | 100 | -0.0509 | - | 0.0547 | - |

#### DINO BF16

| Method | Category accuracy | Macro ROC-AUC | mAP | Eligible classes | R² | Spearman ρ | MAE | Kendall τ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Upstream Code Repro | 0.5723 | 0.5843 | 0.5887 | 100 | 0.5251 | 0.7654 | 0.0842 | 0.5803 |
| ProbeX-Paper128 | 0.5563 | 0.5670 | 0.5729 | 100 | 0.4286 | 0.7628 | 0.0917 | 0.5696 |
| ProbeX-Paper128-ValLayer | 0.5138 | 0.5247 | 0.5438 | 100 | 0.6665 | 0.7707 | 0.0823 | 0.5860 |
| DSProbe | 0.5689 | 0.5858 | 0.5920 | 100 | 0.7195 | 0.7834 | 0.0690 | 0.6006 |
| Concept-Targeted | 0.8576 | 0.9450 | 0.9414 | 100 | 0.9933 | 0.9283 | 0.0145 | 0.7849 |
| Concept-Hybrid | 0.8598 | 0.9441 | 0.9411 | 100 | 0.9933 | 0.9283 | 0.0145 | 0.7849 |
| Generic-Noise-64 | 0.5075 | 0.5034 | 0.5296 | 100 | 0.5295 | 0.5366 | 0.1289 | 0.3467 |
| qr-64 | 0.5060 | 0.5078 | 0.5321 | 100 | 0.5279 | 0.5311 | 0.1300 | 0.3391 |
| Concept-Shuffled | 0.5080 | 0.5005 | 0.5222 | 100 | -0.0461 | -0.1075 | 0.1870 | -0.0681 |
| Concept-Permuted | 0.5009 | 0.5006 | 0.5241 | 100 | 0.9933 | 0.9283 | 0.0145 | 0.7849 |
| Noise-Concept-Stats | 0.4965 | 0.5010 | 0.5250 | 100 | 0.6881 | 0.5094 | 0.1114 | 0.3461 |
| Train-Mean | 0.4978 | 0.5000 | 0.5000 | 100 | -0.0350 | - | 0.1856 | - |

#### ResNet → DINO BF16

| Method | Category accuracy | Macro ROC-AUC | mAP | Eligible classes | R² | Spearman ρ | MAE | Kendall τ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Upstream Code Repro | 0.4960 | 0.5101 | 0.5339 | 100 | -0.0020 | -0.0662 | 0.2152 | -0.0674 |
| ProbeX-Paper128 | 0.4939 | 0.5045 | 0.5273 | 100 | -0.0255 | 0.0471 | 0.2287 | 0.0130 |
| ProbeX-Paper128-ValLayer | 0.4989 | 0.4891 | 0.5182 | 100 | -0.0012 | 0.2768 | 0.2195 | 0.1820 |
| DSProbe | 0.4935 | 0.5046 | 0.5321 | 100 | -4.0436 | -0.0650 | 0.4915 | -0.0446 |
| Concept-Targeted | 0.8488 | 0.9311 | 0.9211 | 100 | 0.4319 | 0.8247 | 0.1691 | 0.6525 |
| Concept-Hybrid | 0.6116 | 0.9310 | 0.9210 | 100 | 0.3822 | 0.8253 | 0.1833 | 0.6525 |
| Generic-Noise-64 | 0.5031 | 0.5149 | 0.5344 | 100 | -0.9057 | 0.1181 | 0.3160 | 0.0649 |
| qr-64 | 0.5010 | 0.5012 | 0.5267 | 100 | -0.2857 | 0.1360 | 0.2684 | 0.0763 |
| Concept-Shuffled | 0.5045 | 0.5010 | 0.5253 | 100 | -2.2016 | 0.1253 | 0.3444 | 0.0795 |
| Concept-Permuted | 0.5000 | 0.4973 | 0.5232 | 100 | 0.4319 | 0.8247 | 0.1691 | 0.6525 |
| Noise-Concept-Stats | 0.5033 | 0.5032 | 0.5237 | 100 | 0.0217 | 0.4299 | 0.2233 | 0.2707 |
| Train-Mean | 0.5023 | 0.5000 | 0.5000 | 100 | -0.0910 | - | 0.1730 | - |

#### DINO → ResNet BF16

| Method | Category accuracy | Macro ROC-AUC | mAP | Eligible classes | R² | Spearman ρ | MAE | Kendall τ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Upstream Code Repro | 0.4909 | 0.4972 | 0.5193 | 100 | -1.0256 | 0.0280 | 0.0958 | 0.0237 |
| ProbeX-Paper128 | 0.4976 | 0.4963 | 0.5218 | 100 | -7.5933 | -0.1683 | 0.2152 | -0.1181 |
| ProbeX-Paper128-ValLayer | 0.4900 | 0.4999 | 0.5258 | 100 | -30.6060 | -0.4030 | 0.4068 | -0.2916 |
| DSProbe | 0.5023 | 0.4966 | 0.5186 | 100 | -115.1392 | -0.3754 | 0.8089 | -0.2625 |
| Concept-Targeted | 0.8385 | 0.9096 | 0.8987 | 100 | -1.1926 | 0.9011 | 0.0618 | 0.7494 |
| Concept-Hybrid | 0.7749 | 0.9095 | 0.8984 | 100 | -1.1926 | 0.9011 | 0.0618 | 0.7494 |
| Generic-Noise-64 | 0.5050 | 0.5157 | 0.5371 | 100 | -174.4528 | -0.4152 | 0.9461 | -0.3024 |
| qr-64 | 0.4954 | 0.5060 | 0.5298 | 100 | -342.6419 | -0.5113 | 1.3299 | -0.3688 |
| Concept-Shuffled | 0.4970 | 0.4947 | 0.5226 | 100 | -0.1512 | -0.0153 | 0.0615 | -0.0022 |
| Concept-Permuted | 0.4968 | 0.4919 | 0.5177 | 100 | -1.1926 | 0.9011 | 0.0618 | 0.7494 |
| Noise-Concept-Stats | 0.4950 | 0.4936 | 0.5227 | 100 | -55.9929 | 0.2720 | 0.5377 | 0.1947 |
| Train-Mean | 0.4988 | 0.5000 | 0.5000 | 100 | -0.3563 | - | 0.0720 | - |

</details>

<details>
<summary>INT8 results for both trees and transfer directions</summary>

#### ResNet INT8

| Method | Category accuracy | Macro ROC-AUC | mAP | Eligible classes | R² | Spearman ρ | MAE | Kendall τ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Upstream Code Repro | 0.6301 | 0.6906 | 0.6893 | 100 | 0.6166 | 0.5985 | 0.0372 | 0.4379 |
| ProbeX-Paper128 | 0.6025 | 0.6678 | 0.6679 | 100 | 0.6221 | 0.6556 | 0.0365 | 0.4911 |
| ProbeX-Paper128-ValLayer | 0.6025 | 0.6678 | 0.6679 | 100 | 0.6221 | 0.6556 | 0.0365 | 0.4911 |
| DSProbe | 0.6330 | 0.6866 | 0.6849 | 100 | 0.6448 | 0.5517 | 0.0353 | 0.3999 |
| Concept-Targeted | 0.8566 | 0.9318 | 0.9274 | 100 | 0.9327 | 0.9061 | 0.0145 | 0.7513 |
| Concept-Hybrid | 0.8648 | 0.9385 | 0.9362 | 100 | 0.9331 | 0.8956 | 0.0146 | 0.7329 |
| Generic-Noise-64 | 0.5038 | 0.5037 | 0.5331 | 100 | 0.1416 | 0.5562 | 0.0534 | 0.4056 |
| qr-64 | 0.5039 | 0.5096 | 0.5365 | 100 | -0.0320 | 0.6048 | 0.0549 | 0.4581 |
| Concept-Shuffled | 0.4861 | 0.4853 | 0.5164 | 100 | -0.2249 | 0.0455 | 0.0615 | 0.0263 |
| Concept-Permuted | 0.4941 | 0.4891 | 0.5211 | 100 | 0.9327 | 0.9061 | 0.0145 | 0.7513 |
| Noise-Concept-Stats | 0.5063 | 0.5080 | 0.5293 | 100 | 0.7973 | 0.7305 | 0.0269 | 0.5594 |
| Train-Mean | 0.4953 | 0.5000 | 0.5000 | 100 | -0.0509 | - | 0.0547 | - |

#### DINO INT8

| Method | Category accuracy | Macro ROC-AUC | mAP | Eligible classes | R² | Spearman ρ | MAE | Kendall τ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Upstream Code Repro | 0.5721 | 0.5841 | 0.5885 | 100 | 0.5254 | 0.7625 | 0.0842 | 0.5772 |
| ProbeX-Paper128 | 0.5556 | 0.5672 | 0.5729 | 100 | 0.4292 | 0.7632 | 0.0916 | 0.5696 |
| ProbeX-Paper128-ValLayer | 0.5150 | 0.5248 | 0.5438 | 100 | 0.6670 | 0.7730 | 0.0821 | 0.5879 |
| DSProbe | 0.5681 | 0.5858 | 0.5919 | 100 | 0.7197 | 0.7791 | 0.0690 | 0.5962 |
| Concept-Targeted | 0.8573 | 0.9451 | 0.9415 | 100 | 0.9933 | 0.9279 | 0.0145 | 0.7855 |
| Concept-Hybrid | 0.8586 | 0.9442 | 0.9414 | 100 | 0.9933 | 0.9279 | 0.0145 | 0.7855 |
| Generic-Noise-64 | 0.5079 | 0.5033 | 0.5297 | 100 | 0.5299 | 0.5302 | 0.1288 | 0.3423 |
| qr-64 | 0.5045 | 0.5078 | 0.5318 | 100 | 0.5277 | 0.5334 | 0.1299 | 0.3410 |
| Concept-Shuffled | 0.5071 | 0.5006 | 0.5230 | 100 | -0.0461 | -0.1061 | 0.1870 | -0.0681 |
| Concept-Permuted | 0.5005 | 0.5007 | 0.5244 | 100 | 0.9933 | 0.9279 | 0.0145 | 0.7855 |
| Noise-Concept-Stats | 0.4981 | 0.5010 | 0.5247 | 100 | 0.6880 | 0.5053 | 0.1114 | 0.3435 |
| Train-Mean | 0.4978 | 0.5000 | 0.5000 | 100 | -0.0350 | - | 0.1856 | - |

#### ResNet → DINO INT8

| Method | Category accuracy | Macro ROC-AUC | mAP | Eligible classes | R² | Spearman ρ | MAE | Kendall τ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Upstream Code Repro | 0.4963 | 0.5106 | 0.5342 | 100 | -0.0021 | -0.0774 | 0.2152 | -0.0750 |
| ProbeX-Paper128 | 0.4946 | 0.5052 | 0.5276 | 100 | -0.0257 | 0.0431 | 0.2287 | 0.0092 |
| ProbeX-Paper128-ValLayer | 0.4993 | 0.4890 | 0.5181 | 100 | -0.0012 | 0.2742 | 0.2196 | 0.1795 |
| DSProbe | 0.4933 | 0.5045 | 0.5323 | 100 | -4.0440 | -0.0555 | 0.4915 | -0.0339 |
| Concept-Targeted | 0.8485 | 0.9310 | 0.9209 | 100 | 0.4319 | 0.8235 | 0.1691 | 0.6513 |
| Concept-Hybrid | 0.6116 | 0.9312 | 0.9210 | 100 | 0.3823 | 0.8254 | 0.1833 | 0.6525 |
| Generic-Noise-64 | 0.5023 | 0.5148 | 0.5343 | 100 | -0.9032 | 0.1128 | 0.3158 | 0.0624 |
| qr-64 | 0.5009 | 0.5013 | 0.5269 | 100 | -0.2864 | 0.1314 | 0.2685 | 0.0731 |
| Concept-Shuffled | 0.5043 | 0.5010 | 0.5256 | 100 | -2.1996 | 0.1252 | 0.3443 | 0.0795 |
| Concept-Permuted | 0.5003 | 0.4973 | 0.5231 | 100 | 0.4319 | 0.8235 | 0.1691 | 0.6513 |
| Noise-Concept-Stats | 0.5016 | 0.5032 | 0.5242 | 100 | 0.0216 | 0.4318 | 0.2233 | 0.2713 |
| Train-Mean | 0.5023 | 0.5000 | 0.5000 | 100 | -0.0910 | - | 0.1730 | - |

#### DINO → ResNet INT8

| Method | Category accuracy | Macro ROC-AUC | mAP | Eligible classes | R² | Spearman ρ | MAE | Kendall τ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Upstream Code Repro | 0.4906 | 0.4948 | 0.5190 | 100 | -1.0330 | -0.1053 | 0.0958 | -0.0801 |
| ProbeX-Paper128 | 0.4969 | 0.4957 | 0.5215 | 100 | -7.6332 | -0.1396 | 0.2156 | -0.0972 |
| ProbeX-Paper128-ValLayer | 0.4901 | 0.4996 | 0.5256 | 100 | -30.5479 | -0.3947 | 0.4066 | -0.2821 |
| DSProbe | 0.5023 | 0.4973 | 0.5222 | 100 | -115.4829 | -0.3140 | 0.8100 | -0.2245 |
| Concept-Targeted | 0.8291 | 0.9038 | 0.8925 | 100 | -1.4703 | 0.8922 | 0.0674 | 0.7348 |
| Concept-Hybrid | 0.7613 | 0.9038 | 0.8926 | 100 | -1.4703 | 0.8922 | 0.0674 | 0.7348 |
| Generic-Noise-64 | 0.5048 | 0.5125 | 0.5363 | 100 | -172.5837 | -0.4325 | 0.9395 | -0.3138 |
| qr-64 | 0.4959 | 0.5060 | 0.5297 | 100 | -343.8707 | -0.5123 | 1.3302 | -0.3714 |
| Concept-Shuffled | 0.5040 | 0.5025 | 0.5285 | 100 | -0.1572 | -0.0386 | 0.0618 | -0.0098 |
| Concept-Permuted | 0.4951 | 0.4919 | 0.5205 | 100 | -1.4703 | 0.8922 | 0.0674 | 0.7348 |
| Noise-Concept-Stats | 0.4998 | 0.5019 | 0.5298 | 100 | -55.1533 | 0.2466 | 0.5337 | 0.1757 |
| Train-Mean | 0.4988 | 0.5000 | 0.5000 | 100 | -0.3563 | - | 0.0720 | - |

</details>

<details>
<summary>NF4 results for both trees and transfer directions</summary>

#### ResNet NF4

| Method | Category accuracy | Macro ROC-AUC | mAP | Eligible classes | R² | Spearman ρ | MAE | Kendall τ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Upstream Code Repro | 0.6043 | 0.6713 | 0.6714 | 100 | 0.5475 | 0.5368 | 0.0366 | 0.3853 |
| ProbeX-Paper128 | 0.5774 | 0.6553 | 0.6555 | 100 | 0.6101 | 0.6105 | 0.0345 | 0.4499 |
| ProbeX-Paper128-ValLayer | 0.5774 | 0.6553 | 0.6555 | 100 | 0.6101 | 0.6105 | 0.0345 | 0.4499 |
| DSProbe | 0.6010 | 0.6788 | 0.6764 | 100 | 0.2278 | 0.3763 | 0.0524 | 0.2631 |
| Concept-Targeted | 0.5189 | 0.5353 | 0.5610 | 100 | -2.9344 | 0.6970 | 0.1358 | 0.5196 |
| Concept-Hybrid | 0.5466 | 0.5719 | 0.5916 | 100 | -2.4713 | 0.7016 | 0.1271 | 0.5208 |
| Generic-Noise-64 | 0.5063 | 0.5043 | 0.5296 | 100 | -1.5487 | 0.5733 | 0.1002 | 0.4182 |
| qr-64 | 0.4986 | 0.5068 | 0.5308 | 100 | -2.1665 | 0.6473 | 0.1107 | 0.4702 |
| Concept-Shuffled | 0.5105 | 0.5113 | 0.5297 | 100 | -4.9438 | -0.1973 | 0.1608 | -0.1472 |
| Concept-Permuted | 0.5039 | 0.5035 | 0.5248 | 100 | -2.9344 | 0.6970 | 0.1358 | 0.5196 |
| Noise-Concept-Stats | 0.5075 | 0.5050 | 0.5270 | 100 | -0.0189 | 0.6584 | 0.0585 | 0.4930 |
| Train-Mean | 0.4953 | 0.5000 | 0.5000 | 100 | -0.0509 | - | 0.0547 | - |

#### DINO NF4

| Method | Category accuracy | Macro ROC-AUC | mAP | Eligible classes | R² | Spearman ρ | MAE | Kendall τ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Upstream Code Repro | 0.5691 | 0.5810 | 0.5861 | 100 | 0.5347 | 0.7707 | 0.0836 | 0.5848 |
| ProbeX-Paper128 | 0.5553 | 0.5628 | 0.5699 | 100 | 0.4429 | 0.7645 | 0.0908 | 0.5740 |
| ProbeX-Paper128-ValLayer | 0.5146 | 0.5242 | 0.5424 | 100 | 0.6632 | 0.7543 | 0.0826 | 0.5677 |
| DSProbe | 0.5676 | 0.5827 | 0.5892 | 100 | 0.7200 | 0.7555 | 0.0700 | 0.5626 |
| Concept-Targeted | 0.8548 | 0.9445 | 0.9410 | 100 | 0.9932 | 0.9275 | 0.0148 | 0.7817 |
| Concept-Hybrid | 0.8553 | 0.9435 | 0.9399 | 100 | 0.9932 | 0.9275 | 0.0148 | 0.7817 |
| Generic-Noise-64 | 0.5045 | 0.5055 | 0.5321 | 100 | 0.5155 | 0.5105 | 0.1300 | 0.3226 |
| qr-64 | 0.5015 | 0.5064 | 0.5297 | 100 | 0.5280 | 0.5496 | 0.1273 | 0.3568 |
| Concept-Shuffled | 0.5054 | 0.5035 | 0.5239 | 100 | -0.0462 | -0.1118 | 0.1869 | -0.0649 |
| Concept-Permuted | 0.5023 | 0.5013 | 0.5232 | 100 | 0.9932 | 0.9275 | 0.0148 | 0.7817 |
| Noise-Concept-Stats | 0.4980 | 0.5037 | 0.5274 | 100 | 0.6767 | 0.5003 | 0.1144 | 0.3391 |
| Train-Mean | 0.4978 | 0.5000 | 0.5000 | 100 | -0.0350 | - | 0.1856 | - |

#### ResNet → DINO NF4

| Method | Category accuracy | Macro ROC-AUC | mAP | Eligible classes | R² | Spearman ρ | MAE | Kendall τ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Upstream Code Repro | 0.4986 | 0.5140 | 0.5362 | 100 | -0.0016 | 0.0786 | 0.2151 | 0.0408 |
| ProbeX-Paper128 | 0.4945 | 0.5099 | 0.5312 | 100 | -0.0246 | 0.0533 | 0.2286 | 0.0256 |
| ProbeX-Paper128-ValLayer | 0.4998 | 0.4965 | 0.5240 | 100 | -0.0039 | 0.0747 | 0.2200 | 0.0383 |
| DSProbe | 0.4938 | 0.5034 | 0.5307 | 100 | -4.0411 | 0.0232 | 0.4913 | 0.0206 |
| Concept-Targeted | 0.8479 | 0.9310 | 0.9213 | 100 | 0.4360 | 0.8269 | 0.1682 | 0.6519 |
| Concept-Hybrid | 0.6118 | 0.9309 | 0.9211 | 100 | 0.3869 | 0.8273 | 0.1825 | 0.6525 |
| Generic-Noise-64 | 0.5029 | 0.5138 | 0.5355 | 100 | -0.9029 | 0.1281 | 0.3155 | 0.0681 |
| qr-64 | 0.5005 | 0.5011 | 0.5271 | 100 | -0.3135 | 0.1584 | 0.2713 | 0.0991 |
| Concept-Shuffled | 0.5030 | 0.5003 | 0.5258 | 100 | -2.1328 | 0.1295 | 0.3397 | 0.0820 |
| Concept-Permuted | 0.5009 | 0.4979 | 0.5246 | 100 | 0.4360 | 0.8269 | 0.1682 | 0.6519 |
| Noise-Concept-Stats | 0.5036 | 0.5021 | 0.5233 | 100 | 0.0317 | 0.4559 | 0.2214 | 0.2865 |
| Train-Mean | 0.5023 | 0.5000 | 0.5000 | 100 | -0.0910 | - | 0.1730 | - |

#### DINO → ResNet NF4

| Method | Category accuracy | Macro ROC-AUC | mAP | Eligible classes | R² | Spearman ρ | MAE | Kendall τ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Upstream Code Repro | 0.4911 | 0.4986 | 0.5212 | 100 | -0.6708 | -0.2222 | 0.0823 | -0.1466 |
| ProbeX-Paper128 | 0.4945 | 0.5031 | 0.5270 | 100 | -6.9612 | -0.0734 | 0.2068 | -0.0516 |
| ProbeX-Paper128-ValLayer | 0.4899 | 0.4987 | 0.5255 | 100 | -27.7093 | -0.3642 | 0.3858 | -0.2561 |
| DSProbe | 0.5015 | 0.4996 | 0.5211 | 100 | -120.1855 | -0.2365 | 0.8260 | -0.1669 |
| Concept-Targeted | 0.5168 | 0.5228 | 0.5472 | 100 | -43.0590 | 0.6069 | 0.4767 | 0.4436 |
| Concept-Hybrid | 0.5164 | 0.5219 | 0.5467 | 100 | -43.0590 | 0.6069 | 0.4767 | 0.4436 |
| Generic-Noise-64 | 0.5053 | 0.4954 | 0.5243 | 100 | -85.5996 | -0.3044 | 0.5985 | -0.2175 |
| qr-64 | 0.4944 | 0.4968 | 0.5257 | 100 | -186.8857 | -0.3668 | 0.8992 | -0.2637 |
| Concept-Shuffled | 0.5026 | 0.5078 | 0.5302 | 100 | -0.1972 | 0.2962 | 0.0655 | 0.1833 |
| Concept-Permuted | 0.5015 | 0.5028 | 0.5250 | 100 | -43.0590 | 0.6069 | 0.4767 | 0.4436 |
| Noise-Concept-Stats | 0.4934 | 0.4930 | 0.5185 | 100 | -53.8712 | 0.1947 | 0.5139 | 0.1485 |
| Train-Mean | 0.4988 | 0.5000 | 0.5000 | 100 | -0.3563 | - | 0.0720 | - |

</details>

### Paired bootstrap

Each cell gives the observed difference **Concept-Targeted minus selected
comparator** and its percentile 95% interval. All 2,000 resamples (seed 32)
were valid for every metric. Each draw resamples whole target checkpoints
with replacement, keeping both predictions and all classes together.
Intervals are pointwise and conditional on the frozen training-set fits.
They exclude refitting uncertainty and have no multiple-comparison adjustment.
Differences use unrounded scores.

| Evaluation | Δ ROC-AUC | Δ category accuracy | Δ R² | Δ Spearman ρ |
| --- | ---: | ---: | ---: | ---: |
| ResNet FP32 | 0.2691 [0.2538, 0.2833] | 0.2575 [0.2417, 0.2719] | 0.3214 [0.1931, 0.9082] | 0.2497 [0.1375, 0.3930] |
| ResNet BF16 | 0.2681 [0.2528, 0.2825] | 0.2563 [0.2401, 0.2706] | 0.3202 [0.1925, 0.9036] | 0.2541 [0.1410, 0.3990] |
| ResNet INT8 | 0.2641 [0.2480, 0.2789] | 0.2541 [0.2365, 0.2700] | 0.3106 [0.1907, 0.8515] | 0.2505 [0.1332, 0.4012] |
| ResNet NF4 | -0.1200 [-0.1444, -0.0966] | -0.0585 [-0.0779, -0.0394] | -3.5445 [-11.5495, -1.6939] | 0.0865 [-0.0931, 0.2667] |
| DINO FP32 | 0.4203 [0.3991, 0.4385] | 0.3439 [0.3114, 0.3729] | 0.3268 [0.2330, 0.4338] | 0.1578 [0.0801, 0.2650] |
| DINO BF16 | 0.4203 [0.3990, 0.4384] | 0.3439 [0.3119, 0.3731] | 0.3268 [0.2330, 0.4339] | 0.1576 [0.0799, 0.2650] |
| DINO INT8 | 0.4203 [0.3992, 0.4382] | 0.3423 [0.3096, 0.3714] | 0.3263 [0.2327, 0.4334] | 0.1549 [0.0788, 0.2621] |
| DINO NF4 | 0.4203 [0.3993, 0.4391] | 0.3401 [0.3073, 0.3686] | 0.3300 [0.2366, 0.4376] | 0.1732 [0.0905, 0.2862] |
| ResNet → DINO FP32 | 0.4265 [0.3969, 0.4530] | 0.3548 [0.3184, 0.3890] | 0.4574 [0.4319, 0.5437] | 0.7780 [0.5120, 1.0365] |
| ResNet → DINO BF16 | 0.4266 [0.3968, 0.4530] | 0.3549 [0.3185, 0.3891] | 0.4574 [0.4319, 0.5437] | 0.7776 [0.5108, 1.0356] |
| ResNet → DINO INT8 | 0.4258 [0.3962, 0.4523] | 0.3539 [0.3176, 0.3880] | 0.4576 [0.4320, 0.5439] | 0.7804 [0.5131, 1.0395] |
| ResNet → DINO NF4 | 0.4211 [0.3921, 0.4466] | 0.3534 [0.3184, 0.3885] | 0.4607 [0.4352, 0.5495] | 0.7736 [0.5118, 1.0219] |
| DINO → ResNet FP32 | 0.4102 [0.3935, 0.4251] | 0.3473 [0.3249, 0.3675] | 29.4391 [13.2745, 101.7974] | 1.3066 [1.0723, 1.4922] |
| DINO → ResNet BF16 | 0.4097 [0.3929, 0.4252] | 0.3485 [0.3265, 0.3679] | 29.4134 [13.2791, 101.7479] | 1.3041 [1.0669, 1.4917] |
| DINO → ResNet INT8 | 0.4042 [0.3863, 0.4206] | 0.3390 [0.3164, 0.3608] | 29.0776 [13.0368, 100.6011] | 1.2869 [1.0429, 1.4705] |
| DINO → ResNet NF4 | 0.0241 [0.0032, 0.0443] | 0.0269 [0.0073, 0.0449] | -15.3497 [-47.8671, -6.2594] | 0.9711 [0.6813, 1.2103] |

## Exploratory results

**Exploratory cross-architecture class-membership transfer.** Frozen
Concept-Probes achieved macro ROC-AUC of **0.9543** from ResNet-101 to
DINO ViT-B and **0.9067** in reverse. Each tree has 96 / 24 / 40 training,
validation and test checkpoints. Versions 0.1.0 and 0.2.0 share the same 40 test
checkpoints per tree. Each transfer evaluation reuses those 40 target
checkpoints. The confirmatory evaluation uses fresh test subjects.

### Tasks and comparisons

- **Task 1** predicts a subject's test accuracy. For DINO → ResNet,
  Concept-Probes has **R² = -3.3415, Spearman ρ = +0.9104** and MAE = 0.0772.
  Ranking largely survives a cross-tree offset in accuracy levels. Ridge uses
  40 order-free summaries sorted across concepts. Task 1 is invariant to
  Concept-Permuted by construction, so its R² cannot establish a causal
  contribution from concept identity.
- **Task 2** predicts which 50 of 100 CIFAR-100 classes a subject learned.
  Category accuracy averages correct binary membership decisions
  (`logit > 0`) across checkpoints and all 100 classes. It does not measure
  exact recovery of the 50-class set. Macro ROC-AUC and mAP use classes with
  both outcomes. The last four table columns report Task 1.
- **Full-zoo reference.** [ProbeX Table 1 and Appendix H.1](https://arxiv.org/pdf/2410.13569)
  use 2.3M parameters, `r_U = r_V = r_T = 128`, a 70/10/20 split and
  validation-selected layer and epoch. Published category accuracies of
  0.842 for ResNet and 0.705 for DINO apply only to that full zoo.
  **Upstream Code on Paired 160-Model Slice** uses fixed layer 59 and the
  [pinned CLI defaults](train_discriminative_probex.py#L161-L164), including
  `rep_dim = 512`. Transfer rows apply the source fit without retraining.

## 0.2.0 - Concept-Probes

This is an end-to-end method comparison. Concept-Probes uses a shared,
permutation-equivariant per-concept MLP with **9,098 classifier parameters**
excluding Ridge and **400 class-indexed subject forward queries per checkpoint**.
ProbeX reads weights directly with zero subject forward queries and 8,604,260
classifier parameters for ResNet or 8,637,028 for DINO. Validation selects
the concept Ridge penalty from `{0.1, 1, 10, 30, 100}`. Upstream uses fixed
`alpha = 1.0`. Both the predictor and the information available to it differ.

The bank uses four hash-selected CIFAR-100 train images per class. These may
overlap subject training images. It uses zero CIFAR-100 test examples.
Raw pixel SHA-256 is `b518dde94b3beef9b636b5745fc41aa2c1475f7ab625c05a4d193214953405c0`.
Both trees use a shared antialiased direct bicubic resize to 224 × 224 and
ImageNet normalization. This differs from the native ResNet 256 → 224 center
crop and DINO bilinear 224 processor paths.

Eight confidence and agreement statistics per class, plus their within-checkpoint
z-scores across concepts, form a 100 × 16 fingerprint. The statistics ignore
output-column order and standardization preserves that invariance (verified
fingerprint delta 0). Nonlinear responses such as softmax can still change
under logit temperature scaling. Concept-Permuted deranges class identities,
Concept-Shuffled swaps subjects and Noise-Concept-Stats substitutes grouped
noise. Concept-Hybrid blends the concept and DSProbe predictions on validation.

### ResNet-101

| Method | Category accuracy | Macro ROC-AUC | mAP | Eligible classes | R² | Spearman ρ | MAE | Kendall τ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full-zoo reference | 0.8420 | - | - | - | - | - | - | - |
| Upstream Code on Paired 160-Model Slice | 0.6345 | 0.6850 | 0.6983 | 100 | 0.1553 | 0.7316 | 0.0353 | 0.5581 |
| Concept-Probes | 0.8590 | 0.9331 | 0.9270 | 100 | 0.9448 | 0.9469 | 0.0105 | 0.8146 |
| DSProbe | 0.6398 | 0.6844 | 0.6890 | 100 | 0.2562 | 0.7310 | 0.0288 | 0.5760 |
| Concept-Hybrid | 0.8663 | 0.9364 | 0.9298 | 100 | 0.9421 | 0.9386 | 0.0108 | 0.8069 |
| Generic-Noise-64 | 0.4998 | 0.5074 | 0.5478 | 100 | -0.5260 | 0.6441 | 0.0480 | 0.4734 |
| Generic-Hybrid | 0.5068 | 0.5126 | 0.5537 | 100 | 0.5006 | 0.6983 | 0.0281 | 0.5093 |
| Generic-Shuffled | 0.5070 | 0.4971 | 0.5414 | 100 | -1.0519 | 0.0974 | 0.0652 | 0.0526 |
| random-16 | 0.5048 | 0.5103 | 0.5523 | 100 | -0.5406 | 0.6428 | 0.0486 | 0.4836 |
| random-32 | 0.5015 | 0.5115 | 0.5534 | 100 | -0.2163 | 0.7152 | 0.0433 | 0.5273 |
| random-64 | 0.4998 | 0.5074 | 0.5478 | 100 | -0.5260 | 0.6441 | 0.0480 | 0.4734 |
| qr-16 | 0.5010 | 0.5092 | 0.5496 | 100 | -0.8098 | 0.7013 | 0.0507 | 0.5504 |
| qr-32 | 0.5110 | 0.5163 | 0.5519 | 100 | 0.0660 | 0.7466 | 0.0406 | 0.5581 |
| qr-64 | 0.5038 | 0.5085 | 0.5470 | 100 | 0.1505 | 0.6758 | 0.0384 | 0.5170 |
| Concept-Shuffled | 0.5165 | 0.5096 | 0.5556 | 100 | -0.2804 | -0.0754 | 0.0507 | -0.0475 |
| Concept-Permuted | 0.5075 | 0.4951 | 0.5366 | 100 | 0.9448 | 0.9469 | 0.0105 | 0.8146 |
| Noise-Concept-Stats | 0.4993 | 0.5032 | 0.5451 | 100 | 0.5881 | 0.7851 | 0.0264 | 0.6017 |
| Train-Mean | 0.5000 | 0.5000 | 0.5000 | 100 | -0.0400 | - | 0.0491 | - |

### DINO ViT-B

| Method | Category accuracy | Macro ROC-AUC | mAP | Eligible classes | R² | Spearman ρ | MAE | Kendall τ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full-zoo reference | 0.7050 | - | - | - | - | - | - | - |
| Upstream Code on Paired 160-Model Slice | 0.5878 | 0.6162 | 0.6273 | 100 | 0.2283 | 0.7947 | 0.0731 | 0.6213 |
| Concept-Probes | 0.8870 | 0.9635 | 0.9603 | 100 | 0.9894 | 0.9120 | 0.0153 | 0.7445 |
| DSProbe | 0.5785 | 0.6100 | 0.6297 | 100 | 0.5990 | 0.7907 | 0.0582 | 0.6290 |
| Concept-Hybrid | 0.8843 | 0.9630 | 0.9600 | 100 | 0.9894 | 0.9120 | 0.0153 | 0.7445 |
| Generic-Noise-64 | 0.5155 | 0.5225 | 0.5556 | 100 | 0.3403 | 0.1079 | 0.1154 | 0.0539 |
| Generic-Hybrid | 0.5068 | 0.5082 | 0.5437 | 100 | 0.4142 | 0.5290 | 0.0810 | 0.3646 |
| Generic-Shuffled | 0.5175 | 0.5131 | 0.5566 | 100 | -0.0922 | 0.1771 | 0.1504 | 0.1361 |
| random-16 | 0.5110 | 0.5134 | 0.5523 | 100 | 0.2246 | 0.1053 | 0.1291 | 0.0668 |
| random-32 | 0.5060 | 0.5095 | 0.5467 | 100 | 0.4185 | 0.2743 | 0.1136 | 0.1720 |
| random-64 | 0.5155 | 0.5225 | 0.5556 | 100 | 0.3403 | 0.1079 | 0.1154 | 0.0539 |
| qr-16 | 0.5145 | 0.5131 | 0.5512 | 100 | 0.3279 | 0.2807 | 0.1302 | 0.1977 |
| qr-32 | 0.5140 | 0.5233 | 0.5590 | 100 | 0.4034 | 0.2533 | 0.1109 | 0.1797 |
| qr-64 | 0.5085 | 0.5121 | 0.5507 | 100 | 0.4485 | 0.2997 | 0.1032 | 0.1951 |
| Concept-Shuffled | 0.5083 | 0.5085 | 0.5431 | 100 | 0.0054 | 0.0332 | 0.1361 | 0.0205 |
| Concept-Permuted | 0.4960 | 0.5007 | 0.5409 | 100 | 0.9894 | 0.9120 | 0.0153 | 0.7445 |
| Noise-Concept-Stats | 0.4940 | 0.4958 | 0.5332 | 100 | 0.5691 | 0.2411 | 0.0968 | 0.1463 |
| Train-Mean | 0.5060 | 0.5000 | 0.5000 | 100 | -0.0031 | - | 0.1354 | - |

### Zero-Shot ResNet → DINO

| Method | Category accuracy | Macro ROC-AUC | mAP | Eligible classes | R² | Spearman ρ | MAE | Kendall τ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Upstream Code on Paired 160-Model Slice | 0.4998 | 0.4968 | 0.5407 | 100 | -0.1404 | -0.3798 | 0.1804 | -0.2721 |
| Concept-Probes | 0.8845 | 0.9543 | 0.9448 | 100 | 0.2777 | 0.7674 | 0.1524 | 0.5982 |
| DSProbe | 0.4910 | 0.4909 | 0.5356 | 100 | -7.8113 | -0.2026 | 0.5488 | -0.1515 |
| Concept-Hybrid | 0.6290 | 0.9543 | 0.9445 | 100 | 0.1536 | 0.7686 | 0.1717 | 0.5982 |
| Generic-Noise-64 | 0.4928 | 0.4989 | 0.5337 | 100 | -2.1894 | -0.0426 | 0.3430 | -0.0308 |
| Generic-Hybrid | 0.4865 | 0.4839 | 0.5288 | 100 | -11.8588 | -0.0736 | 0.6699 | -0.0591 |
| Generic-Shuffled | 0.5108 | 0.5117 | 0.5455 | 100 | -2.9616 | 0.1936 | 0.3295 | 0.1284 |
| random-16 | 0.5015 | 0.4999 | 0.5411 | 100 | -1.3145 | 0.3384 | 0.2916 | 0.2208 |
| random-32 | 0.5025 | 0.4974 | 0.5381 | 100 | -0.0637 | -0.1260 | 0.1586 | -0.0976 |
| random-64 | 0.4928 | 0.4989 | 0.5337 | 100 | -2.1894 | -0.0426 | 0.3430 | -0.0308 |
| qr-16 | 0.4975 | 0.5044 | 0.5505 | 100 | -4.7882 | 0.1696 | 0.4432 | 0.1207 |
| qr-32 | 0.4890 | 0.4908 | 0.5288 | 100 | -0.2004 | 0.0724 | 0.1903 | 0.0334 |
| qr-64 | 0.4963 | 0.4949 | 0.5309 | 100 | -1.0030 | -0.0778 | 0.2713 | -0.0616 |
| Concept-Shuffled | 0.5058 | 0.5060 | 0.5421 | 100 | -3.2825 | -0.0400 | 0.3285 | -0.0308 |
| Concept-Permuted | 0.4970 | 0.5013 | 0.5430 | 100 | 0.2777 | 0.7674 | 0.1524 | 0.5982 |
| Noise-Concept-Stats | 0.4988 | 0.5043 | 0.5473 | 100 | -0.3090 | 0.1968 | 0.2057 | 0.1232 |
| Train-Mean | 0.5005 | 0.5000 | 0.5000 | 100 | -0.0077 | - | 0.1159 | - |

### Zero-Shot DINO → ResNet

| Method | Category accuracy | Macro ROC-AUC | mAP | Eligible classes | R² | Spearman ρ | MAE | Kendall τ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Upstream Code on Paired 160-Model Slice | 0.5063 | 0.5068 | 0.5462 | 100 | -1.7157 | -0.3351 | 0.0789 | -0.2091 |
| Concept-Probes | 0.8303 | 0.9067 | 0.8997 | 100 | -3.3415 | 0.9104 | 0.0772 | 0.7479 |
| DSProbe | 0.4990 | 0.5096 | 0.5501 | 100 | -227.9662 | -0.5314 | 0.8147 | -0.3964 |
| Concept-Hybrid | 0.7708 | 0.9067 | 0.9000 | 100 | -3.3415 | 0.9104 | 0.0772 | 0.7479 |
| Generic-Noise-64 | 0.4948 | 0.4993 | 0.5447 | 100 | -325.8933 | -0.4138 | 0.9116 | -0.3066 |
| Generic-Hybrid | 0.4983 | 0.4971 | 0.5453 | 100 | -506.4346 | 0.0648 | 1.2144 | 0.0526 |
| Generic-Shuffled | 0.5038 | 0.5107 | 0.5537 | 100 | -371.6078 | 0.2467 | 0.9383 | 0.1604 |
| random-16 | 0.4893 | 0.5006 | 0.5452 | 100 | -489.9860 | -0.6232 | 1.1279 | -0.4785 |
| random-32 | 0.4885 | 0.4954 | 0.5425 | 100 | -840.3080 | -0.6490 | 1.4694 | -0.4811 |
| random-64 | 0.4948 | 0.4993 | 0.5447 | 100 | -325.8933 | -0.4138 | 0.9116 | -0.3066 |
| qr-16 | 0.4920 | 0.5018 | 0.5501 | 100 | -83.2669 | -0.0659 | 0.4376 | -0.0783 |
| qr-32 | 0.4935 | 0.4974 | 0.5379 | 100 | -583.8731 | -0.6865 | 1.2205 | -0.5247 |
| qr-64 | 0.4888 | 0.5016 | 0.5430 | 100 | -660.6106 | -0.5163 | 1.2984 | -0.3733 |
| Concept-Shuffled | 0.5090 | 0.5198 | 0.5587 | 100 | -0.2216 | -0.0968 | 0.0547 | -0.0680 |
| Concept-Permuted | 0.5028 | 0.4965 | 0.5331 | 100 | -3.3415 | 0.9104 | 0.0772 | 0.7479 |
| Noise-Concept-Stats | 0.5003 | 0.4887 | 0.5306 | 100 | -112.5394 | 0.3069 | 0.5513 | 0.2014 |
| Train-Mean | 0.4930 | 0.5000 | 0.5000 | 100 | -0.5168 | - | 0.0616 | - |

## 0.1.0 - Generic noise and QR selection

The MUAT drop-in resizes sorted responses to 64 generic noise images into
the probed weight shape. Random and training-only pivoted QR selection use
16, 32 or 64 of 96 images. Category accuracy stays near chance even with QR.
The later tables retain MUAT, Hybrid and Shuffled under Generic-Noise-64,
Generic-Hybrid and Generic-Shuffled. Only ResNet → DINO ran in this version
for transfer.

### ResNet-101

| Method | Category accuracy | Macro ROC-AUC | mAP | Eligible classes | R² | Spearman ρ | MAE | Kendall τ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full-zoo reference | 0.8420 | - | - | - | - | - | - | - |
| Upstream Code on Paired 160-Model Slice | 0.6345 | 0.6850 | 0.6983 | 100 | 0.1553 | 0.7316 | 0.0353 | 0.5581 |
| MUAT | 0.4998 | 0.5074 | 0.5478 | 100 | -0.5260 | 0.6441 | 0.0480 | 0.4734 |
| DSProbe | 0.6398 | 0.6844 | 0.6890 | 100 | 0.2562 | 0.7310 | 0.0288 | 0.5760 |
| Hybrid | 0.5068 | 0.5126 | 0.5537 | 100 | 0.5006 | 0.6983 | 0.0281 | 0.5093 |
| Shuffled | 0.5070 | 0.4971 | 0.5414 | 100 | -1.0519 | 0.0974 | 0.0652 | 0.0526 |
| random-16 | 0.5048 | 0.5103 | 0.5523 | 100 | -0.5406 | 0.6428 | 0.0486 | 0.4836 |
| random-32 | 0.5015 | 0.5115 | 0.5534 | 100 | -0.2163 | 0.7152 | 0.0433 | 0.5273 |
| random-64 | 0.4998 | 0.5074 | 0.5478 | 100 | -0.5260 | 0.6441 | 0.0480 | 0.4734 |
| qr-16 | 0.5010 | 0.5092 | 0.5496 | 100 | -0.8098 | 0.7013 | 0.0507 | 0.5504 |
| qr-32 | 0.5110 | 0.5163 | 0.5519 | 100 | 0.0660 | 0.7466 | 0.0406 | 0.5581 |
| qr-64 | 0.5038 | 0.5085 | 0.5470 | 100 | 0.1505 | 0.6758 | 0.0384 | 0.5170 |
| Train-Mean | 0.5000 | 0.5000 | 0.5000 | 100 | -0.0400 | - | 0.0491 | - |

### DINO ViT-B

| Method | Category accuracy | Macro ROC-AUC | mAP | Eligible classes | R² | Spearman ρ | MAE | Kendall τ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full-zoo reference | 0.7050 | - | - | - | - | - | - | - |
| Upstream Code on Paired 160-Model Slice | 0.5878 | 0.6162 | 0.6273 | 100 | 0.2283 | 0.7947 | 0.0731 | 0.6213 |
| MUAT | 0.5155 | 0.5225 | 0.5556 | 100 | 0.3403 | 0.1079 | 0.1154 | 0.0539 |
| DSProbe | 0.5785 | 0.6100 | 0.6297 | 100 | 0.5990 | 0.7907 | 0.0582 | 0.6290 |
| Hybrid | 0.5068 | 0.5082 | 0.5437 | 100 | 0.4142 | 0.5290 | 0.0810 | 0.3646 |
| Shuffled | 0.5175 | 0.5131 | 0.5566 | 100 | -0.0922 | 0.1771 | 0.1504 | 0.1361 |
| random-16 | 0.5110 | 0.5134 | 0.5523 | 100 | 0.2246 | 0.1053 | 0.1291 | 0.0668 |
| random-32 | 0.5060 | 0.5095 | 0.5467 | 100 | 0.4185 | 0.2743 | 0.1136 | 0.1720 |
| random-64 | 0.5155 | 0.5225 | 0.5556 | 100 | 0.3403 | 0.1079 | 0.1154 | 0.0539 |
| qr-16 | 0.5145 | 0.5131 | 0.5512 | 100 | 0.3279 | 0.2807 | 0.1302 | 0.1977 |
| qr-32 | 0.5140 | 0.5233 | 0.5590 | 100 | 0.4034 | 0.2533 | 0.1109 | 0.1797 |
| qr-64 | 0.5085 | 0.5121 | 0.5507 | 100 | 0.4485 | 0.2997 | 0.1032 | 0.1951 |
| Train-Mean | 0.5060 | 0.5000 | 0.5000 | 100 | -0.0031 | - | 0.1354 | - |

### Zero-Shot ResNet → DINO

| Method | Category accuracy | Macro ROC-AUC | mAP | Eligible classes | R² | Spearman ρ | MAE | Kendall τ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Upstream Code on Paired 160-Model Slice | 0.4998 | 0.4968 | 0.5407 | 100 | -0.1404 | -0.3798 | 0.1804 | -0.2721 |
| MUAT | 0.4928 | 0.4989 | 0.5337 | 100 | -2.1894 | -0.0426 | 0.3430 | -0.0308 |
| DSProbe | 0.4910 | 0.4909 | 0.5356 | 100 | -7.8113 | -0.2026 | 0.5488 | -0.1515 |
| Hybrid | 0.4865 | 0.4839 | 0.5288 | 100 | -11.8588 | -0.0736 | 0.6699 | -0.0591 |
| Shuffled | 0.5108 | 0.5117 | 0.5455 | 100 | -2.9616 | 0.1936 | 0.3295 | 0.1284 |
| random-16 | 0.5015 | 0.4999 | 0.5411 | 100 | -1.3145 | 0.3384 | 0.2916 | 0.2208 |
| random-32 | 0.5025 | 0.4974 | 0.5381 | 100 | -0.0637 | -0.1260 | 0.1586 | -0.0976 |
| random-64 | 0.4928 | 0.4989 | 0.5337 | 100 | -2.1894 | -0.0426 | 0.3430 | -0.0308 |
| qr-16 | 0.4975 | 0.5044 | 0.5505 | 100 | -4.7882 | 0.1696 | 0.4432 | 0.1207 |
| qr-32 | 0.4890 | 0.4908 | 0.5288 | 100 | -0.2004 | 0.0724 | 0.1903 | 0.0334 |
| qr-64 | 0.4963 | 0.4949 | 0.5309 | 100 | -1.0030 | -0.0778 | 0.2713 | -0.0616 |
| Train-Mean | 0.5005 | 0.5000 | 0.5000 | 100 | -0.0077 | - | 0.1159 | - |

## Run provenance

See the [source and commands](UPSTREAM_ORIGIN.md) and [shared driver](/04_weight_decoding/D_reproduced_medium_experiments/sane/modal_app.py).
The pinned upstream `eliahuhorwitz/ProbeX` repository has no license file or
README license grant. Confirm redistribution permission before publication.

### 0.3.0 holdout and receipt

Both trees finished fitting before the runner opened either test parquet.
Initial launch `ap-sIt6Nzrx5fZ2A4o4ta5hxy` at
`5715b2c2a986eba88b6e280fc13ad9c292d50328` stopped at the official
`ProbeX/Model-J` test row-count guard. It expected 200 rows and found 201
(train/validation/test counts 701/100/201). The runner read test parquet
metadata. **Zero holdout checkpoints were downloaded or scored.**
Commit `f3456e3eda2213b6023e82c5678db5ca9dec132e` changed only the expected
row count to 201 in the protocol. Modal app `ap-XUssmxBNdEt3Z7Cf7hwmQg`
completed that protocol with all other settings unchanged.

- Receipt - `/vol/96aefa34120d416d8a97fbffffadc2d5/probex-confirmatory.json`
- Receipt SHA-256 - `74e290f46c942081b812326047d0117aa3f3d605e164ad37beae4efccd617312`
- `cohort_sha256` - `cf1a9fbd8032398b2019190dbabc63f04f68a8cf0912ecebe0753cad10c8f0ae`
- ResNet `split_sha256` - `fef6695d740111180a2bb258797a4e9e0f24e0cdd8b3edfe672cabaebcd429df`
- DINO `split_sha256` - `cbad981fb3b2e63b6492e7f704f9d955beea9c203bc45041ba0cb5a2dece8ce6`
- ResNet → DINO `split_sha256` - `7573628437228c6ba28d61307095d92f09c3e1d85f6273ad5f5177684b65b83e`
- DINO → ResNet `split_sha256` - `6dedd9fb20e3ba569f3c5c69586512b11252199957a3d834378d7ea94030cb95`

Within each tree, rank test IDs by SHA-256 of the JSON pair
`[revision, hf_model_id]` at Model-J revision
`2fcce061f5da34b7edcf2b38770287cde4b23bd3`. The quarantined prefix
`[0:40]` matched all 80 exploratory 0.2.0 test IDs in order. The next
`[40:120]` supplied 80 fresh ResNet and 80 fresh DINO checkpoints.
Within-tree and transfer evaluations for a target reuse those same 80
checkpoints at every precision. The split hash includes source training
and validation IDs, so it varies by direction.

An offline comparison of all three receipt manifests found **0 ID overlaps
and 0 weight SHA-256 overlaps** between the 160 fresh checkpoints and either
the 320 distinct 0.1.0/0.2.0 train, validation and test subjects or the
240 confirmatory training and validation subjects. The latter reuse the
exploratory training and validation folds. The runner checked the IDs before
holdout download and verified each downloaded file against its LFS size and
digest. The offline comparison also covers the quarantined weights.

### Exploratory receipts

Both receipts are named `probex-ablations.json`. All digests below are SHA-256.

- **0.1.0** - `/vol/6593285eb3db44b0b5a19a40bbcc8a0f`,
  commit `0c0763d36668c5de8acd5221ec3cd3d975098bd1`,
  receipt `e69a9869b8751fb046974b5254246a60855d4537a3e9f99351b84b40058fd706`.
- **0.2.0** - `/vol/44bdafa926dc409aa0d9ef873083f718`,
  commit `82c38d38c5d7c88a45bdfc7586ff9f81a77cbf20`,
  receipt `1aa54ce471bf2d98f3e648fdb39dc5ae9f79f4b618177eb7cd846fb5eeb8e0b2`.
  Invocation `ap-C89r871G580Z5r8kveKcPw` disconnected during `fit` before
  test scoring. Invocation `ap-1JlvxZuwI9CQkplQLyvqd2` completed the unchanged protocol.

Split digests are shared wherever both versions ran.

- ResNet - `e8a4f14ca597a1e8fdec2761b97c0f9260f684d1fe4bac92915a3f1ac64b957a`
- DINO - `d02fc4cba2446d840358e7c3a67c727c428f99d595ad17d35b6be9d63969eee0`
- ResNet → DINO - `db9e541c21ea4bb3e9ae99e80edc1d28f43bcd0cbd282f59b2496eace00844e6`
- DINO → ResNet (0.2.0 only) - `0933f9fefb6c3d1484d4295f632dca3ceb24d30352e87e495391398639034cb6`

---

# Learning on Model Weights using Tree Experts
Official PyTorch Implementation for the "Learning on Model Weights using Tree Experts" paper (CVPR 2025).  
<p align="center">
    🌐 <a href="https://horwitz.ai/probex" target="_blank">Project</a> | 📃 <a href="https://arxiv.org/abs/2410.13569" target="_blank">Paper</a> | 🤗 <a href="https://huggingface.co/ProbeX" target="_blank">Dataset</a> <br>
</p>

[Upstream poster](https://github.com/eliahuhorwitz/ProbeX/blob/e0b29aa590a04a2443040a2704b7fdbfdcd06a68/imgs/poster.png)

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

Each discriminative model is stored as a separate Hugging Face model repository. The generative models (SD_1k, SD_200) are each stored as a single Hugging Face model repository containing all LoRA weights. The download script handles both formats automatically, with built-in retry logic and resumable downloads - re-running the same command will skip already-downloaded files.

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


