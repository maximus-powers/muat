# ProbeX on Model-J

**Exploratory cross-architecture class-membership transfer.** Frozen
Concept-Probes achieved macro ROC-AUC of **0.9543** from ResNet-101 to
DINO ViT-B and **0.9067** in reverse. Each tree has 96 / 24 / 40 training,
validation and test checkpoints. Both versions share the same 40 test
checkpoints per tree. Each transfer evaluation reuses those 40 target
checkpoints, so these results need confirmation on independent subjects.

## Tasks and comparisons

- **Task 1** predicts a subject's test accuracy. For DINO → ResNet,
  Concept-Probes has **R² = −3.3415, Spearman ρ = +0.9104** and MAE = 0.0772.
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

## 0.2.0 — Concept-Probes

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
| Full-zoo reference | 0.8420 | — | — | — | — | — | — | — |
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
| Train-Mean | 0.5000 | 0.5000 | 0.5000 | 100 | -0.0400 | — | 0.0491 | — |

### DINO ViT-B

| Method | Category accuracy | Macro ROC-AUC | mAP | Eligible classes | R² | Spearman ρ | MAE | Kendall τ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full-zoo reference | 0.7050 | — | — | — | — | — | — | — |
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
| Train-Mean | 0.5060 | 0.5000 | 0.5000 | 100 | -0.0031 | — | 0.1354 | — |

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
| Train-Mean | 0.5005 | 0.5000 | 0.5000 | 100 | -0.0077 | — | 0.1159 | — |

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
| Train-Mean | 0.4930 | 0.5000 | 0.5000 | 100 | -0.5168 | — | 0.0616 | — |

## 0.1.0 — Generic noise and QR selection

The MUAT drop-in resizes sorted responses to 64 generic noise images into
the probed weight shape. Random and training-only pivoted QR selection use
16, 32 or 64 of 96 images. Category accuracy stays near chance even with QR.
The later tables retain MUAT, Hybrid and Shuffled under Generic-Noise-64,
Generic-Hybrid and Generic-Shuffled. Only ResNet → DINO ran in this version
for transfer.

### ResNet-101

| Method | Category accuracy | Macro ROC-AUC | mAP | Eligible classes | R² | Spearman ρ | MAE | Kendall τ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full-zoo reference | 0.8420 | — | — | — | — | — | — | — |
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
| Train-Mean | 0.5000 | 0.5000 | 0.5000 | 100 | -0.0400 | — | 0.0491 | — |

### DINO ViT-B

| Method | Category accuracy | Macro ROC-AUC | mAP | Eligible classes | R² | Spearman ρ | MAE | Kendall τ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full-zoo reference | 0.7050 | — | — | — | — | — | — | — |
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
| Train-Mean | 0.5060 | 0.5000 | 0.5000 | 100 | -0.0031 | — | 0.1354 | — |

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
| Train-Mean | 0.5005 | 0.5000 | 0.5000 | 100 | -0.0077 | — | 0.1159 | — |

## Run provenance

See the [source and commands](UPSTREAM_ORIGIN.md) and [shared driver](../sane/modal_app.py).
The pinned upstream `eliahuhorwitz/ProbeX` repository has no license file or
README license grant. Confirm redistribution permission before publication.

Both receipts are named `probex-ablations.json`. All digests below are SHA-256.

- **0.1.0** — `/vol/6593285eb3db44b0b5a19a40bbcc8a0f`,
  commit `0c0763d36668c5de8acd5221ec3cd3d975098bd1`,
  receipt `e69a9869b8751fb046974b5254246a60855d4537a3e9f99351b84b40058fd706`.
- **0.2.0** — `/vol/44bdafa926dc409aa0d9ef873083f718`,
  commit `82c38d38c5d7c88a45bdfc7586ff9f81a77cbf20`,
  receipt `1aa54ce471bf2d98f3e648fdb39dc5ae9f79f4b618177eb7cd846fb5eeb8e0b2`.
  Invocation `ap-C89r871G580Z5r8kveKcPw` disconnected during `fit` before
  test scoring. Invocation `ap-1JlvxZuwI9CQkplQLyvqd2` completed the unchanged protocol.

Split digests are shared wherever both versions ran.

- ResNet — `e8a4f14ca597a1e8fdec2761b97c0f9260f684d1fe4bac92915a3f1ac64b957a`
- DINO — `d02fc4cba2446d840358e7c3a67c727c428f99d595ad17d35b6be9d63969eee0`
- ResNet → DINO — `db9e541c21ea4bb3e9ae99e80edc1d28f43bcd0cbd282f59b2496eace00844e6`
- DINO → ResNet (0.2.0 only) — `0933f9fefb6c3d1484d4295f632dca3ceb24d30352e87e495391398639034cb6`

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


