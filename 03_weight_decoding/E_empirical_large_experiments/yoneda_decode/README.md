# Yoneda.decode: Coupled Functional Weight Decoding Across Architectures and Scales

Can a fixed bank of unlabeled behavioral probe responses identify a full, working student weight state for an unseen specialist without weight-space access? This study evaluates `Yoneda.decode` (`weight-decoding` `0.3.0`), pairing a slot-equivariant behavioral probe encoder with a channel-aligned operator decoder trained via exact coupled layerwise adjoint replay (`coupled_layerwise_vjp_backward`) on two controlled regimes:

1. **Cross-Architecture Vision Specialist Synthesis (`ViT -> ResNet-18`, `11,173,962` decoded parameters):** Meta-trained on 32 `ResNet-18` specialists over seen CIFAR-100 classes using functional temperature-2 KL distillation on 256 reserved unlabeled probes (`0` overlap with backbone or specialist labeled fit pools), then evaluated zero-shot on eight 10-way specialists drawn exclusively from 20 held-out CIFAR-100 classes (`1` unseen fine class per superclass) conditioned on `ViT` teacher probe responses.
2. **Full-Model Language Scaling (`Pythia-70M`, `70,426,624` decoded parameters):** Emitting every named parameter of `EleutherAI/pythia-70m` (including `50,304 x 512` input/output vocabulary matrices) across a descriptive three-rank operator ladder (`r in {16, 64, 512}`) over 32 symbolic three-integer rules (`16` base functions paired with two `c`-axis maps over the `8^3 = 512` cube).

### Key Empirical Findings

- **Zero-Shot Cross-Architecture Synthesis (`ViT -> ResNet-18`, `11.17M` parameters):** Conditioning the `ResNet-18` operator decoder on unseen-task `ViT` behavioral responses achieves **`56.84%` (`0.568375`)** held-out 10-way accuracy in **`8.39 ms`** per full parameter emission (`2,655.19 MB` peak GPU memory during coupled meta-training), outperforming `Constant-Mean-ProbeCode` (`10.10%`, **`+46.74` percentage points**), `Mean-ArchB-Weights` (`11.59%`, **`+45.25` pp**), and `Task-Shuffled-ProbeCode` (`13.25%`, **`+43.59` pp**), with exact cross-architecture assignment randomization **$p = 1 / 40,320 = 2.480159 \times 10^{-5}$**.
- **Same-Architecture Coupled vs Step-Matched Block-Decoupled Surrogate:** Same-architecture `ResNet-18 -> ResNet-18` decoding achieves **`63.88%` (`0.638750`)** vs **`61.23%` (`0.612250`)** for the step-matched 5-block decoupled surrogate (`+2.65` pp).
- **Exact Weight-Space Gauge Invariance:** Reversing internal `ViT` attention heads/MLP channels or `ResNet-18` convolution channels changes decoded test accuracy by **`0.000000`** across all eight unseen tasks (`max_weight_abs_diff = 4.77e-7` for `ViT` and `9.54e-7` for `ResNet-18`).
- **318x Faster Synthesis Than 100-Step Direct Probe Distillation:** Single-forward cross-architecture emission (`8.56 ms` mean per-task latency, `56.84%` accuracy; `+5` warm-start KD steps reaches `58.03%` in `145.40 ms` total latency) outperforms 100-step from-scratch probe distillation (`36.93%` after `2,723.06 ms` of parameter updates).
- **70.43M-Parameter Coupled Optimization & Teacher-Competence Boundary (`Pythia-70M`):** Coupled adjoint replay fits all `70,426,624` `Pythia-70M` parameters within **`1,481.99–2,729.35 MB`** peak GPU memory (`5.71–7.02 ms` per full emission), reducing 64-probe distillation KL from `9.46–12.70` to **`0.0994` (`r = 16`), `0.0763` (`r = 64`), and `0.0527` (`r = 512`)**. However, under the fixed `8`-epoch (`160`-step) fine-tuning budget on `320` cube triples, the six held-out symbolic `Pythia-70M` test teachers themselves remained near 4-way chance (`25.13%` mean test accuracy, below unedited `Base-Pythia-70M` `26.43%`). Consequently, decoded held-out test accuracy also remained at chance (`23.18%` at `r = 16`, `24.87%` at `r = 64, 512`; whole-base $3! = 6$ family permutation $p = 1.0000, 0.8333, 0.8333$). This negative generalization result confirms that behavioral weight decoding requires competent conditioning teachers whose probe responses encode generalizing task structure.

---

## Reproducing

From this directory, run the four stages sequentially (GPU stages require explicit approval and enforce hard resource and billing reservations):

```sh
modal run modal_app.py --mode preflight
modal run modal_app.py --mode micro-gate --confirm-gpu-approved
modal run modal_app.py --mode run-vision --confirm-gpu-approved
modal run modal_app.py --mode run-pythia --confirm-gpu-approved
```

Both `run-vision` and `run-pythia` verify `/vol_yoneda/decode_v1/micro_gate.json` (`passed == true` and matching `stamp()`). Run them sequentially so the shared volume has a single writer and `yoneda_decode_summary.json` records both completed studies.

---

## Provenance, Execution Receipts, and Prior Attempt Disclosure

- **Executed repository commit:** `4168991d7d69a07214e19b388fdf4dd379eb148d`
- **Unified source & upstream-pin digest (`stamp`):** `08fbada2b34406fc5312f21e8a2f86a68319a531115bcee849c29e05332b0614`
- **Pinned dataset & model revisions (`SEED = 20260413`):**
  - `uoft-cs/cifar100`: `aadb3af77e9048adbea6b47c21a81e47dd092ae5`
  - `EleutherAI/pythia-70m`: `a39f36b100fe8a5377810d56c3f4789b9c53ac42`
- **Bundled summary artifact:** [`yoneda_decode_summary.json`](yoneda_decode_summary.json) (`84,240` bytes, SHA-256 `e4e189bc64a044e079b227085d25bd6d4f7066489b6ef63e6ea855b887e470fc`)

| Stage / Artifact | Modal App ID | Volume / Repo Path | Bytes | SHA-256 |
| --- | --- | --- | ---: | --- |
| CPU preflight (`--mode preflight`) | `ap-wxosvkVTVGyomQL5npUwhU` | n/a (`29 passed, 1 skipped`) | n/a | n/a |
| L40S micro-gate (`--mode micro-gate`) | `ap-8ldl9PstaxF1RD4rs0d4P5` | `decode_v1/micro_gate.json` | 3,268 | `354de199ad738d76b80088217802ef40660eef756ee03e47ab44fd4b5757af66` |
| L40S vision study (`--mode run-vision`) | `ap-2nHWdf4hMAXObi60ic6H28` | `decode_v1/vision_metrics.json` | 42,874 | `4eb21635ad5f7385b590894106b2848fa27284f6ec156d34d5c1fdb4f29359a0` |
| L40S language scaling (`--mode run-pythia`) | `ap-TPNICKCxYSaY7A5Il7Ofuu` | `decode_v1/pythia_metrics.json` | 27,797 | `948f07dde453853826c18811b3cf70e447d0c45141216184e8d6a2af82961a52` |
| Combined study summary | `ap-TPNICKCxYSaY7A5Il7Ofuu` | `decode_v1/yoneda_decode_summary.json` | 84,240 | `e4e189bc64a044e079b227085d25bd6d4f7066489b6ef63e6ea855b887e470fc` |
| Archived prior micro-gate (`27a436c0`) | `ap-p8vAAANLBmrpmYdZJdMuP5` | `decode_v1/micro_gate_cc894605_archived.json` | 3,269 | `109d687f82092214f5145b0796fd38ffebe78febc02ac3816df7c99f1202e493` |

### Technical Replacement Provenance Disclosure (`27a436c0` -> `4168991d`)

Before the `08fbada2…` execution above, an earlier attempt at commit `27a436c09d17caab38fe7909743fed8d478c56a2` (stamp `cc89460555184bb3a7701dc85d1d464d3d3d32a742f66ab4933d6340812f34cc`) passed its micro-gate (`ap-p8vAAANLBmrpmYdZJdMuP5`, archived at `decode_v1/micro_gate_cc894605_archived.json`, SHA-256 `109d687f82092214f5145b0796fd38ffebe78febc02ac3816df7c99f1202e493`) and started `run-vision` (`ap-VcYGYGfJtRtdmu7RJSTQqm`). That worker aborted inside `teachers()` before saving its 91st file: the 90 persisted files preserved untouched under `decode_v1/cc89460555184bb3a7701dc85d1d464d3d3d32a742f66ab4933d6340812f34cc/` comprise `vit.pt`, `resnet.pt`, `vit_0..47.pt`, and `resnet_0..39.pt` only. Consequently, `resnet_40` (the first `ResNet-18` hidden-channel permutation gauge assertion on unseen tasks `40..47`) failed at `vision_specialists.py:177` (`max_abs_diff = 0.000992` vs `atol = 0.0002`) after unseen `vit_40..47` teacher test accuracies had been persisted and `resnet_40` teacher test accuracy had been computed in memory, while **zero full-decoder fitting (`fit()`) or confirmatory decoder scoring ever ran** and **no `Pythia-70M` job ran**.

None of the prior teacher scores were used for model or hyperparameter selection. Default 10-bit TensorFloat-32 (`2^{-10} \approx 9.77 \times 10^{-4}`) matrix/convolution accumulation on L40S Tensor Cores is the suspected cause of the `0.000992` permutation discrepancy. Commit `4168991d` disabled `torch.backends.cuda.matmul.allow_tf32` and `torch.backends.cudnn.allow_tf32` inside `training.predict()` (restoring prior flags in `finally`), which also computes all training and evaluation teacher probe responses in IEEE-754 FP32 under the fresh `08fbada2b34406fc…` directory.

---

## Estimator and Surrogate Scope

The behavioral encoder (`YonedaBehavioralProbeEncoder`) pools fixed-order probe responses from two normalized centered Gram matrices (temperature-scaled logit contrasts and probabilities), their alignment, entropy, and top-2 margin. A shared slot function maps each choice column equivariantly so rows of zero-initialized vision classification heads commute with teacher output-slot permutations; variable-choice language tasks pool choice slots into the task code (`choice_pool`).

For each student parameter tensor, `CoupledOperatorDecoder` scales output channels around the template state and applies a task-gated rank-`r` factor product along the original operator axes (plus channel-wise affine norm residuals). During meta-training, `coupled_layerwise_vjp_backward` runs one forward/backward pass on the assembled student network (`temperature = 2.0` KL) to obtain exact coupled parameter adjoints $\partial \mathcal{L}_{\text{full}} / \partial \theta_l$, replays one layer emission at a time into detached behavioral-code leaves, and executes one backward pass through the encoder. Full student activations, emitted parameters, parameter adjoints, and optimizer states remain resident in memory.

The `Uncoupled-Window-Ablation` / `Uncoupled-Ablation` control partitions student parameters into five disjoint architectural blocks and backpropagates the per-block mean temperature-2 KL across all five windows on every optimization step before gradient clipping while holding remaining blocks at template values (giving every decoder parameter the exact same 36-epoch AdamW cosine update schedule as the coupled arm). Because hidden vision blocks use a teacher-specific ridge readout on the reserved probes and each block is evaluated around a fixed reference network, this arm measures a **step-matched block-decoupled surrogate** rather than isolating the quadratic cross-covariance term of `ChunkSplittingCovarianceLossStmt` alone. Nonlinear distillation experiments alone establish no formal theorem.

---

## Micro-Gate Verification (`decode_v1/micro_gate.json`)

| Gate Predicate / Metric | Measured Value | Threshold / Requirement |
| --- | --- | --- |
| `passed` (`failed_conditions`) | `true` (`[]`) | All predicates pass |
| `Translator` GPU `T = 2.0` VJP parity (`max_abs_error`, slot-head & choice-pool) | `8.940697e-08` | Finite and `< 1.0e-5` before loading data |
| Holdout access during micro-gate | `metadata_only_reserved_zero_unseen_images_decoded` | Metadata-only class exclusion; `0` unseen images decoded |
| Seen backbone pretraining rows (`pretrain_seen_fit_count`) | `39,744` | `40,000 - 256 = 39,744` |
| Reserved seen-class unlabeled probes (`probe_count`) | `256` | `256` (`12–13` per superclass) |
| Labeled fit vs probe index overlap (`fit_probe_overlap`) | `0` | Exact `0` across backbone and all specialists |
| 12 pilot teachers (`vit_0..3,32..33`, `resnet_0..3,32..33`) accuracy range | `0.7850 .. 0.9500` | Every specialist `> 0.5000` |
| Pilot cross-architecture validation accuracy (`ViT -> ResNet-18`) | `0.5000` (`50.00%`) | `> 0.1500` and `>` constant-code baseline |
| Pilot constant-code validation accuracy | `0.2120` (`21.20%`) | Reference baseline (`+28.80` pp margin) |

---

## Study 1: Cross-Architecture Vision Specialists (`ViT -> ResNet-18`, `11.17M` Parameters)

### Specialist Teacher Cohorts and Probe Isolation (`SEED = 20260413`)

- **Unseen fine classes (`20`, one per CIFAR-100 superclass):** `[55, 73, 82, 16, 83, 39, 94, 14, 43, 12, 60, 15, 66, 79, 35, 27, 50, 96, 58, 89]`
- **Probe isolation (`vision_metrics.json`):** `256` seen-class probe indices reserved prior to any fitting; `pretrain_seen_fit_count = 39,744`, full study `fit_pool_count = 49,744`, `fit_probe_overlap = 0`, meta-training objective `functional_kl_on_reserved_unlabeled_probes`.

| Task Split | Teacher Architecture | Tasks | Min Test Acc | Mean Test Acc | Max Test Acc | Mean Test Loss | Labeled Fit Rows | Excluded Probe Overlap |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train (0..31) | `vit` | 32 | 0.7660 | 0.8237 | 0.9150 | 0.3161 | 4960..4977 | 23..40 |
| train (0..31) | `resnet` | 32 | 0.8890 | 0.9286 | 0.9750 | 0.2943 | 4960..4977 | 23..40 |
| validation (32..39) | `vit` | 8 | 0.7630 | 0.8213 | 0.8780 | 0.3171 | 4964..4974 | 26..36 |
| validation (32..39) | `resnet` | 8 | 0.8960 | 0.9276 | 0.9630 | 0.2946 | 4964..4974 | 26..36 |
| test unseen (40..47) | `vit` | 8 | 0.8250 | 0.8555 | 0.8810 | 0.4285 | 5000..5000 | 0..0 |
| test unseen (40..47) | `resnet` | 8 | 0.9190 | 0.9370 | 0.9510 | 0.3184 | 5000..5000 | 0..0 |

### Unseen-Class 10-Way Decoding Results (Tasks `40..47`, Official Test Split)

| Arm | Conditioning Source -> Decoded Student | Mean Unseen 10-Way Accuracy | Delta vs `Constant-Mean-ProbeCode` | Notes |
| --- | --- | ---: | ---: | --- |
| `Yoneda-CoupledVJP-SameArch` | `ResNet-18` -> `ResNet-18` (`11.17M`) | **`0.6388`** (`63.88%`) | `+0.5378` | Matched-architecture coupled VJP reference |
| `Uncoupled-Window-Ablation` | `ResNet-18` -> `ResNet-18` (`11.17M`) | `0.6123` (`61.23%`) | `+0.5113` | Step-matched 5-block decoupled surrogate (`-2.65` pp vs coupled) |
| **`Yoneda-CoupledVJP-CrossArch`** | **`ViT` -> `ResNet-18` (`11.17M`)** | **`0.5684`** (**`56.84%`**) | **`+0.4674`** | Zero-shot cross-architecture synthesis (`8.39 ms`, exact $8!$ $p = 2.48 \times 10^{-5}$) |
| `Task-Shuffled-ProbeCode` | Cyclic-shifted `ViT` -> `ResNet-18` | `0.1325` (`13.25%`) | `+0.0315` | Mismatched unseen-task conditioning control |
| `Mean-ArchB-Weights` | Mean of 32 training `ResNet-18` states | `0.1159` (`11.59%`) | `+0.0149` | Raw weight-space average baseline |
| `Constant-Mean-ProbeCode` | Mean training probe code -> `ResNet-18` | `0.1010` (`10.10%`) | `+0.0000` | Uninformative conditioning baseline (10-way chance = `0.1000`) |

### Cross-Architecture `ViT -> ResNet-18` $8 \times 8$ Unseen-Task Assignment Matrix

Rows denote unseen 10-way evaluation tasks (`task_40..47`); columns denote the conditioning `ViT` specialist (`vit_40..47`). The exact $8! = 40,320$ permutation test applies strictly to this cross-architecture `ViT -> ResNet-18` assignment matrix conditional on the sampled unseen-class sets and ordered output slots (`matched = 0.568375`, `cyclic = 0.132500`, **`exact_p = 2.480159e-05`** = `1 / 40,320`, 10,000-draw seeded Monte Carlo $p = 9.999000e-05$). Same-architecture `ResNet-18 -> ResNet-18` reports matched accuracy (`0.6388`) and hidden-channel gauge invariance below.

| Evaluation Task | `vit_40` | `vit_41` | `vit_42` | `vit_43` | `vit_44` | `vit_45` | `vit_46` | `vit_47` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `task_40` | **0.6110** | 0.1440 | 0.1190 | 0.0450 | 0.1490 | 0.0740 | 0.0260 | 0.2260 |
| `task_41` | 0.1550 | **0.5230** | 0.1000 | 0.0780 | 0.0450 | 0.1030 | 0.0670 | 0.0280 |
| `task_42` | 0.1120 | 0.1120 | **0.5900** | 0.2320 | 0.0910 | 0.1580 | 0.1650 | 0.0410 |
| `task_43` | 0.0550 | 0.0420 | 0.2350 | **0.5490** | 0.0830 | 0.0670 | 0.1080 | 0.0340 |
| `task_44` | 0.1530 | 0.0680 | 0.1500 | 0.0830 | **0.5140** | 0.0920 | 0.0220 | 0.0730 |
| `task_45` | 0.0800 | 0.0820 | 0.1010 | 0.0810 | 0.1050 | **0.6270** | 0.1380 | 0.0310 |
| `task_46` | 0.0700 | 0.0680 | 0.1510 | 0.0510 | 0.0870 | 0.1730 | **0.6000** | 0.1370 |
| `task_47` | 0.1340 | 0.1490 | 0.0420 | 0.0680 | 0.0830 | 0.0900 | 0.0630 | **0.5330** |

### Validation Probe-Collision Diagnostics (`28` Pairs Across Tasks `32..39`)

Across all $\binom{8}{2} = 28$ validation `ViT` task pairs, probe-response Frobenius distances spanned `12.0636 .. 13.6713` (mean `13.0437`), decoded student symmetric probe KL spanned `0.8197 .. 1.1471` (mean `1.0191`), and absolute validation accuracy gaps spanned `0.0000 .. 0.1750` (mean `0.0727`; Pearson $r(\text{probe distance}, \text{student symmetric KL}) = +0.7849$, $r(\text{probe distance}, \text{accuracy gap}) = -0.2668$), confirming zero collapsed or colliding probe codes prior to unseen evaluation.

### Weight-Space Hidden-Unit Permutation Gauge Invariance (`Permuted-Teacher-Weights-GaugeTest`)

Reversing internal attention heads and MLP hidden units (`ViT`) or convolutional channels (`ResNet-18`) produces an isomorphic teacher in a distinct weight-space gauge before re-querying probe responses and decoding `ResNet-18` weights:

- **`ViT` hidden permutation (`ViT -> ResNet-18`):** `max_probe_abs_diff = 3.099442e-06`, `max_weight_abs_diff = 4.768372e-07`, **`max_accuracy_abs_diff = 0.000000`**
- **`ResNet-18` hidden permutation (`ResNet-18 -> ResNet-18`):** `max_probe_abs_diff = 1.502037e-05`, `max_weight_abs_diff = 9.536743e-07`, **`max_accuracy_abs_diff = 0.000000`**

| Unseen Task | `ViT` Orig Acc | `ViT` Permuted Acc | `|Delta|` | `ResNet` Orig Acc | `ResNet` Permuted Acc | `|Delta|` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `task_40` | 0.6110 | 0.6110 | 0.000000 | 0.6860 | 0.6860 | 0.000000 |
| `task_41` | 0.5230 | 0.5230 | 0.000000 | 0.5870 | 0.5870 | 0.000000 |
| `task_42` | 0.5900 | 0.5900 | 0.000000 | 0.6460 | 0.6460 | 0.000000 |
| `task_43` | 0.5490 | 0.5490 | 0.000000 | 0.6380 | 0.6380 | 0.000000 |
| `task_44` | 0.5140 | 0.5140 | 0.000000 | 0.6320 | 0.6320 | 0.000000 |
| `task_45` | 0.6270 | 0.6270 | 0.000000 | 0.6810 | 0.6810 | 0.000000 |
| `task_46` | 0.6000 | 0.6000 | 0.000000 | 0.6460 | 0.6460 | 0.000000 |
| `task_47` | 0.5330 | 0.5330 | 0.000000 | 0.5940 | 0.5940 | 0.000000 |

### Adaptation Latency vs Direct Probe-Only Knowledge Distillation (`direct_kd`)

Direct distillation optimizes a fresh `ResNet-18` student directly on the 256 unlabeled probe logits of each unseen `ViT` teacher (`0..100` AdamW steps, recording cumulative parameter-update milliseconds excluding test evaluation). Total warm-start adaptation latency adds single-forward emission time (`8.56 ms` mean per-task decode) to the five-step probe refinement (`136.84 ms`):

| Method / Budget | Mean Unseen 10-Way Accuracy | Update Time (ms) | Total Adaptation Latency (ms) |
| --- | ---: | ---: | ---: |
| Direct KD (0 steps) | 0.1000 | 0.00 | 0.00 |
| Direct KD (1 steps) | 0.1059 | 27.02 | 27.02 |
| Direct KD (2 steps) | 0.1059 | 54.87 | 54.87 |
| Direct KD (5 steps) | 0.1060 | 137.78 | 137.78 |
| Direct KD (10 steps) | 0.1064 | 274.96 | 274.96 |
| Direct KD (25 steps) | 0.1064 | 683.16 | 683.16 |
| Direct KD (50 steps) | 0.1106 | 1363.35 | 1363.35 |
| Direct KD (100 steps) | 0.3693 | 2723.06 | 2723.06 |
| `Yoneda-CoupledVJP-CrossArch` (0 KD steps) | 0.5684 | 0.00 | 8.56 |
| `Yoneda-CoupledVJP-CrossArch` + 5 KD steps | 0.5803 | 136.84 | 145.40 |

---

## Study 2: Full-Model `Pythia-70M` Scaling (`70,426,624` Parameters)

### Protocol, Rank Parameterization, and Teacher Competence

The 32 symbolic rules in [`reasoning.py`](reasoning.py) pair 16 arithmetic, bitwise, and polynomial base functions over $(a, b, c) \in \{0,\dots,7\}^3$ (`512` triples: `64` reserved unlabeled probes, `320` labeled fit triples, `128` held-out test triples; exact `128/128/128/128` 4-class balance over the full cube) with two `c`-axis maps (`plus_c` and `reflect_c`): `20` training tasks (`10` bases), `6` validation tasks (`3` bases), and `6` held-out test tasks (`3` held-out bases: `modulo_five`, `bitcount_mix`, `quadratic_cross`).

`CoupledOperatorDecoder` emits all `70,426,624` parameters of `EleutherAI/pythia-70m`, including `embed_in` and `embed_out` (`50,304 x 512`). Ranks `16`, `64`, and `512` form a **descriptive three-rank ladder** (`rank_comparison_scope = "descriptive_three_rank_ladder"`) with no single predeclared primary rank. On `Pythia-70M`, `rank` bounds the multiplicative `u @ v^T` factor width (`min(rows, cols) = 512` across matrix operators), whereas per-row template scaling `base * (1 + scale)` can already induce full-rank parameter deltas relative to a nonzero `base` matrix even at `r = 16`. Because the six held-out tasks comprise three base families paired with `(+c, reflect_c)`, the $3! = 6$ whole-base permutation test (`whole_base_family_assignment`, minimum family $p = 1/6$) is the family-level assignment test, while the $6! = 720$ row test is descriptive.

#### `Pythia-70M` Specialist Teacher Summary (`8` Epochs / `160` AdamW Steps)

| Split | Rules | Min Held-Out Acc | Mean Held-Out Acc | Max Held-Out Acc | Mean Held-Out Loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| `train` | 20 | 0.2109 | 0.2762 | 0.5859 | 1.9272 |
| `validation` | 6 | 0.1562 | 0.2370 | 0.2891 | 1.6770 |
| `test` | 6 | 0.1875 | 0.2513 | 0.3203 | 2.1696 |

Unedited `Base-Pythia-70M` scores **`0.2643` (`26.43%`)** on the six test rules (4-way chance = `0.2500`). Under the fixed `160`-step budget on `320` symbolic triples, only a subset of linear/weighted training teachers exceeded chance (up to `58.59%`), while the six held-out nonlinear/modular test teachers averaged `25.13%`.

### Descriptive Three-Rank `Pythia-70M` Decoding Results (`70,426,624` Decoded Parameters)

| Rank `r` | `Yoneda-CoupledVJP` | `Uncoupled-Ablation` | `Constant-Mean-ProbeCode` | `Task-Shuffled-ProbeCode` | Val Acc | Probe KL (Epoch 1 -> 36) | Family $3!$ `exact_p` | Row $6!$ `exact_p` | Decoder Ratio | Peak GPU MB | Forward (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `16` | 0.2318 | 0.2344 | 0.2578 | 0.2682 | 0.2448 | 9.4597 -> 0.0994 | 1.0000 | 0.8639 | 0.1918 | 1481.99 | 5.80 |
| `64` | 0.2487 | 0.2344 | 0.2578 | 0.2656 | 0.2435 | 11.3135 -> 0.0763 | 0.8333 | 0.8333 | 0.2969 | 1575.07 | 5.71 |
| `512` | 0.2487 | 0.2344 | 0.2578 | 0.2656 | 0.2409 | 12.7048 -> 0.0527 | 0.8333 | 0.8333 | 1.2775 | 2729.35 | 7.02 |

#### Rank `16` Whole-Base Family Matrix ($3! = 6$, `exact_p = 1.000000`)

| Evaluation Base Family | `modulo_five` Code | `bitcount_mix` Code | `quadratic_cross` Code |
| --- | ---: | ---: | ---: |
| `modulo_five` | **0.2383** | 0.2539 | 0.2812 |
| `bitcount_mix` | 0.2773 | **0.2109** | 0.2500 |
| `quadratic_cross` | 0.2383 | 0.2461 | **0.2461** |
#### Rank `64` Whole-Base Family Matrix ($3! = 6$, `exact_p = 0.833333`)

| Evaluation Base Family | `modulo_five` Code | `bitcount_mix` Code | `quadratic_cross` Code |
| --- | ---: | ---: | ---: |
| `modulo_five` | **0.2383** | 0.2539 | 0.2500 |
| `bitcount_mix` | 0.2773 | **0.2227** | 0.2812 |
| `quadratic_cross` | 0.2383 | 0.2852 | **0.2852** |
#### Rank `512` Whole-Base Family Matrix ($3! = 6$, `exact_p = 0.833333`)

| Evaluation Base Family | `modulo_five` Code | `bitcount_mix` Code | `quadratic_cross` Code |
| --- | ---: | ---: | ---: |
| `modulo_five` | **0.2383** | 0.2539 | 0.2500 |
| `bitcount_mix` | 0.2773 | **0.2227** | 0.2812 |
| `quadratic_cross` | 0.2383 | 0.2852 | **0.2852** |

**Interpretation of `Pythia-70M` Optimization vs Held-Out Generalization:** Coupled layerwise adjoint replay scales cleanly to `70,426,624` full-transformer parameters in `1.48–2.73 GB` peak GPU memory and `5.71–7.02 ms` per full weight synthesis, driving training probe distillation KL below `0.10` at every rank (`0.0527` at `r = 512`). Held-out symbolic accuracy remains near `25%` chance across all arms (`whole_base_family_assignment` $p = 1.0000, 0.8333, 0.8333$) because the six held-out `Pythia-70M` teachers themselves averaged `25.13%` test accuracy (`18.75%–32.03%`), providing no above-chance generalizing behavior on the 64 probe prompts for the decoder to transfer.

### Complete 32-Rule `Pythia-70M` Teacher Accuracies and Split Label Histograms (`0/1/2/3`)

| Rule | Split | Teacher Test Acc | Teacher Test Loss | Probe Labels (`n=64`) | Fit Labels (`n=320`) | Test Labels (`n=128`) |
| --- | --- | ---: | ---: | --- | --- | --- |
| `linear_sum_plus_c` | `train` | 0.2109 | 1.3863 | `9/25/14/16` | `78/76/81/85` | `41/27/33/27` |
| `linear_sum_reflect_c` | `train` | 0.2656 | 2.3113 | `17/13/18/16` | `81/81/73/85` | `30/34/37/27` |
| `linear_diff_plus_c` | `train` | 0.3047 | 1.4945 | `13/18/10/23` | `80/82/79/79` | `35/28/39/26` |
| `linear_diff_reflect_c` | `train` | 0.3281 | 2.6047 | `13/14/22/15` | `73/85/81/81` | `42/29/25/32` |
| `weighted_2_1_plus_c` | `train` | 0.2266 | 1.3863 | `18/11/12/23` | `77/88/85/70` | `33/29/31/35` |
| `weighted_2_1_reflect_c` | `train` | 0.2969 | 2.0801 | `16/15/18/15` | `79/75/80/86` | `33/38/30/27` |
| `weighted_1_2_plus_c` | `train` | 0.2109 | 2.3666 | `15/14/15/20` | `74/82/83/81` | `39/32/30/27` |
| `weighted_1_2_reflect_c` | `train` | 0.2266 | 4.1702 | `16/13/18/17` | `81/79/79/81` | `31/36/31/30` |
| `product_plus_c` | `train` | 0.5859 | 1.0281 | `18/15/17/14` | `86/73/78/83` | `24/40/33/31` |
| `product_reflect_c` | `train` | 0.3047 | 1.9461 | `16/18/17/13` | `82/77/81/80` | `30/33/30/35` |
| `quadratic_a_plus_c` | `train` | 0.2109 | 1.9217 | `11/13/12/28` | `82/88/77/73` | `35/27/39/27` |
| `quadratic_a_reflect_c` | `train` | 0.2422 | 1.3058 | `19/17/16/12` | `72/80/82/86` | `37/31/30/30` |
| `quadratic_b_plus_c` | `train` | 0.2109 | 1.3687 | `8/16/15/25` | `79/85/80/76` | `41/27/33/27` |
| `quadratic_b_reflect_c` | `train` | 0.2734 | 2.1223 | `17/13/18/16` | `76/84/78/82` | `35/31/32/30` |
| `bitwise_xor_plus_c` | `train` | 0.2344 | 1.4697 | `9/23/14/18` | `75/79/84/82` | `44/26/30/28` |
| `bitwise_xor_reflect_c` | `train` | 0.2422 | 2.9678 | `20/14/15/15` | `75/83/79/83` | `33/31/34/30` |
| `bitwise_or_shift_plus_c` | `train` | 0.3594 | 1.2787 | `12/14/16/22` | `80/81/86/73` | `36/33/26/33` |
| `bitwise_or_shift_reflect_c` | `train` | 0.2188 | 1.3863 | `20/17/14/13` | `79/76/78/87` | `29/35/36/28` |
| `maximum_plus_parity_plus_c` | `train` | 0.2344 | 2.2424 | `10/13/15/26` | `83/80/85/72` | `35/35/28/30` |
| `maximum_plus_parity_reflect_c` | `train` | 0.3359 | 1.7071 | `21/14/16/13` | `81/82/78/79` | `26/32/34/36` |
| `minimum_plus_parity_plus_c` | `validation` | 0.2500 | 1.6047 | `12/15/13/24` | `85/81/83/71` | `31/32/32/33` |
| `minimum_plus_parity_reflect_c` | `validation` | 0.2188 | 1.3863 | `20/17/17/10` | `76/80/83/81` | `32/31/28/37` |
| `abs_diff_plus_c` | `validation` | 0.2891 | 1.9323 | `9/22/14/19` | `82/81/77/80` | `37/25/37/29` |
| `abs_diff_reflect_c` | `validation` | 0.2422 | 1.7011 | `19/14/16/15` | `73/82/81/84` | `36/32/31/29` |
| `quotient_step_plus_c` | `validation` | 0.1562 | 1.6845 | `16/23/15/10` | `80/80/79/81` | `32/25/34/37` |
| `quotient_step_reflect_c` | `validation` | 0.2656 | 1.7530 | `13/17/20/14` | `71/88/81/80` | `44/23/27/34` |
| `modulo_five_plus_c` | `test` | 0.2266 | 3.3857 | `14/15/17/18` | `82/79/78/81` | `32/34/33/29` |
| `modulo_five_reflect_c` | `test` | 0.2500 | 1.5835 | `10/21/17/16` | `86/78/75/81` | `32/29/36/31` |
| `bitcount_mix_plus_c` | `test` | 0.1875 | 1.3863 | `10/17/19/18` | `79/84/85/72` | `39/27/24/38` |
| `bitcount_mix_reflect_c` | `test` | 0.2266 | 1.3863 | `12/15/17/20` | `83/68/88/81` | `33/45/23/27` |
| `quadratic_cross_plus_c` | `test` | 0.2969 | 2.8824 | `7/20/18/19` | `83/82/72/83` | `38/26/38/26` |
| `quadratic_cross_reflect_c` | `test` | 0.3203 | 2.3935 | `15/9/20/20` | `78/82/78/82` | `35/37/30/26` |

---

## Multi-Scale Parameter Decoding Summary

Rows compare full-parameter behavioral decoding systems recorded in this repository. Data regimes, teacher competencies, controls, and evaluation metrics differ across CNN3 (CIFAR-10 zoo reconstruction in [SANE 0.2.0](../../D_reproduced_medium_experiments/sane/README.md)), `ResNet-18` (zero-shot cross-architecture `ViT -> ResNet-18` unseen 10-way CIFAR-100 synthesis), and `Pythia-70M` (held-out 4-way symbolic cube rules), limiting cross-target accuracy comparisons to descriptive systems context.

| Target Model | Operator Rank | Decoded Parameters | Decoder / Student Ratio | Peak Fit GPU MB | Forward Latency (ms) | Held-Out Accuracy | Delta vs Constant-Code |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN3 (11.3K nominal, SANE 0.2.0) | n/a | 10,853 | 18662.0677 | n/a | n/a | 0.2249 | +0.1249 |
| ResNet-18 | `16` | 11,173,962 | 0.1513 | 2655.19 | 8.39 | 0.5684 | +0.4674 |
| Pythia-70M | `16` | 70,426,624 | 0.1918 | 1481.99 | 5.80 | 0.2318 | -0.0260 |
| Pythia-70M | `64` | 70,426,624 | 0.2969 | 1575.07 | 5.71 | 0.2487 | -0.0091 |
| Pythia-70M | `512` | 70,426,624 | 1.2775 | 2729.35 | 7.02 | 0.2487 | -0.0091 |
