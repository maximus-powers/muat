# Yoneda behavioral atlas

Can a Yoneda fingerprint predict forced-choice accuracy for a language
model from an unseen architecture family? **Across 63 held-out conditions,
the full dual-channel encoder did worse than a size-only predictor.** It
ranked models well within several families, especially Mistral and Llama,
but those rankings did not transfer to a common scale. Only the smallest
D-optimal panel improved pooled squared error over size in the ablation.

The [measured atlas](../../../spaces/atlas_xray/yoneda_atlas_summary.json)
covers 131 conditions across four modalities. Its [local viewer](../../../spaces/atlas_xray/)
uses a single fit to all conditions. The family-held-out results below
come from a separate fit for each held-out family.

## Cohort and coverage

All 100 public SafeTensors repositories passed revision verification.
A condition specifies a repository, tower or modality, and precision.
The same checkpoint can contribute multiple rows, so the counts below
overstate the number of independent models.

| Modality | Candidate | Skipped | Completed |
| --- | ---: | ---: | ---: |
| LLM | 63 | 0 | 63 |
| Vision | 42 | 2 | 40 |
| Text | 23 | 3 | 20 |
| Audio | 8 | 0 | 8 |
| Total | 136 | 5 | 131 |

No repositories were unavailable. Five extractions failed, all outside
the language-model cohort. The SigLIP text failures affected only the
text towers. The FP32 vision reference for `google/siglip-base-patch16-224`
completed even though its FP32 text and INT8 vision conditions failed.

| Skipped condition | Extraction error |
| --- | --- |
| `facebook--convnext-small-224-vision-int8` | `RuntimeError` |
| `google--siglip-base-patch16-224-text-fp32` | `AttributeError` |
| `google--siglip-base-patch16-224-vision-int8` | `RuntimeError` |
| `google--siglip-base-patch16-256-text-fp32` | `AttributeError` |
| `google--siglip-large-patch16-256-text-fp32` | `AttributeError` |

The audio cohort includes six Whisper variants and two **fine-tuned** models,
`facebook/wav2vec2-base-960h` and `MIT/ast-finetuned-audioset-10-10-0.4593`.
These results cannot characterize purely self-supervised audio encoders.

## Predicting accuracy in an unseen family

The outcome is templated, byte-normalized forced-choice accuracy on
[`CAPABILITY_PANEL`](../../behavioral-fingerprinting/src/behavioral_fingerprinting/capability_panel.py#L49-L60).
The executed panel has **96 synthetic items**, 24 each in arithmetic, code,
reasoning and calibration. Each item offers four continuations. The lowest
negative log likelihood (NLL) per UTF-8 byte wins, with fractional credit
for ties. This narrow outcome does not measure general capability.

**K counts held-out anchor queries.** The 128 shared Rosetta anchors and
128 language diagnostics form the input bank. The outcome items are
separate. K excludes outcome scoring and the queries used to train the
encoder. The primary design uses `stratified`, K = 256 and `dual`.

[Leave-one-architecture-family-out evaluation](analysis.py#L179-L239)
(LOFO) keeps all precisions and derivatives together by native architecture.
SmolLM2 belongs to Llama, GPT-NeoX to Pythia, and Phi and OLMo share a fold.
Each fold fits the encoder, a linear control on log parameter count, and
a ridge regression of control residuals on embeddings using training
families only. The held-out prediction adds the fitted residual to the size
prediction.

### Primary results

ρ is Spearman correlation with accuracy. Δρ subtracts the size-only ρ
before rounding. R² compares squared error with variation about the scored
subset mean. Partial R² is one minus the ratio of prediction to size-only
squared error. The pooled row scores all out-of-fold predictions together.
Byte NLL averages the four option losses over all language diagnostics
and conditions. Mean error is predicted minus observed accuracy.

| Held-out family | n | ρ | Size ρ | Δρ | R² | Partial R² | Byte NLL | Mean error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `llama` | 17 | 0.7471 | 0.5618 | +0.1852 | +0.3217 | +0.2576 | 1.0821 | -0.0009 |
| `mistral` | 6 | 0.8857 | 0.6761 | +0.2096 | -0.0689 | +0.1653 | 1.1441 | -0.0258 |
| `qwen2` | 21 | 0.4750 | 0.1958 | +0.2792 | -0.2874 | -0.3798 | 1.1662 | +0.0375 |
| `pythia` | 6 | 0.3769 | 0.3582 | +0.0186 | -2.9195 | -0.3303 | 1.3252 | -0.0847 |
| `gemma2` | 8 | -0.0719 | -0.0549 | -0.0170 | -12.6772 | -0.0559 | 1.1615 | +0.0557 |
| `phi3_olmo` | 5 | 0.6000 | 0.6708 | -0.0708 | -0.3461 | -0.7125 | 1.1069 | -0.0238 |
| Pooled | 63 | 0.0392 | 0.0608 | -0.0215 | -0.2872 | -0.1659 | 1.1513 | +0.0069 |

Mistral had the strongest rank correlation, though it had just six rows.
Llama improved both ranking and squared error over size. The Qwen2.5 group
(`qwen2`) had the largest rank gain yet worse squared error than size.
A constant shift preserves a family's ranking while changing its position
relative to every other family. For example, the model underpredicted
Pythia and overpredicted Gemma 2.

As a descriptive check, the sum of family sizes times squared family mean
errors accounts for **40.07%** of the pooled squared error. The family
differences in baseline diagnostic byte NLL are consistent with an intercept
shift. The study does not isolate byte NLL as the cause. No held-out
intercept correction enters these scores.

### Pilot overlap and sensitivity

The [micro gate](analysis.py#L59-L91) checked eight extractions, including
audio masking and finite values. Its predictive smoke check left out one
of four LLMs at a time and used only mean byte margin and entropy. Maximum
absolute correlation with vocabulary size was 0.419137, partial R² was
+0.241941 and Δρ was +0.400000. The check tested neither architecture
transfer nor a trained trunk. It required a maximum absolute correlation
below 0.98 and positive partial R².

The primary table includes six precision rows from the four pilot repositories
`Qwen/Qwen2.5-0.5B`, `Qwen/Qwen2.5-1.5B-Instruct`, `unsloth/Llama-3.2-1B`
and `unsloth/Llama-3.2-3B-Instruct`. The last contributed BF16, INT8 and NF4.
The sensitivity analysis rescored existing predictions without refitting.
Removing pilot rows leaves 57 of 63. Removing both pilot families leaves
25 of 63 across Mistral, Pythia, Gemma 2 and Phi/OLMo. Neither exclusion
restores a positive pooled partial R².

| Scored subset | n | ρ | Size ρ | Δρ | R² | Partial R² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All non-pilot rows | 57 | -0.0189 | 0.0752 | -0.0941 | -0.2892 | -0.1660 |
| Four unpiloted families | 25 | -0.3429 | -0.3993 | +0.0565 | -0.6188 | -0.1264 |
| Llama without pilots | 13 | 0.7182 | 0.6622 | +0.0560 | +0.3334 | +0.1941 |
| Qwen2 without pilots | 19 | 0.4520 | 0.2322 | +0.2197 | -0.2427 | -0.3293 |

## Rosetta alignment across modalities

For each condition, we centered and normalized the kernel on the same 128
anchor positions. [Mean centered kernel alignment](reporting.py) (CKA) is
the inner product of two modality means, equivalent to averaging over all
cross-modality pairs. Each unrestricted test jointly shuffled rows and
columns of one kernel 10,000 times. The unadjusted p-value uses one plus
the exceedance count divided by 10,001. A dash marks an inapplicable test.

| Pair | Mean CKA | Unrestricted p | Within source/split p |
| --- | ---: | ---: | ---: |
| `text-llm` | 0.7583 | 0.0001 | — |
| `vision-text` | 0.5080 | 0.0001 | — |
| `vision-llm` | 0.4719 | 0.0001 | — |
| `text-audio` | 0.2243 | 0.0001 | 0.0916 |
| `audio-llm` | 0.1932 | 0.0001 | 0.1212 |
| `vision-audio` | 0.1921 | 0.0001 | 0.1425 |

The visual concepts and spoken content are unrelated. Each CIFAR-100 coarse
class maps deterministically to one audio source and split. Unrestricted
audio comparisons are **exploratory arbitrary-pair controls**. Shuffling
across sources also destroys recording and split structure.

The sensitivity test used 10,000 permutations restricted to
`PolyAI/minds14::train` (64), `google/speech_commands::train` (32) and
`google/speech_commands::validation` (32). All three audio p-values then
exceeded 0.05. The data do not establish that speech represents the paired
visual concept.

## Post-training and quantization

These tasks use the primary LOFO embeddings. Repository tags describe
model conditions and cannot establish training history or causal effects.

### Specialist classification in the 7B–9B BF16 subset

Only 18 BF16 conditions enter this five-class task. The study defines the
7B–9B tier as at least 6.5 billion and fewer than 10 billion parameters.
Each cell gives **training / test** counts for a held-out family.

| Held-out family | Total | base | abliterated | instruct | r1-distilled | math/code |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `llama` | 13 / 5 | 3 / 1 | 1 / 1 | 6 / 2 | 1 / 1 | 2 / 0 |
| `mistral` | 14 / 4 | 3 / 1 | 2 / 0 | 5 / 3 | 2 / 0 | 2 / 0 |
| `qwen2` | 12 / 6 | 3 / 1 | 1 / 1 | 7 / 1 | 1 / 1 | 0 / 2 |
| `pythia` | 18 / 0 | 4 / 0 | 2 / 0 | 8 / 0 | 2 / 0 | 2 / 0 |
| `gemma2` | 16 / 2 | 3 / 1 | 2 / 0 | 7 / 1 | 2 / 0 | 2 / 0 |
| `phi3_olmo` | 17 / 1 | 4 / 0 | 2 / 0 | 7 / 1 | 2 / 0 | 2 / 0 |

The table below gives one-vs-rest ROC-AUC. Within each fold, a class must
have positive and negative examples in both training and test sets.
The macro average uses only supported classes. A dash means the contrast
is not estimable. Perfect scores for Gemma 2 and Mistral rest on very
small test sets. Phi/OLMo has one test row and Pythia has none.

| Held-out family | base | abliterated | instruct | r1-distilled | math/code | Macro AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `llama` | 1.0000 | 0.7500 | 0.5000 | 1.0000 | — | 0.8125 |
| `mistral` | 1.0000 | — | 1.0000 | — | — | 1.0000 |
| `qwen2` | 0.8000 | 1.0000 | 0.4000 | 0.0000 | — | 0.5500 |
| `pythia` | — | — | — | — | — | — |
| `gemma2` | 1.0000 | — | 1.0000 | — | — | 1.0000 |
| `phi3_olmo` | — | — | — | — | — | — |
| Pooled | 0.7857 | 0.7813 | 0.6625 | 0.2188 | 0.1250 | 0.5146 |

When Qwen2 is held out, both `math/code` positives are in the test set.
With zero training positives the ridge score is identically zero. Its
tied raw AUC of 0.5000 is non-estimable and excluded from the supported
macro. The pooled row retains the original cross-fold scores, including
this unsupported class. Pooled accuracy was **0.5000** and macro AUC was
**0.5146**. Cross-fold score offsets can affect these pooled AUCs.

### All-size NF4 detection and paired changes

The NF4 detector used all 63 LLM conditions, including 10 NF4 positives.
Accuracy was **0.8413** and macro ROC-AUC was **0.5453**. Predicting the
majority class for all 63 rows gives the same accuracy.

In 10 matched repositories, ridge regression used NF4 minus BF16 embedding
differences to predict the corresponding accuracy changes. The out-of-family
predictions ranked changes in the wrong direction (ρ = **-0.6364**) and
had **R² = -1.5024**. This experiment provides no support for predicting
quantization damage from those differences.

### Cross-family retrieval

Each distilled query searched the other families' 7B–9B BF16 embeddings
by descending dot product. Twin rank is the one-based position of the first
other R1-distilled model. Neither query retrieved its twin first.

| Query | Nearest model outside the family | Twin rank |
| --- | --- | ---: |
| `DeepSeek-R1-Distill-Qwen-7B` | `Mistral-7B-v0.1` | 9 |
| `DeepSeek-R1-Distill-Llama-8B` | `Qwen2.5-Math-7B-Instruct` | 13 |

## Probe selection, budget and channel ablations

For each training fold, [panel selection](../../behavioral-fingerprinting/src/behavioral_fingerprinting/probing_strategies.py)
concatenated 64-channel training responses for each anchor and standardized
each column over the 256 anchors. Nested prefixes were frozen before scoring.

- `stratified` alternates shared anchors with diagnostics, cycling through
  math, code, reasoning and safety.
- `d_optimal` uses pivoted Cholesky on the regularized training Gram matrix.
  The receipts contain no separate `pivoted_qr` run.
- `random` uses ten seeded orders. Entries show mean ± sample SD across
  orders. This variation does not quantify uncertainty across model families.

Each fold trained a separate [Yoneda encoder](../../behavioral-fingerprinting/src/behavioral_fingerprinting/yoneda_encoder.py)
per channel mode on the full training bank. `relational_only` uses 48 kernel
projections, `absolute_only` uses
16 scale, spectrum and diagnostic features, and `dual` uses both. Smaller
panels recompute the active Gram matrix and spectrum. All orders select the
same anchors at K = 256.

**Rank** is mean `effective_rank`, the exponential of the entropy of
normalized singular values before channel masking. **Radius** is
`max_concept_to_panel_distance`, the largest Euclidean distance from an
omitted anchor to its nearest selected anchor in standardized training
space, averaged across folds. The full panel has radius zero. Radius is
shared across tiers and modes for a given selection.

Only `d_optimal` at K = 8 yielded positive all-size partial R² in each
channel mode. Its dual-channel gain did not persist in the 7B–9B tier.
Greater coverage alone did not improve prediction consistently. These
comparisons reuse the same held-out rows and do not validate a new choice
of budget.

### All sizes · 63 conditions

#### Dual channel

| Strategy | K | ρ | Δρ | Partial R² | Rank | Radius |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `stratified` | 8 | 0.1041 | +0.0433 | -0.1217 | 5.9886 | 65.4502 |
| `stratified` | 16 | 0.1026 | +0.0418 | -0.0975 | 9.1186 | 56.3916 |
| `stratified` | 32 | 0.0644 | +0.0037 | -0.2482 | 14.0873 | 56.2980 |
| `stratified` | 64 | 0.0696 | +0.0089 | -0.1773 | 22.1161 | 56.2980 |
| `stratified` | 128 | 0.0735 | +0.0127 | -0.1789 | 36.8300 | 43.5932 |
| `stratified` | 256 | 0.0392 | -0.0215 | -0.1659 | 61.2648 | 0.0000 |
| `d_optimal` | 8 | 0.2481 | +0.1874 | +0.0468 | 5.7878 | 58.3774 |
| `d_optimal` | 16 | 0.0950 | +0.0342 | -0.0505 | 9.9941 | 36.3010 |
| `d_optimal` | 32 | 0.1159 | +0.0552 | -0.0531 | 17.8779 | 24.5159 |
| `d_optimal` | 64 | 0.1285 | +0.0677 | -0.1552 | 30.7348 | 19.6560 |
| `d_optimal` | 128 | 0.0640 | +0.0033 | -0.2043 | 49.0466 | 14.3044 |
| `d_optimal` | 256 | 0.0392 | -0.0215 | -0.1659 | 61.2648 | 0.0000 |
| `random` | 8 | 0.0759 ± 0.0997 | +0.0151 ± 0.0997 | -0.2133 ± 0.1066 | 5.1734 ± 0.3447 | 86.1340 ± 9.7426 |
| `random` | 16 | 0.0678 ± 0.1049 | +0.0070 ± 0.1049 | -0.2380 ± 0.1930 | 8.4816 ± 0.4998 | 74.4066 ± 17.8432 |
| `random` | 32 | 0.0418 ± 0.0535 | -0.0190 ± 0.0535 | -0.3017 ± 0.0777 | 13.6954 ± 0.5009 | 51.0137 ± 6.1219 |
| `random` | 64 | 0.0813 ± 0.0482 | +0.0206 ± 0.0482 | -0.2055 ± 0.0655 | 22.2023 ± 0.6023 | 40.6907 ± 3.6490 |
| `random` | 128 | 0.0743 ± 0.0257 | +0.0136 ± 0.0257 | -0.1700 ± 0.0274 | 37.4509 ± 0.8726 | 24.9455 ± 6.1894 |
| `random` | 256 | 0.0392 ± 0.0000 | -0.0215 ± 0.0000 | -0.1659 ± 0.0000 | 61.2648 ± 0.0000 | 0.0000 ± 0.0000 |

<details>
<summary>Absolute features only</summary>

| Strategy | K | ρ | Δρ | Partial R² | Rank | Radius |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `stratified` | 8 | 0.0648 | +0.0040 | -0.1357 | 5.9886 | 65.4502 |
| `stratified` | 16 | 0.0585 | -0.0023 | -0.1599 | 9.1186 | 56.3916 |
| `stratified` | 32 | 0.0185 | -0.0423 | -0.2130 | 14.0873 | 56.2980 |
| `stratified` | 64 | 0.0761 | +0.0154 | -0.1295 | 22.1161 | 56.2980 |
| `stratified` | 128 | 0.0989 | +0.0381 | -0.1030 | 36.8300 | 43.5932 |
| `stratified` | 256 | 0.0710 | +0.0102 | -0.1502 | 61.2648 | 0.0000 |
| `d_optimal` | 8 | 0.1703 | +0.1095 | +0.0066 | 5.7878 | 58.3774 |
| `d_optimal` | 16 | 0.0874 | +0.0266 | -0.0614 | 9.9941 | 36.3010 |
| `d_optimal` | 32 | 0.1062 | +0.0454 | -0.0726 | 17.8779 | 24.5159 |
| `d_optimal` | 64 | 0.1550 | +0.0942 | -0.0826 | 30.7348 | 19.6560 |
| `d_optimal` | 128 | 0.0990 | +0.0383 | -0.1894 | 49.0466 | 14.3044 |
| `d_optimal` | 256 | 0.0710 | +0.0102 | -0.1502 | 61.2648 | 0.0000 |
| `random` | 8 | 0.0613 ± 0.0737 | +0.0005 ± 0.0737 | -0.2081 ± 0.1201 | 5.1734 ± 0.3447 | 86.1340 ± 9.7426 |
| `random` | 16 | 0.0575 ± 0.0941 | -0.0033 ± 0.0941 | -0.2162 ± 0.1636 | 8.4816 ± 0.4998 | 74.4066 ± 17.8432 |
| `random` | 32 | 0.0278 ± 0.0465 | -0.0329 ± 0.0465 | -0.2704 ± 0.0819 | 13.6954 ± 0.5009 | 51.0137 ± 6.1219 |
| `random` | 64 | 0.0936 ± 0.0353 | +0.0328 ± 0.0353 | -0.1441 ± 0.0665 | 22.2023 ± 0.6023 | 40.6907 ± 3.6490 |
| `random` | 128 | 0.1134 ± 0.0167 | +0.0527 ± 0.0167 | -0.0954 ± 0.0204 | 37.4509 ± 0.8726 | 24.9455 ± 6.1894 |
| `random` | 256 | 0.0710 ± 0.0000 | +0.0102 ± 0.0000 | -0.1502 ± 0.0000 | 61.2648 ± 0.0000 | 0.0000 ± 0.0000 |

</details>

<details>
<summary>Relational features only</summary>

| Strategy | K | ρ | Δρ | Partial R² | Rank | Radius |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `stratified` | 8 | 0.1521 | +0.0913 | -0.4161 | 5.9886 | 65.4502 |
| `stratified` | 16 | 0.1198 | +0.0590 | -0.4590 | 9.1186 | 56.3916 |
| `stratified` | 32 | 0.1150 | +0.0542 | -0.4557 | 14.0873 | 56.2980 |
| `stratified` | 64 | -0.0186 | -0.0794 | -0.5151 | 22.1161 | 56.2980 |
| `stratified` | 128 | 0.1091 | +0.0483 | -0.5053 | 36.8300 | 43.5932 |
| `stratified` | 256 | 0.0232 | -0.0375 | -0.6287 | 61.2648 | 0.0000 |
| `d_optimal` | 8 | 0.3582 | +0.2974 | +0.0132 | 5.7878 | 58.3774 |
| `d_optimal` | 16 | 0.3180 | +0.2573 | -0.1488 | 9.9941 | 36.3010 |
| `d_optimal` | 32 | 0.1038 | +0.0430 | -0.6351 | 17.8779 | 24.5159 |
| `d_optimal` | 64 | 0.4435 | +0.3827 | -0.3390 | 30.7348 | 19.6560 |
| `d_optimal` | 128 | -0.0376 | -0.0983 | -1.0354 | 49.0466 | 14.3044 |
| `d_optimal` | 256 | 0.0232 | -0.0375 | -0.6287 | 61.2648 | 0.0000 |
| `random` | 8 | 0.1178 ± 0.1715 | +0.0570 ± 0.1715 | -0.4856 ± 0.3361 | 5.1734 ± 0.3447 | 86.1340 ± 9.7426 |
| `random` | 16 | 0.1757 ± 0.0949 | +0.1149 ± 0.0949 | -0.4877 ± 0.2978 | 8.4816 ± 0.4998 | 74.4066 ± 17.8432 |
| `random` | 32 | 0.1849 ± 0.1099 | +0.1241 ± 0.1099 | -0.4547 ± 0.2059 | 13.6954 ± 0.5009 | 51.0137 ± 6.1219 |
| `random` | 64 | 0.1822 ± 0.1372 | +0.1214 ± 0.1372 | -0.3499 ± 0.3577 | 22.2023 ± 0.6023 | 40.6907 ± 3.6490 |
| `random` | 128 | 0.0718 ± 0.1081 | +0.0110 ± 0.1081 | -0.5511 ± 0.2767 | 37.4509 ± 0.8726 | 24.9455 ± 6.1894 |
| `random` | 256 | 0.0232 ± 0.0000 | -0.0375 ± 0.0000 | -0.6287 ± 0.0000 | 61.2648 ± 0.0000 | 0.0000 ± 0.0000 |

</details>

### 7B–9B · 24 conditions across precisions

These are the same out-of-fold predictions restricted by parameter count.
The tier includes quantized conditions, whereas the specialist analysis
uses only BF16. At K = 256, the dual model has positive partial R² here
despite negative rank correlation.

#### Dual channel

| Strategy | K | ρ | Δρ | Partial R² | Rank | Radius |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `stratified` | 8 | -0.0383 | +0.2518 | -0.0661 | 6.5298 | 65.4502 |
| `stratified` | 16 | -0.0914 | +0.1987 | -0.0597 | 10.1681 | 56.3916 |
| `stratified` | 32 | -0.0857 | +0.2044 | -0.0530 | 15.9097 | 56.2980 |
| `stratified` | 64 | -0.0257 | +0.2644 | -0.0020 | 25.3487 | 56.2980 |
| `stratified` | 128 | 0.0370 | +0.3270 | +0.0230 | 42.7290 | 43.5932 |
| `stratified` | 256 | -0.1349 | +0.1552 | +0.0191 | 71.9641 | 0.0000 |
| `d_optimal` | 8 | 0.1318 | +0.4219 | -0.0184 | 6.4454 | 58.3774 |
| `d_optimal` | 16 | 0.0413 | +0.3314 | -0.0194 | 11.2507 | 36.3010 |
| `d_optimal` | 32 | 0.1523 | +0.4423 | +0.0839 | 20.2936 | 24.5159 |
| `d_optimal` | 64 | 0.2871 | +0.5772 | +0.1035 | 35.5144 | 19.6560 |
| `d_optimal` | 128 | 0.0526 | +0.3427 | +0.0412 | 57.5669 | 14.3044 |
| `d_optimal` | 256 | -0.1349 | +0.1552 | +0.0191 | 71.9641 | 0.0000 |
| `random` | 8 | 0.0051 ± 0.1816 | +0.2952 ± 0.1816 | -0.0982 ± 0.0997 | 5.6237 ± 0.3923 | 86.1340 ± 9.7426 |
| `random` | 16 | -0.0609 ± 0.2056 | +0.2292 ± 0.2056 | -0.0780 ± 0.1004 | 9.4137 ± 0.5972 | 74.4066 ± 17.8432 |
| `random` | 32 | -0.1281 ± 0.1169 | +0.1619 ± 0.1169 | -0.0608 ± 0.0438 | 15.4426 ± 0.6119 | 51.0137 ± 6.1219 |
| `random` | 64 | 0.0515 ± 0.0962 | +0.3416 ± 0.0962 | +0.0100 ± 0.0441 | 25.3903 ± 0.7137 | 40.6907 ± 3.6490 |
| `random` | 128 | 0.0456 ± 0.0481 | +0.3357 ± 0.0481 | +0.0316 ± 0.0155 | 43.4568 ± 1.0328 | 24.9455 ± 6.1894 |
| `random` | 256 | -0.1349 ± 0.0000 | +0.1552 ± 0.0000 | +0.0191 ± 0.0000 | 71.9641 ± 0.0000 | 0.0000 ± 0.0000 |

<details>
<summary>Absolute features only</summary>

| Strategy | K | ρ | Δρ | Partial R² | Rank | Radius |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `stratified` | 8 | -0.2275 | +0.0625 | -0.1284 | 6.5298 | 65.4502 |
| `stratified` | 16 | -0.2184 | +0.0717 | -0.0931 | 10.1681 | 56.3916 |
| `stratified` | 32 | -0.1610 | +0.1291 | -0.0617 | 15.9097 | 56.2980 |
| `stratified` | 64 | 0.0827 | +0.3727 | +0.0063 | 25.3487 | 56.2980 |
| `stratified` | 128 | 0.1357 | +0.4258 | +0.0449 | 42.7290 | 43.5932 |
| `stratified` | 256 | -0.0400 | +0.2500 | +0.0348 | 71.9641 | 0.0000 |
| `d_optimal` | 8 | 0.0827 | +0.3727 | -0.0458 | 6.4454 | 58.3774 |
| `d_optimal` | 16 | -0.0209 | +0.2692 | -0.0186 | 11.2507 | 36.3010 |
| `d_optimal` | 32 | 0.1270 | +0.4171 | +0.0689 | 20.2936 | 24.5159 |
| `d_optimal` | 64 | 0.3837 | +0.6738 | +0.1236 | 35.5144 | 19.6560 |
| `d_optimal` | 128 | 0.2489 | +0.5389 | +0.0687 | 57.5669 | 14.3044 |
| `d_optimal` | 256 | -0.0400 | +0.2500 | +0.0348 | 71.9641 | 0.0000 |
| `random` | 8 | -0.0184 ± 0.1383 | +0.2717 ± 0.1383 | -0.0946 ± 0.0970 | 5.6237 ± 0.3923 | 86.1340 ± 9.7426 |
| `random` | 16 | -0.0967 ± 0.1742 | +0.1934 ± 0.1742 | -0.0824 ± 0.0909 | 9.4137 ± 0.5972 | 74.4066 ± 17.8432 |
| `random` | 32 | -0.1039 ± 0.0943 | +0.1862 ± 0.0943 | -0.0715 ± 0.0618 | 15.4426 ± 0.6119 | 51.0137 ± 6.1219 |
| `random` | 64 | 0.1328 ± 0.0625 | +0.4229 ± 0.0625 | +0.0173 ± 0.0403 | 25.3903 ± 0.7137 | 40.6907 ± 3.6490 |
| `random` | 128 | 0.1690 ± 0.0361 | +0.4590 ± 0.0361 | +0.0561 ± 0.0110 | 43.4568 ± 1.0328 | 24.9455 ± 6.1894 |
| `random` | 256 | -0.0400 ± 0.0000 | +0.2500 ± 0.0000 | +0.0348 ± 0.0000 | 71.9641 ± 0.0000 | 0.0000 ± 0.0000 |

</details>

<details>
<summary>Relational features only</summary>

| Strategy | K | ρ | Δρ | Partial R² | Rank | Radius |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `stratified` | 8 | 0.1832 | +0.4732 | -0.1793 | 6.5298 | 65.4502 |
| `stratified` | 16 | 0.1940 | +0.4841 | -0.2737 | 10.1681 | 56.3916 |
| `stratified` | 32 | 0.3537 | +0.6438 | +0.0636 | 15.9097 | 56.2980 |
| `stratified` | 64 | 0.0296 | +0.3197 | -0.1239 | 25.3487 | 56.2980 |
| `stratified` | 128 | 0.3724 | +0.6625 | +0.1734 | 42.7290 | 43.5932 |
| `stratified` | 256 | 0.2584 | +0.5485 | +0.0128 | 71.9641 | 0.0000 |
| `d_optimal` | 8 | 0.6074 | +0.8974 | +0.4055 | 6.4454 | 58.3774 |
| `d_optimal` | 16 | 0.4664 | +0.7565 | +0.1029 | 11.2507 | 36.3010 |
| `d_optimal` | 32 | 0.2354 | +0.5254 | -0.1277 | 20.2936 | 24.5159 |
| `d_optimal` | 64 | 0.4046 | +0.6947 | +0.2377 | 35.5144 | 19.6560 |
| `d_optimal` | 128 | 0.1671 | +0.4571 | -0.3056 | 57.5669 | 14.3044 |
| `d_optimal` | 256 | 0.2584 | +0.5485 | +0.0128 | 71.9641 | 0.0000 |
| `random` | 8 | 0.0733 ± 0.2380 | +0.3634 ± 0.2380 | -0.2644 ± 0.3558 | 5.6237 ± 0.3923 | 86.1340 ± 9.7426 |
| `random` | 16 | 0.1845 ± 0.3081 | +0.4746 ± 0.3081 | -0.2461 ± 0.4441 | 9.4137 ± 0.5972 | 74.4066 ± 17.8432 |
| `random` | 32 | 0.2455 ± 0.1950 | +0.5355 ± 0.1950 | -0.2467 ± 0.2706 | 15.4426 ± 0.6119 | 51.0137 ± 6.1219 |
| `random` | 64 | 0.2453 ± 0.2220 | +0.5354 ± 0.2220 | -0.0493 ± 0.2567 | 25.3903 ± 0.7137 | 40.6907 ± 3.6490 |
| `random` | 128 | 0.2502 ± 0.2353 | +0.5402 ± 0.2353 | -0.0776 ± 0.2531 | 43.4568 ± 1.0328 | 24.9455 ± 6.1894 |
| `random` | 256 | 0.2584 ± 0.0000 | +0.5485 ± 0.0000 | +0.0128 ± 0.0000 | 71.9641 ± 0.0000 | 0.0000 ± 0.0000 |

</details>

## Reproduction and provenance

Execution revision `cda5ab0ad854a09f1caa8190becfb14ba9f009d4`. The
[execution stamp](pipeline.py#L59-L66) covers the roster, Rosetta metadata,
package source and study Python files. The gate, three shards and all
completed conditions share
`4737f7298ce7183582cdd53a830307804b3b1a981dade0f778c8290a1294ad0f`.

### Modal execution record

Run [the Modal entry point](modal_app.py) from the repository root on
an authorized compute host. Start with `--mode preflight` for CPU checks,
then use the following modes serially with a shared volume and billing
registry. GPU modes require `--confirm-gpu-approved`. The project guard
reserves the worker timeout plus its startup allowance.
Check the configured caps and [current rates](https://modal.com/pricing)
before dispatch. Resume an interrupted shard with the same command.

- `--mode verify-roster` · `ap-p3YFQ4M3wqQWokkOlx2GbQ`
- `--mode micro-gate` · `ap-jtb7M1xgDHrGU8fQFVQC1b`
- `--mode probe-shard --shard vision_embed_audio` · `ap-mMfQDPxlPAkxqpBzmOVx3o`
- `--mode probe-shard --shard llm_a` · `ap-syVLPln17M2CZoYS4gBhN7`
- `--mode probe-shard --shard llm_b` · `ap-k8No6kH80q0S1GBlgh4q4K`
- `--mode analyze-atlas` · `ap-eZuiIR3qHXdu8KTf3cL90L`

### Inputs and outputs

Under `/vol_yoneda/atlas_v1/`, `rosetta_meta.json` records selected rows
and revisions for [CIFAR-100](https://huggingface.co/datasets/uoft-cs/cifar100)
training images, [MINDS-14](https://huggingface.co/datasets/PolyAI/minds14)
en-US banking inquiries and [Speech Commands v0.02](https://huggingface.co/datasets/google/speech_commands)
short words. Verify the Speech Commands archive checksum and exclude its
official test list. Retain CC BY 4.0 attribution for both audio sources
and document resampling and clipping on reuse.

Model extraction uses disposable storage and a 23 GB weight-file limit.
Each `models/<slug>.safetensors` stores pooled representations, tokens and
a normalized kernel. LLM files also contain the larger anchor kernel,
option losses and outcomes. The accompanying JSON binds the revision and
stamp after extraction. Reference activations live in `anchor_activations/`.
Analysis requires at least 120 completed conditions.

[The separate downstream fit](analysis.py#L331-L353) uses all 131 completed
conditions after LOFO scoring. It supplies the viewer embeddings and the
export `trunk/yoneda_trunk_v1.safetensors`. This export never enters LOFO
evaluation. It includes audio and DINOv2, so neither has a zero-exposure
claim. Its recorded SHA-256 is
`ef528020d87e21d6af674d972cc18722109b16aa33c10291f5fc3a8ab92d8de7`.
The binary is separate from the JSON receipts.

### SHA-256 receipts

`metrics.json` contains the primary scores and out-of-fold predictions.
`predictions.json` contains per-seed results and fold diagnostics.
The bundled summary includes the aggregated `curves`, embeddings, PCA
coordinates and diagnostic losses. The final sensitivity file records
offline calculations on the frozen results.

| JSON receipt | SHA-256 |
| --- | --- |
| `roster.json` | `3636b4ea7c472ab5497626b9fe31a6641902799a8af02c67be5c49e796fc3630` |
| `unavailable.json` | `44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a` |
| `rosetta_meta.json` | `c0d0a4ad1b0247b2d97679ec789ae4687d6360b8d5b0d81cc0643f9a2a28693c` |
| `micro_gate.json` | `da62159763073e647435fac7842ff6b14e7a5fcb3e4086387e4cf602fd453794` |
| `vision_embed_audio.json` | `08864d2a87cd5ad30c4ca067b05a8efd772339c977eabeb9f8b052cb508a9634` |
| `llm_a.json` | `08864d2a87cd5ad30c4ca067b05a8efd772339c977eabeb9f8b052cb508a9634` |
| `llm_b.json` | `08864d2a87cd5ad30c4ca067b05a8efd772339c977eabeb9f8b052cb508a9634` |
| `skipped_models.json` | `361b9de527c2bd11a7aa4d547917d11f19277762e7c35624636f1d0212c1b24f` |
| `metrics.json` | `b06bf8039e151eb04f17517cdbec7205b7c6f35ac90b89a0daa83f3922ce1ff9` |
| `predictions.json` | `60404367e93cfcf27630749bd2619ed8397190d81dd99e963f72aa6ec8789ec8` |
| `yoneda_atlas_summary.json` | `fac2b664033eec7fb00c3fa37654e0c91ec076b2f6a74db473717651e1e6a8bf` |
| `p1_sensitivities.json` | `27f29699255726a0eb64cfdfee585a023df7aec27053dcf59f135bff5927e138` |
