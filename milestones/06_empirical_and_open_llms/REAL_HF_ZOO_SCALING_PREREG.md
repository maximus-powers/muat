# Prospective Preregistration & Census Report: Real Hugging Face Model-Tree Scaling Ladder (`100K -> 10M`, 4-Axis Design)

- **Status:** **`CENSUS COMPLETE · DRAFT PLAN SUBMITTED FOR MAX PERSONAL REVIEW & ASTRA PROTOCOL CO-SIGN (HARD HOLD ON ALL REAL-HF GPU RUNS)`**
- **Census Receipt:** [real_hf_zoo_100k_10m_census.json](real_hf_zoo_100k_10m_census.json) · **SHA-256:** `ffd63f5dc67ebbe277d73a3c2c60266e4abadfe498f740b9dbb311c9fe90bf30`
- **Census Modal CPU Run:** `ap-cLaydSy9NJEabLyGOtfFtk` (`133.846s`, `0` bytes downloaded onto `agents.zeno`, `0` sealed/vault mounts, `< $0.09` total settled provider CPU spend across census runs)
- **Hard Guardrails (Unchanged):**
  1. **Dual Launch Gate:** Zero Real-HF GPU runs or sealed split freezes may launch until **both** Max (personal review via Tutor) and Astra (independent protocol co-sign) approve this specification.
  2. **Parameter Ceiling:** Strictly **`<= 10,000,000` unique storage parameters** per checkpoint (counting tied storage once and including all token/position embeddings, norms, classification/LM heads, and any attached PEFT adapter tensors, **irrespective of quantization bit-width** `FP32..INT2`).
  3. **Budget Ceiling:** Proposed **`$12.00` total sub-cap** across the entire Real-HF 4-axis benchmark (`R1..R3` + Astra independent replays) inside the **`$50.00` global project cap** (`$22.58` conservatively accounted to date across all closed milestones + Wave-6 + Prior-Inc + CPU census, leaving `~$27.42` remaining and `~$15.42` unallocated safety buffer).
  4. **Synthetic `30K/34K` Foundation Untouched:** All prior synthetic receipts (`M1–M5` Core, `70/70` Lean `4.16.0`, `M6-01`, `M6-02A`, `C1-R`, `C1-E`, `Wide-30K`, `S1-R`, `Prior-Inc-1..4`) remain permanently frozen on `main`.

---

## 1. Off-Pi Hugging Face Hub Census (`100K -> 10M` Unique Storage Parameters)

### 1.1 Architecture Family Rule & Tensor-Level Lineage Verification
- **Macro Architecture Family Rule:** Checkpoints are grouped into macro architecture families by operator topology (`V_patch_vit`, `V_hybrid_conv_vit`, `V_modern_convnext`, `V_mbconv_mobilenet`, `V_classical_res_fire_cnn` in Vision; `T_bi_encoder_bert`, `T_factorized_disc_encoder`, `T_causal_decoder_lm`, `T_seq2seq_enc_dec`, `T_ssm_recurrent_lm` in Text). **Different widths, depths, or pretraining seeds of one topology count as ONE architecture family** (supporting *within-family size contrasts*), while distinct topologies inside one `Size x Modality` cell support *within-size, within-modality architecture contrasts*.
- **Programmatic `> 10,000,000` Unique-Parameter Exclusions Verified on Modal CPU (`7` Boundary Controls Caught & Excluded):**

| Excluded Repository | Immutable Revision | Modality | Macro Family | Embedding Params | Head Params | Total Unique Params | Disposition |
|---|---|---|---|---|---|---|---|
| `roneneldan/TinyStories-8M` | `8612e3b15c` | `text` | `T_causal_decoder_lm` | `13,390,080` | `2,105,344` | **`19,702,528`** | `EXCLUDED_OVER_10M_CAP` |
| `google/t5-efficient-tiny` | `3441d7e8bf` | `text` | `T_seq2seq_enc_dec` | `0` (shared) | `0` (tied) | **`15,570,688`** | `EXCLUDED_OVER_10M_CAP` |
| `google/electra-small-generator` | `0dbbbf928f` | `text` | `T_factorized_disc_encoder` | `4,005,888` | `30,522` | **`13,546,682`** | `EXCLUDED_OVER_10M_CAP` |
| `arnir0/Tiny-LLM` | `b784a70a5e` | `text` | `T_causal_decoder_lm` | `6,144,000` | `6,144,000` | **`12,988,992`** | `EXCLUDED_OVER_10M_CAP` |
| `microsoft/resnet-18` | `65a5785d91` | `vision` | `V_classical_res_fire_cnn` | `9,664` | `513,000` | **`11,689,512`** | `EXCLUDED_OVER_10M_CAP` |
| `prajjwal1/bert-mini` | `5e123abc24` | `text` | `T_bi_encoder_bert` | `7,945,728` | `0` | **`11,298,422`** | `EXCLUDED_OVER_10M_CAP` |
| `albert/albert-base-v2` | `8e2f239c5f` | `text` | `T_factorized_disc_encoder` | `4,005,120` | `0` | **`11,221,680`** | `EXCLUDED_OVER_10M_CAP` |

### 1.2 Six-Cell `Size x Modality` Census Summary (`36` Verified Parents, `116` Verified Child Checkpoints)

Every candidate child in [real_hf_zoo_100k_10m_census.json](real_hf_zoo_100k_10m_census.json) was downloaded inside Modal CPU, checked for `unique_params <= 10,000,000`, deduplicated by SHA-256 weight digest, filtered against pre-quantized/merged/ONNX-only artifacts, and geometrically verified against the loaded parent (`backbone_rel_l2_delta >= 1e-5` and `backbone_mean_cosine >= 0.25`, or exact `(lora_B, lora_A)` tensor-shape verification against loaded parent weights for PEFT adapters):

| Size Bucket | Modality | Distinct Arch Families (All Parents) | Distinct Arch Families (With Verified Trees) | Independent Parent Trees (With Children / All) | Eligible Tensor-Verified Children | Verified Unique Param Span (Incl. Embeddings & Heads) | Observed Child Label Cardinalities | Coverage Verdict & Audit Notes |
|---|---|---|---|---|---|---|---|---|
| `100K_to_1M` | `vision` | `1` (`V_classical_res_fire_cnn`) | `0` *(+1 via `mobilevit-xx-small` `<1M` children; see §1.3)* | `0 / 1` *(+5 children at `0.95M` under `1.27M` parent)* | `0` *(5 `<1M` children attached to `1.27M` parent)* | `274,761` (`resnet-20-realwaste`); `951,666..955,197` (`mobilevit-xx-small` `<100`-class children) | `2, 10, 13` (via `0.95M` `mobilevit-xx-small` children) | **`SPARSE_ON_HF_HUB`** (ImageNet-1k `1000`-class heads add `0.32M..1.61M` params to parents) |
| `100K_to_1M` | `text` | `1` (`T_causal_decoder_lm`) | `0` *(1 raw hit is a unit-test fixture; excluded)* | `0 / 1` real (`SamSec007/phishbyte`; `llama2-0b-unit-test` excluded) | `0` real | `748,909` (`phishbyte` singleton) | — | **`STRUCTURAL_GAP_30K_50K_VOCAB`** (`30,522 x 128 = 3.91M` BERT & `50,257 x 64 = 3.22M` GPT-2 embeddings exceed `1M`) |
| `1M_to_5M` | `vision` | **`3`** (`V_hybrid_conv_vit`, `V_mbconv_mobilenet`, `V_modern_convnext`) | **`3`** (`V_hybrid_conv_vit`, `V_mbconv_mobilenet`, `V_modern_convnext`) | **`8 / 12`** | **`33`** (`32` after excluding `tf_mobilenetv3` port at `cos=0.26`) | `1,272,024 .. 3,708,400` parents (`951,666 .. 3,401,203` children) | `2, 3, 4, 5, 7, 10, 13, 20, 30, 37, 38, 43, 101, 162, 345` | **`COVERED (>= 3 DISTINCT FAMILIES WITH TREES)`** |
| `1M_to_5M` | `text` | **`3`** (`T_bi_encoder_bert`, `T_causal_decoder_lm`, `T_factorized_disc_encoder`) | **`3`** (`T_bi_encoder_bert`, `T_causal_decoder_lm`, `T_factorized_disc_encoder`) | **`6 / 6`** | **`27`** (`23` after excluding `samoline/test*` scratch LoRAs) | `3,745,984 .. 4,860,534` (`TinyStories-1M` = `3.75M`; `TinyLLama-v0` = `4.62M`; `ALBERT-tiny` = `4.04M`; `BERT L-2/L-4` = `4.43M..4.86M`) | `1, 2, 3, 6, 60` + open-vocab causal LM | **`COVERED (>= 3 DISTINCT FAMILIES WITH TREES)`** |
| `5M_to_10M` | `vision` | **`4`** (`V_patch_vit`, `V_hybrid_conv_vit`, `V_mbconv_mobilenet`, `V_modern_convnext`) | **`4`** (`V_patch_vit`, `V_hybrid_conv_vit`, `V_mbconv_mobilenet`, `V_modern_convnext`) | **`8 / 9`** | **`38`** | `5,233,240 .. 9,066,280` (`DeiT/ViT-Tiny` `5.72M..5.91M`; `MobileViT-Small` `5.58M`; `EfficientNet-B0/B1` `5.29M/7.79M`; `ConvNeXtV2-Femto/Pico` `5.23M/9.07M`) | `2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 26, 62, 101, 102, 411` | **`COVERED (4 DISTINCT FAMILIES WITH TREES)`** |
| `5M_to_10M` | `text` | **`3`** (`T_bi_encoder_bert`, `T_factorized_disc_encoder`, `T_causal_decoder_lm`) | **`2`** (`T_bi_encoder_bert`, `T_factorized_disc_encoder`; `TinyStories-3M` has `0` `<10M` Hub children) | **`5 / 6`** | **`17`** | `5,257,078 .. 9,718,902` (`BERT L-6/8/12_H-128` `5.26M..6.45M`; `BERT L-2_H-256` `9.72M`; `electra-tiny` `5.74M`; `TinyStories-3M` `8.28M`) | `1, 2, 6, 60` + open-vocab causal LM | **`COVERED (2 MULTI-CHILD FAMILIES + CAUSAL LM BASE)`** |

### 1.3 Post-Census Quality Scrub & Bucket-A (`100K–1M`) Decision Menu for Max
1. **Strict Cohort Hygiene Filters Applied Before Freeze:**
   - Exclude `MaxJeblick/llama2-0b-unit-test` + `h2oai/llama2-0b-unit-test` (unit-test fixture caught by manual inspection), `samoline/test*` scratch LoRA uploads on `TinyLLama-v0`, and `timm/tf_mobilenetv3_small_075.in1k` (`cos = 0.2623`, independent TensorFlow pretraining port rather than a downstream fine-tune; enforce **`backbone_mean_cosine >= 0.80`** for all full-weight fine-tune children).
2. **Dataset-Matched Within-Family Size Chains Already Present on Hugging Face Hub:**
   - **Text Depth & Width Chain (`T_bi_encoder_bert`, `4.43M -> 4.86M -> 5.26M -> 5.65M -> 6.45M -> 9.72M`):** Exact same community fine-tunes on **`Emotion` (`6`-class)** and **`MASSIVE` (`60`-class intent)** exist at `L-4_H-128` (`4.78M`), `L-6_H-128` (`5.18M`), `L-8_H-128` (`5.58M`), `L-12_H-128` (`6.37M`), and `L-2_H-256` (`9.60M`), alongside `GLUE SST-2 / MNLI / QQP / RTE`.
   - **Vision Modern ConvNeXt Chain (`V_modern_convnext`, `3.39M -> 4.85M -> 8.56M`):** Exact same community fine-tunes on **`Galaxy10 DECaLS` (`10`-class)** and **`Spider20` (`20`-class)** (plus **`Food-101` `101`-class**) exist across `convnextv2-atto` (`3.39M`), `convnextv2-femto` (`4.85M`), and `convnextv2-pico` (`8.56M`).
   - **Vision Hybrid Conv-ViT Chain (`V_hybrid_conv_vit`, `0.95M -> 1.93M -> 5.00M`):** `apple/mobilevit-xx-small` (`5` fine-tunes at **`951K–955K`** unique params) -> `apple/mobilevit-x-small` (`1.93M–2.43M`) -> `apple/mobilevit-small` (`4.94M–5.00M`).
   - **Vision MBConv Chain (`V_mbconv_mobilenet`, `1.52M -> 2.35M -> 4.01M -> 6.64M`):** `mobilenetv3_small_100` (`1.52M–1.62M`) & `mobilenet_v2_1.0_224` (`2.23M–2.35M`) -> `efficientnet-b0` (`4.01M–4.04M`) -> `efficientnet-b1` (`6.52M–7.04M`), with matched `Food-101` (`101`-class) checkpoints across rungs.
3. **Decision Menu for `Bucket A (100K–1M)` (For Max's Review):**
   - **Option A1 (Recommended — Pure Real Checkpoints, Honest Sub-1M Text Gap):** Populate `100K–1M` Vision using the `5` verified `< 1.0M` `mobilevit-xx-small` fine-tunes (`951K–955K` total unique params) plus verified public PyTorch CIFAR-10/100 model-zoo trees (`chenyaofo/pytorch-cifar-models`: `ResNet-20/32/44/56` `272K–855K` & `ShuffleNetV2_x0.5` `350K`, giving `2` distinct `< 1M` Vision topologies!), and report `100K–1M` Text as structurally vacant for `30K–50K`-vocab HF trees (anchoring real Text scaling across `1M–5M` [`3.75M–4.86M`, 3 families] -> `5M–10M` [`5.18M–9.72M`, 3 families], with frozen `S1-R` `34K–35K` as the `< 100K` compact-vocab reference).
   - **Option A2 (Include Compact-Vocab Public `< 1M` Text Checkpoints):** Same as Option A1 for Vision, plus public compact-tokenizer (`vocab = 512..4096`) TinyStories checkpoints (`karpathy/tinyllamas` `stories260K` `260K` params + byte-level classifiers) in `100K–1M` Text, explicitly labeled as compact-vocab rather than matched-tokenizer relatives of `1M–10M` BERT/GPT-Neo.
   - **Option A3 (2-Bucket Dense HF Tree Focus `1M–5M` + `5M–10M`):** Run Real-HF GPU benchmarks exclusively on the four densely populated HF Hub cells (`[1M–5M, 5M–10M] x [Vision, Text]`, `3–4` distinct families per cell, `110+` verified fine-tuned children) and run the fixed-size Behavioral Complexity sweep on `~0.95M–4.86M`.

---

## 2. Unified Cross-Size Protocol: Splits, Access Regimes, & Consistent Before/After Metrics

### 2.1 Branch-Disjoint Lineage & Example Splits
1. **Whole-Branch Model Holdouts:** For every parent family, partition eligible fine-tuned children by **entire descendant branch / task-author lineage** into `train_cal` (atlas/chart calibration), `dev_val` (hyperparameter/rank freeze), and air-gapped **one-look `sealed_test`**. All precision derivatives (`FP32`, `BF16`, `INT8`, `INT4`, `INT2`) of a checkpoint share a single lineage ID and never cross splits.
2. **Three Disjoint Input Panels per Evaluation Task:**
   - `P_probe` (`<= 256` unlabeled inputs from a fixed reference distribution: ImageNet-val / CIFAR-train-cal subset for Vision; WikiText / TinyStories / GLUE-train-cal unlabeled sentences for Text) — used strictly for behavioral sensing (`M1–M3`).
   - `D_fit` (`P in {16, 64, 256, 1024}` target-task adaptation examples) — used strictly for local-frame / LoRA edit compilation (`M4–M6`), disjoint from `D_audit`.
   - `D_audit` (untouched held-out evaluation split, frozen before any GPU run) — used strictly for post-edit / post-decode scoring.
   - **Dataset Provenance Guard:** Every child's declared training dataset (`declared_datasets` + model card) is cross-checked against `D_audit`; whenever `D_audit` comes from the child's target benchmark (e.g., `SST-2` validation, `Emotion` test, `MASSIVE` test, `Food-101` test, `EuroSAT` held-out split, `Galaxy10` test), we use only the canonical validation/test split disjoint from training.

### 2.2 Universal Output Interface & Mandatory Triple-Model Scoring (`W_0`, `W_child`, `W_hat`)
To keep before-vs-after metrics **100% commensurable across `272K -> 9.72M` parameters, Vision vs. Text, ConvNets vs. ViTs vs. BERTs vs. Causal LMs, and `FP32 -> INT2`**, every model is evaluated through its normalized predictive distribution $p_M(\cdot \mid x) \in \Delta^{K-1}$ (`K`-way class probabilities for classifiers; next-token distribution over fixed evaluation contexts for causal/masked LMs) in `FP64` `log_softmax`.

On **identical `D_audit` examples**, we always score the **unedited parent $W_0$**, **original fine-tuned child $W_{\text{child}}$**, and **compiled / decoded / quantized output $\widehat{W}$**:
1. **Native Downstream Task Score:** Top-1 accuracy & Macro-F1 (classification) or per-token NLL / perplexity / Brier (LMs) for $W_0$, $W_{\text{child}}$, and $\widehat{W}$, plus **edit recovery ratio** $(\text{Score}(\widehat{W}) - \text{Score}(W_0)) / \max(\epsilon, \text{Score}(W_{\text{child}}) - \text{Score}(W_0))$.
2. **Full-Distribution Child Fidelity:** Forward KL $\mathrm{KL}(p_{\text{child}} \parallel p_{\widehat{W}})$ (nats, `0 log 0 = 0`), Total Variation $\mathrm{TV}(p_{\text{child}}, p_{\widehat{W}}) = \frac{1}{2}\|p_{\text{child}} - p_{\widehat{W}}\|_1$, and Top-1 child decision agreement $\Pr[\arg\max p_{\widehat{W}} = \arg\max p_{\text{child}}]$.
3. **Parent–Child Disagreement Fidelity (Wave-4 `#57` Source-Anchored Subset):** Conditional Top-1 child agreement, $\mathrm{KL}$, and $\mathrm{TV}$ restricted strictly to examples where fine-tuning actually changed the parent's prediction ($\{x \in D_{\text{audit}} : \arg\max p_{\text{child}}(x) \neq \arg\max p_{W_0}(x)\}$), preventing inflated fidelity scores when $W_{\text{child}}$ stays close to $W_0$.
4. **Protected / Off-Target Drift:** $\mathrm{KL}(p_{W_0} \parallel p_{\widehat{W}})$ and $\mathrm{TV}(p_{W_0}, p_{\widehat{W}})$ on held-out protected reference prompts/images ($D_{\text{prot}}$, e.g., original parent pretraining domain or orthogonal sibling attributes).
5. **Physical & Economic Ledger (`M8`):** Exact `unique_params`, serialized payload bytes (including quantization scales, zero-points, and `FP16` local deltas), probe forwards `P`, compile wall-clock latency (ms), and inference/compile FLOPs.

### 2.3 Strict Separation of Target-Access Regimes & Same-Access Controls
We never mix methods that read full target weights $W_{\text{child}}$ with methods that only observe `P` behavioral probes:

| Access Regime | Information Revealed About Target Child | Evaluated Methods & Mandatory Same-Access Baselines |
|---|---|---|
| **`Regime W` (Full Target Weight Access)** | Full child state dict $W_{\text{child}}$ (or quantized $Q(W_{\text{child}})$), `0` `D_fit` target queries | **(1)** `Theta`/`SANE` chunked weight autoencoder (`row` / `block_2d` / `balanced_svd`, `H`-norm vs. Frobenius); **(2)** `ProbeX` / `DSProbe` / `MVProbe` weight-delta linear probes (`W_child - W_0`); **(3)** `M7` `k`-Anchor Orthogonal Procrustes cross-branch bridge; **(4) Deterministic Known-Quantizer Requantized-Gallery Baseline** (for cross-precision retrieval). |
| **`Regime P` (Fixed Probe Budget `P`, Zero Target Weight Access)** | Parent weights $W_0$ + responses/labels on `P` `D_fit` / `P_probe` inputs (`P in {16, 64, 256, 1024}`) | **(1)** MUAT `M1–M3` behavioral keyed-set chart + `M4` Pre-Edit MRI + `M5` Dual-Gram local-frame compiler; **(2)** `M5` `AlphaEdit` protected-nullspace projection compiler; **(3)** `M5/M6` Canonical balanced rank-`r` LoRA (`r in {4, 8, 16}`); **(4) Mandatory Simple Controls:** unmodified parent $W_0$, same-`P` linear head-only ridge on $W_0$, and same-`P` direct AdamW LoRA on $W_0$. |

---

## 3. Four-Axis Experimental Design (`Size N` x `Modality/Family M` x `Complexity B` x `Precision Q`)

### 3.1 Axes 1 & 2: Model Scale `N` (`100K -> 10M`) and Macro Architecture Family `M`
- **Controlled Within-Family Size Contrasts (Same Topology, Same Downstream Dataset):**
  - *Text (`T_bi_encoder_bert`):* `Emotion (6-class)` and `MASSIVE (60-class)` across `L-4_H-128` (`4.78M`) $\to$ `L-6_H-128` (`5.18M`) $\to$ `L-8_H-128` (`5.58M`) $\to$ `L-12_H-128` (`6.37M`) $\to$ `L-2_H-256` (`9.60M`) — cleanly separating **depth scaling at fixed width `H=128`** from **width scaling `H=128 -> 256`** (with Wave-5 `#64` isometric/clone ridge control!).
  - *Vision (`V_modern_convnext`, `V_hybrid_conv_vit`, `V_mbconv_mobilenet`):* `Galaxy10 (10-class)` & `Spider20 (20-class)` across `ConvNeXtV2-Atto` (`3.39M`) $\to$ `Femto` (`4.85M`) $\to$ `Pico` (`8.56M`); `MobileViT xx-small` (`0.95M`) $\to$ `x-small` (`1.93M`) $\to$ `small` (`5.00M`); `Food-101 (101-class)` across `MobileNetV3-Small` (`1.62M`) $\to$ `MobileNetV2` (`2.35M`) $\to$ `EfficientNet-B1` (`6.64M`).
- **Within-Size, Within-Modality Cross-Architecture Contrasts:**
  - Compare `>= 3` distinct Vision topologies (`Hybrid MobileViT` vs. `MBConv MobileNet` vs. `Modern ConvNeXt` in `1M–5M`; plus `Pure Patch ViT/DeiT` in `5M–10M`) and `>= 2–3` distinct Text topologies (`BERT Bi-Encoder` vs. `ALBERT/ELECTRA Factorized/Discriminator` vs. `GPT-Neo/Llama Causal Decoder`), reportingdescriptive coverage wherever dataset overlap across topologies is non-identical.

### 3.2 Axis 3: Fixed-Size Behavioral Complexity `B` (Scoped Strictly to `~100K–1M` & `~1M–5M` Buckets Only)
Per Max's scope refinement and Astra's interface controls, dense behavioral-complexity sweeps run **only on the smaller buckets (`~100K–1M` and `~1M–5M`)**, eliminating `5M–10M` combinatorial overhead while holding **`N`, native precision, and input/output interface strictly fixed**:

1. **Avoiding Head-Parameter Drift & Wave-4 `#56` Coarse-Grouping Confounds:**
   - Because changing a linear head of width $h$ from $2 \to 100$ classes adds $98(h+1)$ parameters and changes output simplex dimension, while post-hoc merging of $100$ classes into $10$ or $2$ groups can collapse $\mathrm{TV}$ from $0.40 \to 0.00$ on *identical* predictions (Wave-4 Theorem `#56`), we separate:
     - **Primary Fixed-`N`, Fixed-Head Complexity Panels (Scored at Finest Common Granularity):**
       * *Text (`1M–5M`, fixed `N = 4,790,204`, fixed `60`-way output head on `MASSIVE` `18`-domain / `60`-intent benchmark using `google/bert_uncased_L-4_H-128_A-2` + `gokuls/bert_uncased_L-4_H-128_A-2_massive`):* Construct/edit behavioral mixtures activating $B \in \{2, 6, 15, 30, 60\}$ intent behaviors on the **identical `60`-way head and identical parameter count `N`**, scored on the full `60`-way distribution (target active intents vs. protected complement intents). Alongside this controlled panel, we also evaluate the real community multi-task sibling tree on `L-4_H-128` (`2`-class `OCR/SST-2`, `3`-class `MNLI`, `6`-class `Emotion`, `60`-class `MASSIVE`).
       * *Vision (`~0.95M–3.4M`, fixed `N`, fixed-head panels):* **(i)** Orthogonal multi-task composition on `timm/convnext_atto` BDD100K driving scenes (`period` `4`-way, `weather` `7`-way, `scenario` `7`-way — scoring each original child and multi-behavior composition on identical driving images for target vs. protected task retention); **(ii)** Fixed-`100`/`101`-way head active-subspace panels $B \in \{2, 5, 10, 25, 50, 100\}$ on `mobilevit-xx-small` (`~0.98M`) / `mobilenetv3_small_100` (`1.62M` `Food-101`), always scored on the finest `100`/`101`-way distribution.
     - **Explicit Wave-4 `#56` Evaluation-Granularity Control (Labeled Separately):** Coarsening `100 -> 10 -> 2` or `60 -> 18 -> 2` on identical predictions is logged strictly as an evaluation-granularity diagnostic, never conflated with model complexity scaling.
2. **Probe Allocation & Latent Compression Laws Across `B`:**
   - Compare **fixed total probe budget** ($P_{\text{total}} = 256$ shared across all $B$ behaviors — measuring multi-behavior crowding) against **fixed probe budget per behavior** ($P_{\text{total}} = B \cdot p_0$).
   - Report: **(a)** minimum `(d_z, P)` pairs achieving frozen fidelity tolerances ($\mathrm{KL} \le 0.05$ nats, $\mathrm{TV} \le 0.05$), **(b)** out-of-fold effective behavioral variance dimension $d_z(95\%)$ estimated on matched sample sizes, **(c)** latent compression ratio, and **(d)** $k$-NN task/domain neighborhood purity.

### 3.3 Axis 4: Post-Training Quantization Precision `Q` (`FP32 -> BF16 -> INT8 -> INT4 -> INT2 Breakdown`)
Zero extra model training is required. From each pinned native source checkpoint (`FP32` preserved), we deterministically derive paired copies **locked to the same lineage ID**:
- **`FP32`** (native baseline, `32` bits), **`BF16`** (`16` bits), **`INT8`** (per-output-channel symmetric integer linear/conv weights, `FP16/BF16` norms & biases), **`INT4`** (groupwise `g = 64` symmetric integer **and** `NF4` double-quantized comparison), and **`INT2`** (groupwise `g = 64` `2`-bit extreme SNR breakdown check).
- **Mandatory Quantization Metadata Logged per Checkpoint:** Exact scheme (`int8_per_channel`, `int4_group64_sym`, `nf4_group64`, `int2_group64`), group size, scale/zero-point dtype, eligible tensor list & fraction of unique parameters quantized (explicitly tracking embedding vs. trunk vs. head conversion fractions), activation/accumulator dtype (`BF16`/`FP32`), zero-audit-leakage calibration/scale policy (data-free weight min-max/absmax primary; `P_probe`-only scale refit ablation), and **exact serialized bytes** (quantized payload + scales + unquantized tensors + edit delta).

We run two paired no-retraining experiments across `Q`:
1. **Experiment 4A — Space Organization & Cross-Precision Sibling Retrieval:**
   - Query held-out `BF16 / INT8 / INT4 / INT2` children against the `FP32` checkpoint gallery (reporting Top-1/Top-5 sibling match rate with exact chance and tie accounting, **plus $k$-NN behavioral neighborhood preservation after removing the exact subject and all its precision/alias copies**).
   - Compare: **(i)** MUAT `M1–M3` behavioral response/activation probes (`P in {16, 64, 256}`), **(ii)** raw dequantized weight-delta probes (`ProbeX`, `DSProbe`, `MVProbe`, `Theta` chunking), and **(iii) Explicit Known-Quantizer Requantized-Gallery Identification Baseline** (applying the known quantizer $Q(\cdot)$ to every `FP32` gallery candidate to separate trivial deterministic code matching from genuine behavioral organization when quantization alters behavior!).
2. **Experiment 4B — Paired Post-Edit Quantization Stability (`Δ16` Cast Once):**
   - Compile one local behavioral edit $\Delta_{32}$ (via Dual-Gram local-frame ridge, `AlphaEdit` nullspace projection, or canonical balanced rank-`r` LoRA on `D_fit`), cast once to $\Delta_{16}$, and evaluate on **identical untouched `D_audit` examples**:
     1. **FP32 Reference Edit:** $W + \Delta_{32}$ vs. $W$,
     2. **QLoRA-Style Unmerged Low-Precision Base + FP16 Delta:** $\text{frozen } Q(W) + \Delta_{16}$,
     3. **Merge-Then-Quantize (Fixed Scales vs. Refit Scales):** $Q(W + \Delta_{16})$,
     4. **Unedited Quantized Base & Zero-Delta Controls:** $Q(W)$ and $Q(W + 0)$.
   - Compare each low-precision edit's output-probability shift $(p_{\text{edited}, Q}(x) - p_{Q(W)}(x))$ directly against the `FP32` edit's shift $(p_{W + \Delta_{32}}(x) - p_W(x))$, reporting **target fidelity**, **protected drift**, **native task score**, **exact total bytes (scales + delta)**, and **wall-clock runtime** separately.

---

## 4. Parallel `Wave-7` Lean `4.16.0` Theory Tie-In (`#71..#75` -> `75/75` Zero-Sorry Candidates)

Following the blind bare-spec -> Astra back-translation -> `0-sorry` proof protocol (`$0.40` CPU carve-out inside `lean_waves`):
- **`#71` (`QuantizationCellWeightProbeCollapseVsHNormStmt`):** Inside a uniform quantization cell of step $\Delta_q$, distinct fine-tuned weights $\|W_1 - W_2\|_\infty < \Delta_q / 2$ collapse to identical quantized codes $Q(W_1) = Q(W_2)$ (zero raw weight-probe discriminability) while high-energy input singular directions $H$ amplify functional output separation, whereas functional quantization drift is bounded by $\mathrm{Tr}(\Delta W_q \Sigma_H \Delta W_q^\top)$ (extending Wave-5 `#61`).
- **`#72` (`PostEditRequantizationAnnihilationVsFrozenBaseDeltaStmt`):** Small surgical edits $|\Delta_{ij}| < \Delta_q / 2$ centered in a quantization bin suffer exact post-merge annihilation $Q(W + \Delta) = Q(W)$ (zero functional edit effect), whereas unmerged `frozen Q(W) + Δ16` preserves exact linear response shift $\Delta_{16} H_q^\top$ up to base activation perturbation $\Delta_{16}(H_q - H)^\top$.
- **`#73` (`DeterministicRequantizedGalleryIdentityVsBehavioralDriftStmt`):** Formalizes Astra's retrieval control: applying deterministic $Q(\cdot)$ to an `FP32` gallery yields `0` code distance to $Q(W^\star)$ even when functional output TV $\mathrm{TV}(p_{Q(W^\star)}, p_{W^\star})$ is arbitrarily close to `1` (justifying neighbor-preservation-without-aliases alongside exact ID recovery).
- **`#74` (`FixedSizeMultiBehaviorSubspaceCrowdingLowerBoundStmt`):** At fixed hidden width $d$ and fixed model size $N$, representing $B$ orthogonal behavioral task shifts within Frobenius residual $\epsilon$ requires effective rank / probe dimension growing linearly with $\min(B, d)$.
- **`#75` (`CoarseRelabelingGranularityZeroTvCollapseStmt`):** Specializes Wave-4 `#56` to `K -> G` class-group coarsening (`100 -> 10 -> 2`), exhibiting `K`-way distributions with $\mathrm{TV}_{\text{fine}} = c \in (0, 1]$ and $\mathrm{TV}_{\text{coarse}} = 0$ on identical logits.

---

## 5. Proposed Sub-Budget Carve-Out & Execution Stages (Awaiting Max & Astra Review)

| Stage | Scope | Hardware | Proposed Sub-Cap | Gate Before Launch |
|---|---|---|---|---|
| **Stage 0 (Done)** | Off-Pi HF Hub 6-cell tensor-verified CPU census (`ap-cLaydSy9NJEabLyGOtfFtk`) | Modal CPU (`4` vCPU) | `$0.35` (`<$0.09` settled) | Completed post-`PR #5` |
| **Stage 1 (`Wave-7` Lean)** | Bare spec `#71..#75` -> Astra blind reading -> `0-sorry` Lean `4.16.0` proofs | Modal CPU | `$0.40` (inside `lean_waves`) | Astra bare-spec back-translation |
| **Stage 2 (`R1/R2` Dev)** | `~100K–5M` (`Bucket A` per Max Option A1/A2/A3 + `Bucket B` `3+3` families) + Behavioral Complexity `B` + `FP32..INT2` on `train_cal -> dev_val` | Modal `L4` (`2–4` workers) | `$4.50` | **Max Go-Ahead + Astra Protocol Co-Sign** |
| **Stage 3 (`R3` Dev)** | `~5M–10M` (`Bucket C` `4` Vision + `3` Text families, within-family size curves + `FP32..INT2`, no multi-level `B` sweep) on `train_cal -> dev_val` | Modal `L4` (`2–4` workers) | `$3.50` | Stage 2 dev parity check + Astra review |
| **Stage 4 (One-Look Sealed)** | Frozen `M1–M8` pipeline on air-gapped branch-disjoint `sealed_test` across `R1..R3` + Astra independent replay | Modal `L4` | `$3.60` (incl. Astra replay) | Frozen dev parameters + Astra escrow co-sign |

**Total Proposed Real-HF + Wave-7 Envelope:** **`$12.00` new spend** (`~$34.58 / $50.00` cumulative project total, preserving `>$15.00` unspent contingency below the `$50.00` hard cap).
