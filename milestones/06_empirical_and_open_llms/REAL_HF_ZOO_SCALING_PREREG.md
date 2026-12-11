# Prospective Preregistration & Eligibility Specification (`v1.2`): Real Hugging Face Model-Tree Scaling Ladder (`1M -> 10M` `Option A3`, 4-Axis Design)

- **Version & Status:** **`v1.2` (`Option A3` Confirmed by Max & Astra — `< 1M` Bucket Skipped for GPU Runs · All 5 Portable Pre-Score Fixes Incorporated · `0` Real-HF GPU Runs Dispatched Yet)**
- **Immutable Base Census (`v1.0`, Untouched):** [real_hf_zoo_100k_10m_census.json](real_hf_zoo_100k_10m_census.json) · **SHA-256:** `ffd63f5dc67ebbe277d73a3c2c60266e4abadfe498f740b9dbb311c9fe90bf30` (`ap-cLaydSy9NJEabLyGOtfFtk`)
- **CPU Eligibility Sidecar (`v1.1`, Untouched):** [real_hf_zoo_100k_10m_eligibility_sidecar_v1_1.json](real_hf_zoo_100k_10m_eligibility_sidecar_v1_1.json) · **SHA-256:** `f5399064c75aa4204f875bc72112b759dfd6e9456db25b793ba08e8b20fb166f` (`ap-xuypmSWCbIVVfFsaJ3XFDi`)
- **Active `Option A3` Bounded Pilot Manifest (`v1.2`):** [real_hf_zoo_pilot_manifest_v1_2.json](real_hf_zoo_pilot_manifest_v1_2.json) · **SHA-256:** `c7bb824e2e4e4e14e6c15505c51cac7230c9000c657f6c0e7cdf07ed174427a2` *(superseded `Option A1` manifest [real_hf_zoo_pilot_manifest_v1_1.json](real_hf_zoo_pilot_manifest_v1_1.json) `313197b9...` preserved untouched)*
- **Parallel `Wave-7` Bare Lean `4.16.0` Spec (`#71..#75` — `WAVE-7 BARE SPEC APPROVED FOR PROOF AUTHORING` by Astra):** `origin/feat/lean-wave7-extensions` @ `131a180b559fcc7cf473f30e1dc16b638157b8c0` (`1` commit ahead of census `592bf153`, `2` ahead of `main` `cfe1f0bd`; `FrameworkWave7Spec.lean` SHA-256 `86a2824f0f9cd114be6dc3a05c4ee3c96b89cd2ffa8f00220c8334729c7ddc06`; proved inventory stays `70/70` until the `5` Wave-7 proofs pass kernel/axiom replay)
- **Hard Guardrails & Census Billing Disclosure:**
  1. **Max Final Bucket Decision (`Option A3` — Skip `< 1M` Completely for GPU Runs):** Per Max's `2026-12-11T02:11:11Z` directive (`Tutor` message `1756`: `"actually just skip this size bucket for now"`), `< 1M` (`100K–1M`) is **skipped completely for GPU benchmarking** (`sub_1m_bucket_gpu_runs_skipped = true`, `stories260k_in_primary_ladder = false`, `external_non_hf_cifar_models_in_primary_ladder = false`), focusing 100% of Real-HF GPU compute inside the **`$12.00` carve-out (`<= $50.00` global cap)** on the **4 rich Hugging Face Hub cells (`[1M–5M, 5M–10M] x [Vision, Text]`)**.
  2. **Astra Pre-GPU Release Gate & `<= 10,000,000` Unique-Parameter Ceiling:** Zero Real-HF GPU jobs launch before Astra's release of `v1.2`. Every parent, child, attached PEFT adapter, and post-edit checkpoint must satisfy **`unique_params_by_data_ptr <= 10,000,000`** irrespective of quantization bit-width (`FP32..INT2`).
  3. **Exact Census Billing Reconciliation:** Prior `v1.0` census discovery runs settled at **`$0.13534676`** (`5`-run subtotal) / **`$0.13756201`** (`6`-run total) and **`$0.25189625`** conservative effective charge (exceeding the `< $0.10` discovery target). Including `v1.1` CPU sidecar & regression verification (`ap-xuypmSWCbIVVfFsaJ3XFDi`, `ap-867Qq8St0i9UszWWQeNNRp`), `real_zoo_census` stands at **`$0.305156 / $0.45`** and all-time project effective spend stands at **`$22.842305 / $50.00`**.

---

## 1. Unit Accounting, Module-Level Tied-Storage Audit, & Fail-Closed Pre-Query Subject Validator

### 1.1 Module-Level `data_ptr()` Parameter Audit & Dual `Root-N` vs. `Actual-Child-N` Binning (`116 -> 111 -> 110`)
- **Module-Level Storage Verification (`ap-xuypmSWCbIVVfFsaJ3XFDi`):**
  - `google/t5-efficient-tiny` (`3441d7e8bf`): `8,224,768` unique shared embeddings (`shared.weight`, `encoder.embed_tokens.weight`, `decoder.embed_tokens.weight`, `lm_head.weight` share `data_ptr()`) + `7,345,920` trunk = **`15,570,688 > 10M`** (excluded).
  - `roneneldan/TinyStories-1M` (`77f1b168e2`) / `TinyStories-3M` (`cfaf26ec85`): `wte == lm_head` tied (`0` untied head params; `mlp.c_fc` classified in trunk `398,464` / `1,583,360` under `STRICT_HEAD_KEY_RE`; `8` `torch.bool` causal bias buffers excluded; total **`3,745,984`** / **`8,278,400`**).
  - `prajjwal1/bert-tiny` (`6f75de8b60`) vs. `google/bert_uncased_L-2_H-128_A-2` (`30b0a37cca`): **`0.0` max FP32 diff across `46/46` shared parameter tensors** (`4,433,468` unique params by `data_ptr()`), conservatively grouped into one root lineage `L_root_google_bert_L2_H128`.
  - `Saeid/mobilevit-x-small-finetuned-lora-food101` (`59a9eac80d`): verified `18` `query`/`value` LoRA layers (`r = 16`, `min_scaled_ba_frob_norm = 1.356964`, `merge_and_unload_max_logit_diff = 9.54e-6`, `post_merge_unique_params = 1,971,733 <= 10M`).
- **Dual Binning Summary (`116` Raw $\to$ `111` Literal Scrub [`57` Missing Datasets] $\to$ `110` Clean [`56` Missing Datasets, `19` Bucket Shifts]):**

| Size Bucket | Modality | Raw `116` (Root `N` / Child `N`) | Literal `111` (Child `N`) | Clean `110` (Root `N` / Actual Child `N`) | Active `v1.2` (`Option A3`) GPU Benchmark Disposition |
|---|---|---:|---:|---:|---|
| `100K_to_1M` | `vision` | `0 / 5` | `5` | `0 / 5` | **`SKIPPED_PER_MAX_OPTION_A3`** (`0` GPU spend; documented in frozen CPU sidecar) |
| `100K_to_1M` | `text` | `1 / 1` | `0` | `0 / 0` | **`SKIPPED_PER_MAX_OPTION_A3_AND_EMPTY_IN_BOUNDED_SEARCH`** |
| `1M_to_5M` | `vision` | `33 / 42` | `41` | **`32 / 41`** | **`ACTIVE_PRIMARY_CELL`** (`3` topologies: `V_hybrid_conv_vit`, `V_mbconv_mobilenet`, `V_modern_convnext`; hosts `P1`, `P2`, `P3`) |
| `1M_to_5M` | `text` | `27 / 27` | `24` | **`23 / 23`** | **`ACTIVE_PRIMARY_CELL`** (`3` topologies: `T_bi_encoder_bert`, `T_factorized_disc_encoder`, `T_causal_decoder_lm`; hosts `P1`, secondary `P2` `MASSIVE`, `P3`) |
| `5M_to_10M` | `vision` | `38 / 24` | `24` | **`38 / 24`** | **`ACTIVE_PRIMARY_CELL`** (`4` topologies: `V_patch_vit`, `V_hybrid_conv_vit`, `V_mbconv_mobilenet`, `V_modern_convnext`; hosts `P1`, `P3`) |
| `5M_to_10M` | `text` | `17 / 17` | `17` | **`17 / 17`** | **`ACTIVE_PRIMARY_CELL`** (`T_bi_encoder_bert` + `1`-child `bsu-slim/electra-tiny` held-out topology case study; hosts `P1`, `P3`) |

### 1.2 Fail-Closed Pre-Query Subject Validator (`strict=True`, Zero Silent Key Drops)
Whereas the `v1.1` discovery sidecar used a `strict=False` `.bin` fallback on legacy pretraining checkpoints, **every scored pilot parent and child checkpoint must pass a deterministic fail-closed validator before any target query is executed**:
1. **`strict=True` Full-Module Load Coverage:** Zero missing or unexpected floating-point parameter keys (explicitly verifying complete parameter key sets, tensor shapes, and native task heads rather than intersecting key sets).
2. **Label-Map & Sanity Verification:** Exact `id2label` bijection against dataset ground-truth labels, plus verifying unedited $W_{\text{child}}$ exceeds chance accuracy on `D_fit_stop` before scoring.
3. **PEFT Save/Reload Parity:** Every merged PEFT checkpoint (`Saeid/mobilevit-x-small-finetuned-lora-food101`) is serialized to disk, reloaded into a fresh module with `strict=True`, and verified for `max_abs_logit_diff <= 1e-5` and `unique_params_by_data_ptr <= 10,000,000`.
4. **Frozen Bank Digests Before Queries:** SHA-256 digests of `P_probe`, `D_fit_train`, `D_fit_stop`, `D_prot`, `D_qual` (`P2`), and `D_audit` index lists are verified and written before any target forward pass.

---

## 2. Author-Disjoint Lineage Splits, Concrete Split-Safe Bank Sizes, & Query Accounting

### 2.1 Separating Independent Author-Lineage Inference From Same-Author Cross-Size Descriptive Series
To prevent pseudoreplication from splitting one author's multi-size sweep across partitions:
1. **Same-Author Cross-Size Descriptive Series (Never Bootstrapped as Independent Lineages):**
   - `gokuls` fixed-`H=128` BERT depth series (`L-4` `4,783,238` [`1M_to_5M`] $\to$ `L-6` `5,179,782`, `L-8` `5,576,326`, `L-12` `6,369,414` [`5M_to_10M`], plus separate `L-2_H-256` `9,592,582` joint depth+width contrast) on `dair-ai/emotion` & `AmazonScience/massive`.
   - `matthieulel` ConvNeXtV2 size series (`atto` `3,390,610`, `femto` `4,852,090` [`1M_to_5M`] $\to$ `pico` `8,558,410` [`5M_to_10M`]) on `matthieulel/galaxy10_decals`.
2. **Explicit Author-Disjoint `train_cal` (`7` Authors) vs. Unseen `dev_val` (`9` Disjoint Authors) Statistical Cohort (Used for `P3` Zero-Shot Transfer, Retrieval Galleries, & Stage-3 Promotion Bootstrap; `0` Author Overlap Verified):**
   - **`train_cal` (`7` distinct authors, all `1M_to_5M`):** `evalstate/food101-mobilenet-demo` (`1,621,381`), `rajkr/mobilenet-v2-food101` (`2,353,253`), `FraunhoferIOSB/convnextv2-atto-1k-224-finetuned-gtsrb` (`3,401,203`), `neghani/plantvillage-mobilenetv2` (`2,272,550`), `lindeberg/tiny-bert-sst2-distilled` (`4,386,178`), `marklkelly/bert-tiny-injection-detector` (`4,386,178`), `SystemAdmin123/TinyLLama-v0` (`4,621,376`).
   - **`dev_val` (`9` completely unseen authors across `1M_to_5M` & `5M_to_10M`):**
     * *`1M_to_5M`:* `Saeid/mobilevit-x-small-finetuned-lora-food101` (`1,971,733`), `lakshyaM/convnextv2_femto_food101` (`4,887,125`), `omaralshareef/beans-image-classifier` (`1,520,931`), `xuancoblab2023/tiny-bert-sst2-distilled` (`4,386,178`), `gokulsrinivasagan/bert_uncased_L-4_H-128_A-2_mnli` (`4,782,851`), `EphAsad/IllaryiaStories-1M` (`3,745,984`).
     * *`5M_to_10M`:* `Tr13/my_awesome_food_model` (`5,002,373`), `gabrielganan/efficientnet_b1-food101` (`6,642,565`), `anhleHGF/tiny-electra-sst2-distilled` (`5,741,354`).

### 2.2 Concrete Split-Safe Example Bank Sizes & Explicit `P_probe` vs. `D_fit` Child-Query Accounting
1. **Concrete Upstream-Compatible Bank Sizes (`seed = 20261211`, Source/Utterance Grouped):**
   - `P_probe = 128` unlabeled reference inputs, `D_fit` adaptation grid **`P in {16, 64, 256, 512}`** (`max D_fit = 512 <= 750`, internally split `80%/20%` into `D_fit_train` / `D_fit_stop`), `D_prot = 128` protected inputs, `D_qual = 192` (`P2` pre-codec qualification only), and `D_audit = 384` untouched evaluation examples.
   - *Upstream split capacity check:* `128 + 512 + 128 + 384 = 1,152 <= 1,774` untouched `Galaxy10` test rows (leaving `622`-row grouping headroom), `<= 25,250` `Food-101` validation rows, and `<= 4,000` `Emotion` / `5,007` `MASSIVE` non-train rows. On `GLUE SST-2` validation (`872` rows), `D_fit` is capped at `P <= 256` with `D_audit = 320` (`128 + 256 + 128 + 320 = 832 <= 872`), and `P = 512` is explicitly marked **`N/A_UPSTREAM_SPLIT_872`**.
2. **Distinguishing `P_probe` From `D_fit` Target Queries & Lawful Per-Edge Readouts:**
   - **Self-Contained `D_fit`-Only Mode:** Local-frame compilation (`M4–M5`) and direct AdamW LoRA observe `0` separate `P_probe` child outputs; total distinct target inputs revealed = **`P in {16, 64, 256, 512}`**.
   - **Atlas-Chart + Compile Mode (`P_probe` + `D_fit`):** Any arm querying the child on both `P_probe` (`128`) and `D_fit` (`P`) is charged **`128 + P` (`{144, 192, 384, 640}`) total distinct child inputs** and compared against a direct LoRA baseline given the identical `128 + P` revealed target budget.
   - **Zero Private-Head Leakage & Matched-Byte `Regime W` Baselines:** Never supply a child's private head to `Regime P` (incompatible-head edges fit a frozen ridge readout on $W_0$ strictly on `train_cal` / `D_fit_train` charged to setup cost; `D_prot` drift uses $W_0$'s retained native pretraining head; loss recovery $(L_{0,\text{cal}} - L_{\widehat{W}}) / (L_{0,\text{cal}} - L_{\text{child}})$ is `N/A` whenever denominator $\le 10^{-3}$). `Regime W` compares against matched serialized-byte `parent + truncated-SVD delta` and `parent + uniform-quantized delta` codecs plus the lossless `FP32` ceiling.
   - **Strict Child-`N` Binning of `Food-101` (`101`-Way) Cross-Design Panel:** `1M_to_5M` holds `evalstate` (`1,621,381`), `saeid` (`1,971,733`), `rajkr` (`2,353,253`), and `lakshyaM` (`4,887,125`); `5M_to_10M` holds `Tr13` (`5,002,373`) and `gabrielganan` (`6,642,565`).

---

## 3. Centerpiece `P2` (`1M–5M` Superposition) & `P3` (`1M–10M` Quantized Training Efficiency)

### 3.1 `Sub-Experiment P2`: `1M–5M` Sparse-to-Dense Multi-Behavior Superposition (`B in {1, 2, 4, 6, 8, 10}`, Strict `child_N <= 5,000,000`)
1. **Eligible `1M–5M` HF Roots, Hooked Activation Dimensions, & Width Scope Labels:**
   - Restricted strictly to verified `1M_to_5M` (`child_N <= 5,000,000`) `Food-101` (`K = 101`) HF roots (excluding `Tr13` `5,002,373 > 5M` and `gabrielganan` `6,642,565 > 5M`):
     * **Root 1 (`1M_to_5M`):** `Saeid/mobilevit-x-small-finetuned-lora-food101` (merged `N = 1,971,733`, `K = 101`, hooked module `classifier`, verified live forward input activation shape `[batch, 384]`).
     * **Root 2 (`1M_to_5M`):** `rajkr/mobilenet-v2-food101` (`N = 2,353,253`, `K = 101`, hooked module `classifier`, verified live forward input activation shape `[batch, 1280]`).
   - Because `MobileViT-XS` (`d = 384`) and `MobileNetV2-1.0` (`d = 1280`) differ in operator topology, their native width comparison is explicitly labeled **`ARCHITECTURE_CONFOUNDED_NATIVE_WIDTH_CONTRAST`**. Unconfounded dimension knees are tested at **each fixed root separately** across rank-constrained linear editing subspaces **`d_sub in {8, 12, 16, 32}`**, alongside secondary `1M_to_5M` Text diagnostic `gokuls/bert_uncased_L-4_H-128_A-2_massive` (`N = 4,790,204 <= 5M`, `K = 60`, `H = 128`).
2. **Argmax-Changing Signed 6-Class Behavior Interventions, Subset/Function/Seed Table, & Separate `D_qual` Gate:**
   - **Frozen 6-Class Groups & External Protection:** Group $g \in \{0..9\}$ owns Food-101 classes $\{6g, \dots, 6g+5\}$ (`60` active classes `0..59`); classes `60..100` (`41` classes) form always-protected external panel `C_prot_41` (untouched even at `B = 10`).
   - **Argmax-Changing Target Maps (Unedited Root Changed-Case Baseline = `0%`):** Sign $s_g = +1$ applies pairwise swap $(6g \leftrightarrow 6g+1, 6g+2 \leftrightarrow 6g+3, 6g+4 \leftrightarrow 6g+5)$; sign $s_g = -1$ applies cyclic shift $+2 \bmod 6$ within $G_g$, each enforcing target probability shift $\ge +0.35$ over unedited $W_0$ so identity $W_0$ scores `0%` on changed cases.
   - **Explicit Distinction Between Subsets, Target Functions, & Seed Runs:**
     * `B = 1` (`train_cal` sparse basis): **`10` distinct subsets**, **`20` distinct target functions** (`10 x {+1, -1}`), **`20` runs** (`seeds 20261201..20261220`).
     * `B in {2, 4, 6, 8}` (`dev_val` dense rungs): **`6` distinct subsets**, **`6` distinct target functions**, **`6` runs** per $B$ (`24` held-out checkpoints/root).
     * `B = 10` (`dev_val` full active panel): **`1` unique active subset $S = \{0..9\}$** (explicitly reported as conditional on that single subset!) $\times$ **`6` orthogonal Hadamard sign patterns** = **`1` subset, `6` distinct target functions, `6` runs** (`seeds 20261281..20261286`).
   - **Separate `D_qual` (`192` Examples) Pre-Codec Gate:** Every constructed checkpoint $W_{S,s}$ (`CONSTRUCTED_MULTI_BEHAVIOR_CHECKPOINTS_FROM_1M_5M_HF_ROOT`) must verify on untouched `D_qual` **before** codec/editor scoring: **(a)** $\ge 80\%$ changed-case agreement with $\pi_{g,s_g}(y_{W_0}(x))$ and $\ge 0.25$ mean TV shift vs. $W_0$ on **each** active behavior $g \in S$, and **(b)** $\ge 92\%$ Top-1 retention and $\le 0.05$ mean TV vs. $W_0$ on inactive groups and `C_prot_41`.
   - **Patch-Conflict Reference, Spectrum, & Principle-7 Geometric Diagnostics:** On `50/50` left-right horizontal patch concatenations pairing active groups $(g_1, g_2)$, ground truth is $p_{W_{S,s}}(x_{\text{conflict}})$, measuring nonadditivity vs. normalized logit-sum composition. Across $d_z \in \{2, 4, 6, 8, 10, 16, 32\}$ and `P_total = 160` vs. `32 B`, report measured singular-value spectra / projected rank alongside `Wave-7 #74` (noting `#74`'s sharp `B - r` requires orthonormal targets and `p` protected rows can have rank $< p$), **pairwise principal angles on parent-centered deltas $\Delta z_b = z(W_b) - z(W_0)$ in one fixed `train_cal` whitened chart with `95%` bootstrap CIs + permutation/isotropic null control**, and both the `B = 10` single-subset and two-width architecture limits even if no empirical knee resolves.

### 3.2 `Sub-Experiment P3`: Quantized-Subject Training Efficiency (`FP32 / INT8 / INT4` -> Unseen Author-Disjoint `FP32`) & Post-Edit Stability (`1M–5M` & `5M–10M`)
- **Matched `3 x 4` Training-Subject $\times$ Deployed-Meta-Model Grid:** Train/calibrate on the `7` `train_cal` author lineages under `train_FP32_subjects`, `train_INT8_subjects_only` (`0` `FP32` subject forwards or `FP32` targets), and `train_INT4_subjects_only` (`0` `FP32` subject forwards or `FP32` targets), crossed with `meta_FP32`, `meta_BF16`, `meta_INT8_per_channel`, and `meta_INT4_group64` (plus a `0.5x`-width meta-model arm paired with its own same-size `FP32`-subject control), and evaluate zero-shot on the **`9` unseen author-disjoint `FP32` `dev_val` lineages**.
- **One-Sided `95%` Non-Inferiority & Storage-vs-Compute Decision Rule:**
  - Quality requires passing all three **one-sided `95%` author-cluster bootstrap non-inferiority bounds** relative to `train_FP32_subjects + meta_FP32`: retrieval/`k`-NN recall `LCB_95(quant - FP32) >= -0.030`, compiled-edit target TV `UCB_95(quant - FP32) <= +0.015`, and target KL `UCB_95(quant - FP32) <= +0.020` nats.
  - **`TRAINING_EFFICIENCY_CONFIRMED`** requires passing quality non-inferiority **AND** reducing measured synchronized end-to-end training wall-clock time OR measured peak memory (charging quantization, signature forwards, dequantization arithmetic, optimizer state, and cache); passing quality + byte compression (`>= 3.5x` `INT8` / `>= 6.5x` `INT4`) without time/peak-memory improvement is reported strictly as **`STORAGE_COMPRESSION_PASS_ONLY`**.
- **Paired `7`-Arm Post-Edit Stability & Multi-Candidate Retrieval Controls:** Retained unchanged ($W + \Delta_{32}$, **$W + \Delta_{16}$ cast-only `FP32`-base control**, $Q(W)$, $Q(W+0)$, $Q(W+\Delta_{16})$ fixed/probe-refit scales, `frozen Q(W) + Δ16`; multi-candidate same-head galleries with metadata/shape chance, known-quantizer requantized-`FP32` code-match, and alias-removed `k`-NN neighbor preservation; `NF4`/`INT2` optional diagnostics).
- **Approved `Wave-7` (`#71..#75`) Scope Boundaries (`131a180b` / `86a2824f...`):** `#71` unbounded single-coordinate inputs & fixed-$H$ $H^\top H$ trace; `#72` fixed-scale real-valued $\delta$ linear algebra; `#73` conditional linear ridge stability (nonlinear speedups/general `FP32` quality remain empirical); `#74` linear remainder $(E\eta, D(E\eta))$ & orthonormal summed squared residual $B - r$; `#75` fine-TV $\tau \in [0, 1]$ coarse collapse & deterministic gallery zero code distance with reversed binary decision.

---

## 4. Harmonized Cost Matrix, Conservative `$3.00` Stage-3 Promotion Gate, & One-Look Rule

| Execution Stage | Scope | Hardware & Bounded Reservation | Sub-Cap Inside `$12.00` Carve-Out (`<= $50.00` Global) | Release / Promotion Gate |
|---|---|---|---|---|
| **Stage 0 (`v1.0` + `v1.1` Done)** | Off-Pi 6-cell HF census (`ffd63f5d...`) + `v1.1` CPU sidecar (`f5399064...`) | Modal CPU (`4` vCPU) | **`$0.305156 / $0.45`** (`real_zoo_census`) | Completed |
| **Stage 1 (`Wave-7` Lean `4.16.0`)** | Approved bare spec `#71..#75` (`131a180b`, `86a2824f...`) $\to$ `0-sorry` proofs (`75/75` after replay) | Modal CPU | **`<= $0.40`** (inside `$1.50` `lean_waves`, currently `$0.714055`) | Astra proof kernel/axiom replay |
| **Stage 2 (`Real-HF-Pilot-v1.2` First GPU Dispatch)** | `Option A3` `1M–10M` qualifying `train_cal -> dev_val` pilot (`P1` + `P2` `1M–5M` `B=1..10` + `P3` `FP32/INT8/INT4` efficiency & `7`-arm stability; **`0` `sealed_test` looks**) | `2` parallel Modal `L4` workers (`1800s` + `30s` $\implies$ **`$1.169167` worst-case reservation**, `~$0.479` expected + `$0.45` Astra replay) | **`$2.50`** (`real_hf_pilot`) | **Astra `v1.2` Replay & Direct Release** |
| **Stage 3 (`5M–10M` Full Multi-Branch Dev Expansion)** | Full remaining `5M–10M` `ViT/DeiT`, `EfficientNet-B0/B1`, `MobileViT-Small`, & `BERT` branches (no multi-level `B` sweep) | Modal `L4` (`2–4` workers) | **`$4.65`** | **Earned ONLY if Stage 2 passes all `strict=True` & `D_qual` checks, `0` post-edit `>10M` violations, `>= 80%` wins across the `9` author-disjoint `dev_val` lineages (`95%` LCB `> 0`), AND cumulative Real-HF spend `<= $3.00`** |
| **Stage 4 (One-Look `sealed_test` Audit)** | Air-gapped `sealed_test` branches exporting complete per-branch, per-example sufficient statistics in JSON for zero-second-look CPU replay | Modal `L4` + Astra replay | **`$4.00`** | Frozen dev bundle + Astra escrow co-sign |
