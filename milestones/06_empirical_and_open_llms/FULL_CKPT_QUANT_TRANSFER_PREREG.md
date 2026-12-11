# Prospective Preregistration & Wave-8 Candidate Specification (`v1.0`): Lane C — True Full-Checkpoint `INT8` / `INT4` Quantized-Subject Training Efficiency $\to$ Unseen Author-Disjoint `FP32` Transfer

- **Lane & Version:** **Lane C · `v1.0` (`CPU Preflight & <1s Multi-Layer Falsifiers Only` · `0` GPU Runs Dispatched · Gated on Fresh-Context `gemini-4-neon` Audit via `--confirm-neon-lane-c-spec-approved`)**
- **Frozen Lane-C Manifest (`v1.0`):** [full_ckpt_quant_transfer_manifest_v1.json](full_ckpt_quant_transfer_manifest_v1.json)
- **CPU Falsifier & `strict=True` Preflight Receipt (`v1.0`):** [full_ckpt_quant_cpu_falsifier_receipt_v1.json](full_ckpt_quant_cpu_falsifier_receipt_v1.json)
- **Immutable Upstream Real-HF Artifacts (Read-Only, Verified Byte-for-Byte):**
  - Base Census (`v1.0`): [real_hf_zoo_100k_10m_census.json](real_hf_zoo_100k_10m_census.json) · **SHA-256:** `ffd63f5dc67ebbe277d73a3c2c60266e4abadfe498f740b9dbb311c9fe90bf30`
  - CPU Eligibility Sidecar (`v1.1`): [real_hf_zoo_100k_10m_eligibility_sidecar_v1_1.json](real_hf_zoo_100k_10m_eligibility_sidecar_v1_1.json) · **SHA-256:** `f5399064c75aa4204f875bc72112b759dfd6e9456db25b793ba08e8b20fb166f`
- **Billing & Escrow Guardrails:**
  - **Study Ledger Key:** `lane_c_full_quant_transfer` (**`$2.50` total sub-cap** inside the **`$50.00` all-time project cap**; Carbon's main thread is sole writer of `milestones/shared_project_billing_registry.json`).
  - **Pre-GPU CPU Falsifier First:** This wave executes strictly `--mode cpu-preflight` on Modal CPU (`cpu=4.0`, `timeout=420`, `$0.40/hr`, `$0.050000` worst-case reservation `< $0.10`, **`0` GPU dispatches**, **`0` Modal Volume mounts**, **`0` `D_eval_dev` dataset queries on Real-HF**, and **`0` `sealed_test` looks**).

---

## 1. Scientific Objective: Resolving the Full-Checkpoint Endpoint Left Unmeasured in Lane A (`P3`)

In Lane A's Stage-2 pilot ([REAL_HF_ZOO_SCALING_PREREG.md](REAL_HF_ZOO_SCALING_PREREG.md)), `Sub-Experiment P3` operated strictly as a **head-only within-root diagnostic** (`HEAD_ONLY_WITHIN_ROOT_CONSTRUCTED_DELTA_DIAGNOSTIC`), quantizing only the linear readout delta on top of cached `FP32` trunk activations and explicitly suppressing `TRAINING_EFFICIENCY_CONFIRMED` (`registered_author_heldout_full_subject_efficiency_endpoint = UNMEASURED_IN_STAGE2_DIAGNOSTIC`).

**Lane C** measures the true **full-checkpoint** scientific endpoint (`TRUE_FULL_CHECKPOINT_EMB_TRUNK_HEAD_AUTHOR_DISJOINT_FP32_TRANSFER`):

1. **Full-Module Post-Training Quantization (`quantize_full_module_with_audit`):**
   - Quantizes **all** eligible `nn.Linear`, `nn.Conv2d` (including pointwise `1x1` and depthwise spatial kernels), and `nn.Embedding` parameter tensors (`ndim >= 2`) across the entire checkpoint (`Embeddings + Multi-Layer Attention/Conv/FFN Trunk + Readout Head`).
   - Supported precision schemes:
     - `FP32` (native reference, `4` B/param, `scale_dtype = NONE`),
     - `BF16` (`2` B/param, `scale_dtype = NONE`),
     - `INT8_per_channel_sym` (`1` B/elem signed `[-127, 127]` + per-row/channel `FP16` scale, plus optional `INT8_group64_sym` matched-granularity control),
     - `INT4_group64_sym` (`0.5` B/elem packed 2-per-`uint8` signed `[-7, 7]` + `group_size = 64` `FP16` scale),
     - `NF4_group64` (`0.5` B/elem packed 16-level NormalFloat4 codebook + `group_size = 64` `FP16` scale),
     - `INT2_group64` (`0.25` B/elem packed 4-per-`uint8` ternary `[-1, 0, +1]` + `group_size = 64` `FP16` scale; breakdown control).
   - **Tied-Storage (`data_ptr()`) Preservation & Parameter Ceiling:** Unique parameter tensors are indexed by `(untyped_storage().data_ptr(), storage_offset(), shape)` prior to quantization, quantized **once**, and re-bound to all aliased module sites (preserving tied `word_embeddings.weight == cls.predictions.decoder.weight` or `wte.weight == lm_head.weight` 1-for-1 without untying or double-charging bytes). Every checkpoint before and after quantization must satisfy `unique_params_by_data_ptr <= 10,000,000` and exact partition parity:
     $$\texttt{converted\_float\_elements} + \texttt{unquantized\_norm\_and\_bias\_float\_elements} = \texttt{unique\_params\_by\_data\_ptr}.$$
   - Unquantized LayerNorm/BatchNorm/GroupNorm weights and 1-D biases are round-tripped and accounted at `FP16` (`2` B/elem) in all `INT8`/`INT4`/`NF4`/`INT2` schemes.

2. **Hard Zero-`FP32`-Subject-Forward Runtime Guarantee (`ZeroFp32SubjectForwardGuard`):**
   - In `train_INT8_full_subjects_only` and `train_INT4_full_subjects_only`, `ZeroFp32SubjectForwardGuard(forbid_fp32_subject_forwards=True)` attaches `register_forward_pre_hook` callbacks to **every** root subject `nn.Module` in scope (including all `FP32` reference subjects; untagged modules fail-closed as `"FP32"`) **and** every inner `(nn.Linear, nn.Conv2d, nn.Embedding)` submodule.
   - Any attempted root or submodule `FP32` subject forward during quantized meta-training immediately raises `RuntimeError`.
   - Every behavioral probe signature (`P_enc_gallery`), optimization target (`P_opt`), and calibration target (`P_val`) in `INT8_full` and `INT4_full` comes strictly from **actual end-to-end forward passes through the quantized full-checkpoint `nn.Module`**, with **`0` shared `FP32` trunk activations** and **`0` `FP32` supervision targets** (`fp32_subject_forwards_during_training == 0`).

3. **Zero-Shot Unseen Author/Lineage-Disjoint `FP32` Transfer:**
   - Meta-encoders and behavioral surface predictors are trained/calibrated strictly on `train_cal` subject lineages and evaluated zero-shot on **unseen, author/lineage-disjoint `FP32` `dev_val` subjects** (`0` `sealed_test` looks).

---

## 2. Two Non-Sealed Author/Lineage-Disjoint Full-Checkpoint Cohorts (`<= 10M` Unique Params)

### 2.1 Cohort C1: Controlled Multi-Layer Full-Checkpoint Transformer Cohort (`29,366 <= 34,000` Unique Params)
- **Architecture (`ControlledFullCkptTransformer`):** `vocab_size = 48`, `max_seq_len = 16`, `d_model = 40`, `n_heads = 4`, `d_ff = 80`, `n_layers = 2`, `num_classes = 6` (`unique_params_by_data_ptr = 29,366 <= 34,000`).
- **Full-Checkpoint Conversion Coverage:** `15` unique 2-D parameter tensors (`2` `nn.Embedding` + `12` trunk Q/K/V/O & FFN `nn.Linear` + `1` readout `nn.Linear`), converting `28,400 / 29,366 = 96.7105%` of all unique parameters (`966` float elements in `LayerNorm` and 1-D biases).
- **Independent SGD Gauges & `OBS-018` / `OBS-021` Compliance:** Each `train_cal` and disjoint `dev_val` lineage is trained end-to-end from a strictly disjoint random initialization seed on continuous multi-factor sequence policies `(u, v, style)` with a lineage-invariant protected subdomain (`input_ids[:, 0] < 12`), ensuring embeddings, trunk attention/FFN, and readout weights all differ under independent hidden-basis SGD gauges. Respecting `OBS-018` and `OBS-021`, cross-lineage raw-weight additive hyperdecoders $\theta_{\mathrm{src}} + \Delta\theta_{\mathrm{global}}(z)$ are **not** used; instead, the meta-model predicts gauge-invariant behavioral surfaces from `P_enc` signatures and compiles multi-layer trunk (`-G^\top A` rank-$r$ SVD) + dual-Gram ridge readout updates directly in each unseen `FP32` subject's own local activation/Jacobian frame.

### 2.2 Cohort C2: Real-HF `1M–10M` Author-Disjoint Full-Checkpoint Trees (`sidecar_v1_1` `f5399064...`)
- **Fail-Closed Exclusions (`assert_lane_c_repo_eligible`):**
  1. All `FORBIDDEN_SEALED_OR_SKIPPED_SUB1M_REPOS` (`google/bert_uncased_L-12_H-128_A-2`, `gokuls/bert_uncased_L-12_H-128_A-2_{emotion,massive}`, `facebook/convnextv2-pico-1k-224`, `matthieulel/convnextv2-pico-1k-224-galaxy10-decals-full-v2`, `apple/mobilevit-xx-small` and `< 1M` children, `roneneldan/TinyStories-8M`, `google/t5-efficient-tiny`).
  2. Stage-2 quarantined repos (`bsu-slim/electra-tiny`, `anhleHGF/tiny-electra-sst2-distilled`).
  3. Constant `D_fit` negative control (`evalstate/food101-mobilenet-demo`).
- **Explicit Endpoint Separation Across 5 Pinned Panels (`0` `train_cal` vs `dev_val` Author Overlap):**
  1. **`panel_c2_v1_same_task_food101_101way` (`SAME_TASK_AUTHOR_DISJOINT_FP32_TRANSFER`, `ethz/food101`, `101`-way):** `train_cal` active non-constant author `rajkr` (`2,353,253`) $\to$ `4` unseen `FP32` `dev_val` authors across `1M–10M`: `saeid` (`1,971,733` merged PEFT `strict=True` reload), `lakshyam` (`4,887,125`), `tr13` (`5,002,373`), and `gabrielganan` (`6,642,565`).
  2. **`panel_c2_v2_cross_task_vision_representation_and_retrieval` (`CROSS_TASK_REPRESENTATION_AND_RETRIEVAL`):** `train_cal` `{fraunhoferiosb (3,401,203, K=43), neghani (2,272,550, K=38)}` $\to$ unseen `dev_val` `omaralshareef` (`1,520,931`, `K=3`).
  3. **`panel_c2_t1_same_task_bert_sst2_2way` (`SAME_TASK_AUTHOR_DISJOINT_FP32_TRANSFER`, `BERT L-2_H-128_A-2`, `4,386,178`):** `train_cal` `lindeberg` $\to$ unseen `dev_val` `xuancoblab2023` (with declared polarity alignment & descriptive-fidelity flag per `v1.2.3` prescore).
  4. **`panel_c2_t2_cross_task_bert_representation_and_retrieval` (`CROSS_TASK_REPRESENTATION_AND_RETRIEVAL`, `BERT L-2..L-4_H-128_A-2`):** `train_cal` `marklkelly` (`4,386,178`) $\to$ unseen `dev_val` `gokulsrinivasagan` (`4,782,851`, `MNLI` `3`-way).
  5. **`panel_c2_t3_descriptive_gokuls_depth_series_L4_to_L8` (`DESCRIPTIVE_SAME_AUTHOR_DEPTH_SERIES_NEVER_BOOTSTRAPPED`):** `gokuls` `L-4` (`4.78M–4.79M`), `L-6` (`5.18M`), and `L-8` (`5.58M`, parent `5.62M <= 5.63M`, non-sealed), isolated with `include_in_author_cluster_bootstrap = false`.

---

## 3. Crossed `3 x 4` Grid, `0.5x` Meta-Capacity Control, 4-Role Isolation, & Multi-Layer 7-Arm Stability

1. **Crossed `3 x 4` Subject-Precision $\times$ Deployed-Meta-Precision Grid + `0.5x` Capacity Control:**
   - Crosses `{train_FP32_full_subjects, train_INT8_full_subjects_only, train_INT4_full_subjects_only}` $\times$ `{meta_FP32, meta_BF16, meta_INT8, meta_INT4}` at primary `1.0x` meta-width, plus a `0.5x` smaller meta-capacity family paired with its own matched `0.5x FP32` reference control.
   - **Predeclared One-Sided `95%` Non-Inferiority Margins (Paired Cluster Bootstrap, `4,000` Resamples):**
     - Compiled-edit target TV difference: $\mathrm{UCB}_{95}(\mathrm{TV}_{\text{arm}} - \mathrm{TV}_{\text{FP32}}) \le +0.015$,
     - Compiled-edit target forward KL difference: $\mathrm{UCB}_{95}(\mathrm{KL}_{\text{arm}} - \mathrm{KL}_{\text{FP32}}) \le +0.025\text{ nats}$,
     - Multi-candidate unseen `FP32` retrieval difference: $\mathrm{LCB}_{95}(\mathrm{Hit}_{\text{arm}} - \mathrm{Hit}_{\text{FP32}}) \ge -0.050$.
   - **100% End-to-End Resource Accounting & Verdict Rule:** Charges full-checkpoint quantization ms, packing/dequantization ms, end-to-end signature forward ms, optimizer + meta-fit ms, peak working memory bytes, AdamW optimizer state bytes, and exact serialized checkpoint/meta + `FP16` scale bytes. `TRAINING_EFFICIENCY_CONFIRMED` requires passing all 3 non-inferiority bounds **and** reducing total synchronized end-to-end training wall-clock time or peak memory; passing quality + byte compression without wall-clock/peak-memory reduction is labeled strictly `STORAGE_COMPRESSION_PASS_ONLY`.

2. **Ryan Xu 4-Role Probe Isolation & All-Candidate `1 / k` Collision/Tie-Aware Retrieval:**
   - `verify_four_role_probe_isolation` enforces `0` shared tensor allocations, `0` storage byte-range overlaps, and `0` shared example SHA-256 digests across `P_enc_gallery`, `P_enc_query`, `P_opt`, `P_val`, and `D_eval_dev` (`0` `sealed_test` looks).
   - Evaluates across `FP32 -> BF16 -> INT8 -> INT4 -> NF4 -> INT2` with all-candidate `1 / k` collision/tie credit: (i) Wave-7 `#75` known-quantizer requantization full-checkpoint code-match, (ii) raw-weight ProbeX cosine (both aligned and hidden-permutation gauge-blinded), (iii) DSProbe origin-anchored weight chunks, (iv) `H`-norm activation-weighted layer chunks, and (v) MUAT end-to-end behavioral probing on disjoint `P_enc_query` vs `P_enc_gallery` plus alias/self-removed `k=3` neighbor overlap.

3. **Multi-Layer Full-Checkpoint 7-Arm Post-Edit Quantization Stability (`Trunk + Head`):**
   - Applies local-frame edits to **both** internal trunk projections and readout head, casts every layer delta **once** to `FP16` ($\Delta_{16}^{(\ell)}$), and compares end-to-end forwards across: (1) `W + Delta32`, (2) `W + Delta16` cast-only `FP32`-base control, (3) `Q(W)` unedited, (4) `Q(W + 0)` fixed-scale idempotence control (`0.0` weight diff & byte-identical packed codes), (5) `Q(W + Delta16)` fixed scales, (6) `Q(W + Delta16)` probe-refit scales, and (7) `frozen Q(W) + Delta16` QLoRA-style unmerged multi-layer adapter.

---

## 4. Candidate Wave-8 Theorem (`#76`) & Typed Obstruction Criterion (Emitted for Carbon Single-Writer Merge)

### 4.1 Candidate Wave-8 Theorem `#76`: `MultiLayerRequantizationDeadzoneVsJacobianCrossTermBoundStmt`

While Wave-7 `#72` (`PostEditRequantizationAnnihilationVsFrozenBaseDeltaStmt`) established single-layer deadzone annihilation on fixed pre-activations, **full-checkpoint multi-layer editing** introduces two new phenomena that neither head-only quantization nor single-layer linear algebra captures:

1. **Depth-$L$ Distributed Deadzone Total Erasure Despite Macroscopic Multi-Layer Amplification:**
   - Let $f(W_1, \dots, W_L; x) = (\Phi_L(W_L) \circ \dots \circ \Phi_1(W_1))(x)$ be any depth-$L$ composition ($L \ge 1$, arbitrary layer activations) where each weight matrix $W_\ell \in \mathbb{R}^{o_\ell \times d_\ell}$ lies within margin $\mu_\ell \in [0, \Delta_\ell / 2)$ of uniform step-$\Delta_\ell$ lattice centers $K_\ell \Delta_\ell$: $|(W_\ell)_{ij} - (K_\ell)_{ij}\Delta_\ell| \le \mu_\ell$.
   - For any distributed multi-layer edit $(\delta_1, \dots, \delta_L)$ satisfying $|(\delta_\ell)_{ij}| < \Delta_\ell / 2 - \mu_\ell$ for all $\ell, i, j$, fixed-scale merged requantization collapses **every** layer identically:
     $$\mathrm{uniformQuantMat}_{\Delta_\ell}(W_\ell + \delta_\ell) = \mathrm{uniformQuantMat}_{\Delta_\ell}(W_\ell) \quad \forall \ell \in \{1,\dots,L\},$$
     erasing `100%` of the functional edit ($f(Q(W+\delta); x) - f(Q(W); x) = 0$), even when the `FP32` shift $f(W+\delta; x) - f(W; x)$ and unmerged shift $f(Q(W)+\delta; x) - f(Q(W); x)$ grow exponentially/polynomially with depth $L$ (closed-form rational witness at $L=4$: $W_\ell = \frac{6}{5} I_d, \Delta_\ell = 1, \mu_\ell = \frac{1}{5}, \delta_\ell = \frac{1}{4} I_d \implies \Delta f_{32}(e_1)_1 = (\frac{29}{20})^4 - (\frac{6}{5})^4 = \frac{707281}{160000} - \frac{331776}{160000} = \frac{75101}{32000} = 2.34690625$, $\Delta f_{\text{merged-Q}}(e_1) = 0$, $\Delta f_{\text{unmerged-Q}}(e_1)_1 = (\frac{5}{4})^4 - 1 = \frac{369}{256} = 1.44140625$).

2. **Exact Two-Layer Bilinear Cross-Term Cancellation & Smooth Depth-$L$ Product Bound:**
   - Let $\widehat{W}_\ell := Q(W_\ell) = W_\ell + E_\ell$ denote the frozen quantized base weights with quantization residual $E_\ell := Q(W_\ell) - W_\ell$.
   - For the 2-layer composition $f(W_1, W_2; x) = W_2 (W_1 x)$ under simultaneous trunk + head edits $(\Delta_1, \Delta_2)$, **both** first-order terms ($W_2 \Delta_1, \Delta_2 W_1$) **and** the quadratic edit-interaction term ($\Delta_2 \Delta_1$) cancel identically between unmerged `frozen Q(W) + Delta` steering and true `FP32` `W + Delta` steering, leaving the **exact bilinear quantization-mismatch cross-term**:
     $$\bigl(f(Q(W)+\Delta; x) - f(Q(W); x)\bigr) - \bigl(f(W+\Delta; x) - f(W; x)\bigr) = \bigl((Q(W_2) - W_2)\Delta_1 + \Delta_2(Q(W_1) - W_1)\bigr)x,$$
     with sharp Frobenius/Euclidean bound:
     $$\|(\Delta f_Q - \Delta f_{32})(X^\top)\|_F \le \bigl(\|Q(W_2) - W_2\|_F \|\Delta_1\|_F + \|\Delta_2\|_F \|Q(W_1) - W_1\|_F\bigr)\|X\|_F \le \sqrt{2}\,\|Q(W) - W\|_F \|\Delta\|_F \|X\|_F,$$
     attained at rational witness $W_1 = W_2 = \frac{6}{5}, \Delta_{\text{step}} = 1, \Delta_1 = \Delta_2 = \frac{1}{4}, x = 1 \implies E_1 = E_2 = -\frac{1}{5}$ and exact cross-term $-\frac{1}{10}$.
   - For $C^{1,1}$ nonlinear activations $\sigma$ with $\|\sigma'\|_\infty \le L_\sigma$ and $L_{\sigma'}$-Lipschitz derivative $\sigma'$ (such as `GELU`, `SiLU`, and `tanh` in modern Transformers and ConvNeXt/MobileViT blocks), integral Taylor remainder gives:
     $$\bigl\|\bigl(f_{Q(W)+\Delta}(x) - f_{Q(W)}(x)\bigr) - \bigl(f_{W+\Delta}(x) - f_W(x)\bigr)\bigr\|_2 \le \Bigl(L_\sigma\bigl(\|E_2\|_2 \|\Delta_1\|_2 + \|\Delta_2\|_2 \|E_1\|_2\bigr)\|x\|_2 + L_{\sigma'}(\|W_2\|_2 + \|\Delta_2\|_2)\|E_1\|_2 \|\Delta_1\|_2 \|x\|_2^2\Bigr) = O\bigl(\|Q(W) - W\| \cdot \|\Delta\|\bigr).$$

### 4.2 Red-Team `<1s` Sharpness Obstruction (`OBS-CAND-WAVE8-RELU-KINK`, `[HARD-IMPOSSIBILITY]`)

- **Falsified Naive Relaxation:** Dropping the $L_{\sigma'}$-Lipschitz Jacobian (or pre-activation kink-margin) hypothesis in Theorem `#76` to allow arbitrary $1$-Lipschitz non-$C^1$ activations (`ReLU` at zero kink margin) **falsifies** the multiplicative $O(\|Q(W) - W\| \cdot \|\Delta\|)$ cross-term bound!
- **Exact Rational Counterexample (`<1s` Verified):** Take 2-layer `ReLU` network $f(w_1, w_2; x) = w_2\,\mathrm{ReLU}(w_1 x)$ at $x = 1, w_2 = 1, \Delta_2 = 0$ with $w_1 = -\varepsilon$ ($\varepsilon \in (0, \frac{1}{2})$), step-1 quantization $\hat{w}_1 = Q_1(w_1) = 0$ (so $|E_1| = |\hat{w}_1 - w_1| = \varepsilon$), and trunk edit $\Delta_1 = +\varepsilon / 2$:
  - True `FP32` edit effect: $\mathrm{ReLU}(-\varepsilon + \varepsilon/2) - \mathrm{ReLU}(-\varepsilon) = 0 - 0 = 0$.
  - Unmerged `frozen Q(W) + Delta` edit effect: $\mathrm{ReLU}(0 + \varepsilon/2) - \mathrm{ReLU}(0) = +\varepsilon / 2$.
  - Cross-term ratio:
    $$\frac{|(\Delta f_Q - \Delta f_{32})(1)|}{|Q_1(w_1) - w_1| \cdot |\Delta_1|} = \frac{\varepsilon / 2}{\varepsilon \cdot (\varepsilon / 2)} = \frac{1}{\varepsilon} \xrightarrow{\varepsilon \to 0^+} +\infty.$$
- **Preserved Theorem Lock:** Formalize Wave-8 `#76` over (a) exact multilinear / active-cone-preserving regions (where `ReLU` sign margin exceeds $(\|E_1\| + \|\Delta_1\|)\|x\|$, giving $L_{\sigma'} = 0$ locally) and (b) $C^{1,1}$ activations (`GELU`/`SiLU`), retaining the zero-margin `ReLU` kink witness as a compiled Lean sharpness counterexample alongside `#76`.
