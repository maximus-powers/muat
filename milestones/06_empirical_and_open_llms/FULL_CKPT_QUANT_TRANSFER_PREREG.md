# Prospective Preregistration & Wave-8 Candidate Specification (`v1.3`): Lane C — True Full-Checkpoint `INT8` / `INT4` Quantized-Subject Training Efficiency $\to$ Unseen Author-Disjoint `FP32` Transfer

- **Lane & Version:** **Lane C · `v1.3` (`CPU Preflight & <1s Multi-Layer Falsifiers Only` · `0` GPU Runs Dispatched · Bounded `2 x L4` Worker Mode Gated on Fresh-Context `gemini-4-neon` Audit via `--confirm-neon-lane-c-spec-v1-3-approved`)**
- **Active Frozen Lane-C Manifest (`v1.3`):** [full_ckpt_quant_transfer_manifest_v1_3.json](full_ckpt_quant_transfer_manifest_v1_3.json) · **SHA-256:** `cbd8b7adbabdcafd3de755ebb3f4be85046ba7fd51c1c0ef57dc1c31bae46229`
- **Active CPU Falsifier & `strict=True` Preflight Receipt (`v1.3`):** [full_ckpt_quant_cpu_falsifier_receipt_v1_3.json](full_ckpt_quant_cpu_falsifier_receipt_v1_3.json)
- **Preserved Superseded `v1.2` Artifacts (Read-Only, Verified Byte-for-Byte Untouched After Neon Audit `ap-G7DjvuAUq3GQmuwpCzk4ZT`):**
  - Frozen Lane-C Manifest (`v1.2`): [full_ckpt_quant_transfer_manifest_v1_2.json](full_ckpt_quant_transfer_manifest_v1_2.json) · **SHA-256:** `cf04418eed9a2673cbf1f56219bd6d882cbea855715048a41c1c9c47e4331ed3`
  - CPU Falsifier Receipt (`v1.2`): [full_ckpt_quant_cpu_falsifier_receipt_v1_2.json](full_ckpt_quant_cpu_falsifier_receipt_v1_2.json) · **SHA-256:** `f3ba55dc54e42978891bf8e2d41bf33d18eda082a993027da602bd2ac0c15d58`
- **Preserved Superseded `v1.1` Artifacts (Read-Only, Verified Byte-for-Byte Untouched After Neon Audit `ap-RmBT5RpKVfZZal8oG8ZmZT`):**
  - Frozen Lane-C Manifest (`v1.1`): [full_ckpt_quant_transfer_manifest_v1_1.json](full_ckpt_quant_transfer_manifest_v1_1.json) · **SHA-256:** `e9a5efdb476872f3cf350562ca38b5730b04beec6105ea38ef4673f087da398b`
  - CPU Falsifier Receipt (`v1.1`): [full_ckpt_quant_cpu_falsifier_receipt_v1_1.json](full_ckpt_quant_cpu_falsifier_receipt_v1_1.json) · **SHA-256:** `3cef2a5d718a7901723e338413aa889b19a7b8ef7e2cbe80209a3ce33e262c65`
- **Preserved Superseded `v1.0` Artifacts (Read-Only, Verified Byte-for-Byte Untouched After Neon Audit `ap-t42Op8eTAux0oebE7T4WMl`):**
  - Frozen Lane-C Manifest (`v1.0`): [full_ckpt_quant_transfer_manifest_v1.json](full_ckpt_quant_transfer_manifest_v1.json) · **SHA-256:** `d63646518683990622aca4d5d843f448e3a7d51ff40afa3b558b889781fe1284`
  - CPU Falsifier Receipt (`v1.0`): [full_ckpt_quant_cpu_falsifier_receipt_v1.json](full_ckpt_quant_cpu_falsifier_receipt_v1.json) · **SHA-256:** `f6382bcb9d2f69a9d049dc0230d6b39a1114a62e0900f323c87dd920f57e31c2`
- **Immutable Upstream Real-HF Artifacts (Read-Only, Verified Byte-for-Byte):**
  - Base Census (`v1.0`): [real_hf_zoo_100k_10m_census.json](real_hf_zoo_100k_10m_census.json) · **SHA-256:** `ffd63f5dc67ebbe277d73a3c2c60266e4abadfe498f740b9dbb311c9fe90bf30`
  - CPU Eligibility Sidecar (`v1.1`): [real_hf_zoo_100k_10m_eligibility_sidecar_v1_1.json](real_hf_zoo_100k_10m_eligibility_sidecar_v1_1.json) · **SHA-256:** `f5399064c75aa4204f875bc72112b759dfd6e9456db25b793ba08e8b20fb166f`
- **Billing & Escrow Guardrails:**
  - **Study Ledger Key:** `lane_c_full_quant_transfer` (**`$2.50` total sub-cap** inside the **`$50.00` all-time project cap**; Carbon's main thread is sole writer of `milestones/shared_project_billing_registry.json`).
  - **Pre-GPU CPU Falsifier First:** This `v1.3` surgical metrology remediation wave executes strictly `--mode cpu-preflight` on Modal CPU (`cpu=4.0`, `timeout=600`, `$0.40/hr`, `$0.070000` worst-case reservation `< $0.10`, **`0` GPU dispatches**, **`0` Modal Volume mounts**, **`0` `D_eval_dev` dataset queries on Real-HF**, and **`0` `sealed_test` looks**).
  - **AST-Verified Bounded L4 GPU Reservation (Held Behind `--confirm-neon-lane-c-spec-v1-3-approved`, Default `False`):** `2` parallel L4 GPU workers (`["vision", "text_and_c1"]`) with decorated `timeout=1500` (`+30.0s` container overhead each) at `$1.15/hr` = **`$0.977500 <= $1.15`**, keeping cumulative worst-case study obligation (`$0.518946` prior `v1`+`v1.1`+`v1.2` CPU + `$0.070000` `v1.3` CPU preflight + `$0.977500` `2 x L4` = **`$1.566446 <= $2.50`**) strictly inside Lane C's `$2.50` sub-cap (`>$0.93` headroom).

---

## 1. Scientific Objective: Resolving the Full-Checkpoint Endpoint Left Unmeasured in Lane A (`P3`)

In Lane A's Stage-2 pilot ([REAL_HF_ZOO_SCALING_PREREG.md](REAL_HF_ZOO_SCALING_PREREG.md)), `Sub-Experiment P3` operated strictly as a **head-only within-root diagnostic** (`HEAD_ONLY_WITHIN_ROOT_CONSTRUCTED_DELTA_DIAGNOSTIC`), quantizing only the linear readout delta on top of cached `FP32` trunk activations and explicitly suppressing `TRAINING_EFFICIENCY_CONFIRMED` (`registered_author_heldout_full_subject_efficiency_endpoint = UNMEASURED_IN_STAGE2_DIAGNOSTIC`).

**Lane C** measures the true **full-checkpoint** scientific endpoint (`TRUE_FULL_CHECKPOINT_EMB_TRUNK_HEAD_AUTHOR_DISJOINT_FP32_TRANSFER`):

1. **Full-Module Post-Training Quantization (`quantize_full_module_with_audit`):**
   - Quantizes **all** eligible `nn.Linear`, `nn.Conv2d` (including pointwise `1x1` and depthwise spatial kernels), and `nn.Embedding` parameter tensors (`ndim >= 2`) across the entire checkpoint (`Embeddings + Multi-Layer Attention/Conv/FFN Trunk + Readout Head`).
   - Supported 7 precision schemes (`SUPPORTED_QUANT_SCHEMES`):
     - `FP32` (native reference, `4` B/param, `scale_dtype = NONE`),
     - `BF16` (`2` B/param, `scale_dtype = NONE`),
     - `INT8_per_channel_sym` (`1` B/elem signed `[-127, 127]` + per-row/channel `FP16` scale clamped `>= 1e-4`),
     - `INT8_group64_sym` (`1` B/elem signed `[-127, 127]` + `group_size = 64` `FP16` scale clamped `>= 1e-4`; matched-granularity control),
     - `INT4_group64_sym` (`0.5` B/elem packed 2-per-`uint8` signed `[-7, 7]` + `group_size = 64` `FP16` scale clamped `>= 1e-4`),
     - `NF4_group64` (`0.5` B/elem packed 16-level NormalFloat4 codebook + `group_size = 64` `FP16` scale clamped `>= 1e-4`),
     - `INT2_group64` (`0.25` B/elem packed 4-per-`uint8` ternary `[-1, 0, +1]` + `group_size = 64` `FP16` scale clamped `>= 1e-4`; breakdown control).
   - **Tied-Storage (`data_ptr()`) Preservation & Parameter Ceiling:** Unique parameter tensors are indexed by `(untyped_storage().data_ptr(), storage_offset(), shape)` prior to quantization, quantized **once**, and re-bound to all aliased module sites (preserving tied `word_embeddings.weight == cls.predictions.decoder.weight` or `wte.weight == lm_head.weight` 1-for-1 without untying or double-charging bytes). Every checkpoint before and after quantization must satisfy `unique_params_by_data_ptr <= 10,000,000` and exact partition parity:
     $$\texttt{converted\_float\_elements} + \texttt{unquantized\_norm\_and\_bias\_float\_elements} = \texttt{unique\_params\_by\_data\_ptr}.$$
   - Unquantized LayerNorm/BatchNorm/GroupNorm weights and 1-D biases are round-tripped and accounted at `FP16` (`2` B/elem) in all `INT8`/`INT4`/`NF4`/`INT2` schemes.

2. **Hard Zero-`FP32`-Subject-Forward Runtime Guarantee (`ZeroFp32SubjectForwardGuard`):**
   - In `train_INT8_full_subjects_only` and `train_INT4_full_subjects_only`, `ZeroFp32SubjectForwardGuard(forbid_fp32_subject_forwards=True)` attaches `register_forward_pre_hook` callbacks to **every** root subject `nn.Module` in scope (including all `FP32` reference subjects; untagged modules fail-closed as `"FP32"`) **and** every inner `(nn.Linear, nn.Conv2d, nn.Embedding)` submodule.
   - Any attempted root or submodule `FP32` subject forward during quantized meta-training immediately raises `RuntimeError`.
   - Every behavioral probe signature (`P_enc_gallery`), optimization target (`P_opt`), and calibration target (`P_val`) in `INT8_full` and `INT4_full` comes strictly from **actual end-to-end forward passes through the quantized full-checkpoint `nn.Module`**, with **`0` shared `FP32` trunk activations** and **`0` `FP32` supervision targets** (`fp32_subject_forwards_during_training == 0`).

3. **Zero-Shot Unseen Author/Lineage-Disjoint `FP32` Transfer:**
   - Meta-encoders and behavioral surface predictors are trained/calibrated strictly on `train_cal` subject lineages during Phase A (`P_enc_gallery`, `P_opt`, `P_val` only; `0` `P_enc_query` or `D_eval_dev` access!) and evaluated zero-shot during Phase B on **unseen, author/lineage-disjoint `FP32` `dev_val` subjects** (`0` `sealed_test` looks).

---

## 2. Two Non-Sealed Author/Lineage-Disjoint Full-Checkpoint Cohorts (`<= 10M` Unique Params)

### 2.1 Cohort C1: Controlled Multi-Layer Full-Checkpoint Transformer Cohort (`29,366 <= 34,000` Unique Params)
- **Architecture (`ControlledFullCkptTransformer`):** `vocab_size = 48`, `max_seq_len = 16`, `d_model = 40`, `n_heads = 4`, `d_ff = 80`, `n_layers = 2`, `num_classes = 6` (`unique_params_by_data_ptr = 29,366 <= 34,000`).
- **Full-Checkpoint Conversion Coverage:** `15` unique 2-D parameter tensors (`2` `nn.Embedding` + `12` trunk Q/K/V/O & FFN `nn.Linear` + `1` readout `nn.Linear`), converting `28,400 / 29,366 = 96.7105%` of all unique parameters (`966` float elements in `LayerNorm` and 1-D biases).
- **Independent SGD Gauges & `OBS-018` / `OBS-021` Compliance:** Each `train_cal` and disjoint `dev_val` lineage is trained end-to-end from a strictly disjoint random initialization seed on continuous multi-factor sequence policies `(u, v, style)` with a lineage-invariant protected subdomain (`input_ids[:, 0] < 12`), ensuring embeddings, trunk attention/FFN, and readout weights all differ under independent hidden-basis SGD gauges. Respecting `OBS-018` and `OBS-021`, cross-lineage raw-weight additive hyperdecoders $\theta_{\mathrm{src}} + \Delta\theta_{\mathrm{global}}(z)$ are **not** used; instead, the meta-model predicts gauge-invariant behavioral surfaces from set-invariant `P_enc` moment signatures and compiles multi-layer trunk (`-G^\top A` rank-$r$ SVD) + dual-Gram ridge readout updates directly in each unseen `FP32` subject's own local activation/Jacobian frame.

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
   - **Separated Live Working Set vs. Offline Serialized Payload Accounting (`v1.1` Honest Verdict Rule):** Charges synchronized full-checkpoint quantization ms, packing/dequantization ms, end-to-end signature forward ms, optimizer + meta-fit ms, `live_peak_working_memory_bytes` (`torch.cuda.max_memory_allocated` after `torch.cuda.reset_peak_memory_stats` on CUDA; physical unique-storage high-water mark + `tracemalloc` peak on CPU), AdamW `optimizer_state_bytes`, and `offline_serialized_subject_payload_bytes` (`subject_byte_compression_ratio`). `TRAINING_EFFICIENCY_CONFIRMED` triggers **only** when non-inferiority passes **and** (`synchronized_training_wall_clock_ms < fp32_ref_wall_ms` **or** `live_peak_working_memory_bytes < fp32_ref_live_peak_memory_bytes`); passing non-inferiority with `subject_byte_compression_ratio >= 3.0` without beating `FP32` in either live wall-clock or live peak working memory triggers `STORAGE_COMPRESSION_PASS_ONLY`; failing non-inferiority triggers `NON_INFERIORITY_FAIL`.

2. **Ryan Xu 4-Role Probe Isolation & `FP64 DGEMM` All-Candidate `1 / k` Collision/Tie-Aware Retrieval:**
   - `verify_four_role_probe_isolation` enforces `0` shared tensor allocations, `0` storage byte-range overlaps, and `0` shared example SHA-256 digests across `P_enc_gallery`, `P_enc_query`, `P_opt`, `P_val`, and `D_eval_dev` (`0` `sealed_test` looks).
   - Evaluates across all **7 precision schemes** (`FP32`, `BF16`, `INT8_per_channel_sym`, `INT8_group64_sym`, `INT4_group64_sym`, `NF4_group64`, `INT2_group64`) and all **7 retrieval methods** (`known_quantizer_code_match`, `ProbeX`, `ProbeX_perm`, `DSProbe`, `Theta_Hnorm`, `MUAT_behavioral`, `MUAT_perm`), casting every vector to `torch.float64` **before** `F.normalize` and computing every similarity matrix via `torch.float64` (`DGEMM`) before applying `tol = 1e-12` `1 / k` tie credit.

3. **Multi-Layer Full-Checkpoint 7-Arm Post-Edit Quantization Stability (`Trunk + Head`):**
   - Applies local-frame edits to **both** internal trunk projections and readout head during Phase A (`(P_opt, P_val)` only; `0` `D_eval_dev` access, bound to `fitted_packet_sha256`), casts every layer delta **once** to `FP16` ($\Delta_{16}^{(\ell)}$), and compares end-to-end forwards during Phase B on `D_eval_dev` across: (1) `W + Delta32`, (2) `W + Delta16` cast-only `FP32`-base control, (3) `Q(W)` unedited, (4) `Q(W + 0)` fixed-scale idempotence control (`0.0` weight diff & byte-identical packed codes), (5) `Q(W + Delta16)` fixed scales, (6) `Q(W + Delta16)` probe-refit scales, and (7) `frozen Q(W) + Delta16` QLoRA-style unmerged multi-layer adapter (`UnmergedQuantizedAdapterLinear` / `UnmergedQuantizedAdapterConv2d`).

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

---

## 5. `v1.1` Remediation Specification (`gemini-4-neon` Audit `ap-t42Op8eTAux0oebE7T4WMl`) & Bounded L4 Reservation Budget

Prior to any GPU dispatch, independent fresh-context `gemini-4-neon` audit `ap-t42Op8eTAux0oebE7T4WMl` inspected `v1.0` @ `b9484b59c189c6d42df9dd869d15cdba456b3571` and flagged 5 contract/metrology defects. Version `v1.1` preserves all `v1.0` JSON artifacts byte-for-byte untouched and resolves all 5 defects deterministically:

1. **Defect #1 (`torch.float64` `DGEMM` Cosine Similarity Before `tol = 1e-12` Tie Credit):**
   - Every gallery and query representation across `meta_latent` (encoded row-wise to eliminate batch-size GEMM tile drift), `ProbeX`, `ProbeX_perm`, `DSProbe`, `Theta_Hnorm`, `MUAT_behavioral`, and `MUAT_perm` is cast to `torch.float64` **prior** to `F.normalize(..., p=2.0, dim=-1, eps=1e-18)` and multiplied via `torch.float64` (`DGEMM`) across both Cohort C1 and Cohort C2.
   - Verified on a 5-clone, 9-item `29,366`-dimensional gallery across `FP32`, `INT8_per_channel_sym`, and `INT4_group64_sym` with exact `1 / 5 = 0.200000` (`abs_err == 0.0`) tie credit on every retrieval method.

2. **Defect #2 (Separated Live Peak Working Memory vs. Offline Serialized Payload Bytes):**
   - `offline_serialized_subject_payload_bytes` (`subject_byte_compression_ratio`) and `live_peak_working_memory_bytes` (`torch.cuda.max_memory_allocated` delta after `torch.cuda.reset_peak_memory_stats` on CUDA; physical unique-storage high-water mark + `tracemalloc` Python heap peak on CPU) are measured and reported separately.
   - `classify_lane_c_resource_efficiency_verdict` enforces:
     - `TRAINING_EFFICIENCY_CONFIRMED` **iff** `quality_non_inferiority_passed` **and** (`synchronized_training_wall_clock_ms < fp32_ref_wall_ms` **or** `live_peak_working_memory_bytes < fp32_ref_live_peak_memory_bytes`),
     - `STORAGE_COMPRESSION_PASS_ONLY` **iff** `quality_non_inferiority_passed` **and** `subject_byte_compression_ratio >= 3.0` while neither live wall-clock nor live peak working memory strictly beats `FP32`,
     - `NON_INFERIORITY_FAIL` whenever `not quality_non_inferiority_passed`.

3. **Defect #3 (`FP16` Zero-Scale Underflow Floor `FP16_MIN_SAFE_SCALE = 1e-4`):**
   - All 5 quantized schemes (`INT8_per_channel_sym`, `INT8_group64_sym`, `INT4_group64_sym`, `NF4_group64`, `INT2_group64`) clamp scales to `1e-4 > torch.finfo(torch.float16).smallest_normal` (`6.1035e-5`) **before** `.to(torch.float16)`, preventing `0.0 / 0.0 = NaN` on all-zero and `1e-7` rows and preserving `Q_fixed(W + Delta)` fixed-scale reuse.

4. **Defect #4 (Set-Invariant Observable-Conditioned Behavioral Moment Signature):**
   - `compute_set_invariant_behavioral_signature` canonically orders the unlabeled probe set $P$ by raw input bytes (`0` ground-truth labels!) and extracts $\mu_P(\theta) = \frac{1}{|P|} \sum_{x \in P} (p_\theta(y \mid x) - p_{\text{base}}(y \mid x)) \otimes \phi(x)$ (debiased by $(\widehat{\Sigma}_{\Phi, P} + \lambda I)^{-1}$ alongside centered-logit slope and second/entropy moments) in `torch.float64`, achieving `>= 0.80` disjoint `P_enc_gallery` vs. `P_enc_query` `FP32` identification on Cohort C1 with `0` shared probe rows, `0.0` probe-row shuffle error, and hidden-permutation gauge invariance.

5. **Defect #5 (`fitted_packet_sha256` Tamper-Evident Phase-A / Phase-B Separation & Bounded L4 GPU Worker Budget):**
   - Phase-A fitting (`fit_crossed_3x4_phase_a_packet`, `fit_multilayer_7arm_phase_a_packet`) accepts only `(P_enc_gallery, P_opt, P_val)` (`0` `P_enc_query` or `D_eval_dev` arguments), freezes all fitted meta-model parameters, gallery latents, and compiled multi-layer deltas under `fitted_packet_sha256`, raises `ValueError` on any in-place mutation prior to Phase-B evaluation, and asserts `pre_eval_fitted_packet_sha256 == post_eval_fitted_packet_sha256` across both real and adversarially perturbed `D_eval_dev`.
   - `milestones/scripts/modal_lane_c_full_ckpt_quant_transfer.py` implements `--mode run-approved-full-quant-transfer` (superseded in `v1.2` by `--confirm-neon-lane-c-spec-v1-2-approved`, default `False`, `0` Modal Volume mounts) with AST-verified `2 x 1,500s` (`+30.0s` overhead) L4 GPU workers at `$1.15/hr` = **`$0.977500 <= $1.15`** and programmatic JSON-bound Markdown cell verification (`FULL_CKPT_QUANT_TRANSFER_REPORT.md` + `full_ckpt_quant_transfer_results_v1_2.json`) via `harness.report_gen`.

---

## 6. `v1.2` Surgical Pre-GPU Remediation Amendment (`gemini-4-neon` Audit `ap-RmBT5RpKVfZZal8oG8ZmZT`)

Independent fresh-context `gemini-4-neon` audit `ap-RmBT5RpKVfZZal8oG8ZmZT` dry-ran `v1.1` @ `5ddafcae3a829ad73048261ce0bc8908fb890857` on Modal CPU, confirming `v1.0` SHA-256 preservation, `12/12` pytest, clean Ruff, `1,722` JSON-bound report cells, and `v1.1` fixes `#2/#3/#5`, while identifying 4 surgical pre-GPU blockers and 2 minor metrology quirks. Version `v1.2` preserves **both** `v1.0` and `v1.1` JSON artifacts byte-for-byte untouched and resolves all 4+2 items prior to any GPU dispatch:

1. **Fix #1 (Hook-Free `-trunk_mod.weight.grad` SVD Compilation on `timm/mobilenetv3_small_100.lamb_in1k`):**
   - Eliminates `register_full_backward_hook` and `register_forward_hook` on `trunk_mod` inside `_compile_real_hf_head_and_trunk_edit_on_opt_val`, avoiding `BackwardHookFunction` output-view wrapping right before `Hardswish(inplace=True)` on `conv_head`.
   - Computes the exact low-rank SVD update directly from `-trunk_mod.weight.grad.detach().to(torch.float64)` (reshaping `(out_c, in_c, 1, 1) -> (out_c, in_c)` for `1x1` `Conv2d` and back after rank-8 truncation), restoring all `requires_grad` flags and clearing `.grad` cleanly; verified live in `cpu-preflight` on `timm/mobilenetv3_small_100.lamb_in1k -> omaralshareef/beans-image-classifier` (`batch=4`, synthetic `P_opt`/`P_val`, `0` `D_eval_dev` dataset queries).

2. **Fix #2 (Proxied `Conv2d` / `Linear` Attributes on `UnmergedQuantizedAdapterConv2d` & `UnmergedQuantizedAdapterLinear`):**
   - Proxies `stride`, `padding`, `dilation`, `kernel_size`, `groups`, `in_channels`, `out_channels`, `padding_mode`, `transposed`, and `output_padding` on `UnmergedQuantizedAdapterConv2d` and `in_features`, `out_features` on `UnmergedQuantizedAdapterLinear` so callers such as `MobileNetV2ConvLayer.forward` (`apply_tf_padding`) execute seamlessly across all 7 stability arms; verified live in `cpu-preflight` on `google/mobilenet_v2_1.0_224 -> rajkr/mobilenet-v2-food101` (`batch=4`, synthetic `P_opt`/`P_val`, `0` `D_eval_dev` dataset queries).

3. **Fix #3 (`work_device` GPU Threading With CPU-Resident Serialized Packet Determinism):**
   - Threads `work_device` (`"cuda"` on L4 workers, `"cpu"` on CPU preflight/tests) through `_compile_real_hf_head_and_trunk_edit_on_opt_val`, `_apply_generic_multilayer_deltas`, `compile_crossed_3x4_pre_eval_packet`, `evaluate_crossed_3x4_phase_b_packet`, `evaluate_full_ckpt_multi_precision_retrieval`, and 7-arm stability while keeping all serialized `deltas` and `fitted_state` tensors on `"cpu"` and releasing temporary device copies after each forward pass so `fitted_packet_sha256` remains deterministic and GPU VRAM never accumulates.

4. **Fix #4 (Exact Full Gram Ridge Solve $(\widehat{\Sigma}_{\Phi, P} + \lambda I)^{-1}$ & `n_enc_gallery = n_enc_query = 64` Across Cohort C1):**
   - Replaces diagonal feature-energy division in `compute_set_invariant_behavioral_signature` with the exact full Gram ridge solve `torch.linalg.solve((phi_64.T @ phi_64) / n_rows + ridge * I, mu.T).T` (`ridge = 5e-2`) and sets default Cohort C1 `n_enc_gallery = n_enc_query = 64` (matching Cohort C2).
   - Verified in pytest and `cpu-preflight` on **both** primary `seed = 20261218` and independent `seed = 20269991` to achieve `>= 0.80` disjoint `FP32` behavioral retrieval (`MUAT_behavioral` and `MUAT_perm`) and exact `0.200000` (`abs_err == 0.0`) 5-clone tie credit across all 7 retrieval methods on the 9-item `29,366`-D gallery (`proto = dev_val_subjects[0]` on `seed = 20261218` and `proto = dev_val_subjects[3]` on `seed = 20269991`).

5. **Fix #5 (BERT `0` Dangling `cls.predictions.bias` & CPU Peak Working Memory High-Water Mark Parity):**
   - Uses `_set_dotted_module(cloned, head_name, fresh_h)` inside `_apply_generic_multilayer_deltas` (eliminating dangling `30,522`-element `cls.predictions.bias` parameters on BERT `L-2`/`L-4`, verified live in `cpu-preflight`).
   - Computes CPU `live_peak_working_memory_bytes = max(cpu_tensor_peak + py_heap_peak, arm_live_resident_subj + q_meta_live_bytes)` (matching the CUDA high-water mark branch) so `train_FP32_full_subjects + meta_BF16/INT8/INT4` cannot artificially undercut `train_FP32_full_subjects + meta_FP32`'s training peak on CPU.
   - Gates `--mode run-approved-full-quant-transfer` behind `--confirm-neon-lane-c-spec-v1-2-approved` (default `False`).

---

## 7. `v1.3` Surgical Wall-Clock & Working-Memory Metrology Amendment (`gemini-4-neon` Audit `ap-G7DjvuAUq3GQmuwpCzk4ZT`)

Independent fresh-context `gemini-4-neon` audit `ap-G7DjvuAUq3GQmuwpCzk4ZT` verified `v1.2` @ `876b3c64d2e07287591cb8ca993b17f63da6d982` on Modal CPU across all architectural hooks/proxies, `work_device` threading, 3-seed (`20261218`, `20269991`, `20267777`) full-Gram `n=64` retrieval (`0.833333–1.000000`) & 5-clone ties (`0.200000`, `0.0` err), BERT bias-aliasing, 7-Real-HF-arch dry-runs, `16/16` pytest, and Ruff, isolating one remaining `train_FP32_full_subjects` metrology defect. Version `v1.3` preserves **all** `v1.0`, `v1.1`, and `v1.2` JSON artifacts byte-for-byte untouched and resolves this defect cleanly before any GPU dispatch:

1. **Zero Post-Hoc Packing/Dequantization Timer on Unquantized `meta_FP32` Reference:**
   - In `fit_crossed_3x4_phase_a_packet`, when `meta_scheme == "FP32"`, `meta_pack_deq_ms` is recorded as `0.0` (calling `quantize_full_module_with_audit` outside the timer strictly for serialized payload accounting), eliminating cold-cache `copy.deepcopy` / serialization audit overhead from `meta_FP32`'s training wall-clock so `meta_{BF16,INT8,INT4}` on `train_FP32_full_subjects` satisfy `synchronized_training_wall_clock_ms >= fp32_ref_synchronized_training_wall_clock_ms`.

2. **Actual `AdamW`-Fitted `train_meta_live_bytes` in Training `live_peak_working_memory_bytes`:**
   - Computes `train_meta_live_bytes` once on the `FP32` `meta_net` trained during `AdamW` fitting and uses `train_meta_live_bytes` (rather than post-hoc deployed `q_meta_live_bytes`) inside both the CUDA (`max(arm_cuda_peak, arm_live_resident_subj + train_meta_live_bytes)`) and CPU (`max(cpu_tensor_peak + py_heap_peak, arm_live_resident_subj + train_meta_live_bytes)`) training `live_peak_working_memory_bytes` formulas, while recording `deployed_meta_live_resident_bytes` separately alongside `deployed_meta_serialized_bytes`.

3. **Explicit `is_quantized_subject_training` Gate in `classify_lane_c_resource_efficiency_verdict` & `v1.3` L4 Flag:**
   - Adds `is_quantized_subject_training: bool = True` to `classify_lane_c_resource_efficiency_verdict` and passes `is_quantized_subject_training=(cell["train_subject_arm"] != "train_FP32_full_subjects")` in `_score_family`, guaranteeing that unquantized `FP32`-subject cells (`0%` quantized training subjects) never emit `TRAINING_EFFICIENCY_CONFIRMED` (falling through to `QUALITY_NON_INFERIOR_NO_RESOURCE_GAIN` when non-inferiority passes), enforced by assertions in pytest and both `cpu-preflight` and `run-approved-full-quant-transfer` (`--confirm-neon-lane-c-spec-v1-3-approved`, default `False`).

