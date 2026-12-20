# Stage-2 Confirmatory Protocol: Zero-Gradient Circuit Synthesis, Nonlinear Depth Seams, Cross-Species Trajectory Compilation, and Packed VQ Resynthesis

## 1. Scope, Single-Use Confirmatory Lock, and Amendment Audit Trail

This protocol specifies the frozen Stage-2 confirmatory evaluation, full rectangular Stiefel anti-cloning audit, physical packed residual vector-quantized (`FRVQP001`) archive round-trip verification, and item-level statistical testing plan in [`configs/stage2_preregistration.json`](configs/stage2_preregistration.json), preserving the verbatim initial preregistration [`configs/stage2_preregistration_initial.json`](configs/stage2_preregistration_initial.json) (`commit dea2dae0c2700558bea97ed921e8e259b7a9c0c6`, `SHA-256: 81a196808daaa2e94b4b3482f8fecdca00060ecb083fa2741fb1c0135a4a73c0`).

All candidate architectures, hyperparameters, conditioning corpora, random seeds, and donor weights are frozen prior to Stage-2 scoring. Stage-2 results exert zero feedback on any compiler, hyperparameter, codebook, or checkpoint selection rule. In [`src/stage2_evaluate.py`](src/stage2_evaluate.py), `evaluate_single_checkpoint` enforces a hard `FileExistsError` single-use receipt lock so an existing confirmatory receipt cannot be silently overwritten. All null findings, repetition failure modes, subspace alignment scores, positional-confound disclosures, and below-teacher deficits are preserved and reported verbatim.

### Documented Protocol Amendments (`dea2dae0` -> `protocol_version 1.1.0`)

To keep primary pre-committed hypotheses strictly separated from post-initial reconciliations and post-audit sensitivity checks, every change relative to [`configs/stage2_preregistration_initial.json`](configs/stage2_preregistration_initial.json) is recorded explicitly:

| Amendment ID | Timing | Change Relative to Initial `dea2dae0` Preregistration | Statistical Family Classification |
| --- | --- | --- | --- |
| `A1_basisbank_paired_local_mps_arm` | After `dea2dae0` and prior to Stage-2 scoring of Category IV | In `dea2dae0`, `basisbank_hypernetwork` was marked `reserved_pending_remote_completion` under the minimum Stage-1 development C4 perplexity rule. The lowest Stage-1 C4 checkpoint (`r_v = 512`, `181.6543` Stage-1 C4 token PPL on a remote T4 GPU) had its ephemeral weights deleted after Stage-1 scoring and lacked an equal-wall-clock local Apple Silicon `MPS` direct-SGD Transformer control. The single-stage `r_v = 64` `16.25x`-compressed local `MPS` arm (`470.8596` Stage-1 C4 token PPL, `180.0s` functional KL) was paired directly with an equal-budget `180.0s` local `MPS` direct random-init control (`basisbank_matched_random_init_180s`) on identical prose sequences and teacher logits. | Classified in `amended_exploratory_contrasts` (`basisbank_vs_matched_random_180s`), separate from the `10` `primary_preregistered_contrasts` of `dea2dae0`. |
| `A2_protocol_contrast_reconciliation` | Post-audit reconciliation of Section 6 prose with JSON contrast specification | Section 6.2 of `dea2dae0` mentioned `ssm_to_transformer_zero_sgd` vs `arch_matched_random_init` and vs `mamba_370m_ssm_reference` in prose, whereas `dea2dae0` JSON listed `10` `primary_hypothesis_contrasts`. Both contrasts (`ssm_zero_sgd_vs_random_init` and `ssm_zero_sgd_vs_mamba_370m_teacher`) are evaluated explicitly so `PROTOCOL.md`, [`configs/stage2_preregistration.json`](configs/stage2_preregistration.json), [`src/statistical_analysis.py`](src/statistical_analysis.py), and [`evidence/stage2_confirmatory/statistical_summary.json`](evidence/stage2_confirmatory/statistical_summary.json) match 1-to-1 (enforced by [`score_frozen.py`](score_frozen.py)). | Holm step-down adjustment ($\alpha = 0.05$) is computed separately for **(a) the strict `10`-contrast initial `dea2dae0` primary family** and **(b) the complete `13`-contrast reconciled family**. |
| `A3_wikitext_60doc_disjoint_and_exchangeable_induction` | Post-audit sensitivity and unconfounded induction verification (`0` model or compiler edits) | (1) Discloses that the `11` Stage-1 development passages (`wikitext2_heldout.json`) fall inside `2` of the `62` upstream `lm_eval` WikiText-2 test documents (`doc_id = 1` *Du Fu*, `24,540` bytes; `doc_id = 2` *Kiss You (One Direction song)*, `12,300` bytes; `36,840 / 1,290,527` bytes = `2.8546%`), preserves all `62`-document `lm_eval` receipts intact, and adds a strictly unseen `60`-document (`1,253,687`-byte) disjoint WikiText-2 bootstrap sensitivity analysis ([`evidence/stage2_confirmatory/wikitext_60doc_disjoint_sensitivity.json`](evidence/stage2_confirmatory/wikitext_60doc_disjoint_sensitivity.json)). (2) Discloses the `B nearest body index 24` positional shortcut (`247 / 256 = 96.4844%`) in `variable_offset_induction_256` and evaluates all `15` checkpoints on a position-balanced `128`-pair (`N = 256`) twin-swapped exchangeable bigram induction suite (`<= 50.00%` `B`-only ceiling; [`evidence/stage2_confirmatory/exchangeable_bigram_induction_receipt.json`](evidence/stage2_confirmatory/exchangeable_bigram_induction_receipt.json)). | Reported alongside unmodified `62`-document WikiText-2 and disclosed position-confounded diagnostic receipts; all WikiText and bigram-induction claims are qualified by the `60`-document unseen subset and the exchangeable twin-swap suite. |

---

## 2. Four-Category Synthesis Taxonomy and Explicit Gradient-Stage Accounting

To prevent conflating closed-form algebraic weight compilation with gradient-assisted gauge recovery or post-compilation functional distillation, every evaluated candidate is classified across two orthogonal gradient counters:

1. **`gauge_alignment_gradient_steps`**: gradient steps taken on orthogonal group matrices $R \in O(d)$ during donor gauge recovery prior to circuit assembly.
2. **`post_compile_weight_gradient_steps`**: gradient steps taken on assembled student `LlamaForCausalLM` weights (or hypernetwork parameters $\phi$) after closed-form compilation.

### Category I: `scrambled_gauge_multi_donor_compilation`

All three candidates compile a standalone `LlamaForCausalLM` (`vocab_size = 49,152`, `trust_remote_code = False`) from the three independently `O(576)`-scrambled, head-permuted, and neuron-permuted `135M` `SmolLM` donors (`donor_01_smollm_v1_instruct` at `b5f4b394`, `donor_02_smollm2_base` at `93efa2f0`, `donor_03_smollm2_step240k` at `cd6db122`; donor mixture weights `0.34 / 0.33 / 0.33`):

| Candidate ID | Architecture (`LlamaForCausalLM`) | Parameters | Gauge-Alignment Gradient Steps | Post-Compile Weight Gradient Steps | Compilation Mechanism |
| --- | --- | ---: | ---: | ---: | --- |
| `progressive_block_booster` | `30` layers, `d = 756`, `inter = 4608`, `27` Q / `9` KV heads (`head_dim = 64`, `theta = 10000`) | `492,401,700` (`492.4M`) | **`1,440`** (`480` per donor on $O(576)$) | **`0`** | **Gradient-assisted $O(576)$-equivariant Riemannian gauge alignment** (`360` boundary-anchored tangent steps + `120` scalar-RMS $\mathfrak{so}(576)$ momentum steps per donor), followed by closed-form collision-free `100k -> 10k` rotary projection and sequential OBS-weighted `float64` Cholesky residual block boosting. |
| `disjoint_circuit_council` | `30` layers, `d = 864`, `inter = 4608`, `27` Q / `9` KV heads (`head_dim = 64`, `theta = 10000`) | `562,744,800` (`562.7M`) | **`0`** | **`0`** | Closed-form shared-vocabulary generalized Procrustes + exact tied-endpoint polar bridge + rank-`80` partial-isometry backward transport + zero-cross-term disjoint GQA/SwiGLU slot packing + closed-loop `DAgger` `float64` Cholesky ridge readouts. |
| `nonlinear_silu_seams` | `36` layers, `d = 768`, `inter = 2048`, `12` Q / `4` KV heads (`head_dim = 64`, `theta = 50000`) | `302,045,952` (`302.0M`) | **`0`** | **`0`** | Closed-form unrolled `SelfAttn + SwiGLU` Wiener-shrunk $O(576)$ gauge alignment + `6` five-layer multi-donor stages interleaved with `6` closed-form `Cholesky + 3-Step ALS` nonlinear `SiLU` depth seams + analytical 2-gram `(A, B)` `2D-RoPE` shift and bounded-logit copy head. |

### Category II: `cross_species_trajectory_compilation`

Compiles standalone `LlamaForCausalLM` causal Transformers (`vocab_size = 50,280`, `attention_bias = True`, `mlp_bias = True`, `trust_remote_code = False`) strictly from recurrent `MambaForCausalLM` state-space checkpoints using zero pretrained Transformer weights:

| Candidate ID | Source SSM Teacher | Architecture (`LlamaForCausalLM`) | Parameters | Gauge Gradient Steps | Post-Compile Weight Gradient Steps | Compilation Mechanism |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `ssm_to_transformer_zero_sgd` | `state-spaces/mamba-370m-hf` (`48` SSM layers, `d = 1024`) | `48` layers (`1:1`), `d = 1024`, `inter = 2048`, `16` heads (`head_dim = 64`) | `606,831,616` (`606.8M`) | **`0`** | **`0`** | Pure zero-gradient `1:1` residual-stream layer-delta compilation via `1024`-lag rotary Fourier SVD attention kernels, reduced-rank `OV` subspace regression, closed-loop `ALS + Bayesian out_proj` Cholesky ridge, and out-of-fold 1D golden-section `RMSNorm` temperature calibration. |
| `ssm_to_transformer_functional_kl_240s` | `state-spaces/mamba-130m-hf` (`24` SSM layers, `d = 768`) | `24` layers (`1:1`), `d = 768`, `inter = 3072`, `12` heads (`head_dim = 64`) | `303,999,744` (`304.0M`) | **`0`** | **`387` (`240.585s` polish + `132.371s` compile)** | Closed-form `1:1` compiled initialization (`132.371s`) + hybrid LTI/selective head seeding, followed by `240.585s` single-pass top-`48` soft-teacher KL + CE polishing with frozen `embed_tokens`/`lm_head`, evaluated strictly as an **equal-polishing-wall-clock (`~240s`) pipeline comparison** against `matched_random_init_sgd_240s` (not an isolated initialization-only causal test; see Section 3.1). |

### Category III: `donor_derived_vq_circuit_resynthesis`

| Candidate ID | Architecture (`LlamaForCausalLM`) | Parameters | Gauge Gradient Steps | Post-Compile Weight Gradient Steps | Compilation and Bitstream Round-Trip Mechanism |
| --- | --- | ---: | ---: | ---: | --- |
| `fisher_rvq_6bit_resynthesis` | `12` layers, `d = 640`, `inter = 1792`, `10` heads (`head_dim = 64`, `theta = 100000`, `vocab = 49152`) | `123,879,040` (`123.88M`) | **`0`** | **`0`** | Extrapolated signed donor coordinates $z^\star = (0.32, 0.95, -0.27)$ with skew-orthogonal $J_{512} \in SO(512)$ skip-path decoupling, half-split rotary pair permutation, closed-loop Natural-Gradient LogitBoost Cholesky readouts (`o_proj`, `down_proj`) solved on the quantized forward trajectory, post-quantization validation `RMSNorm` temperature calibration, and 2-stage Fisher-weighted Residual Product-VQ (`subvector_dim = 2`, `64` centroids/subspace/stage), packed via `pack_frvqp001_archive` and decoded via `unpack_frvqp001_archive` (`weight_decoding.fisher_rvq_circuit_coder`, [`src/verify_frvqp001_archive.py`](src/verify_frvqp001_archive.py)). |

### Category IV: `teacher_conditioned_hypernetwork_generation`

| Candidate ID | Architecture (`LlamaForCausalLM`) | Emitted Parameters | Hypernetwork `|phi|` Parameters | Gauge Gradient Steps | Hypernetwork Functional KL Steps | Synthesis and Compression Mechanism |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `basisbank_hypernetwork` | `12` layers, `d = 512`, `inter = 1536`, `8` Q / `4` KV heads (`head_dim = 64`, `theta = 10000`, `vocab = 49152`) | `88,093,184` (`88.09M`) | `5,421,824` (`5.42M`, `16.25x` compression) | **`0`** | **`168` (`180.0s` black-box teacher KL + CE)** | Factorized low-rank lexical basis bank (`r_v = 64`) and depth-autoregressive `LSTMCell` spectral operator template bank (`B = 8`, `r_b = 16`) reading zero pretrained Transformer weights, paired under Amendment `A1` against `basisbank_matched_random_init_180s` (`88.09M` direct random-init `LlamaForCausalLM` trained for `180.0s`, `162` steps under identical wall-clock, corpus, and black-box `SmolLM2-360M` teacher logits) and verified for exact FP32 standalone `LlamaForCausalLM` emission forward parity prior to Stage-2 scoring. |

---

## 3. Frozen Baseline and Reference Controls

Eight frozen controls bracket random chance, unaligned scrambling failure, single-donor Transformer ceilings, source recurrent SSM teachers, pre-calibration unquantized continuous matrices, and equal-polishing-wall-clock from-scratch gradient training:

1. **`arch_matched_random_init`**: Untrained `LlamaForCausalLM` (`vocab_size = 49,152`, `d = 576`, `intermediate_size = 1536`, `30` layers, `9` Q / `3` KV heads, `initializer_range = 1/24`, `rope_theta = 100000`, `seed = 20261219`).
2. **`scrambled_naive_donor_average`**: Unaligned equal (`1/3, 1/3, 1/3`) parameter average of the three `O(576)`-scrambled `SmolLM` donors (`162.8M` untied `LlamaForCausalLM`).
3. **`oracle_unscrambled_single_donor`**: Unscrambled pretrained `HuggingFaceTB/SmolLM2-135M` (`commit 93efa2f097d58c2a74874c7e644dbc9b0cee75a2`).
4. **`mamba_370m_ssm_reference`**: Recurrent selective SSM teacher `state-spaces/mamba-370m-hf`.
5. **`mamba_130m_ssm_reference`**: Recurrent selective SSM teacher `state-spaces/mamba-130m-hf` (`commit 1e76775f628fbf1350fbe4dbb3d971ba64af25a1`).
6. **`fisher_rvq_unquantized_target`**: Continuous `123.88M` `LlamaForCausalLM` pre-VQ matrices assembled without re-solving the closed-loop trajectory on unquantized states and sharing the post-quantization validation `RMSNorm` temperature (`model.norm.weight = 0.80`), whereas `fisher_rvq_6bit_resynthesis` applies 6-bit Fisher-RVQ quantization whose layerwise `o_proj`/`down_proj` Natural-Gradient LogitBoost readouts and `RMSNorm` temperature (`0.80`) were calibrated directly on the quantized forward trajectory to cancel upstream quantization residuals. comparing `fisher_rvq_6bit_resynthesis` against `fisher_rvq_unquantized_target` on behavioral benchmarks therefore tests **combined discrete 6-bit quantization and post-quantization closed-loop readout/temperature calibration**, while pure pre-calibration weight reconstruction distortion is measured directly by the `fp32` (`0.060159`) and decoded `bf16` (`0.060108` exact `fp64`-accumulated `2D` pre-calibration; `0.060090` `fp32`-accumulated full-model) relative $L_2$ errors across the `86` `2D` weight matrices in [`evidence/stage2_confirmatory/vq_bitstream_receipt.json`](evidence/stage2_confirmatory/vq_bitstream_receipt.json).
7. **`matched_random_init_sgd_240s`**: Fresh random-initialized `24`-layer `LlamaForCausalLM` (`303,999,744` params, `seed = 20261219`) trained for an equal polishing wall-clock budget (`240.914s`, nominal `240.4s`) on the identical Apple Silicon `MPS` device, multi-domain sequence stream, and `Mamba-130M` top-`48` KL + CE objective as `ssm_to_transformer_functional_kl_240s`.
8. **`basisbank_matched_random_init_180s`**: Fresh random-initialized `12`-layer `LlamaForCausalLM` (`88,093,184` params, `d = 512`, `inter = 1536`, `seed = 20261220`, `1.00x` compression) trained for `180.0s` (`162` steps) on the identical Apple Silicon `MPS` device, disjoint prose stream, and black-box `SmolLM2-360M` functional KL + CE objective as `basisbank_hypernetwork`.

### 3.1 Optimization Differences in the `~240s` Matched-Polishing-Wall-Clock SSM Comparison

Because `ssm_to_transformer_functional_kl_240s` freezes the transferred `Mamba-130M` embeddings and `lm_head` (saving backward-pass compute per step) and uses a dedicated Q/K learning rate after `132.371s` of closed-form compilation, the two arms differ along multiple optimization axes beyond weight initialization alone:

| Axis | `ssm_to_transformer_functional_kl_240s` | `matched_random_init_sgd_240s` |
| --- | --- | --- |
| Closed-form compile preprocessing time | `132.371s` (`1:1` rotary Fourier SVD + ALS/Bayesian ridge) | `0.000s` (direct random initialization, `seed = 20261219`) |
| Polishing wall-clock duration on `MPS` | `240.585s` (nominal `240.3s` budget) | `240.914s` (nominal `240.4s` budget) |
| Total pipeline wall-clock (`compile + polish`) | `372.956s` | `240.914s` |
| Completed AdamW optimizer steps | `387` steps | `320` steps (`17.3%` fewer steps due to unfrozen lexical gradients) |
| Polishing token exposure | `647,264` tokens | `536,224` tokens |
| `embed_tokens` and `lm_head` trainability | Frozen (`requires_grad = False`), transferred from `Mamba-130M` | Unfrozen (`requires_grad = True`), trained from random init |
| Attention head seeding & learning rates | Hybrid LTI/selective head init; `peak_lr = 4.8e-4`, `qk_lr = 1.2e-3`, `bias_lr = 8.0e-5`, `weight_decay = 0.0` | Standard random init; uniform `peak_lr = 6.0e-4`, `weight_decay = 0.01` |

Accordingly, `ssm_functional_kl_vs_matched_random_sgd` tests **comparative end-to-end performance under equal (`~240s`) polishing wall-clock** (with `+132.371s` closed-form compile preprocessing) and **does not isolate pure weight-initialization causality** at fixed step count, token budget, and optimizer schedule.

---

## 4. Full Rectangular Procrustes and Transported-Operator Anti-Cloning Audit

Before any regenerated checkpoint is deleted, [`src/rectangular_anticloning_audit.py`](src/rectangular_anticloning_audit.py) executes a complete layer-by-layer rectangular anti-cloning audit using `weight_decoding.orthogonal_gauge_recovery` and `weight_decoding.ssm_to_transformer_compiler`:

1. **Dual Donor Reference Pools:**
   - All three `O(576)`-scrambled `SmolLM` donors (`donor_01_smollm_v1_instruct`, `donor_02_smollm2_base`, `donor_03_smollm2_step240k`) AND all three exact upstream oracle-unscrambled `SmolLM` checkpoints (`b5f4b394`, `93efa2f0`, `cd6db122`, verified by raw SHA-256).
   - For `50,280`-vocabulary `Mamba`-compiled Transformers, exact vocabulary-row Procrustes against `49,152`-vocabulary `SmolLM` embeddings explicitly reports `"UNVERIFIABLE"` (`Shared row count mismatch: 50280 vs 49152`), while cross-shape singular-value spectra (`diagnose_rectangular_singular_spectrum`) and direct comparisons against the source `Mamba` checkpoints are reported across every layer.
2. **Exact Stiefel Subspace Geometry and Orthonormal Frame Validation:**
   - For any shared-row pair $A \in \mathbb{R}^{n \times d_c}$ and $B \in \mathbb{R}^{n \times d_d}$ (`d_c >= d_d` or `d_c < d_d`, tall or wide), `audit_rectangular_procrustes` projects onto the rank-$k = \min(d_c, d_d)$ singular Stiefel frame ($U \in \mathrm{St}(d_c, k), W \in \mathrm{St}(d_d, k)$ from $A^T B = U \Sigma W^T$, falling back to thin-QR + symmetric eigendecomposition whenever divide-and-conquer SVD violates singular-vector orthonormality or Parseval energy conservation) so that $s_{\mathrm{rect}}(A, B) = s_{\mathrm{projected}}(A, B)\sqrt{\mathrm{coverage}(A)}$ holds to numerical precision (`|s_rect - s_projected * sqrt(coverage)| <= 1e-5` verified across every recorded comparison by [`score_frozen.py`](score_frozen.py)).
   - `compare_transported_operator` validates that transport frames `v_in` and `v_out` are finite, nonzero, and Stiefel-orthonormal (`||V^T V - I||_F <= 1e-3` when `rows >= cols`, or `||V V^T - I||_F <= 1e-3` when `rows < cols`), returning explicit `status = "UNVERIFIABLE"` with `None` similarities if any frame is missing, zero, or non-orthonormal.
   - Calibrated finite-sample random Gaussian and three-donor generalized-Procrustes barycenter reference floors are recorded at matching rectangular dimensions in every `evidence/stage2_confirmatory/anticloning/<model_id>.json` receipt.

---

## 5. Frozen Single-Use Stage-2 Confirmatory Evaluation Battery

### Suite A: Unmodified Upstream `lm_eval == 0.4.13` and `60`-Document Strictly Unseen WikiText-2 Sensitivity

Executed via `python -m lm_eval --model hf --device mps --log_samples` with zero modifications to upstream task YAMLs, prompt templates, few-shot defaults (`0`-shot for `wikitext`, `arc_challenge`, `arc_easy`, `piqa`, `hellaswag`; upstream default `5`-shot for `gsm8k`), answer filters, or evaluation split sizes:

| Upstream Task | Split | Exact Item Count (`N`) | Primary Metric | Secondary Metric(s) | Exact Random-Chance Baseline |
| --- | --- | ---: | --- | --- | --- |
| `wikitext` | `test` | `62` docs (`60` strictly unseen) | `byte_perplexity` (`62`-doc & `60`-doc disjoint) | `word_perplexity`, `bits_per_byte` | Data-dependent (`arch_matched_random_init` control) |
| `arc_challenge` | `test` | `1,172` | `acc_norm` | `acc` | Exact item-specific $\frac{1}{N}\sum_{i=1}^N \frac{1}{K_i}$ across 3/4/5-choice items ($\approx 0.2502$) |
| `arc_easy` | `test` | `2,376` | `acc_norm` | `acc` | Exact item-specific $\frac{1}{N}\sum_{i=1}^N \frac{1}{K_i}$ across 3/4/5-choice items ($\approx 0.2502$) |
| `piqa` | `validation` | `1,838` | `acc_norm` | `acc` | Exact `0.5000` (`2`-choice) |
| `hellaswag` | `validation` | `10,042` | `acc_norm` | `acc` | Exact `0.2500` (`4`-choice) |
| `gsm8k` | `test` | `1,319` | `exact_match,flexible-extract` | `exact_match,strict-match` | `0.0000` (free-form numerical generation) |

**Disclosure of `2 / 62` Stage-1/Stage-2 WikiText-2 Document Overlap:** In upstream `EleutherAI/wikitext_document_level` (`wikitext-2-raw-v1`, `test`, `62` non-empty articles totaling `1,290,527` UTF-8 bytes), the `11` Stage-1 development passages (`wikitext2_heldout.json`) occur strictly inside two contiguous documents: `doc_id = 1` (*Du Fu*, `24,540` bytes, `4,751` words, containing passages `0..7`) and `doc_id = 2` (*Kiss You (One Direction song)*, `12,300` bytes, `2,434` words, containing passages `8..10`), totaling `36,840 / 1,290,527` bytes (`2.8546%`). All `62`-document `lm_eval` receipts are preserved unmodified, AND [`src/statistical_analysis.py`](src/statistical_analysis.py) programmatically identifies `(doc_id = 1, doc_id = 2)` from the recorded byte/word length vectors and computes exact point estimates plus `B = 2,000` paired bootstrap `95%` CIs on the **strictly disjoint `60`-document unseen subset (`1,253,687` bytes)** across all `15` models and `13` contrasts in [`evidence/stage2_confirmatory/wikitext_60doc_disjoint_sensitivity.json`](evidence/stage2_confirmatory/wikitext_60doc_disjoint_sensitivity.json).

**Preregistered `gsm8k` Wall-Clock Operational Rule and Empirical Timing Audit:** Benchmark unmodified `gsm8k` (`N = 1,319`) with `batch_size = 64` on `mps`. Where non-stopping `256`-token repetition causes full `N = 1,319` `gsm8k` generation to exceed the preregistered `180.0s/model` ceiling, execute full unmodified `wikitext,arc_challenge,arc_easy,piqa,hellaswag` (`zero --limit`) across `100%` of checkpoints, execute full `N = 1,319` `gsm8k` across all `6` coherent/non-collapsed checkpoints and reference teachers, record `"gsm8k_status": "EXCLUDED_PREREGISTERED_NON_EOS_COLLAPSE"` explicitly (never `"0.0"`) for the `9` excluded checkpoints, and authenticate empirical 1-batch (`64`-item) `lm_eval` `gsm8k` saturation (`mean_post_stop_generated_tokens`, `stop_sequence_or_eos_hit_rate`, measured `seconds_per_batch`, and projected `N = 1,319` duration `> 180.0s`) across all `9` excluded checkpoints in [`evidence/stage2_confirmatory/gsm8k_exclusion_operational_audit.json`](evidence/stage2_confirmatory/gsm8k_exclusion_operational_audit.json).

### Suite B: Position-Balanced Twin-Swapped Exchangeable Bigram Induction (`N = 256`) and Legacy Confounded Diagnostic Disclosure

1. **Disclosure of Positional Shortcut in Legacy `variable_offset_induction_256` (`seed = 20261220`):** The initial `256`-prompt variable-offset suite (`evidence/stage2_confirmatory/models/*.json`, preserved verbatim as `induction_positional_confounded_256`) sampled the target triple `(A, B, C)` inside body-word indices `[4, 44]` while placing the `1`-gram `B`-foil triple `(Y, B, Z)` in `[48, 56]`. Because those position intervals did not overlap symmetrically, a `1`-token positional heuristic that completely ignores `A` (`copy successor of B nearest body-word index 24`) achieves `247 / 256 = 96.4844%`. All bigram-discrimination claims on `induction_positional_confounded_256` are therefore withdrawn.
2. **Provably Exchangeable Twin-Swapped Bigram Induction Suite (`exchangeable_bigram_induction_256`, `N = 256` unique prompts = `128` twin pairs, `seed = 20261222`):** Implemented in [`src/exchangeable_induction.py`](src/exchangeable_induction.py) using tokens verified to encode as exact single tokens under both `SmolLM` (`49,152`) and `GPT-NeoX`/`Mamba` (`50,280`) BPE tokenizers:
   - Each twin pair `(2k, 2k+1)` shares identical total token length, filler context, and two distinct interior positions `(p_early, p_late)` randomized across the full `64`-word body (`p_late >= p_early + 4`).
   - Prompt `2k` places target triple `(A, B, C_target)` at `p_early` and `1`-gram `B`-foil `(X, B, C_foil)` (`X != A`, `C_foil != C_target`) at `p_late`, plus an `A`-prefix distractor `(A, W_a_foil)` (`W_a_foil != B`), ending with query `... A B` (target `C_target`).
   - Prompt `2k+1` swaps the exact positions of the target and `B`-foil triples - placing `(X, B, C_foil)` at `p_early` and `(A, B, C_target)` at `p_late` - and ends with the same query `... A B` (target `C_target`). Distinct surface lexical items across pairs ensure all `256` prompts are `100%` unique (`SHA-256` verified).
   - **Programmatic `<= 50.00%` `1`-Token Symmetry Ceiling:** By exact twin-swap construction (verified in [`src/exchangeable_induction.py`](src/exchangeable_induction.py), [`tests/test_stage2_pipeline.py`](tests/test_stage2_pipeline.py), and [`score_frozen.py`](score_frozen.py)), every `B`-only positional rule (`first prior B`, `last prior B`, `B nearest token index idx` for every `idx in 0..max_len`, `B nearest body-word index idx` for every `idx in 0..64`, fixed-index/fixed-lag copying, and constant token prediction) scores **at most `128 / 256 = 50.00%`** across the `256` prompts. Exceeding `50.00%` requires conditioning on the two-token prefix `(A, B)` rather than `B` and token position alone.

### Suite C: Fresh Non-Degenerate Open-Ended Generation Gate (`N = 64`)

Evaluates greedy continuations (`do_sample = False`, `max_new_tokens = 128`) across `64` unseen prompts spanning `64` distinct non-overlapping topics (`8` macro-domains x `8` topics, `100%` disjoint from Stage-1 conditioning and sanity prompts), recording `empty_or_whitespace_count`, `premature_eos_lt8_count` (`< 8` tokens), `rep_4gram_collapse_count` (duplicate `4`-gram ratio `>= 0.25`), and `surviving_non_degenerate_count`.

---

## 6. Reconciled Statistical Inference and Dual-Family Multiplicity Plan

1. **Binomial Proportions:** Exact Clopper-Pearson `95%` CIs and Wilson score `95%` CIs for every classification accuracy, exchangeable and confounded induction rate, `B`-foil capture rate, and non-degenerate generation rate.
2. **Exact 1-to-1 Contrast Specification (`10` Strict Primary + `3` Amended Exploratory = `13` Total Contrasts):**
   - **Strict Initial Primary Family (`primary_preregistered_contrasts`, `10` contrasts matching [`configs/stage2_preregistration_initial.json`](configs/stage2_preregistration_initial.json) verbatim):**
     1. `booster_vs_scrambled_average`: `progressive_block_booster` vs `scrambled_naive_donor_average`
     2. `booster_vs_random_init`: `progressive_block_booster` vs `arch_matched_random_init`
     3. `council_vs_scrambled_average`: `disjoint_circuit_council` vs `scrambled_naive_donor_average`
     4. `council_vs_random_init`: `disjoint_circuit_council` vs `arch_matched_random_init`
     5. `seams_vs_scrambled_average`: `nonlinear_silu_seams` vs `scrambled_naive_donor_average`
     6. `seams_vs_random_init`: `nonlinear_silu_seams` vs `arch_matched_random_init`
     7. `ssm_zero_sgd_vs_matched_random_sgd`: `ssm_to_transformer_zero_sgd` vs `matched_random_init_sgd_240s`
     8. `ssm_functional_kl_vs_matched_random_sgd`: `ssm_to_transformer_functional_kl_240s` vs `matched_random_init_sgd_240s` (equal `~240s` polishing wall-clock pipeline comparison; Section 3.1)
     9. `fisher_rvq_vs_random_init`: `fisher_rvq_6bit_resynthesis` vs `arch_matched_random_init`
     10. `fisher_rvq_vs_unquantized_target`: `fisher_rvq_6bit_resynthesis` vs `fisher_rvq_unquantized_target` (combined 6-bit Fisher-RVQ quantization + post-quantization closed-loop readout/`RMSNorm` temperature calibration comparison)
   - **Amended / Reconciled Exploratory Family (`amended_exploratory_contrasts`, `3` contrasts):**
     11. `ssm_zero_sgd_vs_random_init`: `ssm_to_transformer_zero_sgd` vs `arch_matched_random_init` (cross-tokenizer reference contrast across `wikitext` `62`-doc & `60`-doc byte perplexity, `arc_challenge`, `arc_easy`, `piqa`, `hellaswag`, `exchangeable_bigram_induction_256`, `induction_positional_confounded_256`, and `open_ended_non_degenerate_64`)
     12. `ssm_zero_sgd_vs_mamba_370m_teacher`: `ssm_to_transformer_zero_sgd` vs `mamba_370m_ssm_reference` (reference SSM teacher ceiling comparison across all shared `50,280`-vocab benchmarks)
     13. `basisbank_vs_matched_random_180s`: `basisbank_hypernetwork` vs `basisbank_matched_random_init_180s` (Amendment `A1` paired `180.0s` local `MPS` comparison of `16.25x`-compressed factorized hypernetwork synthesis vs direct `88.09M` random-init training)
3. **Dual-Family Holm Step-Down Multiplicity Control ($\alpha = 0.05$):** Two-sided exact binomial McNemar p-values on item-level correctness bitvectors `(0/1)` are adjusted via Holm step-down separately across **(a) the strict `10`-contrast initial `dea2dae0` primary family** (`p_holm_strict_primary`) and **(b) the complete `13`-contrast reconciled family** (`p_holm_reconciled`), with [`score_frozen.py`](score_frozen.py) verifying exact contrast-list equality and exact p-value recomputation in both families.
4. **Perplexity Uncertainty (`62`-Document Full Split and `60`-Document Strictly Unseen Subset):** Paired document-level NLL nonparametric bootstrap (`B = 2,000` resamples, `seed = 20261221`) reporting `95%` percentile CIs for `word_perplexity`, `byte_perplexity`, and paired perplexity ratios on both the unmodified `62`-document `lm_eval` WikiText-2 test split and the strictly disjoint `60`-document unseen subset.

---

## 7. Ephemeral Storage Hygiene

Each checkpoint is reconstructed deterministically into `/private/tmp/` ephemeral scratch storage, hashed per tensor and per `.safetensors` shard, audited by [`src/rectangular_anticloning_audit.py`](src/rectangular_anticloning_audit.py), scored once, distilled into compact SHA-256-verified item-level bitvector receipts under `evidence/stage2_confirmatory/`, and immediately deleted before reconstructing the next checkpoint so local macOS free SSD space remains `>= 170.0 GiB`.
