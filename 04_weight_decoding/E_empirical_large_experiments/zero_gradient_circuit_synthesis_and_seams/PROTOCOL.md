# Stage-2 Confirmatory Protocol: Zero-Gradient Circuit Synthesis, Nonlinear Depth Seams, Cross-Species Trajectory Compilation, and Packed VQ Resynthesis

## 1. Scope and Single-Use Confirmatory Lock

This protocol preregisters the frozen Stage-2 confirmatory evaluation, full rectangular Stiefel anti-cloning audit, packed residual vector-quantized (RVQ) bitstream round-trip verification, and item-level statistical testing plan prior to executing any Stage-2 benchmark score.

All candidate architectures, hyperparameters, conditioning corpora, random seeds, and donor weights are frozen prior to this commit. Stage-2 results exert zero feedback on any compiler, hyperparameter, codebook, or checkpoint selection rule. All null findings, repetition failure modes, subspace cloning scores, and below-teacher deficits are preserved and reported verbatim.

---

## 2. Four-Category Synthesis Taxonomy and Explicit Gradient-Stage Accounting

To prevent conflating closed-form algebraic weight compilation with gradient-assisted gauge recovery or post-compilation functional distillation, every evaluated candidate is classified across two orthogonal gradient counters:

1. **`gauge_alignment_gradient_steps`**: gradient steps taken on orthogonal group matrices $R \in O(d)$ during donor gauge recovery prior to circuit assembly.
2. **`post_compile_weight_gradient_steps`**: gradient steps taken on assembled student `LlamaForCausalLM` weights after closed-form compilation.

### Category I: `scrambled_gauge_multi_donor_compilation`

All three candidates compile a standalone `LlamaForCausalLM` (`vocab_size = 49,152`, `trust_remote_code = False`) from the three independently `O(576)`-scrambled, head-permuted, and neuron-permuted `135M` `SmolLM` donors (`donor_01_smollm_v1_instruct` at `b5f4b394`, `donor_02_smollm2_base` at `93efa2f0`, `donor_03_smollm2_step240k` at `cd6db122`; donor mixture weights `0.34 / 0.33 / 0.33`):

| Candidate ID | Architecture (`LlamaForCausalLM`) | Parameters | Gauge-Alignment Gradient Steps | Post-Compile Weight Gradient Steps | Compilation Mechanism |
| --- | --- | ---: | ---: | ---: | --- |
| `progressive_block_booster` | `30` layers, `d = 756`, `inter = 4608`, `27` Q / `9` KV heads (`head_dim = 64`, `theta = 10000`) | `492,390,912` (`492.4M`) | **`1,440`** (`480` per donor on $O(576)$) | **`0`** | **Gradient-assisted $O(576)$-equivariant Riemannian gauge alignment** (`360` boundary-anchored tangent steps + `120` scalar-RMS $\mathfrak{so}(576)$ momentum steps per donor), followed by closed-form collision-free `100k -> 10k` rotary projection and sequential OBS-weighted `float64` Cholesky residual block boosting. |
| `disjoint_circuit_council` | `30` layers, `d = 864`, `inter = 4608`, `27` Q / `9` KV heads (`head_dim = 64`, `theta = 10000`) | `562,679,808` (`562.7M`) | **`0`** | **`0`** | Closed-form shared-vocabulary generalized Procrustes + exact tied-endpoint polar bridge + rank-`80` partial-isometry backward transport + zero-cross-term disjoint GQA/SwiGLU slot packing + closed-loop `DAgger` `float64` Cholesky ridge readouts. |
| `nonlinear_silu_seams` | `36` layers, `d = 768`, `inter = 2048`, `12` Q / `4` KV heads (`head_dim = 64`, `theta = 50000`) | `302,045,952` (`302.0M`) | **`0`** | **`0`** | Closed-form unrolled `SelfAttn + SwiGLU` Wiener-shrunk $O(576)$ gauge alignment + `6` five-layer multi-donor stages interleaved with `6` closed-form `Cholesky + 3-Step ALS` nonlinear `SiLU` depth seams + analytical 2-gram `(A, B)` `2D-RoPE` shift and bounded-logit copy head. |

### Category II: `cross_species_trajectory_compilation`

Compiles standalone `LlamaForCausalLM` causal Transformers (`vocab_size = 50,280`, `attention_bias = True`, `mlp_bias = True`, `trust_remote_code = False`) strictly from recurrent `MambaForCausalLM` state-space checkpoints using zero pretrained Transformer weights:

| Candidate ID | Source SSM Teacher | Architecture (`LlamaForCausalLM`) | Parameters | Gauge Gradient Steps | Post-Compile Weight Gradient Steps | Compilation Mechanism |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `ssm_to_transformer_zero_sgd` | `state-spaces/mamba-370m-hf` (`48` SSM layers, `d = 1024`) | `48` layers (`1:1`), `d = 1024`, `inter = 2048`, `16` heads (`head_dim = 64`) | `606,831,616` (`606.8M`) | **`0`** | **`0`** | Pure zero-gradient `1:1` residual-stream layer-delta compilation via `1024`-lag rotary Fourier SVD attention kernels, reduced-rank `OV` subspace regression, closed-loop `ALS + Bayesian out_proj` Cholesky ridge, and out-of-fold 1D golden-section `RMSNorm` temperature calibration. |
| `ssm_to_transformer_functional_kl_240s` | `state-spaces/mamba-130m-hf` (`24` SSM layers, `d = 768`) | `24` layers (`1:1`), `d = 768`, `inter = 3072`, `12` heads (`head_dim = 64`) | `303,999,744` (`304.0M`; `~310M` class) | **`0`** | **`>0` (`240.3s` single-pass teacher KL)** | Closed-form `1:1` compiled initialization followed by `240.3s` wall-clock-bounded single-pass top-`48` soft-teacher KL + next-token CE functional calibration (frozen embeddings and `lm_head`), paired directly against `matched_random_init_sgd_240s`. |

### Category III: `donor_derived_vq_circuit_resynthesis`

| Candidate ID | Architecture (`LlamaForCausalLM`) | Parameters | Gauge Gradient Steps | Post-Compile Weight Gradient Steps | Compilation and Bitstream Round-Trip Mechanism |
| --- | --- | ---: | ---: | ---: | --- |
| `fisher_rvq_6bit_resynthesis` | `12` layers, `d = 640`, `inter = 1792`, `10` heads (`head_dim = 64`, `theta = 100000`, `vocab = 49152`) | `123,879,040` (`123.88M`) | **`0`** | **`0`** | Extrapolated signed donor coordinates $z^\star = (0.32, 0.95, -0.27)$ with skew-orthogonal $J_{512} \in SO(512)$ skip-path decoupling, half-split rotary pair permutation, closed-loop Natural-Gradient LogitBoost Cholesky readouts, and 2-stage Fisher-weighted Residual Product-VQ (`subvector_dim = 2`, `64` centroids/subspace/stage), serialized to a physical packed binary bitstream (`encode -> bytes -> decode`) and evaluated strictly from decoded bytes against `fisher_rvq_unquantized_target`. |

### Category IV: `teacher_conditioned_hypernetwork_generation`

| Candidate ID | Architecture (`LlamaForCausalLM`) | Emitted Parameters | Hypernetwork `|phi|` Parameters | Gauge Gradient Steps | Hypernetwork Functional KL Steps | Synthesis and Compression Mechanism |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `basisbank_hypernetwork` | `12` layers, `d = 512`, `inter = 1536`, `8` Q / `4` KV heads (`head_dim = 64`, `theta = 10000`, `vocab = 49152`) | `88,093,184` (`88.09M`) | `5,421,824` (`5.42M`, `16.25x` compression) | **`0`** | **`>0` (`180.0s` black-box teacher KL + CE)** | Factorized low-rank lexical basis bank (`r_v = 64`) and depth-autoregressive `LSTMCell` spectral operator template bank (`B = 8`, `r_b = 16`) reading zero pretrained Transformer weights, paired directly against `basisbank_matched_random_init_180s` (`88.09M` direct random-init `LlamaForCausalLM` trained for `180.0s` under identical wall-clock, corpus, and black-box teacher logits) and verified for exact FP32 standalone `LlamaForCausalLM` emission forward parity prior to Stage-2 scoring. |

---

## 3. Frozen Baseline and Reference Controls

Seven primary controls plus the BasisBank matched-wall-clock direct random-init control (`8` controls total) bracket random chance, unaligned scrambling failure, single-donor Transformer ceilings, source recurrent SSM teachers, pre-quantization synthesis targets, and matched-wall-clock from-scratch gradient training:

1. **`arch_matched_random_init`**: Untrained `LlamaForCausalLM` (`vocab_size = 49,152`, `d = 576`, `intermediate_size = 1536`, `30` layers, `9` Q / `3` KV heads, `seed = 20261219`).
2. **`scrambled_naive_donor_average`**: Unaligned equal (`1/3, 1/3, 1/3`) parameter average of the three `O(576)`-scrambled `SmolLM` donors (`162.8M` untied `LlamaForCausalLM`).
3. **`oracle_unscrambled_single_donor`**: Unscrambled pretrained `HuggingFaceTB/SmolLM2-135M` (`commit 93efa2f097d58c2a74874c7e644dbc9b0cee75a2`).
4. **`mamba_370m_ssm_reference`**: Recurrent selective SSM teacher `state-spaces/mamba-370m-hf`.
5. **`mamba_130m_ssm_reference`**: Recurrent selective SSM teacher `state-spaces/mamba-130m-hf` (`commit 1e76775f628fbf1350fbe4dbb3d971ba64af25a1`).
6. **`fisher_rvq_unquantized_target`**: Exact continuous synthesized `123.88M` `LlamaForCausalLM` target matrices prior to 6-bit Fisher-RVQ quantization (isolating pure discrete codebook rate-distortion cost).
7. **`matched_random_init_sgd_240s`**: Fresh random-initialized `24`-layer `LlamaForCausalLM` (`303,999,744` params, `seed = 20261219`) trained for `240.4s` on the identical device, multi-domain sequence stream, and Mamba-130M top-`48` KL + CE objective as `ssm_to_transformer_functional_kl_240s`.
8. **`basisbank_matched_random_init_180s`**: Fresh random-initialized `12`-layer `LlamaForCausalLM` (`88,093,184` params, `d = 512`, `inter = 1536`, `seed = 20261220`, `1.00x` compression) trained for `180.0s` on the identical device, disjoint prose stream, and black-box `SmolLM2-360M` functional KL + CE objective as `basisbank_hypernetwork`.

---

## 4. Full Rectangular Procrustes and Transported-Operator Anti-Cloning Audit

Before any regenerated checkpoint in `/private/tmp/muat-stage2-ckpt/current/` is deleted, `src/rectangular_anticloning_audit.py` executes a complete layer-by-layer rectangular anti-cloning audit using `weight_decoding.orthogonal_gauge_recovery` and `weight_decoding.ssm_to_transformer_compiler`:

1. **Dual Donor Reference Pools:**
   - All three `O(576)`-scrambled `SmolLM` donors (`donor_01_smollm_v1_instruct`, `donor_02_smollm2_base`, `donor_03_smollm2_step240k`) AND all three exact upstream oracle-unscrambled `SmolLM` checkpoints (`b5f4b394`, `93efa2f0`, `cd6db122`, verified by raw SHA-256).
   - For `50,280`-vocabulary `Mamba`-compiled Transformers, exact vocabulary-row Procrustes against `49,152`-vocabulary `SmolLM` embeddings explicitly reports `"UNVERIFIABLE"` (`Shared row count mismatch: 50280 vs 49152`), while cross-shape singular-value spectra (`diagnose_rectangular_singular_spectrum`) and direct comparisons against the source `Mamba` checkpoints are reported across every layer.
2. **Complete Depth and Sublayer Coverage:**
   - `embed_tokens` and `lm_head` (`[V, d_cand]` vs `[V, 576]`), reporting uncentered and row-centered full-width $s_{\mathrm{rect}}(A, B) = \|A^T B\|_* / (\|A\|_F \|B\|_F)$, candidate-to-donor Stiefel energy coverage $\|A V\|_F^2 / \|A\|_F^2$, projected similarity, and leading semantic-subspace similarity (`[:576]` for `d >= 576`; `[:512]` skew-orthogonal semantic block for `d = 640`).
   - Every candidate layer $l \in \{0, \dots, L - 1\}$ matched against its corresponding donor layer (and best-matching donor layer across all `30` donor layers for `36`-layer `nonlinear_silu_seams` and `12`-layer `fisher_rvq_6bit_resynthesis`) on `OV` (`o_proj @ v_proj_expanded`) via `compare_transported_operator` and on `MLP` (`down_proj`, `up_proj`, `gate_proj`) via transported subspace frames and singular-value spectra.
   - Calibrated finite-sample random Gaussian and Haar-scrambled mixture reference floors at matching rectangular dimensions `(V, d_cand) x (V, 576)` and `(d_cand, d_cand) x (576, 576)`.

---

## 5. Frozen Single-Use Stage-2 Confirmatory Evaluation Battery

### Suite A: Unmodified Upstream `lm_eval == 0.4.13`

Executed via `python -m lm_eval --model hf --device mps --log_samples` with zero modifications to upstream task YAMLs, prompt templates, few-shot defaults (`0`-shot for `wikitext`, `arc_challenge`, `arc_easy`, `piqa`, `hellaswag`; upstream default `5`-shot for `gsm8k`), answer filters, or evaluation split sizes:

| Upstream Task | Split | Exact Item Count (`N`) | Primary Metric | Secondary Metric(s) | Exact Random-Chance Baseline |
| --- | --- | ---: | --- | --- | --- |
| `wikitext` | `test` | `62` docs (`WikiText-2` raw) | `byte_perplexity` | `word_perplexity`, `bits_per_byte` | Data-dependent (`arch_matched_random_init` control) |
| `arc_challenge` | `test` | `1,172` | `acc_norm` | `acc` | Exact item-specific $\frac{1}{N}\sum_{i=1}^N \frac{1}{K_i}$ across 3/4/5-choice items ($\approx 0.2502$) |
| `arc_easy` | `test` | `2,376` | `acc_norm` | `acc` | Exact item-specific $\frac{1}{N}\sum_{i=1}^N \frac{1}{K_i}$ across 3/4/5-choice items ($\approx 0.2503$) |
| `piqa` | `validation` | `1,838` | `acc_norm` | `acc` | Exact `0.5000` (`2`-choice) |
| `hellaswag` | `validation` | `10,042` | `acc_norm` | `acc` | Exact `0.2500` (`4`-choice) |
| `gsm8k` | `test` | `1,319` | `exact_match,flexible-extract` | `exact_match,strict-match` | `0.0000` (free-form numerical generation) |

**Preregistered `gsm8k` Wall-Clock Operational Rule:** Benchmark unmodified `gsm8k` (`N = 1,319`) first on one checkpoint with `batch_size = 64` on `mps`. If wall-clock time is `<= 150s/model`, run full `N = 1,319` `gsm8k` on every evaluated paradigm and control. If non-stopping `256`-token repetition makes `gsm8k` exceed `180s/model`, first test higher `batch_size` (`128` / `auto`) without altering any upstream task YAML, prompt, filter, or item limit; if non-EOS collapsed checkpoints still exceed `180s/model`, execute full unmodified `wikitext,arc_challenge,arc_easy,piqa,hellaswag` (`zero --limit`) across `100%` of evaluated checkpoints and full `N = 1,319` `gsm8k` across all coherent/non-collapsed paradigms and reference controls, recording `"gsm8k_status": "EXCLUDED_PREREGISTERED_NON_EOS_COLLAPSE"` explicitly in the receipt (never `"0.0"`) for skipped non-EOS collapsed models while making zero mathematical or code capability claims for compiled models.

### Suite B: Fresh Deduplicated Variable-Offset Associative Induction Suite (`N = 256`)

Generated deterministically at `seed = 20261220` from an unseen lexical pool with SHA-256-verified zero duplicate prompts (`256` unique sequences):

- **Variable Lag Horizon:** Target bigram `(A, B -> C)` appears at a randomized token offset $\Delta \in [11, 47]$ prior to the query suffix `... A B` (eliminating fixed-offset `-8` positional shortcuts).
- **1-Gram Foil Disambiguation:** Every sequence embeds both distractor triples `(D_k, E_k -> F_k)` AND an explicit single-token prefix collision (`... A X ...` where `X != B` and `X != C`; plus in half the items a `B`-collision `... Y B Z ...` where `Y != A` and `Z != C`) at distinct positions so that:
  1. Fixed-offset copying predicts an unrelated distractor token,
  2. 1-gram `A`-only matching predicts `X`,
  3. 1-gram `B`-only matching predicts `Z` on `B`-foil items,
  4. True 2-gram `(A, B)` content-addressed associative induction predicts `C`.

### Suite C: Fresh Non-Degenerate Open-Ended Generation Gate (`N = 64`)

Evaluates greedy continuations (`do_sample = False`, `max_new_tokens = 128`) across `64` unseen prompts spanning `64` distinct non-overlapping topics (`8` macro-domains x `8` topics, 100% disjoint from Stage-1 conditioning and sanity prompts), recording mutually transparent failure counts and surviving fluency rate:

1. `empty_or_whitespace_count`: `len(output.strip()) == 0`,
2. `premature_eos_lt8_count`: non-empty output terminating on `<EOS>` with `< 8` generated tokens,
3. `rep_4gram_collapse_count`: duplicate generated 4-gram ratio `>= 0.25`,
4. `surviving_non_degenerate_count`: continuations satisfying `len(output.strip()) > 0`, `generated_tokens >= 8` (or natural completion `>= 8` tokens), and `rep_4gram_rate < 0.25`.

---

## 6. Pre-Committed Statistical Inference and Multiplicity Plan

1. **Binomial Proportions:** Report exact Clopper-Pearson 95% CIs and Wilson score 95% CIs for every classification accuracy, induction rate, and non-degenerate generation rate.
2. **Paired Classification Contrasts:** Two-sided exact binomial McNemar tests on item-level correctness bitvectors `(0/1)` for each preregistered primary contrast:
   - Category I candidates (`progressive_block_booster`, `disjoint_circuit_council`, `nonlinear_silu_seams`) vs `scrambled_naive_donor_average` and vs `arch_matched_random_init` across `arc_challenge`, `arc_easy`, `piqa`, `hellaswag`, and `variable_offset_induction_256`.
   - `ssm_to_transformer_zero_sgd` vs `arch_matched_random_init` (and vs `matched_random_init_sgd_240s` on shared GPT-NeoX tasks) and vs `mamba_370m_ssm_reference`.
   - `ssm_to_transformer_functional_kl_240s` vs `matched_random_init_sgd_240s` (matched-wall-clock causal test of compiled initialization).
   - `fisher_rvq_6bit_resynthesis` vs `arch_matched_random_init` and vs `fisher_rvq_unquantized_target` (discrete 6-bit quantization retention test).
   - `basisbank_hypernetwork` vs `basisbank_matched_random_init_180s` (matched-wall-clock causal test of `16.25x`-compressed factorized hypernetwork synthesis vs direct Transformer training).
3. **Multiplicity Control:** Holm step-down familywise error rate adjustment ($\alpha = 0.05$) applied across the pre-committed primary superiority contrasts.
4. **Perplexity Uncertainty:** Paired document-level NLL nonparametric bootstrap (`B = 2,000` resamples, `seed = 20261221`) over `WikiText-2` test documents reporting 95% percentile CIs for `word_perplexity`, `byte_perplexity`, and paired log-perplexity ratios.

---

## 7. Ephemeral Storage Hygiene

Each checkpoint is reconstructed deterministically into `/private/tmp/muat-stage2-ckpt/current/`, hashed per tensor and per `.safetensors` shard, audited by `rectangular_anticloning_audit.py`, scored once by `stage2_evaluate.py`, distilled into compact SHA-256-verified item-level bitvector receipts under `evidence/stage2_confirmatory/`, and immediately deleted before reconstructing the next checkpoint, maintaining macOS free SSD space `>= 165.0 GiB` throughout execution.
