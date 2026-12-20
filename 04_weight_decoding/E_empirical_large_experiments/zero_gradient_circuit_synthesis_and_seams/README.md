# Study 51: Zero-Gradient Circuit Synthesis, Nonlinear Depth Seams, Cross-Species Trajectory Compilation, Packed VQ Resynthesis, and Factorized Hypernetwork Generation

## 1. Study Objective

Following the Study 50 development falsification ([`from_scratch_multiresolution_whole_model_scaling_laws`](../../D_reproduced_medium_experiments/from_scratch_multiresolution_whole_model_scaling_laws/RESULTS.md)), where a narrow MLP weight-emission bottleneck (`151,163.49` perplexity) and open-loop linear subspace projections (`2,813.73` to `48,963.83` perplexity despite `> 97%` retained activation energy) failed before mixing, this study tests when standalone `LlamaForCausalLM` language models (`trust_remote_code = False`) can be compiled or synthesized from:

1. **Scrambled multi-donor Transformer pools** (`3` independently Haar-$O(576)$-scrambled, head-permuted, and neuron-permuted `135M` `SmolLM` donors with `max_single_donor_weight <= 0.34`),
2. **Cross-species recurrent state-space trajectories** (`state-spaces/mamba-130m-hf` and `state-spaces/mamba-370m-hf`, using **zero** pretrained Transformer donor weights),
3. **Physical packed discrete vector-quantized circuit bitstreams** (`encode -> bytes -> decode` at `6.0505` full-archive bits/parameter), and
4. **Black-box logit-conditioned factorized depth-autoregressive hypernetworks** (`BasisBank`, `|\phi| = 5.42M` emitting `88.09M` standalone `LlamaForCausalLM` weights at `16.25x` parameter compression under a matched `180.0s` wall-clock budget).

All reusable mathematical operators are promoted in [`weight-decoding == 1.2.0`](../../../weight-decoding/CHANGELOG.md#120):
- [`orthogonal_gauge_recovery.py`](../../../weight-decoding/src/weight_decoding/orthogonal_gauge_recovery.py)
- [`progressive_block_boosting.py`](../../../weight-decoding/src/weight_decoding/progressive_block_boosting.py)
- [`disjoint_circuit_council.py`](../../../weight-decoding/src/weight_decoding/disjoint_circuit_council.py)
- [`nonlinear_silu_seams.py`](../../../weight-decoding/src/weight_decoding/nonlinear_silu_seams.py)
- [`fisher_rvq_circuit_coder.py`](../../../weight-decoding/src/weight_decoding/fisher_rvq_circuit_coder.py)
- [`ssm_to_transformer_compiler.py`](../../../weight-decoding/src/weight_decoding/ssm_to_transformer_compiler.py)
- [`basisbank_hypernetwork.py`](../../../weight-decoding/src/weight_decoding/basisbank_hypernetwork.py)

Primary study artifacts:
- Preregistered Stage-2 confirmatory protocol: [`PROTOCOL.md`](PROTOCOL.md) and [`configs/stage2_preregistration.json`](configs/stage2_preregistration.json)
- Full Stage-2 confirmatory report: [`RESULTS.md`](RESULTS.md)
- Deterministic stdlib-only offline verifier: [`score_frozen.py`](score_frozen.py), [`packages.json`](packages.json), and [`SHA256SUMS`](SHA256SUMS)
- Sanitized Stage-1 exploratory development and LODO/seam ablation ledger (`48` records): [`evidence/stage1_exploratory_ledger/stage1_exploratory_manifest.json`](evidence/stage1_exploratory_ledger/stage1_exploratory_manifest.json)
- Stage-2 confirmatory receipts (`15` per-model `lm_eval` bitvector receipts, `15` rectangular anti-cloning audits, packed `FRVQP001` bitstream receipt, and Holm familywise statistical summary): [`evidence/stage2_confirmatory/`](evidence/stage2_confirmatory/statistical_summary.json)

---

## 2. Four-Category Synthesis Taxonomy and Explicit Gradient-Stage Accounting

Every candidate is tracked by two separate gradient counters so closed-form algebraic compilation is never conflated with Riemannian gauge alignment or post-compilation functional KL distillation:

1. **`gauge_alignment_gradient_steps`**: gradient updates on orthogonal group matrices $R \in O(576)$ prior to circuit assembly.
2. **`post_compile_weight_gradient_steps`**: gradient updates on student `LlamaForCausalLM` weights (or hypernetwork parameters $\phi$) under functional teacher KL + CE.

| Candidate ID | Synthesis Category | Architecture (`LlamaForCausalLM`) | Exact Params | Gauge Grad Steps | Weight / `phi` Grad Steps | Source Provenance |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `progressive_block_booster` | `scrambled_gauge_multi_donor_compilation` | `30L, d=756, inter=4608, 27Q/9KV` | `492,401,700` | **`1,440`** | **`0`** | 3 `O(576)`-scrambled `SmolLM-135M` donors (`0.34/0.33/0.33`) + gradient-assisted $O(576)$-equivariant Riemannian gauge recovery + closed-loop OBS Cholesky boosting |
| `disjoint_circuit_council` | `scrambled_gauge_multi_donor_compilation` | `30L, d=864, inter=4608, 27Q/9KV` | `562,744,800` | **`0`** | **`0`** | 3 `O(576)`-scrambled `SmolLM-135M` donors + closed-form shared-vocab Procrustes + polar endpoint bridge + disjoint non-averaged GQA/SwiGLU slots + `DAgger` ridge |
| `nonlinear_silu_seams` | `scrambled_gauge_multi_donor_compilation` | `36L, d=768, inter=2048, 12Q/4KV` | `302,045,952` | **`0`** | **`0`** | 3 `O(576)`-scrambled `SmolLM-135M` donors + unrolled Wiener-shrunk $O(576)$ alignment + `6` closed-form `Cholesky + 3-Step ALS` `SiLU` depth seams + 2-gram `2D-RoPE` copy head |
| `ssm_to_transformer_zero_sgd` | `cross_species_trajectory_compilation` | `48L (1:1), d=1024, inter=2048, 16H` | `606,831,616` | **`0`** | **`0`** | Recurrent `state-spaces/mamba-370m-hf` (`0` Transformer weights) via `1024`-lag rotary Fourier SVD kernels + reduced-rank `OV` + closed-loop ALS/Bayesian ridge |
| `ssm_to_transformer_functional_kl_240s` | `cross_species_trajectory_compilation` | `24L (1:1), d=768, inter=3072, 12H` | `303,999,744` | **`0`** | **`>0` (`240.3s` KL)** | Recurrent `state-spaces/mamba-130m-hf` `1:1` compiled init + `240.3s` single-pass top-`48` soft-teacher KL (paired vs `matched_random_init_sgd_240s`) |
| `fisher_rvq_6bit_resynthesis` | `donor_derived_vq_circuit_resynthesis` | `12L, d=640, inter=1792, 10H` | `123,879,040` | **`0`** | **`0`** | Signed donor coordinates $z^\star = (0.32, 0.95, -0.27)$ + skew-orthogonal $J_{512}$ + 2-stage Fisher-weighted Residual PVQ decoded strictly from `93,690,688`-byte `FRVQP001` archive |
| `basisbank_hypernetwork` | `teacher_conditioned_hypernetwork_generation` | `12L, d=512, inter=1536, 8Q/4KV` | `88,093,184` (from `5,421,824` `|\phi|`) | **`0`** | **`>0` (`180.0s` KL)** | `16.25x`-compressed low-rank lexical basis bank (`r_v=64`) + LSTM depth-recurrent spectral template bank (`B=8`) reading black-box teacher logits only (paired vs `basisbank_matched_random_init_180s`) |

---

## 3. Prior-Art Comparison

Local archival copies and SHA-256 digests of the six closest published baselines are documented in [`../../A_related_works/README.md`](../../A_related_works/README.md):

| Published System | Direction and Mechanism | Training / Calibration Budget | Relation and Contrast in Study 51 |
| --- | --- | --- | --- |
| **MOHAWK** ([Bick et al., NeurIPS 2024](../../A_related_works/2024_Bick_MOHAWK_Transformers_to_SSMs.pdf)) | `Transformer -> Mamba-2` 3-stage matrix-orientation, hidden-state alignment, and multi-billion-token weight-transfer distillation | Multi-stage gradient optimization across billions of tokens | Study 51 solves the **reverse cross-species direction (`Mamba SSM -> RoPE LlamaForCausalLM`)** both at **exact `0` gradient steps** (`ssm_to_transformer_zero_sgd`, via `1024`-lag rotary Fourier SVD of discrete SSM decay kernels and selective $C_t^T B_s$ factors) and under a `240.3s` matched-wall-clock single-pass KL budget. |
| **MambaInLlama** ([Wang et al., 2024](../../A_related_works/2024_Wang_MambaInLlama_Hybrid_Distillation.pdf)) | `Transformer -> Hybrid Mamba-Transformer` reusing pretrained attention weights to initialize linear recurrence before multi-stage SFT/DPO | Multi-billion-token progressive distillation | Reuses existing Transformer QKV weights inside a hybrid recurrent student; Study 51 starts from pure recurrent `Mamba-130M/370M` with **zero** pretrained Transformer weights and emits a 100% standard `LlamaForCausalLM`. |
| **Revisiting Model Stitching** ([Bansal et al., NeurIPS 2021](../../A_related_works/2021_Bansal_Revisiting_Model_Stitching.pdf)) | Affine `1x1` convolutional stitching layer trained by SGD between a single prefix and suffix network | End-to-end supervised gradient training on task labels | Linear orthogonal Procrustes stitching without SGD collapses across `6` heterogeneous `O(576)`-scrambled multi-donor depth stages (`0.0365` final cosine in Stage 1; `6,238.87` vs `3,280.61` diagnostic PPL in controlled seam ablation). Closed-form `Cholesky + 3-Step ALS` **nonlinear `SiLU` seams** (`nonlinear_silu_seams`) restore `0.9420` inter-stage cosine at `0` gradient steps. |
| **SOLAR Depth Up-Scaling** ([Kim et al., 2023](../../A_related_works/2023_Kim_SOLAR_Depth_Up_Scaling.pdf)) | Depth concatenation of aligned layers from a single pretrained base checkpoint followed by continual pretraining | Continual multi-GPU gradient pretraining required to heal seam discontinuity | Assumes unscrambled single-lineage coordinates and relies on continual pretraining to repair the depth boundary; `nonlinear_silu_seams` stitches `3` `O(576)`-scrambled lineages across heterogeneous `rope_theta in {10k, 100k}` at `0` gradient steps and adds an analytical 2-gram `2D-RoPE` induction circuit (`92.97%` variable-offset accuracy). |
| **AQLM** ([Egiazarian et al., ICML 2024](../../A_related_works/2024_Egiazarian_AQLM_Additive_Quantization.pdf)) | Multi-codebook additive vector quantization of a single existing pretrained checkpoint with blockwise SGD fine-tuning | Iterative beam search + continuous codebook/norm SGD | Quantizes a pre-existing model in place; `fisher_rvq_6bit_resynthesis` synthesizes a new `12`-layer `d=640` multi-donor architecture at extrapolated signed coordinates $z^\star = (0.32, 0.95, -0.27)$ with half-split RoPE-pair grouping, skew-orthogonal $J_{512}$ skip decoupling, and `0`-gradient closed-loop LogitBoost on the physical `6.0505`-bit `FRVQP001` bitstream. |
| **QuIP#** ([Tseng et al., ICML 2024](../../A_related_works/2024_Tseng_QuIP_Sharp_Lattice_Codebooks.pdf)) | Randomized Hadamard incoherence preprocessing + $E_8$ lattice vector quantization + cross-layer fine-tuning | Post-quantization SGD fine-tuning for sharp sub-4-bit retention | Highlights incoherence and Hessian weighting; our Fisher-weighted 2-stage Residual PVQ preserves `SO(2)` rotary plane pairs directly (`q_proj` relative $L_2$ error `0.0207` at `0` gradient steps), though without post-quantization SGD fine-tuning downstream reasoning lags full pretrained baselines. |

---

## 4. Stage-1 Open-Development Exploratory Findings and Falsified Hypotheses

All `48` Stage-1 exploratory development receipts and leave-one-donor-out (`LODO`) / seam ablation reports are preserved with their original raw SHA-256 digests under [`evidence/stage1_exploratory_ledger/`](evidence/stage1_exploratory_ledger/stage1_exploratory_manifest.json):

1. **Linear Orthogonal Procrustes Seams Falsified Across Multi-Donor Depth Stages (`nonlinear_silu_seams_step01` and `step04_lodo_and_seam_ablations`):**
   - Pure consecutive linear Procrustes stitching collapsed final Layer-30 consensus cosine to `0.0365` (`113,480.84` Stage-1 WikiText-2 token PPL). Even holding unrolled Wiener-shrunk $O(576)$ gauges fixed, linear seams left mean post-seam cosine at `0.6253` (`6,238.87` diagnostic PPL), whereas closed-form `Cholesky` `SiLU` seams lifted post-seam cosine to `0.9047` (`3,296.98` PPL) and `Cholesky + 3-Step ALS` lifted it to `0.9420` (`3,280.61` PPL).
2. **Coordinate-Wise Adam Explosion on $\mathfrak{so}(576)$ vs $O(576)$-Equivariant Scalar-RMS Momentum (`progressive_block_booster`):**
   - Per-entry `exp_avg_sq` across `331,776` skew-symmetric tangent coordinates amplified near-zero off-diagonal noise to unit step size (`probe_top1` oscillating `0.96 <-> 0.17`). Replacing elementwise preconditioning with a single Frobenius-norm scalar RMS per layer inside $\mathfrak{so}(576)$ + polar retraction converged smoothly.
3. **Forced `32 -> 32` Bijective RoPE Assignment Across `theta = 100k` vs `10k` Falsified:**
   - Bijective Hungarian matching wrapped `donor_02`'s `6` highest-energy stationary DC rotary pairs (`j = 26..31`) into skipped high-frequency student slots, causing `minus_donor_02` to beat the 3-donor compile until replaced by collision-free `26`-subspace orthogonal projection (`100000^{-2j/64} = 10000^{-2(1.25 j)/64}`).
4. **1-Gram Copy Stopword Over-Triggering (`547,023.78` PPL Spike in `nonlinear_silu_seams_step03`) vs Prior-Compensated 2-Gram `(A, B)` Copy Head (`step04`):**
   - Uncapped `+20` 1-gram copy logits fired repeatedly on prose stopwords (`" the"`, `" of"`, `","`). Requiring joint `(A, B)` bigram matching (`82% B + 18% A` for sentence-initial leading-space BPE robustness) with a `+7.55` prior-compensated logit ceiling cut Stage-1 WikiText-2 PPL by `54.2x` while preserving `238/256` (`92.97%`) Stage-2 variable-offset associative induction.
5. **Low-Ridge Closed-Loop Overfitting (`fisher_rvq_resynthesis_step02`) and Uncalibrated Beacon Priors (`step04`):**
   - Weak ridge regularization (`0.24 / 0.30`) memorized conditioning tokens (`train_nll = 0.473`) while degrading out-of-domain perplexity (`16,644 -> 21,031`). Stronger Tikhonov damping (`4.0 / 6.0`) and channel-`512` log-unigram temperature calibration (`0.55 -> 0.115`) restored out-of-domain generalization.
6. **Black-Box Lexical Rank-Distortion Wall Explaining Study 50 (`basisbank_hypernetwork`):**
   - Projecting 3-teacher black-box logits onto rank `r_v` established an exact unseen-prose floor: `r_v = 64 -> 251.44` PPL, `r_v = 128 -> 136.16` PPL, `r_v = 256 -> 65.51` PPL, `r_v = 384 -> 42.03` PPL, and `r_v = 512 -> 30.45` PPL (against `14.02` unprojected teacher PPL), explaining why low-rank MLP weight bottlenecks cannot clear `< 35` token PPL without full-rank lexical bases.

---

## 5. Single-Use Stage-2 Confirmatory Scoreboard (`lm_eval == 0.4.13`, `N = 256` Variable-Offset Induction, `N = 64` Fluency)

Executed once on unmodified upstream `lm_eval == 0.4.13` (`0`-shot `wikitext`, `arc_challenge` `N=1,172`, `arc_easy` `N=2,376`, `piqa` `N=1,838`, `hellaswag` `N=10,042` with **zero `--limit`**; `5`-shot `gsm8k` `N=1,319` per the preregistered `180s` non-EOS repetition gate). Bracketed intervals are `B = 2,000` document-bootstrap 95% CIs for `wikitext` `byte_perplexity` and Wilson 95% CIs for proportions.

| Model ID | WikiText Byte PPL (`[95% CI]`) | ARC-Challenge `acc_norm` (`N=1172`) | ARC-Easy `acc_norm` (`N=2376`) | PIQA `acc_norm` (`N=1838`) | HellaSwag `acc_norm` (`N=10042`) | GSM8K `flex` / `strict` (`N=1319`) | Var-Offset Induction (`N=256`) | Non-Degen Fluency (`N=64`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `progressive_block_booster` | `5.3142` `[5.1609, 5.4830]` | `0.2517` `[0.2277, 0.2773]` | `0.2630` `[0.2457, 0.2811]` | `0.5207` `[0.4978, 0.5434]` | `0.2581` `[0.2497, 0.2668]` | `EXCLUDED_PREREGISTERED_NON_EOS_COLLAPSE` | `0.0000` `[0.0000, 0.0148]` | `0.0000` `[0.0000, 0.0566]` |
| `disjoint_circuit_council` | `6.6444` `[6.4317, 6.8862]` | `0.2602` `[0.2359, 0.2861]` | `0.2630` `[0.2457, 0.2811]` | `0.5038` `[0.4810, 0.5266]` | `0.2644` `[0.2559, 0.2731]` | `EXCLUDED_PREREGISTERED_NON_EOS_COLLAPSE` | `0.0000` `[0.0000, 0.0148]` | `0.0000` `[0.0000, 0.0566]` |
| `nonlinear_silu_seams` | `6.5176` `[6.3143, 6.7420]` | `0.2628` `[0.2384, 0.2887]` | `0.2782` `[0.2605, 0.2966]` | `0.5147` `[0.4918, 0.5375]` | `0.2692` `[0.2606, 0.2779]` | `EXCLUDED_PREREGISTERED_NON_EOS_COLLAPSE` | **`0.9297`** `[0.8916, 0.9551]` | `0.0000` `[0.0000, 0.0566]` |
| `ssm_to_transformer_zero_sgd` | `4.5738` `[4.4482, 4.7094]` | `0.2372` `[0.2137, 0.2624]` | `0.3018` `[0.2836, 0.3205]` | `0.5267` `[0.5038, 0.5494]` | `0.2568` `[0.2484, 0.2655]` | `0.0068` `[0.0036, 0.0129]` / `0.0000` | `0.0000` `[0.0000, 0.0148]` | **`0.2969`** `[0.1991, 0.4177]` |
| `ssm_to_transformer_functional_kl_240s` | **`3.7211`** `[3.6236, 3.8231]` | `0.2372` `[0.2137, 0.2624]` | `0.2946` `[0.2766, 0.3133]` | `0.5277` `[0.5049, 0.5505]` | `0.2542` `[0.2458, 0.2628]` | `EXCLUDED_PREREGISTERED_NON_EOS_COLLAPSE` | `0.0000` `[0.0000, 0.0148]` | `0.0156` `[0.0028, 0.0833]` |
| `fisher_rvq_6bit_resynthesis` | `6.8946` `[6.6437, 7.1873]` | `0.2551` `[0.2310, 0.2808]` | `0.2673` `[0.2498, 0.2854]` | `0.5033` `[0.4804, 0.5261]` | `0.2614` `[0.2529, 0.2701]` | `0.0114` `[0.0069, 0.0187]` / `0.0000` | `0.0234` `[0.0108, 0.0502]` | `0.1250` `[0.0647, 0.2277]` |
| `basisbank_hypernetwork` | `4.6790` `[4.5319, 4.8355]` | `0.2218` `[0.1990, 0.2465]` | `0.2736` `[0.2560, 0.2918]` | `0.5114` `[0.4886, 0.5342]` | `0.2568` `[0.2484, 0.2655]` | `EXCLUDED_PREREGISTERED_NON_EOS_COLLAPSE` | `0.0000` `[0.0000, 0.0148]` | `0.0000` `[0.0000, 0.0566]` |
| `arch_matched_random_init` | `12.9792` `[12.4183, 13.6332]` | `0.2440` `[0.2203, 0.2694]` | `0.2546` `[0.2375, 0.2725]` | `0.5218` `[0.4989, 0.5445]` | `0.2634` `[0.2549, 0.2721]` | `EXCLUDED_PREREGISTERED_NON_EOS_COLLAPSE` | `0.0000` `[0.0000, 0.0148]` | `1.0000` `[0.9434, 1.0000]`* |
| `scrambled_naive_donor_average` | `19.9548` `[18.4346, 21.6284]` | `0.2406` `[0.2170, 0.2659]` | `0.2500` `[0.2330, 0.2678]` | `0.5114` `[0.4886, 0.5342]` | `0.2556` `[0.2472, 0.2642]` | `EXCLUDED_PREREGISTERED_NON_EOS_COLLAPSE` | `0.0000` `[0.0000, 0.0148]` | `0.0156` `[0.0028, 0.0833]` |
| `oracle_unscrambled_single_donor` | `1.7681` `[1.7394, 1.7937]` | `0.2935` `[0.2682, 0.3202]` | `0.5888` `[0.5689, 0.6084]` | `0.6834` `[0.6617, 0.7042]` | `0.4308` `[0.4211, 0.4405]` | `0.0167` `[0.0110, 0.0251]` / `0.0129` | `0.5781` `[0.5169, 0.6370]` | `0.0156` `[0.0028, 0.0833]` |
| `mamba_370m_ssm_reference` | `1.7213` `[1.6943, 1.7464]` | `0.2799` `[0.2549, 0.3063]` | `0.4819` `[0.4619, 0.5020]` | `0.6834` `[0.6617, 0.7042]` | `0.4646` `[0.4549, 0.4744]` | `0.0212` `[0.0147, 0.0305]` / `0.0038` | `0.6680` `[0.6082, 0.7228]` | `0.0000` `[0.0000, 0.0566]` |
| `mamba_130m_ssm_reference` | `1.8436` `[1.8168, 1.8687]` | `0.2466` `[0.2228, 0.2721]` | `0.4217` `[0.4020, 0.4417]` | `0.6333` `[0.6110, 0.6550]` | `0.3510` `[0.3417, 0.3604]` | `0.0167` `[0.0110, 0.0251]` / `0.0083` | `0.6250` `[0.5643, 0.6820]` | `0.0000` `[0.0000, 0.0566]` |
| `fisher_rvq_unquantized_target` | `8.7100` `[8.1575, 9.3495]` | `0.2406` `[0.2170, 0.2659]` | `0.2757` `[0.2581, 0.2940]` | `0.4935` `[0.4707, 0.5163]` | `0.2595` `[0.2510, 0.2682]` | `0.0015` `[0.0004, 0.0055]` / `0.0000` | `0.0156` `[0.0061, 0.0395]` | `0.0156` `[0.0028, 0.0833]` |
| `matched_random_init_sgd_240s` | `4.9436` `[4.7987, 5.1055]` | `0.2372` `[0.2137, 0.2624]` | `0.2799` `[0.2622, 0.2983]` | `0.5218` `[0.4989, 0.5445]` | `0.2550` `[0.2466, 0.2636]` | `EXCLUDED_PREREGISTERED_NON_EOS_COLLAPSE` | `0.0000` `[0.0000, 0.0148]` | `0.0000` `[0.0000, 0.0566]` |
| `basisbank_matched_random_init_180s` | `4.9927` `[4.8375, 5.1564]` | `0.2312` `[0.2080, 0.2562]` | `0.2736` `[0.2560, 0.2918]` | `0.5049` `[0.4821, 0.5277]` | `0.2568` `[0.2484, 0.2655]` | `EXCLUDED_PREREGISTERED_NON_EOS_COLLAPSE` | `0.0000` `[0.0000, 0.0148]` | `0.0000` `[0.0000, 0.0566]` |

*\*Untrained `arch_matched_random_init` emits high-entropy random subwords (`byte_perplexity = 12.9792`), which trivially avoid `4`-gram repetition without forming coherent prose.*

---

## 6. Full Rectangular Procrustes (`s_rect`) and Transported-Operator Anti-Cloning Summary

Audited across `embed_tokens`, `lm_head`, and every layer `0..L-1` (`OV` and `MLP` `down_proj / up_proj / gate_proj`) against both the `3` `O(576)`-scrambled `SmolLM` donors and the `3` oracle-unscrambled `SmolLM` donors (calibrated `3`-donor `0.34/0.33/0.33` barycenter reference `s_rect = 0.9266`; Gaussian random floor `0.0635 - 0.0705` uncentered, `0.0827 - 0.0922` centered):

| Candidate / Control | Width `d` (`Vocab`) | Embed Full-Width `s_rect` (Uncent / Cent) | Embed `[:576]` Semantic `s_rect` (Uncent / Cent) | `lm_head` Full-Width `s_rect` | Max Layer `OV` Transported Cosine (Scrambled / Oracle) | Source `Mamba` Teacher `embed / lm_head / down_proj` `s_rect` |
| --- | ---: | --- | --- | --- | --- | --- |
| `progressive_block_booster` | `756` (`49152`) | `0.8407` / `0.8117` | `0.9102` / `0.8948` | `0.7571` | `0.0200` / `0.2263` | N/A |
| `disjoint_circuit_council` | `864` (`49152`) | `0.9002` / `0.8440` | `0.9128` / `0.8870` | `0.1749` | `0.0230` / `0.3545` | N/A |
| `nonlinear_silu_seams` | `768` (`49152`) | `0.7449` / `0.7640` | **`0.9005` / `0.8699`** | `0.2998` | `0.0152` / `0.0435` (`[:576]` `s_rect=0.8690`) | N/A |
| `fisher_rvq_6bit_resynthesis` | `640` (`49152`) | `0.7500` / `0.5682` | `0.7500` / `0.5682` | `0.9686` | `0.0066` / `0.0287` | N/A |
| `basisbank_hypernetwork` | `512` (`49152`) | `0.4661` / `0.1523` | N/A (`d < 576`) | `0.5032` | `0.0053` / `0.0063` | N/A |
| `ssm_to_transformer_zero_sgd` | `1024` (`50280`) | `UNVERIFIABLE` | `UNVERIFIABLE` | `UNVERIFIABLE` | `UNVERIFIABLE` (`[:576]` `s_rect=0.4327`) | `1.0000 / 1.0000 / 0.9492` (`mamba-370m`) |
| `ssm_to_transformer_functional_kl_240s` | `768` (`50280`) | `UNVERIFIABLE` | `UNVERIFIABLE` | `UNVERIFIABLE` | `UNVERIFIABLE` (`[:576]` `s_rect=0.4196`) | `1.0000 / 1.0000 / 0.9842` (`mamba-130m`) |

---

## 7. Physical Packed Fisher-RVQ (`FRVQP001`) Bitstream Round-Trip Summary

| Metric | Verified Measurement (`evidence/stage2_confirmatory/vq_bitstream_receipt.json`) |
| --- | --- |
| Archive format & SHA-256 | `FRVQP001` (`60500598630220aa6cdb69028dfaa20989cf9b2d7517b4f232d566b8f87108e0`) |
| Physical archive bytes / model params | `93,690,688` bytes across `123,879,040` parameters (`86` quantized `2D` matrices + `16,000` `fp16` `1D` RMSNorm weights) |
| Full-archive effective bitrate | **`6.050463` bits / parameter** (`6.048860` bits / `2D` parameter; `176,128` codebook centroids = `86 * 2 * 16 * 64`) |
| Decoded `bf16` vs continuous `fisher_rvq_unquantized_target` | **`0.060090` relative $L_2$ error**; decoded WikiText byte PPL `6.8946` vs open-loop continuous target `8.7100` (paired ratio `0.7916` `[0.7580, 0.8241]`) |

---

## 8. Claim Boundaries and Offline Verification

1. **Confirmed Positive Claims:** All `11/11` primary paired WikiText-2 byte-perplexity bootstrap 95% CIs exclude `1.0` in favor of the compiled/synthesized candidate (including `0.7527` `[0.7453, 0.7595]` for `ssm_to_transformer_functional_kl_240s` vs `matched_random_init_sgd_240s`, `0.9252` `[0.9139, 0.9374]` for `0`-gradient `ssm_to_transformer_zero_sgd` vs `240.4s`-trained `matched_random_init_sgd_240s`, and `0.9372` `[0.9339, 0.9410]` for `16.25x`-compressed `basisbank_hypernetwork` vs `basisbank_matched_random_init_180s`); `nonlinear_silu_seams` confirms `92.97%` (`238/256`, `p_holm = 3.03e-70`) content-addressed variable-offset associative induction with `0.0` 1-gram foil error; and `0`-gradient `ssm_to_transformer_zero_sgd` confirms `29.69%` (`19/64`, `p_holm = 2.33e-4`) non-degenerate open-ended continuations.
2. **Strict Negative / Boundary Claims:** Zero compiled or synthesized models achieve Holm-corrected ($\alpha = 0.05$) superiority over paired random-init or scrambled-average controls on `arc_challenge`, `arc_easy`, `piqa`, or `hellaswag`; all remain substantially below pretrained `SmolLM2-135M` and `Mamba-130M/370M` teachers; all evaluated compiled models score `0.0000` (`0/1,319`) on strict-match `gsm8k` (with zero math or code capability claimed); and `nonlinear_silu_seams` / `progressive_block_booster` / `disjoint_circuit_council` retain `0.9005 - 0.9128` `[:576]` semantic-subspace alignment alongside lower full-width `s_rect`.
3. **Offline Verification:** Run `python score_frozen.py --verify` (or `python -m tooling.prescale_readiness replay --verify` from the repository root) to verify all `122` domain package source digests, all `SHA256SUMS` Stage-1 and Stage-2 receipts, rectangular Procrustes invariants, packed `FRVQP001` byte accounting, and exact item-level McNemar/Holm and WikiText document-NLL statistics without network access, `.git` metadata, or checkpoint weights.
