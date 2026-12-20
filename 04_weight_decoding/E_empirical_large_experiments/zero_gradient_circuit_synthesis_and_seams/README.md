# Study 51: Zero-Gradient Circuit Synthesis, Nonlinear Depth Seams, Cross-Species Trajectory Compilation, Packed VQ Resynthesis, and Factorized Hypernetwork Generation

## 1. Study Objective

Following the Study 50 development falsification ([`from_scratch_multiresolution_whole_model_scaling_laws`](../../D_reproduced_medium_experiments/from_scratch_multiresolution_whole_model_scaling_laws/RESULTS.md)), where a narrow MLP weight-emission bottleneck (`151,163.49` perplexity) and open-loop linear subspace projections (`2,813.73` to `48,963.83` perplexity despite `> 97%` retained activation energy) failed before mixing, this study tests when standalone `LlamaForCausalLM` language models (`trust_remote_code = False`) can be compiled or synthesized from:

1. **Scrambled multi-donor Transformer pools** (`3` independently Haar-$O(576)$-scrambled, head-permuted, and neuron-permuted `135M` `SmolLM` donors with `max_single_donor_weight <= 0.34`),
2. **Cross-species recurrent state-space trajectories** (`state-spaces/mamba-130m-hf` and `state-spaces/mamba-370m-hf`, using **zero** pretrained Transformer donor weights),
3. **Physical packed discrete vector-quantized circuit bitstreams** (`pack_frvqp001_archive -> bytes -> unpack_frvqp001_archive` at `6.050463` full-archive bits/parameter), and
4. **Black-box logit-conditioned factorized depth-autoregressive hypernetworks** (`BasisBank`, `|\phi| = 5.42M` emitting `88.09M` standalone `LlamaForCausalLM` weights at `16.25x` parameter compression under a paired `180.0s` local `MPS` budget).

All reusable mathematical operators are promoted in [`weight-decoding == 1.2.0`](../../weight-decoding/CHANGELOG.md#120):
- [`orthogonal_gauge_recovery.py`](../../weight-decoding/src/weight_decoding/orthogonal_gauge_recovery.py)
- [`progressive_block_boosting.py`](../../weight-decoding/src/weight_decoding/progressive_block_boosting.py)
- [`disjoint_circuit_council.py`](../../weight-decoding/src/weight_decoding/disjoint_circuit_council.py)
- [`nonlinear_silu_seams.py`](../../weight-decoding/src/weight_decoding/nonlinear_silu_seams.py)
- [`fisher_rvq_circuit_coder.py`](../../weight-decoding/src/weight_decoding/fisher_rvq_circuit_coder.py)
- [`ssm_to_transformer_compiler.py`](../../weight-decoding/src/weight_decoding/ssm_to_transformer_compiler.py)
- [`basisbank_hypernetwork.py`](../../weight-decoding/src/weight_decoding/basisbank_hypernetwork.py)

Primary study artifacts:
- Preregistered Stage-2 confirmatory protocol and amendment history: [`PROTOCOL.md`](PROTOCOL.md), initial [`configs/stage2_preregistration_initial.json`](configs/stage2_preregistration_initial.json) (`dea2dae0`), and reconciled [`configs/stage2_preregistration.json`](configs/stage2_preregistration.json)
- Full Stage-2 confirmatory report: [`RESULTS.md`](RESULTS.md)
- Deterministic offline verifiers: [`score_frozen.py`](score_frozen.py), [`src/verify_frvqp001_archive.py`](src/verify_frvqp001_archive.py), [`packages.json`](packages.json), and [`SHA256SUMS`](SHA256SUMS)
- Sanitized Stage-1 exploratory development and LODO/seam ablation ledger (`48` records): [`evidence/stage1_exploratory_ledger/stage1_exploratory_manifest.json`](evidence/stage1_exploratory_ledger/stage1_exploratory_manifest.json)
- Stage-2 confirmatory receipts (`15` per-model `lm_eval` bitvector receipts, `60`-document disjoint WikiText-2 sensitivity receipt, `128`-pair twin-swapped exchangeable bigram induction receipt, `9`-model operational `gsm8k` timing audit, `15` rectangular anti-cloning audits across `3,068` verified Stiefel identities, packed `FRVQP001` bitstream receipt, and dual-family Holm statistical summary): [`evidence/stage2_confirmatory/statistical_summary.json`](evidence/stage2_confirmatory/statistical_summary.json)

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
| `ssm_to_transformer_functional_kl_240s` | `cross_species_trajectory_compilation` | `24L (1:1), d=768, inter=3072, 12H` | `303,999,744` | **`0`** | **`387` (`240.6s` KL + `132.4s` compile)** | Recurrent `state-spaces/mamba-130m-hf` `1:1` compiled init + frozen lexical table + `240.6s` single-pass top-`48` soft-teacher KL (equal `~240s` polishing wall-clock vs `matched_random_init_sgd_240s`, `320` steps unfrozen) |
| `fisher_rvq_6bit_resynthesis` | `donor_derived_vq_circuit_resynthesis` | `12L, d=640, inter=1792, 10H` | `123,879,040` | **`0`** | **`0`** | Signed donor coordinates $z^\star = (0.32, 0.95, -0.27)$ + skew-orthogonal $J_{512}$ + 2-stage Fisher-weighted Residual PVQ + quantized-trajectory closed-loop LogitBoost/`RMSNorm` (`0.80`) decoded from `93,690,688`-byte `FRVQP001` archive |
| `basisbank_hypernetwork` | `teacher_conditioned_hypernetwork_generation` | `12L, d=512, inter=1536, 8Q/4KV` | `88,093,184` (from `5,421,824` `|\phi|`) | **`0`** | **`168` (`180.0s` KL)** | `16.25x`-compressed low-rank lexical basis bank (`r_v=64`) + LSTM depth-recurrent spectral template bank (`B=8`) reading black-box teacher logits only (Amendment `A1` paired vs `basisbank_matched_random_init_180s`, `162` steps) |

---

## 3. Prior-Art Comparison

Local archival copies and SHA-256 digests of the six closest published baselines are documented in [`../../A_related_works/README.md`](../../A_related_works/README.md):

| Published System | Direction and Mechanism | Training / Calibration Budget | Relation and Contrast in Study 51 |
| --- | --- | --- | --- |
| **MOHAWK** ([Bick et al., NeurIPS 2024](../../A_related_works/2024_Bick_MOHAWK_Transformers_to_SSMs.pdf)) | `Transformer -> Mamba-2` 3-stage matrix-orientation, hidden-state alignment, and multi-billion-token weight-transfer distillation | Multi-stage gradient optimization across billions of tokens | Study 51 solves the **reverse cross-species direction (`Mamba SSM -> RoPE LlamaForCausalLM`)** both at **exact `0` gradient steps** (`ssm_to_transformer_zero_sgd`, via `1024`-lag rotary Fourier SVD of discrete SSM decay kernels and selective $C_t^T B_s$ factors) and under an equal (`~240s`) polishing wall-clock pipeline budget (`+132.4s` closed-form compile preprocessing). |
| **MambaInLlama** ([Wang et al., 2024](../../A_related_works/2024_Wang_MambaInLlama_Hybrid_Distillation.pdf)) | `Transformer -> Hybrid Mamba-Transformer` reusing pretrained attention weights to initialize linear recurrence before multi-stage SFT/DPO | Multi-billion-token progressive distillation | Reuses existing Transformer QKV weights inside a hybrid recurrent student; Study 51 starts from pure recurrent `Mamba-130M/370M` with **zero** pretrained Transformer weights and emits a 100% standard `LlamaForCausalLM`. |
| **Revisiting Model Stitching** ([Bansal et al., NeurIPS 2021](../../A_related_works/2021_Bansal_Revisiting_Model_Stitching.pdf)) | Affine `1x1` convolutional stitching layer trained by SGD between a single prefix and suffix network | End-to-end supervised gradient training on task labels | Linear orthogonal Procrustes stitching without SGD collapses across `6` heterogeneous `O(576)`-scrambled multi-donor depth stages (`0.0365` final cosine in Stage 1; `6,238.87` vs `3,280.61` diagnostic PPL in controlled seam ablation). Closed-form `Cholesky + 3-Step ALS` **nonlinear `SiLU` seams** (`nonlinear_silu_seams`) restore `0.9420` inter-stage cosine at `0` gradient steps. |
| **SOLAR Depth Up-Scaling** ([Kim et al., 2023](../../A_related_works/2023_Kim_SOLAR_Depth_Up_Scaling.pdf)) | Depth concatenation of aligned layers from a single pretrained base checkpoint followed by continual pretraining | Continual multi-GPU gradient pretraining required to heal seam discontinuity | Assumes unscrambled single-lineage coordinates and relies on continual pretraining to repair the depth boundary; `nonlinear_silu_seams` stitches `3` `O(576)`-scrambled lineages across heterogeneous `rope_theta in {10k, 100k}` at `0` gradient steps and adds an analytical 2-gram `2D-RoPE` induction circuit (`87.11%` unconfounded twin-swapped exchangeable bigram accuracy against a `<= 50.00%` `B`-only ceiling). |
| **AQLM** ([Egiazarian et al., ICML 2024](../../A_related_works/2024_Egiazarian_AQLM_Additive_Quantization.pdf)) | Multi-codebook additive vector quantization of a single existing pretrained checkpoint with blockwise SGD fine-tuning | Iterative beam search + continuous codebook/norm SGD | Quantizes a pre-existing model in place; `fisher_rvq_6bit_resynthesis` synthesizes a new `12`-layer `d=640` multi-donor architecture at extrapolated signed coordinates $z^\star = (0.32, 0.95, -0.27)$ with half-split RoPE-pair grouping, skew-orthogonal $J_{512}$ skip decoupling, and `0`-gradient closed-loop LogitBoost/`RMSNorm` calibration on the physical `6.050463`-bit `FRVQP001` archive. |
| **QuIP#** ([Tseng et al., ICML 2024](../../A_related_works/2024_Tseng_QuIP_Sharp_Lattice_Codebooks.pdf)) | Randomized Hadamard incoherence preprocessing + $E_8$ lattice vector quantization + cross-layer fine-tuning | Post-quantization SGD fine-tuning for sharp sub-4-bit retention | Highlights incoherence and Hessian weighting; our Fisher-weighted 2-stage Residual PVQ preserves `SO(2)` rotary plane pairs directly (`q_proj` relative $L_2$ error `0.0207` at `0` gradient steps), though without post-quantization SGD fine-tuning downstream reasoning lags full pretrained baselines. |

---

## 4. Stage-1 Open-Development Exploratory Findings, LODO Distinction, and Falsified Hypotheses

All `48` Stage-1 exploratory development receipts and leave-one-donor-out (`LODO`) / seam ablation reports are preserved with their original raw SHA-256 digests under [`evidence/stage1_exploratory_ledger/stage1_exploratory_manifest.json`](evidence/stage1_exploratory_ledger/stage1_exploratory_manifest.json):

1. **Linear Orthogonal Procrustes Seams Falsified Across Multi-Donor Depth Stages (`nonlinear_silu_seams_step01` and `step04_lodo_and_seam_ablations`):**
   - Pure consecutive linear Procrustes stitching collapsed final Layer-30 consensus cosine to `0.0365` (`113,480.84` Stage-1 WikiText-2 token PPL). Holding unrolled Wiener-shrunk $O(576)$ gauges fixed, linear seams left mean post-seam cosine at `0.6253` (`6,238.87` diagnostic PPL), whereas closed-form `Cholesky` `SiLU` seams lifted post-seam cosine to `0.9047` (`3,296.98` PPL) and `Cholesky + 3-Step ALS` lifted it to `0.9420` (`3,280.61` PPL).
2. **Fixed-Checkpoint LODO Circuit Knockout vs 2-Donor Recompilation (`progressive_block_booster`, `nonlinear_silu_seams`, and `disjoint_circuit_council`):**
   - **Fixed-checkpoint circuit knockout** tests whether an already-compiled 3-donor student actively uses each donor's embedded circuit channels, whereas **2-donor recompilation** asks whether refitting from scratch on `2` homogeneous donors yields lower standalone perplexity than mixing `3` heterogeneous lineages.
   - In `progressive_block_booster`, fixed-checkpoint circuit knockout degraded disjoint diagnostic PPL for all `3/3` donors (`341.78 -> 390.06, 419.57, 575.05`), whereas **`2/3` 2-donor recompilations improved disjoint diagnostic perplexity** (`341.78 -> 324.31` dropping `donor_01`, `331.03` dropping `donor_02`, and `371.52` dropping `donor_03`).
   - In `nonlinear_silu_seams`, 2-donor recompilation without `donor_01` (`3,280.61 -> 3,407.15` PPL; consensus top-64 KL `1.7033 -> 1.7477`) and without `donor_03` degraded both perplexity and 3-donor teacher KL, whereas **dropping `donor_02` (`rope_theta = 100k`) in 2-donor recompilation improved diagnostic perplexity (`3,280.61 -> 2,959.68`) while worsening 3-donor consensus teacher KL (`1.7033 -> 1.7761`)** because the two remaining `rope_theta = 10k` donors shared homogeneous rotary frequencies.
   - In `disjoint_circuit_council`, all `3/3` 2-donor recompilations degraded disjoint diagnostic PPL (`6,586.91 -> 11,634.57, 9,278.91, 11,231.21`), while uncalibrated fixed-checkpoint slot knockout degraded `2/3` donors (`7,460.62` and `9,394.15`, vs `5,788.18` when zeroing `donor_02` slots). Multi-donor compilation therefore demonstrates active 3-donor circuit utilization without establishing universal 3-over-2 donor Pareto dominance under heterogeneous rotary bases.
3. **Coordinate-Wise Adam Explosion on $\mathfrak{so}(576)$ vs $O(576)$-Equivariant Scalar-RMS Momentum (`progressive_block_booster`):**
   - Per-entry `exp_avg_sq` across `331,776` skew-symmetric tangent coordinates amplified near-zero off-diagonal noise to unit step size (`probe_top1` oscillating `0.96 <-> 0.17`). Replacing elementwise preconditioning with a single Frobenius-norm scalar RMS per layer inside $\mathfrak{so}(576)$ + polar retraction converged smoothly.
4. **Forced `32 -> 32` Bijective RoPE Assignment Across `theta = 100k` vs `10k` Falsified:**
   - Bijective Hungarian matching wrapped `donor_02`'s `6` highest-energy stationary DC rotary pairs (`j = 26..31`) into skipped high-frequency student slots until replaced by collision-free `26`-subspace orthogonal projection (`100000^{-2j/64} = 10000^{-2(1.25 j)/64}`).
5. **1-Gram Copy Stopword Over-Triggering (`547,023.78` PPL Spike in `nonlinear_silu_seams_step03`) vs Prior-Compensated 2-Gram `(A, B)` Copy Head (`step04`):**
   - Uncapped `+20` 1-gram copy logits fired repeatedly on prose stopwords (`" the"`, `" of"`, `","`). Requiring joint `(A, B)` bigram matching (`82% B + 18% A` for sentence-initial leading-space BPE robustness) with a `+7.55` prior-compensated logit ceiling cut Stage-1 WikiText-2 PPL by `54.2x` while achieving **`223 / 256` (`87.11%`, `0.0%` `B`-foil capture)** on the Stage-2 twin-swapped exchangeable bigram induction suite.
6. **Low-Ridge Closed-Loop Overfitting (`fisher_rvq_resynthesis_step02`) and Uncalibrated Beacon Priors (`step04`):**
   - Weak ridge regularization (`0.24 / 0.30`) memorized conditioning tokens (`train_nll = 0.473`) while degrading out-of-domain perplexity (`16,644 -> 21,031`). Stronger Tikhonov damping (`4.0 / 6.0`) and channel-`512` log-unigram temperature calibration (`0.55 -> 0.115`) restored out-of-domain generalization.
7. **Empirical Black-Box Lexical Rank-Projection Curve (`basisbank_hypernetwork`):**
   - Empirically projecting the 3-teacher black-box logits onto rank `r_v` in this setup yielded unseen-prose perplexity of `251.44` at `r_v = 64`, `136.16` at `r_v = 128`, `65.51` at `r_v = 256`, `42.03` at `r_v = 384`, and `30.45` at `r_v = 512` (against `14.02` unprojected teacher PPL). This empirical trade-off curve motivates full-rank or higher-rank lexical bases when targeting `< 35` token PPL in this setup, without establishing a general lower-bound or impossibility theorem.

---

## 5. Single-Use Stage-2 Confirmatory Scoreboard (`62`-Doc & `60`-Doc Unseen WikiText-2, `lm_eval == 0.4.13`, `N = 256` Exchangeable Twin-Swap Induction, `N = 64` Fluency)

Executed once on unmodified upstream `lm_eval == 0.4.13` (`0`-shot `wikitext`, `arc_challenge` `N=1,172`, `arc_easy` `N=2,376`, `piqa` `N=1,838`, `hellaswag` `N=10,042` with **zero `--limit`**; `5`-shot `gsm8k` `N=1,319` with empirical `64`-item operational saturation timing for the `9` excluded checkpoints in [`evidence/stage2_confirmatory/gsm8k_exclusion_operational_audit.json`](evidence/stage2_confirmatory/gsm8k_exclusion_operational_audit.json), `295.4s - 1,566.7s > 180.0s` projected). Because `11` Stage-1 passages (`wikitext2_heldout.json`) occur in `2 / 62` upstream WikiText-2 test documents (`doc_id = 1` *Du Fu* and `doc_id = 2` *Kiss You (One Direction song)*, `36,840 / 1,290,527` bytes = `2.8546%`), both the unmodified `62`-document score and the **strictly unseen `60`-document disjoint score** ([`evidence/stage2_confirmatory/wikitext_60doc_disjoint_sensitivity.json`](evidence/stage2_confirmatory/wikitext_60doc_disjoint_sensitivity.json)) are reported side by side. Likewise, because the legacy `variable_offset_induction_256` suite allowed a `1`-token positional shortcut (`copy successor of B nearest body-word index 24` = `247 / 256 = 96.4844%` ignoring `A`), bigram induction is scored on the `128`-pair (`N = 256`) **twin-swapped exchangeable suite** (`<= 50.00%` `B`-only ceiling; [`evidence/stage2_confirmatory/exchangeable_bigram_induction_receipt.json`](evidence/stage2_confirmatory/exchangeable_bigram_induction_receipt.json)).

| Model ID | WikiText `62`-Doc Byte PPL | WikiText `60`-Doc Unseen Byte PPL (`[95% CI]`) | ARC-C / ARC-E `acc_norm` | PIQA / HellaSwag `acc_norm` | GSM8K `flex` / `strict` (`N=1319`) | Exchangeable Twin-Swap Induction (`N=256`) | Non-Degen Fluency (`N=64`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `progressive_block_booster` | `5.3142` | `5.3109` `[5.1541, 5.4906]` | `0.2517` / `0.2630` | `0.5207` / `0.2581` | `EXCLUDED_PREREGISTERED_NON_EOS_COLLAPSE` | `0.0000` `[0.0000, 0.0148]` | `0.0000` `[0.0000, 0.0566]` |
| `disjoint_circuit_council` | `6.6444` | `6.6440` `[6.4248, 6.8947]` | `0.2602` / `0.2630` | `0.5038` / `0.2644` | `EXCLUDED_PREREGISTERED_NON_EOS_COLLAPSE` | `0.0000` `[0.0000, 0.0148]` | `0.0000` `[0.0000, 0.0566]` |
| `nonlinear_silu_seams` | `6.5176` | `6.5193` `[6.3160, 6.7656]` | `0.2628` / `0.2782` | `0.5147` / `0.2692` | `EXCLUDED_PREREGISTERED_NON_EOS_COLLAPSE` | **`0.8711`** `[0.8245, 0.9067]` | `0.0000` `[0.0000, 0.0566]` |
| `ssm_to_transformer_zero_sgd` | `4.5738` | `4.5669` `[4.4463, 4.7020]` | `0.2372` / `0.3018` | `0.5267` / `0.2568` | `0.0068` / `0.0000` | `0.0000` `[0.0000, 0.0148]` | **`0.2969`** `[0.1991, 0.4177]` |
| `ssm_to_transformer_functional_kl_240s` | **`3.7211`** | **`3.7163`** `[3.6203, 3.8216]` | `0.2372` / `0.2946` | `0.5277` / `0.2542` | `EXCLUDED_PREREGISTERED_NON_EOS_COLLAPSE` | `0.0000` `[0.0000, 0.0148]` | `0.0156` `[0.0028, 0.0833]` |
| `fisher_rvq_6bit_resynthesis` | `6.8946` | `6.9016` `[6.6424, 7.2033]` | `0.2551` / `0.2673` | `0.5033` / `0.2614` | `0.0114` / `0.0000` | `0.0156` `[0.0061, 0.0395]` | `0.1250` `[0.0647, 0.2277]` |
| `basisbank_hypernetwork` | `4.6790` | `4.6770` `[4.5327, 4.8467]` | `0.2218` / `0.2736` | `0.5114` / `0.2568` | `EXCLUDED_PREREGISTERED_NON_EOS_COLLAPSE` | `0.0000` `[0.0000, 0.0148]` | `0.0000` `[0.0000, 0.0566]` |
| `arch_matched_random_init` | `12.9792` | `12.9789` `[12.4067, 13.6471]` | `0.2440` / `0.2546` | `0.5218` / `0.2634` | `EXCLUDED_PREREGISTERED_NON_EOS_COLLAPSE` | `0.0000` `[0.0000, 0.0148]` | `1.0000` `[0.9434, 1.0000]`* |
| `scrambled_naive_donor_average` | `19.9548` | `19.8523` `[18.3489, 21.6068]` | `0.2406` / `0.2500` | `0.5114` / `0.2556` | `EXCLUDED_PREREGISTERED_NON_EOS_COLLAPSE` | `0.0000` `[0.0000, 0.0148]` | `0.0156` `[0.0028, 0.0833]` |
| `oracle_unscrambled_single_donor` | `1.7681` | `1.7662` `[1.7392, 1.7953]` | `0.2935` / `0.5888` | `0.6834` / `0.4308` | `0.0167` / `0.0129` | `0.2656` `[0.2153, 0.3229]` | `0.0156` `[0.0028, 0.0833]` |
| `mamba_370m_ssm_reference` | `1.7213` | `1.7197` `[1.6938, 1.7461]` | `0.2799` / `0.4819` | `0.6834` / `0.4646` | `0.0212` / `0.0038` | `0.3633` `[0.3068, 0.4238]` | `0.0000` `[0.0000, 0.0566]` |
| `mamba_130m_ssm_reference` | `1.8436` | `1.8419` `[1.8151, 1.8678]` | `0.2466` / `0.4217` | `0.6333` / `0.3510` | `0.0167` / `0.0083` | `0.2969` `[0.2442, 0.3555]` | `0.0000` `[0.0000, 0.0566]` |
| `fisher_rvq_unquantized_target` | `8.7100` | `8.7429` `[8.1684, 9.4342]` | `0.2406` / `0.2757` | `0.4935` / `0.2595` | `0.0015` / `0.0000` | `0.0156` `[0.0061, 0.0395]` | `0.0156` `[0.0028, 0.0833]` |
| `matched_random_init_sgd_240s` | `4.9436` | `4.9426` `[4.7979, 5.1051]` | `0.2372` / `0.2799` | `0.5218` / `0.2550` | `EXCLUDED_PREREGISTERED_NON_EOS_COLLAPSE` | `0.0000` `[0.0000, 0.0148]` | `0.0000` `[0.0000, 0.0566]` |
| `basisbank_matched_random_init_180s` | `4.9927` | `4.9906` `[4.8358, 5.1713]` | `0.2312` / `0.2736` | `0.5049` / `0.2568` | `EXCLUDED_PREREGISTERED_NON_EOS_COLLAPSE` | `0.0000` `[0.0000, 0.0148]` | `0.0000` `[0.0000, 0.0566]` |

*\*Untrained `arch_matched_random_init` emits high-entropy random subwords (`word_perplexity = 897,500.92`, `byte_perplexity = 12.9792`), which trivially avoid `4`-gram repetition without forming coherent prose.*

---

## 6. Full Rectangular Procrustes (`s_rect`) and Transported-Operator Anti-Cloning Summary (`3,068` Verified Stiefel Identities)

Audited across `embed_tokens`, `lm_head`, and every layer `0..L-1` (`OV` and `MLP` `down_proj / up_proj / gate_proj`) against both the `3` `O(576)`-scrambled `SmolLM` donors and the `3` oracle-unscrambled `SmolLM` donors (`max |s_rect - s_projected * sqrt(coverage)| = 9.39e-07 < 1e-6` across all `3,068` comparisons; calibrated `3`-donor `0.34/0.33/0.33` barycenter reference `s_rect = 0.9266`; Gaussian random floor `0.0635 - 0.0705` uncentered, `0.0827 - 0.0922` centered):

| Candidate / Control | Width `d` (`Vocab`) | Embed Full-Width `s_rect` (Uncent / Cent) | Embed `[:576]` Semantic `s_rect` (Uncent / Cent) | `lm_head` Full-Width `s_rect` | Max Layer `OV` Transported Cosine (Scrambled / Oracle) | Source `Mamba` Teacher `embed / lm_head / down_proj` `s_rect` |
| --- | ---: | --- | --- | --- | --- | --- |
| `progressive_block_booster` | `756` (`49152`) | `0.8407` / `0.8117` | `0.9102` / `0.8948` | `0.7536` | `0.0209` / `0.2252` (`[:576]` `s_rect=0.4585`) | N/A |
| `disjoint_circuit_council` | `864` (`49152`) | `0.9002` / `0.8440` | `0.9128` / `0.8870` | `0.1749` | `0.0230` / `0.3545` (`[:576]` `s_rect=0.3922`) | N/A |
| `nonlinear_silu_seams` | `768` (`49152`) | `0.7449` / `0.7640` | **`0.9005` / `0.8699`** | `0.2998` | `0.0152` / `0.0435` (`[:576]` `s_rect=0.3469`) | N/A |
| `fisher_rvq_6bit_resynthesis` | `640` (`49152`) | `0.7500` / `0.5682` | `0.7500` / `0.5682` | `0.9686` | `0.0066` / `0.0287` (`[:576]` `s_rect=0.3084`) | N/A |
| `basisbank_hypernetwork` | `512` (`49152`) | `0.4657` / `0.1523` | N/A (`d < 576`) | `0.4998` | `0.0058` / `0.0069` | N/A |
| `ssm_to_transformer_zero_sgd` | `1024` (`50280`) | `UNVERIFIABLE` | `UNVERIFIABLE` | `UNVERIFIABLE` | `UNVERIFIABLE` (`[:576]` `s_rect=0.4327`) | `1.0000 / 1.0000 / 0.9453` (`mamba-370m`) |
| `ssm_to_transformer_functional_kl_240s` | `768` (`50280`) | `UNVERIFIABLE` | `UNVERIFIABLE` | `UNVERIFIABLE` | `UNVERIFIABLE` (`[:576]` `s_rect=0.4224`) | `1.0000 / 1.0000 / 0.9827` (`mamba-130m`) |

---

## 7. Physical Packed Fisher-RVQ (`FRVQP001`) Bitstream Round-Trip Summary

| Metric | Verified Measurement ([`evidence/stage2_confirmatory/vq_bitstream_receipt.json`](evidence/stage2_confirmatory/vq_bitstream_receipt.json)) |
| --- | --- |
| Archive format & SHA-256 bindings | `FRVQP001` (`60500598630220aa6cdb69028dfaa20989cf9b2d7517b4f232d566b8f87108e0`; promoted `pack_frvqp001_archive` canonical order `4a47de3465a08e8619a81947e8b944c0a07feeb9466c853cd8fa1a206394767f`; `111`-tensor decoded `bf16` manifest `55031561d85f3f486afa6dc784e0553b5714ffce00e5c73c0941f4ed4d4a535d`) |
| Physical archive bytes / model params | `93,690,688` bytes across `123,879,040` parameters (`86` quantized `2D` matrices + `16,000` `fp16` `1D` RMSNorm weights) |
| Full-archive effective bitrate | **`6.050463` bits / parameter** (`6.048860` bits / `2D` parameter; `176,128` codebook centroids = `86 * 2 * 16 * 64`) |
| Pure pre-calibration `2D` weight reconstruction vs combined calibrated behavioral comparison | **`0.060159` `fp32` / `0.060108` exact `fp64`-accumulated `bf16` (`0.060090` `fp32`-accumulated) relative $L_2$ error**; combined 6-bit VQ + post-quantization closed-loop readout/`RMSNorm` (`0.80`) unseen `60`-doc byte PPL `6.9016` vs open-loop `fisher_rvq_unquantized_target` `8.7429` (`60`-doc ratio `0.7894` `[0.7536, 0.8234]`) |

---

## 8. Claim Boundaries and Offline Verification

1. **Confirmed Positive Claims (Qualified by `60`-Doc Unseen WikiText-2, Exchangeable Twin-Swap Induction, and Equal-Polishing-Wall-Clock Scope):** All `10/10` strict initial `dea2dae0` primary paired WikiText-2 byte-perplexity bootstrap `95%` CIs and `2/2` amended superiority contrasts exclude `1.0` on both the unmodified `62`-document split and the strictly unseen `60`-document disjoint subset (`0.2675` to `0.9240` across strict primary contrasts; `0.7519` `[0.7448, 0.7588]` for `ssm_to_transformer_functional_kl_240s` vs `matched_random_init_sgd_240s` under equal `~240s` polishing wall-clock plus `132.371s` compile preprocessing, `387 vs 320` steps, and frozen transferred Mamba lexical weights; `0.9372` `[0.9337, 0.9407]` for `16.25x`-compressed `r_v = 64` `basisbank_hypernetwork` vs `basisbank_matched_random_init_180s` under Amendment `A1`, while `ssm_to_transformer_zero_sgd` remains `2.6557x` `[2.5741, 2.7509]` above its `Mamba-370M` teacher); `0`-gradient `nonlinear_silu_seams` confirms **`87.11%` (`223 / 256`, `109 / 128` both-twins-correct, `0.0%` `B`-foil capture, `p_holm_strict = 9.05e-66`)** on the unconfounded twin-swapped exchangeable bigram induction suite (`<= 50.00%` `B`-only ceiling, withdrawing bigram-discrimination claims on the disclosed position-confounded legacy suite); and `0`-gradient `ssm_to_transformer_zero_sgd` confirms **`29.69%` (`19 / 64`, `p_holm_strict = 2.10e-4`)** non-degenerate open-ended continuations.
2. **Strict Negative / Boundary Claims:** `0 / 40` multiple-choice comparisons in the strict `10`-contrast (`61`-test) primary family achieve Holm-corrected ($\alpha = 0.05$) superiority over paired random-init or scrambled-average controls (and the sole `p_holm_reconciled < 0.05` multiple-choice contrast in the `13`-contrast reconciled family is the cross-tokenizer `ssm_zero_sgd_vs_random_init` `arc_easy` comparison where `ssm_to_transformer_zero_sgd` retains pretrained `Mamba-370M` lexical embeddings/head, without beating same-tokenizer `matched_random_init_sgd_240s`, `p_holm_strict = 0.574`); all candidates remain far below pretrained `SmolLM2-135M` and `Mamba-130M/370M` teachers; all evaluated compiled models score `0.0000` (`0 / 1,319`) on strict-match `gsm8k` (with zero math or code capability claimed); `2/3` `progressive_block_booster` 2-donor recompilations and `Drop-02` `nonlinear_silu_seams` 2-donor recompilation improved Stage-1 diagnostic perplexity despite fixed-checkpoint circuit knockout confirming 3-donor circuit utilization; and `nonlinear_silu_seams` / `progressive_block_booster` / `disjoint_circuit_council` retain `0.9005 - 0.9128` `[:576]` semantic-subspace alignment alongside lower full-width `s_rect`.
3. **Offline Verification:** Run `python score_frozen.py --verify` (or `python -m tooling.prescale_readiness replay --verify` from the repository root) to verify all `122` domain package source digests, all `SHA256SUMS` Stage-1 and Stage-2 receipts, all `3,068` rectangular Procrustes Stiefel identities (`<= 1e-5`), packed `FRVQP001` byte and `111`-tensor `bf16` SHA-256 accounting, `60`-document unseen WikiText-2 disjoint bootstrap sensitivity, `<= 50.00%` twin-swap induction symmetry ceilings, `gsm8k` `> 180s` operational timing, and exact dual-family McNemar/Holm statistics without network access, `.git` metadata, or checkpoint weights.
