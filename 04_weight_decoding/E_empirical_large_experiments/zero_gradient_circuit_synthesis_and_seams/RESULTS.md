# Stage-2 Confirmatory Results: Zero-Gradient Circuit Synthesis, Nonlinear Depth Seams, Cross-Species Trajectory Compilation, Packed VQ Resynthesis, and Factorized Hypernetwork Generation

## 1. Executive Summary

This report records the single-use Stage-2 confirmatory evaluation (`lm_eval == 0.4.13`), strictly unseen `60`-document WikiText-2 disjoint sensitivity analysis, unconfounded twin-swapped exchangeable bigram induction evaluation (`N = 256` = `128` twin pairs), full layer-by-layer rectangular Stiefel Procrustes and transported-operator anti-cloning audits (`3,068` verified Stiefel identities), physical packed residual vector-quantized (`FRVQP001`) bitstream round-trip verification, operational `gsm8k` exclusion timing audit, and dual-family Holm-corrected item-level paired statistical tests specified in [`PROTOCOL.md`](PROTOCOL.md), [`configs/stage2_preregistration_initial.json`](configs/stage2_preregistration_initial.json) (`dea2dae0`), and [`configs/stage2_preregistration.json`](configs/stage2_preregistration.json). Fifteen frozen checkpoints (`7` synthesized/compiled `LlamaForCausalLM` candidates across four synthesis categories and `8` reference controls) were reconstructed deterministically one checkpoint at a time, hashed per tensor, audited against both scrambled and oracle-unscrambled donor pools, scored without `--limit`, and deleted immediately to preserve local storage hygiene (`>= 170.0 GiB` free SSD).

### Principal Empirical Findings

1. **WikiText-2 Byte-Perplexity Gains Persist Unchanged Across the Strictly Unseen `60`-Document Disjoint Subset (`10/10` Strict Primary Contrasts and `2/2` Amended Superiority Contrasts Exclude `1.0`):**
   - **Stage-1/Stage-2 Document Overlap Disclosure (`2 / 62` Documents):** The `11` Stage-1 exploratory development passages (`wikitext2_heldout.json`) occur inside `2` of the `62` upstream `lm_eval` WikiText-2 test articles (`doc_id = 1` *Du Fu*, `24,540` bytes, `8` passages; `doc_id = 2` *Kiss You (One Direction song)*, `12,300` bytes, `3` passages; `36,840 / 1,290,527` bytes = `2.8546%`). All unmodified `62`-document `lm_eval` receipts are preserved intact, and all WikiText confirmatory claims are qualified via the **strictly unseen `60`-document disjoint subset (`1,253,687` bytes = `97.1454%`; [`evidence/stage2_confirmatory/wikitext_60doc_disjoint_sensitivity.json`](evidence/stage2_confirmatory/wikitext_60doc_disjoint_sensitivity.json))**, where candidate byte perplexities shift by at most `-0.0069` to `+0.0070`.
   - Among `O(576)`-scrambled multi-donor compilers (`0` post-compile weight gradient steps), `progressive_block_booster` (`1,440` Riemannian $O(576)$ gauge-recovery steps, `0` weight gradient steps) reaches `60`-doc unseen WikiText-2 `byte_perplexity = 5.3109` `[5.1541, 5.4906]` (`62`-doc: `5.3142` `[5.1609, 5.4830]`; `60`-doc paired ratio `0.2675` `[0.2492, 0.2858]` vs `scrambled_naive_donor_average` at `19.8523`, and `0.4092` `[0.3972, 0.4203]` vs `arch_matched_random_init` at `12.9789`). Fully zero-gradient `nonlinear_silu_seams` (`60`-doc `6.5193` `[6.3160, 6.7656]`; `62`-doc `6.5176`) and `disjoint_circuit_council` (`60`-doc `6.6440` `[6.4248, 6.8947]`; `62`-doc `6.6444`) cut unseen `60`-doc byte perplexity by `49.8%` and `48.8%` relative to `arch_matched_random_init` and by `67.2%` and `66.5%` relative to `scrambled_naive_donor_average`.
   - Across species (`Mamba SSM -> LlamaForCausalLM`, zero pretrained Transformer weights), pure zero-gradient `1:1` compilation (`ssm_to_transformer_zero_sgd`, `606.8M`, `48` layers from `state-spaces/mamba-370m-hf`, `0` gauge and `0` weight gradient steps) reaches unseen `60`-doc `byte_perplexity = 4.5669` `[4.4463, 4.7020]` (`62`-doc `4.5738`), outperforming `240.9s`-trained `matched_random_init_sgd_240s` (`60`-doc `4.9426` `[4.7979, 5.1051]`; `60`-doc ratio `0.9240` `[0.9118, 0.9356]`) and `arch_matched_random_init` (`60`-doc ratio `0.3519` `[0.3391, 0.3641]`), while remaining `2.6557x` `[2.5741, 2.7509]` (`62`-doc `2.6572x` `[2.5778, 2.7536]`) above its pretrained `mamba_370m_ssm_reference` teacher (`60`-doc `1.7197`). Under an equal (`~240s`) polishing wall-clock budget (with `+132.371s` compile preprocessing, frozen transferred `Mamba-130M` lexical weights, `387 vs 320` steps, and dedicated Q/K learning rates; Section 4.1), `ssm_to_transformer_functional_kl_240s` (`304.0M`, `24` layers) reaches unseen `60`-doc `byte_perplexity = 3.7163` `[3.6203, 3.8216]` (`62`-doc `3.7211`; `60`-doc ratio `0.7519` `[0.7448, 0.7588]` vs `matched_random_init_sgd_240s`).
   - Decoded strictly from a physical `93,690,688`-byte (`6.050463` bits/parameter) `FRVQP001` binary archive (`pack_frvqp001_archive` / `unpack_frvqp001_archive`), zero-gradient `fisher_rvq_6bit_resynthesis` (`123.88M`) achieves unseen `60`-doc `byte_perplexity = 6.9016` `[6.6424, 7.2033]` (`62`-doc `6.8946`; `60`-doc ratio `0.5318` `[0.5238, 0.5393]` vs `arch_matched_random_init`). In the **combined discrete 6-bit quantization and post-quantization closed-loop readout/`RMSNorm` (`0.80`) calibration comparison** against open-loop `fisher_rvq_unquantized_target` (`60`-doc `8.7429`), the calibrated decoded model achieves a `60`-doc paired ratio of `0.7894` `[0.7536, 0.8234]` (`62`-doc `0.7916`), while pure pre-calibration `2D` weight reconstruction relative $L_2$ distortion is `0.060159` (`fp32` stream) and `0.060108` (exact `fp64`-accumulated `bf16`; `0.060090` `fp32`-accumulated full-model).
   - Under Amendment `A1` (`180.0s` local Apple Silicon `MPS` paired exploratory contrast), `16.25x`-compressed `basisbank_hypernetwork` (`r_v = 64`, `|\phi| = 5.42M` emitting an `88.09M` standalone `LlamaForCausalLM`) reaches unseen `60`-doc `byte_perplexity = 4.6770` `[4.5327, 4.8467]` (`62`-doc `4.6790`), improving over direct `88.09M` random-init training (`basisbank_matched_random_init_180s`, `60`-doc `4.9906` `[4.8358, 5.1713]`; `60`-doc ratio `0.9372` `[0.9337, 0.9407]`).

2. **Unconfounded Twin-Swapped Exchangeable Bigram Induction (`N = 256` = `128` Twin Pairs, `<= 50.00%` `B`-Only Symmetry Ceiling) and Non-Degenerate Fluency (`N = 64`):**
   - **Legacy Positional Shortcut Disclosure:** In the legacy `variable_offset_induction_256` suite (preserved verbatim as `induction_positional_confounded_256`), target triples `(A, B, C)` occurred in body-word indices `[4, 44]` while `1`-gram `B`-foils occurred in `[48, 56]`, allowing a `1`-token positional rule that ignores `A` (`copy successor of B nearest body-word index 24`) to score `247 / 256 = 96.4844%`. All bigram-discrimination claims on `induction_positional_confounded_256` are withdrawn.
   - **True Unconfounded Exchangeable Bigram Induction (`exchangeable_bigram_induction_256`):** On the position-balanced `128`-pair (`N = 256` unique prompts) twin-swapped suite - where every `B`-only positional heuristic (`first B`, `last prior B`, `B nearest index idx` across all token and word indices, and constant choice) is programmatically verified to score **at most `128 / 256 = 50.00%`** ([`evidence/stage2_confirmatory/exchangeable_bigram_induction_receipt.json`](evidence/stage2_confirmatory/exchangeable_bigram_induction_receipt.json)) - zero-gradient `nonlinear_silu_seams` achieves **`0.8711` (`223 / 256`, Wilson 95% CI `[0.8245, 0.9067]`; `111 / 128` early-target + `112 / 128` late-target; `109 / 128 = 85.16%` both-twins-correct pairs)** with **`0 / 256` (`0.0000`) `1`-gram `B`-foil capture** (`p_raw = 1.48e-67`, `p_holm_strict = 9.05e-66`, `p_holm_reconciled = 1.17e-65` vs both `scrambled_naive_donor_average` and `arch_matched_random_init`), exceeding pretrained `SmolLM2-135M` (`0.2656`, `68 / 256`, `B`-foil `0.0547`), `Mamba-130M` (`0.2969`, `76 / 256`, `B`-foil `0.1563`), and `Mamba-370M` (`0.3633`, `93 / 256`, `B`-foil `0.0742`). All other compiled or synthesized models score `0 / 256` to `4 / 256` (`0.0000 - 0.0156`).
   - Zero-gradient `ssm_to_transformer_zero_sgd` achieves **`0.2969` (`19 / 64`, Wilson 95% CI `[0.1991, 0.4177]`)** non-degenerate open-ended continuations across `64` unseen topics (`p_raw = 3.81e-6`, `p_holm_strict = 2.10e-4`, `p_holm_reconciled = 2.59e-4` vs `0 / 64` on `matched_random_init_sgd_240s`), and byte-decoded `fisher_rvq_6bit_resynthesis` reaches `0.1250` (`8 / 64`, `[0.0647, 0.2277]`).

3. **Null Findings on Architecture/Tokenizer-Paired Downstream Multiple-Choice Reasoning and Mathematical Problem Solving (Zero Overclaiming):**
   - Across `arc_challenge` (`N = 1,172`), `arc_easy` (`N = 2,376`), `piqa` (`N = 1,838`), and `hellaswag` (`N = 10,042`), **`0 / 40` multiple-choice tests in the strict `10`-contrast (`61`-test) initial `dea2dae0` primary family** achieve a statistically significant gain over their paired random-init or scrambled-average control after Holm correction ($\alpha = 0.05$; closest margins are `nonlinear_silu_seams` vs `scrambled_naive_donor_average` on `hellaswag`: `+1.35 pp`, `p_raw = 9.36e-4`, `p_holm_strict = 0.0505`, `p_holm_reconciled = 0.0618`; and on `arc_easy`: `+2.82 pp`, `p_raw = 1.30e-3`, `p_holm_strict = 0.0691`, `p_holm_reconciled = 0.0848`). In the `13`-contrast (`80`-test) reconciled family, the only multiple-choice contrast with `p_holm_reconciled < 0.05` is the amended exploratory cross-tokenizer comparison `ssm_zero_sgd_vs_random_init` on `arc_easy` (`0.3018` vs `0.2546`, `+4.71 pp`, `p_raw = 3.50e-6`, `p_holm_reconciled = 2.42e-4`), where `50,280`-vocab `ssm_to_transformer_zero_sgd` retains pretrained `Mamba-370M` lexical embeddings/head against an untrained `49,152`-vocab `SmolLM`-shape network - whereas against its **same-tokenizer (`50,280`-vocab) paired control `matched_random_init_sgd_240s`** (`0.3018` vs `0.2799`, `+2.19 pp`, `p_holm_strict = 0.5741`, `p_holm_reconciled = 0.6889`), no Holm-significant gain is established, and `ssm_to_transformer_zero_sgd` trails its `Mamba-370M` teacher by `-18.01 pp` on `arc_easy` (`0.3018` vs `0.4819`) and `-20.78 pp` on `hellaswag` (`0.2568` vs `0.4646`).
   - On `gsm8k` (`N = 1,319`, upstream `5`-shot), every evaluated compiled/synthesized checkpoint (`ssm_to_transformer_zero_sgd` and `fisher_rvq_6bit_resynthesis`) records **`0.0000` (`0 / 1,319`) strict-match accuracy** (`0.0068` and `0.0114` heuristic `flexible-extract` number matches), and all `9` excluded checkpoints are empirically verified by timed 1-batch (`64`-item) `lm_eval` runs (`18.14s - 79.83s/batch`, projected `295.4s - 1,566.7s > 180.0s`; Section 3.3) under `"gsm8k_status": "EXCLUDED_PREREGISTERED_NON_EOS_COLLAPSE"`. **Zero mathematical or code generation capability is claimed for any compiled or synthesized checkpoint.**

---

## 2. Taxonomy, Gradient-Stage Accounting, and Reconstructed Tensor Manifests

Every checkpoint was reconstructed deterministically into ephemeral `/private/tmp/` storage from frozen donor artifacts (verified against frozen SHA-256 donor manifests) and hashed across all tensors prior to evaluation.

| Model ID | Category / Role | Arch (`L x d / inter`) | Exact Params | Gauge Grad Steps | Weight Grad Steps | Stage-2 Tensor SHA-256 (`[:16]`) |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `progressive_block_booster` | Cat I: Scrambled-gauge multi-donor | `Llama 30 x 756 / 4608` | `492,401,700` | `1,440` | `0` | `7688f39cc5586d4b` |
| `disjoint_circuit_council` | Cat I: Scrambled-gauge multi-donor | `Llama 30 x 864 / 4608` | `562,744,800` | `0` | `0` | `0f8f60189e43d42d` |
| `nonlinear_silu_seams` | Cat I: Scrambled-gauge multi-donor | `Llama 36 x 768 / 2048` | `302,045,952` | `0` | `0` | `29ca490f5d9462f2` |
| `ssm_to_transformer_zero_sgd` | Cat II: Cross-species SSM->Llama | `Llama 48 x 1024 / 2048` | `606,831,616` | `0` | `0` | `3b249f987c4605c9` |
| `ssm_to_transformer_functional_kl_240s` | Cat II: Cross-species SSM->Llama | `Llama 24 x 768 / 3072` | `303,999,744` | `0` | `387` (`240.6s` KL + `132.4s` compile) | `059bd6970e096842` |
| `fisher_rvq_6bit_resynthesis` | Cat III: Packed 6-bit VQ resynthesis | `Llama 12 x 640 / 1792` | `123,879,040` | `0` | `0` | `55031561d85f3f48` |
| `basisbank_hypernetwork` | Cat IV: Hypernetwork (`|phi|=5.42M`) | `Llama 12 x 512 / 1536` | `88,093,184` | `0` | `168` (`180.0s` KL) | `12c19c6b3752930e` |
| `arch_matched_random_init` | Control: Random init (`seed=20261219`) | `Llama 30 x 576 / 1536` | `162,826,560` | `0` | `0` | `e6a4d0f7b2e0b26c` |
| `scrambled_naive_donor_average` | Control: Unaligned `O(576)` 3-donor avg | `Llama 30 x 576 / 1536` | `162,826,560` | `0` | `0` | `1d1a1ebca297787c` |
| `oracle_unscrambled_single_donor` | Control: `SmolLM2-135M@93efa2f0` | `Llama 30 x 576 / 1536` | `134,515,008` | `0` | Pretrained | `4eae58d50b1b9d89` |
| `mamba_370m_ssm_reference` | Control: `state-spaces/mamba-370m-hf` | `Mamba 48 x 1024` | `371,516,416` | `0` | Pretrained | `7ec08118ea566fff` |
| `mamba_130m_ssm_reference` | Control: `state-spaces/mamba-130m-hf` | `Mamba 24 x 768` | `129,135,360` | `0` | Pretrained | `3427a624dd9cead6` |
| `fisher_rvq_unquantized_target` | Control: Pre-VQ open-loop matrices | `Llama 12 x 640 / 1792` | `123,879,040` | `0` | `0` | `dd19811a9328b4e7` |
| `matched_random_init_sgd_240s` | Control: Matched `240.9s` random+KL | `Llama 24 x 768 / 3072` | `303,999,744` | `0` | `320` (`240.9s` KL) | `3c8ddd114373eca3` |
| `basisbank_matched_random_init_180s` | Control: Matched `180.0s` random+KL | `Llama 12 x 512 / 1536` | `88,093,184` | `0` | `162` (`180.0s` KL) | `aea5728baceb5cad` |

---

## 3. Stage-2 Confirmatory Scoreboard (`62`-Doc & `60`-Doc Unseen WikiText-2, Downstream `lm_eval`, Exchangeable Twin-Swap Induction, and Fluency)

All upstream `lm_eval == 0.4.13` tasks were executed unmodified (`0`-shot for `wikitext`, `arc_challenge` `N = 1,172`, `arc_easy` `N = 2,376`, `piqa` `N = 1,838`, `hellaswag` `N = 10,042`; upstream default `5`-shot for `gsm8k` `N = 1,319`) with **zero `--limit`**. Intervals in brackets are `B = 2,000` document-level percentile bootstrap `95%` CIs for both `62`-document full WikiText-2 and `60`-document strictly unseen WikiText-2 `byte_perplexity`, and Wilson `95%` CIs for binomial proportions. Exact item-specific random-chance baselines are `0.2502` (`arc_challenge`), `0.2502` (`arc_easy`), `0.5000` (`piqa`), `0.2500` (`hellaswag`), and `<= 0.5000` (`B`-only positional rule ceiling on `exchangeable_bigram_induction_256`).

| Model ID | WikiText `62`-Doc Byte PPL (`[95% CI]`) | WikiText `60`-Doc Unseen Byte PPL (`[95% CI]`) | ARC-C / ARC-E `acc_norm` | PIQA / HellaSwag `acc_norm` | GSM8K `flex` / `strict` (`N=1319`) | Exchangeable Twin-Swap Induction (`N=256`, `[95% CI]`) | Legacy Confounded Diag (`N=256`)+ | Non-Degen Fluency (`N=64`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `progressive_block_booster` | `5.3142` `[5.1609, 5.4830]` | `5.3109` `[5.1541, 5.4906]` | `0.2517` / `0.2630` | `0.5207` / `0.2581` | `EXCLUDED_PREREGISTERED_NON_EOS_COLLAPSE` | `0.0000` `[0.0000, 0.0148]` | `0.0000` | `0.0000` `[0.0000, 0.0566]` |
| `disjoint_circuit_council` | `6.6444` `[6.4317, 6.8862]` | `6.6440` `[6.4248, 6.8947]` | `0.2602` / `0.2630` | `0.5038` / `0.2644` | `EXCLUDED_PREREGISTERED_NON_EOS_COLLAPSE` | `0.0000` `[0.0000, 0.0148]` | `0.0000` | `0.0000` `[0.0000, 0.0566]` |
| `nonlinear_silu_seams` | `6.5176` `[6.3143, 6.7420]` | `6.5193` `[6.3160, 6.7656]` | `0.2628` / `0.2782` | `0.5147` / `0.2692` | `EXCLUDED_PREREGISTERED_NON_EOS_COLLAPSE` | **`0.8711`** `[0.8245, 0.9067]` | `0.9297` | `0.0000` `[0.0000, 0.0566]` |
| `ssm_to_transformer_zero_sgd` | `4.5738` `[4.4482, 4.7094]` | `4.5669` `[4.4463, 4.7020]` | `0.2372` / `0.3018` | `0.5267` / `0.2568` | `0.0068` / `0.0000` | `0.0000` `[0.0000, 0.0148]` | `0.0000` | **`0.2969`** `[0.1991, 0.4177]` |
| `ssm_to_transformer_functional_kl_240s` | **`3.7211`** `[3.6236, 3.8231]` | **`3.7163`** `[3.6203, 3.8216]` | `0.2372` / `0.2946` | `0.5277` / `0.2542` | `EXCLUDED_PREREGISTERED_NON_EOS_COLLAPSE` | `0.0000` `[0.0000, 0.0148]` | `0.0000` | `0.0156` `[0.0028, 0.0833]` |
| `fisher_rvq_6bit_resynthesis` | `6.8946` `[6.6437, 7.1873]` | `6.9016` `[6.6424, 7.2033]` | `0.2551` / `0.2673` | `0.5033` / `0.2614` | `0.0114` / `0.0000` | `0.0156` `[0.0061, 0.0395]` | `0.0234` | `0.1250` `[0.0647, 0.2277]` |
| `basisbank_hypernetwork` | `4.6790` `[4.5319, 4.8355]` | `4.6770` `[4.5327, 4.8467]` | `0.2218` / `0.2736` | `0.5114` / `0.2568` | `EXCLUDED_PREREGISTERED_NON_EOS_COLLAPSE` | `0.0000` `[0.0000, 0.0148]` | `0.0000` | `0.0000` `[0.0000, 0.0566]` |
| `arch_matched_random_init` | `12.9792` `[12.4183, 13.6332]` | `12.9789` `[12.4067, 13.6471]` | `0.2440` / `0.2546` | `0.5218` / `0.2634` | `EXCLUDED_PREREGISTERED_NON_EOS_COLLAPSE` | `0.0000` `[0.0000, 0.0148]` | `0.0000` | `1.0000` `[0.9434, 1.0000]`* |
| `scrambled_naive_donor_average` | `19.9548` `[18.4346, 21.6284]` | `19.8523` `[18.3489, 21.6068]` | `0.2406` / `0.2500` | `0.5114` / `0.2556` | `EXCLUDED_PREREGISTERED_NON_EOS_COLLAPSE` | `0.0000` `[0.0000, 0.0148]` | `0.0000` | `0.0156` `[0.0028, 0.0833]` |
| `oracle_unscrambled_single_donor` | `1.7681` `[1.7394, 1.7937]` | `1.7662` `[1.7392, 1.7953]` | `0.2935` / `0.5888` | `0.6834` / `0.4308` | `0.0167` / `0.0129` | `0.2656` `[0.2153, 0.3229]` | `0.5781` | `0.0156` `[0.0028, 0.0833]` |
| `mamba_370m_ssm_reference` | `1.7213` `[1.6943, 1.7464]` | `1.7197` `[1.6938, 1.7461]` | `0.2799` / `0.4819` | `0.6834` / `0.4646` | `0.0212` / `0.0038` | `0.3633` `[0.3068, 0.4238]` | `0.6680` | `0.0000` `[0.0000, 0.0566]` |
| `mamba_130m_ssm_reference` | `1.8436` `[1.8168, 1.8687]` | `1.8419` `[1.8151, 1.8678]` | `0.2466` / `0.4217` | `0.6333` / `0.3510` | `0.0167` / `0.0083` | `0.2969` `[0.2442, 0.3555]` | `0.6250` | `0.0000` `[0.0000, 0.0566]` |
| `fisher_rvq_unquantized_target` | `8.7100` `[8.1575, 9.3495]` | `8.7429` `[8.1684, 9.4342]` | `0.2406` / `0.2757` | `0.4935` / `0.2595` | `0.0015` / `0.0000` | `0.0156` `[0.0061, 0.0395]` | `0.0156` | `0.0156` `[0.0028, 0.0833]` |
| `matched_random_init_sgd_240s` | `4.9436` `[4.7987, 5.1055]` | `4.9426` `[4.7979, 5.1051]` | `0.2372` / `0.2799` | `0.5218` / `0.2550` | `EXCLUDED_PREREGISTERED_NON_EOS_COLLAPSE` | `0.0000` `[0.0000, 0.0148]` | `0.0000` | `0.0000` `[0.0000, 0.0566]` |
| `basisbank_matched_random_init_180s` | `4.9927` `[4.8375, 5.1564]` | `4.9906` `[4.8358, 5.1713]` | `0.2312` / `0.2736` | `0.5049` / `0.2568` | `EXCLUDED_PREREGISTERED_NON_EOS_COLLAPSE` | `0.0000` `[0.0000, 0.0148]` | `0.0000` | `0.0000` `[0.0000, 0.0566]` |

*\*Note on `arch_matched_random_init` under the mechanical fluency filter:* An untrained random network emits high-entropy uniform token draws (`word_perplexity = 897,500.92`, `byte_perplexity = 12.9792`), which trivially avoids `4`-gram repetition and `< 8`-token EOS without producing coherent language. Conversely, under pure greedy decoding (`do_sample = False`, `max_new_tokens = 128`, zero repetition penalty), pretrained small base LMs (`SmolLM2-135M`, `Mamba-130M`, `Mamba-370M`) frequently enter late-clause repetition loops by token `128`. The greedy non-degenerate gate therefore measures resistance to deterministic `128`-token greedy repetition/whitespace collapse rather than standalone semantic quality, and must always be read jointly with `wikitext` `byte_perplexity`.

*\+Note on `Legacy Confounded Diag`:* Disclosed position-confounded `induction_positional_confounded_256` receipt score (`copy successor of B nearest body-word index 24` = `247 / 256 = 96.4844%` without reading `A`); retained for archival auditability only, with all bigram-induction claims based strictly on `Exchangeable Twin-Swap Induction` (`<= 50.00%` `B`-only ceiling).

### 3.1 Twin-Swapped Exchangeable Bigram Induction Breakdown (`N = 256` = `128` Twin Pairs, `<= 50.00%` `B`-Only Ceiling)

In [`evidence/stage2_confirmatory/exchangeable_bigram_induction_receipt.json`](evidence/stage2_confirmatory/exchangeable_bigram_induction_receipt.json), every `B`-only positional rule (`first prior B`: `128 / 256`, `last prior B`: `128 / 256`, `max_idx` `B nearest token index idx`: `128 / 256`, `max_idx` `B nearest body-word index idx`: `128 / 256`, `best constant choice`: `8 / 256`) is bounded by `<= 0.5000`:

| Model ID | Total Hits (`N=256`) | Accuracy (`[Wilson 95% CI]`) | Target-Early Hits (`N=128`) | Target-Late Hits (`N=128`) | Both-Twins-Correct Pairs (`N=128`) | `1`-Gram `B`-Foil Captures (`N=256`) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `nonlinear_silu_seams` | **`223`** | **`0.8711`** `[0.8245, 0.9067]` | `111` (`86.72%`) | `112` (`87.50%`) | **`109` (`85.16%`)** | **`0` (`0.00%`)** |
| `mamba_370m_ssm_reference` | `93` | `0.3633` `[0.3068, 0.4238]` | `41` (`32.03%`) | `52` (`40.63%`) | `34` (`26.56%`) | `19` (`7.42%`) |
| `mamba_130m_ssm_reference` | `76` | `0.2969` `[0.2442, 0.3555]` | `32` (`25.00%`) | `44` (`34.38%`) | `24` (`18.75%`) | `40` (`15.63%`) |
| `oracle_unscrambled_single_donor` | `68` | `0.2656` `[0.2153, 0.3229]` | `36` (`28.13%`) | `32` (`25.00%`) | `19` (`14.84%`) | `14` (`5.47%`) |
| `fisher_rvq_6bit_resynthesis` | `4` | `0.0156` `[0.0061, 0.0395]` | `1` (`0.78%`) | `3` (`2.34%`) | `1` (`0.78%`) | `3` (`1.17%`) |
| `fisher_rvq_unquantized_target` | `4` | `0.0156` `[0.0061, 0.0395]` | `1` (`0.78%`) | `3` (`2.34%`) | `1` (`0.78%`) | `4` (`1.56%`) |
| Remaining `9` models (each) | `0` | `0.0000` `[0.0000, 0.0148]` | `0` (`0.00%`) | `0` (`0.00%`) | `0` (`0.00%`) | `0` (`0.00%`) |

### 3.2 Open-Ended Generation Gate Breakdown (`N = 64` Unseen Prompts)

| Model ID | Empty / Whitespace | Premature EOS (`< 8` tok) | `>= 0.25` 4-Gram Repetition | Surviving Non-Degenerate (`N=64`) |
| --- | ---: | ---: | ---: | ---: |
| `ssm_to_transformer_zero_sgd` | `0` | `1` | `44` | **`19` (`29.69%`)** |
| `fisher_rvq_6bit_resynthesis` | `0` | `1` | `55` | **`8` (`12.50%`)** |
| `ssm_to_transformer_functional_kl_240s` | `0` | `0` | `63` | `1` (`1.56%`) |
| `fisher_rvq_unquantized_target` | `1` | `1` | `61` | `1` (`1.56%`) |
| `oracle_unscrambled_single_donor` | `1` | `0` | `62` | `1` (`1.56%`) |
| `scrambled_naive_donor_average` | `0` | `0` | `63` | `1` (`1.56%`) |
| `progressive_block_booster` | `0` | `0` | `64` | `0` (`0.00%`) |
| `disjoint_circuit_council` | `7` | `0` | `64` | `0` (`0.00%`) |
| `nonlinear_silu_seams` | `5` | `0` | `64` | `0` (`0.00%`) |
| `basisbank_hypernetwork` | `17` | `0` | `64` | `0` (`0.00%`) |
| `matched_random_init_sgd_240s` | `57` | `0` | `64` | `0` (`0.00%`) |
| `basisbank_matched_random_init_180s` | `63` | `0` | `64` | `0` (`0.00%`) |
| `mamba_370m_ssm_reference` | `0` | `0` | `64` | `0` (`0.00%`) |
| `mamba_130m_ssm_reference` | `0` | `0` | `64` | `0` (`0.00%`) |
| `arch_matched_random_init` | `0` | `0` | `0` | `64` (`100.00%`, incoherent random tokens) |

### 3.3 Operational `gsm8k` Exclusion Timing Audit (`9` Excluded Models, `batch_size = 64`)

Every excluded model was benchmarked on `1` unmodified `lm_eval` `gsm8k` batch (`64` items, `max_gen_toks = 256` on `mps`) in [`evidence/stage2_confirmatory/gsm8k_exclusion_operational_audit.json`](evidence/stage2_confirmatory/gsm8k_exclusion_operational_audit.json). Because Hugging Face batched autoregressive decoding runs until every sequence in the `64`-item batch emits a token-level `<EOS>` or reaches `256` new tokens (applying string stop sequences such as `"\n\n"` only during post-generation truncation), non-EOS models saturate `256`-token batch generation and exceed the preregistered `180.0s` full-suite (`N = 1,319`) wall-clock ceiling (`0 / 64` `flexible-extract` and `0 / 64` `strict-match` across all `9` probes):

| Excluded Model ID | Measured `64`-Item Batch Sec | Projected Full `N=1,319` Sec (`> 180s`) | Mean Post-Stop Tokens | Post-Stop String/EOS Hit Rate | `4`-Gram Repetition Collapse Rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| `progressive_block_booster` | `79.83s` | `1,566.7s` | `256.00` | `0.0000` | `1.0000` |
| `disjoint_circuit_council` | `79.56s` | `1,561.1s` | `9.42` | `1.0000` (string stop post-`256` batch) | `0.0781` |
| `nonlinear_silu_seams` | `47.21s` | `894.6s` | `204.05` | `0.3125` | `1.0000` |
| `arch_matched_random_init` | `34.53s` | `633.3s` | `267.70` | `0.0000` | `0.0000` (uniform random salad) |
| `scrambled_naive_donor_average` | `32.75s` | `596.6s` | `258.81` | `0.0000` | `1.0000` |
| `matched_random_init_sgd_240s` | `31.26s` | `565.9s` | `32.00` | `1.0000` (newline loop post-`256` batch) | `1.0000` |
| `ssm_to_transformer_functional_kl_240s` | `31.15s` | `563.5s` | `244.97` | `0.4688` | `1.0000` |
| `basisbank_matched_random_init_180s` | `18.35s` | `299.8s` | `70.00` | `0.9688` | `1.0000` |
| `basisbank_hypernetwork` | `18.14s` | `295.4s` | `212.94` | `0.9531` | `1.0000` |

---

## 4. Reconciled Paired Contrasts (`10` Strict Initial `dea2dae0` Primary + `3` Amended Exploratory = `13` Total)

Dual-family Holm step-down multiplicity correction ($\alpha = 0.05$) was applied separately across **(a) the strict `10`-contrast (`61`-test) initial `dea2dae0` primary family** (`p_holm_strict`) and **(b) the complete `13`-contrast (`80`-test) reconciled family** (`p_holm_reconciled`) in [`evidence/stage2_confirmatory/statistical_summary.json`](evidence/stage2_confirmatory/statistical_summary.json).

| Family | Contrast (`Candidate` vs `Control`) | `62`-Doc WikiText Byte-PPL Ratio (`[95% CI]`) | `60`-Doc Unseen Byte-PPL Ratio (`[95% CI]`) | Best Multiple-Choice $\Delta$ (`Task`, `p_raw`, `p_holm_strict` / `p_holm_rec`) | Exchangeable Induction $\Delta$ (`p_holm_strict` / `p_holm_rec`) | Non-Degen Fluency $\Delta$ (`p_holm_strict` / `p_holm_rec`) |
| --- | --- | --- | --- | --- | --- | --- |
| Primary (`dea2dae0`) | `progressive_block_booster` vs `scrambled_naive_donor_average` | **`0.2663`** `[0.2493, 0.2842]` | **`0.2675`** `[0.2492, 0.2858]` | `+0.0130` (`arc_easy`, `p=0.184`, `1.000` / `1.000`) | `0.0000` (`1.000` / `1.000`) | `-0.0156` (`1.000` / `1.000`) |
| Primary (`dea2dae0`) | `progressive_block_booster` vs `arch_matched_random_init` | **`0.4094`** `[0.3979, 0.4201]` | **`0.4092`** `[0.3972, 0.4203]` | `+0.0084` (`arc_easy`, `p=0.386`, `1.000` / `1.000`) | `0.0000` (`1.000` / `1.000`) | `-1.0000` (`6.40e-18` / `8.02e-18`, ctrl random) |
| Primary (`dea2dae0`) | `disjoint_circuit_council` vs `scrambled_naive_donor_average` | **`0.3330`** `[0.3139, 0.3526]` | **`0.3347`** `[0.3139, 0.3547]` | `+0.0196` (`arc_challenge`, `p=0.109`, `1.000` / `1.000`; `hellaswag` `+0.0088`, `p=0.0252`, `1.000` / `1.000`) | `0.0000` (`1.000` / `1.000`) | `-0.0156` (`1.000` / `1.000`) |
| Primary (`dea2dae0`) | `disjoint_circuit_council` vs `arch_matched_random_init` | **`0.5119`** `[0.5030, 0.5202]` | **`0.5119`** `[0.5027, 0.5205]` | `+0.0162` (`arc_challenge`, `p=0.166`, `1.000` / `1.000`) | `0.0000` (`1.000` / `1.000`) | `-1.0000` (`6.40e-18` / `8.02e-18`, ctrl random) |
| Primary (`dea2dae0`) | `nonlinear_silu_seams` vs `scrambled_naive_donor_average` | **`0.3266`** `[0.3059, 0.3474]` | **`0.3284`** `[0.3064, 0.3500]` | `+0.0282` (`arc_easy`, `p=1.30e-3`, `0.0691` / `0.0848`; `hellaswag` `+0.0135`, `p=9.36e-4`, `0.0505` / `0.0618`) | **`+0.8711`** (`9.05e-66` / `1.17e-65`) | `-0.0156` (`1.000` / `1.000`) |
| Primary (`dea2dae0`) | `nonlinear_silu_seams` vs `arch_matched_random_init` | **`0.5022`** `[0.4906, 0.5126]` | **`0.5023`** `[0.4908, 0.5134]` | `+0.0236` (`arc_easy`, `p=3.32e-3`, `0.169` / `0.206`) | **`+0.8711`** (`9.05e-66` / `1.17e-65`) | `-1.0000` (`6.40e-18` / `8.02e-18`, ctrl random) |
| Primary (`dea2dae0`) | `ssm_to_transformer_zero_sgd` vs `matched_random_init_sgd_240s` | **`0.9252`** `[0.9139, 0.9374]` | **`0.9240`** `[0.9118, 0.9356]` | `+0.0219` (`arc_easy`, `p=0.0115`, `0.574` / `0.689`) | `0.0000` (`1.000` / `1.000`) | **`+0.2969`** (`2.10e-4` / `2.59e-4`) |
| Primary (`dea2dae0`) | `ssm_to_transformer_functional_kl_240s` vs `matched_random_init_sgd_240s` (equal `~240s` polish wall-clock) | **`0.7527`** `[0.7453, 0.7595]` | **`0.7519`** `[0.7448, 0.7588]` | `+0.0147` (`arc_easy`, `p=0.0982`, `1.000` / `1.000`) | `0.0000` (`1.000` / `1.000`) | `+0.0156` (`1.000` / `1.000`) |
| Primary (`dea2dae0`) | `fisher_rvq_6bit_resynthesis` vs `arch_matched_random_init` | **`0.5312`** `[0.5232, 0.5385]` | **`0.5318`** `[0.5238, 0.5393]` | `+0.0126` (`arc_easy`, `p=0.200`, `1.000` / `1.000`) | `+0.0156` (`1.000` / `1.000`) | `-0.8750` (`1.55e-15` / `1.97e-15`, ctrl random) |
| Primary (`dea2dae0`) | `fisher_rvq_6bit_resynthesis` vs `fisher_rvq_unquantized_target` (combined VQ + closed-loop cal) | **`0.7916`** `[0.7580, 0.8241]` | **`0.7894`** `[0.7536, 0.8234]` | `+0.0145` (`arc_challenge`, `p=0.107`, `1.000` / `1.000`) | `0.0000` (`1.000` / `1.000`) | `+0.1094` (`p=0.0391`, `1.000` / `1.000`) |
| Amended (`A2`) | `ssm_to_transformer_zero_sgd` vs `arch_matched_random_init` (cross-tokenizer `50,280` vs `49,152`) | **`0.3524`** `[0.3404, 0.3642]` | **`0.3519`** `[0.3391, 0.3641]` | `+0.0471` (`arc_easy`, `p=3.50e-6`, `N/A` / `2.42e-4`, transferred Mamba lexical table) | `0.0000` (`N/A` / `1.000`) | `-0.7031` (`N/A` / `3.98e-12`, ctrl random) |
| Amended (`A2`, Teacher Ceiling) | `ssm_to_transformer_zero_sgd` vs `mamba_370m_ssm_reference` | `2.6572` `[2.5778, 2.7536]` | `2.6557` `[2.5741, 2.7509]` | `-0.0427` (`arc_challenge`, `p=5.01e-3`, `N/A` / `0.306`; `arc_easy` `-0.1801`, `3.21e-55`) | `-0.3633` (`N/A` / `1.51e-26`) | `+0.2969` (`N/A` / `2.59e-4`, greedy 128-tok) |
| Amended (`A1`) | `basisbank_hypernetwork` vs `basisbank_matched_random_init_180s` (`r_v=64`, `180.0s` MPS) | **`0.9372`** `[0.9339, 0.9410]` | **`0.9372`** `[0.9337, 0.9407]` | `+0.0065` (`piqa`, `p=0.446`, `N/A` / `1.000`) | `0.0000` (`N/A` / `1.000`) | `0.0000` (`N/A` / `1.000`) |

### 4.1 Scope Qualification on the `~240s` Matched-Polishing-Wall-Clock SSM Comparison (`ssm_functional_kl_vs_matched_random_sgd`)

`ssm_to_transformer_functional_kl_240s` and `matched_random_init_sgd_240s` share the identical `24`-layer `LlamaForCausalLM` architecture (`303,999,744` parameters), `MPS` hardware, single-pass multi-domain sequence stream, `Mamba-130M` top-`48` soft-teacher KL + CE loss, and `~240s` polishing wall-clock (`240.585s` vs `240.914s`), but differ across five optimization dimensions:

| Optimization Dimension | `ssm_to_transformer_functional_kl_240s` | `matched_random_init_sgd_240s` |
| --- | --- | --- |
| Closed-form compilation preprocessing | `132.371s` (`1:1` rotary Fourier SVD + ALS/Bayesian ridge) | `0.000s` (fresh random init, `seed = 20261219`) |
| Polishing wall-clock / total pipeline wall-clock | `240.585s` / `372.956s` | `240.914s` / `240.914s` |
| Completed optimizer steps & polishing tokens | `387` steps (`647,264` tokens) | `320` steps (`536,224` tokens) |
| Lexical weights (`embed_tokens`, `lm_head`) | Frozen (`requires_grad = False`), transferred from `Mamba-130M` | Unfrozen (`requires_grad = True`), trained from random init |
| Head seeding, learning rates, and weight decay | Hybrid LTI/selective head init; `4.8e-4` (`1.2e-3` QK, `8.0e-5` bias), `WD = 0.0` | Standard random init; uniform `6.0e-4`, `WD = 0.01` |

Consequently, the `0.7519` (`60`-doc) / `0.7527` (`62`-doc) byte-perplexity ratio establishes **superior end-to-end perplexity under an equal (`~240s`) polishing wall-clock budget (plus `132.371s` closed-form compile preprocessing)**, and **does not isolate pure weight-initialization causality** under fixed steps, fixed tokens, and identical trainable parameter masks.

---

## 5. Full Rectangular Procrustes and Transported-Operator Anti-Cloning Audit (`3,068` Verified Stiefel Identities)

Every checkpoint was audited across `embed_tokens`, `lm_head`, and all layers `0..L-1` (`OV` and `MLP` `down_proj`, `up_proj`, `gate_proj`) against **both** the three `O(576)`-scrambled `SmolLM` donors and the three upstream oracle-unscrambled `SmolLM` donors (plus the source `Mamba` SSM teacher for `50,280`-vocab checkpoints) using the rank-$\min(d_c, d_d)$ Stiefel singular-frame decomposition in `weight_decoding.orthogonal_gauge_recovery.audit_rectangular_procrustes`. Across all **`3,068`** recorded `OK` rectangular Procrustes comparisons (`15` models, both `d_c >= d_d` and `d_c < d_d`, tall and wide matrices), the Stiefel Parseval identity $|s_{\mathrm{rect}} - s_{\mathrm{projected}}\sqrt{\mathrm{coverage}}|$ holds to **`max = 9.39e-07 < 1e-6`** (`0` violations; verified <= `1e-5` in [`score_frozen.py`](score_frozen.py)), and `compare_transported_operator` rejects any missing, zero, or non-orthonormal transport frame with explicit `"UNVERIFIABLE"` status.

For reference, an aligned `0.34 / 0.33 / 0.33` three-donor `SmolLM` barycenter has `max_single_donor_embed_s_rect = 0.9266`, while finite-sample Gaussian random floors at `[49152, d]` are `0.0635 - 0.0705` (uncentered) and `0.0827 - 0.0922` (row-centered).

| Model ID | Hidden `d` (`Vocab`) | Embed Full-Width `s_rect` (Uncent / Cent) vs SmolLM | Embed `[:576]` Semantic `s_rect` (Uncent / Cent) | `lm_head` Full-Width `s_rect` (Uncent) | Max Layer `OV` Transported Cosine (Scrambled / Oracle) | Max Layer `MLP` Transported Cosine (`down` / `up` / `gate`, Oracle) | Source `Mamba` Teacher `embed` / `lm_head` / Mean `down_proj` `s_rect` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `progressive_block_booster` | `756` (`49152`) | `0.8407` / `0.8117` | `0.9102` / `0.8948` | `0.7536` | `0.0209` / `0.2252` (`[:576]` `s_rect=0.4585`) | `0.9529` / `0.5623` / `0.6389` | N/A (`SmolLM` vocab) |
| `disjoint_circuit_council` | `864` (`49152`) | `0.9002` / `0.8440` | `0.9128` / `0.8870` | `0.1749` | `0.0230` / `0.3545` (`[:576]` `s_rect=0.3922`) | `0.9696` / `0.6918` / `0.8138` | N/A (`SmolLM` vocab) |
| `nonlinear_silu_seams` | `768` (`49152`) | `0.7449` / `0.7640` | **`0.9005` / `0.8699`** | `0.2998` | `0.0152` / `0.0435` (`[:576]` `s_rect=0.3469`) | `0.7207` / `0.7905` / `0.7119` | N/A (`SmolLM` vocab) |
| `fisher_rvq_6bit_resynthesis` | `640` (`49152`) | `0.7500` / `0.5682` | `0.7500` / `0.5682` | `0.9686` | `0.0066` / `0.0287` (`[:576]` `s_rect=0.3084`) | `0.1944` / `0.7428` / `0.7403` | N/A (`SmolLM` vocab) |
| `basisbank_hypernetwork` | `512` (`49152`) | `0.4657` / `0.1523` | N/A (`d = 512 < 576`) | `0.4998` | `0.0058` / `0.0069` | `0.3763` / `0.3893` / `0.3998` | N/A (`SmolLM` vocab) |
| `ssm_to_transformer_zero_sgd` | `1024` (`50280`) | `UNVERIFIABLE` (`50280!=49152`) | `UNVERIFIABLE` | `UNVERIFIABLE` | `UNVERIFIABLE` (`[:576]` `s_rect=0.4327`) | `UNVERIFIABLE` | `1.0000` / `1.0000` / `0.9453` (`mamba-370m`) |
| `ssm_to_transformer_functional_kl_240s` | `768` (`50280`) | `UNVERIFIABLE` (`50280!=49152`) | `UNVERIFIABLE` | `UNVERIFIABLE` | `UNVERIFIABLE` (`[:576]` `s_rect=0.4224`) | `UNVERIFIABLE` | `1.0000` / `1.0000` / `0.9827` (`mamba-130m`) |
| `arch_matched_random_init` | `576` (`49152`) | `0.0846` / `0.0903` | `0.0846` / `0.0903` | `0.0749` | `0.0062` / `0.0059` (`[:576]` `s_rect=0.4457`) | `0.8774` / `0.6234` / `0.5591` | N/A |
| `scrambled_naive_donor_average` | `576` (`49152`) | `0.8949` / `0.8773` | `0.8949` / `0.8773` | `0.8552` | `0.5416` / `0.0063` (`[:576]` `s_rect=0.4334`) | `0.8828` / `0.5107` / `0.4716` | N/A |
| `oracle_unscrambled_single_donor` | `576` (`49152`) | `1.0000` / `1.0000` | `1.0000` / `1.0000` | `1.0000` | `0.0440` / `1.0000` | `1.0000` / `1.0000` / `1.0000` | N/A |
| `fisher_rvq_unquantized_target` | `640` (`49152`) | `0.7460` / `0.5641` | `0.7460` / `0.5641` | `0.9698` | `0.0076` / `0.0124` (`[:576]` `s_rect=0.2153`) | `0.2184` / `0.7747` / `0.7856` | N/A |
| `matched_random_init_sgd_240s` | `768` (`50280`) | `UNVERIFIABLE` (`50280!=49152`) | `UNVERIFIABLE` | `UNVERIFIABLE` | `UNVERIFIABLE` (`[:576]` `s_rect=0.3750`) | `UNVERIFIABLE` | `0.0755` / `0.5373` / `0.8534` (`mamba-130m`) |
| `basisbank_matched_random_init_180s` | `512` (`49152`) | `0.0872` / `0.0917` | N/A (`d = 512 < 576`) | `0.5081` | `0.0054` / `0.0119` | `0.8346` / `0.6021` / `0.5595` | N/A |
| `mamba_370m_ssm_reference` | `1024` (`50280`) | `UNVERIFIABLE` (`50280!=49152`) | `UNVERIFIABLE` | `UNVERIFIABLE` | `UNVERIFIABLE` | `UNVERIFIABLE` | `1.0000` / `1.0000` / N/A (self) |
| `mamba_130m_ssm_reference` | `768` (`50280`) | `UNVERIFIABLE` (`50280!=49152`) | `UNVERIFIABLE` | `UNVERIFIABLE` | `UNVERIFIABLE` | `UNVERIFIABLE` | `1.0000` / `1.0000` / N/A (self) |

### Key Structural Audit Takeaways

- **Semantic-Subspace Honesty vs Width Dilution (`nonlinear_silu_seams`, `progressive_block_booster`, `disjoint_circuit_council`):** Expanding residual width from `576` to `756..864` with auxiliary induction or disjoint council channels lowers `nonlinear_silu_seams`'s full-width embedding `s_rect` to `0.7449` (`0.7640` centered) because the engineered `192`-dim associative copy buffer carries `98.26%` of raw embedding Frobenius energy. Within the leading `[:576]` donor semantic subspace, however, `nonlinear_silu_seams` (`0.9005` uncentered, `0.8699` centered), `progressive_block_booster` (`0.9102` / `0.8948`), and `disjoint_circuit_council` (`0.9128` / `0.8870`) remain close to the `0.9266` three-donor barycenter alignment - confirming accurate $O(576)$ gauge recovery and genuine multi-donor interpolation rather than single-donor `1.0000` cloning.
- **Zero-Transformer Provenance of `basisbank_hypernetwork` and Cross-Species `Mamba` Compilers:** `basisbank_hypernetwork` (`d = 512 < 576`, audited with exact rank-`512` Stiefel subspace frames) exhibits centered embedding `s_rect = 0.1523` (vs `0.0827` Gaussian floor) and `OV` transported cosine `0.0069` against `SmolLM` donors, reflecting purely functional logit distillation with zero weight access. Both `ssm_to_transformer_zero_sgd` and `ssm_to_transformer_functional_kl_240s` carry the `50,280`-token GPT-NeoX `Mamba` embedding basis (`s_rect = 1.0000` against their `Mamba` SSM teacher; `UNVERIFIABLE` row-space Procrustes against `49,152`-token `SmolLM` donors and `<= 0.4327` cross-shape `[:576]` `OV` similarity, below random-init `0.4457`), while synthesizing self-attention `Q/K/V/O` and `SwiGLU` circuits absent from recurrent `Mamba`.

---

## 6. Physical Packed 6-Bit Fisher-RVQ Bitstream (`FRVQP001`) Rate-Distortion and Tensor Manifest Verification

`fisher_rvq_6bit_resynthesis` was serialized to disk via `pack_frvqp001_archive` (`weight_decoding.fisher_rvq_circuit_coder`), hashed, decoded back from raw bytes via `unpack_frvqp001_archive` into `111` `bfloat16` `LlamaForCausalLM` tensors matching the exact per-tensor and aggregate SHA-256 manifest in [`evidence/stage2_confirmatory/models/fisher_rvq_6bit_resynthesis.json`](evidence/stage2_confirmatory/models/fisher_rvq_6bit_resynthesis.json) (`55031561d85f3f486afa6dc784e0553b5714ffce00e5c73c0941f4ed4d4a535d`), and verified deterministically by [`src/verify_frvqp001_archive.py`](src/verify_frvqp001_archive.py) and [`score_frozen.py`](score_frozen.py) ([`evidence/stage2_confirmatory/vq_bitstream_receipt.json`](evidence/stage2_confirmatory/vq_bitstream_receipt.json)).

| Bitstream / Rate-Distortion Metric | Measured Value |
| --- | --- |
| Binary archive format and Stage-2 archive SHA-256 | `FRVQP001` (`60500598630220aa6cdb69028dfaa20989cf9b2d7517b4f232d566b8f87108e0`) |
| Promoted `pack_frvqp001_archive` canonical byte-order SHA-256 | `4a47de3465a08e8619a81947e8b944c0a07feeb9466c853cd8fa1a206394767f` (identical `86` matrix payloads & `111` decoded `bf16` tensors) |
| Decoded `111`-tensor `bf16` manifest SHA-256 (vs `unquantized_target`) | `55031561d85f3f486afa6dc784e0553b5714ffce00e5c73c0941f4ed4d4a535d` (vs `dd19811a9328b4e7989dac553875d330b9156eb15e5399f63366b6bc874164c9`) |
| Total physical archive size on disk | `93,690,688` bytes (`89.35 MiB`) |
| Total model parameters (`2D` quantized + `1D` RMSNorm) | `123,879,040` (`123,863,040` quantized `2D` + `16,000` `float16` `1D` RMSNorm) |
| **Full archive effective rate (including headers, codebooks, scales, and 1D norms)** | **`6.050463` bits / parameter** (`2.644x` smaller than `bf16`; `6.048860` bits / `2D` param) |
| `2D` quantized payload breakdown (`86` matrices) | `92,897,280` index bytes (`6`-bit packed) + `704,512` `fp16` centroid bytes + `48,544` column-scale bytes + `3,440` header bytes = `93,653,776` bytes |
| Codebook geometry (`num_stages * num_subspaces * centroids_per_subspace`) | `2 * 16 * 64 = 2,048` centroids per matrix (`176,128` codebook entries total; `subvector_dim = 2`, `residual_damping = 0.62`) |
| Pure pre-calibration `2D` weight reconstruction relative $L_2$ distortion | **`0.060159`** (`fp32` stream) / **`0.060108`** (exact `fp64`-accumulated `bf16`, `abs L2 = 95.036298`; `0.060090` `fp32`-accumulated full-model, `abs L2 = 95.011641`) |
| Per-role `bf16` relative $L_2$ reconstruction error | `q_proj: 0.0207`, `up_proj: 0.0467`, `gate_proj: 0.0492`, `lm_head: 0.0493`, `k_proj: 0.0528`, `o_proj: 0.0619`, `v_proj: 0.0727`, `embed_tokens: 0.1021`, `down_proj: 0.2390` |
| Combined quantization + post-quantization closed-loop calibration (`model.norm = 0.80` on both) | `fisher_rvq_6bit_resynthesis` unseen `60`-doc byte PPL `6.9016` vs open-loop `fisher_rvq_unquantized_target` `8.7429` (`60`-doc ratio `0.7894` `[0.7536, 0.8234]`) |

---

## 7. Limitations and Scope Boundaries

1. **Gap to Pretrained Teachers on Multi-Hop and Commonsense Reasoning:** While algebraic gauge compilation, cross-species trajectory compilation, 6-bit Fisher-RVQ resynthesis, and `16.25x`-compressed BasisBank hypernetwork generation substantially lower unseen `60`-document WikiText-2 byte perplexity relative to random initialization, naive scrambled averaging, and equal-wall-clock direct random-init training, `0 / 40` strict-primary multiple-choice contrasts (`ARC`, `PIQA`, `HellaSwag`) survive Holm correction ($\alpha = 0.05$) over architecture/tokenizer-paired random or scrambled controls, and every candidate remains far below the pretrained `135M - 370M` donor/teacher checkpoints.
2. **Equal-Polishing-Wall-Clock vs Isolated Initialization Causality:** The `ssm_to_transformer_functional_kl_240s` vs `matched_random_init_sgd_240s` contrast modifies initial weights, lexical parameter freezing, completed step count (`387 vs 320`), learning-rate schedule, and `+132.371s` compile preprocessing simultaneously; its `0.7519` (`60`-doc) byte-perplexity ratio applies strictly to equal (`~240s`) polishing wall-clock.
3. **Zero Mathematical or Code Synthesis Claims:** All evaluated compiled checkpoints score `0.0000` (`0 / 1,319`) on strict-match `5`-shot `gsm8k`, and the `9` excluded checkpoints saturate batched `256`-token decoding (`295.4s - 1,566.7s > 180.0s` projected). No mathematical reasoning or code synthesis capability is established.
4. **Autoregressive Greedy Repetition Fragility:** Without sampling or repetition penalties, closed-form ridge readouts and short-budget (`180s - 240s`) functional KL models exhibit high `128`-token greedy `4`-gram repetition (`68.75%` collapse on `ssm_to_transformer_zero_sgd`, and `98.4% - 100%` on short-horizon KL and multi-donor ridge models). Stabilizing long-horizon autoregressive termination without full-corpus end-to-end pretraining remains an open problem.
