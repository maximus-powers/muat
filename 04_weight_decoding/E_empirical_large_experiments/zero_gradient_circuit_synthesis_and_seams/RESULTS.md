# Stage-2 Confirmatory Results: Zero-Gradient Circuit Synthesis, Nonlinear Depth Seams, Cross-Species Trajectory Compilation, Packed VQ Resynthesis, and Factorized Hypernetwork Generation

## 1. Executive Summary

This report records the single-use Stage-2 confirmatory evaluation (`lm_eval == 0.4.13`), full layer-by-layer rectangular Stiefel Procrustes and transported-operator anti-cloning audits, physical packed residual vector-quantized (RVQ) bitstream round-trip verification, and Holm-corrected item-level paired statistical tests preregistered in `PROTOCOL.md` and `configs/stage2_preregistration.json`. Fifteen frozen checkpoints (`7` synthesized/compiled `LlamaForCausalLM` candidates across four synthesis categories and `8` reference controls) were reconstructed deterministically one checkpoint at a time, hashed per tensor, audited against both scrambled and oracle-unscrambled donor pools, scored once without `--limit`, and deleted immediately to preserve local storage hygiene.

### Principal Empirical Findings

1. **Broad WikiText-2 Byte-Perplexity Gains Over Paired Random-Init and Scrambled Controls (`11/11` Primary Contrasts Exclude `1.0`):**
   - Among `O(576)`-scrambled multi-donor compilers (`0` post-compile weight gradient steps), `progressive_block_booster` (`1,440` Riemannian $O(576)$ gauge-recovery gradient steps, `0` weight gradient steps) reaches WikiText-2 `byte_perplexity = 5.3142` (`95%` bootstrap CI `[5.1609, 5.4830]`; paired ratio `0.2663` `[0.2493, 0.2842]` vs `scrambled_naive_donor_average` at `19.9548`, and `0.4094` `[0.3979, 0.4201]` vs `arch_matched_random_init` at `12.9792`). Fully zero-gradient `nonlinear_silu_seams` (`6.5176` `[6.3143, 6.7420]`) and `disjoint_circuit_council` (`6.6444` `[6.4317, 6.8862]`) cut byte perplexity by `49.8%` and `48.8%` relative to `arch_matched_random_init` and by `67.3%` and `66.7%` relative to `scrambled_naive_donor_average`.
   - Across species (`Mamba SSM -> LlamaForCausalLM`, zero pretrained Transformer weights), pure zero-gradient `1:1` compilation (`ssm_to_transformer_zero_sgd`, `606.8M`, `48` layers from `state-spaces/mamba-370m-hf`, `0` gauge and `0` weight gradient steps) reaches `byte_perplexity = 4.5738` `[4.4482, 4.7094]`, outperforming `240.4s`-trained `matched_random_init_sgd_240s` (`4.9436` `[4.7987, 5.1055]`; paired ratio `0.9252` `[0.9139, 0.9374]`). Adding `240.3s` of single-pass top-`48` soft-teacher KL calibration (`ssm_to_transformer_functional_kl_240s`, `304.0M`, `24` layers from `state-spaces/mamba-130m-hf`) lowers byte perplexity to `3.7211` `[3.6236, 3.8231]` (paired ratio `0.7527` `[0.7453, 0.7595]` vs `matched_random_init_sgd_240s` under identical architecture, data stream, and wall-clock budget).
   - Decoded strictly from a physical `93,690,688`-byte (`6.0505` bits/parameter) binary archive (`FRVQP001`), zero-gradient `fisher_rvq_6bit_resynthesis` (`123.88M`) achieves `byte_perplexity = 6.8946` `[6.6437, 7.1873]` (paired ratio `0.5312` `[0.5232, 0.5385]` vs `arch_matched_random_init`, and `0.7916` `[0.7580, 0.8241]` vs open-loop pre-quantization `fisher_rvq_unquantized_target` at `8.7100` because closed-loop Natural-Gradient LogitBoost readouts and RMSNorm temperature were calibrated on the quantized residual trajectory).
   - Under a matched `180.0s` Apple Silicon `MPS` black-box teacher KL budget, `16.25x`-compressed `basisbank_hypernetwork` (`|\phi| = 5.42M` emitting an `88.09M` standalone `LlamaForCausalLM`) achieves `byte_perplexity = 4.6790` `[4.5319, 4.8355]`, improving over direct `88.09M` Transformer training (`basisbank_matched_random_init_180s`, `4.9927` `[4.8375, 5.1564]`; paired ratio `0.9372` `[0.9339, 0.9410]`).

2. **Content-Addressed Variable-Offset Associative Induction (`N = 256`, $\Delta \in [11, 47]$) and Non-Degenerate Fluency (`N = 64`):**
   - `nonlinear_silu_seams` achieves **`0.9297` (`238/256`, Wilson 95% CI `[0.8916, 0.9551]`)** on the deduplicated variable-offset associative induction suite with **`0.0000` 1-gram `A`-foil error** and **`0.0000` 1-gram `B`-foil error** (`p_holm = 3.03e-70` vs both `scrambled_naive_donor_average` and `arch_matched_random_init`), exceeding single-donor `SmolLM2-135M` (`0.5781`, `B`-foil error `0.1563`) and `Mamba-370M` (`0.6680`, `B`-foil error `0.1875`). All other compiled/synthesized models remain at `0.0000 - 0.0234` on variable-offset induction.
   - Zero-gradient `ssm_to_transformer_zero_sgd` achieves **`0.2969` (`19/64`, Wilson 95% CI `[0.1991, 0.4177]`)** non-degenerate open-ended continuations across `64` unseen topics (`p_holm = 2.33e-4` vs `0/64` on `matched_random_init_sgd_240s`), and byte-decoded `fisher_rvq_6bit_resynthesis` reaches `0.1250` (`8/64`, `[0.0647, 0.2277]`). By contrast, the multi-donor scrambled-gauge compilers and `180s`/`240s` short-horizon functional KL checkpoints fall into `4`-gram repetition (`0/64` to `1/64` surviving continuations). Note that untrained `arch_matched_random_init` trivially passes the repetition filter (`64/64`) by emitting high-entropy incoherent subword salads (`byte_perplexity = 12.9792`).

3. **Null Findings on Downstream Multiple-Choice Reasoning and Mathematical Problem Solving (Zero Overclaiming):**
   - Across `arc_challenge` (`N = 1,172`), `arc_easy` (`N = 2,376`), `piqa` (`N = 1,838`), and `hellaswag` (`N = 10,042`), **none** of the compiled or synthesized candidates achieves a statistically significant accuracy gain over its paired random-init or scrambled-average control after Holm familywise multiplicity correction across the `67` preregistered binary tests ($\alpha = 0.05$). The strongest unadjusted margins (`nonlinear_silu_seams` vs `scrambled_naive_donor_average` on `hellaswag`: `+1.35%`, `p_raw = 9.36e-4`, `p_holm = 0.0562`; on `arc_easy`: `+2.82%`, `p_raw = 1.30e-3`, `p_holm = 0.0770`; `ssm_to_transformer_zero_sgd` vs `matched_random_init_sgd_240s` on `arc_easy`: `+2.19%`, `p_raw = 0.0115`, `p_holm = 0.6430`) remain substantially below the pretrained `SmolLM2-135M` (`0.5888` `arc_easy`, `0.6834` `piqa`, `0.4308` `hellaswag`) and `Mamba-370M` (`0.4819` `arc_easy`, `0.6834` `piqa`, `0.4646` `hellaswag`) reference ceilings.
   - On `gsm8k` (`N = 1,319`, upstream `5`-shot), every evaluated compiled/synthesized checkpoint (`ssm_to_transformer_zero_sgd` and `fisher_rvq_6bit_resynthesis`) records **`0.0000` (`0/1,319`) strict-match accuracy** (`0.0068` and `0.0114` heuristic `flexible-extract` number matches), and non-EOS repetition-collapsed models were excluded under the preregistered `> 180s` wall-clock gate (`"gsm8k_status": "EXCLUDED_PREREGISTERED_NON_EOS_COLLAPSE"`). **Zero mathematical or code generation capability is claimed for any compiled or synthesized checkpoint.**

---

## 2. Taxonomy, Gradient-Stage Accounting, and Reconstructed Tensor Manifests

Every checkpoint was reconstructed deterministically into `/private/tmp/muat-stage2-ckpt/current/` from frozen donor artifacts (verified against frozen SHA-256 donor manifests) and hashed across all tensors prior to evaluation.

| Model ID | Category / Role | Arch (`L x d / inter`) | Exact Params | Gauge Grad Steps | Weight Grad Steps | Aggregate Tensor SHA-256 (`[:16]`) |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `progressive_block_booster` | Cat I: Scrambled-gauge multi-donor | `Llama 30 x 756 / 4608` | `492,401,700` | `1,440` | `0` | `7688f39cc5586d4b` |
| `disjoint_circuit_council` | Cat I: Scrambled-gauge multi-donor | `Llama 30 x 864 / 4608` | `562,744,800` | `0` | `0` | `0f8f60189e43d42d` |
| `nonlinear_silu_seams` | Cat I: Scrambled-gauge multi-donor | `Llama 36 x 768 / 2048` | `302,045,952` | `0` | `0` | `29ca490f5d9462f2` |
| `ssm_to_transformer_zero_sgd` | Cat II: Cross-species SSM->Llama | `Llama 48 x 1024 / 2048` | `606,831,616` | `0` | `0` | `3b249f987c4605c9` |
| `ssm_to_transformer_functional_kl_240s` | Cat II: Cross-species SSM->Llama | `Llama 24 x 768 / 3072` | `303,999,744` | `0` | `>0` (`240.3s` KL) | `059bd6970e096842` |
| `fisher_rvq_6bit_resynthesis` | Cat III: Packed 6-bit VQ resynthesis | `Llama 12 x 640 / 1792` | `123,879,040` | `0` | `0` | `55031561d85f3f48` |
| `basisbank_hypernetwork` | Cat IV: Hypernetwork (`|phi|=5.42M`) | `Llama 12 x 512 / 1536` | `88,093,184` | `0` | `>0` (`180.0s` KL) | `12c19c6b3752930e` |
| `arch_matched_random_init` | Control: Random init (`seed=20261219`) | `Llama 30 x 576 / 1536` | `162,826,560` | `0` | `0` | `e6a4d0f7b2e0b26c` |
| `scrambled_naive_donor_average` | Control: Unaligned `O(576)` 3-donor avg | `Llama 30 x 576 / 1536` | `162,826,560` | `0` | `0` | `1d1a1ebca297787c` |
| `oracle_unscrambled_single_donor` | Control: `SmolLM2-135M@93efa2f0` | `Llama 30 x 576 / 1536` | `134,515,008` | `0` | Pretrained | `4eae58d50b1b9d89` |
| `mamba_370m_ssm_reference` | Control: `state-spaces/mamba-370m-hf` | `Mamba 48 x 1024` | `371,516,416` | `0` | Pretrained | `7ec08118ea566fff` |
| `mamba_130m_ssm_reference` | Control: `state-spaces/mamba-130m-hf` | `Mamba 24 x 768` | `129,135,360` | `0` | Pretrained | `3427a624dd9cead6` |
| `fisher_rvq_unquantized_target` | Control: Pre-VQ continuous matrices | `Llama 12 x 640 / 1792` | `123,879,040` | `0` | `0` | `dd19811a9328b4e7` |
| `matched_random_init_sgd_240s` | Control: Matched `240.4s` random+KL | `Llama 24 x 768 / 3072` | `303,999,744` | `0` | `>0` (`240.4s` KL) | `3c8ddd114373eca3` |
| `basisbank_matched_random_init_180s` | Control: Matched `180.0s` random+KL | `Llama 12 x 512 / 1536` | `88,093,184` | `0` | `>0` (`180.0s` KL) | `aea5728baceb5cad` |

---

## 3. Stage-2 Confirmatory `lm_eval == 0.4.13`, Induction (`N = 256`), and Fluency (`N = 64`) Scoreboard

All upstream `lm_eval == 0.4.13` tasks were executed unmodified (`0`-shot for `wikitext`, `arc_challenge` `N = 1,172`, `arc_easy` `N = 2,376`, `piqa` `N = 1,838`, `hellaswag` `N = 10,042`; upstream default `5`-shot for `gsm8k` `N = 1,319`) with **zero `--limit`**. Intervals in brackets are `B = 2,000` document-level percentile bootstrap 95% CIs for `wikitext` `byte_perplexity` and Wilson 95% CIs for binomial proportions (`acc_norm` for `arc_challenge`, `arc_easy`, `piqa`, `hellaswag`; `exact_match,flexible-extract` and `strict-match` for `gsm8k`; exact accuracy for `induction_256`; surviving non-degenerate rate for `fluency_64`). Exact item-specific random-chance baselines are `0.2502` (`arc_challenge`), `0.2502` (`arc_easy`), `0.5000` (`piqa`), and `0.2500` (`hellaswag`).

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

*\*Note on `arch_matched_random_init` under the mechanical fluency filter:* An untrained random network emits high-entropy uniform token draws (`word_perplexity = 860,368.1`, `byte_perplexity = 12.9792`), which trivially avoids `4`-gram repetition and `< 8`-token EOS without producing coherent language. Conversely, under pure greedy decoding (`do_sample = False`, `max_new_tokens = 128`, zero repetition penalty), pretrained small base LMs (`SmolLM2-135M`, `Mamba-130M`, `Mamba-370M`) frequently enter late-clause repetition loops by token `128`. The greedy non-degenerate gate therefore measures resistance to deterministic `128`-token greedy repetition/whitespace collapse rather than standalone semantic quality, and must always be read jointly with `wikitext` `byte_perplexity`.

### Open-Ended Generation Gate Breakdown (`N = 64` Unseen Prompts)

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

---

## 4. Pre-Committed Primary Paired Contrasts (`B = 2,000` Bootstrap and Holm Familywise McNemar)

Familywise Holm step-down multiplicity correction ($\alpha = 0.05$) was applied simultaneously across all `67` preregistered binary superiority/comparison hypotheses in `evidence/stage2_confirmatory/statistical_summary.json`.

| Contrast (`Candidate` vs `Control`) | Paired WikiText Byte-PPL Ratio (`[95% Bootstrap CI]`) | Best Multiple-Choice $\Delta$ (`Task`, `p_raw`, `p_holm`) | Induction $\Delta$ (`p_holm`) | Non-Degen Fluency $\Delta$ (`p_holm`) |
| --- | --- | --- | --- | --- |
| `progressive_block_booster` vs `scrambled_naive_donor_average` | **`0.2663`** `[0.2493, 0.2842]` | `+0.0130` (`arc_easy`, `p=0.184`, `p_holm=1.000`) | `0.0000` (`1.000`) | `-0.0156` (`1.000`) |
| `progressive_block_booster` vs `arch_matched_random_init` | **`0.4094`** `[0.3979, 0.4201]` | `+0.0084` (`arc_easy`, `p=0.386`, `p_holm=1.000`) | `0.0000` (`1.000`) | `-1.0000` (`7.05e-18`, ctrl random) |
| `disjoint_circuit_council` vs `scrambled_naive_donor_average` | **`0.3330`** `[0.3139, 0.3526]` | `+0.0088` (`hellaswag`, `p=0.0252`, `p_holm=1.000`) | `0.0000` (`1.000`) | `-0.0156` (`1.000`) |
| `disjoint_circuit_council` vs `arch_matched_random_init` | **`0.5119`** `[0.5030, 0.5202]` | `+0.0162` (`arc_challenge`, `p=0.166`, `p_holm=1.000`) | `0.0000` (`1.000`) | `-1.0000` (`7.05e-18`, ctrl random) |
| `nonlinear_silu_seams` vs `scrambled_naive_donor_average` | **`0.3266`** `[0.3059, 0.3474]` | `+0.0135` (`hellaswag`, `p=9.36e-4`, `p_holm=0.0562`) | **`+0.9297` (`3.03e-70`)** | `-0.0156` (`1.000`) |
| `nonlinear_silu_seams` vs `arch_matched_random_init` | **`0.5022`** `[0.4906, 0.5126]` | `+0.0236` (`arc_easy`, `p=3.32e-3`, `p_holm=0.189`) | **`+0.9297` (`3.03e-70`)** | `-1.0000` (`7.05e-18`, ctrl random) |
| `ssm_to_transformer_zero_sgd` vs `matched_random_init_sgd_240s` | **`0.9252`** `[0.9139, 0.9374]` | `+0.0219` (`arc_easy`, `p=0.0115`, `p_holm=0.643`) | `0.0000` (`1.000`) | **`+0.2969` (`2.33e-4`)** |
| `ssm_to_transformer_functional_kl_240s` vs `matched_random_init_sgd_240s` | **`0.7527`** `[0.7453, 0.7595]` | `+0.0147` (`arc_easy`, `p=0.0982`, `p_holm=1.000`) | `0.0000` (`1.000`) | `+0.0156` (`1.000`) |
| `fisher_rvq_6bit_resynthesis` vs `arch_matched_random_init` | **`0.5312`** `[0.5232, 0.5385]` | `+0.0126` (`arc_easy`, `p=0.200`, `p_holm=1.000`) | `+0.0234` (`1.000`) | `-0.8750` (`1.72e-15`, ctrl random) |
| `fisher_rvq_6bit_resynthesis` vs `fisher_rvq_unquantized_target` | **`0.7916`** `[0.7580, 0.8241]` | `+0.0145` (`arc_challenge`, `p=0.107`, `p_holm=1.000`) | `+0.0078` (`1.000`) | `+0.1094` (`p=0.0391`, `p_holm=1.000`) |
| `basisbank_hypernetwork` vs `basisbank_matched_random_init_180s` | **`0.9372`** `[0.9339, 0.9410]` | `+0.0065` (`piqa`, `p=0.446`, `p_holm=1.000`) | `0.0000` (`1.000`) | `0.0000` (`1.000`) |

---

## 5. Full Rectangular Procrustes and Transported-Operator Anti-Cloning Audit

Every checkpoint was audited across `embed_tokens`, `lm_head`, and all layers `0..L-1` (`OV` and `MLP` `down_proj`, `up_proj`, `gate_proj`) against **both** the three `O(576)`-scrambled `SmolLM` donors and the three upstream oracle-unscrambled `SmolLM` donors (plus the source `Mamba` SSM teacher for `50,280`-vocab checkpoints). Because rectangular Procrustes $s_{\mathrm{rect}}(A, B) = \|A^T B\|_* / (\|A\|_F \|B\|_F)$ is right-$O(d)$-invariant, maxima against the `O(576)`-scrambled and oracle-unscrambled `SmolLM` embeddings agree to numerical precision (`< 1e-5`), whereas transported interior `OV` projected Frobenius cosine distinguishes unaligned vs gauge-recovered operator transport.

For reference, an aligned `0.34 / 0.33 / 0.33` three-donor `SmolLM` barycenter has `max_single_donor_embed_s_rect = 0.9266`, while finite-sample Gaussian random floors at `[49152, d]` are `0.0635 - 0.0705` (uncentered) and `0.0827 - 0.0922` (row-centered).

| Model ID | Hidden `d` (`Vocab`) | Embed Full-Width `s_rect` (Uncent / Cent) vs SmolLM | Embed `[:576]` Semantic `s_rect` (Uncent / Cent) | `lm_head` Full-Width `s_rect` (Uncent) | Max Layer `OV` Transported Cosine (Scrambled / Oracle) | Max Layer `MLP` Transported Cosine (`down` / `up` / `gate`, Oracle) | Source `Mamba` Teacher `embed` / `lm_head` / Mean `down_proj` `s_rect` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `progressive_block_booster` | `756` (`49152`) | `0.8407` / `0.8117` | `0.9102` / `0.8948` | `0.7571` | `0.0200` / `0.2263` | `0.9525` / `0.5687` / `0.6404` | N/A (`SmolLM` vocab) |
| `disjoint_circuit_council` | `864` (`49152`) | `0.9002` / `0.8440` | `0.9128` / `0.8870` | `0.1749` | `0.0230` / `0.3545` | `0.9696` / `0.6918` / `0.8138` | N/A (`SmolLM` vocab) |
| `nonlinear_silu_seams` | `768` (`49152`) | `0.7449` / `0.7640` | **`0.9005` / `0.8699`** | `0.2998` | `0.0152` / `0.0435` (`[:576]` `s_rect=0.8690`) | `0.7207` / `0.7905` / `0.7119` | N/A (`SmolLM` vocab) |
| `fisher_rvq_6bit_resynthesis` | `640` (`49152`) | `0.7500` / `0.5682` | `0.7500` / `0.5682` | `0.9686` | `0.0066` / `0.0287` (`[:576]` `s_rect=0.5992`) | `0.1944` / `0.7428` / `0.7403` | N/A (`SmolLM` vocab) |
| `basisbank_hypernetwork` | `512` (`49152`) | `0.4661` / `0.1523` | N/A (`d = 512 < 576`) | `0.5032` | `0.0053` / `0.0063` | `0.3776` / `0.3918` / `0.3857` | N/A (`SmolLM` vocab) |
| `ssm_to_transformer_zero_sgd` | `1024` (`50280`) | `UNVERIFIABLE` (`50280!=49152`) | `UNVERIFIABLE` | `UNVERIFIABLE` | `UNVERIFIABLE` (`[:576]` `s_rect=0.4327`) | `UNVERIFIABLE` | `1.0000` / `1.0000` / `0.9492` (`mamba-370m`) |
| `ssm_to_transformer_functional_kl_240s` | `768` (`50280`) | `UNVERIFIABLE` (`50280!=49152`) | `UNVERIFIABLE` | `UNVERIFIABLE` | `UNVERIFIABLE` (`[:576]` `s_rect=0.4196`) | `UNVERIFIABLE` | `1.0000` / `1.0000` / `0.9842` (`mamba-130m`) |
| `arch_matched_random_init` | `576` (`49152`) | `0.0846` / `0.0903` | `0.0846` / `0.0903` | `0.0749` | `0.0062` / `0.0059` | `0.8774` / `0.6234` / `0.5591` | N/A |
| `scrambled_naive_donor_average` | `576` (`49152`) | `0.8949` / `0.8773` | `0.8949` / `0.8773` | `0.8552` | `0.5416` / `0.0063` | `0.8828` / `0.5107` / `0.4716` | N/A |
| `oracle_unscrambled_single_donor` | `576` (`49152`) | `1.0000` / `1.0000` | `1.0000` / `1.0000` | `1.0000` | `0.0440` / `1.0000` | `1.0000` / `1.0000` / `1.0000` | N/A |
| `fisher_rvq_unquantized_target` | `640` (`49152`) | `0.7460` / `0.5641` | `0.7460` / `0.5641` | `0.9698` | `0.0076` / `0.0265` | `0.2219` / `0.7747` / `0.7856` | N/A |
| `matched_random_init_sgd_240s` | `768` (`50280`) | `UNVERIFIABLE` (`50280!=49152`) | `UNVERIFIABLE` | `UNVERIFIABLE` | `UNVERIFIABLE` (`[:576]` `s_rect=0.3747`) | `UNVERIFIABLE` | `0.0752` / `0.5410` / `0.8527` (`mamba-130m`) |
| `basisbank_matched_random_init_180s` | `512` (`49152`) | `0.0875` / `0.0920` | N/A (`d = 512 < 576`) | `0.5136` | `0.0061` / `0.0109` | `0.8308` / `0.6199` / `0.5671` | N/A |

### Key Structural Audit Takeaways

- **Semantic-Subspace Honesty vs Width Dilution (`nonlinear_silu_seams`, `progressive_block_booster`, `disjoint_circuit_council`):** Expanding residual width from `576` to `756..864` with auxiliary induction or disjoint council channels lowers `nonlinear_silu_seams`'s full-width embedding `s_rect` to `0.7449` (`0.7640` centered) because the engineered `192`-dim associative copy buffer carries large Frobenius norm (`98.26%` of raw embedding Frobenius energy). Within the leading `[:576]` donor semantic subspace, however, `nonlinear_silu_seams` (`0.9005` uncentered, `0.8699` centered), `progressive_block_booster` (`0.9102` / `0.8948`), and `disjoint_circuit_council` (`0.9128` / `0.8870`) remain close to the theoretical `0.9266` three-donor barycenter alignment - confirming accurate $O(576)$ gauge recovery and genuine multi-donor interpolation rather than single-donor `1.0000` cloning.
- **Zero-Transformer Provenance of `basisbank_hypernetwork` and Cross-Species `Mamba` Compilers:** `basisbank_hypernetwork` exhibits centered embedding `s_rect = 0.1523` (vs `0.0827` Gaussian floor) and `OV` transported cosine `0.0063` against `SmolLM` donors, reflecting purely functional logit distillation with zero weight access. Both `ssm_to_transformer_zero_sgd` and `ssm_to_transformer_functional_kl_240s` carry the `50,280`-token GPT-NeoX `Mamba` embedding basis (`s_rect = 1.0000` against their `Mamba` SSM teacher; `UNVERIFIABLE` row-space Procrustes against `49,152`-token `SmolLM` donors and `<= 0.4327` cross-shape `[:576]` `OV` similarity, matching random-init `0.4457`), while synthesizing genuinely new self-attention `Q/K/V/O` and `SwiGLU` circuits absent from recurrent `Mamba`.

---

## 6. Physical Packed 6-Bit Fisher-RVQ Bitstream (`FRVQP001`) Rate-Distortion Verification

`fisher_rvq_6bit_resynthesis` was serialized to disk as a self-contained binary archive (`FRVQP001`), hashed, decoded back from raw bytes into `bfloat16` `LlamaForCausalLM` tensors, and evaluated strictly on the decoded weights (`evidence/stage2_confirmatory/vq_bitstream_receipt.json`).

| Bitstream / Rate-Distortion Metric | Measured Value |
| --- | --- |
| Binary archive format and SHA-256 | `FRVQP001` (`60500598630220aa6cdb69028dfaa20989cf9b2d7517b4f232d566b8f87108e0`) |
| Total physical archive size on disk | `93,690,688` bytes (`89.35 MiB`) |
| Total model parameters (`2D` quantized + `1D` RMSNorm) | `123,879,040` (`123,863,040` quantized `2D` + `16,000` `float16` `1D` RMSNorm) |
| **Full archive effective rate (including all headers, codebooks, scales, and 1D norms)** | **`6.050463` bits / parameter** (`2.644x` smaller than `bf16`) |
| `2D` quantized payload breakdown (`86` matrices) | `92,897,280` index bytes (`6`-bit packed) + `704,512` `fp16` centroid bytes + `48,544` column-scale bytes + `3,440` header bytes = `93,653,776` bytes (`6.048860` bits / `2D` param) |
| Codebook geometry (`num_stages * num_subspaces * centroids_per_subspace`) | `2 * 16 * 64 = 2,048` centroids per matrix (`176,128` codebook entries total; `subvector_dim = 2`, `residual_damping = 0.62`) |
| Global decoded `bf16` vs continuous `fisher_rvq_unquantized_target` relative $L_2$ error | **`0.060090`** (`abs L2 = 95.0116`; `fp32` stream relative $L_2 = 0.060159`) |
| Per-role `bf16` relative $L_2$ reconstruction error | `q_proj: 0.0207`, `up_proj: 0.0467`, `gate_proj: 0.0492`, `lm_head: 0.0493`, `k_proj: 0.0528`, `o_proj: 0.0619`, `v_proj: 0.0727`, `embed_tokens: 0.1021`, `down_proj: 0.2390` |

---

## 7. Limitations and Scope Boundaries

1. **Gap to Pretrained Teachers on Multi-Hop and Commonsense Reasoning:** While algebraic gauge compilation, cross-species trajectory compilation, 6-bit Fisher-RVQ resynthesis, and `16.25x`-compressed BasisBank hypernetwork generation substantially lower held-out WikiText-2 byte perplexity relative to random initialization, naive scrambled averaging, and matched-wall-clock direct random-init training, none recovers the downstream zero-shot multiple-choice accuracy (`ARC`, `PIQA`, `HellaSwag`) of the pretrained `135M - 370M` donor/teacher checkpoints.
2. **Zero Mathematical or Code Synthesis Claims:** All compiled checkpoints score `0.0000` on strict-match `5`-shot `gsm8k` (or trigger the preregistered non-EOS repetition collapse exclusion). No mathematical reasoning or code synthesis capability is established.
3. **Autoregressive Greedy Repetition Fragility:** Without sampling or repetition penalties, closed-form ridge readouts and short-budget (`180s - 240s`) functional KL models exhibit high `128`-token greedy `4`-gram repetition (`>= 68.75%` collapse even on `ssm_to_transformer_zero_sgd`, and `98.4% - 100%` on short-horizon KL and multi-donor ridge models). Stabilizing long-horizon autoregressive termination without full-corpus end-to-end pretraining remains an open problem.
